package metrics

import (
	"bufio"
	"encoding/json"
	"math"
	"os"
	"runtime"
	"sort"
	"sync"
	"time"

	"github.com/alexandrmotologa/thinkscale/pkg/cache"
	"github.com/alexandrmotologa/thinkscale/pkg/rollout"
)

const defaultMaxSessions = 250

// OverviewStats summarizes live FinOps, latency, pruning, cache, and memory metrics.
type OverviewStats struct {
	TotalRequests        int64   `json:"total_requests"`
	DirectRequests       int64   `json:"direct_requests"`
	AdaptiveRequests     int64   `json:"adaptive_requests"`
	MultiPathRequests    int64   `json:"multipath_requests"`
	CachedRequests       int64   `json:"cached_requests"`
	TotalPromptTokens    int64   `json:"total_prompt_tokens"`
	TotalReasoningTokens int64   `json:"total_reasoning_tokens"`
	TotalAnswerTokens    int64   `json:"total_answer_tokens"`
	TotalSavedTokens     int64   `json:"total_saved_tokens"`
	TokenSavingsPct      float64 `json:"token_savings_pct"`
	TotalCostUSD         float64 `json:"total_cost_usd"`
	TotalSavedUSD        float64 `json:"total_saved_usd"`
	PrunedBranches       int64   `json:"pruned_branches"`
	ConsensusExits       int64   `json:"consensus_exits"`
	AvgRoutingMs         float64 `json:"avg_routing_ms"`
	P95RoutingMs         float64 `json:"p95_routing_ms"`
	CacheHits            int64   `json:"cache_hits"`
	CacheMisses          int64   `json:"cache_misses"`
	CacheEntries         int     `json:"cache_entries"`
	HeapAllocMB          float64 `json:"heap_alloc_mb"`
	SysMemMB             float64 `json:"sys_mem_mb"`
	Goroutines           int     `json:"goroutines"`
	ActiveSubscribers    int     `json:"active_subscribers"`
}

// Store keeps a bounded in-memory ring buffer of sessions, optional JSONL persistence,
// and an SSE pub/sub hub for real-time Cockpit updates.
type Store struct {
	mu          sync.RWMutex
	maxSessions int
	order       []string
	sessions    map[string]*rollout.SessionTrace
	pareto      []ParetoPoint
	traceFile   string
	cache       *cache.ReasoningCache

	subMu       sync.Mutex
	subscribers map[chan rollout.LiveEvent]struct{}
}

// NewStore initializes a Store with bounded capacity and optional JSONL trace file.
func NewStore(traceFile string) *Store {
	s := &Store{
		maxSessions: defaultMaxSessions,
		sessions:    make(map[string]*rollout.SessionTrace),
		traceFile:   traceFile,
		subscribers: make(map[chan rollout.LiveEvent]struct{}),
	}
	if traceFile != "" {
		s.loadTraceFile(traceFile)
	}
	return s
}

// AttachCache links a ReasoningCache so Overview reports live cache statistics.
func (s *Store) AttachCache(c *cache.ReasoningCache) {
	s.mu.Lock()
	s.cache = c
	s.mu.Unlock()
}

func (s *Store) loadTraceFile(path string) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 16*1024), 4*1024*1024)
	for scanner.Scan() {
		var sess rollout.SessionTrace
		if err := json.Unmarshal(scanner.Bytes(), &sess); err == nil && sess.ID != "" {
			s.upsertLocked(&sess, false)
		}
	}
}

// UpsertSession implements rollout.TelemetrySink.
func (s *Store) UpsertSession(sess *rollout.SessionTrace) {
	if sess == nil || sess.ID == "" {
		return
	}
	s.mu.Lock()
	s.upsertLocked(sess.Clone(), sess.Status == "completed")
	s.mu.Unlock()
}

func (s *Store) upsertLocked(sess *rollout.SessionTrace, persist bool) {
	if _, exists := s.sessions[sess.ID]; !exists {
		if len(s.order) >= s.maxSessions {
			evict := s.order[0]
			s.order = s.order[1:]
			delete(s.sessions, evict)
		}
		s.order = append(s.order, sess.ID)
	}
	s.sessions[sess.ID] = sess
	if persist && s.traceFile != "" {
		if line, err := json.Marshal(sess); err == nil {
			if f, err := os.OpenFile(s.traceFile, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0644); err == nil {
				_, _ = f.Write(append(line, '\n'))
				_ = f.Close()
			}
		}
	}
}

// EmitEvent broadcasts a live Tree-of-Thoughts event to connected Cockpit SSE clients.
func (s *Store) EmitEvent(ev rollout.LiveEvent) {
	s.subMu.Lock()
	for ch := range s.subscribers {
		select {
		case ch <- ev:
		default:
		}
	}
	s.subMu.Unlock()
}

// Subscribe registers a Cockpit SSE channel.
func (s *Store) Subscribe() chan rollout.LiveEvent {
	ch := make(chan rollout.LiveEvent, 64)
	s.subMu.Lock()
	s.subscribers[ch] = struct{}{}
	s.subMu.Unlock()
	return ch
}

// Unsubscribe removes and closes a Cockpit SSE channel.
func (s *Store) Unsubscribe(ch chan rollout.LiveEvent) {
	s.subMu.Lock()
	if _, ok := s.subscribers[ch]; ok {
		delete(s.subscribers, ch)
		close(ch)
	}
	s.subMu.Unlock()
}

// ListSessions returns snapshots ordered newest-first.
func (s *Store) ListSessions(limit int) []*rollout.SessionTrace {
	s.mu.RLock()
	defer s.mu.RUnlock()
	n := len(s.order)
	if limit <= 0 || limit > n {
		limit = n
	}
	out := make([]*rollout.SessionTrace, 0, limit)
	for i := n - 1; i >= 0 && len(out) < limit; i-- {
		if sess, ok := s.sessions[s.order[i]]; ok {
			out = append(out, sess.Clone())
		}
	}
	return out
}

// GetSession returns a cloned SessionTrace by ID.
func (s *Store) GetSession(id string) (*rollout.SessionTrace, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	sess, ok := s.sessions[id]
	if !ok {
		return nil, false
	}
	return sess.Clone(), true
}

// Overview computes real-time aggregate FinOps, cache, and Go runtime memory telemetry.
func (s *Store) Overview() OverviewStats {
	s.mu.RLock()
	var stats OverviewStats
	latencies := make([]float64, 0, len(s.order))
	var totalBaseline int64

	for _, id := range s.order {
		sess := s.sessions[id]
		if sess == nil {
			continue
		}
		stats.TotalRequests++
		if sess.CacheHit {
			stats.CachedRequests++
		}
		switch sess.Strategy {
		case "direct":
			stats.DirectRequests++
		case "adaptive":
			stats.AdaptiveRequests++
		default:
			stats.MultiPathRequests++
		}
		stats.TotalPromptTokens += int64(sess.PromptTokens)
		stats.TotalReasoningTokens += int64(sess.ReasoningTokens)
		stats.TotalAnswerTokens += int64(sess.AnswerTokens)
		stats.TotalSavedTokens += int64(sess.SavedTokens)
		totalBaseline += int64(sess.ReasoningTokens + sess.SavedTokens)
		stats.TotalCostUSD += sess.EstimatedCostUSD
		stats.TotalSavedUSD += sess.SavedCostUSD
		stats.PrunedBranches += int64(sess.PrunedCount)
		if sess.ConsensusReached {
			stats.ConsensusExits++
		}
		latencies = append(latencies, sess.RoutingMs)
	}
	attachedCache := s.cache
	s.mu.RUnlock()

	if attachedCache != nil {
		cs := attachedCache.Stats()
		stats.CacheHits = cs.Hits
		stats.CacheMisses = cs.Misses
		stats.CacheEntries = cs.Entries
	}

	if totalBaseline > 0 {
		stats.TokenSavingsPct = math.Round((float64(stats.TotalSavedTokens)/float64(totalBaseline))*1000) / 10
	}
	if len(latencies) > 0 {
		sum := 0.0
		for _, l := range latencies {
			sum += l
		}
		stats.AvgRoutingMs = math.Round((sum/float64(len(latencies)))*1000) / 1000
		sort.Float64s(latencies)
		p95Idx := int(math.Ceil(0.95*float64(len(latencies)))) - 1
		if p95Idx < 0 {
			p95Idx = 0
		}
		stats.P95RoutingMs = math.Round(latencies[p95Idx]*1000) / 1000
	}

	stats.TotalCostUSD = math.Round(stats.TotalCostUSD*1_000_000) / 1_000_000
	stats.TotalSavedUSD = math.Round(stats.TotalSavedUSD*1_000_000) / 1_000_000

	var mem runtime.MemStats
	runtime.ReadMemStats(&mem)
	stats.HeapAllocMB = math.Round((float64(mem.HeapAlloc)/(1024*1024))*100) / 100
	stats.SysMemMB = math.Round((float64(mem.Sys)/(1024*1024))*100) / 100
	stats.Goroutines = runtime.NumGoroutine()

	s.subMu.Lock()
	stats.ActiveSubscribers = len(s.subscribers)
	s.subMu.Unlock()
	return stats
}

// SetParetoPoints stores empirically measured Pareto points from benchmark runs.
func (s *Store) SetParetoPoints(points []ParetoPoint) {
	s.mu.Lock()
	s.pareto = append([]ParetoPoint(nil), points...)
	s.mu.Unlock()
	s.EmitEvent(rollout.LiveEvent{
		Type:      "pareto_updated",
		Payload:   points,
		Timestamp: time.Now().UTC(),
	})
}

// GetParetoPoints returns recorded benchmark Pareto points, or nil if none recorded.
func (s *Store) GetParetoPoints() []ParetoPoint {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if len(s.pareto) > 0 {
		out := make([]ParetoPoint, len(s.pareto))
		copy(out, s.pareto)
		return out
	}
	return nil
}
