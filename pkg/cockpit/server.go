package cockpit

import (
	"context"
	"embed"
	"encoding/json"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/alexandrmotologa/thinkscale/pkg/bench"
	"github.com/alexandrmotologa/thinkscale/pkg/config"
	"github.com/alexandrmotologa/thinkscale/pkg/gateway"
	"github.com/alexandrmotologa/thinkscale/pkg/hardness"
	"github.com/alexandrmotologa/thinkscale/pkg/metrics"
	"github.com/alexandrmotologa/thinkscale/pkg/rollout"
)

//go:embed web/*
var webFS embed.FS

// Options configures the unified proxy and Cockpit server.
type Options struct {
	EnableCockpit bool
	DefaultModel  string
	DatasetPath   string
	ReadOnly      bool
}

// Server serves both the OpenAI-compatible reverse proxy endpoints and the
// embedded Tree-of-Thoughts Cockpit web application.
type Server struct {
	policy     *config.PolicyStore
	client     *gateway.Client
	classifier *hardness.Classifier
	orch       *rollout.Orchestrator
	store      *metrics.Store
	opts       Options
	webHandler http.Handler
}

// NewServer constructs a unified HTTP handler for proxy and Cockpit routes.
func NewServer(
	policy *config.PolicyStore,
	client *gateway.Client,
	classifier *hardness.Classifier,
	orch *rollout.Orchestrator,
	store *metrics.Store,
	opts Options,
) (*Server, error) {
	sub, err := fs.Sub(webFS, "web")
	if err != nil {
		return nil, err
	}
	return &Server{
		policy:     policy,
		client:     client,
		classifier: classifier,
		orch:       orch,
		store:      store,
		opts:       opts,
		webHandler: http.FileServer(http.FS(sub)),
	}, nil
}

// Handler returns the configured http.Handler with all proxy and Cockpit routes.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()

	// OpenAI-compatible proxy & observability routes
	mux.HandleFunc("/v1/chat/completions", s.handleChatCompletions)
	mux.HandleFunc("/v1/models", s.handleModels)
	mux.HandleFunc("/healthz", s.handleHealth)
	mux.HandleFunc("/metrics", metrics.PrometheusHandler(s.store))

	// Cockpit API & embedded UI routes
	if s.opts.EnableCockpit {
		mux.HandleFunc("/api/overview", s.handleOverview)
		mux.HandleFunc("/api/sessions", s.handleSessions)
		mux.HandleFunc("/api/sessions/", s.handleSessionSubresource)
		mux.HandleFunc("/api/policy", s.handlePolicy)
		mux.HandleFunc("/api/probe", s.handleProbe)
		mux.HandleFunc("/api/playground", s.handlePlayground)
		mux.HandleFunc("/api/benchmark", s.handleBenchmark)
		mux.HandleFunc("/api/pareto", s.handlePareto)
		mux.HandleFunc("/api/events", s.handleSSEEvents)
		mux.Handle("/", s.webHandler)
	}
	return mux
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	var mem runtime.MemStats
	runtime.ReadMemStats(&mem)
	writeJSON(w, http.StatusOK, map[string]any{
		"status":        "ok",
		"read_only":     s.opts.ReadOnly,
		"heap_alloc_mb": float64(int(float64(mem.HeapAlloc)/(1024*1024)*100)) / 100,
		"sys_mem_mb":    float64(int(float64(mem.Sys)/(1024*1024)*100)) / 100,
		"goroutines":    runtime.NumGoroutine(),
	})
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	if s.client != nil && s.client.BaseURL() != "" {
		if resp, err := s.client.ListModels(r.Context(), r.Header.Get("Authorization")); err == nil && resp != nil {
			writeJSON(w, http.StatusOK, resp)
			return
		}
	}
	model := s.opts.DefaultModel
	if model == "" {
		model = "deepseek-reasoner"
	}
	writeJSON(w, http.StatusOK, gateway.ModelsResponse{
		Object: "list",
		Data: []gateway.ModelInfo{
			{ID: model, Object: "model", Created: time.Now().Unix(), OwnedBy: "thinkscale"},
		},
	})
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "POST required")
		return
	}
	if s.opts.ReadOnly || s.orch == nil || s.client == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "proxy execution disabled in standalone cockpit mode")
		return
	}

	var req gateway.ChatCompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid JSON payload: "+err.Error())
		return
	}
	if req.Model == "" {
		req.Model = s.opts.DefaultModel
	}
	if len(req.Messages) == 0 {
		writeJSONError(w, http.StatusBadRequest, "messages array must not be empty")
		return
	}

	policy := s.policy.Get()
	auth := r.Header.Get("Authorization")
	prompt := gateway.LastUserPrompt(&req)
	assess := s.classifier.Assess(r.Context(), policy, auth, req.Model, req.Messages, prompt)

	if !req.Stream {
		res, err := s.orch.Execute(r.Context(), policy, assess, auth, req, nil)
		if err != nil {
			writeJSONError(w, http.StatusBadGateway, err.Error())
			return
		}
		gateway.WriteThinkscaleHeaders(w, res.Session.ID, assess.Hardness, assess.Budget, string(assess.Strategy), assess.LatencyMs, res.Session.SavedTokens)
		writeJSON(w, http.StatusOK, res.Response)
		return
	}

	// Streaming SSE response
	flusher, _ := w.(http.Flusher)
	gateway.WriteThinkscaleHeaders(w, "pending", assess.Hardness, assess.Budget, string(assess.Strategy), assess.LatencyMs, 0)
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	streamID := fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())
	sentRole := false

	res, err := s.orch.Execute(r.Context(), policy, assess, auth, req, func(ev gateway.StreamEvent) error {
		if ev.Text == "" {
			return nil
		}
		var delta gateway.Delta
		if !sentRole {
			delta.Role = "assistant"
			sentRole = true
		}
		if ev.Phase == gateway.PhaseThinking {
			delta.ReasoningContent = ev.Text
		} else if ev.Phase == gateway.PhaseAnswer {
			delta.Content = ev.Text
		} else {
			return nil
		}
		return gateway.WriteSSEChunk(w, flusher, gateway.FormatUnixChunk(streamID, req.Model, delta, nil, nil))
	})
	if err != nil {
		_ = gateway.WriteSSEChunk(w, flusher, gateway.FormatUnixChunk(streamID, req.Model, gateway.Delta{Content: "\n[thinkscale error: " + err.Error() + "]"}, nil, nil))
		gateway.WriteSSEDone(w, flusher)
		return
	}

	// Multi-path rollouts (Best-of-N / MCTS) buffer until consensus/winner selection;
	// emit the selected winning trajectory now if no deltas were streamed yet.
	if !sentRole && res != nil {
		var winThinking string
		for _, br := range res.Session.Branches {
			if br.ID == res.Session.WinnerBranchID {
				winThinking = br.ThinkingText
				break
			}
		}
		if winThinking != "" {
			_ = gateway.WriteSSEChunk(w, flusher, gateway.FormatUnixChunk(res.Session.ID, req.Model, gateway.Delta{
				Role:             "assistant",
				ReasoningContent: winThinking,
			}, nil, nil))
			sentRole = true
		}
		if res.Session.WinningAnswer != "" {
			d := gateway.Delta{Content: res.Session.WinningAnswer}
			if !sentRole {
				d.Role = "assistant"
				sentRole = true
			}
			_ = gateway.WriteSSEChunk(w, flusher, gateway.FormatUnixChunk(res.Session.ID, req.Model, d, nil, nil))
		}
	}

	stop := "stop"
	_ = gateway.WriteSSEChunk(w, flusher, gateway.FormatUnixChunk(res.Session.ID, req.Model, gateway.Delta{}, &stop, &res.Response.Usage))
	gateway.WriteSSEDone(w, flusher)
}

func (s *Server) handleOverview(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"stats":          s.store.Overview(),
		"policy":         s.policy.Get(),
		"upstream_url":   s.clientURL(),
		"default_model":  s.opts.DefaultModel,
		"read_only":      s.opts.ReadOnly,
		"dataset_path":   s.opts.DatasetPath,
		"recent_count":   len(s.store.ListSessions(50)),
	})
}

func (s *Server) clientURL() string {
	if s.client == nil {
		return ""
	}
	return s.client.BaseURL()
}

func (s *Server) handleSessions(w http.ResponseWriter, r *http.Request) {
	limit := 50
	if q := r.URL.Query().Get("limit"); q != "" {
		if n, err := strconv.Atoi(q); err == nil && n > 0 {
			limit = n
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"sessions": s.store.ListSessions(limit),
	})
}

func (s *Server) handleSessionSubresource(w http.ResponseWriter, r *http.Request) {
	path := strings.TrimPrefix(r.URL.Path, "/api/sessions/")
	parts := strings.Split(strings.Trim(path, "/"), "/")
	if len(parts) == 0 || parts[0] == "" {
		writeJSONError(w, http.StatusNotFound, "session id required")
		return
	}
	sessionID := parts[0]

	if len(parts) == 1 && r.Method == http.MethodGet {
		sess, ok := s.store.GetSession(sessionID)
		if !ok {
			writeJSONError(w, http.StatusNotFound, "session not found")
			return
		}
		writeJSON(w, http.StatusOK, sess)
		return
	}

	if len(parts) == 3 && parts[1] == "branches" && r.Method == http.MethodPost {
		writeJSONError(w, http.StatusNotFound, "missing /prune action")
		return
	}
	if len(parts) == 4 && parts[1] == "branches" && parts[3] == "prune" && r.Method == http.MethodPost {
		branchID := parts[2]
		if s.orch == nil {
			writeJSONError(w, http.StatusServiceUnavailable, "orchestrator unavailable")
			return
		}
		ok := s.orch.Registry().PruneManual(sessionID, branchID)
		if !ok {
			writeJSONError(w, http.StatusConflict, "branch is no longer active or already finished")
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"pruned":     true,
			"session_id": sessionID,
			"branch_id":  branchID,
		})
		return
	}

	writeJSONError(w, http.StatusNotFound, "unknown session route")
}

func (s *Server) handlePolicy(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, s.policy.Get())
	case http.MethodPatch, http.MethodPut:
		var patch config.PolicyPatch
		if err := json.NewDecoder(r.Body).Decode(&patch); err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid policy JSON: "+err.Error())
			return
		}
		updated, err := s.policy.Update(patch)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if s.orch != nil && patch.PRMEndpoint != nil {
			s.orch.PRMScorer().SetEndpoint(updated.PRMEndpoint)
		}
		s.store.EmitEvent(rollout.LiveEvent{
			Type:      "policy_updated",
			Payload:   updated,
			Timestamp: time.Now().UTC(),
		})
		writeJSON(w, http.StatusOK, updated)
	default:
		writeJSONError(w, http.StatusMethodNotAllowed, "GET or PATCH required")
	}
}

func (s *Server) handleProbe(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "POST required")
		return
	}
	var payload struct {
		Prompt string `json:"prompt"`
		Model  string `json:"model"`
	}
	if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid JSON")
		return
	}
	model := payload.Model
	if model == "" {
		model = s.opts.DefaultModel
	}
	msgs := []gateway.Message{{Role: "user", Content: payload.Prompt}}
	assess := s.classifier.Assess(r.Context(), s.policy.Get(), r.Header.Get("Authorization"), model, msgs, payload.Prompt)
	writeJSON(w, http.StatusOK, assess)
}

func (s *Server) handlePlayground(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "POST required")
		return
	}
	if s.opts.ReadOnly || s.orch == nil || s.client == nil || s.client.BaseURL() == "" {
		writeJSONError(w, http.StatusServiceUnavailable, "no upstream configured for live execution")
		return
	}
	var payload struct {
		Prompt      string   `json:"prompt"`
		Model       string   `json:"model"`
		Temperature *float64 `json:"temperature,omitempty"`
	}
	if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid JSON")
		return
	}
	if strings.TrimSpace(payload.Prompt) == "" {
		writeJSONError(w, http.StatusBadRequest, "prompt cannot be empty")
		return
	}
	model := payload.Model
	if model == "" {
		model = s.opts.DefaultModel
	}
	req := gateway.ChatCompletionRequest{
		Model:       model,
		Messages:    []gateway.Message{{Role: "user", Content: payload.Prompt}},
		Temperature: payload.Temperature,
	}
	policy := s.policy.Get()
	assess := s.classifier.Assess(r.Context(), policy, r.Header.Get("Authorization"), model, req.Messages, payload.Prompt)
	res, err := s.orch.Execute(r.Context(), policy, assess, r.Header.Get("Authorization"), req, nil)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res.Session)
}

func (s *Server) handleBenchmark(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "POST required")
		return
	}
	if s.opts.ReadOnly || s.orch == nil || s.client == nil || s.client.BaseURL() == "" {
		writeJSONError(w, http.StatusServiceUnavailable, "no upstream configured for benchmarking")
		return
	}
	var payload struct {
		DatasetPath string `json:"dataset_path"`
		Sweep       *bool  `json:"sweep,omitempty"`
	}
	_ = json.NewDecoder(r.Body).Decode(&payload)

	dataset := payload.DatasetPath
	if dataset == "" {
		dataset = s.opts.DatasetPath
	}
	if dataset == "" {
		dataset = "./evals/mixed_reasoning.jsonl"
	}
	if _, err := os.Stat(dataset); err != nil {
		writeJSONError(w, http.StatusBadRequest, "dataset not found: "+dataset)
		return
	}

	items, err := bench.LoadDataset(dataset)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	includeSweep := true
	if payload.Sweep != nil {
		includeSweep = *payload.Sweep
	}
	ctx, cancel := context.WithTimeout(r.Context(), 120*time.Second)
	defer cancel()

	report, err := bench.Run(ctx, s.client, s.classifier, s.orch, s.policy.Get(), s.opts.DefaultModel, items, includeSweep)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, err.Error())
		return
	}
	s.store.SetParetoPoints(report.ParetoFrontier)
	writeJSON(w, http.StatusOK, report)
}

func (s *Server) handlePareto(w http.ResponseWriter, r *http.Request) {
	pts := s.store.GetParetoPoints()
	source := "benchmark"
	if len(pts) == 0 {
		pts = metrics.DeriveLiveSessionPoints(s.store.ListSessions(100))
		source = "live_sessions"
	}
	if pts == nil {
		pts = []metrics.ParetoPoint{}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"source": source,
		"points": pts,
	})
}

func (s *Server) handleSSEEvents(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeJSONError(w, http.StatusInternalServerError, "streaming unsupported")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	ch := s.store.Subscribe()
	defer s.store.Unsubscribe(ch)

	_, _ = fmt.Fprint(w, "event: ready\ndata: {\"status\":\"connected\"}\n\n")
	flusher.Flush()

	heartbeat := time.NewTicker(15 * time.Second)
	defer heartbeat.Stop()

	for {
		select {
		case <-r.Context().Done():
			return
		case <-heartbeat.C:
			_, _ = fmt.Fprint(w, ": heartbeat\n\n")
			flusher.Flush()
		case ev, open := <-ch:
			if !open {
				return
			}
			b, err := json.Marshal(ev)
			if err != nil {
				continue
			}
			_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", ev.Type, b)
			flusher.Flush()
		}
	}
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    "thinkscale_error",
		},
	})
}
