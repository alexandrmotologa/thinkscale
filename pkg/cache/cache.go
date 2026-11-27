package cache

import (
	"container/list"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/alexandrmotologa/thinkscale/pkg/config"
	"github.com/alexandrmotologa/thinkscale/pkg/gateway"
)

// Stats reports live deterministic reasoning cache efficiency.
type Stats struct {
	Hits    int64 `json:"hits"`
	Misses  int64 `json:"misses"`
	Entries int   `json:"entries"`
}

// Entry stores a cached completion response and its original reasoning token footprint.
type Entry struct {
	Key             string
	Response        gateway.ChatCompletionResponse
	ReasoningTokens int
	AnswerTokens    int
	Hardness        float64
	Strategy        config.Strategy
	ExpiresAt       time.Time
}

// ReasoningCache implements a bounded thread-safe LRU+TTL cache for deterministic
// prompt+policy completions.
type ReasoningCache struct {
	mu      sync.Mutex
	maxSize int
	ttl     time.Duration
	ll      *list.List
	items   map[string]*list.Element
	hits    int64
	misses  int64
}

// New initializes a ReasoningCache with maxSize entries and TTL.
func New(maxSize int, ttl time.Duration) *ReasoningCache {
	if maxSize <= 0 {
		maxSize = 512
	}
	if ttl <= 0 {
		ttl = 5 * time.Minute
	}
	return &ReasoningCache{
		maxSize: maxSize,
		ttl:     ttl,
		ll:      list.New(),
		items:   make(map[string]*list.Element, maxSize),
	}
}

// Configure updates capacity and TTL dynamically when runtime policy changes.
func (c *ReasoningCache) Configure(maxSize int, ttl time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if maxSize > 0 {
		c.maxSize = maxSize
	}
	if ttl > 0 {
		c.ttl = ttl
	}
	for c.ll.Len() > c.maxSize {
		c.evictOldestLocked()
	}
}

// BuildKey computes a canonical SHA-256 cache key across messages, target model,
// tools, response_format, and routing strategy.
func BuildKey(req gateway.ChatCompletionRequest, targetModel string, strat config.Strategy, budget int) string {
	h := sha256.New()
	fmt.Fprintf(h, "m=%s|s=%s|b=%d|", strings.TrimSpace(targetModel), strat, budget)
	for _, m := range req.Messages {
		norm := strings.Join(strings.Fields(strings.ToLower(m.TextContent())), " ")
		fmt.Fprintf(h, "%s:%s|", m.Role, norm)
	}
	if len(req.ResponseFormat) > 0 {
		h.Write(req.ResponseFormat)
	}
	if len(req.Tools) > 0 {
		if b, err := json.Marshal(req.Tools); err == nil {
			h.Write(b)
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

// Get retrieves a non-expired Entry from the cache and promotes it in LRU order.
func (c *ReasoningCache) Get(key string) (Entry, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	elem, ok := c.items[key]
	if !ok {
		c.misses++
		return Entry{}, false
	}
	ent := elem.Value.(Entry)
	if time.Now().After(ent.ExpiresAt) {
		c.ll.Remove(elem)
		delete(c.items, key)
		c.misses++
		return Entry{}, false
	}
	c.ll.MoveToFront(elem)
	c.hits++
	return ent, true
}

// Put stores or refreshes an Entry in the cache.
func (c *ReasoningCache) Put(key string, ent Entry) {
	c.mu.Lock()
	defer c.mu.Unlock()

	ent.Key = key
	ent.ExpiresAt = time.Now().Add(c.ttl)
	if elem, ok := c.items[key]; ok {
		elem.Value = ent
		c.ll.MoveToFront(elem)
		return
	}
	elem := c.ll.PushFront(ent)
	c.items[key] = elem
	for c.ll.Len() > c.maxSize {
		c.evictOldestLocked()
	}
}

// Stats returns live hit/miss/entry counts.
func (c *ReasoningCache) Stats() Stats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return Stats{
		Hits:    c.hits,
		Misses:  c.misses,
		Entries: c.ll.Len(),
	}
}

func (c *ReasoningCache) evictOldestLocked() {
	tail := c.ll.Back()
	if tail == nil {
		return
	}
	c.ll.Remove(tail)
	ent := tail.Value.(Entry)
	delete(c.items, ent.Key)
}
