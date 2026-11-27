package config

import (
	"fmt"
	"strings"
	"sync"
)

// Strategy defines how thinkscale executes a request once hardness is known.
type Strategy string

const (
	StrategyAuto     Strategy = "auto"
	StrategyDirect   Strategy = "direct"
	StrategyAdaptive Strategy = "adaptive"
	StrategyBestOfN  Strategy = "best_of_n"
	StrategyMCTS     Strategy = "mcts"
)

// ForkMode controls how MCTS child rollouts seed surviving parent reasoning prefixes.
type ForkMode string

const (
	ForkModeAuto      ForkMode = "auto"
	ForkModeAssistant ForkMode = "assistant"
	ForkModePrompt    ForkMode = "prompt"
)

// ModelPrice stores per-1M token pricing for a specific upstream model ID.
type ModelPrice struct {
	InputPer1M  float64 `json:"input_per_1m"`
	OutputPer1M float64 `json:"output_per_1m"`
}

// Policy holds the live runtime configuration for hardness routing,
// dynamic reasoning budgets, PRM pruning, MCTS depth, caching, and FinOps pricing.
type Policy struct {
	MinBudget          int                   `json:"min_budget"`
	MaxBudget          int                   `json:"max_budget"`
	Gamma              float64               `json:"gamma"`
	TrivialThreshold   float64               `json:"trivial_threshold"`
	HardThreshold      float64               `json:"hard_threshold"`
	PruneThreshold     float64               `json:"prune_threshold"`
	ConsensusQuorum    float64               `json:"consensus_quorum"`
	Rollouts           int                   `json:"rollouts"`
	MaxDepth           int                   `json:"max_depth"`
	Strategy           Strategy              `json:"strategy"`
	ForkMode           ForkMode              `json:"fork_mode"`
	FastModel          string                `json:"fast_model,omitempty"`
	EnableBudgetCap    bool                  `json:"enable_budget_cap"`
	EnableLogprobProbe bool                  `json:"enable_logprob_probe"`
	StreamKeepAlive    bool                  `json:"stream_keep_alive"`
	CacheEnabled       bool                  `json:"cache_enabled"`
	CacheTTLSeconds    int                   `json:"cache_ttl_seconds"`
	CacheMaxEntries    int                   `json:"cache_max_entries"`
	PRMEndpoint        string                `json:"prm_endpoint,omitempty"`
	InputCostPer1M     float64               `json:"input_cost_per_1m"`
	OutputCostPer1M    float64               `json:"output_cost_per_1m"`
	ModelPricing       map[string]ModelPrice `json:"model_pricing,omitempty"`
}

// DefaultPolicy returns calibrated production defaults matching MASTER_PLAN.md.
func DefaultPolicy() Policy {
	return Policy{
		MinBudget:          256,
		MaxBudget:          16384,
		Gamma:              1.8,
		TrivialThreshold:   0.35,
		HardThreshold:      0.70,
		PruneThreshold:     0.25,
		ConsensusQuorum:    0.60,
		Rollouts:           3,
		MaxDepth:           2,
		Strategy:           StrategyAuto,
		ForkMode:           ForkModeAuto,
		EnableBudgetCap:    true,
		EnableLogprobProbe: false,
		StreamKeepAlive:    true,
		CacheEnabled:       true,
		CacheTTLSeconds:    300,
		CacheMaxEntries:    512,
		InputCostPer1M:     0.55,
		OutputCostPer1M:    2.19,
		ModelPricing: map[string]ModelPrice{
			"deepseek-reasoner": {InputPer1M: 0.55, OutputPer1M: 2.19},
			"deepseek-chat":     {InputPer1M: 0.27, OutputPer1M: 1.10},
			"o3-mini":           {InputPer1M: 1.10, OutputPer1M: 4.40},
			"gpt-4o-mini":       {InputPer1M: 0.15, OutputPer1M: 0.60},
		},
	}
}

// PolicyPatch supports partial runtime updates via PATCH /api/policy or HTTP headers.
type PolicyPatch struct {
	MinBudget          *int      `json:"min_budget,omitempty"`
	MaxBudget          *int      `json:"max_budget,omitempty"`
	Gamma              *float64  `json:"gamma,omitempty"`
	TrivialThreshold   *float64  `json:"trivial_threshold,omitempty"`
	HardThreshold      *float64  `json:"hard_threshold,omitempty"`
	PruneThreshold     *float64  `json:"prune_threshold,omitempty"`
	ConsensusQuorum    *float64  `json:"consensus_quorum,omitempty"`
	Rollouts           *int      `json:"rollouts,omitempty"`
	MaxDepth           *int      `json:"max_depth,omitempty"`
	Strategy           *Strategy `json:"strategy,omitempty"`
	ForkMode           *ForkMode `json:"fork_mode,omitempty"`
	FastModel          *string   `json:"fast_model,omitempty"`
	EnableBudgetCap    *bool     `json:"enable_budget_cap,omitempty"`
	EnableLogprobProbe *bool     `json:"enable_logprob_probe,omitempty"`
	StreamKeepAlive    *bool     `json:"stream_keep_alive,omitempty"`
	CacheEnabled       *bool     `json:"cache_enabled,omitempty"`
	CacheTTLSeconds    *int      `json:"cache_ttl_seconds,omitempty"`
	CacheMaxEntries    *int      `json:"cache_max_entries,omitempty"`
	PRMEndpoint        *string   `json:"prm_endpoint,omitempty"`
	InputCostPer1M     *float64  `json:"input_cost_per_1m,omitempty"`
	OutputCostPer1M    *float64  `json:"output_cost_per_1m,omitempty"`
}

// EffectiveCosts returns (inputPer1M, outputPer1M) for a given model name,
// falling back to default policy pricing when no model-specific entry exists.
func (p Policy) EffectiveCosts(model string) (float64, float64) {
	if mp, ok := p.ModelPricing[strings.ToLower(strings.TrimSpace(model))]; ok {
		return mp.InputPer1M, mp.OutputPer1M
	}
	return p.InputCostPer1M, p.OutputCostPer1M
}

// Validate checks bounds and invariants on a Policy.
func (p Policy) Validate() error {
	if p.MinBudget < 16 {
		return fmt.Errorf("min_budget must be >= 16, got %d", p.MinBudget)
	}
	if p.MaxBudget < p.MinBudget {
		return fmt.Errorf("max_budget (%d) must be >= min_budget (%d)", p.MaxBudget, p.MinBudget)
	}
	if p.Gamma < 0.2 || p.Gamma > 5.0 {
		return fmt.Errorf("gamma must be in [0.2, 5.0], got %.2f", p.Gamma)
	}
	if p.TrivialThreshold < 0.05 || p.TrivialThreshold > 0.85 {
		return fmt.Errorf("trivial_threshold must be in [0.05, 0.85], got %.2f", p.TrivialThreshold)
	}
	if p.HardThreshold <= p.TrivialThreshold || p.HardThreshold > 0.98 {
		return fmt.Errorf("hard_threshold must be > trivial_threshold and <= 0.98, got %.2f", p.HardThreshold)
	}
	if p.PruneThreshold < 0.01 || p.PruneThreshold > 0.95 {
		return fmt.Errorf("prune_threshold must be in [0.01, 0.95], got %.2f", p.PruneThreshold)
	}
	if p.ConsensusQuorum < 0.34 || p.ConsensusQuorum > 1.0 {
		return fmt.Errorf("consensus_quorum must be in [0.34, 1.0], got %.2f", p.ConsensusQuorum)
	}
	if p.Rollouts < 1 || p.Rollouts > 16 {
		return fmt.Errorf("rollouts must be in [1, 16], got %d", p.Rollouts)
	}
	if p.MaxDepth < 0 || p.MaxDepth > 5 {
		return fmt.Errorf("max_depth must be in [0, 5], got %d", p.MaxDepth)
	}
	switch p.Strategy {
	case StrategyAuto, StrategyDirect, StrategyAdaptive, StrategyBestOfN, StrategyMCTS:
	default:
		return fmt.Errorf("unsupported strategy %q", p.Strategy)
	}
	switch p.ForkMode {
	case "", ForkModeAuto, ForkModeAssistant, ForkModePrompt:
	default:
		return fmt.Errorf("unsupported fork_mode %q", p.ForkMode)
	}
	if p.CacheTTLSeconds < 0 || p.CacheMaxEntries < 0 {
		return fmt.Errorf("cache bounds must be non-negative")
	}
	if p.InputCostPer1M < 0 || p.OutputCostPer1M < 0 {
		return fmt.Errorf("token costs must be non-negative")
	}
	return nil
}

// ApplyPatch returns a validated copy of Policy with patch fields applied.
func (p Policy) ApplyPatch(patch PolicyPatch) (Policy, error) {
	next := p
	if patch.MinBudget != nil {
		next.MinBudget = *patch.MinBudget
	}
	if patch.MaxBudget != nil {
		next.MaxBudget = *patch.MaxBudget
	}
	if patch.Gamma != nil {
		next.Gamma = *patch.Gamma
	}
	if patch.TrivialThreshold != nil {
		next.TrivialThreshold = *patch.TrivialThreshold
	}
	if patch.HardThreshold != nil {
		next.HardThreshold = *patch.HardThreshold
	}
	if patch.PruneThreshold != nil {
		next.PruneThreshold = *patch.PruneThreshold
	}
	if patch.ConsensusQuorum != nil {
		next.ConsensusQuorum = *patch.ConsensusQuorum
	}
	if patch.Rollouts != nil {
		next.Rollouts = *patch.Rollouts
	}
	if patch.MaxDepth != nil {
		next.MaxDepth = *patch.MaxDepth
	}
	if patch.Strategy != nil {
		next.Strategy = Strategy(strings.ToLower(strings.TrimSpace(string(*patch.Strategy))))
	}
	if patch.ForkMode != nil {
		next.ForkMode = ForkMode(strings.ToLower(strings.TrimSpace(string(*patch.ForkMode))))
	}
	if patch.FastModel != nil {
		next.FastModel = strings.TrimSpace(*patch.FastModel)
	}
	if patch.EnableBudgetCap != nil {
		next.EnableBudgetCap = *patch.EnableBudgetCap
	}
	if patch.EnableLogprobProbe != nil {
		next.EnableLogprobProbe = *patch.EnableLogprobProbe
	}
	if patch.StreamKeepAlive != nil {
		next.StreamKeepAlive = *patch.StreamKeepAlive
	}
	if patch.CacheEnabled != nil {
		next.CacheEnabled = *patch.CacheEnabled
	}
	if patch.CacheTTLSeconds != nil {
		next.CacheTTLSeconds = *patch.CacheTTLSeconds
	}
	if patch.CacheMaxEntries != nil {
		next.CacheMaxEntries = *patch.CacheMaxEntries
	}
	if patch.PRMEndpoint != nil {
		next.PRMEndpoint = strings.TrimSpace(*patch.PRMEndpoint)
	}
	if patch.InputCostPer1M != nil {
		next.InputCostPer1M = *patch.InputCostPer1M
	}
	if patch.OutputCostPer1M != nil {
		next.OutputCostPer1M = *patch.OutputCostPer1M
	}
	if err := next.Validate(); err != nil {
		return p, err
	}
	return next, nil
}

// PolicyStore provides concurrent read/write access to the active Policy.
type PolicyStore struct {
	mu     sync.RWMutex
	policy Policy
}

// NewPolicyStore initializes a store with a validated Policy.
func NewPolicyStore(initial Policy) (*PolicyStore, error) {
	if err := initial.Validate(); err != nil {
		return nil, err
	}
	return &PolicyStore{policy: initial}, nil
}

// Get returns a value copy of the current policy.
func (s *PolicyStore) Get() Policy {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.policy
}

// Update applies a partial patch atomically after validation.
func (s *PolicyStore) Update(patch PolicyPatch) (Policy, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	next, err := s.policy.ApplyPatch(patch)
	if err != nil {
		return s.policy, err
	}
	s.policy = next
	return next, nil
}
