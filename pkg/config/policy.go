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

// Policy holds the live runtime configuration for hardness routing,
// dynamic reasoning budgets, PRM pruning, and early-exit consensus.
type Policy struct {
	MinBudget          int      `json:"min_budget"`
	MaxBudget          int      `json:"max_budget"`
	Gamma              float64  `json:"gamma"`
	TrivialThreshold   float64  `json:"trivial_threshold"`
	HardThreshold      float64  `json:"hard_threshold"`
	PruneThreshold     float64  `json:"prune_threshold"`
	ConsensusQuorum    float64  `json:"consensus_quorum"`
	Rollouts           int      `json:"rollouts"`
	Strategy           Strategy `json:"strategy"`
	EnableBudgetCap    bool     `json:"enable_budget_cap"`
	EnableLogprobProbe bool     `json:"enable_logprob_probe"`
	PRMEndpoint        string   `json:"prm_endpoint,omitempty"`
	InputCostPer1M     float64  `json:"input_cost_per_1m"`
	OutputCostPer1M    float64  `json:"output_cost_per_1m"`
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
		Strategy:           StrategyAuto,
		EnableBudgetCap:    true,
		EnableLogprobProbe: false,
		InputCostPer1M:     0.55,
		OutputCostPer1M:    2.19,
	}
}

// PolicyPatch supports partial runtime updates via PATCH /api/policy.
type PolicyPatch struct {
	MinBudget          *int      `json:"min_budget,omitempty"`
	MaxBudget          *int      `json:"max_budget,omitempty"`
	Gamma              *float64  `json:"gamma,omitempty"`
	TrivialThreshold   *float64  `json:"trivial_threshold,omitempty"`
	HardThreshold      *float64  `json:"hard_threshold,omitempty"`
	PruneThreshold     *float64  `json:"prune_threshold,omitempty"`
	ConsensusQuorum    *float64  `json:"consensus_quorum,omitempty"`
	Rollouts           *int      `json:"rollouts,omitempty"`
	Strategy           *Strategy `json:"strategy,omitempty"`
	EnableBudgetCap    *bool     `json:"enable_budget_cap,omitempty"`
	EnableLogprobProbe *bool     `json:"enable_logprob_probe,omitempty"`
	PRMEndpoint        *string   `json:"prm_endpoint,omitempty"`
	InputCostPer1M     *float64  `json:"input_cost_per_1m,omitempty"`
	OutputCostPer1M    *float64  `json:"output_cost_per_1m,omitempty"`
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
	switch p.Strategy {
	case StrategyAuto, StrategyDirect, StrategyAdaptive, StrategyBestOfN, StrategyMCTS:
	default:
		return fmt.Errorf("unsupported strategy %q", p.Strategy)
	}
	if p.InputCostPer1M < 0 || p.OutputCostPer1M < 0 {
		return fmt.Errorf("token costs must be non-negative")
	}
	return nil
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

	next := s.policy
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
	if patch.Strategy != nil {
		next.Strategy = Strategy(strings.ToLower(strings.TrimSpace(string(*patch.Strategy))))
	}
	if patch.EnableBudgetCap != nil {
		next.EnableBudgetCap = *patch.EnableBudgetCap
	}
	if patch.EnableLogprobProbe != nil {
		next.EnableLogprobProbe = *patch.EnableLogprobProbe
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
		return s.policy, err
	}
	s.policy = next
	return next, nil
}
