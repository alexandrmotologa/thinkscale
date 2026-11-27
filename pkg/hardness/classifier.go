package hardness

import (
	"context"
	"math"
	"time"

	"github.com/alexandrmotologa/thinkscale/pkg/config"
	"github.com/alexandrmotologa/thinkscale/pkg/gateway"
)

// Assessment describes the complexity classification and allocated compute budget for a prompt.
type Assessment struct {
	Hardness        float64         `json:"hardness"`
	Budget          int             `json:"budget"`
	Strategy        config.Strategy `json:"strategy"`
	ReasoningEffort string          `json:"reasoning_effort"`
	Rollouts        int             `json:"rollouts"`
	LatencyMs       float64         `json:"latency_ms"`
	Features        Features        `json:"features"`
}

// Classifier evaluates query complexity and computes adaptive reasoning budgets.
type Classifier struct {
	client *gateway.Client
}

// NewClassifier creates a Classifier; client may be nil if logprob probing is disabled.
func NewClassifier(client *gateway.Client) *Classifier {
	return &Classifier{client: client}
}

// Assess evaluates prompt complexity and returns a full Assessment.
func (c *Classifier) Assess(ctx context.Context, policy config.Policy, incomingAuth, model string, messages []gateway.Message, prompt string) Assessment {
	start := time.Now()
	feat := ExtractFeatures(prompt)
	staticScore := scoreFeatures(feat)

	finalScore := staticScore
	if policy.EnableLogprobProbe && c != nil && c.client != nil && staticScore >= 0.30 && staticScore <= 0.65 && len(messages) > 0 {
		if ent, ok := ProbeEntropy(ctx, c.client, incomingAuth, model, messages); ok {
			feat.ProbeEntropy = ent
			feat.ProbeUsed = true
			finalScore = clamp01(0.75*staticScore + 0.25*ent)
		}
	}

	budget := AllocateBudget(policy, finalScore)
	strategy, effort, rollouts := routeDecision(policy, finalScore)

	elapsedMs := float64(time.Since(start).Microseconds()) / 1000.0
	return Assessment{
		Hardness:        round3(finalScore),
		Budget:          budget,
		Strategy:        strategy,
		ReasoningEffort: effort,
		Rollouts:        rollouts,
		LatencyMs:       round3(elapsedMs),
		Features:        feat,
	}
}

// scoreFeatures implements the calibrated logistic hardness model:
// H(Q) = sigmoid(w0 + w1*Constraint + w2*Symbolic + w3*Structural - w5*TrivialPrior).
func scoreFeatures(f Features) float64 {
	const (
		w0 = -0.85
		w1 = 2.60
		w2 = 2.15
		w3 = 1.15
		w5 = 1.65
	)
	z := w0 + w1*f.ConstraintScore + w2*f.SymbolicScore + w3*f.StructuralScore - w5*f.TrivialPrior
	return clamp01(1.0 / (1.0 + math.Exp(-z)))
}

// AllocateBudget applies the power-law allocation formula:
// B_reason(Q) = B_min + (B_max - B_min) * H(Q)^gamma.
func AllocateBudget(policy config.Policy, hardness float64) int {
	h := clamp01(hardness)
	span := float64(policy.MaxBudget - policy.MinBudget)
	raw := float64(policy.MinBudget) + span*math.Pow(h, policy.Gamma)
	budget := int(math.Round(raw))
	if budget < policy.MinBudget {
		return policy.MinBudget
	}
	if budget > policy.MaxBudget {
		return policy.MaxBudget
	}
	return budget
}

func routeDecision(policy config.Policy, hardness float64) (config.Strategy, string, int) {
	effort := "low"
	if hardness >= policy.HardThreshold {
		effort = "high"
	} else if hardness >= policy.TrivialThreshold {
		effort = "medium"
	}

	// Honor explicit strategy overrides when operator forces a mode.
	switch policy.Strategy {
	case config.StrategyDirect:
		return config.StrategyDirect, effort, 1
	case config.StrategyAdaptive:
		return config.StrategyAdaptive, effort, 1
	case config.StrategyBestOfN:
		n := policy.Rollouts
		if hardness < policy.TrivialThreshold {
			n = 1
		}
		return config.StrategyBestOfN, effort, n
	case config.StrategyMCTS:
		if hardness < policy.TrivialThreshold {
			return config.StrategyDirect, "low", 1
		}
		return config.StrategyMCTS, effort, policy.Rollouts
	default:
		// StrategyAuto selects tier dynamically from calibrated thresholds.
		if hardness < policy.TrivialThreshold {
			return config.StrategyDirect, "low", 1
		}
		if hardness < policy.HardThreshold {
			return config.StrategyAdaptive, "medium", 1
		}
		n := policy.Rollouts
		if n < 2 {
			n = 2
		}
		return config.StrategyMCTS, "high", n
	}
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func round3(v float64) float64 {
	return math.Round(v*1000) / 1000
}
