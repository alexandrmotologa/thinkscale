package bench

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"
	"time"

	"github.com/alexandrmotologa/thinkscale/pkg/config"
	"github.com/alexandrmotologa/thinkscale/pkg/gateway"
	"github.com/alexandrmotologa/thinkscale/pkg/hardness"
	"github.com/alexandrmotologa/thinkscale/pkg/metrics"
	"github.com/alexandrmotologa/thinkscale/pkg/rollout"
)

// Item represents one prompt and ground-truth answer from a JSONL benchmark file.
type Item struct {
	ID         string `json:"id"`
	Category   string `json:"category"`
	Difficulty string `json:"difficulty"`
	Prompt     string `json:"prompt"`
	Answer     string `json:"answer"`
}

// ItemResult records baseline vs thinkscale outcome for one dataset item.
type ItemResult struct {
	ID               string  `json:"id"`
	Category         string  `json:"category"`
	Difficulty       string  `json:"difficulty"`
	Hardness         float64 `json:"hardness"`
	Strategy         string  `json:"strategy"`
	Budget           int     `json:"budget"`
	BaselineCorrect  bool    `json:"baseline_correct"`
	BaselineTokens   int     `json:"baseline_tokens"`
	ThinkscaleCorrect bool   `json:"thinkscale_correct"`
	ThinkscaleTokens int     `json:"thinkscale_tokens"`
	SavedTokens      int     `json:"saved_tokens"`
	RoutingMs        float64 `json:"routing_ms"`
	PrunedBranches   int     `json:"pruned_branches"`
	ConsensusReached bool    `json:"consensus_reached"`
	PredictedAnswer  string  `json:"predicted_answer"`
	ExpectedAnswer   string  `json:"expected_answer"`
}

// Report summarizes a complete benchmark comparison and Pareto sweep.
type Report struct {
	Model                  string                `json:"model"`
	DatasetCount           int                   `json:"dataset_count"`
	BaselineAccuracyPct    float64               `json:"baseline_accuracy_pct"`
	ThinkscaleAccuracyPct  float64               `json:"thinkscale_accuracy_pct"`
	AccuracyDeltaPct       float64               `json:"accuracy_delta_pct"`
	BaselineReasoningToks  int                   `json:"baseline_reasoning_tokens"`
	ThinkscaleReasoningToks int                  `json:"thinkscale_reasoning_tokens"`
	TokenReductionPct      float64               `json:"token_reduction_pct"`
	AvgRoutingMs           float64               `json:"avg_routing_ms"`
	TotalPrunedBranches    int                   `json:"total_pruned_branches"`
	TotalConsensusExits    int                   `json:"total_consensus_exits"`
	ParetoFrontier         []metrics.ParetoPoint `json:"pareto_frontier"`
	Items                  []ItemResult          `json:"items"`
	GeneratedAt            time.Time             `json:"generated_at"`
}

// LoadDataset reads a JSONL evaluation file into memory.
func LoadDataset(path string) ([]Item, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open dataset %s: %w", path, err)
	}
	defer f.Close()

	var items []Item
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 16*1024), 1024*1024)
	lineNo := 0
	for scanner.Scan() {
		lineNo++
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		var item Item
		if err := json.Unmarshal([]byte(line), &item); err != nil {
			return nil, fmt.Errorf("parse line %d: %w", lineNo, err)
		}
		if item.Prompt == "" {
			continue
		}
		items = append(items, item)
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if len(items) == 0 {
		return nil, fmt.Errorf("dataset %s contains zero items", path)
	}
	return items, nil
}

// Run executes baseline vs thinkscale evaluation across all dataset items and computes
// an empirical Pareto frontier across multiple operating regimes.
func Run(
	ctx context.Context,
	client *gateway.Client,
	classifier *hardness.Classifier,
	orch *rollout.Orchestrator,
	policy config.Policy,
	model string,
	items []Item,
	includeSweep bool,
) (*Report, error) {
	if len(items) == 0 {
		return nil, fmt.Errorf("empty benchmark dataset")
	}

	report := &Report{
		Model:        model,
		DatasetCount: len(items),
		Items:        make([]ItemResult, 0, len(items)),
		GeneratedAt:  time.Now().UTC(),
	}
	ctx = rollout.WithBypassCache(ctx)

	var baseCorrect, tsCorrect int
	var baseToksTotal, tsToksTotal int
	var routingSum float64

	for _, item := range items {
		req := gateway.ChatCompletionRequest{
			Model:    model,
			Messages: []gateway.Message{{Role: "user", Content: item.Prompt}},
		}

		// 1. Baseline single greedy pass with static MaxBudget (no hardness scaling).
		baseReq := req
		maxCap := policy.MaxBudget
		baseReq.MaxCompletionTokens = &maxCap
		temp := 0.2
		baseReq.Temperature = &temp

		baseResp, err := client.CompleteOnce(ctx, "", baseReq)
		var baseAns string
		var baseToks int
		if err == nil && baseResp != nil && len(baseResp.Choices) > 0 {
			baseAns = baseResp.Choices[0].Message.TextContent()
			if baseResp.Usage.CompletionTokensDetails != nil && baseResp.Usage.CompletionTokensDetails.ReasoningTokens > 0 {
				baseToks = baseResp.Usage.CompletionTokensDetails.ReasoningTokens
			} else {
				baseToks = baseResp.Usage.CompletionTokens
			}
		}
		bOK := rollout.AnswersMatch(baseAns, item.Answer)
		if bOK {
			baseCorrect++
		}
		baseToksTotal += baseToks

		// 2. thinkscale adaptive execution.
		assess := classifier.Assess(ctx, policy, "", model, req.Messages, item.Prompt)
		res, err := orch.Execute(ctx, policy, assess, "", req, nil)
		var tsAns string
		var tsToks, pruned int
		var cons bool
		if err == nil && res != nil {
			tsAns = res.Session.WinningAnswer
			tsToks = res.Session.ReasoningTokens
			pruned = res.Session.PrunedCount
			cons = res.Session.ConsensusReached
		}
		tOK := rollout.AnswersMatch(tsAns, item.Answer)
		if tOK {
			tsCorrect++
		}
		tsToksTotal += tsToks
		routingSum += assess.LatencyMs
		report.TotalPrunedBranches += pruned
		if cons {
			report.TotalConsensusExits++
		}

		saved := baseToks - tsToks
		if saved < 0 {
			saved = 0
		}
		report.Items = append(report.Items, ItemResult{
			ID:                item.ID,
			Category:          item.Category,
			Difficulty:        item.Difficulty,
			Hardness:          assess.Hardness,
			Strategy:          string(assess.Strategy),
			Budget:            assess.Budget,
			BaselineCorrect:   bOK,
			BaselineTokens:    baseToks,
			ThinkscaleCorrect: tOK,
			ThinkscaleTokens:  tsToks,
			SavedTokens:       saved,
			RoutingMs:         assess.LatencyMs,
			PrunedBranches:    pruned,
			ConsensusReached:  cons,
			PredictedAnswer:   rollout.ExtractCandidateAnswer(tsAns),
			ExpectedAnswer:    item.Answer,
		})
	}

	n := float64(len(items))
	report.BaselineAccuracyPct = round1(float64(baseCorrect) / n * 100)
	report.ThinkscaleAccuracyPct = round1(float64(tsCorrect) / n * 100)
	report.AccuracyDeltaPct = round1(report.ThinkscaleAccuracyPct - report.BaselineAccuracyPct)
	report.BaselineReasoningToks = baseToksTotal
	report.ThinkscaleReasoningToks = tsToksTotal
	if baseToksTotal > 0 {
		report.TokenReductionPct = round1(float64(baseToksTotal-tsToksTotal) / float64(baseToksTotal) * 100)
	}
	report.AvgRoutingMs = math.Round((routingSum/n)*1000) / 1000

	// Build empirical Pareto frontier from baseline + active policy + optional sweep regimes.
	points := []metrics.ParetoPoint{
		{
			Label:            "Baseline (Static MaxBudget)",
			Mode:             "baseline",
			AvgReasoningToks: round1(float64(baseToksTotal) / n),
			TokenSavingsPct:  0,
			AccuracyPct:      report.BaselineAccuracyPct,
		},
		{
			Label:            fmt.Sprintf("thinkscale (%s, N=%d)", policy.Strategy, policy.Rollouts),
			Mode:             string(policy.Strategy),
			Gamma:            policy.Gamma,
			PruneThreshold:   policy.PruneThreshold,
			AvgReasoningToks: round1(float64(tsToksTotal) / n),
			TokenSavingsPct:  report.TokenReductionPct,
			AccuracyPct:      report.ThinkscaleAccuracyPct,
		},
	}

	if includeSweep {
		regimes := []struct {
			label    string
			strategy config.Strategy
			gamma    float64
			prune    float64
			rollouts int
		}{
			{"Direct Pass-Through", config.StrategyDirect, 2.4, 0.25, 1},
			{"Balanced Adaptive", config.StrategyAdaptive, 1.8, 0.25, 1},
			{"Strict PRM MCTS", config.StrategyMCTS, 1.5, 0.40, 3},
		}
		for _, reg := range regimes {
			p := policy
			p.Strategy = reg.strategy
			p.Gamma = reg.gamma
			p.PruneThreshold = reg.prune
			p.Rollouts = reg.rollouts
			var rCorrect, rToks int
			var rLat float64
			for _, item := range items {
				req := gateway.ChatCompletionRequest{
					Model:    model,
					Messages: []gateway.Message{{Role: "user", Content: item.Prompt}},
				}
				assess := classifier.Assess(ctx, p, "", model, req.Messages, item.Prompt)
				res, err := orch.Execute(ctx, p, assess, "", req, nil)
				if err == nil && res != nil {
					rToks += res.Session.ReasoningTokens
					rLat += res.Session.TotalMs
					if rollout.AnswersMatch(res.Session.WinningAnswer, item.Answer) {
						rCorrect++
					}
				}
			}
			savePct := 0.0
			if baseToksTotal > 0 {
				savePct = round1(float64(baseToksTotal-rToks) / float64(baseToksTotal) * 100)
			}
			points = append(points, metrics.ParetoPoint{
				Label:            reg.label,
				Mode:             string(reg.strategy),
				Gamma:            reg.gamma,
				PruneThreshold:   reg.prune,
				AvgReasoningToks: round1(float64(rToks) / n),
				TokenSavingsPct:  savePct,
				AccuracyPct:      round1(float64(rCorrect) / n * 100),
				AvgLatencyMs:     round1(rLat / n),
			})
		}
	}

	report.ParetoFrontier = metrics.MarkParetoFrontier(points)
	return report, nil
}

func round1(v float64) float64 {
	return math.Round(v*10) / 10
}
