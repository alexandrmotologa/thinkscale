package metrics

import (
	"math"

	"github.com/alexandrmotologa/thinkscale/pkg/rollout"
)

// ParetoPoint represents one empirical operating point on the cost vs. accuracy frontier.
type ParetoPoint struct {
	Label            string  `json:"label"`
	Mode             string  `json:"mode"`
	Gamma            float64 `json:"gamma,omitempty"`
	PruneThreshold   float64 `json:"prune_threshold,omitempty"`
	AvgReasoningToks float64 `json:"avg_reasoning_tokens"`
	TokenSavingsPct  float64 `json:"token_savings_pct"`
	AccuracyPct      float64 `json:"accuracy_pct"`
	AvgLatencyMs     float64 `json:"avg_latency_ms"`
	IsParetoOptimal  bool    `json:"is_pareto_optimal"`
}

// MarkParetoFrontier flags non-dominated points (higher accuracy and higher token savings).
func MarkParetoFrontier(points []ParetoPoint) []ParetoPoint {
	out := make([]ParetoPoint, len(points))
	copy(out, points)
	for i := range out {
		dominated := false
		for j := range out {
			if i == j {
				continue
			}
			betterOrEqAcc := out[j].AccuracyPct >= out[i].AccuracyPct
			betterOrEqSave := out[j].TokenSavingsPct >= out[i].TokenSavingsPct
			strictlyBetter := out[j].AccuracyPct > out[i].AccuracyPct || out[j].TokenSavingsPct > out[i].TokenSavingsPct
			if betterOrEqAcc && betterOrEqSave && strictlyBetter {
				dominated = true
				break
			}
		}
		out[i].IsParetoOptimal = !dominated
	}
	return out
}

// DeriveLiveSessionPoints groups observed live sessions by strategy so the Cockpit
// always displays real runtime telemetry even before an offline benchmark sweep is run.
func DeriveLiveSessionPoints(sessions []*rollout.SessionTrace) []ParetoPoint {
	if len(sessions) == 0 {
		return nil
	}
	type agg struct {
		count    int
		reason   int
		saved    int
		baseline int
		latency  float64
		winnerOK int
	}
	byStrat := make(map[string]*agg)
	for _, s := range sessions {
		if s.Status != "completed" {
			continue
		}
		k := string(s.Strategy)
		a, ok := byStrat[k]
		if !ok {
			a = &agg{}
			byStrat[k] = a
		}
		a.count++
		a.reason += s.ReasoningTokens
		a.saved += s.SavedTokens
		a.baseline += s.ReasoningTokens + s.SavedTokens
		a.latency += s.TotalMs
		if s.WinningAnswer != "" {
			a.winnerOK++
		}
	}
	var pts []ParetoPoint
	for strat, a := range byStrat {
		if a.count == 0 {
			continue
		}
		savePct := 0.0
		if a.baseline > 0 {
			savePct = math.Round((float64(a.saved)/float64(a.baseline))*1000) / 10
		}
		// Compute mean cumulative confidence across winning branches as live proxy score.
		pts = append(pts, ParetoPoint{
			Label:            "live:" + strat,
			Mode:             strat,
			AvgReasoningToks: math.Round((float64(a.reason)/float64(a.count))*10) / 10,
			TokenSavingsPct:  savePct,
			AccuracyPct:      math.Round((float64(a.winnerOK)/float64(a.count))*1000) / 10,
			AvgLatencyMs:     math.Round((a.latency/float64(a.count))*10) / 10,
		})
	}
	return MarkParetoFrontier(pts)
}
