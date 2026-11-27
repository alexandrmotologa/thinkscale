package rollout

import (
	"strconv"
	"strings"
	"sync"
)

// ExtractCandidateAnswer extracts a concise candidate answer from an answer or thinking block.
func ExtractCandidateAnswer(text string) string {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return ""
	}

	// 1. Prefer LaTeX \boxed{...}
	if idx := strings.LastIndex(trimmed, `\boxed{`); idx >= 0 {
		if inner := extractBalancedBraces(trimmed[idx+len(`\boxed{`):]); inner != "" {
			return inner
		}
	}

	// 2. Check explicit Answer labels.
	lower := strings.ToLower(trimmed)
	for _, marker := range []string{"final answer:", "answer:", "result:", "therefore, the answer is", "the answer is"} {
		if idx := strings.LastIndex(lower, marker); idx >= 0 {
			after := strings.TrimSpace(trimmed[idx+len(marker):])
			if nl := strings.IndexByte(after, '\n'); nl >= 0 {
				after = after[:nl]
			}
			after = strings.TrimSpace(strings.Trim(after, ".*`\"'"))
			if after != "" {
				return after
			}
		}
	}

	// 3. Fall back to the last non-empty line trimmed.
	lines := strings.Split(trimmed, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if line != "" {
			if len(line) > 120 {
				return line[:120]
			}
			return line
		}
	}
	return ""
}

func extractBalancedBraces(s string) string {
	depth := 1
	for i, r := range s {
		switch r {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return strings.TrimSpace(s[:i])
			}
		}
	}
	return ""
}

// NormalizeAnswer canonicalizes numeric, LaTeX fraction, and whitespace variants
// for reliable invariant matching across rollouts and benchmark ground truth.
func NormalizeAnswer(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	// Unwrap boxed or labeled answer forms before numeric/text normalization.
	if strings.Contains(s, `\boxed{`) || strings.Contains(strings.ToLower(s), "answer:") || strings.Contains(strings.ToLower(s), "result:") {
		if ex := ExtractCandidateAnswer(s); ex != "" {
			s = ex
		}
	}
	s = strings.TrimPrefix(s, "$")
	s = strings.TrimSuffix(s, "$")
	s = strings.TrimSpace(s)
	s = strings.TrimRight(s, ".;,")
	s = strings.TrimSpace(s)

	// Convert simple \frac{a}{b} to decimal if numeric.
	if strings.HasPrefix(s, `\frac{`) {
		rest := strings.TrimPrefix(s, `\frac{`)
		num := extractBalancedBraces(rest)
		if num != "" {
			afterNum := strings.TrimPrefix(rest, num+"}")
			if strings.HasPrefix(afterNum, "{") {
				den := extractBalancedBraces(strings.TrimPrefix(afterNum, "{"))
				if nv, ok1 := EvalExpr(num); ok1 {
					if dv, ok2 := EvalExpr(den); ok2 && dv != 0 {
						s = strconv.FormatFloat(nv/dv, 'g', 10, 64)
					}
				}
			}
		}
	}

	// Normalize numeric strings (e.g. "72.0", "1,024", "49").
	noComma := strings.ReplaceAll(s, ",", "")
	if val, err := strconv.ParseFloat(noComma, 64); err == nil {
		return strconv.FormatFloat(val, 'g', 10, 64)
	}

	// Collapse internal whitespace and lowercase for textual comparison.
	fields := strings.Fields(strings.ToLower(s))
	return strings.Join(fields, " ")
}

// AnswersMatch returns true when two answers canonicalize to the same value,
// or when the ground truth answer appears cleanly inside a short final response.
func AnswersMatch(candidate, truth string) bool {
	nc := NormalizeAnswer(candidate)
	nt := NormalizeAnswer(truth)
	if nc == "" || nt == "" {
		return false
	}
	if nc == nt {
		return true
	}
	// Check extracted candidate if raw text was passed.
	ex := NormalizeAnswer(ExtractCandidateAnswer(candidate))
	if ex != "" && ex == nt {
		return true
	}
	return false
}

// ConsensusGate tracks candidate answers across N concurrent branches and signals
// early exit once quorum (count / N >= alpha) is met.
type ConsensusGate struct {
	mu      sync.Mutex
	total   int
	quorum  float64
	votes   map[string][]string // normalized answer -> branch IDs
	winner  string
	decided bool
}

// NewConsensusGate initializes a consensus quorum tracker.
func NewConsensusGate(totalRollouts int, quorum float64) *ConsensusGate {
	if totalRollouts < 1 {
		totalRollouts = 1
	}
	return &ConsensusGate{
		total:  totalRollouts,
		quorum: quorum,
		votes:  make(map[string][]string),
	}
}

// Record registers a branch's canonical candidate answer and reports whether
// early-exit quorum was just achieved.
func (g *ConsensusGate) Record(branchID, rawAnswer string) (reached bool, canonical string, ratio float64) {
	norm := NormalizeAnswer(rawAnswer)
	if norm == "" {
		return false, "", 0
	}

	g.mu.Lock()
	defer g.mu.Unlock()

	if g.decided {
		return true, g.winner, float64(len(g.votes[g.winner])) / float64(g.total)
	}

	for _, existing := range g.votes[norm] {
		if existing == branchID {
			ratio = float64(len(g.votes[norm])) / float64(g.total)
			return false, norm, ratio
		}
	}
	g.votes[norm] = append(g.votes[norm], branchID)
	ratio = float64(len(g.votes[norm])) / float64(g.total)
	if g.total >= 2 && ratio >= g.quorum {
		g.decided = true
		g.winner = norm
		return true, norm, ratio
	}
	return false, norm, ratio
}

// Winner returns whether quorum was reached, the canonical answer, and the branch IDs that voted for it.
func (g *ConsensusGate) Winner() (decided bool, canonical string, branchIDs []string, ratio float64) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if !g.decided {
		// Find plurality leader if any votes exist.
		bestAns := ""
		bestCount := 0
		for ans, ids := range g.votes {
			if len(ids) > bestCount {
				bestCount = len(ids)
				bestAns = ans
			}
		}
		if bestCount == 0 {
			return false, "", nil, 0
		}
		cp := append([]string(nil), g.votes[bestAns]...)
		return false, bestAns, cp, float64(bestCount) / float64(g.total)
	}
	cp := append([]string(nil), g.votes[g.winner]...)
	return true, g.winner, cp, float64(len(cp)) / float64(g.total)
}
