package rollout

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"go/parser"
	"go/token"
	"math"
	"net/http"
	"strings"
	"time"
)

// PRMScore captures the step-level evaluation output from the Process Reward Model.
type PRMScore struct {
	Score       float64
	Reason      string
	MathChecked int
	MathFailed  int
}

// PRMScorer evaluates discrete reasoning steps using deterministic symbolic,
// modular arithmetic, code/JSON syntax checks, and an optional remote PRM endpoint.
type PRMScorer struct {
	endpoint   string
	httpClient *http.Client
}

// NewPRMScorer creates a PRMScorer; endpoint may be empty for pure local Go verification.
func NewPRMScorer(endpoint string) *PRMScorer {
	return &PRMScorer{
		endpoint: strings.TrimSpace(endpoint),
		httpClient: &http.Client{
			Timeout: 300 * time.Millisecond,
		},
	}
}

// SetEndpoint updates the optional external PRM scoring endpoint.
func (p *PRMScorer) SetEndpoint(endpoint string) {
	p.endpoint = strings.TrimSpace(endpoint)
}

// ScoreStep computes r_t in [0.05, 0.99] for a candidate reasoning step given prior steps.
func (p *PRMScorer) ScoreStep(ctx context.Context, prompt string, prevSteps []StepNode, stepText string) PRMScore {
	trimmed := strings.TrimSpace(stepText)
	if trimmed == "" {
		return PRMScore{Score: 0.40, Reason: "empty step"}
	}

	score := 0.86
	reasons := make([]string, 0, 4)

	// 1. Arithmetic, modular congruence, and cross-step symbolic substitution check.
	priorVars := CollectAssignments(prevSteps)
	eq := VerifyStepEquationsWithVars(trimmed, priorVars)
	if eq.Failed > 0 {
		score = 0.14
		reasons = append(reasons, eq.Details)
	} else if eq.Passed > 0 {
		score += 0.08
		reasons = append(reasons, fmt.Sprintf("verified %d equation(s)", eq.Passed))
	}

	// 2. Embedded JSON or Go code-block syntax check.
	if synErr := checkEmbeddedCodeSyntax(trimmed); synErr != "" {
		score = math.Min(score, 0.22)
		reasons = append(reasons, synErr)
	}

	// 3. Degenerate repetition / loop check against prior steps.
	maxSim := 0.0
	for _, prev := range prevSteps {
		sim := tokenJaccard(trimmed, prev.Content)
		if sim > maxSim {
			maxSim = sim
		}
	}
	if maxSim >= 0.82 {
		score = math.Min(score, 0.18)
		reasons = append(reasons, fmt.Sprintf("repetition loop (similarity %.2f)", maxSim))
	} else if maxSim >= 0.65 {
		score -= 0.22
		reasons = append(reasons, "high overlap with prior step")
	}

	// 4. Contradiction / hallucination / runaway hedge detection.
	lower := strings.ToLower(trimmed)
	if strings.Contains(lower, "contradicts") || strings.Contains(lower, "impossible result") || strings.Contains(lower, "made an error") || strings.Contains(lower, "let me restart") {
		score = math.Min(score, 0.42)
		reasons = append(reasons, "self-contradiction or backtrack marker")
	}
	if strings.Contains(lower, "i cannot solve") || strings.Contains(lower, "as an ai") {
		score = math.Min(score, 0.15)
		reasons = append(reasons, "refusal or meta-hallucination")
	}

	// 5. Delimiter / code-block structural balance.
	if !delimitersBalanced(trimmed) {
		score -= 0.14
		reasons = append(reasons, "unbalanced delimiters")
	}

	// 6. Optional external PRM server blend.
	if p != nil && p.endpoint != "" {
		if ext, ok := p.queryExternalPRM(ctx, prompt, prevSteps, trimmed); ok {
			score = 0.5*score + 0.5*ext
			reasons = append(reasons, "blended external PRM")
		}
	}

	if score < 0.05 {
		score = 0.05
	} else if score > 0.99 {
		score = 0.99
	}
	if len(reasons) == 0 {
		reasons = append(reasons, "consistent derivation step")
	}
	return PRMScore{
		Score:       math.Round(score*1000) / 1000,
		Reason:      strings.Join(reasons, "; "),
		MathChecked: eq.Checked,
		MathFailed:  eq.Failed,
	}
}

// ValidateAnswerJSON verifies whether an answer string contains valid JSON when
// response_format requires structured output.
func ValidateAnswerJSON(answer string) bool {
	s := strings.TrimSpace(answer)
	if s == "" {
		return false
	}
	// Strip optional ```json ... ``` wrapper
	if strings.HasPrefix(s, "```") {
		if nl := strings.IndexByte(s, '\n'); nl >= 0 {
			s = s[nl+1:]
		}
		if end := strings.LastIndex(s, "```"); end >= 0 {
			s = s[:end]
		}
		s = strings.TrimSpace(s)
	}
	return json.Valid([]byte(s))
}

func checkEmbeddedCodeSyntax(step string) string {
	idx := 0
	for {
		start := strings.Index(step[idx:], "```")
		if start < 0 {
			return ""
		}
		start += idx + 3
		nl := strings.IndexByte(step[start:], '\n')
		if nl < 0 {
			return ""
		}
		lang := strings.ToLower(strings.TrimSpace(step[start : start+nl]))
		bodyStart := start + nl + 1
		end := strings.Index(step[bodyStart:], "```")
		if end < 0 {
			return ""
		}
		code := strings.TrimSpace(step[bodyStart : bodyStart+end])
		idx = bodyStart + end + 3

		switch lang {
		case "json":
			if code != "" && !json.Valid([]byte(code)) {
				return "invalid JSON block syntax"
			}
		case "go", "golang":
			if strings.Contains(code, "package ") {
				fset := token.NewFileSet()
				if _, err := parser.ParseFile(fset, "snippet.go", code, 0); err != nil {
					return "Go syntax error: " + err.Error()
				}
			}
		}
	}
}

func (p *PRMScorer) queryExternalPRM(ctx context.Context, prompt string, prev []StepNode, step string) (float64, bool) {
	history := make([]string, 0, len(prev))
	for _, s := range prev {
		history = append(history, s.Content)
	}
	body, err := json.Marshal(map[string]any{
		"prompt":   prompt,
		"previous": history,
		"step":     step,
	})
	if err != nil {
		return 0, false
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.endpoint, bytes.NewReader(body))
	if err != nil {
		return 0, false
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := p.httpClient.Do(req)
	if err != nil || resp.StatusCode < 200 || resp.StatusCode >= 300 {
		if resp != nil {
			resp.Body.Close()
		}
		return 0, false
	}
	defer resp.Body.Close()

	var out struct {
		Score float64 `json:"score"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return 0, false
	}
	if out.Score < 0 || out.Score > 1 {
		return 0, false
	}
	return out.Score, true
}

// StepSegmenter buffers streaming thinking tokens and flushes discrete steps at logical
// boundaries (double newlines or step markers like "Step 2:", "Therefore,").
type StepSegmenter struct {
	buf strings.Builder
}

// Feed appends streaming text and returns zero or more complete step strings.
func (s *StepSegmenter) Feed(delta string) []string {
	if delta == "" {
		return nil
	}
	s.buf.WriteString(delta)
	var out []string
	for {
		cur := s.buf.String()
		if idx := strings.Index(cur, "\n\n"); idx >= 0 {
			step := strings.TrimSpace(cur[:idx])
			rest := cur[idx+2:]
			s.buf.Reset()
			s.buf.WriteString(rest)
			if step != "" {
				out = append(out, step)
			}
			continue
		}
		if idx := findStepMarkerBoundary(cur); idx > 0 {
			step := strings.TrimSpace(cur[:idx])
			rest := cur[idx:]
			s.buf.Reset()
			s.buf.WriteString(rest)
			if step != "" {
				out = append(out, step)
			}
			continue
		}
		break
	}
	return out
}

// Flush emits any remaining buffered reasoning text as a final step.
func (s *StepSegmenter) Flush() string {
	rem := strings.TrimSpace(s.buf.String())
	s.buf.Reset()
	return rem
}

func findStepMarkerBoundary(text string) int {
	markers := []string{"\nStep ", "\nTherefore,", "\nCheck:", "\nVerify:"}
	best := -1
	for _, m := range markers {
		idx := strings.Index(text, m)
		if idx > 24 && (best == -1 || idx < best) {
			best = idx + 1
		}
	}
	return best
}

func tokenJaccard(a, b string) float64 {
	ta := wordSet(a)
	tb := wordSet(b)
	if len(ta) == 0 || len(tb) == 0 {
		return 0
	}
	inter := 0
	for k := range ta {
		if _, ok := tb[k]; ok {
			inter++
		}
	}
	union := len(ta) + len(tb) - inter
	if union == 0 {
		return 0
	}
	return float64(inter) / float64(union)
}

func wordSet(s string) map[string]struct{} {
	fields := strings.Fields(strings.ToLower(s))
	set := make(map[string]struct{}, len(fields))
	for _, f := range fields {
		f = strings.Trim(f, ".,:;!?()[]{}\"'`")
		if len(f) > 1 {
			set[f] = struct{}{}
		}
	}
	return set
}

func delimitersBalanced(s string) bool {
	if strings.Count(s, "```")%2 != 0 {
		return false
	}
	paren, brack, brace := 0, 0, 0
	for _, r := range s {
		switch r {
		case '(':
			paren++
		case ')':
			paren--
		case '[':
			brack++
		case ']':
			brack--
		case '{':
			brace++
		case '}':
			brace--
		}
		if paren < -1 || brack < -1 || brace < -1 {
			return false
		}
	}
	return math.Abs(float64(paren)) <= 1 && math.Abs(float64(brack)) <= 1 && math.Abs(float64(brace)) <= 1
}
