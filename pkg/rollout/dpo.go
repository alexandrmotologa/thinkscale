package rollout

import (
	"encoding/json"
	"io"
	"strings"
)

// DPOPair represents one preference-learning / PRM training pair automatically mined
// from a multi-path thinkscale session (winning trajectory vs. pruned/rejected trajectory).
type DPOPair struct {
	SessionID         string  `json:"session_id"`
	Model             string  `json:"model"`
	Hardness          float64 `json:"hardness"`
	Prompt            string  `json:"prompt"`
	ChosenReasoning   string  `json:"chosen_reasoning"`
	ChosenAnswer      string  `json:"chosen_answer"`
	ChosenScore       float64 `json:"chosen_score"`
	RejectedReasoning string  `json:"rejected_reasoning"`
	RejectedAnswer    string  `json:"rejected_answer,omitempty"`
	RejectedScore     float64 `json:"rejected_score"`
	RejectedStatus    string  `json:"rejected_status"`
	RejectedReason    string  `json:"rejected_reason,omitempty"`
	FailedStepIndex   int     `json:"failed_step_index,omitempty"`
}

// ExtractDPOPairs builds DPO/PRM preference pairs from recorded sessions that have
// both a winning branch and at least one PRM-pruned, failed, or lower-confidence branch.
func ExtractDPOPairs(sessions []*SessionTrace) []DPOPair {
	var pairs []DPOPair
	for _, s := range sessions {
		if s == nil || s.WinnerBranchID == "" || len(s.Branches) < 2 {
			continue
		}
		var winner *BranchTrace
		for _, br := range s.Branches {
			if br.ID == s.WinnerBranchID {
				winner = br
				break
			}
		}
		if winner == nil || (strings.TrimSpace(winner.ThinkingText) == "" && strings.TrimSpace(winner.AnswerText) == "") {
			continue
		}

		for _, br := range s.Branches {
			if br.ID == winner.ID {
				continue
			}
			// Only export genuinely worse or pruned trajectories, not consensus-halted correct siblings.
			isRejected := br.Status == BranchPrunedPRM ||
				br.Status == BranchPrunedManual ||
				br.Status == BranchFailed ||
				(br.CandidateAnswer != "" && winner.CandidateAnswer != "" && !AnswersMatch(br.CandidateAnswer, winner.CandidateAnswer))
			if !isRejected {
				continue
			}
			if strings.TrimSpace(br.ThinkingText) == "" && len(br.Steps) == 0 {
				continue
			}

			failedIdx := 0
			for _, st := range br.Steps {
				if st.PrunedAtStep {
					failedIdx = st.Index
					break
				}
			}
			rejThink := br.ThinkingText
			if rejThink == "" && len(br.Steps) > 0 {
				parts := make([]string, 0, len(br.Steps))
				for _, st := range br.Steps {
					parts = append(parts, st.Content)
				}
				rejThink = strings.Join(parts, "\n\n")
			}

			pairs = append(pairs, DPOPair{
				SessionID:         s.ID,
				Model:             s.Model,
				Hardness:          s.Hardness,
				Prompt:            s.Prompt,
				ChosenReasoning:   winner.ThinkingText,
				ChosenAnswer:      winner.AnswerText,
				ChosenScore:       winner.CumulativeScore,
				RejectedReasoning: rejThink,
				RejectedAnswer:    br.AnswerText,
				RejectedScore:     br.CumulativeScore,
				RejectedStatus:    string(br.Status),
				RejectedReason:    br.StatusReason,
				FailedStepIndex:   failedIdx,
			})
		}
	}
	return pairs
}

// WriteDPOJSONL writes all extracted DPO/PRM training pairs in JSONL format and returns the count.
func WriteDPOJSONL(w io.Writer, sessions []*SessionTrace) (int, error) {
	pairs := ExtractDPOPairs(sessions)
	for _, pair := range pairs {
		b, err := json.Marshal(pair)
		if err != nil {
			return 0, err
		}
		if _, err := w.Write(append(b, '\n')); err != nil {
			return 0, err
		}
	}
	return len(pairs), nil
}
