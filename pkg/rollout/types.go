package rollout

import (
	"time"

	"github.com/alexandrmotologa/thinkscale/pkg/config"
	"github.com/alexandrmotologa/thinkscale/pkg/gateway"
)

// BranchStatus represents the lifecycle state of one reasoning rollout branch.
type BranchStatus string

const (
	BranchRunning         BranchStatus = "running"
	BranchCompleted       BranchStatus = "completed"
	BranchPrunedPRM       BranchStatus = "pruned_prm"
	BranchPrunedManual    BranchStatus = "pruned_manual"
	BranchPrunedBudget    BranchStatus = "pruned_budget"
	BranchConsensusHalted BranchStatus = "consensus_halted"
	BranchWinner          BranchStatus = "winner"
	BranchFailed          BranchStatus = "failed"
)

// StepNode captures one discrete reasoning step scored by the PRM engine.
type StepNode struct {
	ID            string    `json:"id"`
	BranchID      string    `json:"branch_id"`
	ParentStepID  string    `json:"parent_step_id,omitempty"`
	Index         int       `json:"index"`
	Content       string    `json:"content"`
	StepScore     float64   `json:"step_score"`
	Cumulative    float64   `json:"cumulative_score"`
	Tokens        int       `json:"tokens"`
	Reason        string    `json:"reason"`
	MathChecked   int       `json:"math_checked,omitempty"`
	MathFailed    int       `json:"math_failed,omitempty"`
	PrunedAtStep  bool      `json:"pruned_at_step,omitempty"`
	CreatedAt     time.Time `json:"created_at"`
}

// BranchTrace records the full trajectory and status of one rollout branch.
type BranchTrace struct {
	ID              string       `json:"id"`
	ParentBranchID  string       `json:"parent_branch_id,omitempty"`
	ForkFromStepID  string       `json:"fork_from_step_id,omitempty"`
	Depth           int          `json:"depth"`
	Temperature     float64      `json:"temperature"`
	Status          BranchStatus `json:"status"`
	StatusReason    string       `json:"status_reason,omitempty"`
	Steps           []StepNode   `json:"steps"`
	ThinkingText    string             `json:"thinking_text,omitempty"`
	AnswerText      string             `json:"answer_text,omitempty"`
	ToolCalls       []gateway.ToolCall `json:"tool_calls,omitempty"`
	CandidateAnswer string             `json:"candidate_answer,omitempty"`
	PromptTokens    int          `json:"prompt_tokens"`
	ReasoningTokens int          `json:"reasoning_tokens"`
	AnswerTokens    int          `json:"answer_tokens"`
	SavedTokens     int          `json:"saved_tokens"`
	CumulativeScore float64      `json:"cumulative_score"`
	LatencyMs       float64      `json:"latency_ms"`
	StartedAt       time.Time    `json:"started_at"`
	FinishedAt      time.Time    `json:"finished_at,omitempty"`
}

// SessionTrace represents a complete proxied request and its Tree-of-Thoughts execution.
type SessionTrace struct {
	ID               string          `json:"id"`
	Model            string          `json:"model"`
	TargetModel      string          `json:"target_model,omitempty"`
	Prompt           string          `json:"prompt"`
	Hardness         float64         `json:"hardness"`
	Budget           int             `json:"budget"`
	BaselineBudget   int             `json:"baseline_budget"`
	Strategy         config.Strategy `json:"strategy"`
	ReasoningEffort  string          `json:"reasoning_effort"`
	CacheHit         bool            `json:"cache_hit,omitempty"`
	RoutingMs        float64         `json:"routing_ms"`
	TotalMs          float64         `json:"total_ms"`
	Status           string          `json:"status"`
	WinnerBranchID   string          `json:"winner_branch_id,omitempty"`
	WinningAnswer    string          `json:"winning_answer,omitempty"`
	ConsensusReached bool            `json:"consensus_reached"`
	ConsensusRatio   float64         `json:"consensus_ratio"`
	PromptTokens     int             `json:"prompt_tokens"`
	ReasoningTokens  int             `json:"reasoning_tokens"`
	AnswerTokens     int             `json:"answer_tokens"`
	SavedTokens      int             `json:"saved_tokens"`
	EstimatedCostUSD float64         `json:"estimated_cost_usd"`
	SavedCostUSD     float64         `json:"saved_cost_usd"`
	PrunedCount      int             `json:"pruned_count"`
	ForkedCount      int             `json:"forked_count"`
	Branches         []*BranchTrace  `json:"branches"`
	CreatedAt        time.Time       `json:"created_at"`
	CompletedAt      time.Time       `json:"completed_at,omitempty"`
}

// LiveEvent is broadcast over SSE to Cockpit subscribers when tree state changes.
type LiveEvent struct {
	Type      string    `json:"type"`
	SessionID string    `json:"session_id"`
	BranchID  string    `json:"branch_id,omitempty"`
	Payload   any       `json:"payload,omitempty"`
	Timestamp time.Time `json:"timestamp"`
}

// TelemetrySink receives session updates and live tree events without coupling rollout to HTTP.
type TelemetrySink interface {
	UpsertSession(session *SessionTrace)
	EmitEvent(ev LiveEvent)
}

// ExecutionResult contains the selected response payload and full session trace.
type ExecutionResult struct {
	Session  *SessionTrace
	Response gateway.ChatCompletionResponse
}

// Clone returns a deep copy safe for concurrent serialization and telemetry storage.
func (b *BranchTrace) Clone() *BranchTrace {
	if b == nil {
		return nil
	}
	cp := *b
	if len(b.Steps) > 0 {
		cp.Steps = make([]StepNode, len(b.Steps))
		copy(cp.Steps, b.Steps)
	}
	if len(b.ToolCalls) > 0 {
		cp.ToolCalls = make([]gateway.ToolCall, len(b.ToolCalls))
		copy(cp.ToolCalls, b.ToolCalls)
	}
	return &cp
}

// Clone returns a deep copy of the session and all of its branches.
func (s *SessionTrace) Clone() *SessionTrace {
	if s == nil {
		return nil
	}
	cp := *s
	if len(s.Branches) > 0 {
		cp.Branches = make([]*BranchTrace, len(s.Branches))
		for i, br := range s.Branches {
			cp.Branches[i] = br.Clone()
		}
	}
	return &cp
}

