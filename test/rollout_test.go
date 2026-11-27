package test

import (
	"context"
	"strings"
	"testing"

	"github.com/alexandrmotologa/thinkscale/pkg/gateway"
	"github.com/alexandrmotologa/thinkscale/pkg/rollout"
)

func TestThinkTagParserFragmentedChunks(t *testing.T) {
	p := gateway.NewThinkTagParser()
	chunks := []string{"<th", "ink>Step 1: x=5", "</th", "ink>Answer: 5"}

	var thinking, answer strings.Builder
	for _, c := range chunks {
		for _, ev := range p.Feed(c) {
			if ev.Phase == gateway.PhaseThinking {
				thinking.WriteString(ev.Text)
			} else if ev.Phase == gateway.PhaseAnswer {
				answer.WriteString(ev.Text)
			}
		}
	}
	for _, ev := range p.Flush() {
		if ev.Phase == gateway.PhaseThinking {
			thinking.WriteString(ev.Text)
		} else {
			answer.WriteString(ev.Text)
		}
	}

	if thinking.String() != "Step 1: x=5" {
		t.Fatalf("unexpected thinking text: %q", thinking.String())
	}
	if answer.String() != "Answer: 5" {
		t.Fatalf("unexpected answer text: %q", answer.String())
	}
}

func TestReadSSEStreamDualProtocol(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"id":"1","model":"r1","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Step 1: 2+2=4"}}]}`,
		``,
		`data: {"id":"1","model":"r1","choices":[{"index":0,"delta":{"content":"Answer: 4"}}]}`,
		``,
		`data: {"id":"1","model":"r1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":12,"total_tokens":22}}`,
		``,
		`data: [DONE]`,
		``,
	}, "\n")

	var think, ans string
	var gotUsage *gateway.Usage
	err := gateway.ReadSSEStream(strings.NewReader(sse), func(ev gateway.StreamEvent) error {
		switch ev.Phase {
		case gateway.PhaseThinking:
			think += ev.Text
		case gateway.PhaseAnswer:
			ans += ev.Text
		}
		if ev.Usage != nil {
			gotUsage = ev.Usage
		}
		return nil
	})
	if err != nil {
		t.Fatalf("ReadSSEStream error: %v", err)
	}
	if think != "Step 1: 2+2=4" || ans != "Answer: 4" {
		t.Fatalf("unexpected parsed output: think=%q ans=%q", think, ans)
	}
	if gotUsage == nil || gotUsage.TotalTokens != 22 {
		t.Fatalf("expected usage TotalTokens=22, got %+v", gotUsage)
	}
}

func TestPRMVerifierAndMathEval(t *testing.T) {
	scorer := rollout.NewPRMScorer("")
	ctx := context.Background()

	good := scorer.ScoreStep(ctx, "Compute 17 * 8", nil, "Step 1: Multiply 17 * 8 = 136.")
	if good.MathChecked != 1 || good.MathFailed != 0 || good.Score < 0.85 {
		t.Fatalf("expected verified math score >= 0.85, got %+v", good)
	}

	bad := scorer.ScoreStep(ctx, "Compute 17 * 8", nil, "Step 1: Multiply 17 * 8 = 126.")
	if bad.MathChecked != 1 || bad.MathFailed != 1 || bad.Score >= 0.25 {
		t.Fatalf("expected failed math score < 0.25, got %+v", bad)
	}
	if prune, _ := rollout.ShouldPrune(bad.Score, 0.25); !prune {
		t.Fatalf("expected branch to trigger prune at score %.3f", bad.Score)
	}

	// Repetition loop detection
	prev := []rollout.StepNode{{Content: "Let us factor 77 into prime components 7 and 11."}}
	loop := scorer.ScoreStep(ctx, "Factor 77", prev, "Let us factor 77 into prime components 7 and 11.")
	if loop.Score >= 0.25 {
		t.Fatalf("expected repetition loop penalty < 0.25, got %.3f", loop.Score)
	}
}

func TestConsensusNormalizationAndQuorum(t *testing.T) {
	if !rollout.AnswersMatch(`\boxed{\frac{1}{2}}`, "0.5") {
		t.Fatalf("expected fraction 1/2 to match 0.5")
	}
	if !rollout.AnswersMatch("Final Answer: 72.0", "72") {
		t.Fatalf("expected 72.0 to match 72")
	}

	gate := rollout.NewConsensusGate(3, 0.60)
	reached, _, _ := gate.Record("b1", `\boxed{49}`)
	if reached {
		t.Fatalf("1/3 should not meet 0.60 quorum")
	}
	reached, canon, ratio := gate.Record("b2", "Answer: 49.0")
	if !reached || canon != "49" || ratio < 0.66 {
		t.Fatalf("expected 2/3 consensus on 49, got reached=%v canon=%q ratio=%.2f", reached, canon, ratio)
	}
}
