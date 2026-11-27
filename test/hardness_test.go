package test

import (
	"context"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/alexandrmotologa/thinkscale/pkg/config"
	"github.com/alexandrmotologa/thinkscale/pkg/gateway"
	"github.com/alexandrmotologa/thinkscale/pkg/hardness"
	"github.com/alexandrmotologa/thinkscale/pkg/sim"
)

func TestHardnessClassificationTiers(t *testing.T) {
	pol := config.DefaultPolicy()
	clf := hardness.NewClassifier(nil)
	ctx := context.Background()

	trivial := clf.Assess(ctx, pol, "", "m", nil, "What is the capital of France?")
	if trivial.Hardness >= pol.TrivialThreshold {
		t.Fatalf("expected trivial hardness < %.2f, got %.3f", pol.TrivialThreshold, trivial.Hardness)
	}
	if trivial.Strategy != config.StrategyDirect {
		t.Fatalf("expected direct strategy for trivial prompt, got %s", trivial.Strategy)
	}
	if trivial.LatencyMs >= 2.0 {
		t.Fatalf("expected hardness classification latency < 2ms, got %.3fms", trivial.LatencyMs)
	}

	medium := clf.Assess(ctx, pol, "", "m", nil, "A train travels 180 km in 2.5 hours. What is its average speed in km/h?")
	if medium.Hardness < pol.TrivialThreshold || medium.Hardness >= pol.HardThreshold {
		t.Fatalf("expected medium hardness in [%.2f, %.2f), got %.3f", pol.TrivialThreshold, pol.HardThreshold, medium.Hardness)
	}
	if medium.Strategy != config.StrategyAdaptive {
		t.Fatalf("expected adaptive strategy for medium prompt, got %s", medium.Strategy)
	}

	hard := clf.Assess(ctx, pol, "", "m", nil, "Prove step by step and find the remainder when 7^2026 is divided by 100. Show modulo 4 and modulo 25 constraints.")
	if hard.Hardness < pol.HardThreshold {
		t.Fatalf("expected hard hardness >= %.2f, got %.3f", pol.HardThreshold, hard.Hardness)
	}
	if hard.Strategy != config.StrategyMCTS {
		t.Fatalf("expected mcts strategy for hard prompt, got %s", hard.Strategy)
	}
	if hard.Budget <= medium.Budget || medium.Budget <= trivial.Budget {
		t.Fatalf("expected strictly monotonic budgets: trivial=%d, medium=%d, hard=%d", trivial.Budget, medium.Budget, hard.Budget)
	}
}

func TestLogprobsProbeEntropy(t *testing.T) {
	srv := httptest.NewServer(sim.NewServer("thinkscale-sim-r1", 0).Handler())
	defer srv.Close()

	client := gateway.NewClient(srv.URL, "", 5*time.Second)
	clf := hardness.NewClassifier(client)
	pol := config.DefaultPolicy()
	pol.EnableLogprobProbe = true

	msgs := []gateway.Message{{Role: "user", Content: "A train travels 180 km in 2.5 hours. What is its average speed in km/h?"}}
	res := clf.Assess(context.Background(), pol, "", "thinkscale-sim-r1", msgs, msgs[0].TextContent())
	if !res.Features.ProbeUsed {
		t.Fatalf("expected logprobs probe to execute on mid-band prompt")
	}
	if res.Features.ProbeEntropy <= 0 {
		t.Fatalf("expected positive entropy from simulated logprobs, got %.4f", res.Features.ProbeEntropy)
	}
}

func TestMultiTurnContextBoostAndFastModelRouting(t *testing.T) {
	pol := config.DefaultPolicy()
	pol.FastModel = "thinkscale-fast-chat"
	clf := hardness.NewClassifier(nil)
	ctx := context.Background()

	// Standalone trivial prompt routes to FastModel
	triv := clf.Assess(ctx, pol, "", "deepseek-reasoner", nil, "What is the capital of France?")
	if triv.TargetModel != "thinkscale-fast-chat" {
		t.Fatalf("expected fast_model routing on trivial prompt, got %q", triv.TargetModel)
	}

	// Short follow-up inside a complex mathematical thread keeps elevated hardness
	msgs := []gateway.Message{
		{Role: "user", Content: "Prove step by step and find the remainder when 7^2026 is divided by 100. Show modulo 4 and modulo 25 constraints."},
		{Role: "assistant", Content: "7^4 is congruent to 1 mod 100."},
		{Role: "user", Content: "Verify step 2."},
	}
	followUp := clf.Assess(ctx, pol, "", "deepseek-reasoner", msgs, "Verify step 2.")
	if followUp.Features.ContextBoost <= 0 || followUp.Hardness < pol.TrivialThreshold {
		t.Fatalf("expected multi-turn context boost >= %.2f, got hardness=%.3f boost=%.3f",
			pol.TrivialThreshold, followUp.Hardness, followUp.Features.ContextBoost)
	}
	if followUp.TargetModel != "deepseek-reasoner" {
		t.Fatalf("expected reasoning model retained on hard follow-up, got %q", followUp.TargetModel)
	}
}

func TestYAMLConfigLoader(t *testing.T) {
	tmp := filepath.Join(t.TempDir(), "thinkscale.yaml")
	yamlBody := `
listen: ":9090"
upstream: "http://127.0.0.1:18080/v1"
model: "deepseek-reasoner"
policy:
  fast_model: "deepseek-chat"
  max_depth: 3
  fork_mode: "prompt"
  cache_ttl_seconds: 120
  model_pricing:
    deepseek-chat:
      input_per_1m: 0.20
      output_per_1m: 0.80
`
	if err := os.WriteFile(tmp, []byte(yamlBody), 0644); err != nil {
		t.Fatal(err)
	}
	fc, err := config.LoadFile(tmp)
	if err != nil {
		t.Fatalf("LoadFile error: %v", err)
	}
	if fc.Listen != ":9090" || fc.Policy.FastModel != "deepseek-chat" || fc.Policy.MaxDepth != 3 || fc.Policy.ForkMode != config.ForkModePrompt {
		t.Fatalf("unexpected loaded config: %+v", fc)
	}
	inCost, outCost := fc.Policy.EffectiveCosts("deepseek-chat")
	if inCost != 0.20 || outCost != 0.80 {
		t.Fatalf("expected custom model pricing 0.20/0.80, got %.2f/%.2f", inCost, outCost)
	}
}

func BenchmarkHardnessAssess(b *testing.B) {
	pol := config.DefaultPolicy()
	clf := hardness.NewClassifier(nil)
	ctx := context.Background()
	prompt := "Given an array of N integers, find the maximum subarray sum in O(N) time complexity and prove optimality."

	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		res := clf.Assess(ctx, pol, "", "deepseek-reasoner", nil, prompt)
		if res.Budget <= 0 {
			b.Fatal("invalid budget")
		}
	}
}
