package test

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/alexandrmotologa/thinkscale/pkg/bench"
	"github.com/alexandrmotologa/thinkscale/pkg/cache"
	"github.com/alexandrmotologa/thinkscale/pkg/cockpit"
	"github.com/alexandrmotologa/thinkscale/pkg/config"
	"github.com/alexandrmotologa/thinkscale/pkg/gateway"
	"github.com/alexandrmotologa/thinkscale/pkg/hardness"
	"github.com/alexandrmotologa/thinkscale/pkg/metrics"
	"github.com/alexandrmotologa/thinkscale/pkg/rollout"
	"github.com/alexandrmotologa/thinkscale/pkg/sim"
)

func setupE2EProxy(t *testing.T) (*httptest.Server, *httptest.Server, *metrics.Store) {
	t.Helper()
	upstream := httptest.NewServer(sim.NewServer("thinkscale-sim-r1", 5*time.Millisecond).Handler())
	t.Cleanup(upstream.Close)

	pol := config.DefaultPolicy()
	pol.FastModel = "thinkscale-fast-chat"
	polStore, err := config.NewPolicyStore(pol)
	if err != nil {
		t.Fatal(err)
	}
	client := gateway.NewClient(upstream.URL, "", 30*time.Second)
	clf := hardness.NewClassifier(client)
	store := metrics.NewStore("")
	orch := rollout.NewOrchestrator(client, rollout.NewPRMScorer(""), rollout.NewPruneRegistry(), store)
	rc := cache.New(128, 5*time.Minute)
	orch.SetCache(rc)
	store.AttachCache(rc)

	srv, err := cockpit.NewServer(polStore, client, clf, orch, store, cockpit.Options{
		EnableCockpit: true,
		DefaultModel:  "thinkscale-sim-r1",
		DatasetPath:   "../evals/mixed_reasoning.jsonl",
	})
	if err != nil {
		t.Fatal(err)
	}
	proxy := httptest.NewServer(srv.Handler())
	t.Cleanup(proxy.Close)
	return proxy, upstream, store
}

func TestE2EProxyStreamingAndNonStreaming(t *testing.T) {
	proxy, _, _ := setupE2EProxy(t)

	// 1. Trivial non-streaming request -> direct strategy
	body1, _ := json.Marshal(gateway.ChatCompletionRequest{
		Model:    "thinkscale-sim-r1",
		Messages: []gateway.Message{{Role: "user", Content: "What is the capital of France?"}},
		Stream:   false,
	})
	resp1, err := http.Post(proxy.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body1))
	if err != nil {
		t.Fatal(err)
	}
	defer resp1.Body.Close()
	if resp1.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d", resp1.StatusCode)
	}
	if strat := resp1.Header.Get("X-Thinkscale-Strategy"); strat != "direct" {
		t.Fatalf("expected X-Thinkscale-Strategy=direct, got %q", strat)
	}
	var cr gateway.ChatCompletionResponse
	if err := json.NewDecoder(resp1.Body).Decode(&cr); err != nil {
		t.Fatal(err)
	}
	if !rollout.AnswersMatch(cr.Choices[0].Message.TextContent(), "Paris") {
		t.Fatalf("expected Paris answer, got %q", cr.Choices[0].Message.TextContent())
	}

	// 2. Complex streaming request -> mcts strategy + PRM pruning + consensus
	body2, _ := json.Marshal(gateway.ChatCompletionRequest{
		Model:    "thinkscale-sim-r1",
		Messages: []gateway.Message{{Role: "user", Content: "Prove step by step and find the remainder when 7^2026 is divided by 100. Show modulo 4 and modulo 25 constraints."}},
		Stream:   true,
	})
	resp2, err := http.Post(proxy.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body2))
	if err != nil {
		t.Fatal(err)
	}
	defer resp2.Body.Close()
	if strat := resp2.Header.Get("X-Thinkscale-Strategy"); strat != "mcts" {
		t.Fatalf("expected X-Thinkscale-Strategy=mcts, got %q", strat)
	}
	var streamedAns strings.Builder
	err = gateway.ReadSSEStream(resp2.Body, func(ev gateway.StreamEvent) error {
		if ev.Phase == gateway.PhaseAnswer {
			streamedAns.WriteString(ev.Text)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("stream read error: %v", err)
	}
	if !rollout.AnswersMatch(streamedAns.String(), "49") {
		t.Fatalf("expected streamed answer 49, got %q", streamedAns.String())
	}
}

func TestE2ECockpitAPIsAndBenchmarkSavings(t *testing.T) {
	proxy, _, _ := setupE2EProxy(t)

	// Verify Cockpit HTML served on /
	homeResp, err := http.Get(proxy.URL + "/")
	if err != nil {
		t.Fatal(err)
	}
	homeBytes, _ := io.ReadAll(homeResp.Body)
	homeResp.Body.Close()
	if homeResp.StatusCode != 200 || !strings.Contains(string(homeBytes), "thinkscale") {
		t.Fatalf("expected cockpit HTML on /, got status %d", homeResp.StatusCode)
	}

	// Verify PATCH /api/policy
	patchReq, _ := http.NewRequest(http.MethodPatch, proxy.URL+"/api/policy", strings.NewReader(`{"gamma":2.0,"rollouts":3}`))
	patchResp, err := http.DefaultClient.Do(patchReq)
	if err != nil {
		t.Fatal(err)
	}
	patchResp.Body.Close()
	if patchResp.StatusCode != 200 {
		t.Fatalf("expected 200 from PATCH /api/policy, got %d", patchResp.StatusCode)
	}

	// Verify POST /api/benchmark executes full dataset + Pareto sweep
	benchResp, err := http.Post(proxy.URL+"/api/benchmark", "application/json", strings.NewReader(`{"sweep":true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer benchResp.Body.Close()
	if benchResp.StatusCode != 200 {
		b, _ := io.ReadAll(benchResp.Body)
		t.Fatalf("expected 200 from /api/benchmark, got %d: %s", benchResp.StatusCode, string(b))
	}
	var report struct {
		DatasetCount          int     `json:"dataset_count"`
		BaselineAccuracyPct   float64 `json:"baseline_accuracy_pct"`
		ThinkscaleAccuracyPct float64 `json:"thinkscale_accuracy_pct"`
		TokenReductionPct     float64 `json:"token_reduction_pct"`
		TotalPrunedBranches   int     `json:"total_pruned_branches"`
		Items                 []struct {
			ID                string `json:"id"`
			Strategy          string `json:"strategy"`
			BaselineCorrect   bool   `json:"baseline_correct"`
			ThinkscaleCorrect bool   `json:"thinkscale_correct"`
			PredictedAnswer   string `json:"predicted_answer"`
			ExpectedAnswer    string `json:"expected_answer"`
			BaselineTokens    int    `json:"baseline_tokens"`
			ThinkscaleTokens  int    `json:"thinkscale_tokens"`
		} `json:"items"`
	}
	if err := json.NewDecoder(benchResp.Body).Decode(&report); err != nil {
		t.Fatal(err)
	}
	t.Logf("Benchmark summary: baseAcc=%.1f%% tsAcc=%.1f%% reduction=%.1f%% pruned=%d",
		report.BaselineAccuracyPct, report.ThinkscaleAccuracyPct, report.TokenReductionPct, report.TotalPrunedBranches)
	if report.DatasetCount < 10 {
		t.Fatalf("expected >= 10 dataset items, got %d", report.DatasetCount)
	}
	if report.TokenReductionPct < 55.0 {
		t.Fatalf("expected >= 55%% token reduction, got %.1f%%", report.TokenReductionPct)
	}
	if report.ThinkscaleAccuracyPct < report.BaselineAccuracyPct {
		t.Fatalf("expected thinkscale accuracy (%.1f%%) >= baseline (%.1f%%)", report.ThinkscaleAccuracyPct, report.BaselineAccuracyPct)
	}
	if report.TotalPrunedBranches == 0 {
		t.Fatalf("expected PRM/consensus pruning to trigger on benchmark")
	}

	// Verify Prometheus /metrics and /healthz memory footprint (< 20MB heap alloc)
	hResp, err := http.Get(proxy.URL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	defer hResp.Body.Close()
	var health struct {
		HeapAllocMB float64 `json:"heap_alloc_mb"`
	}
	_ = json.NewDecoder(hResp.Body).Decode(&health)
	if health.HeapAllocMB >= 20.0 {
		t.Fatalf("expected HeapAllocMB < 20MB, got %.2f MB", health.HeapAllocMB)
	}

	mResp, err := http.Get(proxy.URL + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	mBytes, _ := io.ReadAll(mResp.Body)
	mResp.Body.Close()
	if !strings.Contains(string(mBytes), "thinkscale_requests_total") {
		t.Fatalf("expected Prometheus metrics output, got %q", string(mBytes))
	}

	// Verify /api/export/dpo exports preference pairs from pruned benchmark runs
	dpoResp, err := http.Get(proxy.URL + "/api/export/dpo")
	if err != nil {
		t.Fatal(err)
	}
	dpoBytes, _ := io.ReadAll(dpoResp.Body)
	dpoResp.Body.Close()
	if dpoResp.StatusCode != 200 || len(strings.TrimSpace(string(dpoBytes))) == 0 {
		t.Fatalf("expected non-empty DPO export, status=%d body=%q", dpoResp.StatusCode, string(dpoBytes))
	}
}

func TestE2ECacheHeadersToolsAndStructuredOutput(t *testing.T) {
	proxy, _, _ := setupE2EProxy(t)
	_ = bench.Item{}

	// 1. First request misses cache and routes to fast_model
	body1, _ := json.Marshal(gateway.ChatCompletionRequest{
		Model:    "thinkscale-sim-r1",
		Messages: []gateway.Message{{Role: "user", Content: "What is the capital of France?"}},
	})
	resp1, err := http.Post(proxy.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body1))
	if err != nil {
		t.Fatal(err)
	}
	resp1.Body.Close()
	if resp1.Header.Get("X-Thinkscale-Cache") != "MISS" {
		t.Fatalf("expected MISS on first request, got %q", resp1.Header.Get("X-Thinkscale-Cache"))
	}
	if resp1.Header.Get("X-Thinkscale-Target-Model") != "thinkscale-fast-chat" {
		t.Fatalf("expected fast_model header, got %q", resp1.Header.Get("X-Thinkscale-Target-Model"))
	}

	// 2. Identical second request hits deterministic reasoning cache
	resp2, err := http.Post(proxy.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body1))
	if err != nil {
		t.Fatal(err)
	}
	resp2.Body.Close()
	if resp2.Header.Get("X-Thinkscale-Cache") != "HIT" {
		t.Fatalf("expected HIT on repeated request, got %q", resp2.Header.Get("X-Thinkscale-Cache"))
	}

	// 3. Per-request override headers (X-Thinkscale-No-Cache + X-Thinkscale-Strategy)
	req3, _ := http.NewRequest(http.MethodPost, proxy.URL+"/v1/chat/completions", bytes.NewReader(body1))
	req3.Header.Set("Content-Type", "application/json")
	req3.Header.Set("X-Thinkscale-No-Cache", "true")
	req3.Header.Set("X-Thinkscale-Strategy", "adaptive")
	resp3, err := http.DefaultClient.Do(req3)
	if err != nil {
		t.Fatal(err)
	}
	resp3.Body.Close()
	if resp3.Header.Get("X-Thinkscale-Cache") != "MISS" || resp3.Header.Get("X-Thinkscale-Strategy") != "adaptive" {
		t.Fatalf("expected header overrides MISS + adaptive, got cache=%q strat=%q",
			resp3.Header.Get("X-Thinkscale-Cache"), resp3.Header.Get("X-Thinkscale-Strategy"))
	}

	// 4. OpenAI tool_calls & response_format pass-through
	toolReq, _ := json.Marshal(gateway.ChatCompletionRequest{
		Model:    "thinkscale-sim-r1",
		Messages: []gateway.Message{{Role: "user", Content: "Check the weather in Paris"}},
		Tools:    []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"get_weather"}}`)},
	})
	tResp, err := http.Post(proxy.URL+"/v1/chat/completions", "application/json", bytes.NewReader(toolReq))
	if err != nil {
		t.Fatal(err)
	}
	var tcOut gateway.ChatCompletionResponse
	_ = json.NewDecoder(tResp.Body).Decode(&tcOut)
	tResp.Body.Close()
	if len(tcOut.Choices) == 0 || len(tcOut.Choices[0].Message.ToolCalls) == 0 || tcOut.Choices[0].Message.ToolCalls[0].Function.Name != "get_weather" {
		t.Fatalf("expected tool_calls get_weather passthrough, got %+v", tcOut)
	}

	jsonReq, _ := json.Marshal(gateway.ChatCompletionRequest{
		Model:          "thinkscale-sim-r1",
		Messages:       []gateway.Message{{Role: "user", Content: "Prove step by step and emit structured JSON."}},
		ResponseFormat: json.RawMessage(`{"type":"json_object"}`),
	})
	jResp, err := http.Post(proxy.URL+"/v1/chat/completions", "application/json", bytes.NewReader(jsonReq))
	if err != nil {
		t.Fatal(err)
	}
	var jOut gateway.ChatCompletionResponse
	_ = json.NewDecoder(jResp.Body).Decode(&jOut)
	jResp.Body.Close()
	if !rollout.ValidateAnswerJSON(jOut.Choices[0].Message.TextContent()) {
		t.Fatalf("expected valid JSON response_format output, got %q", jOut.Choices[0].Message.TextContent())
	}
}
