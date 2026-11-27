package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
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

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(1)
	}

	cmd := os.Args[1]
	args := os.Args[2:]

	var err error
	switch cmd {
	case "start":
		err = runStart(args)
	case "benchmark":
		err = runBenchmark(args)
	case "probe":
		err = runProbe(args)
	case "cockpit":
		err = runCockpit(args)
	case "export-dpo":
		err = runExportDPO(args)
	case "sim-upstream":
		err = runSimUpstream(args)
	case "-h", "--help", "help":
		printUsage()
		return
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n\n", cmd)
		printUsage()
		os.Exit(1)
	}

	if err != nil {
		fmt.Fprintf(os.Stderr, "thinkscale %s failed: %v\n", cmd, err)
		os.Exit(1)
	}
}

func printUsage() {
	fmt.Println(`thinkscale - Adaptive Test-Time Compute Proxy & Reasoning Scheduler

Usage:
  thinkscale <command> [flags]

Commands:
  start          Start the OpenAI-compatible reverse proxy and embedded Cockpit
  benchmark      Evaluate baseline vs thinkscale across a JSONL reasoning dataset
  probe          Analyze query hardness H(Q), features, and dynamic token budget
  cockpit        Launch standalone Cockpit viewer against an existing trace file
  export-dpo     Export DPO/PRM (chosen vs rejected) preference pairs from traces
  sim-upstream   Run the built-in deterministic SSE reasoning upstream server`)
}

func runStart(args []string) error {
	fs := flag.NewFlagSet("start", flag.ContinueOnError)
	configPath := fs.String("config", "", "Optional YAML/JSON configuration file")
	listen := fs.String("listen", ":8181", "HTTP listen address for proxy and Cockpit")
	upstream := fs.String("upstream", os.Getenv("THINKSCALE_UPSTREAM"), "Upstream OpenAI/vLLM/DeepSeek base URL")
	apiKey := fs.String("api-key", os.Getenv("THINKSCALE_API_KEY"), "Optional upstream Bearer API key")
	model := fs.String("model", "deepseek-reasoner", "Default reasoning model name")
	fastModel := fs.String("fast-model", "", "Optional fast/cheap model for trivial queries (H < trivial_threshold)")
	minBudget := fs.Int("min-budget", 256, "Minimum reasoning token budget")
	maxBudget := fs.Int("max-budget", 16384, "Maximum reasoning token budget")
	gamma := fs.Float64("gamma", 1.8, "Power-law scaling exponent")
	pruneThreshold := fs.Float64("prune-threshold", 0.25, "Cumulative PRM prune threshold")
	consensusQuorum := fs.Float64("consensus-quorum", 0.60, "Early-exit consensus quorum ratio")
	rollouts := fs.Int("rollouts", 3, "Parallel rollouts for complex queries")
	maxDepth := fs.Int("max-depth", 2, "Maximum MCTS UCB1 prefix forking depth")
	strategy := fs.String("strategy", "auto", "Routing strategy: auto|mcts|best_of_n|adaptive|direct")
	forkMode := fs.String("fork-mode", "auto", "MCTS fork mode: auto|assistant|prompt")
	enableCockpit := fs.Bool("cockpit", true, "Serve embedded Web Cockpit on listen address")
	enableBudgetCap := fs.Bool("budget-cap", true, "Enable active reasoning budget enforcement and synthesis")
	probeLogprobs := fs.Bool("probe-logprobs", false, "Enable 1-token logprobs entropy probe for mid-band prompts")
	cacheTTL := fs.Int("cache-ttl", 300, "Deterministic reasoning cache TTL in seconds (0 disables)")
	prmEndpoint := fs.String("prm-endpoint", "", "Optional external HTTP PRM scoring endpoint")
	traceFile := fs.String("trace-file", "", "Optional JSONL file to persist session traces")
	datasetPath := fs.String("dataset", "./evals/mixed_reasoning.jsonl", "Default evaluation dataset path for Cockpit")

	if err := fs.Parse(args); err != nil {
		return err
	}

	setFlags := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) { setFlags[f.Name] = true })

	pol := config.DefaultPolicy()
	if *configPath != "" {
		fc, err := config.LoadFile(*configPath)
		if err != nil {
			return err
		}
		pol = fc.Policy
		if !setFlags["listen"] && fc.Listen != "" {
			*listen = fc.Listen
		}
		if !setFlags["upstream"] && fc.Upstream != "" {
			*upstream = fc.Upstream
		}
		if !setFlags["api-key"] && fc.APIKey != "" {
			*apiKey = fc.APIKey
		}
		if !setFlags["model"] && fc.Model != "" {
			*model = fc.Model
		}
		if !setFlags["trace-file"] && fc.TraceFile != "" {
			*traceFile = fc.TraceFile
		}
		if !setFlags["dataset"] && fc.Dataset != "" {
			*datasetPath = fc.Dataset
		}
		if !setFlags["cockpit"] && fc.EnableCockpit != nil {
			*enableCockpit = *fc.EnableCockpit
		}
	}

	if setFlags["min-budget"] {
		pol.MinBudget = *minBudget
	}
	if setFlags["max-budget"] {
		pol.MaxBudget = *maxBudget
	}
	if setFlags["gamma"] {
		pol.Gamma = *gamma
	}
	if setFlags["prune-threshold"] {
		pol.PruneThreshold = *pruneThreshold
	}
	if setFlags["consensus-quorum"] {
		pol.ConsensusQuorum = *consensusQuorum
	}
	if setFlags["rollouts"] {
		pol.Rollouts = *rollouts
	}
	if setFlags["max-depth"] {
		pol.MaxDepth = *maxDepth
	}
	if setFlags["strategy"] {
		pol.Strategy = config.Strategy(strings.ToLower(*strategy))
	}
	if setFlags["fork-mode"] {
		pol.ForkMode = config.ForkMode(strings.ToLower(*forkMode))
	}
	if setFlags["fast-model"] {
		pol.FastModel = *fastModel
	}
	if setFlags["budget-cap"] {
		pol.EnableBudgetCap = *enableBudgetCap
	}
	if setFlags["probe-logprobs"] {
		pol.EnableLogprobProbe = *probeLogprobs
	}
	if setFlags["prm-endpoint"] {
		pol.PRMEndpoint = *prmEndpoint
	}
	if setFlags["cache-ttl"] {
		pol.CacheTTLSeconds = *cacheTTL
		pol.CacheEnabled = *cacheTTL > 0
	}

	if strings.TrimSpace(*upstream) == "" {
		return fmt.Errorf("--upstream is required (or set THINKSCALE_UPSTREAM / --config)")
	}

	policyStore, err := config.NewPolicyStore(pol)
	if err != nil {
		return err
	}

	client := gateway.NewClient(*upstream, *apiKey, 180*time.Second)
	classifier := hardness.NewClassifier(client)
	store := metrics.NewStore(*traceFile)
	orch := rollout.NewOrchestrator(client, rollout.NewPRMScorer(pol.PRMEndpoint), rollout.NewPruneRegistry(), store)
	if pol.CacheEnabled && pol.CacheTTLSeconds > 0 {
		rc := cache.New(pol.CacheMaxEntries, time.Duration(pol.CacheTTLSeconds)*time.Second)
		orch.SetCache(rc)
		store.AttachCache(rc)
	}

	srv, err := cockpit.NewServer(policyStore, client, classifier, orch, store, cockpit.Options{
		EnableCockpit: *enableCockpit,
		DefaultModel:  *model,
		DatasetPath:   *datasetPath,
		ReadOnly:      false,
	})
	if err != nil {
		return err
	}

	return serveGracefully(*listen, srv.Handler(), func() {
		fmt.Printf("thinkscale proxy listening on %s -> upstream %s (model=%s, fast_model=%q, strategy=%s, cockpit=%v)\n",
			*listen, *upstream, *model, pol.FastModel, pol.Strategy, *enableCockpit)
	})
}

func runCockpit(args []string) error {
	fs := flag.NewFlagSet("cockpit", flag.ContinueOnError)
	port := fs.Int("port", 8181, "Port for standalone Cockpit web server")
	traceFile := fs.String("trace-file", "./thinkscale_traces.jsonl", "JSONL trace file to inspect")
	if err := fs.Parse(args); err != nil {
		return err
	}

	policyStore, err := config.NewPolicyStore(config.DefaultPolicy())
	if err != nil {
		return err
	}
	store := metrics.NewStore(*traceFile)
	srv, err := cockpit.NewServer(policyStore, nil, hardness.NewClassifier(nil), nil, store, cockpit.Options{
		EnableCockpit: true,
		ReadOnly:      true,
	})
	if err != nil {
		return err
	}
	addr := fmt.Sprintf(":%d", *port)
	return serveGracefully(addr, srv.Handler(), func() {
		fmt.Printf("thinkscale standalone cockpit listening on %s (trace-file=%s)\n", addr, *traceFile)
	})
}

func runExportDPO(args []string) error {
	fs := flag.NewFlagSet("export-dpo", flag.ContinueOnError)
	traceFile := fs.String("trace-file", "./thinkscale_traces.jsonl", "Input JSONL session trace file")
	output := fs.String("output", "./reports/thinkscale_dpo_pairs.jsonl", "Output JSONL DPO preference pairs path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if _, err := os.Stat(*traceFile); err != nil {
		return fmt.Errorf("trace file not found: %s", *traceFile)
	}
	store := metrics.NewStore(*traceFile)
	sessions := store.ListSessions(1000)

	if err := os.MkdirAll(filepath.Dir(*output), 0755); err != nil {
		return err
	}
	f, err := os.Create(*output)
	if err != nil {
		return err
	}
	defer f.Close()

	count, err := rollout.WriteDPOJSONL(f, sessions)
	if err != nil {
		return err
	}
	fmt.Printf("Exported %d DPO preference pairs to %s\n", count, *output)
	return nil
}

func runProbe(args []string) error {
	fs := flag.NewFlagSet("probe", flag.ContinueOnError)
	minBudget := fs.Int("min-budget", 256, "Minimum reasoning token budget")
	maxBudget := fs.Int("max-budget", 16384, "Maximum reasoning token budget")
	gamma := fs.Float64("gamma", 1.8, "Power-law exponent")
	fastModel := fs.String("fast-model", "", "Optional fast model for trivial prompts")
	jsonOut := fs.Bool("json", false, "Output JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	prompt := strings.TrimSpace(strings.Join(fs.Args(), " "))
	if prompt == "" {
		return fmt.Errorf("prompt text required: thinkscale probe \"<prompt>\"")
	}

	pol := config.DefaultPolicy()
	pol.MinBudget = *minBudget
	pol.MaxBudget = *maxBudget
	pol.Gamma = *gamma
	pol.FastModel = *fastModel
	if err := pol.Validate(); err != nil {
		return err
	}

	classifier := hardness.NewClassifier(nil)
	res := classifier.Assess(context.Background(), pol, "", "deepseek-reasoner", nil, prompt)

	if *jsonOut {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(res)
	}

	fmt.Printf("Hardness H(Q)    : %.3f\n", res.Hardness)
	fmt.Printf("Allocated Budget : %d tokens (range %d..%d, gamma=%.2f)\n", res.Budget, pol.MinBudget, pol.MaxBudget, pol.Gamma)
	fmt.Printf("Selected Tier    : %s (target_model=%s, effort=%s, rollouts=%d)\n", res.Strategy, res.TargetModel, res.ReasoningEffort, res.Rollouts)
	fmt.Printf("Classifier Time  : %.3f ms\n", res.LatencyMs)
	fmt.Printf("Features         : words=%d constraints=%d symbolic=%d code=%d nesting=%d trivial=%v\n",
		res.Features.WordCount, res.Features.ConstraintHits, res.Features.SymbolicHits,
		res.Features.CodeHits, res.Features.MaxNestingDepth, res.Features.TrivialMatch)
	return nil
}

func runBenchmark(args []string) error {
	fs := flag.NewFlagSet("benchmark", flag.ContinueOnError)
	configPath := fs.String("config", "", "Optional YAML/JSON configuration file")
	dataset := fs.String("dataset", "./evals/mixed_reasoning.jsonl", "JSONL dataset path")
	upstream := fs.String("upstream", os.Getenv("THINKSCALE_UPSTREAM"), "Upstream OpenAI/vLLM base URL")
	apiKey := fs.String("api-key", os.Getenv("THINKSCALE_API_KEY"), "Upstream Bearer API key")
	model := fs.String("model", "thinkscale-sim-r1", "Target model identifier")
	rollouts := fs.Int("rollouts", 3, "Parallel rollouts for hard items")
	strategy := fs.String("strategy", "mcts", "Strategy for complex queries: auto|mcts|best_of_n|adaptive")
	minBudget := fs.Int("min-budget", 256, "Minimum reasoning token budget")
	maxBudget := fs.Int("max-budget", 16384, "Maximum reasoning token budget")
	sweep := fs.Bool("sweep", true, "Run multi-regime Pareto sweep")
	output := fs.String("output", "./reports/thinkscale_benchmark.json", "Output JSON report path")
	if err := fs.Parse(args); err != nil {
		return err
	}

	setFlags := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) { setFlags[f.Name] = true })

	pol := config.DefaultPolicy()
	if *configPath != "" {
		fc, err := config.LoadFile(*configPath)
		if err != nil {
			return err
		}
		pol = fc.Policy
		if !setFlags["upstream"] && fc.Upstream != "" {
			*upstream = fc.Upstream
		}
		if !setFlags["api-key"] && fc.APIKey != "" {
			*apiKey = fc.APIKey
		}
		if !setFlags["model"] && fc.Model != "" {
			*model = fc.Model
		}
		if !setFlags["dataset"] && fc.Dataset != "" {
			*dataset = fc.Dataset
		}
	}

	if strings.TrimSpace(*upstream) == "" {
		return fmt.Errorf("--upstream is required (e.g., start `thinkscale sim-upstream` or point at vLLM/DeepSeek)")
	}

	items, err := bench.LoadDataset(*dataset)
	if err != nil {
		return err
	}

	if setFlags["min-budget"] {
		pol.MinBudget = *minBudget
	}
	if setFlags["max-budget"] {
		pol.MaxBudget = *maxBudget
	}
	if setFlags["rollouts"] {
		pol.Rollouts = *rollouts
	}
	if setFlags["strategy"] {
		pol.Strategy = config.Strategy(strings.ToLower(*strategy))
	}
	if err := pol.Validate(); err != nil {
		return err
	}

	client := gateway.NewClient(*upstream, *apiKey, 180*time.Second)
	classifier := hardness.NewClassifier(client)
	store := metrics.NewStore("")
	orch := rollout.NewOrchestrator(client, rollout.NewPRMScorer(pol.PRMEndpoint), rollout.NewPruneRegistry(), store)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	report, err := bench.Run(ctx, client, classifier, orch, pol, *model, items, *sweep)
	if err != nil {
		return err
	}

	if *output != "" {
		if err := os.MkdirAll(filepath.Dir(*output), 0755); err != nil {
			return err
		}
		b, err := json.MarshalIndent(report, "", "  ")
		if err != nil {
			return err
		}
		if err := os.WriteFile(*output, b, 0644); err != nil {
			return err
		}
	}

	fmt.Printf("Dataset Items         : %d\n", report.DatasetCount)
	fmt.Printf("Baseline Accuracy     : %.1f%% (%d reasoning tokens)\n", report.BaselineAccuracyPct, report.BaselineReasoningToks)
	fmt.Printf("thinkscale Accuracy   : %.1f%% (%d reasoning tokens, delta %+.1f%%)\n", report.ThinkscaleAccuracyPct, report.ThinkscaleReasoningToks, report.AccuracyDeltaPct)
	fmt.Printf("Token Reduction       : %.1f%%\n", report.TokenReductionPct)
	fmt.Printf("Avg Routing Latency   : %.3f ms\n", report.AvgRoutingMs)
	fmt.Printf("Pruned / Consensus    : %d pruned, %d consensus early exits\n", report.TotalPrunedBranches, report.TotalConsensusExits)
	if *output != "" {
		fmt.Printf("Report Written        : %s\n", *output)
	}
	return nil
}

func runSimUpstream(args []string) error {
	fs := flag.NewFlagSet("sim-upstream", flag.ContinueOnError)
	listen := fs.String("listen", ":18080", "Listen address for deterministic SSE reasoning upstream")
	model := fs.String("model", "thinkscale-sim-r1", "Simulated model ID")
	stepDelay := fs.Duration("step-delay", 15*time.Millisecond, "Simulated streaming delay per reasoning step")
	if err := fs.Parse(args); err != nil {
		return err
	}

	srv := sim.NewServer(*model, *stepDelay)
	return serveGracefully(*listen, srv.Handler(), func() {
		fmt.Printf("thinkscale sim-upstream listening on %s (model=%s, step-delay=%s)\n", *listen, *model, *stepDelay)
	})
}

func serveGracefully(addr string, handler http.Handler, onStart func()) error {
	httpSrv := &http.Server{
		Addr:              addr,
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		if onStart != nil {
			onStart()
		}
		if err := httpSrv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
		close(errCh)
	}()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(sigCh)

	select {
	case err := <-errCh:
		return err
	case <-sigCh:
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		return httpSrv.Shutdown(ctx)
	}
}
