# thinkscale

`thinkscale` is an autonomous test-time compute optimizer and OpenAI-compatible reverse proxy written in Go. It estimates prompt complexity in under 2ms, scales reasoning token budgets dynamically, runs parallel Best-of-N or MCTS-lite rollouts for hard problems, prunes failing reasoning branches mid-stream using a step-level Process Reward Model (PRM), and short-circuits on early-exit consensus.

The proxy ships as a single binary with an embedded Tree-of-Thoughts web cockpit on port 8181.

## Why thinkscale

Reasoning models such as DeepSeek-R1, OpenAI o1/o3-mini, and QwQ-32B emit internal chain-of-thought tokens (`<think>...</think>` or `reasoning_content`) before producing a final answer. Static token limits create two production problems:

- **Over-thinking trivial requests**: Simple lookups and formatting prompts burn thousands of reasoning tokens unnecessarily.
- **Unchecked trajectory drift**: When a multi-step proof or coding derivation makes an arithmetic or logical error early in `<think>`, standard autoregressive decoding keeps generating along the broken path until the token ceiling is hit.

`thinkscale` solves both at the inference gateway layer without modifying model weights.

## Core capabilities

- **Sub-2ms Query Hardness Estimator**: Scores each incoming prompt $\mathcal{H}(Q) \in [0, 1]$ using zero-regex syntactic constraint scanning, symbolic math/code depth, structural complexity, and an optional 1-token `logprobs` entropy probe.
- **Power-Law Budget Allocator**: Maps hardness to reasoning budget $B_{\text{reason}}(Q) = B_{\text{min}} + (B_{\text{max}} - B_{\text{min}}) \cdot \mathcal{H}(Q)^{\gamma}$ and injects `max_completion_tokens`, `max_tokens`, and `reasoning_effort` per request.
- **Adaptive Routing Tiers**:
  - `direct` ($\mathcal{H} < 0.35$): Fast single-path pass-through with minimal reasoning budget.
  - `adaptive` ($0.35 \le \mathcal{H} < 0.70$): Monitored reasoning stream with active runaway budget enforcement and PRM step scoring.
  - `mcts` / `best_of_n` ($\mathcal{H} \ge 0.70$): Parallel exploratory rollouts with live dead-branch pruning and MCTS-lite prefix forking.
- **Pure Go Step-Level PRM Verifier**: Parses reasoning steps in real time (`Step N:`, `Therefore,`, paragraph breaks), verifies inline arithmetic equations via a recursive-descent math evaluator, detects repetition loops and contradictions, and optionally queries an external HTTP PRM scorer.
- **Early-Exit Invariant Consensus**: Extracts canonical candidate answers (`\boxed{...}`, `Answer: ...`, final numeric/symbolic results) across parallel branches and cancels redundant streams once quorum ($\alpha_{\text{consensus}} \ge 0.60$) is reached.
- **Active Budget-Cap Synthesis**: When an upstream stream exceeds its allocated reasoning budget inside `<think>`, `thinkscale` halts generation and triggers a fast continuation with `</think>` closed to emit a complete final answer.
- **Embedded Web Cockpit (port 8181)**: Real-time Tree-of-Thoughts SVG graph, step-by-step PRM inspection, manual live branch pruning, token/cost FinOps telemetry, empirical Pareto frontier chart, runtime policy tuner, and live query playground.

## Quick start

### Build from source

```bash
git clone https://github.com/alexandrmotologa/thinkscale.git
cd thinkscale
go build -ldflags="-s -w" -o thinkscale ./cmd/thinkscale
```

### Start the proxy and cockpit

```bash
# Point thinkscale at DeepSeek, OpenAI, vLLM, or Ollama
./thinkscale start \
  --listen ":8181" \
  --upstream "https://api.deepseek.com/v1" \
  --api-key "$DEEPSEEK_API_KEY" \
  --model "deepseek-reasoner" \
  --min-budget 256 \
  --max-budget 8192 \
  --rollouts 3 \
  --strategy mcts \
  --cockpit
```

Send standard OpenAI-compatible requests to `http://localhost:8181/v1/chat/completions` and open the Cockpit at `http://localhost:8181/`.

### Try locally without an external API key

`thinkscale` includes a deterministic local streaming reasoning upstream (`sim-upstream`) for offline testing, verification, and reproducible benchmarks:

```bash
# Terminal 1: start the local streaming reasoning test server
./thinkscale sim-upstream --listen ":18080"

# Terminal 2: start thinkscale pointed at the local test server
./thinkscale start \
  --listen ":8181" \
  --upstream "http://127.0.0.1:18080/v1" \
  --model "thinkscale-sim-r1" \
  --strategy mcts \
  --rollouts 3 \
  --cockpit
```

### Probe prompt hardness in the CLI

```bash
./thinkscale probe "What is the capital of Japan?"
./thinkscale probe "Prove that for every prime p > 3, p^2 - 1 is divisible by 24. Show all algebraic steps modulo 24."
```

### Run a benchmark

```bash
./thinkscale benchmark \
  --dataset ./evals/mixed_reasoning.jsonl \
  --upstream "http://127.0.0.1:18080/v1" \
  --model "thinkscale-sim-r1" \
  --rollouts 3 \
  --strategy mcts \
  --output ./reports/thinkscale_benchmark.json
```

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md)
- [Hardness, PRM, and Consensus Algorithms](docs/ALGORITHM.md)
- [HTTP Proxy and Cockpit API Reference](docs/API.md)
- [Benchmarking and FinOps Telemetry](docs/BENCHMARKS.md)
- [Master Engineering Plan](MASTER_PLAN.md)

## Testing

```bash
go test -race -v ./...
go test -bench=. -benchmem ./pkg/... ./test/...
```

## License

MIT. See [LICENSE](LICENSE).
