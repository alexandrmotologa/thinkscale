<p align="center">
  <img src="docs/images/logo.png?raw=true" alt="thinkscale Owl Mascot Logo" width="136" style="border-radius: 24px;" />
</p>

<h1 align="center">thinkscale</h1>

<p align="center">
  <a href="https://github.com/alexandrmotologa/thinkscale/actions"><img src="https://img.shields.io/github/actions/workflow/status/alexandrmotologa/thinkscale/ci.yml?branch=main&style=flat-square" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/Go-1.27-00ADD8?style=flat-square&logo=go&logoColor=white" alt="Go 1.27" />
  <img src="https://img.shields.io/badge/Protocol-OpenAI%20%2F%20vLLM%20SSE-0ea5e9?style=flat-square" alt="OpenAI and vLLM SSE" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-34d399?style=flat-square" alt="MIT License" /></a>
</p>

`thinkscale` is an autonomous test-time compute optimizer and OpenAI-compatible reverse proxy written in Go. It estimates prompt complexity in under 2ms, scales reasoning token budgets dynamically, runs parallel Best-of-N or MCTS-lite rollouts for hard problems, prunes failing reasoning branches mid-stream using a step-level Process Reward Model (PRM), and short-circuits on early-exit consensus.

The proxy ships as a single binary with an embedded Tree-of-Thoughts web cockpit on port 8181.

## Live demo

<p align="center">
  <img src="docs/images/thinkscale_demo.gif?raw=true" alt="thinkscale Cockpit Live Demo" width="100%" />
</p>

## Cockpit showcase

| Tree-of-Thoughts & PRM Inspector | Winner vs. Pruned Branch Diff |
| :---: | :---: |
| <img src="docs/images/thinkscale_cockpit_tree.png?raw=true" alt="Tree of Thoughts Visualizer" width="100%" /> | <img src="docs/images/thinkscale_branch_diff.png?raw=true" alt="Winner vs Pruned Branch Diff" width="100%" /> |

| Empirical Pareto Frontier | Policy Tuner & Sub-2ms Hardness Probe | Responsive Mobile View (390px) |
| :---: | :---: | :---: |
| <img src="docs/images/thinkscale_pareto.png?raw=true" alt="Pareto Frontier Chart" width="100%" /> | <img src="docs/images/thinkscale_policy_probe.png?raw=true" alt="Runtime Policy and Hardness Probe" width="100%" /> | <img src="docs/images/thinkscale_mobile.png?raw=true" alt="Mobile Responsive Cockpit" width="210" /> |

## Why thinkscale

Reasoning models such as DeepSeek-R1, OpenAI o1/o3-mini, and QwQ-32B emit internal chain-of-thought tokens (`<think>...</think>` or `reasoning_content`) before producing a final answer. Static token limits create two production problems:

- **Over-thinking trivial requests**: Simple lookups and formatting prompts burn thousands of reasoning tokens unnecessarily.
- **Unchecked trajectory drift**: When a multi-step proof or coding derivation makes an arithmetic or logical error early in `<think>`, standard autoregressive decoding keeps generating along the broken path until the token ceiling is hit.

`thinkscale` solves both at the inference gateway layer without modifying model weights.

## Core capabilities

- **Sub-2ms Query Hardness Estimator**: Scores each incoming prompt $\mathcal{H}(Q) \in [0, 1]$ using zero-regex syntactic constraint scanning, symbolic math/code depth, multi-turn conversation context weighting, and an optional 1-token `logprobs` entropy probe.
- **Cross-Model Tiered Routing & Budget Allocator**: Maps hardness to reasoning budget $B_{\text{reason}}(Q) = B_{\text{min}} + (B_{\text{max}} - B_{\text{min}}) \cdot \mathcal{H}(Q)^{\gamma}$ and routes trivial queries to an optional `--fast-model` while reserving reasoning models for complex prompts.
- **Adaptive Routing Tiers**:
  - `direct` ($\mathcal{H} < 0.35$): Fast single-path pass-through with minimal reasoning budget (and optional fast-model routing).
  - `adaptive` ($0.35 \le \mathcal{H} < 0.70$): Monitored reasoning stream with active runaway budget enforcement and PRM step scoring.
  - `mcts` / `best_of_n` ($\mathcal{H} \ge 0.70$): Parallel exploratory rollouts with live dead-branch pruning, UCB1 MCTS prefix forking (`assistant` prefill or OpenAI-strict `prompt` continuation), and progressive SSE keep-alive.
- **Pure Go Step-Level PRM Verifier**: Parses reasoning steps in real time, verifies inline arithmetic equations, modular congruences (`modPow`), cross-step variable substitutions, and embedded JSON/Go syntax, detects repetition loops and contradictions, and optionally queries an external HTTP PRM scorer.
- **Early-Exit Invariant Consensus & Deterministic Cache**: Extracts canonical candidate answers across parallel branches, cancels redundant streams at quorum ($\alpha_{\text{consensus}} \ge 0.60$), and caches deterministic completions in a bounded LRU+TTL store.
- **OpenAI Tools, Structured Outputs & DPO Export**: Preserves `tools`, `tool_choice`, `tool_calls`, and `response_format` (`json_object` / `json_schema`), supports per-request `X-Thinkscale-*` header overrides, and exports `(chosen, rejected)` DPO/PRM preference pairs via `GET /api/export/dpo` or `thinkscale export-dpo`.
- **Embedded Web Cockpit (port 8181)**: Real-time Tree-of-Thoughts SVG graph with zoom/pan, session search/filters, side-by-side winner vs. pruned branch diff view, manual live branch pruning, empirical Pareto frontier chart, runtime policy tuner, and live query playground.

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

### Start with a YAML config file

See [thinkscale.example.yaml](thinkscale.example.yaml) for declarative policy, `fast_model`, caching, and per-model FinOps pricing:

```bash
./thinkscale start --config ./thinkscale.example.yaml
```

### Export DPO / PRM training pairs

```bash
./thinkscale export-dpo --trace-file ./thinkscale_traces.jsonl --output ./reports/thinkscale_dpo_pairs.jsonl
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
