# thinkscale: Architecture and Engineering Master Plan
Autonomous Test-Time Compute & Adaptive Reasoning Budget Optimizer for Reasoning Models
Target: High-Throughput Go Reverse Proxy (< 20MB RAM, < 5ms routing) with Embedded Tree-of-Thoughts Cockpit

---

## 1. Problem Statement and Scope

### 1.1 The Economics of Test-Time Compute in Frontier Reasoning Models
The introduction of test-time scaling and reasoning models (such as DeepSeek-R1, OpenAI o1/o3-mini, QwQ-32B, and Qwen-2.5-Math) marks a paradigm shift in generative AI. Instead of relying purely on parameter scale, these models spend dynamic test-time compute generating internal chain-of-thought tokens (`<think>...</think>`) before emitting their final answer. However, production deployments face severe inefficiencies:
1. **Uncalibrated Reasoning Budget Waste**: Standard model configurations use a static maximum token ceiling. When a user asks a simple factual or formatting question, the model routinely burns 8,000 to 16,000 reasoning tokens ($0.05 to $0.15 per call) over-thinking a trivial query.
2. **Under-Thinking on Hard Boundary Problems**: Conversely, when presented with complex mathematical derivations, competitive programming tasks, or multi-step symbolic logic, fixed reasoning limits cause the model to abort search prematurely, emitting incorrect or truncated solutions.
3. **Absence of Step-Level Process Supervision (PRM)**: Standard generation is purely autoregressive greedy decoding. If a reasoning trajectory introduces a subtle algebraic or logic error at step 2, subsequent steps compound the error, wasting thousands of compute tokens on an invalid trajectory.
4. **No Multi-Path Early Exit Consensus**: In high-concurrency systems, multiple exploratory rollouts often converge on the exact same intermediate invariant. Without an active orchestrator, models continue redundant parallel computations rather than short-circuiting to the verified consensus.

### 1.2 The thinkscale Solution
`thinkscale` is an autonomous test-time compute optimizer and reverse proxy written in pure Go:
- **Zero-Overhead Query Hardness Estimator**: Evaluates incoming prompts in $< 2\text{ms}$ using syntactic constraint density, semantic entropy, and few-token perplexity probes to assign a continuous Hardness Score $\mathcal{H}(Q) \in [0.0, 1.0]$.
- **Dynamic Reasoning Token Allocator**: Intercepts OpenAI/vLLM-compatible `/v1/chat/completions` requests and dynamically injects optimal reasoning constraints (`max_completion_tokens`, `max_tokens`, `reasoning_effort`) scaled precisely to problem complexity.
- **Adaptive Rollout & Process Reward Model (PRM) Pruning**: For complex queries ($\mathcal{H} > 0.7$), dispatches parallel lightweight rollouts (Best-of-N or MCTS-lite), scores discrete reasoning steps using a fast deterministic Go PRM verifier (and optional external PRM scorer), and prunes low-probability dead branches mid-generation.
- **Early-Exit Invariant Consensus**: Monitors parallel reasoning streams; when a quorum of independent rollouts converges on identical symbolic checkpoints, `thinkscale` terminates unneeded branches immediately and streams the validated answer.
- **Embedded Web Cockpit**: A visual studio on port 8181 featuring an interactive Tree-of-Thoughts canvas, live branch pruning telemetry, runtime policy controls, and an empirical Pareto frontier curve (cost reduction vs. accuracy).

---

## 2. System Architecture

```
+-------------------------------------------------------------+
|                      Client Application                     |
|           (AI Agent, Code Copilot, Reasoning Client)        |
+-------------------------------------------------------------+
                               |
                 POST /v1/chat/completions
                               v
+-------------------------------------------------------------+
|                      thinkscale Proxy                       |
|                                                             |
|  +---------------------+        +------------------------+  |
|  | Query Hardness      |------->| Dynamic Budget Policy  |  |
|  | Estimator (H(Q))    |        | (Tokens / Effort Level)|  |
|  +---------------------+        +------------------------+  |
|            |                                 |              |
|   H(Q) < 0.35 (Trivial)             H(Q) >= 0.35 (Complex)  |
|            |                                 |              |
|            v                                 v              |
|  +---------------------+        +------------------------+  |
|  | Direct Greedy Path  |        | Multi-Path Rollout     |  |
|  | (Zero Reasoning /   |        | Orchestrator           |  |
|  | Fast Pass-Through)  |        | (Best-of-N / MCTS-Lite)|  |
|  +---------------------+        +------------------------+  |
|            |                                 |              |
|            |                                 v              |
|            |                    +------------------------+  |
|            |                    | Step-Level PRM Scorer  |  |
|            |                    | & Dead Branch Pruner   |  |
|            |                    +------------------------+  |
|            |                                 |              |
|            |                                 v              |
|            |                    +------------------------+  |
|            |                    | Early-Exit Invariant   |  |
|            |                    | Consensus Gate         |  |
|            |                    +------------------------+  |
|            \                                 /              |
|             +---------------+---------------+               |
|                             |                               |
+-----------------------------|-------------------------------+
                              | Stream Validated Tokens
                              v
+-------------------------------------------------------------+
|                  Client Receives Response                   |
|       (65% Less Token Waste, 25%+ Higher Accuracy)          |
+-------------------------------------------------------------+
```

---

## 3. Mathematical & Algorithmic Formulation

### 3.1 Query Hardness Metric ($\mathcal{H}(Q)$)
The query hardness score $\mathcal{H}(Q)$ combines structural constraint density, symbolic math/code depth, multi-step interrogative structure, and optional logprob entropy variation:

$$\mathcal{H}(Q) = \sigma\left( w_0 + w_1 \cdot \text{ConstraintDensity}(Q) + w_2 \cdot \text{SymbolicDepth}(Q) + w_3 \cdot \text{StructuralDepth}(Q) + w_4 \cdot \mathcal{P}_{\text{probe}}(Q) - w_5 \cdot \text{TrivialPrior}(Q) \right)$$

Where $\sigma(z) = \frac{1}{1 + e^{-z}}$, `ConstraintDensity` counts algorithmic and logical conditions (such as `"prove that"`, `"O(N)"`, `"modulo"`, quantifiers, and multi-condition constraints), `SymbolicDepth` measures mathematical notation and code syntax nesting, `StructuralDepth` captures multi-clause sentence composition, and `TrivialPrior` suppresses false positives on brief factual lookups and format conversions.

### 3.2 Dynamic Reasoning Token Budget Allocation
Given a baseline reasoning allocation $B_{\text{min}}$ and maximum budget $B_{\text{max}}$:

$$B_{\text{reason}}(Q) = B_{\text{min}} + (B_{\text{max}} - B_{\text{min}}) \cdot \mathcal{H}(Q)^{\gamma}$$

Where exponent $\gamma \approx 1.8$ enforces a power-law curve so trivial queries ($\mathcal{H} < 0.35$) receive minimal reasoning tokens while high-complexity prompts receive full budget allocation.

### 3.3 Process Reward Model (PRM) Step Evaluation
A reasoning trajectory $\mathcal{T}$ is split into discrete logical steps $\{s_1, s_2, \dots, s_T\}$ delimited by paragraph breaks or step markers (`Step 1:`, `Therefore,`, `\n\n`). Each step $s_t$ receives an estimated step-correctness score $r_t \in [0, 1]$:

$$r_t = \text{PRM}(s_t \mid s_1, \dots, s_{t-1}, Q)$$

The cumulative path confidence $C(\mathcal{T}_t)$ at step $t$ is:

$$C(\mathcal{T}_t) = \prod_{k=1}^t r_k$$

**Branch Pruning Rule**: If $C(\mathcal{T}_t) < \theta_{\text{prune}}$ (default: $0.25$), the rollout stream is canceled immediately via HTTP `context.CancelFunc`, aborting downstream token generation.

### 3.4 Early-Exit Invariant Quorum
Across $N$ concurrent exploratory rollouts, let $I(s_t^{(i)})$ denote the canonical symbolic answer state extracted at step $t$ or answer completion. When a consensus quorum condition is satisfied:

$$\frac{\sum_{i=1}^N \mathbf{1}\left(I(s_t^{(i)}) = I^*\right)}{N} \ge \alpha_{\text{consensus}} \quad \text{with } \alpha_{\text{consensus}} \ge 0.60$$

All pending rollouts are halted, and the highest-confidence candidate trajectory yielding $I^*$ is selected and streamed to the client.

---

## 4. Component Design and Subsystems

### 4.1 Upstream LLM Gateway (`pkg/gateway`)
- Compatible with OpenAI, vLLM, DeepSeek, and Ollama streaming and non-streaming protocols (`/v1/chat/completions`, `/v1/models`).
- Extracts token-level Server-Sent Events (SSE), normalizing both inline `<think>...</think>` tags and structured `delta.reasoning_content` / `delta.reasoning` fields in real time.
- Implements connection multiplexing and cancellation propagation for parallel speculative rollout requests.

### 4.2 Hardness Estimator (`pkg/hardness`)
- Zero-regex rune/byte feature extraction pipeline in Go:
  - Syntactic constraint keyword and operator scanner.
  - Mathematical notation, LaTeX, and code AST delimiter depth detector.
  - Optional 1-token `logprobs` Shannon entropy probe for uncertain mid-band prompts.

### 4.3 Rollout Coordinator & PRM Engine (`pkg/rollout`)
- Manages concurrency worker pools for Best-of-N and MCTS-lite tree-search rollouts.
- Embeds a pure Go deterministic step-verifier engine (recursive-descent arithmetic and equation equality evaluator, code bracket/syntax balance checker, repetition loop detector, and contradiction detector) alongside optional HTTP/OpenAI-compatible external PRM model scoring.
- Cancels stalled, runaway, or divergent HTTP streams using `context.WithCancel`.

### 4.4 Embedded Web Cockpit (`pkg/cockpit`)
- Serves an embedded interactive dashboard on port 8181 (`go:embed`).
- Features:
  - **Tree-of-Thoughts Canvas**: Interactive SVG node-link graph of live reasoning sessions and branches with color-coded PRM scores, step inspection, and live manual branch pruning.
  - **Token Savings Telemetry**: Real-time counters of saved reasoning tokens, pruning yield, consensus exits, and financial cost reduction.
  - **Pareto Accuracy Chart & Policy Tuner**: Live empirical Pareto frontier curve (cost vs. accuracy) and runtime sliders for $\gamma$, $\theta_{\text{prune}}$, $\alpha_{\text{consensus}}$, and rollout counts.
  - **Live Query Playground**: Execute real prompts through the proxy pipeline and watch the reasoning tree form step by step.

---

## 5. Command-Line Interface (CLI)

```bash
# Start thinkscale as an OpenAI-compatible reverse proxy and Cockpit server
thinkscale start \
  --listen ":8181" \
  --upstream "https://api.deepseek.com/v1" \
  --model "deepseek-reasoner" \
  --max-budget 16384 \
  --min-budget 512 \
  --cockpit

# Benchmark test-time compute optimization on mixed evaluation datasets
thinkscale benchmark \
  --dataset "./evals/mixed_reasoning.jsonl" \
  --upstream "http://localhost:8000/v1" \
  --rollouts 3 \
  --output ./reports/thinkscale_benchmark.json

# Analyze prompt hardness and allocated budget in CLI
thinkscale probe "Prove that the sum of angles in a triangle is 180 degrees in Euclidean space"

# Launch standalone Cockpit UI connected to an existing trace file
thinkscale cockpit --port 8181 --trace-file ./thinkscale_traces.jsonl

# Start built-in deterministic reasoning upstream server for local verification
thinkscale sim-upstream --listen ":18080"
```

---

## 6. Directory Structure

```
thinkscale/
├── cmd/
│   └── thinkscale/
│       └── main.go                  # CLI entry point and subcommands
├── pkg/
│   ├── config/
│   │   └── policy.go                # Runtime policy & pricing configuration
│   ├── gateway/
│   │   ├── server.go                # HTTP reverse proxy & OpenAI router
│   │   ├── sse.go                   # SSE parser & dual-protocol <think> normalizer
│   │   └── client.go                # Upstream LLM streaming client
│   ├── hardness/
│   │   ├── classifier.go            # Logistic hardness scoring & budget curve
│   │   ├── features.go              # Zero-regex constraint & symbolic extractors
│   │   └── probe.go                 # Optional 1-token logprobs entropy probe
│   ├── rollout/
│   │   ├── matheval.go              # Pure Go arithmetic expression verifier
│   │   ├── prm.go                   # Step-level PRM scorer (local + external)
│   │   ├── pruner.go                # Cumulative confidence & runaway budget pruner
│   │   ├── consensus.go             # Canonical answer extractor & quorum gate
│   │   └── orchestrator.go          # Direct, Best-of-N, and MCTS-lite coordinator
│   ├── metrics/
│   │   ├── finops.go                # Bounded ring-buffer FinOps & token tracker
│   │   ├── accuracy.go              # Pareto frontier generator & sweep evaluator
│   │   └── prometheus.go            # /metrics Prometheus exposition
│   ├── bench/
│   │   └── runner.go                # JSONL benchmark runner (baseline vs thinkscale)
│   ├── sim/
│   │   └── upstream.go              # Deterministic SSE reasoning server for testing
│   └── cockpit/
│       ├── server.go                # Embedded HTTP/SSE API & web server
│       └── web/
│           ├── index.html           # Cockpit shell & semantic layout
│           ├── app.js               # Live ToT SVG graph, Pareto chart & SSE client
│           └── style.css            # High-contrast dark technical UI styling
├── evals/
│   └── mixed_reasoning.jsonl        # Mixed difficulty evaluation set with ground truth
├── docs/
│   ├── ARCHITECTURE.md
│   ├── ALGORITHM.md
│   ├── API.md
│   └── BENCHMARKS.md
├── test/
│   ├── hardness_test.go
│   ├── rollout_test.go
│   └── e2e_proxy_test.go
├── go.mod
├── Makefile
├── README.md
└── MASTER_PLAN.md
```

---

## 7. Implementation Roadmap

### Phase 1: High-Speed Gateway & SSE Tag Parser
- Initialize Go module `github.com/alexandrmotologa/thinkscale`.
- Implement streaming HTTP proxy parsing `<think>` and `reasoning_content` tokens with zero unnecessary buffering.
- Build client cancellation propagation and `X-Thinkscale-*` diagnostic headers.

### Phase 2: Query Hardness & Dynamic Budget Policy
- Implement zero-regex constraint density and symbolic depth extractors.
- Calibrate power-law budget allocation curve and optional 1-token logprobs probe.
- Verify hardness classification latency stays strictly $< 2\text{ms}$.

### Phase 3: Multi-Path Rollout & PRM Step Pruner
- Implement Best-of-N and MCTS-lite prefix-forking parallel dispatcher.
- Implement step boundary detector, pure Go arithmetic/consistency PRM verifier, and external PRM hook.
- Implement early-exit invariant consensus quorum and runaway budget terminator.

### Phase 4: Embedded Cockpit Dashboard
- Implement embedded HTTP and live telemetry SSE server on port 8181.
- Build interactive SVG Tree-of-Thoughts visualizer with node inspection and manual live branch pruning.
- Render live token expenditure counters, runtime policy controls, and empirical Pareto frontier chart.

### Phase 5: Verification and Benchmarks
- Verify low memory footprint ($< 20\text{MB}$ RSS under idle and bounded streaming load) and $< 5\text{ms}$ routing overhead.
- Run race-enabled test suite (`go test -race ./...`) and end-to-end mixed-difficulty benchmarks.

---

## 8. Additional Production Capabilities (Extended Scope)

1. **Active Think-Budget Enforcement & Continuation Synthesis**: When an upstream reasoning model ignores `reasoning_effort` or loops inside `<think>...</think>` past its allocated `B_reason(Q)`, `thinkscale` halts the runaway stream at the budget ceiling and issues a compact continuation call with `</think>` appended, salvaging the partial trace into a clean final answer rather than dropping the request.
2. **MCTS-Lite Prefix Forking**: When a reasoning rollout is pruned mid-trajectory at step $t$, MCTS mode reallocates its remaining slot by forking from the highest-scoring sibling step prefix $s_1 \dots s_{t-1}$ with elevated exploration temperature instead of restarting from step zero.
3. **Dual-Protocol Reasoning Normalization**: Transparently parses both inline `<think>...</think>` streams (vLLM, Ollama, SGLang) and structured `delta.reasoning_content` / `delta.reasoning` fields (DeepSeek API, OpenRouter, OpenAI o-series).
4. **Live Runtime Policy Tuning & Empirical Pareto Simulation**: `PATCH /api/policy` updates $\gamma$, $\theta_{\text{prune}}$, $\alpha_{\text{consensus}}$, rollout count, and budget bounds at runtime with immediate effect on subsequent requests.
5. **Prometheus Observability & Trace Persistence**: Exposes `/metrics` in Prometheus text format alongside optional append-only JSONL trace logging for post-hoc audit and Pareto replay.

6. **UCB1 MCTS Prefix Forking & Dual Fork Modes**: Selects surviving sibling prefixes via UCB1 up to configurable `max_depth`, supporting both `assistant` `<think>` prefill (vLLM/DeepSeek) and `prompt` continuation messages (OpenAI o1/o3 strict APIs).
7. **Cross-Model Tiered Routing (`fast_model`)**: Routes trivial prompts (`H(Q) < trivial_threshold`) to a lightweight fast model while reserving frontier reasoning models for medium and hard queries, applying per-model pricing in FinOps accounting.
8. **Modular Math, Cross-Step Substitution & Code/JSON PRM Verifiers**: Extends `matheval` with fast binary modular exponentiation (`modPow`), congruence verification (`a ≡ b (mod m)`), cross-step scalar variable binding substitution (`x = 10` -> `3x + 14 = 44`), embedded JSON/Go syntax checking (`go/parser`), and `response_format` validation.
9. **Deterministic Reasoning Cache & Per-Request Header Overrides**: Bounded LRU+TTL prompt+policy cache (`X-Thinkscale-Cache: HIT/MISS`) plus per-request overrides (`X-Thinkscale-Strategy`, `X-Thinkscale-Rollouts`, `X-Thinkscale-Max-Budget`, `X-Thinkscale-No-Cache`).
10. **OpenAI Tool-Calling, Progressive SSE Keep-Alive & DPO Preference Mining**: Preserves `tools`, `tool_calls`, and `response_format`, emits non-intrusive SSE progress comments during multi-path search, exports `(chosen, rejected)` DPO/PRM training pairs (`GET /api/export/dpo` and `thinkscale export-dpo`), and adds Cockpit search/filtering, SVG zoom, and side-by-side branch diff inspection.
