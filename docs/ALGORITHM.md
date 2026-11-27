# Algorithms and Mathematical Model

## 1. Query Hardness Estimation

`pkg/hardness` evaluates four structural feature groups from the prompt text:

- **Constraint density**: Counts formal conditions and algorithmic keywords (`prove`, `derive`, `invariant`, `modulo`, `complexity`, `O(`, `subject to`, `if and only if`, `at least`, `at most`, `edge case`).
- **Symbolic and code depth**: Counts LaTeX commands (`\frac`, `\sum`, `\int`, `\equiv`, `\pmod`), mathematical operators, equation signs, code blocks, and maximum bracket nesting depth.
- **Structural complexity**: Measures clause density, multi-question prompts, and normalized token length.
- **Trivial prior**: Detects short factual lookups, greetings, and simple formatting tasks to prevent over-allocation on simple prompts.

The raw linear combination passes through a logistic sigmoid:

$$\mathcal{H}(Q) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

When `--probe-logprobs` is enabled and the static score lies in the ambiguous band `[0.30, 0.65]`, `thinkscale` performs a bounded 1-token upstream call (`max_tokens=1, logprobs=true, top_logprobs=5`) and blends the normalized Shannon entropy of the top next-token probabilities into the final score.

## 2. Dynamic Reasoning Budget Allocation

The allocated reasoning ceiling scales smoothly between `B_min` and `B_max`:

$$B_{\text{reason}}(Q) = B_{\text{min}} + (B_{\text{max}} - B_{\text{min}}) \cdot \mathcal{H}(Q)^{\gamma}$$

Default parameters: `B_min = 256`, `B_max = 16384`, `gamma = 1.8`.

Routing selection:
- `H(Q) < 0.35`: `direct` (1 rollout, `reasoning_effort = "low"`).
- `0.35 <= H(Q) < 0.70`: `adaptive` (1 monitored rollout, `reasoning_effort = "medium"`).
- `H(Q) >= 0.70`: `best_of_n` or `mcts` (configured `N` parallel rollouts, `reasoning_effort = "high"`).

## 3. Step-Level Process Reward Model (PRM)

Each reasoning stream is segmented on step transitions (`\n\n`, `Step N:`, `Therefore,`, `Wait,`, `Check:`). For every step $s_t$, `pkg/rollout/prm.go` computes $r_t \in [0.05, 0.99]$ from four deterministic checks (plus an optional external PRM HTTP score):

1. **Arithmetic verification (`matheval.go`)**: Parses equations `LHS = RHS` inside the step using a recursive-descent evaluator supporting `+`, `-`, `*`, `/`, `^`, `%`, and parentheses. Exact equality adds positive confidence; a numeric mismatch triggers an immediate penalty (`r_t <= 0.18`).
2. **Repetition and loop detection**: Compares normalized tokens against prior steps in the same branch to detect stuck generation loops.
3. **Contradiction and hedging signals**: Distinguishes constructive self-verification from degenerate confusion loops.
4. **Progress and code syntax balance**: Rewards newly derived intermediate values and balanced delimiter structure.

Cumulative path confidence is tracked as:

$$C(\mathcal{T}_t) = \prod_{k=1}^{t} r_k$$

If $C(\mathcal{T}_t) < \theta_{\text{prune}}$ (default `0.25`), the branch is marked `pruned` and its HTTP request context is canceled immediately.

## 4. Early-Exit Invariant Consensus

`pkg/rollout/consensus.go` extracts candidate conclusions from completed or checkpointed steps (`\boxed{...}`, `Answer: ...`, `Final Answer: ...`, or trailing numeric/symbolic results) and normalizes whitespace, units, and numeric equivalents (`180.0` -> `180`, `\frac{1}{2}` -> `0.5`).

When the fraction of rollouts agreeing on invariant $I^*$ meets `alpha_consensus` (default `0.60`), all remaining in-flight branches are canceled as `consensus_halted` and the highest-confidence branch yielding $I^*$ is returned.
