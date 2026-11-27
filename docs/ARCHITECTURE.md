# Architecture Overview

`thinkscale` sits between AI applications and OpenAI-compatible reasoning backends (DeepSeek, OpenAI, vLLM, SGLang, Ollama). Every request to `/v1/chat/completions` passes through four sequential stages before tokens are returned to the caller.

## Request lifecycle

1. **Classification (`pkg/hardness`)**: Extracts lexical, constraint, and symbolic features from the user prompt and conversation context using zero-regex byte/rune scanners. Computes $\mathcal{H}(Q) \in [0, 1]$ and maps it to a target reasoning budget $B_{\text{reason}}(Q)$ and routing strategy (`direct`, `adaptive`, `best_of_n`, or `mcts`).
2. **Gateway multiplexing (`pkg/gateway`)**: Converts the incoming request into one or more upstream streaming requests, injecting calibrated token limits and `reasoning_effort`. Incoming `Authorization` headers pass through unless `--api-key` is configured globally.
3. **Real-time rollout supervision (`pkg/rollout`)**:
   - Normalizes SSE chunks across both `<think>...</think>` inline tags and `delta.reasoning_content` / `delta.reasoning` fields.
   - Splits reasoning text into discrete logical steps and scores each step with the Process Reward Model (`prm.go`).
   - Cancels failing rollouts (`C(T_t) < theta_prune`) immediately via Go `context.CancelFunc`, closing the underlying HTTP stream to stop upstream token generation.
   - In `mcts` mode, reallocates pruned worker slots by forking a new rollout seeded with the highest-scoring sibling step prefix.
   - Halts redundant rollouts as soon as candidate answers satisfy the consensus quorum (`alpha_consensus`).
4. **Telemetry and Cockpit streaming (`pkg/metrics`, `pkg/cockpit`)**: Records routing overhead, token usage, saved tokens, dollar cost, and tree node transitions in a bounded in-memory ring buffer, broadcasting live updates over `/api/events` to connected Cockpit clients.

## Memory and latency design

- **No CGO or heavy runtime dependencies**: Built purely with the Go standard library (`net/http`, `encoding/json`, `embed`, `sync`).
- **Bounded ring buffers**: Stores up to the most recent 250 reasoning sessions in memory so RSS remains under 20 MB during sustained operation.
- **Zero-regex feature extraction**: Hardness classification scans UTF-8 runes and lowercase ASCII keywords in a single pass, executing in microseconds rather than milliseconds.
