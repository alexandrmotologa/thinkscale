# HTTP Proxy and Cockpit API Reference

## OpenAI-Compatible Proxy Endpoints

- `POST /v1/chat/completions`: Accepts standard OpenAI chat completion payloads (`model`, `messages`, `stream`, `temperature`, `max_tokens`, `max_completion_tokens`, `reasoning_effort`, `tools`, `tool_choice`, `response_format`).
  - Optional per-request override headers:
    - `X-Thinkscale-Strategy`: Override routing tier (`auto`, `mcts`, `best_of_n`, `adaptive`, `direct`).
    - `X-Thinkscale-Rollouts`: Override parallel rollout count (`1..16`).
    - `X-Thinkscale-Max-Budget`: Override maximum reasoning token budget.
    - `X-Thinkscale-No-Cache`: Set `true` to bypass the deterministic reasoning cache.
  - Response headers added by `thinkscale`:
    - `X-Thinkscale-Session-ID`: Unique session identifier visible in the Cockpit.
    - `X-Thinkscale-Hardness`: Computed hardness score (`0.000` to `1.000`).
    - `X-Thinkscale-Budget`: Dynamically allocated reasoning token budget.
    - `X-Thinkscale-Strategy`: Selected execution tier (`direct`, `adaptive`, `best_of_n`, `mcts`).
    - `X-Thinkscale-Target-Model`: Upstream model routed to (reflecting `--fast-model` if selected).
    - `X-Thinkscale-Cache`: `HIT` or `MISS`.
    - `X-Thinkscale-Routing-Ms`: Hardness estimation and routing latency in milliseconds.
    - `X-Thinkscale-Saved-Tokens`: Estimated reasoning tokens avoided via budget scaling, pruning, cache, and early-exit consensus.
- `GET /v1/models`: Proxies or returns available model definitions.
- `GET /healthz`: Returns `200 OK` JSON health status and memory statistics.
- `GET /metrics`: Prometheus text exposition for request counts, hardness histogram, token savings, pruned branches, and routing latency.

## Cockpit & Management Endpoints

- `GET /`: Embedded Tree-of-Thoughts Web Cockpit UI.
- `GET /api/overview`: Aggregate FinOps telemetry, memory usage (`Alloc`, `HeapSys`), active policy, and recent sessions.
- `GET /api/sessions`: List of recorded reasoning sessions with branch trees and PRM step scores.
- `GET /api/sessions/{id}`: Full node-link tree and step telemetry for a single session.
- `POST /api/sessions/{id}/branches/{branchId}/prune`: Manually cancels an active reasoning branch mid-stream.
- `GET /api/policy`: Current runtime policy (`min_budget`, `max_budget`, `gamma`, `prune_threshold`, `consensus_quorum`, `rollouts`, `strategy`).
- `PATCH /api/policy`: Updates routing, PRM, and consensus parameters at runtime without restarting the proxy.
- `POST /api/probe`: Evaluates prompt hardness, feature breakdown, and token budget allocation in under 2ms.
- `POST /api/playground`: Dispatches a live prompt through the proxy pipeline and returns the session ID and final telemetry.
- `POST /api/benchmark`: Runs the evaluation suite against the active upstream and populates empirical Pareto frontier data.
- `GET /api/pareto`: Returns empirical Pareto frontier points across policy operating regimes.
- `GET /api/export/dpo`: Exports mined `(chosen, rejected)` DPO/PRM preference pairs from multi-path sessions as downloadable JSONL.
- `GET /api/events`: Server-Sent Events stream pushing live node creation, PRM score updates, branch pruning, and consensus events to the UI.
