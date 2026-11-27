# Benchmarking and FinOps Telemetry

## Measuring cost reduction and accuracy

`thinkscale benchmark` compares two execution modes side by side on a JSONL dataset containing prompts, difficulty tags, and reference answers:

1. **Baseline mode**: Dispatches every prompt with static `max_budget` reasoning tokens and single-path greedy decoding (`rollouts = 1`, no pruning).
2. **thinkscale mode**: Routes each prompt through the hardness estimator, dynamic power-law budget allocator, step-level PRM pruner, and multi-path consensus orchestrator.

For each item, the benchmark runner verifies final extracted answers against ground truth using canonical symbolic/numeric normalization (`pkg/rollout/consensus.go`) and records:

- Exact-match accuracy (`baseline_accuracy` vs `thinkscale_accuracy`)
- Prompt, reasoning, completion, and saved tokens
- Estimated dollar cost using configurable model pricing (`input_per_1m`, `output_per_1m`)
- Routing overhead (`p50`, `p95` in milliseconds)
- Pruned branches and early-exit consensus events

## Dataset format

Each line in an evaluation `.jsonl` file is a JSON object:

```json
{"id": "math-01", "category": "math", "difficulty": "hard", "prompt": "Find the remainder when 7^2026 is divided by 100.", "answer": "49"}
```

See [evals/mixed_reasoning.jsonl](../evals/mixed_reasoning.jsonl) for the included mixed-difficulty evaluation set.

## Pareto frontier sweep

The Cockpit Pareto chart and `/api/pareto` combine empirical results across budget exponents ($\gamma$) and PRM pruning thresholds ($\theta_{\text{prune}}$), allowing operators to inspect the trade-off between reasoning compute savings and accuracy before adjusting live policy sliders.
