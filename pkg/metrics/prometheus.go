package metrics

import (
	"fmt"
	"net/http"
	"strings"
)

// PrometheusHandler exposes live proxy metrics in standard Prometheus text format.
func PrometheusHandler(store *Store) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		ov := store.Overview()
		var b strings.Builder
		b.WriteString("# HELP thinkscale_requests_total Total chat completion requests processed.\n")
		b.WriteString("# TYPE thinkscale_requests_total counter\n")
		fmt.Fprintf(&b, "thinkscale_requests_total{tier=\"direct\"} %d\n", ov.DirectRequests)
		fmt.Fprintf(&b, "thinkscale_requests_total{tier=\"adaptive\"} %d\n", ov.AdaptiveRequests)
		fmt.Fprintf(&b, "thinkscale_requests_total{tier=\"multipath\"} %d\n", ov.MultiPathRequests)

		b.WriteString("# HELP thinkscale_tokens_total Total tokens processed or saved.\n")
		b.WriteString("# TYPE thinkscale_tokens_total counter\n")
		fmt.Fprintf(&b, "thinkscale_tokens_total{kind=\"prompt\"} %d\n", ov.TotalPromptTokens)
		fmt.Fprintf(&b, "thinkscale_tokens_total{kind=\"reasoning\"} %d\n", ov.TotalReasoningTokens)
		fmt.Fprintf(&b, "thinkscale_tokens_total{kind=\"answer\"} %d\n", ov.TotalAnswerTokens)
		fmt.Fprintf(&b, "thinkscale_tokens_total{kind=\"saved\"} %d\n", ov.TotalSavedTokens)

		b.WriteString("# HELP thinkscale_branches_pruned_total Total dead or halted reasoning branches.\n")
		b.WriteString("# TYPE thinkscale_branches_pruned_total counter\n")
		fmt.Fprintf(&b, "thinkscale_branches_pruned_total %d\n", ov.PrunedBranches)

		b.WriteString("# HELP thinkscale_consensus_exits_total Total early-exit consensus completions.\n")
		b.WriteString("# TYPE thinkscale_consensus_exits_total counter\n")
		fmt.Fprintf(&b, "thinkscale_consensus_exits_total %d\n", ov.ConsensusExits)

		b.WriteString("# HELP thinkscale_routing_latency_ms Routing and hardness classification latency in ms.\n")
		b.WriteString("# TYPE thinkscale_routing_latency_ms gauge\n")
		fmt.Fprintf(&b, "thinkscale_routing_latency_ms{stat=\"avg\"} %.4f\n", ov.AvgRoutingMs)
		fmt.Fprintf(&b, "thinkscale_routing_latency_ms{stat=\"p95\"} %.4f\n", ov.P95RoutingMs)

		b.WriteString("# HELP thinkscale_memory_mb Process memory usage in megabytes.\n")
		b.WriteString("# TYPE thinkscale_memory_mb gauge\n")
		fmt.Fprintf(&b, "thinkscale_memory_mb{kind=\"heap_alloc\"} %.2f\n", ov.HeapAllocMB)
		fmt.Fprintf(&b, "thinkscale_memory_mb{kind=\"sys\"} %.2f\n", ov.SysMemMB)

		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		_, _ = w.Write([]byte(b.String()))
	}
}
