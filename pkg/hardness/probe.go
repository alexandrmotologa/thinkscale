package hardness

import (
	"context"
	"math"
	"time"

	"github.com/alexandrmotologa/thinkscale/pkg/gateway"
)

// ProbeEntropy issues a bounded 1-token request with top_logprobs=5 to measure
// initial next-token Shannon entropy H = -sum(p_i * log2(p_i)) / log2(k).
// Returns (normalizedEntropy, used). If the upstream omits logprobs or times out,
// it falls back cleanly to (0, false).
func ProbeEntropy(ctx context.Context, client *gateway.Client, incomingAuth, model string, messages []gateway.Message) (float64, bool) {
	if client == nil || client.BaseURL() == "" || model == "" {
		return 0, false
	}

	probeCtx, cancel := context.WithTimeout(ctx, 350*time.Millisecond)
	defer cancel()

	one := 1
	temp := 0.0
	resp, err := client.CompleteOnce(probeCtx, incomingAuth, gateway.ChatCompletionRequest{
		Model:       model,
		Messages:    messages,
		MaxTokens:   &one,
		Temperature: &temp,
		Logprobs:    true,
		TopLogprobs: 5,
	})
	if err != nil || resp == nil || len(resp.Choices) == 0 {
		return 0, false
	}
	lp := resp.Choices[0].Logprobs
	if lp == nil || len(lp.Content) == 0 || len(lp.Content[0].TopLogprobs) == 0 {
		return 0, false
	}

	tops := lp.Content[0].TopLogprobs
	probs := make([]float64, 0, len(tops))
	sum := 0.0
	for _, t := range tops {
		p := math.Exp(t.Logprob)
		if p > 0 {
			probs = append(probs, p)
			sum += p
		}
	}
	if len(probs) <= 1 || sum <= 0 {
		return 0, true
	}

	entropy := 0.0
	for _, p := range probs {
		pn := p / sum
		if pn > 0 {
			entropy -= pn * math.Log2(pn)
		}
	}
	maxEntropy := math.Log2(float64(len(probs)))
	if maxEntropy <= 0 {
		return 0, true
	}
	norm := entropy / maxEntropy
	if norm < 0 {
		norm = 0
	} else if norm > 1 {
		norm = 1
	}
	return norm, true
}
