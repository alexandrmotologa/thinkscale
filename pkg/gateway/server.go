package gateway

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"time"
)

// WriteSSEChunk serializes and flushes one OpenAI chat.completion.chunk SSE frame.
func WriteSSEChunk(w http.ResponseWriter, flusher http.Flusher, chunk StreamChunk) error {
	b, err := json.Marshal(chunk)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
		return err
	}
	if flusher != nil {
		flusher.Flush()
	}
	return nil
}

// WriteSSEDone writes the OpenAI stream terminator frame.
func WriteSSEDone(w http.ResponseWriter, flusher http.Flusher) {
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

// WriteThinkscaleHeaders attaches diagnostic routing and savings headers to HTTP responses.
func WriteThinkscaleHeaders(w http.ResponseWriter, sessionID string, hardness float64, budget int, strategy string, routingMs float64, savedTokens int, targetModel string, cacheHit bool) {
	w.Header().Set("X-Thinkscale-Session-ID", sessionID)
	w.Header().Set("X-Thinkscale-Hardness", fmt.Sprintf("%.3f", hardness))
	w.Header().Set("X-Thinkscale-Budget", strconv.Itoa(budget))
	w.Header().Set("X-Thinkscale-Strategy", strategy)
	w.Header().Set("X-Thinkscale-Routing-Ms", fmt.Sprintf("%.3f", routingMs))
	w.Header().Set("X-Thinkscale-Saved-Tokens", strconv.Itoa(savedTokens))
	if targetModel != "" {
		w.Header().Set("X-Thinkscale-Target-Model", targetModel)
	}
	if cacheHit {
		w.Header().Set("X-Thinkscale-Cache", "HIT")
	} else {
		w.Header().Set("X-Thinkscale-Cache", "MISS")
	}
}

// FormatUnixChunk creates a minimal OpenAI StreamChunk with current timestamp.
func FormatUnixChunk(id, model string, delta Delta, finishReason *string, usage *Usage) StreamChunk {
	return StreamChunk{
		ID:      id,
		Object:  "chat.completion.chunk",
		Created: time.Now().Unix(),
		Model:   model,
		Choices: []StreamChoice{
			{
				Index:        0,
				Delta:        delta,
				FinishReason: finishReason,
			},
		},
		Usage: usage,
	}
}
