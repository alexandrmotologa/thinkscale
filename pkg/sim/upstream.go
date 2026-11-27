package sim

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"github.com/alexandrmotologa/thinkscale/pkg/gateway"
)

// Server implements a deterministic OpenAI/vLLM-compatible streaming reasoning backend
// for local verification, CI end-to-end tests, and reproducible benchmarks.
type Server struct {
	model   string
	counter atomic.Uint64
	stepDelay time.Duration
}

// NewServer creates a local streaming reasoning upstream.
func NewServer(model string, stepDelay time.Duration) *Server {
	if model == "" {
		model = "thinkscale-sim-r1"
	}
	return &Server{model: model, stepDelay: stepDelay}
}

// Handler returns an http.Handler serving /v1/models and /v1/chat/completions.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", s.handleModels)
	mux.HandleFunc("/v1/chat/completions", s.handleChat)
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok","role":"sim-upstream"}`))
	})
	return mux
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(gateway.ModelsResponse{
		Object: "list",
		Data: []gateway.ModelInfo{
			{ID: s.model, Object: "model", Created: time.Now().Unix(), OwnedBy: "thinkscale-sim"},
		},
	})
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req gateway.ChatCompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid json", http.StatusBadRequest)
		return
	}
	if req.Model == "" {
		req.Model = s.model
	}

	// 1-token logprobs probe response
	if req.Logprobs && req.MaxTokens != nil && *req.MaxTokens == 1 {
		s.handleProbe(w, req)
		return
	}

	prompt := gateway.LastUserPrompt(&req)
	prefill := ""
	for _, m := range req.Messages {
		if m.Role == "assistant" {
			prefill = m.TextContent()
		}
	}

	temp := 0.5
	if req.Temperature != nil {
		temp = *req.Temperature
	}
	seq := s.counter.Add(1)
	maxBudget := 16384
	if req.MaxCompletionTokens != nil {
		maxBudget = *req.MaxCompletionTokens
	} else if req.MaxTokens != nil {
		maxBudget = *req.MaxTokens
	}

	steps, answer := synthesizeTrajectory(prompt, prefill, req.ReasoningEffort, req.Model, req.ExpectsJSON(), len(req.Tools) > 0, temp, maxBudget, seq)

	if len(req.Tools) > 0 && strings.Contains(strings.ToLower(prompt), "weather") {
		idx0 := 0
		tc := []gateway.ToolCall{
			{
				Index: &idx0,
				ID:    fmt.Sprintf("call_sim_%d", seq),
				Type:  "function",
				Function: &gateway.ToolCallFunc{
					Name:      "get_weather",
					Arguments: `{"location":"Paris"}`,
				},
			},
		}
		if !req.Stream {
			resp := gateway.ChatCompletionResponse{
				ID:      fmt.Sprintf("sim-%d", seq),
				Object:  "chat.completion",
				Created: time.Now().Unix(),
				Model:   req.Model,
				Choices: []gateway.ResponseChoice{
					{
						Index:        0,
						Message:      gateway.Message{Role: "assistant", ToolCalls: tc},
						FinishReason: "tool_calls",
					},
				},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		chunk := gateway.StreamChunk{
			ID:      fmt.Sprintf("sim-%d", seq),
			Object:  "chat.completion.chunk",
			Created: time.Now().Unix(),
			Model:   req.Model,
			Choices: []gateway.StreamChoice{{Index: 0, Delta: gateway.Delta{Role: "assistant", ToolCalls: tc}}},
		}
		b, _ := json.Marshal(chunk)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
		stop := "tool_calls"
		chunk2 := gateway.FormatUnixChunk(fmt.Sprintf("sim-%d", seq), req.Model, gateway.Delta{}, &stop, nil)
		b2, _ := json.Marshal(chunk2)
		_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", b2)
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	if !req.Stream {
		thinkJoined := strings.Join(steps, "\n\n")
		resp := gateway.ChatCompletionResponse{
			ID:      fmt.Sprintf("sim-%d", seq),
			Object:  "chat.completion",
			Created: time.Now().Unix(),
			Model:   req.Model,
			Choices: []gateway.ResponseChoice{
				{
					Index: 0,
					Message: gateway.Message{
						Role:             "assistant",
						Content:          "<think>\n" + thinkJoined + "\n</think>\n" + answer,
						ReasoningContent: thinkJoined,
					},
					FinishReason: "stop",
				},
			},
			Usage: gateway.Usage{
				PromptTokens:     len(strings.Fields(prompt)) + 8,
				CompletionTokens: len(strings.Fields(thinkJoined)) + len(strings.Fields(answer)),
				TotalTokens:      len(strings.Fields(prompt)) + len(strings.Fields(thinkJoined)) + len(strings.Fields(answer)) + 8,
				CompletionTokensDetails: &gateway.CompletionTokensDetails{
					ReasoningTokens: len(strings.Fields(thinkJoined)),
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	flusher, _ := w.(http.Flusher)

	sendChunk := func(delta gateway.Delta, finish *string, usage *gateway.Usage) bool {
		if r.Context().Err() != nil {
			return false
		}
		chunk := gateway.StreamChunk{
			ID:      fmt.Sprintf("sim-%d", seq),
			Object:  "chat.completion.chunk",
			Created: time.Now().Unix(),
			Model:   req.Model,
			Choices: []gateway.StreamChoice{
				{Index: 0, Delta: delta, FinishReason: finish},
			},
			Usage: usage,
		}
		b, _ := json.Marshal(chunk)
		if _, err := fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
			return false
		}
		if flusher != nil {
			flusher.Flush()
		}
		return true
	}

	// Stream <think> opening and discrete steps separated by "\n\n"
	if !sendChunk(gateway.Delta{Role: "assistant", Content: "<think>\n"}, nil, nil) {
		return
	}
	for i, step := range steps {
		if s.stepDelay > 0 {
			select {
			case <-r.Context().Done():
				return
			case <-time.After(s.stepDelay):
			}
		}
		payload := step
		if i < len(steps)-1 {
			payload += "\n\n"
		}
		if !sendChunk(gateway.Delta{Content: payload}, nil, nil) {
			return
		}
	}
	if !sendChunk(gateway.Delta{Content: "\n</think>\n"}, nil, nil) {
		return
	}
	if !sendChunk(gateway.Delta{Content: answer}, nil, nil) {
		return
	}

	stop := "stop"
	reasonToks := 0
	for _, st := range steps {
		reasonToks += len(strings.Fields(st)) + 4
	}
	ansToks := len(strings.Fields(answer)) + 2
	promptToks := len(strings.Fields(prompt)) + 6
	usage := &gateway.Usage{
		PromptTokens:     promptToks,
		CompletionTokens: reasonToks + ansToks,
		TotalTokens:      promptToks + reasonToks + ansToks,
		CompletionTokensDetails: &gateway.CompletionTokensDetails{
			ReasoningTokens: reasonToks,
		},
	}
	if !sendChunk(gateway.Delta{}, &stop, usage) {
		return
	}
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

func (s *Server) handleProbe(w http.ResponseWriter, req gateway.ChatCompletionRequest) {
	prompt := strings.ToLower(gateway.LastUserPrompt(&req))
	tops := []gateway.TopLogprob{
		{Token: "The", Logprob: -0.12},
		{Token: "Paris", Logprob: -2.6},
		{Token: "It", Logprob: -3.4},
	}
	if strings.Contains(prompt, "prove") || strings.Contains(prompt, "modulo") || strings.Contains(prompt, "complexity") {
		tops = []gateway.TopLogprob{
			{Token: "Let", Logprob: -1.4},
			{Token: "First", Logprob: -1.55},
			{Token: "Consider", Logprob: -1.68},
			{Token: "We", Logprob: -1.75},
			{Token: "By", Logprob: -1.92},
		}
	}
	resp := gateway.ChatCompletionResponse{
		ID:      "sim-probe",
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   req.Model,
		Choices: []gateway.ResponseChoice{
			{
				Index:        0,
				Message:      gateway.Message{Role: "assistant", Content: tops[0].Token},
				FinishReason: "length",
				Logprobs: &gateway.ChoiceLogprobs{
					Content: []gateway.LogprobContent{
						{Token: tops[0].Token, Logprob: tops[0].Logprob, TopLogprobs: tops},
					},
				},
			},
		},
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

func synthesizeTrajectory(prompt, prefill, effort, model string, expectsJSON, hasTools bool, temp float64, maxBudget int, seq uint64) ([]string, string) {
	lower := strings.ToLower(prompt)
	_ = hasTools
	if expectsJSON {
		return []string{"Format output strictly as valid JSON matching schema."}, `{"status":"ok","value":42}`
	}
	if strings.Contains(strings.ToLower(model), "fast") || strings.Contains(strings.ToLower(model), "chat") {
		if strings.Contains(lower, "capital of france") {
			return nil, "Paris"
		}
	}
	// Handle continuation synthesis after budget cap.
	if strings.Contains(prefill, "</think>\nFinal Answer:") {
		if strings.Contains(lower, "france") {
			return nil, "Paris"
		}
		return nil, "49"
	}

	// Simulate an uncalibrated baseline model over-thinking trivial queries when maxBudget is high.
	isTrivial := strings.Contains(lower, "capital of france") ||
		strings.Contains(lower, "celsius") ||
		strings.Contains(lower, "json key-value") ||
		strings.Contains(lower, "bits are in a byte")

	if isTrivial && effort == "low" {
		switch {
		case strings.Contains(lower, "capital of france"):
			return []string{"Direct factual recall: France capital is Paris."}, "Answer: Paris"
		case strings.Contains(lower, "celsius"):
			return []string{"Compute 100 * 9 / 5 + 32 = 212."}, "Answer: 212"
		case strings.Contains(lower, "json key-value"):
			return []string{"Emit compact status object."}, `{"status":"ok"}`
		case strings.Contains(lower, "bits are in a byte"):
			return []string{"One byte equals 8 bits."}, "Answer: 8"
		}
	}
	if isTrivial && maxBudget >= 8192 {
		// Uncalibrated baseline wastes tokens over-analyzing trivial prompts.
		pad := strings.Repeat("Re-verifying standard reference definitions and eliminating edge interpretations. ", 35)
		steps := []string{
			"Step 1: Let us carefully verify the prompt framing and potential ambiguities. " + pad,
			"Step 2: Double checking standard conventions across ISO and encyclopedic sources. " + pad,
		}
		switch {
		case strings.Contains(lower, "capital of france"):
			return steps, "Answer: Paris"
		case strings.Contains(lower, "celsius"):
			return steps, "Answer: 212"
		case strings.Contains(lower, "json key-value"):
			return steps, `{"status":"ok"}`
		case strings.Contains(lower, "bits are in a byte"):
			return steps, "Answer: 8"
		}
	}

	// Simulate a faulty exploration branch on elevated temperature OR first uncalibrated baseline path
	// when a hard problem triggers exploratory diversity.
	injectError := (temp >= 0.68 && prefill == "") || (effort == "" && seq%4 == 1 && !isTrivial)

	switch {
	case strings.Contains(lower, "180 km"):
		if injectError {
			return []string{
				"Step 1: Identify distance = 180 and time = 2.5.",
				"Step 2: Compute speed = 180 / 2.5 = 68.",
			}, `\boxed{68}`
		}
		return []string{
			"Step 1: Identify distance = 180 km and time = 2.5 hours.",
			"Step 2: Compute average speed 180 / 2.5 = 72.",
		}, `\boxed{72}`

	case strings.Contains(lower, "3x + 14"):
		if injectError {
			return []string{
				"Step 1: Subtract 3x from both sides: 14 = 2x - 6.",
				"Step 2: Add 6: 14 + 6 = 18, so x = 9.",
			}, `\boxed{9}`
		}
		return []string{
			"Step 1: Subtract 3x from both sides to obtain 14 = 2x - 6.",
			"Step 2: Compute 14 + 6 = 20, then 20 / 2 = 10.",
		}, `\boxed{10}`

	case strings.Contains(lower, "level"):
		return []string{
			"Step 1: LEVEL has 5 letters with counts L=2, E=2, V=1.",
			"Step 2: Compute 120 / 4 = 30 distinct permutations.",
		}, `\boxed{30}`

	case strings.Contains(lower, "7^2026"):
		if injectError {
			return []string{
				"Step 1: Check powers of 7 modulo 100. Note 7^2 = 48.",
				"Step 2: Compute 48 * 48 = 2304, remainder 4.",
			}, `\boxed{4}`
		}
		return []string{
			"Step 1: Compute powers of 7: 7^2 = 49 and 49 * 49 = 2401.",
			"Step 2: Since 2401 = 24 * 100 + 1, 7^4 is congruent to 1 mod 100.",
			"Step 3: Divide exponent: 2026 = 4 * 506 + 2, so 7^2026 leaves the same remainder as 7^2 = 49.",
		}, `\boxed{49}`

	case strings.Contains(lower, "a^2 - b^2 = 77"):
		if injectError {
			return []string{
				"Step 1: Factor (a - b)(a + b) = 77.",
				"Step 2: Using 7 * 12 = 77 gives a + b = 12.",
			}, `\boxed{12}`
		}
		return []string{
			"Step 1: Factor the difference of squares as (a - b)(a + b) = 77.",
			"Step 2: Positive factor pairs of 77 are 1 * 77 = 77 and 7 * 11 = 77.",
			"Step 3: Choosing a - b = 7 and a + b = 11 gives 2 * 9 = 18 and 9^2 - 2^2 = 77.",
		}, `\boxed{11}`

	case strings.Contains(lower, "legs of length 9 and 12"):
		if injectError {
			return []string{
				"Step 1: Hypotenuse squared is 9^2 + 12^2 = 220.",
				"Step 2: Approximate altitude = 6.9.",
			}, `\boxed{6.9}`
		}
		return []string{
			"Step 1: Compute hypotenuse squared 9^2 + 12^2 = 225, so hypotenuse is 15.",
			"Step 2: Area is 9 * 12 / 2 = 54, and altitude = 2 * 54 / 15 = 7.2.",
		}, `\boxed{7.2}`

	case strings.Contains(lower, "maximum subarray"):
		if injectError {
			return []string{
				"Step 1: Run Kadane scan over the array.",
				"Step 2: Sum subarray [4, -1, 2, 1] = 4 - 1 + 2 + 1 = 7.",
			}, `\boxed{7}`
		}
		return []string{
			"Step 1: Initialize current and global max at index 0.",
			"Step 2: Optimal contiguous segment [4, -1, 2, 1] sums to 4 - 1 + 2 + 1 = 6.",
		}, `\boxed{6}`

	case strings.Contains(lower, "a_n = 2*a_{n-1} + 3"):
		if injectError {
			return []string{
				"Step 1: Compute a_1 = 2*1 + 3 = 5, a_2 = 2*5 + 3 = 13.",
				"Step 2: Compute a_3 = 2*13 + 3 = 29, a_4 = 2*29 + 3 = 60.",
			}, `\boxed{123}`
		}
		return []string{
			"Step 1: Compute a_1 = 2 * 1 + 3 = 5 and a_2 = 2 * 5 + 3 = 13.",
			"Step 2: Compute a_3 = 2 * 13 + 3 = 29 and a_4 = 2 * 29 + 3 = 61.",
			"Step 3: Compute a_5 = 2 * 61 + 3 = 125, matching 2^7 - 3 = 125.",
		}, `\boxed{125}`

	default:
		if injectError {
			return []string{
				"Step 1: Decompose the problem constraints and check arithmetic: 17 * 8 = 126.",
			}, "Answer: 126"
		}
		return []string{
			"Step 1: Decompose problem constraints and check base case: 17 * 8 = 136.",
			"Step 2: Verify consistency with all prompt conditions and produce final result.",
		}, "Answer: 136"
	}
}
