package gateway

import "encoding/json"

// ToolCall models an OpenAI function/tool invocation inside assistant messages or deltas.
type ToolCall struct {
	Index    *int            `json:"index,omitempty"`
	ID       string          `json:"id,omitempty"`
	Type     string          `json:"type,omitempty"`
	Function *ToolCallFunc   `json:"function,omitempty"`
}

// ToolCallFunc holds tool function name and JSON arguments string.
type ToolCallFunc struct {
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
}

// Message represents a single OpenAI chat message including tool call metadata.
type Message struct {
	Role             string     `json:"role"`
	Content          any        `json:"content"`
	ReasoningContent string     `json:"reasoning_content,omitempty"`
	ToolCalls        []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string     `json:"tool_call_id,omitempty"`
	Name             string     `json:"name,omitempty"`
}

// TextContent extracts plain text from Content (either string or multimodal content parts).
func (m Message) TextContent() string {
	switch v := m.Content.(type) {
	case string:
		return v
	case []any:
		var out string
		for _, item := range v {
			part, ok := item.(map[string]any)
			if !ok {
				continue
			}
			if t, _ := part["type"].(string); t == "text" {
				if txt, ok := part["text"].(string); ok {
					if out != "" {
						out += "\n"
					}
					out += txt
				}
			}
		}
		return out
	default:
		return ""
	}
}

// ChatCompletionRequest models an OpenAI/vLLM/DeepSeek compatible chat completion payload.
type ChatCompletionRequest struct {
	Model               string                     `json:"model"`
	Messages            []Message                  `json:"messages"`
	Stream              bool                       `json:"stream,omitempty"`
	StreamOptions       *StreamOptions             `json:"stream_options,omitempty"`
	Temperature         *float64                   `json:"temperature,omitempty"`
	TopP                *float64                   `json:"top_p,omitempty"`
	MaxTokens           *int                       `json:"max_tokens,omitempty"`
	MaxCompletionTokens *int                       `json:"max_completion_tokens,omitempty"`
	ReasoningEffort     string                     `json:"reasoning_effort,omitempty"`
	Stop                any                        `json:"stop,omitempty"`
	Tools               []json.RawMessage          `json:"tools,omitempty"`
	ToolChoice          any                        `json:"tool_choice,omitempty"`
	ParallelToolCalls   *bool                      `json:"parallel_tool_calls,omitempty"`
	ResponseFormat      json.RawMessage            `json:"response_format,omitempty"`
	Logprobs            bool                       `json:"logprobs,omitempty"`
	TopLogprobs         int                        `json:"top_logprobs,omitempty"`
	User                string                     `json:"user,omitempty"`
	Extra               map[string]json.RawMessage `json:"-"`
}

// StreamOptions configures upstream streaming usage reporting.
type StreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// Usage captures token accounting returned by upstream providers or computed locally.
type Usage struct {
	PromptTokens            int                      `json:"prompt_tokens"`
	CompletionTokens        int                      `json:"completion_tokens"`
	TotalTokens             int                      `json:"total_tokens"`
	CompletionTokensDetails *CompletionTokensDetails `json:"completion_tokens_details,omitempty"`
}

// CompletionTokensDetails breaks out reasoning tokens inside completion tokens.
type CompletionTokensDetails struct {
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
}

// TopLogprob captures a candidate token log probability from a probe.
type TopLogprob struct {
	Token   string  `json:"token"`
	Logprob float64 `json:"logprob"`
}

// LogprobContent holds token logprob details for one position.
type LogprobContent struct {
	Token       string       `json:"token"`
	Logprob     float64      `json:"logprob"`
	TopLogprobs []TopLogprob `json:"top_logprobs,omitempty"`
}

// ChoiceLogprobs holds logprobs inside a choice.
type ChoiceLogprobs struct {
	Content []LogprobContent `json:"content,omitempty"`
}

// Delta represents a streaming token delta from an upstream SSE chunk.
type Delta struct {
	Role             string     `json:"role,omitempty"`
	Content          string     `json:"content,omitempty"`
	ReasoningContent string     `json:"reasoning_content,omitempty"`
	Reasoning        string     `json:"reasoning,omitempty"`
	ToolCalls        []ToolCall `json:"tool_calls,omitempty"`
}

// StreamChoice represents a single choice in a streaming SSE chunk.
type StreamChoice struct {
	Index        int             `json:"index"`
	Delta        Delta           `json:"delta"`
	FinishReason *string         `json:"finish_reason"`
	Logprobs     *ChoiceLogprobs `json:"logprobs,omitempty"`
}

// StreamChunk represents one OpenAI chat.completion.chunk SSE payload.
type StreamChunk struct {
	ID      string         `json:"id"`
	Object  string         `json:"object"`
	Created int64          `json:"created"`
	Model   string         `json:"model"`
	Choices []StreamChoice `json:"choices"`
	Usage   *Usage         `json:"usage,omitempty"`
}

// ResponseChoice represents a non-streaming choice.
type ResponseChoice struct {
	Index        int             `json:"index"`
	Message      Message         `json:"message"`
	FinishReason string          `json:"finish_reason"`
	Logprobs     *ChoiceLogprobs `json:"logprobs,omitempty"`
}

// ChatCompletionResponse represents an OpenAI non-streaming chat completion payload.
type ChatCompletionResponse struct {
	ID      string           `json:"id"`
	Object  string           `json:"object"`
	Created int64            `json:"created"`
	Model   string           `json:"model"`
	Choices []ResponseChoice `json:"choices"`
	Usage   Usage            `json:"usage"`
}

// ModelInfo represents a model item returned by /v1/models.
type ModelInfo struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
}

// ModelsResponse models /v1/models.
type ModelsResponse struct {
	Object string      `json:"object"`
	Data   []ModelInfo `json:"data"`
}

// LastUserPrompt extracts the latest user message text from a request.
func LastUserPrompt(req *ChatCompletionRequest) string {
	for i := len(req.Messages) - 1; i >= 0; i-- {
		if req.Messages[i].Role == "user" {
			return req.Messages[i].TextContent()
		}
	}
	if len(req.Messages) > 0 {
		return req.Messages[len(req.Messages)-1].TextContent()
	}
	return ""
}

// ExpectsJSON returns true if response_format requests json_object or json_schema.
func (r ChatCompletionRequest) ExpectsJSON() bool {
	if len(r.ResponseFormat) == 0 {
		return false
	}
	var rf struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(r.ResponseFormat, &rf); err != nil {
		return false
	}
	return rf.Type == "json_object" || rf.Type == "json_schema"
}
