package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"
)

// Client manages pooled HTTP connections to an OpenAI-compatible upstream LLM server.
type Client struct {
	baseURL    string
	apiKey     string
	httpClient *http.Client
}

// NewClient constructs a pooled upstream LLM client.
func NewClient(baseURL, apiKey string, timeout time.Duration) *Client {
	if timeout <= 0 {
		timeout = 180 * time.Second
	}
	baseURL = strings.TrimRight(strings.TrimSpace(baseURL), "/")
	transport := &http.Transport{
		Proxy: http.ProxyFromEnvironment,
		DialContext: (&net.Dialer{
			Timeout:   10 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:          128,
		MaxIdleConnsPerHost:   64,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
	}
	return &Client{
		baseURL: baseURL,
		apiKey:  strings.TrimSpace(apiKey),
		httpClient: &http.Client{
			Transport: transport,
			Timeout:   timeout,
		},
	}
}

// BaseURL returns the configured upstream base URL.
func (c *Client) BaseURL() string {
	return c.baseURL
}

func (c *Client) endpoint(path string) string {
	if strings.HasSuffix(c.baseURL, "/v1") && strings.HasPrefix(path, "/v1/") {
		return c.baseURL + strings.TrimPrefix(path, "/v1")
	}
	return c.baseURL + path
}

func (c *Client) applyAuth(req *http.Request, incomingAuth string) {
	if incomingAuth != "" {
		req.Header.Set("Authorization", incomingAuth)
		return
	}
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
}

// StreamChat opens a streaming chat completion request and feeds normalized StreamEvents to emit.
// Canceling ctx aborts the underlying HTTP connection immediately, terminating upstream generation.
func (c *Client) StreamChat(ctx context.Context, incomingAuth string, payload ChatCompletionRequest, emit func(StreamEvent) error) error {
	payload.Stream = true
	if payload.StreamOptions == nil {
		payload.StreamOptions = &StreamOptions{IncludeUsage: true}
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return fmt.Errorf("marshal chat request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint("/v1/chat/completions"), bytes.NewReader(body))
	if err != nil {
		return fmt.Errorf("create request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	c.applyAuth(req, incomingAuth)

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return fmt.Errorf("upstream request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("upstream returned HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(errBody)))
	}

	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	if strings.Contains(ct, "application/json") {
		return c.decodeNonStreamFallback(resp.Body, emit)
	}

	return ReadSSEStream(resp.Body, emit)
}

func (c *Client) decodeNonStreamFallback(r io.Reader, emit func(StreamEvent) error) error {
	var parsed ChatCompletionResponse
	if err := json.NewDecoder(r).Decode(&parsed); err != nil {
		return fmt.Errorf("decode json fallback: %w", err)
	}
	parser := NewThinkTagParser()
	for _, ch := range parsed.Choices {
		if ch.Message.ReasoningContent != "" {
			if err := emit(StreamEvent{
				Phase: PhaseThinking,
				Text:  ch.Message.ReasoningContent,
				Model: parsed.Model,
				ID:    parsed.ID,
			}); err != nil {
				return err
			}
		}
		txt := ch.Message.TextContent()
		for _, ev := range parser.Feed(txt) {
			ev.Model = parsed.Model
			ev.ID = parsed.ID
			if err := emit(ev); err != nil {
				return err
			}
		}
		for _, fl := range parser.Flush() {
			fl.Model = parsed.Model
			fl.ID = parsed.ID
			if err := emit(fl); err != nil {
				return err
			}
		}
		if len(ch.Message.ToolCalls) > 0 {
			if err := emit(StreamEvent{
				Phase:     PhaseAnswer,
				ToolCalls: ch.Message.ToolCalls,
				Model:     parsed.Model,
				ID:        parsed.ID,
			}); err != nil {
				return err
			}
		}
		if err := emit(StreamEvent{
			Phase:        PhaseUnknown,
			FinishReason: ch.FinishReason,
			Usage:        &parsed.Usage,
			Model:        parsed.Model,
			ID:           parsed.ID,
		}); err != nil {
			return err
		}
	}
	return nil
}

// CompleteOnce sends a non-streaming request (used for 1-token logprob probes and continuation calls).
func (c *Client) CompleteOnce(ctx context.Context, incomingAuth string, payload ChatCompletionRequest) (*ChatCompletionResponse, error) {
	payload.Stream = false
	payload.StreamOptions = nil
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("marshal probe request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint("/v1/chat/completions"), bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	c.applyAuth(req, incomingAuth)

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return nil, fmt.Errorf("upstream returned HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(errBody)))
	}

	var out ChatCompletionResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, fmt.Errorf("decode completion response: %w", err)
	}
	return &out, nil
}

// ListModels fetches /v1/models from the upstream provider.
func (c *Client) ListModels(ctx context.Context, incomingAuth string) (*ModelsResponse, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.endpoint("/v1/models"), nil)
	if err != nil {
		return nil, err
	}
	c.applyAuth(req, incomingAuth)

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 2048))
		return nil, fmt.Errorf("upstream /v1/models HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(errBody)))
	}

	var out ModelsResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, err
	}
	return &out, nil
}
