package gateway

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"strings"
)

// TokenPhase classifies whether emitted text belongs to internal reasoning or final output.
type TokenPhase uint8

const (
	PhaseUnknown TokenPhase = iota
	PhaseThinking
	PhaseAnswer
)

// String returns a human-readable phase label.
func (p TokenPhase) String() string {
	switch p {
	case PhaseThinking:
		return "thinking"
	case PhaseAnswer:
		return "answer"
	default:
		return "unknown"
	}
}

// StreamEvent represents a normalized delta extracted from an upstream SSE stream.
type StreamEvent struct {
	Phase        TokenPhase
	Text         string
	ToolCalls    []ToolCall
	FinishReason string
	Usage        *Usage
	Model        string
	ID           string
	RawChunk     *StreamChunk
}

const (
	openThinkTag  = "<think>"
	closeThinkTag = "</think>"
)

// ThinkTagParser splits inline <think>...</think> tags cleanly even when tags
// arrive fragmented across arbitrary SSE token boundaries.
type ThinkTagParser struct {
	inThink bool
	pending string
}

// NewThinkTagParser creates a stateful parser starting outside <think>.
func NewThinkTagParser() *ThinkTagParser {
	return &ThinkTagParser{}
}

// InThink reports whether the parser is currently inside a <think> block.
func (p *ThinkTagParser) InThink() bool {
	return p.inThink
}

// Feed consumes an arbitrary text delta and emits zero or more phase-tagged segments.
func (p *ThinkTagParser) Feed(delta string) []StreamEvent {
	if delta == "" {
		return nil
	}
	buf := p.pending + delta
	p.pending = ""

	var events []StreamEvent
	for len(buf) > 0 {
		if !p.inThink {
			idx := strings.Index(buf, openThinkTag)
			if idx >= 0 {
				if idx > 0 {
					events = append(events, StreamEvent{Phase: PhaseAnswer, Text: buf[:idx]})
				}
				p.inThink = true
				buf = buf[idx+len(openThinkTag):]
				continue
			}
			// Check for partial prefix of "<think>" at tail of buffer.
			if keep := partialPrefixLen(buf, openThinkTag); keep > 0 {
				emit := buf[:len(buf)-keep]
				if emit != "" {
					events = append(events, StreamEvent{Phase: PhaseAnswer, Text: emit})
				}
				p.pending = buf[len(buf)-keep:]
				return events
			}
			events = append(events, StreamEvent{Phase: PhaseAnswer, Text: buf})
			return events
		}

		// Inside <think>...</think>
		idx := strings.Index(buf, closeThinkTag)
		if idx >= 0 {
			if idx > 0 {
				events = append(events, StreamEvent{Phase: PhaseThinking, Text: buf[:idx]})
			}
			p.inThink = false
			buf = buf[idx+len(closeThinkTag):]
			continue
		}
		if keep := partialPrefixLen(buf, closeThinkTag); keep > 0 {
			emit := buf[:len(buf)-keep]
			if emit != "" {
				events = append(events, StreamEvent{Phase: PhaseThinking, Text: emit})
			}
			p.pending = buf[len(buf)-keep:]
			return events
		}
		events = append(events, StreamEvent{Phase: PhaseThinking, Text: buf})
		return events
	}
	return events
}

// Flush drains any held partial-tag prefix at stream EOF.
func (p *ThinkTagParser) Flush() []StreamEvent {
	if p.pending == "" {
		return nil
	}
	phase := PhaseAnswer
	if p.inThink {
		phase = PhaseThinking
	}
	ev := StreamEvent{Phase: phase, Text: p.pending}
	p.pending = ""
	return []StreamEvent{ev}
}

func partialPrefixLen(s, tag string) int {
	maxCheck := len(tag) - 1
	if len(s) < maxCheck {
		maxCheck = len(s)
	}
	for k := maxCheck; k >= 1; k-- {
		if strings.HasSuffix(s, tag[:k]) {
			return k
		}
	}
	return 0
}

// ReadSSEStream reads an OpenAI/vLLM SSE body, normalizes both inline <think> tags
// and structured reasoning_content fields, and invokes emit for each StreamEvent.
func ReadSSEStream(r io.Reader, emit func(StreamEvent) error) error {
	scanner := bufio.NewScanner(r)
	// Allow up to 1MB single SSE event payloads (for large batched chunks).
	scanner.Buffer(make([]byte, 0, 16*1024), 1024*1024)

	tagParser := NewThinkTagParser()
	var dataBuf bytes.Buffer

	flushEvent := func() (bool, error) {
		if dataBuf.Len() == 0 {
			return false, nil
		}
		payload := bytes.TrimSpace(dataBuf.Bytes())
		dataBuf.Reset()
		if len(payload) == 0 {
			return false, nil
		}
		if bytes.Equal(payload, []byte("[DONE]")) {
			for _, ev := range tagParser.Flush() {
				if err := emit(ev); err != nil {
					return true, err
				}
			}
			return true, nil
		}

		var chunk StreamChunk
		if err := json.Unmarshal(payload, &chunk); err != nil {
			// Skip malformed keep-alive comments or non-JSON frames without breaking stream.
			return false, nil
		}

		if chunk.Usage != nil && len(chunk.Choices) == 0 {
			if err := emit(StreamEvent{
				Phase:    PhaseUnknown,
				Usage:    chunk.Usage,
				Model:    chunk.Model,
				ID:       chunk.ID,
				RawChunk: &chunk,
			}); err != nil {
				return false, err
			}
			return false, nil
		}

		for i := range chunk.Choices {
			ch := &chunk.Choices[i]
			reasoning := ch.Delta.ReasoningContent
			if reasoning == "" {
				reasoning = ch.Delta.Reasoning
			}
			if reasoning != "" {
				if err := emit(StreamEvent{
					Phase:    PhaseThinking,
					Text:     reasoning,
					Model:    chunk.Model,
					ID:       chunk.ID,
					RawChunk: &chunk,
				}); err != nil {
					return false, err
				}
			}
			if ch.Delta.Content != "" {
				evs := tagParser.Feed(ch.Delta.Content)
				for idx := range evs {
					evs[idx].Model = chunk.Model
					evs[idx].ID = chunk.ID
					evs[idx].RawChunk = &chunk
					if err := emit(evs[idx]); err != nil {
						return false, err
					}
				}
			}
			if len(ch.Delta.ToolCalls) > 0 {
				if err := emit(StreamEvent{
					Phase:     PhaseAnswer,
					ToolCalls: ch.Delta.ToolCalls,
					Model:     chunk.Model,
					ID:        chunk.ID,
					RawChunk:  &chunk,
				}); err != nil {
					return false, err
				}
			}
			if ch.FinishReason != nil && *ch.FinishReason != "" {
				for _, fl := range tagParser.Flush() {
					fl.Model = chunk.Model
					fl.ID = chunk.ID
					if err := emit(fl); err != nil {
						return false, err
					}
				}
				if err := emit(StreamEvent{
					Phase:        PhaseUnknown,
					FinishReason: *ch.FinishReason,
					Usage:        chunk.Usage,
					Model:        chunk.Model,
					ID:           chunk.ID,
					RawChunk:     &chunk,
				}); err != nil {
					return false, err
				}
			}
		}
		if chunk.Usage != nil && len(chunk.Choices) > 0 && chunk.Choices[0].FinishReason == nil {
			if err := emit(StreamEvent{
				Phase:    PhaseUnknown,
				Usage:    chunk.Usage,
				Model:    chunk.Model,
				ID:       chunk.ID,
				RawChunk: &chunk,
			}); err != nil {
				return false, err
			}
		}
		return false, nil
	}

	for scanner.Scan() {
		line := scanner.Text()
		if line == "" {
			done, err := flushEvent()
			if err != nil {
				return err
			}
			if done {
				return nil
			}
			continue
		}
		if strings.HasPrefix(line, ":") {
			continue
		}
		if strings.HasPrefix(line, "data:") {
			val := strings.TrimPrefix(line, "data:")
			val = strings.TrimPrefix(val, " ")
			if dataBuf.Len() > 0 {
				dataBuf.WriteByte('\n')
			}
			dataBuf.WriteString(val)
		}
	}

	if err := scanner.Err(); err != nil {
		return err
	}
	_, err := flushEvent()
	if err != nil {
		return err
	}
	for _, fl := range tagParser.Flush() {
		if err := emit(fl); err != nil {
			return err
		}
	}
	return nil
}
