package rollout

import (
	"context"
	"fmt"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/alexandrmotologa/thinkscale/pkg/cache"
	"github.com/alexandrmotologa/thinkscale/pkg/config"
	"github.com/alexandrmotologa/thinkscale/pkg/gateway"
	"github.com/alexandrmotologa/thinkscale/pkg/hardness"
)

type ctxKey string

const (
	ctxBypassCacheKey ctxKey = "thinkscale_bypass_cache"
	ctxKeepAliveKey   ctxKey = "thinkscale_keep_alive"
)

// WithBypassCache marks a context so deterministic reasoning cache lookup/store is skipped.
func WithBypassCache(ctx context.Context) context.Context {
	return context.WithValue(ctx, ctxBypassCacheKey, true)
}

// KeepAliveFunc receives non-intrusive SSE progress notifications while multi-path search runs.
type KeepAliveFunc func(sessionID, branchID string, step StepNode)

// WithKeepAlive attaches a multi-path SSE progress callback to ctx.
func WithKeepAlive(ctx context.Context, fn KeepAliveFunc) context.Context {
	if fn == nil {
		return ctx
	}
	return context.WithValue(ctx, ctxKeepAliveKey, fn)
}

// Orchestrator coordinates adaptive rollouts, step-level PRM verification,
// live branch pruning, UCB1 MCTS prefix forking, reasoning cache, and consensus.
type Orchestrator struct {
	client   *gateway.Client
	prm      *PRMScorer
	registry *PruneRegistry
	sink     TelemetrySink
	cache    *cache.ReasoningCache
	seq      atomic.Uint64
}

// NewOrchestrator constructs an Orchestrator wired to an upstream gateway client.
func NewOrchestrator(client *gateway.Client, prm *PRMScorer, registry *PruneRegistry, sink TelemetrySink) *Orchestrator {
	if prm == nil {
		prm = NewPRMScorer("")
	}
	if registry == nil {
		registry = NewPruneRegistry()
	}
	return &Orchestrator{
		client:   client,
		prm:      prm,
		registry: registry,
		sink:     sink,
	}
}

// SetCache attaches a ReasoningCache to the orchestrator.
func (o *Orchestrator) SetCache(c *cache.ReasoningCache) {
	o.cache = c
}

// Cache returns the attached ReasoningCache, if any.
func (o *Orchestrator) Cache() *cache.ReasoningCache {
	return o.cache
}

// Registry exposes the live branch prune registry for Cockpit manual cancellation.
func (o *Orchestrator) Registry() *PruneRegistry {
	return o.registry
}

// PRMScorer returns the active PRM scorer.
func (o *Orchestrator) PRMScorer() *PRMScorer {
	return o.prm
}

func (o *Orchestrator) nextID(prefix string) string {
	n := o.seq.Add(1)
	return fmt.Sprintf("%s-%d-%d", prefix, time.Now().UnixMilli()%100000, n)
}

// Execute runs the selected test-time compute strategy for an incoming chat request.
func (o *Orchestrator) Execute(
	ctx context.Context,
	policy config.Policy,
	assessment hardness.Assessment,
	incomingAuth string,
	req gateway.ChatCompletionRequest,
	onStreamDelta func(gateway.StreamEvent) error,
) (*ExecutionResult, error) {
	sessionID := o.nextID("sess")
	prompt := gateway.LastUserPrompt(&req)
	promptTokens := hardness.EstimateTokens(prompt)
	targetModel := assessment.TargetModel
	if targetModel == "" {
		targetModel = req.Model
	}

	bypassCache, _ := ctx.Value(ctxBypassCacheKey).(bool)
	cacheEligible := policy.CacheEnabled && o.cache != nil && !bypassCache && len(req.Tools) == 0

	if cacheEligible {
		cKey := cache.BuildKey(req, targetModel, assessment.Strategy, assessment.Budget)
		if ent, hit := o.cache.Get(cKey); hit {
			saved := ent.ReasoningTokens + ent.AnswerTokens + promptTokens
			if saved < policy.MinBudget {
				saved = policy.MinBudget
			}
			_, outCostPer1M := policy.EffectiveCosts(targetModel)
			savedUSD := math.Round((float64(saved)*outCostPer1M/1_000_000.0)*1_000_000) / 1_000_000

			session := &SessionTrace{
				ID:              sessionID,
				Model:           req.Model,
				TargetModel:     targetModel,
				Prompt:          prompt,
				Hardness:        assessment.Hardness,
				Budget:          assessment.Budget,
				BaselineBudget:  policy.MaxBudget,
				Strategy:        assessment.Strategy,
				ReasoningEffort: assessment.ReasoningEffort,
				CacheHit:        true,
				RoutingMs:       assessment.LatencyMs,
				TotalMs:         assessment.LatencyMs,
				Status:          "completed",
				WinnerBranchID:  "cached",
				WinningAnswer:   ent.Response.Choices[0].Message.TextContent(),
				PromptTokens:    promptTokens,
				SavedTokens:     saved,
				SavedCostUSD:    savedUSD,
				CreatedAt:       time.Now().UTC(),
				CompletedAt:     time.Now().UTC(),
			}
			o.upsert(session)
			o.emit(LiveEvent{
				Type:      "session_completed",
				SessionID: sessionID,
				Payload:   session,
				Timestamp: session.CompletedAt,
			})

			if onStreamDelta != nil && len(ent.Response.Choices) > 0 {
				msg := ent.Response.Choices[0].Message
				if msg.ReasoningContent != "" {
					_ = onStreamDelta(gateway.StreamEvent{Phase: gateway.PhaseThinking, Text: msg.ReasoningContent, Model: targetModel})
				}
				if txt := msg.TextContent(); txt != "" {
					_ = onStreamDelta(gateway.StreamEvent{Phase: gateway.PhaseAnswer, Text: txt, Model: targetModel})
				}
			}
			respCopy := ent.Response
			respCopy.ID = sessionID
			return &ExecutionResult{Session: session, Response: respCopy}, nil
		}
	}

	session := &SessionTrace{
		ID:              sessionID,
		Model:           req.Model,
		TargetModel:     targetModel,
		Prompt:          prompt,
		Hardness:        assessment.Hardness,
		Budget:          assessment.Budget,
		BaselineBudget:  policy.MaxBudget,
		Strategy:        assessment.Strategy,
		ReasoningEffort: assessment.ReasoningEffort,
		RoutingMs:       assessment.LatencyMs,
		Status:          "running",
		PromptTokens:    promptTokens,
		CreatedAt:       time.Now().UTC(),
	}
	o.emit(LiveEvent{
		Type:      "session_started",
		SessionID: sessionID,
		Payload:   session,
		Timestamp: time.Now().UTC(),
	})
	o.upsert(session)

	startTime := time.Now()
	var err error
	if assessment.Rollouts <= 1 || assessment.Strategy == config.StrategyDirect || assessment.Strategy == config.StrategyAdaptive {
		err = o.runSingle(ctx, policy, assessment, incomingAuth, req, targetModel, session, onStreamDelta)
	} else {
		err = o.runMultiPath(ctx, policy, assessment, incomingAuth, req, targetModel, session)
	}

	session.TotalMs = math.Round(float64(time.Since(startTime).Microseconds())/1000.0*100) / 100
	session.CompletedAt = time.Now().UTC()

	o.finalizeFinOps(policy, session, targetModel)
	if err != nil {
		session.Status = "error"
		o.upsert(session)
		o.emit(LiveEvent{
			Type:      "session_error",
			SessionID: sessionID,
			Payload:   map[string]any{"error": err.Error()},
			Timestamp: time.Now().UTC(),
		})
		return nil, err
	}

	session.Status = "completed"
	o.upsert(session)
	o.emit(LiveEvent{
		Type:      "session_completed",
		SessionID: sessionID,
		Payload:   session,
		Timestamp: time.Now().UTC(),
	})

	resp := o.buildChatResponse(targetModel, session)
	if cacheEligible && session.WinningAnswer != "" {
		cKey := cache.BuildKey(req, targetModel, assessment.Strategy, assessment.Budget)
		o.cache.Put(cKey, cache.Entry{
			Response:        resp,
			ReasoningTokens: session.ReasoningTokens,
			AnswerTokens:    session.AnswerTokens,
			Hardness:        assessment.Hardness,
			Strategy:        assessment.Strategy,
		})
	}
	return &ExecutionResult{
		Session:  session,
		Response: resp,
	}, nil
}

func (o *Orchestrator) runSingle(
	ctx context.Context,
	policy config.Policy,
	assessment hardness.Assessment,
	incomingAuth string,
	req gateway.ChatCompletionRequest,
	targetModel string,
	session *SessionTrace,
	onStreamDelta func(gateway.StreamEvent) error,
) error {
	branchID := o.nextID("br")
	temp := 0.2
	if req.Temperature != nil {
		temp = *req.Temperature
	}
	br := &BranchTrace{
		ID:              branchID,
		Depth:           0,
		Temperature:     temp,
		Status:          BranchRunning,
		CumulativeScore: 1.0,
		StartedAt:       time.Now().UTC(),
	}
	session.Branches = []*BranchTrace{br}
	o.emitBranchEvent("branch_started", session.ID, br)

	upReq := prepareUpstreamRequest(req, targetModel, assessment, temp, nil)
	streamDirect := onStreamDelta != nil && assessment.Strategy == config.StrategyDirect

	err := o.executeBranchStream(ctx, policy, assessment, incomingAuth, upReq, session, br, func(ev gateway.StreamEvent) error {
		if streamDirect {
			return onStreamDelta(ev)
		}
		return nil
	})
	if err != nil && br.AnswerText == "" && len(br.ToolCalls) == 0 && br.Status != BranchPrunedBudget {
		br.Status = BranchFailed
		br.StatusReason = err.Error()
		br.FinishedAt = time.Now().UTC()
		o.emitBranchEvent("branch_finished", session.ID, br)
		return err
	}

	if policy.EnableBudgetCap && br.AnswerText == "" && len(br.ToolCalls) == 0 && br.ThinkingText != "" {
		synth, synthErr := o.synthesizeFromPartial(ctx, incomingAuth, req, targetModel, br.ThinkingText)
		if synthErr == nil && synth != "" {
			br.AnswerText = synth
			br.AnswerTokens += hardness.EstimateTokens(synth)
			br.Status = BranchWinner
			br.StatusReason = "synthesized after reasoning budget cap"
			if streamDirect {
				_ = onStreamDelta(gateway.StreamEvent{Phase: gateway.PhaseAnswer, Text: synth, Model: targetModel})
			}
		}
	}

	if br.Status == BranchRunning || br.Status == BranchCompleted {
		br.Status = BranchWinner
	}
	br.CandidateAnswer = ExtractCandidateAnswer(br.AnswerText)
	if br.CandidateAnswer == "" {
		br.CandidateAnswer = ExtractCandidateAnswer(br.ThinkingText)
	}
	br.FinishedAt = time.Now().UTC()
	br.LatencyMs = math.Round(float64(br.FinishedAt.Sub(br.StartedAt).Microseconds())/1000.0*100) / 100

	session.WinnerBranchID = br.ID
	session.WinningAnswer = br.AnswerText
	if session.WinningAnswer == "" && len(br.ToolCalls) == 0 {
		session.WinningAnswer = br.ThinkingText
	}
	if !streamDirect && onStreamDelta != nil {
		if br.ThinkingText != "" {
			_ = onStreamDelta(gateway.StreamEvent{Phase: gateway.PhaseThinking, Text: br.ThinkingText, Model: targetModel})
		}
		if session.WinningAnswer != "" || len(br.ToolCalls) > 0 {
			_ = onStreamDelta(gateway.StreamEvent{Phase: gateway.PhaseAnswer, Text: session.WinningAnswer, ToolCalls: br.ToolCalls, Model: targetModel})
		}
	}
	o.emitBranchEvent("branch_finished", session.ID, br)
	return nil
}

func (o *Orchestrator) runMultiPath(
	ctx context.Context,
	policy config.Policy,
	assessment hardness.Assessment,
	incomingAuth string,
	req gateway.ChatCompletionRequest,
	targetModel string,
	session *SessionTrace,
) error {
	n := assessment.Rollouts
	if n < 2 {
		n = 2
	}
	gate := NewConsensusGate(n, policy.ConsensusQuorum)
	maxDepth := policy.MaxDepth
	if maxDepth < 1 {
		maxDepth = 1
	}

	var (
		mu          sync.Mutex
		cancelers   = make(map[string]*branchCanceler)
		visitCounts = make(map[string]int)
		totalVisits = 0
		wg          sync.WaitGroup
		forkBudget  = maxDepth + 1
	)
	if assessment.Strategy != config.StrategyMCTS {
		forkBudget = 0
	}

	abortOthers := func(exceptID string, status BranchStatus, detail string) {
		mu.Lock()
		targets := make([]*branchCanceler, 0, len(cancelers))
		for id, bc := range cancelers {
			if id != exceptID {
				targets = append(targets, bc)
			}
		}
		mu.Unlock()
		for _, bc := range targets {
			bc.abort(status, detail)
		}
	}

	var launchBranch func(parentID, forkStepID, prefixThinking string, depth int, temp float64)
	launchBranch = func(parentID, forkStepID, prefixThinking string, depth int, temp float64) {
		brID := o.nextID("br")
		br := &BranchTrace{
			ID:              brID,
			ParentBranchID:  parentID,
			ForkFromStepID:  forkStepID,
			Depth:           depth,
			Temperature:     math.Round(temp*100) / 100,
			Status:          BranchRunning,
			CumulativeScore: 1.0,
			StartedAt:       time.Now().UTC(),
		}

		bc := newBranchCanceler(ctx)
		mu.Lock()
		session.Branches = append(session.Branches, br)
		cancelers[brID] = bc
		mu.Unlock()

		o.registry.Register(session.ID, brID, bc.abort)
		o.emitBranchEvent("branch_started", session.ID, br)

		wg.Add(1)
		go func() {
			defer wg.Done()
			defer o.registry.Unregister(session.ID, brID)

			prefixMsgs := buildForkPrefixMessages(policy.ForkMode, targetModel, prefixThinking)
			upReq := prepareUpstreamRequest(req, targetModel, assessment, br.Temperature, prefixMsgs)

			_ = o.executeBranchStreamWithCanceler(bc, policy, assessment, incomingAuth, upReq, session, br, &mu, func(candidate string) {
				if candidate == "" {
					return
				}
				reached, canon, ratio := gate.Record(br.ID, candidate)
				if reached {
					mu.Lock()
					session.ConsensusReached = true
					session.ConsensusRatio = math.Round(ratio*1000) / 1000
					mu.Unlock()
					o.emit(LiveEvent{
						Type:      "consensus_reached",
						SessionID: session.ID,
						BranchID:  br.ID,
						Payload:   map[string]any{"answer": canon, "ratio": ratio},
						Timestamp: time.Now().UTC(),
					})
					abortOthers(br.ID, BranchConsensusHalted, fmt.Sprintf("early-exit quorum %.0f%% on %s", ratio*100, canon))
				}
			})

			mu.Lock()
			br.FinishedAt = time.Now().UTC()
			br.LatencyMs = math.Round(float64(br.FinishedAt.Sub(br.StartedAt).Microseconds())/1000.0*100) / 100

			if br.Status == BranchRunning {
				if br.AnswerText != "" || len(br.ToolCalls) > 0 {
					br.Status = BranchCompleted
				} else {
					br.Status = BranchFailed
				}
			}
			if br.CandidateAnswer == "" {
				br.CandidateAnswer = ExtractCandidateAnswer(br.AnswerText)
			}
			candAnswer := br.CandidateAnswer
			brStatus := br.Status
			brClone := br.Clone()
			mu.Unlock()

			if candAnswer != "" && (brStatus == BranchCompleted || brStatus == BranchPrunedBudget) {
				reached, canon, ratio := gate.Record(br.ID, candAnswer)
				if reached {
					mu.Lock()
					session.ConsensusReached = true
					session.ConsensusRatio = math.Round(ratio*1000) / 1000
					mu.Unlock()
					o.emit(LiveEvent{
						Type:      "consensus_reached",
						SessionID: session.ID,
						BranchID:  br.ID,
						Payload:   map[string]any{"answer": canon, "ratio": ratio},
						Timestamp: time.Now().UTC(),
					})
					abortOthers(br.ID, BranchConsensusHalted, fmt.Sprintf("early-exit quorum %.0f%% on %s", ratio*100, canon))
				}
			}
			o.emitBranchEvent("branch_finished", session.ID, brClone)

			// MCTS UCB1 Prefix Forking up to policy.MaxDepth
			if brStatus == BranchPrunedPRM && depth < maxDepth {
				mu.Lock()
				canFork := forkBudget > 0 && !session.ConsensusReached
				var bestParent *BranchTrace
				var bestStepID string
				var bestPrefix string
				if canFork {
					totalVisits++
					bestParent, bestStepID, bestPrefix = selectBestPrefixUCB1Locked(session.Branches, visitCounts, totalVisits, br.ID)
					if bestParent != nil && bestPrefix != "" {
						visitCounts[bestParent.ID]++
						forkBudget--
						session.ForkedCount++
					} else {
						canFork = false
					}
				}
				mu.Unlock()

				if canFork {
					nextTemp := math.Min(1.0, br.Temperature+0.18)
					launchBranch(bestParent.ID, bestStepID, bestPrefix, depth+1, nextTemp)
				}
			}
		}()
	}

	baseTemp := 0.55
	if req.Temperature != nil {
		baseTemp = *req.Temperature
	}
	for i := 0; i < n; i++ {
		spread := (float64(i) - float64(n-1)/2.0) * 0.15
		t := math.Max(0.05, math.Min(1.1, baseTemp+spread))
		launchBranch("", "", "", 0, t)
	}

	wg.Wait()

	decided, _, winningIDs, ratio := gate.Winner()
	session.ConsensusReached = decided
	if ratio > session.ConsensusRatio {
		session.ConsensusRatio = math.Round(ratio*1000) / 1000
	}

	winner := selectWinnerBranch(session.Branches, winningIDs, req.ExpectsJSON())
	if winner == nil {
		return fmt.Errorf("all %d rollouts failed without producing an answer", len(session.Branches))
	}

	if policy.EnableBudgetCap && winner.AnswerText == "" && len(winner.ToolCalls) == 0 && winner.ThinkingText != "" {
		if synth, err := o.synthesizeFromPartial(ctx, incomingAuth, req, targetModel, winner.ThinkingText); err == nil && synth != "" {
			winner.AnswerText = synth
			winner.AnswerTokens += hardness.EstimateTokens(synth)
			winner.CandidateAnswer = ExtractCandidateAnswer(synth)
		}
	}

	winner.Status = BranchWinner
	session.WinnerBranchID = winner.ID
	session.WinningAnswer = winner.AnswerText
	if session.WinningAnswer == "" && len(winner.ToolCalls) == 0 {
		session.WinningAnswer = winner.ThinkingText
	}
	return nil
}

func buildForkPrefixMessages(mode config.ForkMode, targetModel, prefixThinking string) []gateway.Message {
	if prefixThinking == "" {
		return nil
	}
	resolved := mode
	if resolved == "" || resolved == config.ForkModeAuto {
		lm := strings.ToLower(targetModel)
		if strings.HasPrefix(lm, "o1") || strings.HasPrefix(lm, "o3") || strings.HasPrefix(lm, "gpt-") {
			resolved = config.ForkModePrompt
		} else {
			resolved = config.ForkModeAssistant
		}
	}
	if resolved == config.ForkModePrompt {
		return []gateway.Message{
			{
				Role:    "user",
				Content: "Continue solving from these verified intermediate reasoning steps:\n\n" + prefixThinking,
			},
		}
	}
	return []gateway.Message{
		{Role: "assistant", Content: "<think>\n" + prefixThinking + "\n"},
	}
}

func (o *Orchestrator) executeBranchStream(
	ctx context.Context,
	policy config.Policy,
	assessment hardness.Assessment,
	incomingAuth string,
	req gateway.ChatCompletionRequest,
	session *SessionTrace,
	br *BranchTrace,
	onDelta func(gateway.StreamEvent) error,
) error {
	bc := newBranchCanceler(ctx)
	o.registry.Register(session.ID, br.ID, bc.abort)
	defer o.registry.Unregister(session.ID, br.ID)

	var localMu sync.Mutex
	return o.executeBranchStreamWithCanceler(bc, policy, assessment, incomingAuth, req, session, br, &localMu, func(string) {}, onDelta)
}

func (o *Orchestrator) executeBranchStreamWithCanceler(
	bc *branchCanceler,
	policy config.Policy,
	assessment hardness.Assessment,
	incomingAuth string,
	req gateway.ChatCompletionRequest,
	session *SessionTrace,
	br *BranchTrace,
	mu *sync.Mutex,
	onCandidate func(string),
	extraDelta ...func(gateway.StreamEvent) error,
) error {
	var thinkBuf strings.Builder
	var ansBuf strings.Builder
	var toolCalls []gateway.ToolCall
	segmenter := &StepSegmenter{}
	stepIdx := 0
	prevStepID := br.ForkFromStepID
	keepAliveFn, _ := bc.ctx.Value(ctxKeepAliveKey).(KeepAliveFunc)

	processStep := func(stepText string) error {
		stepIdx++
		mu.Lock()
		prevSteps := append([]StepNode(nil), br.Steps...)
		curCum := br.CumulativeScore
		mu.Unlock()

		sc := o.prm.ScoreStep(bc.ctx, session.Prompt, prevSteps, stepText)
		cum := math.Round((curCum*sc.Score)*1000) / 1000

		toks := hardness.EstimateTokens(stepText)
		stepID := fmt.Sprintf("%s-s%d", br.ID, stepIdx)
		pruned, pruneReason := ShouldPrune(cum, policy.PruneThreshold)

		node := StepNode{
			ID:           stepID,
			BranchID:     br.ID,
			ParentStepID: prevStepID,
			Index:        stepIdx,
			Content:      stepText,
			StepScore:    sc.Score,
			Cumulative:   cum,
			Tokens:       toks,
			Reason:       sc.Reason,
			MathChecked:  sc.MathChecked,
			MathFailed:   sc.MathFailed,
			PrunedAtStep: pruned,
			CreatedAt:    time.Now().UTC(),
		}
		prevStepID = stepID

		mu.Lock()
		br.CumulativeScore = cum
		br.Steps = append(br.Steps, node)
		stepsLen := len(br.Steps)
		mu.Unlock()

		o.emit(LiveEvent{
			Type:      "step_scored",
			SessionID: session.ID,
			BranchID:  br.ID,
			Payload:   node,
			Timestamp: node.CreatedAt,
		})
		if keepAliveFn != nil && policy.StreamKeepAlive {
			keepAliveFn(session.ID, br.ID, node)
		}

		if cand := ExtractCandidateAnswer(stepText); cand != "" && (strings.Contains(stepText, `\boxed{`) || strings.Contains(strings.ToLower(stepText), "answer:")) {
			mu.Lock()
			br.CandidateAnswer = cand
			mu.Unlock()
			onCandidate(cand)
		}

		if pruned && stepsLen >= 1 {
			bc.abort(BranchPrunedPRM, pruneReason)
			return context.Canceled
		}
		return nil
	}

	err := o.client.StreamChat(bc.ctx, incomingAuth, req, func(ev gateway.StreamEvent) error {
		if ev.Usage != nil {
			mu.Lock()
			if ev.Usage.PromptTokens > 0 {
				br.PromptTokens = ev.Usage.PromptTokens
			}
			if ev.Usage.CompletionTokensDetails != nil && ev.Usage.CompletionTokensDetails.ReasoningTokens > 0 {
				br.ReasoningTokens = ev.Usage.CompletionTokensDetails.ReasoningTokens
			}
			if ev.Usage.CompletionTokens > 0 {
				ansTok := ev.Usage.CompletionTokens - br.ReasoningTokens
				if ansTok > 0 {
					br.AnswerTokens = ansTok
				}
			}
			mu.Unlock()
		}

		switch ev.Phase {
		case gateway.PhaseThinking:
			if ev.Text != "" {
				thinkBuf.WriteString(ev.Text)
				est := hardness.EstimateTokens(thinkBuf.String())
				mu.Lock()
				if est > br.ReasoningTokens {
					br.ReasoningTokens = est
				}
				rTok := br.ReasoningTokens
				mu.Unlock()
				for _, step := range segmenter.Feed(ev.Text) {
					if stepErr := processStep(step); stepErr != nil {
						return stepErr
					}
				}
				if policy.EnableBudgetCap && rTok > assessment.Budget {
					bc.abort(BranchPrunedBudget, fmt.Sprintf("reasoning tokens %d exceeded budget %d", rTok, assessment.Budget))
					return context.Canceled
				}
			}
		case gateway.PhaseAnswer:
			if len(ev.ToolCalls) > 0 {
				toolCalls = mergeToolCalls(toolCalls, ev.ToolCalls)
			}
			if ev.Text != "" {
				if rem := segmenter.Flush(); rem != "" {
					if stepErr := processStep(rem); stepErr != nil {
						return stepErr
					}
				}
				ansBuf.WriteString(ev.Text)
				est := hardness.EstimateTokens(ansBuf.String())
				mu.Lock()
				if est > br.AnswerTokens {
					br.AnswerTokens = est
				}
				mu.Unlock()
			}
		}

		for _, fn := range extraDelta {
			if fn != nil {
				if cbErr := fn(ev); cbErr != nil {
					return cbErr
				}
			}
		}
		return nil
	})

	mu.Lock()
	curStatus := br.Status
	mu.Unlock()
	if rem := segmenter.Flush(); rem != "" && curStatus == BranchRunning {
		_ = processStep(rem)
	}

	mu.Lock()
	br.ThinkingText = thinkBuf.String()
	br.AnswerText = strings.TrimSpace(ansBuf.String())
	br.ToolCalls = toolCalls
	if br.PromptTokens == 0 {
		br.PromptTokens = session.PromptTokens
	}
	if st, reason := bc.outcome(); st != "" {
		br.Status = st
		br.StatusReason = reason
		if assessment.Budget > br.ReasoningTokens {
			br.SavedTokens = assessment.Budget - br.ReasoningTokens
		}
		mu.Unlock()
		return nil
	}
	if err != nil {
		mu.Unlock()
		return err
	}
	if br.Status == BranchRunning {
		br.Status = BranchCompleted
	}
	mu.Unlock()
	return nil
}

func mergeToolCalls(dst []gateway.ToolCall, delta []gateway.ToolCall) []gateway.ToolCall {
	for _, dc := range delta {
		idx := len(dst)
		if dc.Index != nil {
			idx = *dc.Index
		}
		for len(dst) <= idx {
			dst = append(dst, gateway.ToolCall{})
		}
		if dc.ID != "" {
			dst[idx].ID = dc.ID
		}
		if dc.Type != "" {
			dst[idx].Type = dc.Type
		}
		if dc.Function != nil {
			if dst[idx].Function == nil {
				dst[idx].Function = &gateway.ToolCallFunc{}
			}
			if dc.Function.Name != "" {
				dst[idx].Function.Name += dc.Function.Name
			}
			if dc.Function.Arguments != "" {
				dst[idx].Function.Arguments += dc.Function.Arguments
			}
		}
	}
	return dst
}

func (o *Orchestrator) synthesizeFromPartial(ctx context.Context, incomingAuth string, orig gateway.ChatCompletionRequest, targetModel, partialThinking string) (string, error) {
	if len(partialThinking) > 2500 {
		partialThinking = partialThinking[len(partialThinking)-2500:]
	}
	msgs := append([]gateway.Message(nil), orig.Messages...)
	msgs = append(msgs, gateway.Message{
		Role:    "assistant",
		Content: "<think>\n" + partialThinking + "\n</think>\nFinal Answer:",
	})
	maxOut := 256
	temp := 0.1
	resp, err := o.client.CompleteOnce(ctx, incomingAuth, gateway.ChatCompletionRequest{
		Model:          targetModel,
		Messages:       msgs,
		MaxTokens:      &maxOut,
		Temperature:    &temp,
		ResponseFormat: orig.ResponseFormat,
	})
	if err != nil || resp == nil || len(resp.Choices) == 0 {
		return "", err
	}
	return strings.TrimSpace(resp.Choices[0].Message.TextContent()), nil
}

func prepareUpstreamRequest(orig gateway.ChatCompletionRequest, targetModel string, assessment hardness.Assessment, temp float64, prefixMsgs []gateway.Message) gateway.ChatCompletionRequest {
	cp := orig
	cp.Model = targetModel
	cp.Stream = true
	cp.Temperature = &temp
	if len(prefixMsgs) > 0 {
		msgs := make([]gateway.Message, 0, len(orig.Messages)+len(prefixMsgs))
		msgs = append(msgs, orig.Messages...)
		msgs = append(msgs, prefixMsgs...)
		cp.Messages = msgs
	}
	totalAllowance := assessment.Budget + 512
	if orig.MaxCompletionTokens == nil && orig.MaxTokens == nil {
		cp.MaxCompletionTokens = &totalAllowance
	} else if orig.MaxCompletionTokens != nil && *orig.MaxCompletionTokens > totalAllowance {
		cp.MaxCompletionTokens = &totalAllowance
	} else if orig.MaxTokens != nil && *orig.MaxTokens > totalAllowance {
		cp.MaxTokens = &totalAllowance
	}
	if cp.ReasoningEffort == "" {
		cp.ReasoningEffort = assessment.ReasoningEffort
	}
	return cp
}

func selectBestPrefixUCB1Locked(branches []*BranchTrace, visits map[string]int, totalVisits int, excludeID string) (*BranchTrace, string, string) {
	var bestBr *BranchTrace
	bestUCB := -1.0
	for _, br := range branches {
		if br.ID == excludeID || br.Status == BranchPrunedPRM || br.Status == BranchPrunedManual || br.Status == BranchFailed {
			continue
		}
		if len(br.Steps) == 0 {
			continue
		}
		v := visits[br.ID]
		explore := 0.35 * math.Sqrt(math.Log(float64(totalVisits+1))/float64(v+1))
		ucb := br.CumulativeScore + explore
		if ucb > bestUCB {
			bestUCB = ucb
			bestBr = br
		}
	}
	if bestBr == nil || len(bestBr.Steps) == 0 {
		return nil, "", ""
	}
	keep := len(bestBr.Steps)
	if keep > 3 {
		keep = 3
	}
	parts := make([]string, 0, keep)
	for i := 0; i < keep; i++ {
		parts = append(parts, bestBr.Steps[i].Content)
	}
	return bestBr, bestBr.Steps[keep-1].ID, strings.Join(parts, "\n\n")
}

func selectWinnerBranch(branches []*BranchTrace, winningIDs []string, expectsJSON bool) *BranchTrace {
	winSet := make(map[string]struct{}, len(winningIDs))
	for _, id := range winningIDs {
		winSet[id] = struct{}{}
	}
	var best *BranchTrace
	bestScore := -1.0
	for _, br := range branches {
		if br.AnswerText == "" && br.ThinkingText == "" && len(br.ToolCalls) == 0 {
			continue
		}
		score := br.CumulativeScore
		if _, inWin := winSet[br.ID]; inWin {
			score += 2.0
		}
		if br.Status == BranchCompleted {
			score += 0.5
		}
		if br.AnswerText != "" || len(br.ToolCalls) > 0 {
			score += 0.3
		}
		if expectsJSON && br.AnswerText != "" {
			if ValidateAnswerJSON(br.AnswerText) {
				score += 1.5
			} else {
				score -= 1.0
			}
		}
		if score > bestScore {
			bestScore = score
			best = br
		}
	}
	return best
}

func (o *Orchestrator) finalizeFinOps(policy config.Policy, s *SessionTrace, targetModel string) {
	totalReason := 0
	totalAns := 0
	prunedCount := 0
	savedFromPrune := 0
	for _, br := range s.Branches {
		totalReason += br.ReasoningTokens
		totalAns += br.AnswerTokens
		savedFromPrune += br.SavedTokens
		if br.Status == BranchPrunedPRM || br.Status == BranchPrunedManual || br.Status == BranchPrunedBudget || br.Status == BranchConsensusHalted {
			prunedCount++
		}
	}
	s.ReasoningTokens = totalReason
	s.AnswerTokens = totalAns
	s.PrunedCount = prunedCount

	baselineReasoning := policy.MaxBudget
	saved := (baselineReasoning - totalReason) + savedFromPrune
	if saved < 0 {
		saved = 0
	}
	if saved > baselineReasoning {
		saved = baselineReasoning
	}
	s.SavedTokens = saved

	inCostPer1M, outCostPer1M := policy.EffectiveCosts(targetModel)
	_, baseOutPer1M := policy.EffectiveCosts(s.Model)

	inCost := float64(s.PromptTokens) * inCostPer1M / 1_000_000.0
	outCost := float64(totalReason+totalAns) * outCostPer1M / 1_000_000.0
	s.EstimatedCostUSD = math.Round((inCost+outCost)*1_000_000) / 1_000_000

	// Include cross-model price arbitrage savings when fast_model was used.
	baseTotalCost := (float64(s.PromptTokens)*inCostPer1M + float64(baselineReasoning+totalAns)*baseOutPer1M) / 1_000_000.0
	savedCost := baseTotalCost - (inCost + outCost)
	if savedCost < 0 {
		savedCost = float64(saved) * outCostPer1M / 1_000_000.0
	}
	s.SavedCostUSD = math.Round(savedCost*1_000_000) / 1_000_000
}

func (o *Orchestrator) buildChatResponse(model string, s *SessionTrace) gateway.ChatCompletionResponse {
	var winner *BranchTrace
	for _, br := range s.Branches {
		if br.ID == s.WinnerBranchID {
			winner = br
			break
		}
	}
	thinking := ""
	var tcalls []gateway.ToolCall
	finishReason := "stop"
	if winner != nil {
		thinking = winner.ThinkingText
		tcalls = winner.ToolCalls
		if len(tcalls) > 0 && s.WinningAnswer == "" {
			finishReason = "tool_calls"
		}
	}
	return gateway.ChatCompletionResponse{
		ID:      s.ID,
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   model,
		Choices: []gateway.ResponseChoice{
			{
				Index: 0,
				Message: gateway.Message{
					Role:             "assistant",
					Content:          s.WinningAnswer,
					ReasoningContent: thinking,
					ToolCalls:        tcalls,
				},
				FinishReason: finishReason,
			},
		},
		Usage: gateway.Usage{
			PromptTokens:     s.PromptTokens,
			CompletionTokens: s.ReasoningTokens + s.AnswerTokens,
			TotalTokens:      s.PromptTokens + s.ReasoningTokens + s.AnswerTokens,
			CompletionTokensDetails: &gateway.CompletionTokensDetails{
				ReasoningTokens: s.ReasoningTokens,
			},
		},
	}
}

func (o *Orchestrator) upsert(s *SessionTrace) {
	if o.sink != nil {
		o.sink.UpsertSession(s.Clone())
	}
}

func (o *Orchestrator) emit(ev LiveEvent) {
	if o.sink != nil {
		if st, ok := ev.Payload.(*SessionTrace); ok {
			ev.Payload = st.Clone()
		} else if br, ok := ev.Payload.(*BranchTrace); ok {
			ev.Payload = br.Clone()
		}
		o.sink.EmitEvent(ev)
	}
}

func (o *Orchestrator) emitBranchEvent(evType, sessionID string, br *BranchTrace) {
	o.emit(LiveEvent{
		Type:      evType,
		SessionID: sessionID,
		BranchID:  br.ID,
		Payload:   br,
		Timestamp: time.Now().UTC(),
	})
}
