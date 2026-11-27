package rollout

import (
	"context"
	"fmt"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/alexandrmotologa/thinkscale/pkg/config"
	"github.com/alexandrmotologa/thinkscale/pkg/gateway"
	"github.com/alexandrmotologa/thinkscale/pkg/hardness"
)

// Orchestrator coordinates adaptive rollouts, step-level PRM verification,
// live branch pruning, MCTS prefix forking, and early-exit consensus.
type Orchestrator struct {
	client   *gateway.Client
	prm      *PRMScorer
	registry *PruneRegistry
	sink     TelemetrySink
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
// If onStreamDelta is non-nil and the strategy is single-path (direct or adaptive),
// deltas are forwarded in real time as they arrive from upstream.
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

	session := &SessionTrace{
		ID:              sessionID,
		Model:           req.Model,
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
		err = o.runSingle(ctx, policy, assessment, incomingAuth, req, session, onStreamDelta)
	} else {
		err = o.runMultiPath(ctx, policy, assessment, incomingAuth, req, session)
	}

	session.TotalMs = math.Round(float64(time.Since(startTime).Microseconds())/1000.0*100) / 100
	session.CompletedAt = time.Now().UTC()

	// Aggregate token metrics & FinOps savings across branches.
	o.finalizeFinOps(policy, session)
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

	resp := o.buildChatResponse(req.Model, session)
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

	upReq := prepareUpstreamRequest(req, assessment, temp, nil)
	// For direct trivial path without PRM monitoring, stream straight through.
	streamDirect := onStreamDelta != nil && assessment.Strategy == config.StrategyDirect

	err := o.executeBranchStream(ctx, policy, assessment, incomingAuth, upReq, session, br, func(ev gateway.StreamEvent) error {
		if streamDirect {
			return onStreamDelta(ev)
		}
		return nil
	})
	if err != nil && br.AnswerText == "" && br.Status != BranchPrunedBudget {
		br.Status = BranchFailed
		br.StatusReason = err.Error()
		br.FinishedAt = time.Now().UTC()
		o.emitBranchEvent("branch_finished", session.ID, br)
		return err
	}

	// Active budget-cap synthesis if upstream hit reasoning ceiling inside <think> without answering.
	if policy.EnableBudgetCap && br.AnswerText == "" && br.ThinkingText != "" {
		synth, synthErr := o.synthesizeFromPartial(ctx, incomingAuth, req, br.ThinkingText)
		if synthErr == nil && synth != "" {
			br.AnswerText = synth
			br.AnswerTokens += hardness.EstimateTokens(synth)
			br.Status = BranchWinner
			br.StatusReason = "synthesized after reasoning budget cap"
			if streamDirect {
				_ = onStreamDelta(gateway.StreamEvent{Phase: gateway.PhaseAnswer, Text: synth, Model: req.Model})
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
	if session.WinningAnswer == "" {
		session.WinningAnswer = br.ThinkingText
	}
	if streamDirect == false && onStreamDelta != nil {
		if br.ThinkingText != "" {
			_ = onStreamDelta(gateway.StreamEvent{Phase: gateway.PhaseThinking, Text: br.ThinkingText, Model: req.Model})
		}
		if session.WinningAnswer != "" {
			_ = onStreamDelta(gateway.StreamEvent{Phase: gateway.PhaseAnswer, Text: session.WinningAnswer, Model: req.Model})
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
	session *SessionTrace,
) error {
	n := assessment.Rollouts
	if n < 2 {
		n = 2
	}
	gate := NewConsensusGate(n, policy.ConsensusQuorum)

	var (
		mu         sync.Mutex
		cancelers  = make(map[string]*branchCanceler)
		wg         sync.WaitGroup
		forkBudget = 2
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

			var prefixMsgs []gateway.Message
			if prefixThinking != "" {
				prefixMsgs = []gateway.Message{
					{Role: "assistant", Content: "<think>\n" + prefixThinking + "\n"},
				}
			}
			upReq := prepareUpstreamRequest(req, assessment, br.Temperature, prefixMsgs)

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
				if br.AnswerText != "" {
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

			// MCTS-Lite Prefix Forking: when a branch is pruned by PRM early, fork a child
			// from the highest-scoring surviving sibling step prefix.
			if brStatus == BranchPrunedPRM && depth < 1 {
				mu.Lock()
				canFork := forkBudget > 0 && !session.ConsensusReached
				var bestParent *BranchTrace
				var bestStepID string
				var bestPrefix string
				if canFork {
					bestParent, bestStepID, bestPrefix = findBestPrefixLocked(session.Branches, br.ID)
					if bestParent != nil && bestPrefix != "" {
						forkBudget--
						session.ForkedCount++
					} else {
						canFork = false
					}
				}
				mu.Unlock()

				if canFork {
					nextTemp := math.Min(1.0, br.Temperature+0.2)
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

	// Select winning branch.
	decided, _, winningIDs, ratio := gate.Winner()
	session.ConsensusReached = decided
	if ratio > session.ConsensusRatio {
		session.ConsensusRatio = math.Round(ratio*1000) / 1000
	}

	winner := selectWinnerBranch(session.Branches, winningIDs)
	if winner == nil {
		return fmt.Errorf("all %d rollouts failed without producing an answer", len(session.Branches))
	}

	// If winner was halted at reasoning cap before emitting final text, synthesize answer.
	if policy.EnableBudgetCap && winner.AnswerText == "" && winner.ThinkingText != "" {
		if synth, err := o.synthesizeFromPartial(ctx, incomingAuth, req, winner.ThinkingText); err == nil && synth != "" {
			winner.AnswerText = synth
			winner.AnswerTokens += hardness.EstimateTokens(synth)
			winner.CandidateAnswer = ExtractCandidateAnswer(synth)
		}
	}

	winner.Status = BranchWinner
	session.WinnerBranchID = winner.ID
	session.WinningAnswer = winner.AnswerText
	if session.WinningAnswer == "" {
		session.WinningAnswer = winner.ThinkingText
	}
	return nil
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
	return o.executeBranchStreamWithCanceler(bc, policy, assessment, incomingAuth, req, session, br, &localMu, func(string) {
		// single-path has no consensus callback
	}, onDelta)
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
	segmenter := &StepSegmenter{}
	stepIdx := 0
	prevStepID := br.ForkFromStepID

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

func (o *Orchestrator) synthesizeFromPartial(ctx context.Context, incomingAuth string, orig gateway.ChatCompletionRequest, partialThinking string) (string, error) {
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
		Model:       orig.Model,
		Messages:    msgs,
		MaxTokens:   &maxOut,
		Temperature: &temp,
	})
	if err != nil || resp == nil || len(resp.Choices) == 0 {
		return "", err
	}
	return strings.TrimSpace(resp.Choices[0].Message.TextContent()), nil
}

func prepareUpstreamRequest(orig gateway.ChatCompletionRequest, assessment hardness.Assessment, temp float64, prefixMsgs []gateway.Message) gateway.ChatCompletionRequest {
	cp := orig
	cp.Stream = true
	cp.Temperature = &temp
	if len(prefixMsgs) > 0 {
		msgs := make([]gateway.Message, 0, len(orig.Messages)+len(prefixMsgs))
		msgs = append(msgs, orig.Messages...)
		msgs = append(msgs, prefixMsgs...)
		cp.Messages = msgs
	}
	// Inject calibrated budget ceiling (reasoning + answer allowance).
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

func findBestPrefixLocked(branches []*BranchTrace, excludeID string) (*BranchTrace, string, string) {
	var bestBr *BranchTrace
	bestScore := -1.0
	for _, br := range branches {
		if br.ID == excludeID || br.Status == BranchPrunedPRM || br.Status == BranchPrunedManual || br.Status == BranchFailed {
			continue
		}
		if len(br.Steps) == 0 {
			continue
		}
		if br.CumulativeScore > bestScore {
			bestScore = br.CumulativeScore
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

func selectWinnerBranch(branches []*BranchTrace, winningIDs []string) *BranchTrace {
	winSet := make(map[string]struct{}, len(winningIDs))
	for _, id := range winningIDs {
		winSet[id] = struct{}{}
	}
	var best *BranchTrace
	bestScore := -1.0
	for _, br := range branches {
		if br.AnswerText == "" && br.ThinkingText == "" {
			continue
		}
		score := br.CumulativeScore
		if _, inWin := winSet[br.ID]; inWin {
			score += 2.0
		}
		if br.Status == BranchCompleted {
			score += 0.5
		}
		if br.AnswerText != "" {
			score += 0.3
		}
		if score > bestScore {
			bestScore = score
			best = br
		}
	}
	return best
}

func (o *Orchestrator) finalizeFinOps(policy config.Policy, s *SessionTrace) {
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

	// Baseline cost: single-request uncalibrated MaxBudget ceiling minus actual tokens used,
	// avoiding inflated multi-branch multipliers.
	baselineReasoning := policy.MaxBudget
	saved := (baselineReasoning - totalReason) + savedFromPrune
	if saved < 0 {
		saved = 0
	}
	if saved > baselineReasoning {
		saved = baselineReasoning
	}
	s.SavedTokens = saved

	inCost := float64(s.PromptTokens) * policy.InputCostPer1M / 1_000_000.0
	outCost := float64(totalReason+totalAns) * policy.OutputCostPer1M / 1_000_000.0
	s.EstimatedCostUSD = math.Round((inCost+outCost)*1_000_000) / 1_000_000
	s.SavedCostUSD = math.Round((float64(saved)*policy.OutputCostPer1M/1_000_000.0)*1_000_000) / 1_000_000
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
	if winner != nil {
		thinking = winner.ThinkingText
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
				},
				FinishReason: "stop",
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
