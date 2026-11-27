package rollout

import (
	"context"
	"fmt"
	"sync"
)

// PruneRegistry tracks active branch cancellation handles so either the PRM engine,
// the consensus gate, or a human operator in the Cockpit can abort a live branch.
type PruneRegistry struct {
	mu      sync.Mutex
	cancels map[string]branchHandle
}

type branchHandle struct {
	cancel func(reason BranchStatus, detail string)
}

// NewPruneRegistry constructs an empty live branch registry.
func NewPruneRegistry() *PruneRegistry {
	return &PruneRegistry{
		cancels: make(map[string]branchHandle),
	}
}

func branchKey(sessionID, branchID string) string {
	return sessionID + "::" + branchID
}

// Register binds a live cancellation callback to (sessionID, branchID).
func (r *PruneRegistry) Register(sessionID, branchID string, cancelFn func(reason BranchStatus, detail string)) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.cancels[branchKey(sessionID, branchID)] = branchHandle{cancel: cancelFn}
	r.mu.Unlock()
}

// Unregister removes a finished branch handle.
func (r *PruneRegistry) Unregister(sessionID, branchID string) {
	if r == nil {
		return
	}
	r.mu.Lock()
	delete(r.cancels, branchKey(sessionID, branchID))
	r.mu.Unlock()
}

// PruneManual triggers live cancellation from the Cockpit API.
func (r *PruneRegistry) PruneManual(sessionID, branchID string) bool {
	if r == nil {
		return false
	}
	r.mu.Lock()
	h, ok := r.cancels[branchKey(sessionID, branchID)]
	r.mu.Unlock()
	if !ok {
		return false
	}
	h.cancel(BranchPrunedManual, "manually pruned from Cockpit")
	return true
}

// ShouldPrune evaluates cumulative path confidence C(T_t) against theta_prune.
func ShouldPrune(cumulative float64, threshold float64) (bool, string) {
	if cumulative < threshold {
		return true, fmt.Sprintf("cumulative confidence %.3f < threshold %.3f", cumulative, threshold)
	}
	return false, ""
}

// NewBranchContext wraps parent with a cancellable context that records why it was canceled.
type branchCanceler struct {
	ctx    context.Context
	cancel context.CancelFunc
	mu     sync.Mutex
	status BranchStatus
	reason string
}

func newBranchCanceler(parent context.Context) *branchCanceler {
	ctx, cancel := context.WithCancel(parent)
	return &branchCanceler{
		ctx:    ctx,
		cancel: cancel,
	}
}

func (b *branchCanceler) abort(status BranchStatus, reason string) {
	b.mu.Lock()
	if b.status == "" {
		b.status = status
		b.reason = reason
	}
	b.mu.Unlock()
	b.cancel()
}

func (b *branchCanceler) outcome() (BranchStatus, string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.status, b.reason
}
