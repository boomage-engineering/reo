package daemon

import (
	"fmt"
	"sync"
)

const (
	// DefaultMaxVMs is the default bounded LRU capacity for per-VM trust states,
	// preventing unbounded host memory growth under ephemeral VM churn.
	DefaultMaxVMs = 65536

	// DefaultAlphaDown is the fast EMA decay factor when instantaneous trust drops (s_t < T_{t-1}).
	DefaultAlphaDown = 0.50

	// DefaultAlphaUp is the slow EMA recovery factor when instantaneous trust rises (s_t > T_{t-1}).
	DefaultAlphaUp = 0.90
)

// EnforcementBand represents the 4-band graduated enforcement policy matching
// `enum reo_enforcement_band` in bpf/reo_common.h and `EnforcementBand` in reo/schema.py.
type EnforcementBand uint32

const (
	FullEgress       EnforcementBand = 0 // T_t > 0.7
	ThrottleWebOnly  EnforcementBand = 1 // 0.4 < T_t <= 0.7
	CuratedAllowlist EnforcementBand = 2 // 0.2 < T_t <= 0.4
	CutAndEscalate   EnforcementBand = 3 // T_t <= 0.2
)

// String returns the canonical schema enum string for the enforcement band.
func (b EnforcementBand) String() string {
	switch b {
	case FullEgress:
		return "full_egress"
	case ThrottleWebOnly:
		return "throttle_web_only"
	case CuratedAllowlist:
		return "curated_allowlist"
	case CutAndEscalate:
		return "cut_and_escalate"
	default:
		return "cut_and_escalate"
	}
}

// BandFromTrust maps continuous EMA trust T_t in [0, 1] to the 4-band enforcement policy.
func BandFromTrust(trust float64) EnforcementBand {
	if trust > 0.7 {
		return FullEgress
	}
	if trust > 0.4 {
		return ThrottleWebOnly
	}
	if trust > 0.2 {
		return CuratedAllowlist
	}
	return CutAndEscalate
}

// TenantContext holds closed-enum account metadata for trust prior initialization (zero guest strings).
type TenantContext struct {
	PlanTier                string // "anonymous", "free", "pro", "enterprise"
	AccountAgeBucket        string // "lt_1h", "1h_24h", "1d_7d", "7d_30d", "gt_30d"
	PriorCleanWindowsBucket string // "0", "1_10", "11_100", "gt_100"
}

// PriorFromTenant computes account-level trust prior T_0 matching `reo/engine/trust.py`:
//   - anonymous / free + <24h (or nil): T_0 = 0.50
//   - free established (>=24h or >=11 clean windows) or pro/enterprise new: T_0 = 0.70
//   - pro / enterprise established (>7d or >100 clean windows): T_0 = 0.85
func PriorFromTenant(tc *TenantContext) float64 {
	if tc == nil {
		return 0.50
	}
	plan := tc.PlanTier
	if plan == "" {
		plan = "free"
	}
	age := tc.AccountAgeBucket
	if age == "" {
		age = "lt_1h"
	}
	clean := tc.PriorCleanWindowsBucket
	if clean == "" {
		clean = "0"
	}

	switch plan {
	case "pro", "enterprise":
		if age == "7d_30d" || age == "gt_30d" || clean == "gt_100" {
			return 0.85
		}
		return 0.70
	case "anonymous":
		if clean == "gt_100" {
			return 0.70
		}
		return 0.50
	default: // "free" or fallback
		if (age == "1d_7d" || age == "7d_30d" || age == "gt_30d") || clean == "11_100" || clean == "gt_100" {
			return 0.70
		}
		return 0.50
	}
}

// TrustState stores the mutable per-VM continuous EMA trust state.
type TrustState struct {
	VMID              string
	TrustPriorT0      float64
	TrustEMATt        float64
	LastInstantSt     float64
	Band              EnforcementBand
	WindowsSeen       uint64
	SafetyFuseTripped bool
	LastUpdatedNS     int64
}

type trustEntry struct {
	state TrustState
	prev  *trustEntry
	next  *trustEntry
}

// TrustUpdate holds the zero-allocation snapshot produced by TrustTracker.UpdateFromInput.
type TrustUpdate struct {
	VMID               string
	TrustPriorT0       float64
	TrustInstantSt     float64
	TrustEMATt         float64
	PrevBand           EnforcementBand
	Band               EnforcementBand
	BandChanged        bool
	FirstObservation   bool
	SafetyFuseTripped  bool
	Tier2Escalated     bool
	PAbuse             float64
	MLPAbuse           float64
	HeuristicRisk      float64
	MinHeuristicMargin float64
	TriggeredMask      uint16
	BarredMask         uint16
}

// TrustTracker maintains bounded per-VM continuous asymmetric EMA Trust State:
// T_t = alpha * T_{t-1} + (1 - alpha) * s_t, using alphaDown when s_t < T_{t-1} and alphaUp otherwise.
type TrustTracker struct {
	mu                  sync.RWMutex
	scorer              *Tier1Scorer
	alphaDown           float64
	alphaUp             float64
	severeOverflowCount uint32
	maxVMs              int
	states              map[string]*trustEntry
	head                *trustEntry // most recently updated
	tail                *trustEntry // least recently updated
	scratchScore        ScoringResult
}

// NewTrustTracker creates a TrustTracker using asymmetric EMA defaults (alphaDown=0.50, alphaUp=0.90)
// and DefaultMaxVMs (65536). If alpha != 0.70, alphaDown=min(alpha, 0.50) and alphaUp=max(alpha, 0.90).
func NewTrustTracker(scorer *Tier1Scorer, alpha float64, severeOverflowCount uint32) (*TrustTracker, error) {
	if alpha < 0.0 || alpha > 1.0 {
		return nil, fmt.Errorf("daemon: alpha must be in [0, 1], got %v", alpha)
	}
	aDown, aUp := DefaultAlphaDown, DefaultAlphaUp
	if alpha != 0.70 {
		if alpha < aDown {
			aDown = alpha
		}
		if alpha > aUp {
			aUp = alpha
		}
	}
	return NewTrustTrackerAsymmetric(scorer, aDown, aUp, severeOverflowCount, DefaultMaxVMs)
}

// NewTrustTrackerWithMaxVMs creates a bounded-LRU TrustTracker with default asymmetric EMA rates.
func NewTrustTrackerWithMaxVMs(scorer *Tier1Scorer, alpha float64, severeOverflowCount uint32, maxVMs int) (*TrustTracker, error) {
	t, err := NewTrustTracker(scorer, alpha, severeOverflowCount)
	if err != nil {
		return nil, err
	}
	if maxVMs <= 0 {
		return nil, fmt.Errorf("daemon: maxVMs must be > 0, got %d", maxVMs)
	}
	t.maxVMs = maxVMs
	return t, nil
}

// NewTrustTrackerAsymmetric creates a bounded-LRU TrustTracker with explicit asymmetric EMA rates.
func NewTrustTrackerAsymmetric(scorer *Tier1Scorer, alphaDown, alphaUp float64, severeOverflowCount uint32, maxVMs int) (*TrustTracker, error) {
	if alphaDown < 0.0 || alphaDown > 1.0 {
		return nil, fmt.Errorf("daemon: alphaDown must be in [0, 1], got %v", alphaDown)
	}
	if alphaUp < 0.0 || alphaUp > 1.0 {
		return nil, fmt.Errorf("daemon: alphaUp must be in [0, 1], got %v", alphaUp)
	}
	if maxVMs <= 0 {
		return nil, fmt.Errorf("daemon: maxVMs must be > 0, got %d", maxVMs)
	}
	if scorer == nil {
		scorer = NewTier1Scorer(nil)
	}
	if severeOverflowCount == 0 {
		severeOverflowCount = 3
	}
	initCap := 64
	if maxVMs < initCap {
		initCap = maxVMs
	}
	return &TrustTracker{
		scorer:              scorer,
		alphaDown:           alphaDown,
		alphaUp:             alphaUp,
		severeOverflowCount: severeOverflowCount,
		maxVMs:              maxVMs,
		states:              make(map[string]*trustEntry, initCap),
	}, nil
}

// AlphaDown returns the EMA decay factor used when s_t < T_{t-1}.
func (t *TrustTracker) AlphaDown() float64 {
	return t.alphaDown
}

// AlphaUp returns the EMA recovery factor used when s_t >= T_{t-1}.
func (t *TrustTracker) AlphaUp() float64 {
	return t.alphaUp
}

// MaxVMs returns the bounded LRU capacity.
func (t *TrustTracker) MaxVMs() int {
	return t.maxVMs
}

// Len returns the number of currently tracked VMs.
func (t *TrustTracker) Len() int {
	t.mu.RLock()
	n := len(t.states)
	t.mu.RUnlock()
	return n
}

// Scorer returns the underlying Tier1Scorer.
func (t *TrustTracker) Scorer() *Tier1Scorer {
	return t.scorer
}

// GetState returns the current TrustState for vmID, if present.
func (t *TrustTracker) GetState(vmID string) (TrustState, bool) {
	t.mu.RLock()
	ent, ok := t.states[vmID]
	var st TrustState
	if ok {
		st = ent.state
	}
	t.mu.RUnlock()
	return st, ok
}

// Reset removes one VM's state, or all VM states if vmID is empty.
func (t *TrustTracker) Reset(vmID string) {
	t.mu.Lock()
	if vmID == "" {
		clear(t.states)
		t.head = nil
		t.tail = nil
	} else if ent, ok := t.states[vmID]; ok {
		t.unlink(ent)
		delete(t.states, vmID)
	}
	t.mu.Unlock()
}

// EvictStale removes entries whose LastUpdatedNS is older than nowNS - maxAgeNS, returning the evicted count.
func (t *TrustTracker) EvictStale(maxAgeNS int64, nowNS int64) int {
	if maxAgeNS <= 0 {
		return 0
	}
	cutoff := nowNS - maxAgeNS
	t.mu.Lock()
	evicted := 0
	for ent := t.tail; ent != nil; {
		prev := ent.prev
		if ent.state.LastUpdatedNS < cutoff {
			t.unlink(ent)
			delete(t.states, ent.state.VMID)
			evicted++
		} else {
			// Walk from LRU tail; entries may not be strictly monotonic if caller supplies out-of-order nowNS,
			// so continue checking or stop only when timestamps are monotonic. Continuing is safe and O(evicted) in normal use.
		}
		ent = prev
	}
	t.mu.Unlock()
	return evicted
}

// SnapshotAll returns a copy of all active VM trust states.
func (t *TrustTracker) SnapshotAll() map[string]TrustState {
	t.mu.RLock()
	out := make(map[string]TrustState, len(t.states))
	for k, ent := range t.states {
		out[k] = ent.state
	}
	t.mu.RUnlock()
	return out
}

func (t *TrustTracker) moveToFront(ent *trustEntry) {
	if t.head == ent {
		return
	}
	t.unlink(ent)
	t.pushFront(ent)
}

func (t *TrustTracker) pushFront(ent *trustEntry) {
	ent.prev = nil
	ent.next = t.head
	if t.head != nil {
		t.head.prev = ent
	}
	t.head = ent
	if t.tail == nil {
		t.tail = ent
	}
}

func (t *TrustTracker) unlink(ent *trustEntry) {
	if ent.prev != nil {
		ent.prev.next = ent.next
	} else if t.head == ent {
		t.head = ent.next
	}
	if ent.next != nil {
		ent.next.prev = ent.prev
	} else if t.tail == ent {
		t.tail = ent.prev
	}
	ent.prev = nil
	ent.next = nil
}

func isSevereLeakyBucketOverflow(in *HeuristicInput, eval *HeuristicEval, severeCount uint32) bool {
	if in.LeakyBucketOverflows >= severeCount {
		return true
	}
	lb := &eval.Results[RuleLeakyBucket]
	if lb.Fired && lb.Margin <= -0.5 {
		return true
	}
	return false
}

func deriveBarredMask(band EnforcementBand, suggested uint16, safetyFuse bool) uint16 {
	var mask uint16
	if safetyFuse {
		mask |= BarredDstIPFlood
	}
	if band == FullEgress {
		return mask
	}
	switch band {
	case ThrottleWebOnly:
		mask |= BarredNon80443Ports | BarredDirectRawIP
	case CuratedAllowlist, CutAndEscalate:
		mask |= BarredNonAllowlistEgress | BarredNon80443Ports | BarredDirectRawIP
	}
	mask |= suggested
	return mask
}

// UpdateFromInput scores in, updates vmID's EMA trust state, and writes the result into out
// with zero heap allocations for existing VMs.
func (t *TrustTracker) UpdateFromInput(
	vmID string,
	nowNS int64,
	in *HeuristicInput,
	tenant *TenantContext,
	out *TrustUpdate,
) {
	t.mu.Lock()
	t.scorer.Score(in, &t.scratchScore)
	sT := clamp01(t.scratchScore.St)

	ent, exists := t.states[vmID]
	var t0, tPrev float64
	var prevBand EnforcementBand
	var windowsSeen uint64
	if !exists {
		t0 = PriorFromTenant(tenant)
		tPrev = t0
		prevBand = BandFromTrust(t0)
	} else {
		t0 = ent.state.TrustPriorT0
		tPrev = ent.state.TrustEMATt
		prevBand = ent.state.Band
		windowsSeen = ent.state.WindowsSeen
	}

	alpha := t.alphaUp
	if sT < tPrev {
		alpha = t.alphaDown
	}
	tT := clamp01(alpha*tPrev + (1.0-alpha)*sT)
	safetyFuse := isSevereLeakyBucketOverflow(in, &t.scratchScore.HeuristicEval, t.severeOverflowCount)
	if safetyFuse && tT > 0.40 {
		tT = 0.40
	}
	band := BandFromTrust(tT)
	barredMask := deriveBarredMask(band, t.scratchScore.HeuristicEval.SuggestedBarred, safetyFuse)
	tier2 := band == CutAndEscalate

	newState := TrustState{
		VMID:              vmID,
		TrustPriorT0:      t0,
		TrustEMATt:        tT,
		LastInstantSt:     sT,
		Band:              band,
		WindowsSeen:       windowsSeen + 1,
		SafetyFuseTripped: safetyFuse,
		LastUpdatedNS:     nowNS,
	}

	if exists {
		ent.state = newState
		t.moveToFront(ent)
	} else {
		if len(t.states) >= t.maxVMs && t.tail != nil {
			victim := t.tail
			t.unlink(victim)
			delete(t.states, victim.state.VMID)
			// Reuse evicted node to avoid allocation on steady churn.
			victim.state = newState
			t.pushFront(victim)
			t.states[vmID] = victim
		} else {
			node := &trustEntry{state: newState}
			t.pushFront(node)
			t.states[vmID] = node
		}
	}

	out.VMID = vmID
	out.TrustPriorT0 = t0
	out.TrustInstantSt = sT
	out.TrustEMATt = tT
	out.PrevBand = prevBand
	out.Band = band
	out.BandChanged = !exists || band != prevBand
	out.FirstObservation = !exists
	out.SafetyFuseTripped = safetyFuse
	out.Tier2Escalated = tier2
	out.PAbuse = t.scratchScore.PAbuse
	out.MLPAbuse = t.scratchScore.MLPAbuse
	out.HeuristicRisk = t.scratchScore.HeuristicEval.HeuristicRiskScore
	out.MinHeuristicMargin = t.scratchScore.HeuristicEval.MinMargin
	out.TriggeredMask = t.scratchScore.HeuristicEval.TriggeredMask
	out.BarredMask = barredMask
	t.mu.Unlock()
}

// UpdateFromSketch projects sketch + host + asn into features, scores, and updates EMA trust state.
func (t *TrustTracker) UpdateFromSketch(
	vmID string,
	nowNS int64,
	sketch *VMSketch,
	host *HostCgroupStats,
	asn *ASNStats,
	tenant *TenantContext,
	out *TrustUpdate,
) {
	var hIn HeuristicInput
	var feat [Tier1NumFeatures]float64
	ProjectFeatures(sketch, host, asn, &feat, &hIn)
	t.UpdateFromInput(vmID, nowNS, &hIn, tenant, out)
}
