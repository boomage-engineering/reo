package daemon

import (
	"fmt"
	"sync"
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
	PlanTier                 string // "anonymous", "free", "pro", "enterprise"
	AccountAgeBucket         string // "lt_1h", "1h_24h", "1d_7d", "7d_30d", "gt_30d"
	PriorCleanWindowsBucket  string // "0", "1_10", "11_100", "gt_100"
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
		if (age != "lt_1h" && age != "1h_24h") || clean == "11_100" || clean == "gt_100" {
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

// TrustTracker maintains per-VM continuous EMA Trust State: T_t = alpha * T_{t-1} + (1 - alpha) * s_t.
type TrustTracker struct {
	mu                  sync.RWMutex
	scorer              *Tier1Scorer
	alpha               float64
	severeOverflowCount uint32
	states              map[string]TrustState
	scratchScore        ScoringResult
}

// NewTrustTracker creates a TrustTracker with default alpha=0.70 and severeOverflowCount=3.
func NewTrustTracker(scorer *Tier1Scorer, alpha float64, severeOverflowCount uint32) (*TrustTracker, error) {
	if alpha < 0.0 || alpha > 1.0 {
		return nil, fmt.Errorf("daemon: alpha must be in [0, 1], got %v", alpha)
	}
	if scorer == nil {
		scorer = NewTier1Scorer(nil)
	}
	if severeOverflowCount == 0 {
		severeOverflowCount = 3
	}
	return &TrustTracker{
		scorer:              scorer,
		alpha:               alpha,
		severeOverflowCount: severeOverflowCount,
		states:              make(map[string]TrustState, 64),
	}, nil
}

// Alpha returns the configured EMA smoothing factor.
func (t *TrustTracker) Alpha() float64 {
	return t.alpha
}

// Scorer returns the underlying Tier1Scorer.
func (t *TrustTracker) Scorer() *Tier1Scorer {
	return t.scorer
}

// GetState returns the current TrustState for vmID, if present.
func (t *TrustTracker) GetState(vmID string) (TrustState, bool) {
	t.mu.RLock()
	st, ok := t.states[vmID]
	t.mu.RUnlock()
	return st, ok
}

// Reset removes one VM's state, or all VM states if vmID is empty.
func (t *TrustTracker) Reset(vmID string) {
	t.mu.Lock()
	if vmID == "" {
		clear(t.states)
	} else {
		delete(t.states, vmID)
	}
	t.mu.Unlock()
}

// SnapshotAll returns a copy of all active VM trust states.
func (t *TrustTracker) SnapshotAll() map[string]TrustState {
	t.mu.RLock()
	out := make(map[string]TrustState, len(t.states))
	for k, v := range t.states {
		out[k] = v
	}
	t.mu.RUnlock()
	return out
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

	state, exists := t.states[vmID]
	var t0, tPrev float64
	var prevBand EnforcementBand
	var windowsSeen uint64
	if !exists {
		t0 = PriorFromTenant(tenant)
		tPrev = t0
		prevBand = BandFromTrust(t0)
	} else {
		t0 = state.TrustPriorT0
		tPrev = state.TrustEMATt
		prevBand = state.Band
		windowsSeen = state.WindowsSeen
	}

	tT := clamp01(t.alpha*tPrev + (1.0-t.alpha)*sT)
	band := BandFromTrust(tT)
	safetyFuse := isSevereLeakyBucketOverflow(in, &t.scratchScore.HeuristicEval, t.severeOverflowCount)
	barredMask := deriveBarredMask(band, t.scratchScore.HeuristicEval.SuggestedBarred, safetyFuse)
	tier2 := band == CutAndEscalate

	t.states[vmID] = TrustState{
		VMID:              vmID,
		TrustPriorT0:      t0,
		TrustEMATt:        tT,
		LastInstantSt:     sT,
		Band:              band,
		WindowsSeen:       windowsSeen + 1,
		SafetyFuseTripped: safetyFuse,
		LastUpdatedNS:     nowNS,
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
