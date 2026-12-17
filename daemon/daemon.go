package daemon

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"
)

const (
	// MinPollInterval is the lower bound of the 5-15s Tier 1 polling cadence.
	MinPollInterval = 5 * time.Second
	// MaxPollInterval is the upper bound of the 5-15s Tier 1 polling cadence.
	MaxPollInterval = 15 * time.Second
	// DefaultPollInterval is the canonical 10s Tier 1 polling cadence.
	DefaultPollInterval = 10 * time.Second
)

// VMSketchSample represents one polled VM sketch record from Tier 0 eBPF maps + sidecar stats.
type VMSketchSample struct {
	VMID      string
	RawSketch [VMSketchSize]byte
	Host      HostCgroupStats
	ASN       ASNStats
	Tenant    *TenantContext
}

// SketchSource abstracts reading per-VM Tier 0 eBPF `vm_sketch_map` snapshots.
type SketchSource interface {
	PollSketches(ctx context.Context) ([]VMSketchSample, error)
}

// PolicyAction is the materialized 4-band graduated enforcement policy pushed to Tier 0.
type PolicyAction struct {
	VMID              string
	PrevBand          EnforcementBand
	Band              EnforcementBand
	BandChanged       bool
	SafetyFuseTripped bool
	MaxTCPUDPConns    uint32
	BucketThreshold   uint32
	BucketDecayPerSec uint32
	ThrottleBPSLimit  uint64 // bytes/sec limit enforced by BPF in Bands 1 & 2
	DNSProxyIP        uint32 // network byte order (__be32)
	BarredMask        uint16
	UpdatedAtNS       int64
}

// ToABI converts PolicyAction into the 32-byte C `struct vm_policy` layout (`bpf/reo_common.h`).
func (p PolicyAction) ToABI() VMPolicyABI {
	return VMPolicyABI{
		Band:              uint32(p.Band),
		MaxTCPUDPConns:    p.MaxTCPUDPConns,
		BucketThreshold:   p.BucketThreshold,
		BucketDecayPerSec: p.BucketDecayPerSec,
		ThrottleBPSLimit:  p.ThrottleBPSLimit,
		DNSProxyIP:        p.DNSProxyIP,
	}
}

// BuildPolicyAction translates a TrustUpdate into concrete Tier 0 policy parameters.
// Note: ThrottleBPSLimit is in bits/sec matching `bpf/reo_sketch_math.h` (`egress_bytes_ewma >> 5`).
func BuildPolicyAction(upd *TrustUpdate, nowNS int64) PolicyAction {
	var maxConns uint32
	var throttleBPS uint64
	switch upd.Band {
	case FullEgress:
		maxConns = 512
		throttleBPS = 0
	case ThrottleWebOnly:
		maxConns = 128
		throttleBPS = 2_000_000 // 2 Mbps
	case CuratedAllowlist:
		maxConns = 64
		throttleBPS = 1_000_000 // 1 Mbps
	default: // CutAndEscalate
		maxConns = 0
		throttleBPS = 0
	}

	bucketThreshold := uint32(DefaultBucketThreshold)
	bucketDecay := uint32(64)
	if upd.SafetyFuseTripped {
		// Tighten per-(VM, DstIP) leaky bucket when safety fuse has tripped.
		bucketThreshold = 64
		bucketDecay = 32
	}

	return PolicyAction{
		VMID:              upd.VMID,
		PrevBand:          upd.PrevBand,
		Band:              upd.Band,
		BandChanged:       upd.BandChanged,
		SafetyFuseTripped: upd.SafetyFuseTripped,
		MaxTCPUDPConns:    maxConns,
		BucketThreshold:   bucketThreshold,
		BucketDecayPerSec: bucketDecay,
		ThrottleBPSLimit:  throttleBPS,
		BarredMask:        upd.BarredMask,
		UpdatedAtNS:       nowNS,
	}
}

// PolicyWriter abstracts applying graduated 4-band policies to eBPF / nftables.
type PolicyWriter interface {
	ApplyPolicy(ctx context.Context, action PolicyAction) error
}

// Tier2Escalation is emitted to Tier 2 deep inspection when T_t <= 0.2.
type Tier2Escalation struct {
	VMID               string
	TrustEMATt         float64
	TrustInstantSt     float64
	PAbuse             float64
	MLPAbuse           float64
	HeuristicRisk      float64
	MinHeuristicMargin float64
	SafetyFuseTripped  bool
	TriggeredRules     []string
	BarredPatterns     []string
	Features           [Tier1NumFeatures]float64
	TimestampNS        int64
}

// Tier2Sink abstracts the asynchronous Tier 2 escalation queue (only invoked for T_t <= 0.2).
type Tier2Sink interface {
	Escalate(ctx context.Context, event Tier2Escalation) error
}

// DaemonConfig configures the Tier 1 polling daemon.
type DaemonConfig struct {
	PollInterval    time.Duration
	PolicyApplyAll  bool   // When true, writes policy every poll; when false, writes on band/fuse change or first seen.
	DNSProxyIP      uint32 // Sandbox DNS proxy IPv4 in network byte order (__be32)
	NowFunc         func() time.Time
}

// DefaultDaemonConfig returns production defaults (10 s polling interval).
func DefaultDaemonConfig() DaemonConfig {
	return DaemonConfig{
		PollInterval: DefaultPollInterval,
		NowFunc:      time.Now,
	}
}

// Validate checks that PollInterval is within the 5–15 s architectural envelope.
func (c *DaemonConfig) Validate() error {
	if c.PollInterval == 0 {
		c.PollInterval = DefaultPollInterval
	}
	if c.PollInterval < MinPollInterval || c.PollInterval > MaxPollInterval {
		return fmt.Errorf("daemon: PollInterval %v must be between %v and %v", c.PollInterval, MinPollInterval, MaxPollInterval)
	}
	if c.NowFunc == nil {
		c.NowFunc = time.Now
	}
	return nil
}

// PollSummary summarizes one polling tick across all active VMs.
type PollSummary struct {
	VMsPolled       int
	PoliciesApplied int
	Tier2Escalated  int
	Errors          int
	Duration        time.Duration
}

// Daemon orchestrates the 5–15 s Tier 1 polling loop:
// SketchSource -> VMSketch ABI decode -> 22-feature projection -> Heuristics + GBDT -> EMA Trust -> PolicyWriter / Tier2Sink.
type Daemon struct {
	cfg     DaemonConfig
	source  SketchSource
	writer  PolicyWriter
	tier2   Tier2Sink
	tracker *TrustTracker

	// Reusable scratch buffers to keep the per-VM loop allocation-free.
	scratchSketch VMSketch
	scratchFeat   [Tier1NumFeatures]float64
	scratchInput  HeuristicInput
	scratchUpdate TrustUpdate
	lastFuse      map[string]bool
}

// NewDaemon constructs a Tier 1 Daemon with validated configuration and pluggable dependencies.
func NewDaemon(
	cfg DaemonConfig,
	source SketchSource,
	writer PolicyWriter,
	tier2 Tier2Sink,
	tracker *TrustTracker,
) (*Daemon, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if source == nil {
		return nil, errors.New("daemon: SketchSource must not be nil")
	}
	if writer == nil {
		return nil, errors.New("daemon: PolicyWriter must not be nil")
	}
	if tracker == nil {
		var err error
		tracker, err = NewTrustTracker(nil, 0.70, 3)
		if err != nil {
			return nil, err
		}
	}
	return &Daemon{
		cfg:      cfg,
		source:   source,
		writer:   writer,
		tier2:    tier2,
		tracker:  tracker,
		lastFuse: make(map[string]bool, 64),
	}, nil
}

// Run starts the 5–15 s polling loop until ctx is canceled.
// Performs an immediate initial poll before waiting on the ticker.
func (d *Daemon) Run(ctx context.Context) error {
	if _, err := d.RunOnce(ctx); err != nil && ctx.Err() != nil {
		return ctx.Err()
	}

	ticker := time.NewTicker(d.cfg.PollInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
			if _, err := d.RunOnce(ctx); err != nil && ctx.Err() != nil {
				return ctx.Err()
			}
		}
	}
}

// RunOnce executes a single synchronous polling pass over all sketches returned by SketchSource.
func (d *Daemon) RunOnce(ctx context.Context) (PollSummary, error) {
	start := time.Now()
	var summary PollSummary

	samples, err := d.source.PollSketches(ctx)
	if err != nil {
		summary.Errors++
		summary.Duration = time.Since(start)
		return summary, fmt.Errorf("daemon: poll sketches: %w", err)
	}

	nowNS := d.cfg.NowFunc().UnixNano()
	var errs []error

	for i := range samples {
		if err := ctx.Err(); err != nil {
			summary.Duration = time.Since(start)
			return summary, err
		}
		sample := &samples[i]
		if sample.VMID == "" {
			summary.Errors++
			errs = append(errs, errors.New("daemon: empty vm_id in sample"))
			continue
		}

		if err := DecodeVMSketchInto(sample.RawSketch[:], &d.scratchSketch); err != nil {
			summary.Errors++
			errs = append(errs, fmt.Errorf("vm %s decode: %w", sample.VMID, err))
			continue
		}

		ProjectFeatures(&d.scratchSketch, &sample.Host, &sample.ASN, &d.scratchFeat, &d.scratchInput)
		d.tracker.UpdateFromInput(sample.VMID, nowNS, &d.scratchInput, sample.Tenant, &d.scratchUpdate)
		summary.VMsPolled++

		prevFuse := d.lastFuse[sample.VMID]
		fuseChanged := d.scratchUpdate.SafetyFuseTripped != prevFuse
		if d.scratchUpdate.SafetyFuseTripped {
			d.lastFuse[sample.VMID] = true
		} else if prevFuse {
			delete(d.lastFuse, sample.VMID)
		}

		if d.cfg.PolicyApplyAll || d.scratchUpdate.BandChanged || fuseChanged {
			action := BuildPolicyAction(&d.scratchUpdate, nowNS)
			action.DNSProxyIP = d.cfg.DNSProxyIP
			if err := d.writer.ApplyPolicy(ctx, action); err != nil {
				summary.Errors++
				errs = append(errs, fmt.Errorf("vm %s apply policy: %w", sample.VMID, err))
			} else {
				summary.PoliciesApplied++
			}
		}

		if d.scratchUpdate.Tier2Escalated && d.tier2 != nil {
			esc := Tier2Escalation{
				VMID:               sample.VMID,
				TrustEMATt:         d.scratchUpdate.TrustEMATt,
				TrustInstantSt:     d.scratchUpdate.TrustInstantSt,
				PAbuse:             d.scratchUpdate.PAbuse,
				MLPAbuse:           d.scratchUpdate.MLPAbuse,
				HeuristicRisk:      d.scratchUpdate.HeuristicRisk,
				MinHeuristicMargin: d.scratchUpdate.MinHeuristicMargin,
				SafetyFuseTripped:  d.scratchUpdate.SafetyFuseTripped,
				TriggeredRules:     DecodeTriggeredRules(d.scratchUpdate.TriggeredMask),
				BarredPatterns:     DecodeBarredPatterns(d.scratchUpdate.BarredMask),
				Features:           d.scratchFeat,
				TimestampNS:        nowNS,
			}
			if err := d.tier2.Escalate(ctx, esc); err != nil {
				summary.Errors++
				errs = append(errs, fmt.Errorf("vm %s tier2 escalate: %w", sample.VMID, err))
			} else {
				summary.Tier2Escalated++
			}
		}
	}

	summary.Duration = time.Since(start)
	if len(errs) > 0 {
		return summary, errors.Join(errs...)
	}
	return summary, nil
}

// ---------------------------------------------------------------------------
// Built-in in-memory / mock implementations for tests, simulations, & dry runs
// ---------------------------------------------------------------------------

// MockSketchSource serves preloaded or dynamically updated VMSketchSample batches.
type MockSketchSource struct {
	mu      sync.RWMutex
	samples []VMSketchSample
}

// NewMockSketchSource initializes a MockSketchSource.
func NewMockSketchSource(samples ...VMSketchSample) *MockSketchSource {
	cp := make([]VMSketchSample, len(samples))
	copy(cp, samples)
	return &MockSketchSource{samples: cp}
}

// SetSamples replaces the current batch of VM sketch samples.
func (m *MockSketchSource) SetSamples(samples ...VMSketchSample) {
	m.mu.Lock()
	cp := make([]VMSketchSample, len(samples))
	copy(cp, samples)
	m.samples = cp
	m.mu.Unlock()
}

// PollSketches returns a copy of the configured VM sketch samples.
func (m *MockSketchSource) PollSketches(ctx context.Context) ([]VMSketchSample, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	m.mu.RLock()
	out := make([]VMSketchSample, len(m.samples))
	copy(out, m.samples)
	m.mu.RUnlock()
	return out, nil
}

// InMemoryPolicyWriter records applied policies in memory for verification and testing.
type InMemoryPolicyWriter struct {
	mu      sync.RWMutex
	Latest  map[string]PolicyAction
	History []PolicyAction
}

// NewInMemoryPolicyWriter creates an initialized InMemoryPolicyWriter.
func NewInMemoryPolicyWriter() *InMemoryPolicyWriter {
	return &InMemoryPolicyWriter{
		Latest: make(map[string]PolicyAction, 64),
	}
}

// ApplyPolicy records the policy action in memory.
func (w *InMemoryPolicyWriter) ApplyPolicy(ctx context.Context, action PolicyAction) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	w.mu.Lock()
	w.Latest[action.VMID] = action
	w.History = append(w.History, action)
	w.mu.Unlock()
	return nil
}

// Get returns the latest PolicyAction for vmID, if any.
func (w *InMemoryPolicyWriter) Get(vmID string) (PolicyAction, bool) {
	w.mu.RLock()
	act, ok := w.Latest[vmID]
	w.mu.RUnlock()
	return act, ok
}

// MemoryTier2Sink collects Tier 2 escalation events in memory.
type MemoryTier2Sink struct {
	mu     sync.RWMutex
	Events []Tier2Escalation
}

// NewMemoryTier2Sink creates a MemoryTier2Sink.
func NewMemoryTier2Sink() *MemoryTier2Sink {
	return &MemoryTier2Sink{}
}

// Escalate appends an escalation event.
func (s *MemoryTier2Sink) Escalate(ctx context.Context, event Tier2Escalation) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	s.mu.Lock()
	s.Events = append(s.Events, event)
	s.mu.Unlock()
	return nil
}

// Snapshot returns a copy of all recorded Tier 2 escalation events.
func (s *MemoryTier2Sink) Snapshot() []Tier2Escalation {
	s.mu.RLock()
	out := make([]Tier2Escalation, len(s.Events))
	copy(out, s.Events)
	s.mu.RUnlock()
	return out
}
