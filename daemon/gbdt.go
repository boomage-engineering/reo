package daemon

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
)

const (
	// MaxModelJSONBytes caps LightGBM dump_model() JSON size (16 MiB) against OOM.
	MaxModelJSONBytes = 16 * 1024 * 1024
	// MaxTreeDepth caps tree recursion depth during compilation against malformed JSON DoS.
	MaxTreeDepth = 32
)

// NumHeuristics is the number of canonical Tier 1 baseline and intent heuristic rules.
const NumHeuristics = 9

// Bitmask flags for barred enforcement patterns matching schemas/telemetry_window.schema.json.
const (
	BarredDstIPFlood uint16 = 1 << iota
	BarredNon80443Ports
	BarredDirectRawIP
	BarredNonAllowlistEgress
	BarredStratumCadence
	BarredHighFanoutScan
	BarredUDPAmplification
	BarredProxyRelay
)

var barredPatternNames = [8]string{
	"dst_ip_flood",
	"non_80_443_ports",
	"direct_raw_ip",
	"non_allowlist_egress",
	"stratum_cadence",
	"high_fanout_scan",
	"udp_amplification",
	"proxy_relay",
}

// DecodeBarredPatterns converts a BarredMask bitmask into canonical schema pattern strings.
func DecodeBarredPatterns(mask uint16) []string {
	if mask == 0 {
		return nil
	}
	out := make([]string, 0, 8)
	for i := 0; i < len(barredPatternNames); i++ {
		if mask&(1<<uint(i)) != 0 {
			out = append(out, barredPatternNames[i])
		}
	}
	return out
}

// Rule indices into HeuristicBank and TriggeredMask bitmask.
const (
	RuleLeakyBucket = iota
	RuleFreeConnCap
	RuleFreeCPUCapNetRatio
	RuleRawIPLowRepASN
	RulePortScan
	RuleSYNFlood
	RuleStratumCadence
	RuleProxyFanout
	RuleDNSTunneling
)

var ruleIDs = [NumHeuristics]string{
	"H_DST_IP_LEAKY_BUCKET",
	"H_FREE_CONN_CAP",
	"H_FREE_CPU_CAP_NET_RATIO",
	"H_RAW_IP_LOW_REP_ASN",
	"H_PORT_SCAN",
	"H_SYN_FLOOD",
	"H_STRATUM_CADENCE",
	"H_PROXY_FANOUT",
	"H_DNS_TUNNELING",
}

// DecodeTriggeredRules converts a TriggeredMask bitmask into canonical rule IDs.
func DecodeTriggeredRules(mask uint16) []string {
	if mask == 0 {
		return nil
	}
	out := make([]string, 0, NumHeuristics)
	for i := 0; i < NumHeuristics; i++ {
		if mask&(1<<uint(i)) != 0 {
			out = append(out, ruleIDs[i])
		}
	}
	return out
}

// Sigmoid maps raw log-odds margin to [0, 1] probability, matching `reo/engine/scorer.py`.
func Sigmoid(x float64) float64 {
	if x >= 40.0 {
		return 1.0
	}
	if x <= -40.0 {
		return 0.0
	}
	return 1.0 / (1.0 + math.Exp(-x))
}

const (
	missingNone uint8 = iota
	missingZero
	missingNaN
)

// flatNode is a cache-friendly tree node.
type flatNode struct {
	threshold   float64
	leafValue   float64
	splitFeat   int32
	leftChild   int32
	rightChild  int32
	defaultLeft bool
	lessThan    bool
	missingType uint8
}

// GBDTModel is a compiled, flat-array LightGBM binary tree ensemble evaluator.
// Evaluation is completely zero-allocation and lock-free.
type GBDTModel struct {
	nodes         []flatNode
	treeRoots     []int32
	numFeatures   int
	averageOutput bool
	sigmoidScale  float64
}

type lgbDumpJSON struct {
	Objective     string        `json:"objective"`
	AverageOutput bool          `json:"average_output"`
	MaxFeatureIdx int           `json:"max_feature_idx"`
	TreeInfo      []lgbTreeInfo `json:"tree_info"`
}

type lgbTreeInfo struct {
	TreeIndex     int          `json:"tree_index"`
	TreeStructure *lgbTreeNode `json:"tree_structure"`
}

type lgbTreeNode struct {
	SplitFeature *int         `json:"split_feature"`
	Threshold    *float64     `json:"threshold"`
	DecisionType string       `json:"decision_type"`
	DefaultLeft  *bool        `json:"default_left"`
	MissingType  string       `json:"missing_type"`
	LeftChild    *lgbTreeNode `json:"left_child"`
	RightChild   *lgbTreeNode `json:"right_child"`
	LeafValue    *float64     `json:"leaf_value"`
}

// LoadGBDTFromFile loads and compiles a LightGBM `dump_model()` JSON file (capped at MaxModelJSONBytes).
func LoadGBDTFromFile(path string) (*GBDTModel, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("daemon: open gbdt model: %w", err)
	}
	defer f.Close()

	data, err := io.ReadAll(io.LimitReader(f, MaxModelJSONBytes+1))
	if err != nil {
		return nil, fmt.Errorf("daemon: read gbdt model: %w", err)
	}
	if len(data) > MaxModelJSONBytes {
		return nil, fmt.Errorf("daemon: gbdt model exceeds %d byte limit", MaxModelJSONBytes)
	}
	return LoadGBDTFromJSON(data)
}

// LoadGBDTFromJSON parses a LightGBM `dump_model()` JSON payload and compiles all trees
// into a flat contiguous node array for zero-allocation microsecond inference.
func LoadGBDTFromJSON(data []byte) (*GBDTModel, error) {
	if len(data) > MaxModelJSONBytes {
		return nil, fmt.Errorf("daemon: gbdt json exceeds %d byte limit", MaxModelJSONBytes)
	}
	var dump lgbDumpJSON
	if err := json.Unmarshal(data, &dump); err != nil {
		return nil, fmt.Errorf("daemon: parse gbdt json: %w", err)
	}
	sigmoidScale := 1.0
	if dump.Objective != "" {
		fields := strings.Fields(dump.Objective)
		if len(fields) == 0 || fields[0] != "binary" {
			return nil, fmt.Errorf("daemon: unsupported LightGBM objective %q (expected binary)", dump.Objective)
		}
		for _, tok := range fields[1:] {
			if strings.HasPrefix(tok, "sigmoid:") {
				sStr := strings.TrimPrefix(tok, "sigmoid:")
				parsed, err := strconv.ParseFloat(sStr, 64)
				if err != nil || math.IsNaN(parsed) || math.IsInf(parsed, 0) || parsed <= 0 {
					return nil, fmt.Errorf("daemon: invalid LightGBM sigmoid scale %q", tok)
				}
				sigmoidScale = parsed
			}
		}
	}
	if len(dump.TreeInfo) == 0 {
		return nil, errors.New("daemon: gbdt json contains zero trees")
	}

	m := &GBDTModel{
		nodes:         make([]flatNode, 0, len(dump.TreeInfo)*31),
		treeRoots:     make([]int32, 0, len(dump.TreeInfo)),
		numFeatures:   Tier1NumFeatures,
		averageOutput: dump.AverageOutput,
		sigmoidScale:  sigmoidScale,
	}

	for i, ti := range dump.TreeInfo {
		if ti.TreeStructure == nil {
			return nil, fmt.Errorf("daemon: tree %d has nil tree_structure", i)
		}
		rootIdx, err := m.compileNode(ti.TreeStructure, 0)
		if err != nil {
			return nil, fmt.Errorf("daemon: compile tree %d: %w", i, err)
		}
		m.treeRoots = append(m.treeRoots, rootIdx)
	}
	return m, nil
}

func (m *GBDTModel) compileNode(n *lgbTreeNode, depth int) (int32, error) {
	if depth > MaxTreeDepth {
		return -1, fmt.Errorf("tree depth %d exceeds max %d", depth, MaxTreeDepth)
	}
	if n.LeafValue != nil {
		idx := int32(len(m.nodes))
		m.nodes = append(m.nodes, flatNode{
			leafValue:  *n.LeafValue,
			splitFeat:  -1,
			leftChild:  -1,
			rightChild: -1,
		})
		return idx, nil
	}

	if n.SplitFeature == nil || n.Threshold == nil {
		return -1, errors.New("internal node missing split_feature or threshold")
	}
	feat := *n.SplitFeature
	if feat < 0 || feat >= m.numFeatures {
		return -1, fmt.Errorf("split_feature %d out of range [0, %d)", feat, m.numFeatures)
	}
	if n.LeftChild == nil || n.RightChild == nil {
		return -1, errors.New("internal node missing left_child or right_child")
	}

	var lessThan bool
	switch n.DecisionType {
	case "", "<=":
		lessThan = false
	case "<":
		lessThan = true
	default:
		return -1, fmt.Errorf("unsupported decision_type %q", n.DecisionType)
	}

	defaultLeft := true
	if n.DefaultLeft != nil {
		defaultLeft = *n.DefaultLeft
	}

	var mType uint8
	switch n.MissingType {
	case "", "None":
		mType = missingNone
	case "Zero":
		mType = missingZero
	case "NaN":
		mType = missingNaN
	default:
		return -1, fmt.Errorf("unsupported missing_type %q", n.MissingType)
	}

	// Pre-reserve slot so parent precedes children in memory layout.
	idx := int32(len(m.nodes))
	m.nodes = append(m.nodes, flatNode{})

	leftIdx, err := m.compileNode(n.LeftChild, depth+1)
	if err != nil {
		return -1, err
	}
	rightIdx, err := m.compileNode(n.RightChild, depth+1)
	if err != nil {
		return -1, err
	}

	m.nodes[idx] = flatNode{
		threshold:   *n.Threshold,
		splitFeat:   int32(feat),
		leftChild:   leftIdx,
		rightChild:  rightIdx,
		defaultLeft: defaultLeft,
		lessThan:    lessThan,
		missingType: mType,
	}
	return idx, nil
}

// NumTrees returns the number of compiled trees in the GBDT ensemble.
func (m *GBDTModel) NumTrees() int {
	if m == nil {
		return 0
	}
	return len(m.treeRoots)
}

// PredictRaw evaluates the raw summed tree margin on the 22-element feature vector with zero allocations.
func (m *GBDTModel) PredictRaw(features *[Tier1NumFeatures]float64) float64 {
	var raw float64
	nodes := m.nodes
	for _, rootIdx := range m.treeRoots {
		idx := rootIdx
		for {
			n := &nodes[idx]
			if n.splitFeat < 0 {
				raw += n.leafValue
				break
			}
			val := features[n.splitFeat]
			switch n.missingType {
			case missingNone:
				if math.IsNaN(val) {
					val = 0.0
				}
				if (!n.lessThan && val <= n.threshold) || (n.lessThan && val < n.threshold) {
					idx = n.leftChild
				} else {
					idx = n.rightChild
				}
			case missingZero:
				if math.IsNaN(val) || val == 0.0 {
					if n.defaultLeft {
						idx = n.leftChild
					} else {
						idx = n.rightChild
					}
				} else if (!n.lessThan && val <= n.threshold) || (n.lessThan && val < n.threshold) {
					idx = n.leftChild
				} else {
					idx = n.rightChild
				}
			default: // missingNaN
				if math.IsNaN(val) {
					if n.defaultLeft {
						idx = n.leftChild
					} else {
						idx = n.rightChild
					}
				} else if (!n.lessThan && val <= n.threshold) || (n.lessThan && val < n.threshold) {
					idx = n.leftChild
				} else {
					idx = n.rightChild
				}
			}
		}
	}
	if m.averageOutput && len(m.treeRoots) > 0 {
		raw /= float64(len(m.treeRoots))
	}
	return raw
}

// PredictProb evaluates the binary sigmoid probability P(abuse) in [0, 1] with zero allocations.
func (m *GBDTModel) PredictProb(features *[Tier1NumFeatures]float64) float64 {
	return Sigmoid(m.sigmoidScale * m.PredictRaw(features))
}

// PredictProbSlice evaluates the model on a 22-element slice with bounds validation.
func (m *GBDTModel) PredictProbSlice(features []float64) (float64, error) {
	if len(features) != Tier1NumFeatures {
		return 0, fmt.Errorf("daemon: expected %d features, got %d", Tier1NumFeatures, len(features))
	}
	var arr [Tier1NumFeatures]float64
	copy(arr[:], features)
	return m.PredictProb(&arr), nil
}

// HeuristicRule defines one configurable Tier 1 behavioral or baseline rule.
type HeuristicRule struct {
	Index         int
	RuleID        string
	Threshold     float64
	Severity      float64
	ScaleFloor    float64
	BarredFlag    uint16
	SevereCutoff  float64
}

// HeuristicResult holds the zero-allocation evaluation output of a single heuristic rule.
type HeuristicResult struct {
	Fired       bool
	Margin      float64
	SignalValue float64
}

// HeuristicEval holds the aggregated zero-allocation evaluation across all 9 rules.
type HeuristicEval struct {
	Results            [NumHeuristics]HeuristicResult
	TriggeredMask      uint16
	SuggestedBarred    uint16
	MinMargin          float64
	HeuristicRiskScore float64
}

// HeuristicBank evaluates the 9 canonical Tier 1 rules with zero heap allocations.
type HeuristicBank struct {
	Rules [NumHeuristics]HeuristicRule
}

// NewDefaultHeuristicBank constructs the 9 canonical Tier 1 rules matching `reo/engine/heuristics.py`.
func NewDefaultHeuristicBank() HeuristicBank {
	return HeuristicBank{
		Rules: [NumHeuristics]HeuristicRule{
			{
				Index:        RuleLeakyBucket,
				RuleID:       "H_DST_IP_LEAKY_BUCKET",
				Threshold:    1.0,
				Severity:     0.95,
				ScaleFloor:   1.0,
				BarredFlag:   BarredDstIPFlood,
				SevereCutoff: -0.5,
			},
			{
				Index:        RuleFreeConnCap,
				RuleID:       "H_FREE_CONN_CAP",
				Threshold:    256.0,
				Severity:     0.75,
				ScaleFloor:   1.0,
				BarredFlag:   BarredHighFanoutScan,
				SevereCutoff: -0.5,
			},
			{
				Index:        RuleFreeCPUCapNetRatio,
				RuleID:       "H_FREE_CPU_CAP_NET_RATIO",
				Threshold:    0.65,
				Severity:     0.80,
				ScaleFloor:   0.25,
				BarredFlag:   BarredNonAllowlistEgress,
				SevereCutoff: -0.5,
			},
			{
				Index:        RuleRawIPLowRepASN,
				RuleID:       "H_RAW_IP_LOW_REP_ASN",
				Threshold:    0.60,
				Severity:     0.85,
				ScaleFloor:   0.25,
				BarredFlag:   BarredDirectRawIP,
				SevereCutoff: -0.5,
			},
			{
				Index:        RulePortScan,
				RuleID:       "H_PORT_SCAN",
				Threshold:    0.60,
				Severity:     0.85,
				ScaleFloor:   0.25,
				BarredFlag:   BarredHighFanoutScan,
				SevereCutoff: -0.5,
			},
			{
				Index:        RuleSYNFlood,
				RuleID:       "H_SYN_FLOOD",
				Threshold:    0.70,
				Severity:     0.90,
				ScaleFloor:   0.25,
				BarredFlag:   BarredDstIPFlood,
				SevereCutoff: -0.5,
			},
			{
				Index:        RuleStratumCadence,
				RuleID:       "H_STRATUM_CADENCE",
				Threshold:    0.65,
				Severity:     0.90,
				ScaleFloor:   0.25,
				BarredFlag:   BarredStratumCadence,
				SevereCutoff: -0.5,
			},
			{
				Index:        RuleProxyFanout,
				RuleID:       "H_PROXY_FANOUT",
				Threshold:    0.65,
				Severity:     0.80,
				ScaleFloor:   0.25,
				BarredFlag:   BarredProxyRelay,
				SevereCutoff: -0.5,
			},
			{
				Index:        RuleDNSTunneling,
				RuleID:       "H_DNS_TUNNELING",
				Threshold:    0.60,
				Severity:     0.80,
				ScaleFloor:   0.25,
				BarredFlag:   BarredNonAllowlistEgress,
				SevereCutoff: -0.5,
			},
		},
	}
}

func computeRuleSignal(idx int, in *HeuristicInput, threshold float64) float64 {
	f := &in.Features
	switch idx {
	case RuleLeakyBucket:
		if in.LeakyBucketOverflows == 0 {
			return in.MaxDstIPBucketLevel
		}
		floorBase := threshold
		if floorBase < 1.0 {
			floorBase = 1.0
		}
		overflowFloor := floorBase * (1.0 + 0.2*float64(in.LeakyBucketOverflows))
		if in.MaxDstIPBucketLevel > overflowFloor {
			return in.MaxDstIPBucketLevel
		}
		return overflowFloor

	case RuleFreeConnCap:
		return in.ActiveTCPUDPConns

	case RuleFreeCPUCapNetRatio:
		cpuUtil := f[19]
		interactiveIO := f[21]
		iatCV := f[1]
		nonInteractive := 1.0 - 0.75*clipRange(interactiveIO/0.5, 0.0, 1.0)
		activeEgress := clipRange(in.EgressPkts/20.0, 0.0, 1.0)
		steadiness := clipRange(1.0-iatCV/1.8, 0.2, 1.0)
		return cpuUtil * nonInteractive * (0.4 + 0.6*activeEgress*steadiness)

	case RuleRawIPLowRepASN:
		rawIP := f[16]
		trusted := f[17]
		badRep := f[18]
		var untrustedGate float64
		if rawIP > 0.1 || badRep > 0.05 {
			untrustedGate = 1.0
		}
		return 0.50*rawIP + 0.30*badRep + 0.20*(1.0-trusted)*untrustedGate

	case RulePortScan:
		pairs := f[5]
		failed := f[8]
		pairNorm := clipRange(pairs/120.0, 0.0, 1.5)
		failureRate := failed
		rstComposite := 0.7*in.RSTRatio + 0.3*in.ICMPUnreachRatio
		if rstComposite > failureRate {
			failureRate = rstComposite
		}
		if in.ICMPUnreachRatio > failureRate {
			failureRate = in.ICMPUnreachRatio
		}
		return 0.55*pairNorm + 0.45*failureRate

	case RuleSYNFlood:
		synAck := f[7]
		synNorm := clipRange(synAck/10.0, 0.0, 1.5)
		flowNorm := clipRange(in.NewFlowsPerSec/100.0, 0.0, 1.5)
		flowGate := clipRange(in.NewFlowsPerSec/5.0, 0.0, 1.0)
		return flowGate * (0.55*synNorm + 0.45*flowNorm)

	case RuleStratumCadence:
		iatCV := f[1]
		smallPkt := f[2]
		periodicity := f[4]
		interactiveIO := f[21]
		lowCV := clipRange(1.0-iatCV/1.0, 0.0, 1.0)
		lowInteractive := clipRange(1.0-interactiveIO/0.4, 0.0, 1.0)
		cadence := 0.35*periodicity + 0.25*smallPkt + 0.20*lowCV + 0.20*lowInteractive
		if in.KnownMiningPoolHits > 0 {
			cadence += 0.40
		}
		if cadence > 1.5 {
			return 1.5
		}
		return cadence

	case RuleProxyFanout:
		ratio := f[3]
		cpuUtil := f[19]
		diff := (ratio - 1.0) / 0.35
		symmetry := math.Exp(-(diff * diff))
		asnFanout := clipRange(in.UniqueDstASNs/25.0, 0.0, 1.3)
		asnGate := asnFanout
		if asnGate > 1.0 {
			asnGate = 1.0
		}
		lowCPU := clipRange(1.0-cpuUtil/0.6, 0.0, 1.0)
		trafficGate := clipRange(in.EgressPkts/20.0, 0.0, 1.0)
		return trafficGate * (0.45*symmetry*asnGate + 0.35*asnFanout + 0.20*lowCPU*asnGate)

	case RuleDNSTunneling:
		nxRatio := f[14]
		entropyCnt := f[15]
		entropyNorm := clipRange(entropyCnt/10.0, 0.0, 1.5)
		rateNorm := clipRange(in.DNSQueryRate/20.0, 0.0, 1.3)
		entCap := entropyNorm
		if entCap > 1.0 {
			entCap = 1.0
		}
		gatePeak := entCap
		if nxRatio > gatePeak {
			gatePeak = nxRatio
		}
		anomalyGate := 0.3 + 0.7*gatePeak
		return 0.45*entropyNorm + 0.25*nxRatio + 0.30*rateNorm*anomalyGate

	default:
		return 0.0
	}
}

// Evaluate computes margins and aggregated heuristic risk into out with zero heap allocations.
func (b *HeuristicBank) Evaluate(in *HeuristicInput, out *HeuristicEval) {
	out.TriggeredMask = 0
	out.SuggestedBarred = 0
	out.MinMargin = math.Inf(1)

	var triggeredCount int
	var maxTriggeredRisk float64
	var triggeredSum float64
	var maxNearRisk float64

	for i := 0; i < NumHeuristics; i++ {
		r := &b.Rules[i]
		sig := computeRuleSignal(r.Index, in, r.Threshold)
		denom := math.Abs(r.Threshold)
		if r.ScaleFloor > denom {
			denom = r.ScaleFloor
		}
		margin := (r.Threshold - sig) / denom
		fired := margin <= 0.0

		out.Results[i] = HeuristicResult{
			Fired:       fired,
			Margin:      margin,
			SignalValue: sig,
		}
		if margin < out.MinMargin {
			out.MinMargin = margin
		}

		if fired {
			triggeredCount++
			out.TriggeredMask |= 1 << uint(i)
			out.SuggestedBarred |= r.BarredFlag
			excess := clipRange(-margin, 0.0, 1.0)
			ruleRisk := clamp01(r.Severity * (0.75 + 0.25*excess))
			if ruleRisk > maxTriggeredRisk {
				maxTriggeredRisk = ruleRisk
			}
			triggeredSum += ruleRisk
		} else {
			proximity := clipRange(1.0-margin/0.35, 0.0, 1.0)
			nearRisk := 0.38 * r.Severity * (proximity * math.Sqrt(proximity))
			if nearRisk > maxNearRisk {
				maxNearRisk = nearRisk
			}
		}
	}

	if triggeredCount > 0 {
		extra := triggeredSum - maxTriggeredRisk
		if extra < 0.0 {
			extra = 0.0
		}
		out.HeuristicRiskScore = clamp01(maxTriggeredRisk + 0.12*extra)
	} else {
		out.HeuristicRiskScore = clipRange(maxNearRisk, 0.0, 0.45)
	}
	if math.IsInf(out.MinMargin, 1) {
		out.MinMargin = 1.0
	}
}

// ScorerMode selects the Tier 1 scoring strategy.
type ScorerMode uint8

const (
	ModeHeuristicOnly ScorerMode = iota
	ModeGBDT
)

// ScoringResult holds the zero-allocation output of Tier1Scorer.Score.
type ScoringResult struct {
	PAbuse        float64
	St            float64
	MLPAbuse      float64
	HeuristicEval HeuristicEval
	Mode          ScorerMode
}

// Tier1Scorer combines the 9-rule HeuristicBank with an optional compiled LightGBM GBDTModel.
type Tier1Scorer struct {
	Mode       ScorerMode
	Bank       HeuristicBank
	GBDT       *GBDTModel
	GBDTWeight float64
}

// NewTier1Scorer builds a Tier1Scorer with default heuristic bank and 0.70 GBDT blend weight.
// If gbdt is nil, Mode defaults to ModeHeuristicOnly; otherwise ModeGBDT.
func NewTier1Scorer(gbdt *GBDTModel) *Tier1Scorer {
	mode := ModeHeuristicOnly
	if gbdt != nil {
		mode = ModeGBDT
	}
	return &Tier1Scorer{
		Mode:       mode,
		Bank:       NewDefaultHeuristicBank(),
		GBDT:       gbdt,
		GBDTWeight: 0.70,
	}
}

// Score evaluates heuristics + optional GBDT + safety-fuse risk blend into out with zero allocations.
func (s *Tier1Scorer) Score(in *HeuristicInput, out *ScoringResult) {
	s.Bank.Evaluate(in, &out.HeuristicEval)
	hRisk := out.HeuristicEval.HeuristicRiskScore

	var mlP float64
	activeMode := s.Mode
	if activeMode == ModeGBDT && s.GBDT != nil {
		mlP = s.GBDT.PredictProb(&in.Features)
	} else {
		activeMode = ModeHeuristicOnly
	}

	var pAbuse float64
	if activeMode == ModeGBDT {
		blended := s.GBDTWeight*mlP + (1.0-s.GBDTWeight)*hRisk
		if hRisk >= 0.80 {
			if safety := 0.85 * hRisk; safety > blended {
				blended = safety
			}
		}
		pAbuse = clamp01(blended)
	} else {
		pAbuse = clamp01(hRisk)
	}

	out.PAbuse = pAbuse
	out.St = clamp01(1.0 - pAbuse)
	out.MLPAbuse = mlP
	out.Mode = activeMode
}
