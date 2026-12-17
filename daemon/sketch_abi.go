package daemon

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

const (
	// VMSketchSize is the exact ABI byte size of C `struct vm_sketch` in bpf/reo_common.h.
	VMSketchSize = 152

	// HLLRegBytes is the number of packed bytes for 64 x 4-bit HLL registers.
	HLLRegBytes = 32

	// HLLNumRegs is the number of 4-bit HyperLogLog registers.
	HLLNumRegs = 64

	// EWMAFPShift is the Q8 fixed-point shift (divide by 256) used by Tier 0 EWMA counters.
	EWMAFPShift = 8

	// DefaultBucketThreshold matches REO_DEFAULT_BUCKET_THRESHOLD in bpf/reo_common.h.
	DefaultBucketThreshold = 256

	// VMPolicyABISize is the exact ABI byte size of C `struct vm_policy` in bpf/reo_common.h.
	VMPolicyABISize = 32

	// ReoDropEventSize is the exact ABI byte size of C `struct reo_drop_event` in bpf/reo_common.h.
	ReoDropEventSize = 24

	// Tier1NumFeatures is the exact cardinality of `reo.schema.TIER1_FAST_FEATURES`.
	Tier1NumFeatures = 22

	// DefaultWindowDurationMS is the default 10 s polling interval used when WindowDurationMS == 0.
	DefaultWindowDurationMS = 10_000
)

var (
	errShortVMSketchBuffer = errors.New("daemon: vm_sketch buffer shorter than 152 bytes")
	errShortVMPolicyBuffer = errors.New("daemon: vm_policy buffer shorter than 32 bytes")
)

// Tier1FeatureNames defines the exact 22-element feature vector order matching
// `reo.schema.TIER1_FAST_FEATURES` in reo/schema.py.
var Tier1FeatureNames = [Tier1NumFeatures]string{
	"directional_flow.egress_pkt_len_median",
	"directional_flow.egress_iat_cv",
	"directional_flow.small_pkt_ratio_egress",
	"directional_flow.bytes_out_in_ratio",
	"directional_flow.periodicity_score",
	"fanout_scan.unique_dst_ip_port_pairs",
	"fanout_scan.dst_port_entropy",
	"fanout_scan.syn_ack_ratio",
	"fanout_scan.failed_conn_ratio",
	"fanout_scan.active_tcp_udp_conns",
	"fanout_scan.max_dst_ip_bucket_level",
	"fanout_scan.leaky_bucket_overflows",
	"tls_profile.tls_nonstandard_port_ratio",
	"tls_profile.tls_hdbscan_cluster_state",
	"dns_reputation.dns_nxdomain_ratio",
	"dns_reputation.dns_high_entropy_label_count",
	"dns_reputation.raw_ip_conn_ratio",
	"dns_reputation.trusted_asn_cdn_ratio",
	"dns_reputation.dst_reputation_bad_ratio",
	"host_context.cgroup_cpu_util_mean",
	"host_context.cpu_to_egress_kbps_ratio",
	"host_context.interactive_io_ratio",
}

// TLSClusterState encodes `tls_hdbscan_cluster_state` matching `reo.schema.TLS_CLUSTER_STATE_MAP`.
type TLSClusterState uint8

const (
	TLSClusterNone           TLSClusterState = 0
	TLSClusterKnownBenign    TLSClusterState = 1
	TLSClusterNovelOutlier   TLSClusterState = 2
	TLSClusterKnownMalicious TLSClusterState = 3
)

// VMSketch matches C `struct vm_sketch` in bpf/reo_common.h byte-for-byte (152 bytes, zero implicit padding).
type VMSketch struct {
	EgressBytesEWMA      uint64
	IngressBytesEWMA     uint64
	EgressPktsEWMA       uint64
	IngressPktsEWMA      uint64
	SmallEgressPktsEWMA  uint64
	LastPktNS            uint64
	LastDecayNS          uint64
	IATMeanUSEWMA        uint64
	IATVarUSEWMA         uint64
	LastDropEventNS      uint64
	SynCnt               uint32
	SynAckCnt            uint32
	RstCnt               uint32
	ICMPUnreachCnt       uint32
	RawIPConns           uint32
	DNSPrecededConns     uint32
	LeakyBucketOverflows uint32
	MaxBucketLevel       uint32
	ActiveTCPUDPConns    uint32
	DroppedPkts          uint32
	HLLDstIPPort         [HLLRegBytes]byte
}

// DecodeVMSketch decodes a 152-byte little-endian eBPF `struct vm_sketch` value.
func DecodeVMSketch(raw []byte) (VMSketch, error) {
	var s VMSketch
	if err := DecodeVMSketchInto(raw, &s); err != nil {
		return VMSketch{}, err
	}
	return s, nil
}

// DecodeVMSketchInto decodes a 152-byte little-endian eBPF `struct vm_sketch` into dst with zero allocations.
func DecodeVMSketchInto(raw []byte, dst *VMSketch) error {
	if len(raw) < VMSketchSize {
		return fmt.Errorf("%w: got %d", errShortVMSketchBuffer, len(raw))
	}
	_ = raw[VMSketchSize-1] // BCE hint

	dst.EgressBytesEWMA = binary.LittleEndian.Uint64(raw[0:8])
	dst.IngressBytesEWMA = binary.LittleEndian.Uint64(raw[8:16])
	dst.EgressPktsEWMA = binary.LittleEndian.Uint64(raw[16:24])
	dst.IngressPktsEWMA = binary.LittleEndian.Uint64(raw[24:32])
	dst.SmallEgressPktsEWMA = binary.LittleEndian.Uint64(raw[32:40])
	dst.LastPktNS = binary.LittleEndian.Uint64(raw[40:48])
	dst.LastDecayNS = binary.LittleEndian.Uint64(raw[48:56])
	dst.IATMeanUSEWMA = binary.LittleEndian.Uint64(raw[56:64])
	dst.IATVarUSEWMA = binary.LittleEndian.Uint64(raw[64:72])
	dst.LastDropEventNS = binary.LittleEndian.Uint64(raw[72:80])

	dst.SynCnt = binary.LittleEndian.Uint32(raw[80:84])
	dst.SynAckCnt = binary.LittleEndian.Uint32(raw[84:88])
	dst.RstCnt = binary.LittleEndian.Uint32(raw[88:92])
	dst.ICMPUnreachCnt = binary.LittleEndian.Uint32(raw[92:96])
	dst.RawIPConns = binary.LittleEndian.Uint32(raw[96:100])
	dst.DNSPrecededConns = binary.LittleEndian.Uint32(raw[100:104])
	dst.LeakyBucketOverflows = binary.LittleEndian.Uint32(raw[104:108])
	dst.MaxBucketLevel = binary.LittleEndian.Uint32(raw[108:112])
	dst.ActiveTCPUDPConns = binary.LittleEndian.Uint32(raw[112:116])
	dst.DroppedPkts = binary.LittleEndian.Uint32(raw[116:120])

	copy(dst.HLLDstIPPort[:], raw[120:152])
	return nil
}

// Encode serializes VMSketch into dst (must be at least 152 bytes) in little-endian ABI layout.
func (s *VMSketch) Encode(dst []byte) error {
	if len(dst) < VMSketchSize {
		return fmt.Errorf("%w: got %d", errShortVMSketchBuffer, len(dst))
	}
	_ = dst[VMSketchSize-1]

	binary.LittleEndian.PutUint64(dst[0:8], s.EgressBytesEWMA)
	binary.LittleEndian.PutUint64(dst[8:16], s.IngressBytesEWMA)
	binary.LittleEndian.PutUint64(dst[16:24], s.EgressPktsEWMA)
	binary.LittleEndian.PutUint64(dst[24:32], s.IngressPktsEWMA)
	binary.LittleEndian.PutUint64(dst[32:40], s.SmallEgressPktsEWMA)
	binary.LittleEndian.PutUint64(dst[40:48], s.LastPktNS)
	binary.LittleEndian.PutUint64(dst[48:56], s.LastDecayNS)
	binary.LittleEndian.PutUint64(dst[56:64], s.IATMeanUSEWMA)
	binary.LittleEndian.PutUint64(dst[64:72], s.IATVarUSEWMA)
	binary.LittleEndian.PutUint64(dst[72:80], s.LastDropEventNS)

	binary.LittleEndian.PutUint32(dst[80:84], s.SynCnt)
	binary.LittleEndian.PutUint32(dst[84:88], s.SynAckCnt)
	binary.LittleEndian.PutUint32(dst[88:92], s.RstCnt)
	binary.LittleEndian.PutUint32(dst[92:96], s.ICMPUnreachCnt)
	binary.LittleEndian.PutUint32(dst[96:100], s.RawIPConns)
	binary.LittleEndian.PutUint32(dst[100:104], s.DNSPrecededConns)
	binary.LittleEndian.PutUint32(dst[104:108], s.LeakyBucketOverflows)
	binary.LittleEndian.PutUint32(dst[108:112], s.MaxBucketLevel)
	binary.LittleEndian.PutUint32(dst[112:116], s.ActiveTCPUDPConns)
	binary.LittleEndian.PutUint32(dst[116:120], s.DroppedPkts)

	copy(dst[120:152], s.HLLDstIPPort[:])
	return nil
}

// MergePerCPUSketches aggregates per-CPU slices from BPF_MAP_TYPE_LRU_PERCPU_HASH into one VMSketch.
func MergePerCPUSketches(perCPU []VMSketch) VMSketch {
	var out VMSketch
	var iatSamples int
	var iatMeanSum uint64
	var iatVarMax uint64
	for i := range perCPU {
		c := &perCPU[i]
		out.EgressBytesEWMA += c.EgressBytesEWMA
		out.IngressBytesEWMA += c.IngressBytesEWMA
		out.EgressPktsEWMA += c.EgressPktsEWMA
		out.IngressPktsEWMA += c.IngressPktsEWMA
		out.SmallEgressPktsEWMA += c.SmallEgressPktsEWMA
		if c.LastPktNS > out.LastPktNS {
			out.LastPktNS = c.LastPktNS
		}
		if c.LastDecayNS > out.LastDecayNS {
			out.LastDecayNS = c.LastDecayNS
		}
		if c.LastDropEventNS > out.LastDropEventNS {
			out.LastDropEventNS = c.LastDropEventNS
		}
		if c.IATMeanUSEWMA > 0 {
			iatMeanSum += c.IATMeanUSEWMA
			iatSamples++
		}
		if c.IATVarUSEWMA > iatVarMax {
			iatVarMax = c.IATVarUSEWMA
		}
		out.SynCnt += c.SynCnt
		out.SynAckCnt += c.SynAckCnt
		out.RstCnt += c.RstCnt
		out.ICMPUnreachCnt += c.ICMPUnreachCnt
		out.RawIPConns += c.RawIPConns
		out.DNSPrecededConns += c.DNSPrecededConns
		out.LeakyBucketOverflows += c.LeakyBucketOverflows
		if c.MaxBucketLevel > out.MaxBucketLevel {
			out.MaxBucketLevel = c.MaxBucketLevel
		}
		out.ActiveTCPUDPConns += c.ActiveTCPUDPConns
		out.DroppedPkts += c.DroppedPkts
		for b := 0; b < HLLRegBytes; b++ {
			loA := out.HLLDstIPPort[b] & 0x0F
			loB := c.HLLDstIPPort[b] & 0x0F
			if loB > loA {
				loA = loB
			}
			hiA := (out.HLLDstIPPort[b] >> 4) & 0x0F
			hiB := (c.HLLDstIPPort[b] >> 4) & 0x0F
			if hiB > hiA {
				hiA = hiB
			}
			out.HLLDstIPPort[b] = loA | (hiA << 4)
		}
	}
	if iatSamples > 0 {
		out.IATMeanUSEWMA = iatMeanSum / uint64(iatSamples)
		out.IATVarUSEWMA = iatVarMax
	}
	return out
}

// VMPolicyABI matches C `struct vm_policy` in bpf/reo_common.h (32 bytes, zero implicit padding).
type VMPolicyABI struct {
	Band              uint32
	MaxTCPUDPConns    uint32
	BucketThreshold   uint32
	BucketDecayPerSec uint32
	ThrottleBPSLimit  uint64 // bits/sec limit enforced by BPF in Bands 1 & 2 (egress_bytes_ewma >> 5)
	DNSProxyIP        uint32 // network byte order (__be32)
	Pad               uint32
}

// Encode serializes VMPolicyABI into dst (must be at least 32 bytes).
func (p VMPolicyABI) Encode(dst []byte) error {
	if len(dst) < VMPolicyABISize {
		return fmt.Errorf("%w: got %d", errShortVMPolicyBuffer, len(dst))
	}
	_ = dst[VMPolicyABISize-1]
	binary.LittleEndian.PutUint32(dst[0:4], p.Band)
	binary.LittleEndian.PutUint32(dst[4:8], p.MaxTCPUDPConns)
	binary.LittleEndian.PutUint32(dst[8:12], p.BucketThreshold)
	binary.LittleEndian.PutUint32(dst[12:16], p.BucketDecayPerSec)
	binary.LittleEndian.PutUint64(dst[16:24], p.ThrottleBPSLimit)
	binary.LittleEndian.PutUint32(dst[24:28], p.DNSProxyIP)
	binary.LittleEndian.PutUint32(dst[28:32], p.Pad)
	return nil
}

// DecodeVMPolicyABI decodes a 32-byte little-endian C `struct vm_policy`.
func DecodeVMPolicyABI(raw []byte) (VMPolicyABI, error) {
	if len(raw) < VMPolicyABISize {
		return VMPolicyABI{}, fmt.Errorf("%w: got %d", errShortVMPolicyBuffer, len(raw))
	}
	_ = raw[VMPolicyABISize-1]
	return VMPolicyABI{
		Band:              binary.LittleEndian.Uint32(raw[0:4]),
		MaxTCPUDPConns:    binary.LittleEndian.Uint32(raw[4:8]),
		BucketThreshold:   binary.LittleEndian.Uint32(raw[8:12]),
		BucketDecayPerSec: binary.LittleEndian.Uint32(raw[12:16]),
		ThrottleBPSLimit:  binary.LittleEndian.Uint64(raw[16:24]),
		DNSProxyIP:        binary.LittleEndian.Uint32(raw[24:28]),
		Pad:               binary.LittleEndian.Uint32(raw[28:32]),
	}, nil
}

// hllLC64Table mirrors `reo_hll_lc64_table[65]` in bpf/reo_sketch_math.h exactly.
var hllLC64Table = [65]uint16{
	266, 266, 222, 196, 177, 163, 151, 142,
	133, 126, 119, 113, 107, 102, 97, 93,
	89, 85, 81, 78, 74, 71, 68, 65,
	63, 60, 58, 55, 53, 50, 48, 46,
	44, 42, 40, 39, 37, 35, 33, 32,
	30, 28, 27, 25, 24, 22, 21, 20,
	18, 17, 16, 14, 13, 12, 11, 10,
	9, 7, 6, 5, 4, 3, 2, 1,
	0,
}

// ReoHashIPPort implements SplitMix64 over (dst_ip, dst_port) matching `reo_hash_ip_port` in bpf/reo_sketch_math.h.
// Note: dstIP is an IPv4 address in network byte order (__be32), and dstPort is host byte order (__u16).
func ReoHashIPPort(dstIP uint32, dstPort uint16) uint64 {
	x := uint64(dstIP) | (uint64(dstPort) << 32)
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	x = x ^ (x >> 31)
	return x
}

// HLLUpdate updates the 64 x 4-bit HLL registers packed in 32 bytes matching `reo_hll_update` in bpf/reo_sketch_math.h.
func HLLUpdate(hll *[HLLRegBytes]byte, dstIP uint32, dstPort uint16) {
	h := ReoHashIPPort(dstIP, dstPort)
	regIdx := uint32(h & 63)
	byteIdx := (regIdx >> 1) & 31
	v := uint32(h >> 6)
	var rho uint8 = 1

	if (v & 0x3FFF) == 0 {
		rho = 15
	} else {
		if (v & 0x00FF) == 0 {
			rho += 8
			v >>= 8
		}
		if (v & 0x000F) == 0 {
			rho += 4
			v >>= 4
		}
		if (v & 0x0003) == 0 {
			rho += 2
			v >>= 2
		}
		if (v & 0x0001) == 0 {
			rho += 1
		}
	}

	packed := hll[byteIdx]
	if (regIdx & 1) != 0 {
		cur := (packed >> 4) & 0x0F
		if rho > cur {
			hll[byteIdx] = (packed & 0x0F) | (rho << 4)
		}
	} else {
		cur := packed & 0x0F
		if rho > cur {
			hll[byteIdx] = (packed & 0xF0) | (rho & 0x0F)
		}
	}
}

// HLLEstimate computes the fixed-point HLL cardinality estimate matching `reo_hll_estimate` in bpf/reo_sketch_math.h.
func HLLEstimate(hll *[HLLRegBytes]byte) uint32 {
	var sumInv uint64
	var zeros uint32

	for i := 0; i < HLLRegBytes; i++ {
		packed := hll[i]
		lo := packed & 0x0F
		hi := (packed >> 4) & 0x0F

		if lo == 0 {
			zeros++
		}
		sumInv += (1 << 20) >> lo

		if hi == 0 {
			zeros++
		}
		sumInv += (1 << 20) >> hi
	}

	if sumInv == 0 {
		return 0
	}

	est := (2905*(1<<20) + (sumInv >> 1)) / sumInv
	if est <= 160 && zeros > 0 && zeros <= 64 {
		return uint32(hllLC64Table[zeros])
	}
	return uint32(est)
}

// HostCgroupStats holds out-of-band hypervisor/cgroup metrics and optional sidecar context for a VM window.
type HostCgroupStats struct {
	CPUUtilMean             float64
	MemRatio                float64
	InteractiveIORatio      float64
	ActiveLongLivedConns    uint32
	WindowDurationMS        uint64
	BucketThreshold         uint32 // 0 defaults to DefaultBucketThreshold (256) for normalizing MaxBucketLevel
	DstPortEntropy          float64
	TLSNonstandardPortRatio float64
	TLSClusterState         TLSClusterState
}

// ASNStats holds DNS-proxy and offline ASN reputation metrics for a VM polling window.
type ASNStats struct {
	TrustedASNCDNCount   uint32
	BadASNCount          uint32
	NeutralASNCount      uint32
	KnownMiningPoolHits  uint32
	UniqueDstASNs        uint32
	DNSQueries           uint32
	DNSNXDomain          uint32
	DNSHighEntropyLabels uint32
}

// HeuristicInput carries the 22 fast features plus auxiliary counters needed by the 9 Tier 1 heuristics.
type HeuristicInput struct {
	Features              [Tier1NumFeatures]float64
	EgressPkts            float64
	RSTRatio              float64
	ICMPUnreachRatio      float64
	NewFlowsPerSec        float64
	UniqueDstASNs         float64
	DNSQueryRate          float64
	KnownMiningPoolHits   uint32
	LeakyBucketOverflows  uint32
	MaxDstIPBucketLevel   float64
	ActiveTCPUDPConns     float64
}

func clamp01(v float64) float64 {
	if math.IsNaN(v) || v <= 0.0 {
		return 0.0
	}
	if v >= 1.0 {
		return 1.0
	}
	return v
}

func clipRange(v, lo, hi float64) float64 {
	if math.IsNaN(v) || v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// ProjectFeatures projects VMSketch + HostCgroupStats + ASNStats into the exact 22-element
// TIER1_FAST_FEATURES vector in out, and optionally populates hIn if non-nil, with zero allocations.
func ProjectFeatures(sketch *VMSketch, host *HostCgroupStats, asn *ASNStats, out *[Tier1NumFeatures]float64, hIn *HeuristicInput) {
	durMS := uint64(DefaultWindowDurationMS)
	if host != nil && host.WindowDurationMS > 0 {
		durMS = host.WindowDurationMS
		if durMS < 1000 {
			durMS = 1000
		} else if durMS > 600_000 {
			durMS = 600_000
		}
	}
	durS := float64(durMS) * 1e-3

	const invQ8 = 1.0 / float64(uint64(1)<<EWMAFPShift)
	egressBytes := float64(sketch.EgressBytesEWMA) * invQ8
	ingressBytes := float64(sketch.IngressBytesEWMA) * invQ8
	egressPkts := float64(sketch.EgressPktsEWMA) * invQ8
	ingressPkts := float64(sketch.IngressPktsEWMA) * invQ8
	smallEgressPkts := float64(sketch.SmallEgressPktsEWMA) * invQ8

	// [0] directional_flow.egress_pkt_len_median (EWMA mean bytes/pkt)
	var egressPktLen float64
	if sketch.EgressPktsEWMA > 0 {
		egressPktLen = float64(sketch.EgressBytesEWMA) / float64(sketch.EgressPktsEWMA)
	}

	// [1] directional_flow.egress_iat_cv
	var iatCV float64
	if sketch.IATMeanUSEWMA > 0 {
		iatCV = math.Sqrt(float64(sketch.IATVarUSEWMA)) / float64(sketch.IATMeanUSEWMA)
	}

	// [2] directional_flow.small_pkt_ratio_egress
	var smallPktRatio float64
	if sketch.EgressPktsEWMA > 0 {
		smallPktRatio = clamp01(smallEgressPkts / egressPkts)
	}

	// [3] directional_flow.bytes_out_in_ratio
	var bytesOutInRatio float64
	if sketch.IngressBytesEWMA > 0 {
		bytesOutInRatio = egressBytes / ingressBytes
	} else if egressBytes > 0 {
		bytesOutInRatio = egressBytes
	}

	// [4] directional_flow.periodicity_score (Crypto-Aegis tight-IAT-CV signal)
	var periodicity float64
	if sketch.IATMeanUSEWMA > 0 && egressPkts >= 3.0 {
		conf := egressPkts / 8.0
		if conf > 1.0 {
			conf = 1.0
		}
		ratio := iatCV / 0.35
		periodicity = clamp01((1.0 / (1.0 + ratio*ratio)) * conf)
	}

	// [5] fanout_scan.unique_dst_ip_port_pairs
	hllCopy := sketch.HLLDstIPPort
	uniqueIPPortPairs := float64(HLLEstimate(&hllCopy))

	// [6] fanout_scan.dst_port_entropy
	var dstPortEntropy float64
	if host != nil {
		dstPortEntropy = host.DstPortEntropy
	}

	// [7] fanout_scan.syn_ack_ratio
	synCnt := float64(sketch.SynCnt)
	synAckCnt := float64(sketch.SynAckCnt)
	var synAckRatio float64
	if sketch.SynAckCnt > 0 {
		synAckRatio = synCnt / synAckCnt
	} else if sketch.SynCnt > 0 {
		synAckRatio = synCnt
	}

	// [8] fanout_scan.failed_conn_ratio
	rstCnt := float64(sketch.RstCnt)
	icmpCnt := float64(sketch.ICMPUnreachCnt)
	var failedConnRatio float64
	if sketch.SynCnt > 0 {
		unanswered := synCnt - synAckCnt
		if unanswered < 0 {
			unanswered = 0
		}
		failures := unanswered + rstCnt + icmpCnt
		failedConnRatio = clamp01(failures / (synCnt + rstCnt + icmpCnt))
	} else if egressPkts > 0 {
		denom := egressPkts
		if denom < 1.0 {
			denom = 1.0
		}
		failedConnRatio = clamp01((rstCnt + icmpCnt) / denom)
	}

	// [9] fanout_scan.active_tcp_udp_conns
	activeConns := float64(sketch.ActiveTCPUDPConns)
	if sketch.ActiveTCPUDPConns == 0 && egressPkts > 0 && uniqueIPPortPairs > 0 {
		activeConns = uniqueIPPortPairs
	}

	// [10] fanout_scan.max_dst_ip_bucket_level (normalized ratio tokens / threshold, clamped to [0, 2.0])
	bucketThr := uint32(DefaultBucketThreshold)
	if host != nil && host.BucketThreshold > 0 {
		bucketThr = host.BucketThreshold
	}
	maxBucketLevel := clipRange(float64(sketch.MaxBucketLevel)/float64(bucketThr), 0.0, 2.0)

	// [11] fanout_scan.leaky_bucket_overflows
	leakyOverflows := float64(sketch.LeakyBucketOverflows)

	// [12] tls_profile.tls_nonstandard_port_ratio
	// [13] tls_profile.tls_hdbscan_cluster_state
	var tlsNonStd float64
	var tlsState float64
	if host != nil {
		tlsNonStd = clamp01(host.TLSNonstandardPortRatio)
		tlsState = float64(host.TLSClusterState)
	}

	// [14] dns_reputation.dns_nxdomain_ratio
	// [15] dns_reputation.dns_high_entropy_label_count
	// [17] dns_reputation.trusted_asn_cdn_ratio
	// [18] dns_reputation.dst_reputation_bad_ratio
	var dnsNXRatio float64
	var dnsHighEntropy float64
	var dnsQueryRate float64
	var trustedASNRatio float64
	var badASNRatio float64
	var uniqueASNs float64
	var miningHits uint32
	if asn != nil {
		if asn.DNSQueries > 0 {
			dnsNXRatio = clamp01(float64(asn.DNSNXDomain) / float64(asn.DNSQueries))
			dnsQueryRate = float64(asn.DNSQueries) / durS
		}
		dnsHighEntropy = float64(asn.DNSHighEntropyLabels)
		asnTotal := asn.TrustedASNCDNCount + asn.BadASNCount + asn.NeutralASNCount
		if asnTotal > 0 {
			trustedASNRatio = clamp01(float64(asn.TrustedASNCDNCount) / float64(asnTotal))
			badASNRatio = clamp01(float64(asn.BadASNCount) / float64(asnTotal))
		}
		uniqueASNs = float64(asn.UniqueDstASNs)
		miningHits = asn.KnownMiningPoolHits
	}

	// [16] dns_reputation.raw_ip_conn_ratio
	var rawIPRatio float64
	connTotal := sketch.DNSPrecededConns + sketch.RawIPConns
	if connTotal > 0 {
		rawIPRatio = clamp01(float64(sketch.RawIPConns) / float64(connTotal))
	}

	// [19] host_context.cgroup_cpu_util_mean
	// [20] host_context.cpu_to_egress_kbps_ratio
	// [21] host_context.interactive_io_ratio
	var cpuUtil float64
	var interactiveIO float64
	if host != nil {
		cpuUtil = clamp01(host.CPUUtilMean)
		interactiveIO = clamp01(host.InteractiveIORatio)
	}
	// Note: EgressBytesEWMA >> 8 is already a steady-state ~bytes/sec EWMA rate (3/4 decay per 2^28 ns),
	// NOT cumulative bytes over durS. Convert bytes/sec directly to kbps.
	egressKbps := (egressBytes * 8.0) / 1000.0
	if egressKbps < 0.1 {
		egressKbps = 0.1
	}
	cpuToEgressKbps := (cpuUtil * 100.0) / egressKbps

	out[0] = egressPktLen
	out[1] = iatCV
	out[2] = smallPktRatio
	out[3] = bytesOutInRatio
	out[4] = periodicity
	out[5] = uniqueIPPortPairs
	out[6] = dstPortEntropy
	out[7] = synAckRatio
	out[8] = failedConnRatio
	out[9] = activeConns
	out[10] = maxBucketLevel
	out[11] = leakyOverflows
	out[12] = tlsNonStd
	out[13] = tlsState
	out[14] = dnsNXRatio
	out[15] = dnsHighEntropy
	out[16] = rawIPRatio
	out[17] = trustedASNRatio
	out[18] = badASNRatio
	out[19] = cpuUtil
	out[20] = cpuToEgressKbps
	out[21] = interactiveIO

	if hIn != nil {
		hIn.Features = *out
		hIn.EgressPkts = egressPkts
		rstDenom := synCnt + ingressPkts
		if rstDenom > 0 {
			hIn.RSTRatio = clamp01(rstCnt / rstDenom)
		} else {
			hIn.RSTRatio = 0
		}
		if egressPkts > 0 {
			hIn.ICMPUnreachRatio = clamp01(icmpCnt / egressPkts)
		} else {
			hIn.ICMPUnreachRatio = 0
		}
		hIn.NewFlowsPerSec = synCnt / durS
		hIn.UniqueDstASNs = uniqueASNs
		hIn.DNSQueryRate = dnsQueryRate
		hIn.KnownMiningPoolHits = miningHits
		hIn.LeakyBucketOverflows = sketch.LeakyBucketOverflows
		hIn.MaxDstIPBucketLevel = maxBucketLevel
		hIn.ActiveTCPUDPConns = activeConns
	}
}
