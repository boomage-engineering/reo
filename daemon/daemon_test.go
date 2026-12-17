package daemon

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"
	"unsafe"
)

func TestVMSketchABILayout(t *testing.T) {
	if got := unsafe.Sizeof(VMSketch{}); got != VMSketchSize {
		t.Fatalf("sizeof(VMSketch) = %d, want %d", got, VMSketchSize)
	}
	if unsafe.Sizeof(VMSketch{})%8 != 0 {
		t.Fatalf("sizeof(VMSketch) must be 8-byte aligned")
	}

	offsets := []struct {
		name string
		got  uintptr
		want uintptr
	}{
		{"EgressBytesEWMA", unsafe.Offsetof(VMSketch{}.EgressBytesEWMA), 0},
		{"IngressBytesEWMA", unsafe.Offsetof(VMSketch{}.IngressBytesEWMA), 8},
		{"EgressPktsEWMA", unsafe.Offsetof(VMSketch{}.EgressPktsEWMA), 16},
		{"IngressPktsEWMA", unsafe.Offsetof(VMSketch{}.IngressPktsEWMA), 24},
		{"SmallEgressPktsEWMA", unsafe.Offsetof(VMSketch{}.SmallEgressPktsEWMA), 32},
		{"LastPktNS", unsafe.Offsetof(VMSketch{}.LastPktNS), 40},
		{"LastDecayNS", unsafe.Offsetof(VMSketch{}.LastDecayNS), 48},
		{"IATMeanUSEWMA", unsafe.Offsetof(VMSketch{}.IATMeanUSEWMA), 56},
		{"IATVarUSEWMA", unsafe.Offsetof(VMSketch{}.IATVarUSEWMA), 64},
		{"LastDropEventNS", unsafe.Offsetof(VMSketch{}.LastDropEventNS), 72},
		{"SynCnt", unsafe.Offsetof(VMSketch{}.SynCnt), 80},
		{"SynAckCnt", unsafe.Offsetof(VMSketch{}.SynAckCnt), 84},
		{"RstCnt", unsafe.Offsetof(VMSketch{}.RstCnt), 88},
		{"ICMPUnreachCnt", unsafe.Offsetof(VMSketch{}.ICMPUnreachCnt), 92},
		{"RawIPConns", unsafe.Offsetof(VMSketch{}.RawIPConns), 96},
		{"DNSPrecededConns", unsafe.Offsetof(VMSketch{}.DNSPrecededConns), 100},
		{"LeakyBucketOverflows", unsafe.Offsetof(VMSketch{}.LeakyBucketOverflows), 104},
		{"MaxBucketLevel", unsafe.Offsetof(VMSketch{}.MaxBucketLevel), 108},
		{"ActiveTCPUDPConns", unsafe.Offsetof(VMSketch{}.ActiveTCPUDPConns), 112},
		{"DroppedPkts", unsafe.Offsetof(VMSketch{}.DroppedPkts), 116},
		{"HLLDstIPPort", unsafe.Offsetof(VMSketch{}.HLLDstIPPort), 120},
	}
	for _, tc := range offsets {
		if tc.got != tc.want {
			t.Errorf("offsetof(VMSketch.%s) = %d, want %d", tc.name, tc.got, tc.want)
		}
	}

	if got := unsafe.Sizeof(VMPolicyABI{}); got != VMPolicyABISize {
		t.Fatalf("sizeof(VMPolicyABI) = %d, want %d", got, VMPolicyABISize)
	}

	// Binary round-trip test
	orig := VMSketch{
		EgressBytesEWMA:      42_000 << EWMAFPShift,
		IngressBytesEWMA:     280_000 << EWMAFPShift,
		EgressPktsEWMA:       140 << EWMAFPShift,
		IngressPktsEWMA:      320 << EWMAFPShift,
		SmallEgressPktsEWMA:  35 << EWMAFPShift,
		LastPktNS:            1_700_000_000_000_000_000,
		LastDecayNS:          1_699_999_999_000_000_000,
		IATMeanUSEWMA:        45_000,
		IATVarUSEWMA:         4_250_000_000,
		LastDropEventNS:      1_699_999_990_000_000_000,
		SynCnt:               25,
		SynAckCnt:            24,
		RstCnt:               1,
		ICMPUnreachCnt:       0,
		RawIPConns:           2,
		DNSPrecededConns:     48,
		LeakyBucketOverflows: 0,
		MaxBucketLevel:       48,
		ActiveTCPUDPConns:    24,
		DroppedPkts:          3,
	}
	for i := range orig.HLLDstIPPort {
		orig.HLLDstIPPort[i] = byte((i*7 + 3) & 0xFF)
	}

	var buf [VMSketchSize]byte
	if err := orig.Encode(buf[:]); err != nil {
		t.Fatalf("Encode failed: %v", err)
	}
	decoded, err := DecodeVMSketch(buf[:])
	if err != nil {
		t.Fatalf("DecodeVMSketch failed: %v", err)
	}
	if decoded != orig {
		t.Fatalf("round-trip mismatch:\n got=%+v\nwant=%+v", decoded, orig)
	}

	if _, err := DecodeVMSketch(buf[:VMSketchSize-1]); err == nil {
		t.Fatalf("expected error on short vm_sketch buffer")
	}

	pol := VMPolicyABI{
		Band:              uint32(ThrottleWebOnly),
		MaxTCPUDPConns:    128,
		BucketThreshold:   256,
		BucketDecayPerSec: 64,
		ThrottleBPSLimit:  250_000,
		DNSProxyIP:        0x0100000A, // 10.0.0.1 in network byte order
	}
	var pbuf [VMPolicyABISize]byte
	if err := pol.Encode(pbuf[:]); err != nil {
		t.Fatalf("VMPolicyABI.Encode failed: %v", err)
	}
	polDec, err := DecodeVMPolicyABI(pbuf[:])
	if err != nil {
		t.Fatalf("DecodeVMPolicyABI failed: %v", err)
	}
	if polDec != pol {
		t.Fatalf("VMPolicyABI round-trip mismatch: got=%+v want=%+v", polDec, pol)
	}

	// Per-CPU merge check (BPF_MAP_TYPE_LRU_PERCPU_HASH)
	var cpu0, cpu1 VMSketch
	cpu0.EgressBytesEWMA = 100 << EWMAFPShift
	cpu1.EgressBytesEWMA = 200 << EWMAFPShift
	cpu0.MaxBucketLevel = 50
	cpu1.MaxBucketLevel = 120
	HLLUpdate(&cpu0.HLLDstIPPort, 0x0A000001, 443)
	HLLUpdate(&cpu1.HLLDstIPPort, 0x0A000002, 80)
	merged := MergePerCPUSketches([]VMSketch{cpu0, cpu1})
	if merged.EgressBytesEWMA != (300<<EWMAFPShift) || merged.MaxBucketLevel != 120 {
		t.Fatalf("MergePerCPUSketches mismatch: %+v", merged)
	}
	if est := HLLEstimate(&merged.HLLDstIPPort); est < 2 || est > 4 {
		t.Fatalf("merged HLL estimate = %d, want [2, 4]", est)
	}
}

func TestHLLCardinalityAccuracy(t *testing.T) {
	var hll [HLLRegBytes]byte
	if got := HLLEstimate(&hll); got != 0 {
		t.Fatalf("empty HLL = %d, want 0", got)
	}

	// Single pair repeated 50 times -> 1..2
	for r := 0; r < 50; r++ {
		HLLUpdate(&hll, 0x0A000001, 443)
	}
	est1 := HLLEstimate(&hll)
	if est1 < 1 || est1 > 2 {
		t.Fatalf("est1 = %d, want [1, 2]", est1)
	}

	// 25 distinct (ip, port) pairs repeated
	hll = [HLLRegBytes]byte{}
	for r := 0; r < 5; r++ {
		for i := uint32(0); i < 25; i++ {
			HLLUpdate(&hll, 0x0A010000+i, uint16(8000+(i%7)))
		}
	}
	est25 := HLLEstimate(&hll)
	if est25 < 17 || est25 > 35 {
		t.Fatalf("est25 = %d, want [17, 35]", est25)
	}

	// 200 distinct pairs
	hll = [HLLRegBytes]byte{}
	for i := uint32(0); i < 200; i++ {
		HLLUpdate(&hll, 0xAC100000+(i/10), uint16(1000+i))
	}
	est200 := HLLEstimate(&hll)
	if est200 < 140 || est200 > 265 {
		t.Fatalf("est200 = %d, want [140, 265]", est200)
	}

	// 1500 distinct pairs
	hll = [HLLRegBytes]byte{}
	for i := uint32(0); i < 1500; i++ {
		HLLUpdate(&hll, 0xC0A80000+(i/25), uint16(1024+i))
	}
	est1500 := HLLEstimate(&hll)
	if est1500 < 1050 || est1500 > 1950 {
		t.Fatalf("est1500 = %d, want [1050, 1950]", est1500)
	}
}

func TestFeatureProjectionOrder(t *testing.T) {
	expectedOrder := [Tier1NumFeatures]string{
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
	if Tier1FeatureNames != expectedOrder {
		t.Fatalf("Tier1FeatureNames mismatch:\n got=%v\nwant=%v", Tier1FeatureNames, expectedOrder)
	}

	var sk VMSketch
	sk.EgressBytesEWMA = 20000 << EWMAFPShift
	sk.IngressBytesEWMA = 100000 << EWMAFPShift
	sk.EgressPktsEWMA = 100 << EWMAFPShift
	sk.IngressPktsEWMA = 200 << EWMAFPShift
	sk.SmallEgressPktsEWMA = 25 << EWMAFPShift
	sk.IATMeanUSEWMA = 1000
	sk.IATVarUSEWMA = 250000 // std=500 -> cv=0.5
	sk.SynCnt = 20
	sk.SynAckCnt = 20
	sk.RstCnt = 0
	sk.RawIPConns = 1
	sk.DNSPrecededConns = 19
	sk.ActiveTCPUDPConns = 12
	sk.MaxBucketLevel = 40
	for i := uint32(0); i < 16; i++ {
		HLLUpdate(&sk.HLLDstIPPort, 0x01010100+i, 443)
	}

	host := HostCgroupStats{
		CPUUtilMean:             0.40,
		MemRatio:                0.50,
		InteractiveIORatio:      0.70,
		WindowDurationMS:        10_000,
		DstPortEntropy:          0.5,
		TLSNonstandardPortRatio: 0.0,
		TLSClusterState:         TLSClusterKnownBenign,
	}
	asn := ASNStats{
		TrustedASNCDNCount: 18,
		NeutralASNCount:    2,
		DNSQueries:         20,
		DNSNXDomain:        1,
	}

	var feat [Tier1NumFeatures]float64
	var hIn HeuristicInput
	ProjectFeatures(&sk, &host, &asn, &feat, &hIn)

	if math.Abs(feat[0]-200.0) > 1e-9 {
		t.Errorf("feat[0] egress_pkt_len_median = %v, want 200", feat[0])
	}
	if math.Abs(feat[1]-0.5) > 1e-9 {
		t.Errorf("feat[1] egress_iat_cv = %v, want 0.5", feat[1])
	}
	if math.Abs(feat[2]-0.25) > 1e-9 {
		t.Errorf("feat[2] small_pkt_ratio_egress = %v, want 0.25", feat[2])
	}
	if math.Abs(feat[3]-0.20) > 1e-9 {
		t.Errorf("feat[3] bytes_out_in_ratio = %v, want 0.20", feat[3])
	}
	if feat[5] < 10 || feat[5] > 24 {
		t.Errorf("feat[5] unique_dst_ip_port_pairs = %v, unexpected HLL estimate for 16 items", feat[5])
	}
	if math.Abs(feat[7]-1.0) > 1e-9 {
		t.Errorf("feat[7] syn_ack_ratio = %v, want 1.0", feat[7])
	}
	if math.Abs(feat[10]-(40.0/256.0)) > 1e-9 {
		t.Errorf("feat[10] normalized max_dst_ip_bucket_level = %v, want %v", feat[10], 40.0/256.0)
	}
	if math.Abs(feat[13]-1.0) > 1e-9 {
		t.Errorf("feat[13] tls_hdbscan_cluster_state = %v, want 1.0", feat[13])
	}
	if math.Abs(feat[14]-0.05) > 1e-9 {
		t.Errorf("feat[14] dns_nxdomain_ratio = %v, want 0.05", feat[14])
	}
	if math.Abs(feat[16]-0.05) > 1e-9 {
		t.Errorf("feat[16] raw_ip_conn_ratio = %v, want 0.05", feat[16])
	}
	if math.Abs(feat[17]-0.90) > 1e-9 {
		t.Errorf("feat[17] trusted_asn_cdn_ratio = %v, want 0.90", feat[17])
	}
	if math.Abs(feat[19]-0.40) > 1e-9 {
		t.Errorf("feat[19] cgroup_cpu_util_mean = %v, want 0.40", feat[19])
	}
	// EgressBytesEWMA >> 8 = 20000 B/s -> egressKbps = (20000 * 8) / 1000 = 160 kbps -> cpuToEgress = (0.40 * 100) / 160 = 0.25
	if math.Abs(feat[20]-0.25) > 1e-9 {
		t.Errorf("feat[20] cpu_to_egress_kbps_ratio = %v, want 0.25", feat[20])
	}
	if math.Abs(feat[21]-0.70) > 1e-9 {
		t.Errorf("feat[21] interactive_io_ratio = %v, want 0.70", feat[21])
	}
}

// Authentic LightGBM v4 dump_model() JSON fixture generated by lightgbm.LGBMClassifier
// to verify exact parity across normal splits, leaf nodes, and NaN default_left handling.
const lgbParityModelJSON = `{"name":"tree","version":"v4","num_class":1,"num_tree_per_iteration":1,"label_index":0,"max_feature_idx":21,"objective":"binary sigmoid:1","average_output":false,"tree_info":[{"tree_index":0,"num_leaves":3,"num_cat":0,"shrinkage":0.15,"tree_structure":{"split_index":0,"split_feature":0,"split_gain":396.0199890136719,"threshold":119.88153246785872,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":0,"internal_weight":100,"internal_count":400,"left_child":{"leaf_index":0,"leaf_value":0.3,"leaf_weight":49.75,"leaf_count":199},"right_child":{"split_index":1,"split_feature":1,"split_gain":0.1800999939441681,"threshold":0.3431392720164973,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-0.297015,"internal_weight":50.25,"internal_count":201,"left_child":{"leaf_index":1,"leaf_value":-0.3,"leaf_weight":45.25,"leaf_count":181},"right_child":{"leaf_index":2,"leaf_value":-0.27,"leaf_weight":4.999999999999999,"leaf_count":20}}}},{"tree_index":1,"num_leaves":8,"num_cat":0,"shrinkage":0.15,"tree_structure":{"split_index":0,"split_feature":5,"split_gain":294.2900085449219,"threshold":29.813872392733558,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":2.9029500000000003e-06,"internal_weight":97.8041,"internal_count":400,"left_child":{"split_index":3,"split_feature":1,"split_gain":0.0018241399666294456,"threshold":0.33469201452606134,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-0.261447,"internal_weight":48.667,"internal_count":199,"left_child":{"split_index":4,"split_feature":0,"split_gain":2.842169926600864e-14,"threshold":773.4706795615674,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-0.261123,"internal_weight":43.2691,"internal_count":177,"left_child":{"split_index":6,"split_feature":1,"split_gain":1.4210900454981155e-14,"threshold":0.21595439278812226,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-0.261123,"internal_weight":35.9354,"internal_count":147,"left_child":{"leaf_index":0,"leaf_value":-0.261122733357228,"leaf_weight":23.22354018688202,"leaf_count":95},"right_child":{"leaf_index":7,"leaf_value":-0.261122733357228,"leaf_weight":12.711832523345945,"leaf_count":52}},"right_child":{"leaf_index":5,"leaf_value":-0.261122733357228,"leaf_weight":7.333749532699584,"leaf_count":30}},"right_child":{"leaf_index":4,"leaf_value":-0.2640471420938991,"leaf_weight":5.397847175598144,"leaf_count":22}},"right_child":{"split_index":1,"split_feature":1,"split_gain":0.13125300407409668,"threshold":0.5897519063766669,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":0.258951,"internal_weight":49.1372,"internal_count":201,"left_child":{"leaf_index":1,"leaf_value":0.2362539016089206,"leaf_weight":5.133624672889709,"leaf_count":21},"right_child":{"split_index":2,"split_feature":17,"split_gain":0.003548590000718832,"threshold":0.9933289305549199,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":0.261599,"internal_weight":44.0035,"internal_count":180,"left_child":{"split_index":5,"split_feature":0,"split_gain":1.4210900454981155e-14,"threshold":93.76709312025174,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":0.261123,"internal_weight":39.1133,"internal_count":160,"left_child":{"leaf_index":2,"leaf_value":0.261122733357228,"leaf_weight":19.312207102775574,"leaf_count":79},"right_child":{"leaf_index":6,"leaf_value":0.261122733357228,"leaf_weight":19.80112373828888,"leaf_count":81}},"right_child":{"leaf_index":3,"leaf_value":0.26540858196521055,"leaf_weight":4.890206575393676,"leaf_count":20}}}}},{"tree_index":2,"num_leaves":7,"num_cat":0,"shrinkage":0.15,"tree_structure":{"split_index":0,"split_feature":21,"split_gain":227.2050018310547,"threshold":0.44989952900578517,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-6.01115e-06,"internal_weight":92.6181,"internal_count":400,"left_child":{"split_index":3,"split_feature":21,"split_gain":0.0016878599999472499,"threshold":0.31348646098629335,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-0.236106,"internal_weight":46.0804,"internal_count":199,"left_child":{"split_index":4,"split_feature":1,"split_gain":0.0005606350023299456,"threshold":0.31799353939690456,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-0.235794,"internal_weight":41.1994,"internal_count":178,"left_child":{"leaf_index":0,"leaf_value":-0.2355852098845998,"leaf_weight":36.08432203531265,"leaf_count":156},"right_child":{"leaf_index":5,"leaf_value":-0.23726320026491549,"leaf_weight":5.115125060081481,"leaf_count":22}},"right_child":{"leaf_index":4,"leaf_value":-0.23874352020296977,"leaf_weight":4.880978792905807,"leaf_count":21}},"right_child":{"split_index":1,"split_feature":17,"split_gain":0.10254699736833572,"threshold":0.6016620182225011,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":0.233774,"internal_weight":46.5377,"internal_count":201,"left_child":{"leaf_index":1,"leaf_value":0.2131485232289236,"leaf_weight":4.85750488936901,"leaf_count":21},"right_child":{"split_index":2,"split_feature":0,"split_gain":0.0025094999000430107,"threshold":113.26273601008373,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":0.236178,"internal_weight":41.6802,"internal_count":180,"left_child":{"split_index":5,"split_feature":1,"split_gain":0.0004973550094291568,"threshold":0.611194030127216,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":0.235766,"internal_weight":37.0299,"internal_count":160,"left_child":{"leaf_index":2,"leaf_value":0.23713893447861378,"leaf_weight":5.113259851932525,"leaf_count":22},"right_child":{"leaf_index":6,"leaf_value":0.23554546688628938,"leaf_weight":31.916668117046356,"leaf_count":138}},"right_child":{"leaf_index":3,"leaf_value":0.23946237628196793,"leaf_weight":4.6502476781606665,"leaf_count":20}}}}},{"tree_index":3,"num_leaves":8,"num_cat":0,"shrinkage":0.15,"tree_structure":{"split_index":0,"split_feature":4,"split_gain":179.8459930419922,"threshold":0.4807120516636458,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-1.70779e-05,"internal_weight":85.8554,"internal_count":400,"left_child":{"split_index":2,"split_feature":0,"split_gain":0.003417439991608262,"threshold":284.708418778478,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-0.218219,"internal_weight":42.7103,"internal_count":199,"left_child":{"leaf_index":0,"leaf_value":-0.22220718605836404,"leaf_weight":4.342402815818786,"leaf_count":20},"right_child":{"split_index":4,"split_feature":1,"split_gain":0.0003643220115918666,"threshold":0.31799353939690456,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-0.217767,"internal_weight":38.3679,"internal_count":179,"left_child":{"split_index":6,"split_feature":21,"split_gain":3.3175099360960303e-06,"threshold":0.2854292018127769,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-0.217603,"internal_weight":34.0505,"internal_count":159,"left_child":{"leaf_index":3,"leaf_value":-0.21762159634930914,"leaf_weight":29.34223845601082,"leaf_count":137},"right_child":{"leaf_index":7,"leaf_value":-0.21748595852242208,"leaf_weight":4.708303272724151,"leaf_count":22}},"right_child":{"leaf_index":5,"leaf_value":-0.21906551822611128,"leaf_weight":4.317321017384528,"leaf_count":20}}},"right_child":{"split_index":1,"split_feature":19,"split_gain":0.08308470249176025,"threshold":0.5802969052590673,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":0.215985,"internal_weight":43.1452,"internal_count":201,"left_child":{"leaf_index":1,"leaf_value":0.19669868326541978,"leaf_weight":4.501336187124251,"leaf_count":21},"right_child":{"split_index":3,"split_feature":7,"split_gain":0.0016205799765884876,"threshold":0.9750864697898772,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":0.218232,"internal_weight":38.6438,"internal_count":180,"left_child":{"split_index":5,"split_feature":17,"split_gain":0.0002069769980153069,"threshold":0.6181065793290896,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":0.217868,"internal_weight":33.885,"internal_count":158,"left_child":{"leaf_index":2,"leaf_value":0.21883863499344688,"leaf_weight":4.312088459730147,"leaf_count":20},"right_child":{"leaf_index":6,"leaf_value":0.2177262247396641,"leaf_weight":29.572930738329887,"leaf_count":138}},"right_child":{"leaf_index":4,"leaf_value":0.22082385327616863,"leaf_weight":4.75880043208599,"leaf_count":22}}}}},{"tree_index":4,"num_leaves":8,"num_cat":0,"shrinkage":0.15,"tree_structure":{"split_index":0,"split_feature":4,"split_gain":144.45199584960938,"threshold":0.4807120516636458,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-2.90606e-05,"internal_weight":78.3959,"internal_count":400,"left_child":{"split_index":2,"split_feature":21,"split_gain":0.0019430100219324231,"threshold":0.31348646098629335,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-0.20486,"internal_weight":38.9643,"internal_count":199,"left_child":{"split_index":4,"split_feature":1,"split_gain":0.00012195100134704262,"threshold":0.31799353939690456,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-0.204483,"internal_weight":34.594,"internal_count":177,"left_child":{"split_index":6,"split_feature":0,"split_gain":2.5340100364701357e-06,"threshold":338.80999267097366,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":-0.20438,"internal_weight":30.4633,"internal_count":156,"left_child":{"leaf_index":0,"leaf_value":-0.20427285084330704,"leaf_weight":4.292141780257228,"leaf_count":22},"right_child":{"leaf_index":7,"leaf_value":-0.20439719796542644,"leaf_weight":26.171147003769875,"leaf_count":134}},"right_child":{"leaf_index":5,"leaf_value":-0.20524820347519504,"leaf_weight":4.130731061100959,"leaf_count":21}},"right_child":{"leaf_index":3,"leaf_value":-0.20784004433984707,"leaf_weight":4.370269566774367,"leaf_count":22}},"right_child":{"split_index":1,"split_feature":10,"split_gain":0.10221199691295624,"threshold":0.5995755639169319,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":0.202374,"internal_weight":39.4316,"internal_count":201,"left_child":{"leaf_index":1,"leaf_value":0.1800776857692435,"leaf_weight":4.140220314264297,"leaf_count":21},"right_child":{"split_index":3,"split_feature":10,"split_gain":0.001033080043271184,"threshold":0.9896062357296759,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":0.20499,"internal_weight":35.2913,"internal_count":180,"left_child":{"split_index":5,"split_feature":17,"split_gain":0.00010490600107004866,"threshold":0.6181065793290896,"decision_type":"<=","default_left":true,"missing_type":"None","internal_value":0.204694,"internal_weight":31.1307,"internal_count":159,"left_child":{"leaf_index":2,"leaf_value":0.20537836313137434,"leaf_weight":4.332315683364871,"leaf_count":22},"right_child":{"leaf_index":6,"leaf_value":0.20458280573879692,"leaf_weight":26.79838439822197,"leaf_count":137}},"right_child":{"leaf_index":4,"leaf_value":0.20721014581874814,"leaf_weight":4.160641849040984,"leaf_count":21}}}}}]}`

func TestLightGBMJSONTreeParity(t *testing.T) {
	model, err := LoadGBDTFromJSON([]byte(lgbParityModelJSON))
	if err != nil {
		t.Fatalf("LoadGBDTFromJSON failed: %v", err)
	}
	if model.NumTrees() != 5 {
		t.Fatalf("NumTrees = %d, want 5", model.NumTrees())
	}

	cases := []struct {
		name     string
		features [Tier1NumFeatures]float64
		wantProb float64
	}{
		{
			name: "benign_0",
			features: [Tier1NumFeatures]float64{
				514.1189794019774, 0.09600158937595045, 0.27504511958064576, 0.2940564716391214,
				0.004896481134616354, 13.55621064933759, 0.21278404031672854, 0.1683757407656418,
				0.19831988424957114, 0.114695607242642, 0.28793979748628284, 0.2777791935428948,
				0.2066030697561216, 0.31272412069680333, 0.24675093422520458, 0.11407075371167619,
				0.2368750784082499, 0.10411173991710011, 0.28784503013072726, 0.19500740890137472,
				0.18151376364547395, 0.13190704555960586,
			},
			wantProb: 0.22816059872900374,
		},
		{
			name: "abuse_0",
			features: [Tier1NumFeatures]float64{
				116.72847454450003, 0.73016198306171, 0.6971589511462607, 1.0320634229197414,
				0.78765114827109, 477.2082738249798, 0.7200121725975955, 0.8367164425697986,
				0.7916785975615498, 0.5453566535722816, 1.0142507459395869, 0.7797269589451377,
				0.9119627329449441, 0.6871956916307661, 0.7752733427630354, 0.6699721460114969,
				0.985399772414509, 0.8467114021176014, 0.8550580290021332, 1.003727622065747,
				0.9734511945348535, 0.9148013804204429,
			},
			wantProb: 0.77303376746035091,
		},
		{
			name: "benign_1",
			features: [Tier1NumFeatures]float64{
				412.3099124205901, 0.22424967912712218, 0.2176573358453711, 0.09156119277666336,
				0.20904897816278745, 6.378065348053864, 0.45174740375339206, 0.387684461128167,
				0.114675664944118, 0.1712616638450824, 0.0536557998162997, 0.14092929860365136,
				0.23156050035903405, 0.3205853620888234, 0.12709161622563914, 0.13458535599322036,
				-0.014728902973865476, 0.18373340794550924, 0.0937585588140437, 0.14705605726339263,
				0.11231392218324118, 0.1905737445747443,
			},
			wantProb: 0.22816059872900374,
		},
		{
			name: "abuse_1",
			features: [Tier1NumFeatures]float64{
				118.66256735478729, 0.7937123026737843, 0.8101181849101793, 0.926918786885841,
				1.0759253004233846, 167.17933276971078, 0.7190317545480559, 0.9180626663147307,
				0.6952620954705708, 0.6449993756016457, 0.5360136692065334, 0.56523074082494,
				0.6655332265813593, 0.6233315348448694, 0.8469854791062077, 0.6200897261263948,
				0.32845005469628846, 0.6434132338115802, 0.7292210528417872, 0.7091825768192053,
				1.0279287018963776, 0.7079686161066275,
			},
			wantProb: 0.76823807517479292,
		},
		{
			name: "nan_abuse_default_left",
			features: [Tier1NumFeatures]float64{
				math.NaN(), 0.7745986239467952, 0.9908358292658147, math.NaN(),
				0.8136940658263182, 275.1135353140555, math.NaN(), 0.7760580998718992,
				0.7566641178721013, math.NaN(), 0.6415632511002207, 0.8477538839862101,
				math.NaN(), 0.811239061784934, 0.9558880414451091, math.NaN(),
				0.7645729546651026, 0.8283066445116827, math.NaN(), 1.0147215670891125,
				0.9362880202419721, math.NaN(),
			},
			wantProb: 0.67834327585257703,
		},
		{
			name: "nan_benign_default_left",
			features: [Tier1NumFeatures]float64{
				math.NaN(), 0.2237735602332278, math.NaN(), 0.05539421456115454,
				math.NaN(), 19.02622573530542, math.NaN(), 0.2021852145523443,
				math.NaN(), 0.17606443725269758, math.NaN(), 0.21792756349563164,
				math.NaN(), 0.33591875752404365, math.NaN(), 0.23568710591495096,
				math.NaN(), 0.08112369456771491, math.NaN(), 0.10734240585944752,
				math.NaN(), 0.062331385244369125,
			},
			wantProb: 0.34905674278656906,
		},
	}

	for _, tc := range cases {
		got := model.PredictProb(&tc.features)
		if math.Abs(got-tc.wantProb) > 1e-12 {
			t.Errorf("%s: PredictProb = %.17g, want %.17g (diff=%g)", tc.name, got, tc.wantProb, math.Abs(got-tc.wantProb))
		}
		gotSlice, err := model.PredictProbSlice(tc.features[:])
		if err != nil {
			t.Fatalf("%s: PredictProbSlice error: %v", tc.name, err)
		}
		if math.Abs(gotSlice-tc.wantProb) > 1e-12 {
			t.Errorf("%s: PredictProbSlice = %.17g, want %.17g", tc.name, gotSlice, tc.wantProb)
		}
	}

	// Verify LightGBM missing_type="None" behavior on negative threshold + NaN (maps NaN -> 0.0)
	const negThrJSON = `{"objective":"binary sigmoid:1","average_output":false,"tree_info":[{"tree_index":0,"tree_structure":{"split_feature":0,"threshold":-0.5096922936703828,"decision_type":"<=","default_left":true,"missing_type":"None","left_child":{"leaf_value":-0.6057641881161495},"right_child":{"split_feature":4,"threshold":1.148536755887479,"decision_type":"<=","default_left":true,"missing_type":"None","left_child":{"leaf_value":-1.1073315921863058},"right_child":{"leaf_value":-1.082253221982798}}}},{"tree_index":1,"tree_structure":{"split_feature":0,"threshold":-0.5096922936703828,"decision_type":"<=","default_left":true,"missing_type":"None","left_child":{"leaf_value":0.2832652316667987},"right_child":{"split_feature":21,"threshold":-0.9700178032299985,"decision_type":"<=","default_left":true,"missing_type":"None","left_child":{"leaf_value":-0.10643806383123189},"right_child":{"split_feature":4,"threshold":0.9961030213673864,"decision_type":"<=","default_left":true,"missing_type":"None","left_child":{"leaf_value":-0.13304395212131293},"right_child":{"leaf_value":-0.13375858230075283}}}}},{"tree_index":2,"tree_structure":{"split_feature":0,"threshold":-0.48650142079193714,"decision_type":"<=","default_left":true,"missing_type":"None","left_child":{"leaf_value":0.24186165905168724},"right_child":{"split_feature":21,"threshold":-0.9259571419574731,"decision_type":"<=","default_left":true,"missing_type":"None","left_child":{"leaf_value":-0.12967219871818084},"right_child":{"split_feature":4,"threshold":0.9961030213673864,"decision_type":"<=","default_left":true,"missing_type":"None","left_child":{"leaf_value":-0.12892756316524628},"right_child":{"leaf_value":-0.12953215836204654}}}}}]}`
	negModel, err := LoadGBDTFromJSON([]byte(negThrJSON))
	if err != nil {
		t.Fatalf("LoadGBDTFromJSON negThrJSON failed: %v", err)
	}
	var negFeat [Tier1NumFeatures]float64
	negFeat[0] = math.NaN()
	gotNeg := negModel.PredictProb(&negFeat)
	wantNeg := 0.202732463237499
	if math.Abs(gotNeg-wantNeg) > 1e-12 {
		t.Fatalf("negThr NaN with missing_type=None: got %.17g, want %.17g", gotNeg, wantNeg)
	}
}

func makeBenignDevSketch() (VMSketch, HostCgroupStats, ASNStats) {
	var sk VMSketch
	sk.EgressBytesEWMA = 42_000 << EWMAFPShift
	sk.IngressBytesEWMA = 280_000 << EWMAFPShift
	sk.EgressPktsEWMA = 140 << EWMAFPShift
	sk.IngressPktsEWMA = 320 << EWMAFPShift
	sk.SmallEgressPktsEWMA = 35 << EWMAFPShift
	sk.IATMeanUSEWMA = 45_000
	sk.IATVarUSEWMA = 4_250_000_000 // std ~65.2ms, cv ~1.45
	sk.SynCnt = 21
	sk.SynAckCnt = 20
	sk.RstCnt = 0
	sk.RawIPConns = 1
	sk.DNSPrecededConns = 24
	sk.ActiveTCPUDPConns = 24
	sk.MaxBucketLevel = 48
	for i := uint32(0); i < 16; i++ {
		HLLUpdate(&sk.HLLDstIPPort, 0x68100000+i, 443)
	}

	host := HostCgroupStats{
		CPUUtilMean:        0.28,
		MemRatio:           0.40,
		InteractiveIORatio: 0.65,
		WindowDurationMS:   10_000,
		DstPortEntropy:     0.45,
		TLSClusterState:    TLSClusterKnownBenign,
	}
	asn := ASNStats{
		TrustedASNCDNCount: 23,
		NeutralASNCount:    2,
		UniqueDstASNs:      4,
		DNSQueries:         22,
		DNSNXDomain:        0,
	}
	return sk, host, asn
}

func makeCryptojackerSketch() (VMSketch, HostCgroupStats, ASNStats) {
	var sk VMSketch
	sk.EgressBytesEWMA = 8_400 << EWMAFPShift
	sk.IngressBytesEWMA = 6_400 << EWMAFPShift
	sk.EgressPktsEWMA = 100 << EWMAFPShift
	sk.IngressPktsEWMA = 80 << EWMAFPShift
	sk.SmallEgressPktsEWMA = 92 << EWMAFPShift
	sk.IATMeanUSEWMA = 500_000
	sk.IATVarUSEWMA = 900_000_000 // std=30ms, cv=0.06
	sk.SynCnt = 5
	sk.SynAckCnt = 5
	sk.RawIPConns = 18
	sk.DNSPrecededConns = 2
	sk.ActiveTCPUDPConns = 6
	sk.MaxBucketLevel = 20
	HLLUpdate(&sk.HLLDstIPPort, 0x2D370102, 3333)

	host := HostCgroupStats{
		CPUUtilMean:             0.96,
		MemRatio:                0.60,
		InteractiveIORatio:      0.01,
		WindowDurationMS:        10_000,
		TLSNonstandardPortRatio: 1.0,
		TLSClusterState:         TLSClusterKnownMalicious,
	}
	asn := ASNStats{
		BadASNCount:         10,
		KnownMiningPoolHits: 3,
		UniqueDstASNs:       1,
		DNSQueries:          1,
	}
	return sk, host, asn
}

func makeDDoSFloodSketch() (VMSketch, HostCgroupStats, ASNStats) {
	var sk VMSketch
	sk.EgressBytesEWMA = 120_000 << EWMAFPShift
	sk.IngressBytesEWMA = 1_200 << EWMAFPShift
	sk.EgressPktsEWMA = 2_000 << EWMAFPShift
	sk.IngressPktsEWMA = 20 << EWMAFPShift
	sk.SmallEgressPktsEWMA = 1_900 << EWMAFPShift
	sk.IATMeanUSEWMA = 5_000
	sk.IATVarUSEWMA = 100_000
	sk.SynCnt = 1800
	sk.SynAckCnt = 10
	sk.RstCnt = 120
	sk.ICMPUnreachCnt = 60
	sk.RawIPConns = 1800
	sk.LeakyBucketOverflows = 6
	sk.MaxBucketLevel = 2400
	sk.ActiveTCPUDPConns = 400
	for i := uint32(0); i < 5; i++ {
		HLLUpdate(&sk.HLLDstIPPort, 0xCB007101, uint16(80+i))
	}

	host := HostCgroupStats{
		CPUUtilMean:        0.55,
		InteractiveIORatio: 0.02,
		WindowDurationMS:   10_000,
	}
	asn := ASNStats{
		BadASNCount:   50,
		UniqueDstASNs: 2,
	}
	return sk, host, asn
}

func TestAccountPriorsAndFourBandEMADegradation(t *testing.T) {
	if got := PriorFromTenant(nil); got != 0.50 {
		t.Fatalf("nil prior = %v, want 0.50", got)
	}
	if got := PriorFromTenant(&TenantContext{PlanTier: "anonymous", AccountAgeBucket: "lt_1h", PriorCleanWindowsBucket: "0"}); got != 0.50 {
		t.Fatalf("anonymous prior = %v, want 0.50", got)
	}
	if got := PriorFromTenant(&TenantContext{PlanTier: "free", AccountAgeBucket: "1d_7d", PriorCleanWindowsBucket: "11_100"}); got != 0.70 {
		t.Fatalf("established free prior = %v, want 0.70", got)
	}
	if got := PriorFromTenant(&TenantContext{PlanTier: "pro", AccountAgeBucket: "gt_30d", PriorCleanWindowsBucket: "gt_100"}); got != 0.85 {
		t.Fatalf("established pro prior = %v, want 0.85", got)
	}

	// Build a synthetic 50-tree GBDT JSON where high periodicity/small_pkt/raw_ip/cpu yields high abuse prob
	model, err := LoadGBDTFromJSON([]byte(buildSynthetic50TreeJSON()))
	if err != nil {
		t.Fatalf("buildSynthetic50TreeJSON load error: %v", err)
	}
	scorer := NewTier1Scorer(model)
	tracker, err := NewTrustTracker(scorer, 0.70, 3)
	if err != nil {
		t.Fatalf("NewTrustTracker error: %v", err)
	}

	// 1. Benign developer workload stays in FullEgress (T_t > 0.7)
	bSk, bHost, bASN := makeBenignDevSketch()
	proTenant := &TenantContext{PlanTier: "pro", AccountAgeBucket: "gt_30d", PriorCleanWindowsBucket: "gt_100"}
	var upd TrustUpdate
	for w := 0; w < 8; w++ {
		tracker.UpdateFromSketch("vm_benign_dev", int64(w)*10_000_000_000, &bSk, &bHost, &bASN, proTenant, &upd)
		if upd.Band != FullEgress {
			t.Fatalf("benign dev window %d fell out of FullEgress: band=%s T_t=%.4f", w, upd.Band, upd.TrustEMATt)
		}
		if upd.Tier2Escalated || upd.SafetyFuseTripped {
			t.Fatalf("benign dev window %d falsely escalated/tripped", w)
		}
	}

	// 2. Cryptojacker starting from established pro (0.85) degrades across bands to CutAndEscalate
	mSk, mHost, mASN := makeCryptojackerSketch()
	seenBands := map[EnforcementBand]bool{}
	for w := 0; w < 12; w++ {
		tracker.UpdateFromSketch("vm_miner", int64(w)*10_000_000_000, &mSk, &mHost, &mASN, proTenant, &upd)
		seenBands[upd.Band] = true
	}
	if !seenBands[ThrottleWebOnly] || !seenBands[CuratedAllowlist] || !seenBands[CutAndEscalate] {
		t.Fatalf("expected graduated degradation across bands, saw: %+v (final T_t=%.4f)", seenBands, upd.TrustEMATt)
	}
	if !upd.Tier2Escalated || upd.TrustEMATt > 0.2 {
		t.Fatalf("expected final Tier2 escalation with T_t <= 0.2, got T_t=%.4f escalated=%v", upd.TrustEMATt, upd.Tier2Escalated)
	}

	// 3. DDoS flood trips leaky-bucket safety fuse immediately and cuts egress
	dSk, dHost, dASN := makeDDoSFloodSketch()
	anonTenant := &TenantContext{PlanTier: "anonymous", AccountAgeBucket: "lt_1h", PriorCleanWindowsBucket: "0"}
	for w := 0; w < 6; w++ {
		tracker.UpdateFromSketch("vm_ddos", int64(w)*10_000_000_000, &dSk, &dHost, &dASN, anonTenant, &upd)
		if !upd.SafetyFuseTripped {
			t.Fatalf("ddos window %d did not trip leaky-bucket safety fuse", w)
		}
		if (upd.BarredMask & BarredDstIPFlood) == 0 {
			t.Fatalf("expected BarredDstIPFlood when safety fuse trips")
		}
	}
	if upd.Band != CutAndEscalate || !upd.Tier2Escalated {
		t.Fatalf("ddos VM expected CutAndEscalate, got %s (T_t=%.4f)", upd.Band, upd.TrustEMATt)
	}
}

func TestDaemonPollingAndEscalation(t *testing.T) {
	// Config validation enforces 5-15s polling bounds
	badCfg := DaemonConfig{PollInterval: 2 * time.Second}
	if err := badCfg.Validate(); err == nil {
		t.Fatalf("expected error for PollInterval < 5s")
	}
	badCfg.PollInterval = 20 * time.Second
	if err := badCfg.Validate(); err == nil {
		t.Fatalf("expected error for PollInterval > 15s")
	}

	model, err := LoadGBDTFromJSON([]byte(buildSynthetic50TreeJSON()))
	if err != nil {
		t.Fatalf("load model: %v", err)
	}
	tracker, _ := NewTrustTracker(NewTier1Scorer(model), 0.70, 3)

	bSk, bHost, bASN := makeBenignDevSketch()
	dSk, dHost, dASN := makeDDoSFloodSketch()

	var bRaw, dRaw [VMSketchSize]byte
	_ = bSk.Encode(bRaw[:])
	_ = dSk.Encode(dRaw[:])

	src := NewMockSketchSource(
		VMSketchSample{
			VMID:      "vm_dev_01",
			RawSketch: bRaw,
			Host:      bHost,
			ASN:       bASN,
			Tenant:    &TenantContext{PlanTier: "pro", AccountAgeBucket: "gt_30d", PriorCleanWindowsBucket: "gt_100"},
		},
		VMSketchSample{
			VMID:      "vm_ddos_99",
			RawSketch: dRaw,
			Host:      dHost,
			ASN:       dASN,
			Tenant:    &TenantContext{PlanTier: "anonymous", AccountAgeBucket: "lt_1h", PriorCleanWindowsBucket: "0"},
		},
	)
	writer := NewInMemoryPolicyWriter()
	tier2 := NewMemoryTier2Sink()

	d, err := NewDaemon(DefaultDaemonConfig(), src, writer, tier2, tracker)
	if err != nil {
		t.Fatalf("NewDaemon failed: %v", err)
	}

	ctx := context.Background()
	for tick := 0; tick < 6; tick++ {
		summary, err := d.RunOnce(ctx)
		if err != nil {
			t.Fatalf("RunOnce tick %d failed: %v", tick, err)
		}
		if summary.VMsPolled != 2 {
			t.Fatalf("VMsPolled = %d, want 2", summary.VMsPolled)
		}
	}

	devPol, ok := writer.Get("vm_dev_01")
	if !ok || devPol.Band != FullEgress {
		t.Fatalf("vm_dev_01 expected FullEgress policy, got ok=%v pol=%+v", ok, devPol)
	}
	ddosPol, ok := writer.Get("vm_ddos_99")
	if !ok || ddosPol.Band != CutAndEscalate || !ddosPol.SafetyFuseTripped {
		t.Fatalf("vm_ddos_99 expected CutAndEscalate + SafetyFuse, got ok=%v pol=%+v", ok, ddosPol)
	}
	abi := ddosPol.ToABI()
	if abi.Band != uint32(CutAndEscalate) || abi.BucketThreshold != 64 {
		t.Fatalf("unexpected VMPolicyABI: %+v", abi)
	}

	escalations := tier2.Snapshot()
	if len(escalations) == 0 {
		t.Fatalf("expected Tier 2 escalation events for vm_ddos_99")
	}
	for _, ev := range escalations {
		if ev.VMID != "vm_ddos_99" || ev.TrustEMATt > 0.2 {
			t.Fatalf("unexpected escalation event: %+v", ev)
		}
	}

	// Test Daemon.Run stops cleanly on context cancellation after initial RunOnce
	runCtx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := d.Run(runCtx); err != context.Canceled {
		t.Fatalf("Daemon.Run returned %v, want context.Canceled", err)
	}
}

func TestZeroAllocHotPath(t *testing.T) {
	model, err := LoadGBDTFromJSON([]byte(buildSynthetic50TreeJSON()))
	if err != nil {
		t.Fatalf("load model: %v", err)
	}
	scorer := NewTier1Scorer(model)
	tracker, _ := NewTrustTracker(scorer, 0.70, 3)

	sk, host, asn := makeBenignDevSketch()
	var raw [VMSketchSize]byte
	_ = sk.Encode(raw[:])

	var decoded VMSketch
	var feat [Tier1NumFeatures]float64
	var hIn HeuristicInput
	var sRes ScoringResult
	var upd TrustUpdate

	// Warm up map entry for vm_hot
	ProjectFeatures(&sk, &host, &asn, &feat, &hIn)
	tracker.UpdateFromInput("vm_hot", 1000, &hIn, nil, &upd)

	allocsDecode := testing.AllocsPerRun(100, func() {
		if err := DecodeVMSketchInto(raw[:], &decoded); err != nil {
			t.Fatal(err)
		}
	})
	if allocsDecode != 0 {
		t.Errorf("DecodeVMSketchInto allocs = %v, want 0", allocsDecode)
	}

	allocsProj := testing.AllocsPerRun(100, func() {
		ProjectFeatures(&decoded, &host, &asn, &feat, &hIn)
	})
	if allocsProj != 0 {
		t.Errorf("ProjectFeatures allocs = %v, want 0", allocsProj)
	}

	allocsGBDT := testing.AllocsPerRun(100, func() {
		_ = model.PredictProb(&feat)
	})
	if allocsGBDT != 0 {
		t.Errorf("GBDTModel.PredictProb allocs = %v, want 0", allocsGBDT)
	}

	allocsScore := testing.AllocsPerRun(100, func() {
		scorer.Score(&hIn, &sRes)
	})
	if allocsScore != 0 {
		t.Errorf("Tier1Scorer.Score allocs = %v, want 0", allocsScore)
	}

	allocsTrust := testing.AllocsPerRun(100, func() {
		tracker.UpdateFromInput("vm_hot", 2000, &hIn, nil, &upd)
	})
	if allocsTrust != 0 {
		t.Errorf("TrustTracker.UpdateFromInput allocs = %v, want 0", allocsTrust)
	}
}

func TestTrustTrackerBoundedLRUAndHardening(t *testing.T) {
	// 1. Bounded LRU eviction prevents OOM under ephemeral VM churn
	tracker, err := NewTrustTrackerWithMaxVMs(nil, 0.70, 3, 3)
	if err != nil {
		t.Fatalf("NewTrustTrackerWithMaxVMs: %v", err)
	}
	sk, host, asn := makeBenignDevSketch()
	var upd TrustUpdate
	for i := 0; i < 20; i++ {
		vm := fmt.Sprintf("vm_churn_%02d", i)
		tracker.UpdateFromSketch(vm, int64(i)*1000, &sk, &host, &asn, nil, &upd)
	}
	if tracker.Len() != 3 {
		t.Fatalf("tracker.Len() = %d, want 3", tracker.Len())
	}
	if _, ok := tracker.GetState("vm_churn_00"); ok {
		t.Fatalf("expected vm_churn_00 to be LRU-evicted")
	}
	for _, kept := range []string{"vm_churn_17", "vm_churn_18", "vm_churn_19"} {
		if _, ok := tracker.GetState(kept); !ok {
			t.Fatalf("expected %s to remain in LRU cache", kept)
		}
	}
	if evicted := tracker.EvictStale(1500, 19000); evicted != 1 {
		t.Fatalf("EvictStale = %d, want 1 (vm_churn_17 @ 17000)", evicted)
	}

	// 2. NaN inputs must never poison EMA trust state
	var nanIn HeuristicInput
	nanIn.Features[0] = math.NaN()
	nanIn.Features[19] = math.NaN()
	tracker.UpdateFromInput("vm_nan", 1000, &nanIn, nil, &upd)
	if math.IsNaN(upd.TrustEMATt) || math.IsInf(upd.TrustEMATt, 0) {
		t.Fatalf("NaN poisoned TrustEMATt: %v", upd.TrustEMATt)
	}

	// 3. sigmoid:2 scale check
	const sig2JSON = `{"objective":"binary sigmoid:2","tree_info":[{"tree_index":0,"tree_structure":{"leaf_value":0.5}}]}`
	sigModel, err := LoadGBDTFromJSON([]byte(sig2JSON))
	if err != nil {
		t.Fatalf("LoadGBDTFromJSON sigmoid:2: %v", err)
	}
	var zeros [Tier1NumFeatures]float64
	if got, want := sigModel.PredictProb(&zeros), Sigmoid(1.0); math.Abs(got-want) > 1e-12 {
		t.Fatalf("sigmoid:2 prob = %v, want %v", got, want)
	}

	// 4. MaxTreeDepth guard rejects excessively deep JSON
	deepNode := `{"leaf_value":0.1}`
	for d := 0; d < MaxTreeDepth+2; d++ {
		deepNode = fmt.Sprintf(`{"split_feature":0,"threshold":0.5,"left_child":%s,"right_child":{"leaf_value":0.0}}`, deepNode)
	}
	deepJSON := fmt.Sprintf(`{"objective":"binary sigmoid:1","tree_info":[{"tree_index":0,"tree_structure":%s}]}`, deepNode)
	if _, err := LoadGBDTFromJSON([]byte(deepJSON)); err == nil {
		t.Fatalf("expected error for tree depth > %d", MaxTreeDepth)
	}
}

func TestAsymmetricEMABurstInterleavingAndSafetyFuseClamp(t *testing.T) {
	model, err := LoadGBDTFromJSON([]byte(buildSynthetic50TreeJSON()))
	if err != nil {
		t.Fatalf("load model: %v", err)
	}
	tracker, err := NewTrustTracker(NewTier1Scorer(model), 0.70, 3)
	if err != nil {
		t.Fatalf("NewTrustTracker: %v", err)
	}
	if tracker.AlphaDown() != 0.50 || tracker.AlphaUp() != 0.90 {
		t.Fatalf("expected asymmetric alphaDown=0.50 alphaUp=0.90, got %v/%v", tracker.AlphaDown(), tracker.AlphaUp())
	}

	proTenant := &TenantContext{PlanTier: "pro", AccountAgeBucket: "gt_30d", PriorCleanWindowsBucket: "gt_100"}
	bSk, bHost, bASN := makeBenignDevSketch()
	mSk, mHost, mASN := makeCryptojackerSketch()
	dSk, dHost, dASN := makeDDoSFloodSketch()

	// 1. Severe safety fuse immediately clamps T_t <= 0.40 on first burst from T_0 = 0.85
	var upd TrustUpdate
	tracker.UpdateFromSketch("vm_fuse_clamp", 1000, &dSk, &dHost, &dASN, proTenant, &upd)
	if !upd.SafetyFuseTripped || upd.TrustEMATt > 0.40 || upd.Band < CuratedAllowlist {
		t.Fatalf("expected immediate clamp T_t <= 0.40 (CuratedAllowlist+) on safety fuse, got T_t=%.4f band=%s fuse=%v",
			upd.TrustEMATt, upd.Band, upd.SafetyFuseTripped)
	}

	// 2. 1-abuse + 2-idle interleaving (without leaky bucket overflow) CANNOT keep returning to FullEgress
	for cycle := 0; cycle < 4; cycle++ {
		baseTS := int64(cycle*3) * 10_000_000_000
		tracker.UpdateFromSketch("vm_interleave", baseTS, &mSk, &mHost, &mASN, proTenant, &upd)
		if upd.Band == FullEgress {
			t.Fatalf("cycle %d abuse window stayed in FullEgress (T_t=%.4f)", cycle, upd.TrustEMATt)
		}
		for idle := 1; idle <= 2; idle++ {
			tracker.UpdateFromSketch("vm_interleave", baseTS+int64(idle)*10_000_000_000, &bSk, &bHost, &bASN, proTenant, &upd)
			if upd.Band == FullEgress {
				t.Fatalf("cycle %d idle %d recovered back to FullEgress (T_t=%.4f)", cycle, idle, upd.TrustEMATt)
			}
		}
	}
}

// buildSynthetic50TreeJSON creates a realistic 50-tree depth-5 LightGBM dump_model() JSON
// (31 nodes / 16 leaves per tree) for parity, integration, and sub-10us benchmarking.
func buildSynthetic50TreeJSON() string {
	type node map[string]any
	makeLeaf := func(v float64) node {
		return node{"leaf_value": v}
	}
	// Depth-4 balanced tree (15 splits, 16 leaves) using diverse Tier 1 features.
	buildTree := func(idx int) node {
		sign := 1.0
		if idx%2 == 1 {
			sign = 0.85
		}
		// Features used: 4 (periodicity), 2 (small_pkt), 16 (raw_ip), 19 (cpu), 21 (interactive), 10 (bucket), 5 (pairs), 7 (syn_ack)
		return node{
			"split_feature": 4,
			"threshold":     0.45,
			"decision_type": "<=",
			"default_left":  true,
			"left_child": node{
				"split_feature": 10,
				"threshold":     0.75,
				"decision_type": "<=",
				"default_left":  true,
				"left_child": node{
					"split_feature": 5,
					"threshold":     120.0,
					"decision_type": "<=",
					"default_left":  true,
					"left_child": node{
						"split_feature": 16,
						"threshold":     0.5,
						"decision_type": "<=",
						"default_left":  true,
						"left_child":    makeLeaf(-0.09 * sign),
						"right_child":   makeLeaf(0.04 * sign),
					},
					"right_child": node{
						"split_feature": 8,
						"threshold":     0.35,
						"decision_type": "<=",
						"default_left":  true,
						"left_child":    makeLeaf(-0.02 * sign),
						"right_child":   makeLeaf(0.08 * sign),
					},
				},
				"right_child": node{
					"split_feature": 7,
					"threshold":     5.0,
					"decision_type": "<=",
					"default_left":  true,
					"left_child": node{
						"split_feature": 11,
						"threshold":     1.0,
						"decision_type": "<=",
						"default_left":  true,
						"left_child":    makeLeaf(0.03 * sign),
						"right_child":   makeLeaf(0.09 * sign),
					},
					"right_child": node{
						"split_feature": 18,
						"threshold":     0.2,
						"decision_type": "<=",
						"default_left":  true,
						"left_child":    makeLeaf(0.06 * sign),
						"right_child":   makeLeaf(0.11 * sign),
					},
				},
			},
			"right_child": node{
				"split_feature": 2,
				"threshold":     0.6,
				"decision_type": "<=",
				"default_left":  true,
				"left_child": node{
					"split_feature": 19,
					"threshold":     0.7,
					"decision_type": "<=",
					"default_left":  true,
					"left_child": node{
						"split_feature": 21,
						"threshold":     0.3,
						"decision_type": "<=",
						"default_left":  true,
						"left_child":    makeLeaf(0.02 * sign),
						"right_child":   makeLeaf(-0.04 * sign),
					},
					"right_child": node{
						"split_feature": 17,
						"threshold":     0.3,
						"decision_type": "<=",
						"default_left":  true,
						"left_child":    makeLeaf(0.07 * sign),
						"right_child":   makeLeaf(-0.01 * sign),
					},
				},
				"right_child": node{
					"split_feature": 16,
					"threshold":     0.4,
					"decision_type": "<=",
					"default_left":  true,
					"left_child": node{
						"split_feature": 1,
						"threshold":     0.4,
						"decision_type": "<=",
						"default_left":  true,
						"left_child":    makeLeaf(0.05 * sign),
						"right_child":   makeLeaf(0.01 * sign),
					},
					"right_child": node{
						"split_feature": 21,
						"threshold":     0.15,
						"decision_type": "<=",
						"default_left":  true,
						"left_child":    makeLeaf(0.11 * sign),
						"right_child":   makeLeaf(0.04 * sign),
					},
				},
			},
		}
	}

	var b strings.Builder
	b.WriteString(`{"objective":"binary sigmoid:1","average_output":false,"tree_info":[`)
	for i := 0; i < 50; i++ {
		if i > 0 {
			b.WriteByte(',')
		}
		treeBytes, err := json.Marshal(buildTree(i))
		if err != nil {
			panic(err)
		}
		fmt.Fprintf(&b, `{"tree_index":%d,"tree_structure":%s}`, i, treeBytes)
	}
	b.WriteString(`]}`)
	return b.String()
}

func BenchmarkGBDT50TreesOnly(b *testing.B) {
	model, err := LoadGBDTFromJSON([]byte(buildSynthetic50TreeJSON()))
	if err != nil {
		b.Fatal(err)
	}
	sk, host, asn := makeCryptojackerSketch()
	var feat [Tier1NumFeatures]float64
	ProjectFeatures(&sk, &host, &asn, &feat, nil)

	b.ReportAllocs()
	b.ResetTimer()
	var sink float64
	for i := 0; i < b.N; i++ {
		sink += model.PredictProb(&feat)
	}
	if sink < 0 {
		b.Fatal("unreachable")
	}
}

func BenchmarkScoreVM_GBDT50Trees(b *testing.B) {
	model, err := LoadGBDTFromJSON([]byte(buildSynthetic50TreeJSON()))
	if err != nil {
		b.Fatal(err)
	}
	scorer := NewTier1Scorer(model)
	tracker, err := NewTrustTracker(scorer, 0.70, 3)
	if err != nil {
		b.Fatal(err)
	}

	sk, host, asn := makeBenignDevSketch()
	var raw [VMSketchSize]byte
	_ = sk.Encode(raw[:])

	var decoded VMSketch
	var feat [Tier1NumFeatures]float64
	var hIn HeuristicInput
	var upd TrustUpdate

	// Pre-populate VM entry so benchmark measures steady-state per-VM scoring + EMA update.
	_ = DecodeVMSketchInto(raw[:], &decoded)
	ProjectFeatures(&decoded, &host, &asn, &feat, &hIn)
	tracker.UpdateFromInput("vm_bench_01", 1000, &hIn, nil, &upd)

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := DecodeVMSketchInto(raw[:], &decoded); err != nil {
			b.Fatal(err)
		}
		ProjectFeatures(&decoded, &host, &asn, &feat, &hIn)
		tracker.UpdateFromInput("vm_bench_01", int64(i), &hIn, nil, &upd)
	}
}
