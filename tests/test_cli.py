"""End-to-end CLI smoke tests for ``python -m reo <command>``."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from reo.cli import _load_jsonl, main
from reo.collector import ALL_SCENARIOS, BENIGN_SCENARIOS, SandboxTrafficSimulator
from reo.schema import EnforcementBand

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli_subprocess(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "reo", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_help_subprocess() -> None:
    proc = _run_cli_subprocess("--help")
    assert proc.returncode == 0
    for cmd in ("simulate", "audit", "train", "bench"):
        assert cmd in proc.stdout


def test_cli_simulate_json_subprocess() -> None:
    proc = _run_cli_subprocess(
        "simulate",
        "--n-vms",
        "200",
        "--abuse-rate",
        "0.005",
        "--n-windows",
        "8",
        "--seed",
        "42",
        "--json",
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    payload: dict[str, Any] = json.loads(proc.stdout)

    assert payload["command"] == "simulate"
    assert payload["mode"] == "gbdt"

    fleet = payload["fleet"]
    assert fleet["n_vms"] == 200
    assert fleet["total_windows"] == 1600
    assert fleet["tier2_escalation_rate"] < 0.01
    assert fleet["tier2_under_1pct_target"] is True
    assert fleet["benign_escalated_vms"] == 0

    for band in EnforcementBand:
        assert band.value in fleet["band_distribution"]
        assert band.value in fleet["final_vm_band_distribution"]

    summaries = {cs["scenario"]: cs for cs in payload["case_study_summaries"]}
    assert set(summaries) == set(ALL_SCENARIOS)
    for scen in BENIGN_SCENARIOS:
        assert summaries[scen]["final_band"] == EnforcementBand.FULL_EGRESS.value
        assert summaries[scen]["tier2_escalated"] is False
    # Purpleurchin Stratum proxy & Netlify miner must escalate to Tier 2
    assert summaries["cryptojacking_purpleurchin_proxy"]["tier2_escalated"] is True
    assert summaries["cryptojacking_netlify_build_miner"]["tier2_escalated"] is True
    assert summaries["proxy_relay_railway_farm"]["final_band"] != EnforcementBand.FULL_EGRESS.value


def test_cli_audit_json_and_export_silver(tmp_path: Path) -> None:
    silver_path = tmp_path / "exports" / "silver_labels.jsonl"
    proc = _run_cli_subprocess(
        "audit",
        "--n-windows",
        "300",
        "--budget",
        "80",
        "--export-silver",
        str(silver_path),
        "--seed",
        "42",
        "--json",
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    payload: dict[str, Any] = json.loads(proc.stdout)

    assert payload["command"] == "audit"
    assert payload["total_pool_size"] == 300
    assert payload["total_sampled"] == 80
    assert payload["total_audited"] == 80
    assert set(payload["stratum_counts"].keys()) == {
        "HIGH_TRUST_ALLOWED",
        "MID_BAND_NEAR_THRESHOLD",
        "RESTRICTED_OR_CUT",
        "TIER2_NOVEL_CLUSTER",
    }
    assert len(payload["scorecards"]) >= 9
    assert payload["silver_label_count"] > 0
    assert payload["exported_silver_path"] == str(silver_path)
    assert silver_path.exists()

    lines = [ln for ln in silver_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == payload["silver_label_count"]
    first_rec = json.loads(lines[0])
    assert {"window", "label", "p_malicious", "abuse_category", "stratum", "sampling_weight"}.issubset(
        first_rec.keys()
    )


def test_cli_audit_from_jsonl_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sim = SandboxTrafficSimulator(seed=7)
    windows, _ = sim.generate_dataset(n_samples=120, abuse_ratio=0.15, seed=7)
    in_path = tmp_path / "windows.jsonl"
    in_path.write_text("\n".join(json.dumps(w) for w in windows) + "\n", encoding="utf-8")

    rc = main(["audit", "--input", str(in_path), "--budget", "40", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["total_pool_size"] == 120
    assert payload["total_audited"] == 40


def test_cli_train_json_and_export_lgb_json(tmp_path: Path) -> None:
    lgb_json_path = tmp_path / "models" / "tier1_lgbm.json"
    proc = _run_cli_subprocess(
        "train",
        "--n-samples",
        "500",
        "--abuse-ratio",
        "0.15",
        "--export-lgb-json",
        str(lgb_json_path),
        "--seed",
        "42",
        "--json",
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    payload: dict[str, Any] = json.loads(proc.stdout)

    assert payload["command"] == "train"
    assert payload["promoted"] is True
    assert payload["gate_failures"] == []
    assert payload["leakage_report"]["passed"] is True
    assert payload["temporal_gbdt_metrics"]["mcc"] >= 0.60
    assert payload["temporal_gbdt_metrics"]["benign_fpr"] <= 0.02
    assert payload["latency_benchmark"]["single_vm_us_p95"] <= 250.0
    assert len(payload["unseen_attack_results"]) >= 4
    assert payload["exported_lgb_json_path"] == str(lgb_json_path)

    assert lgb_json_path.exists()
    model_dump = json.loads(lgb_json_path.read_text(encoding="utf-8"))
    assert model_dump["objective"].startswith("binary")
    assert model_dump["max_feature_idx"] == 21
    assert len(model_dump["tree_info"]) == 40
    root = model_dump["tree_info"][0]["tree_structure"]
    assert "split_feature" in root or "leaf_value" in root


def test_cli_train_gate_failure_blocks_lgb_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocked_path = tmp_path / "should_not_exist.json"
    rc = main(
        [
            "train",
            "--n-samples",
            "300",
            "--max-latency-us",
            "0.001",
            "--export-lgb-json",
            str(blocked_path),
            "--json",
        ]
    )
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["promoted"] is False
    assert any("cpu_latency_above_gate" in f for f in payload["gate_failures"])
    assert payload["exported_lgb_json_path"] is None
    assert not blocked_path.exists()


def test_cli_bench_json_and_table(capsys: pytest.CaptureFixture[str]) -> None:
    proc = _run_cli_subprocess(
        "bench",
        "--mode",
        "all",
        "--n-iterations",
        "100",
        "--batch-size",
        "64",
        "--json",
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    payload: dict[str, Any] = json.loads(proc.stdout)

    assert payload["command"] == "bench"
    assert set(payload["results"].keys()) == {"heuristic_only", "cold_start", "gbdt"}
    for mode_metrics in payload["results"].values():
        assert mode_metrics["single_vm_us_mean"] > 0.0
        assert mode_metrics["single_vm_us_median"] > 0.0
        assert mode_metrics["single_vm_us_p95"] > 0.0
        assert mode_metrics["batch_us_per_vm"] > 0.0
        assert mode_metrics["single_vms_per_sec_core"] > 0.0
        assert mode_metrics["batch_vms_per_sec_core"] > 0.0
    assert payload["primary"]["mode"] == "gbdt"

    # Also verify plain-text table rendering path
    rc = main(["bench", "--mode", "gbdt", "--n-iterations", "50", "--batch-size", "32"])
    assert rc == 0
    table_out = capsys.readouterr().out
    assert "Reo Tier 1 CPU Latency Benchmark" in table_out
    assert "gbdt" in table_out


def test_cli_jsonl_rejects_non_finite_constants_and_bounds(tmp_path: Path) -> None:
    nan_path = tmp_path / "nan.jsonl"
    nan_path.write_text('{"x": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        _load_jsonl(nan_path)

    inf_path = tmp_path / "inf.jsonl"
    inf_path.write_text('{"x": Infinity}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        _load_jsonl(inf_path)

    big_line_path = tmp_path / "oversized_line.jsonl"
    big_line_path.write_text('{"pad": "' + ("a" * 2048) + '"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="max_line_bytes"):
        _load_jsonl(big_line_path, max_line_bytes=1024)

    many_path = tmp_path / "many.jsonl"
    many_path.write_text('{"a": 1}\n{"a": 2}\n{"a": 3}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="max_records"):
        _load_jsonl(many_path, max_records=2)


def test_cli_audit_and_train_validate_input_window_schema(tmp_path: Path) -> None:
    bad_win_path = tmp_path / "bad_window.jsonl"
    bad_win_path.write_text(
        json.dumps({"window": {"envelope": {"vm_id": "vm-bad"}}, "label": 0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(jsonschema.ValidationError):
        main(["audit", "--input", str(bad_win_path), "--json"])

    with pytest.raises(jsonschema.ValidationError):
        main(["train", "--input", str(bad_win_path), "--json"])

    nan_win_path = tmp_path / "nan_window.jsonl"
    sim = SandboxTrafficSimulator(seed=13)
    wins, _ = sim.generate_dataset(n_samples=2, abuse_ratio=0.0, seed=13)
    raw_line = json.dumps(wins[0]).replace('"egress_pkt_len_median":', '"egress_pkt_len_median": NaN, "_orig":')
    nan_win_path.write_text(raw_line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        main(["audit", "--input", str(nan_win_path), "--json"])
