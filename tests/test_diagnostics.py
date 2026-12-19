"""Comprehensive unit and integration test suite for TrajAudit.diagnostics."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
import utils
from TrajAudit.diagnostics import (
    IsotonicCalibrator,
    OnlineCusumDetector,
    PlattCalibrator,
    TemperatureScaler,
    apply_ssf_to_steps,
    audit_ssf_corpus,
    audit_ssf_instance,
    auroc,
    brier_score,
    compute_causal_signals,
    evaluate_calibration,
    evaluate_run_directory,
    extract_trace_features,
    generate_html_report,
    mcnemar_exact_test,
    risk_coverage_curve,
    run_online_cusum,
    uniform_ece,
)
from TrajAudit.diagnostics.__main__ import main as diagnostics_cli_main
from TrajAudit.diagnostics._io import (
    NormalizedInstance,
    NormalizedStep,
    RunRecord,
    load_dataset_instances,
    load_run_directory,
)


def _make_rootse_instance(
    observations: list[str],
    gt_step: int = 1,
    agent: str = "swe-agent",
    language: str = "python",
    iid: str = "inst-0",
) -> NormalizedInstance:
    steps = [
        NormalizedStep(
            index=i,
            thought=f"thought {i}",
            action=f"cmd_{i}",
            observation=obs,
            agent=agent,
        )
        for i, obs in enumerate(observations)
    ]
    return NormalizedInstance(
        instance_id=iid,
        benchmark="rootse",
        agent=agent,
        model="test-model",
        language=language,
        ground_truth_step=gt_step,
        steps=steps,
    )


def test_rootse_and_who_and_when_schema_parsing(tmp_path: Path) -> None:
    # 1) RootSE layout with malformed CSV row + missing optional fields + JSONL dataset
    rootse_run = tmp_path / "rootse_run"
    rootse_run.mkdir()
    (rootse_run / "result.csv").write_text(
        "agent,model,instance_id,failure_id,failure_reason,tokens\n"
        "swe-agent,m1,swe-agent_m1_inst_a,2,bad logic,15000\n"
        ",,,,\n"
        "swe-agent,m1,swe-agent_m1_inst_b,not_an_int,parse fail,0\n",
        encoding="utf-8",
    )
    (rootse_run / "eval_tolerance_0.json").write_text(
        json.dumps([{"instance_id": "inst_b", "ground_truth_failure_id": "1"}, {"success_rate": "0.5", "total_cases": "2"}]),
        encoding="utf-8",
    )
    (rootse_run / "swe-agent_m1_inst_a.traj").write_text(
        json.dumps([{"action": "view_observation 1", "thought": "checking step 1", "observation": "ok", "query": []}]),
        encoding="utf-8",
    )
    jsonl_path = tmp_path / "rootse.jsonl"
    jsonl_path.write_text(
        json.dumps(
            {
                "instance_id": "inst_a",
                "agent": "swe-agent",
                "model": "m1",
                "repo_language": "python",
                "failure_id": "2",
                "original_traj": [
                    {"index": "0", "action": "ls", "observation": "a.py"},
                    {"index": "1", "action": "cat a.py", "observation": "def f(): pass"},
                    {"index": "2", "action": "pytest", "observation": "AssertionError"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ds_map = load_dataset_instances(jsonl_path)
    assert "swe-agent_m1_inst_a" in ds_map

    recs, loaded_inst = load_run_directory(rootse_run, dataset_path=jsonl_path)
    assert len(recs) == 2
    assert recs[0].instance_id == "inst_a"
    assert recs[0].ground_truth_step == 2
    assert recs[0].predicted_step == 2
    assert recs[1].predicted_step == -1
    assert recs[1].ground_truth_step == 1
    assert "inst_a" in loaded_inst

    # 2) Who&When layout with eval.json + missing .traj
    ww_run = tmp_path / "ww_run"
    ww_run.mkdir()
    (ww_run / "result.csv").write_text(
        "subset,instance_id,failure_id,predicted_agent,step_agent,failure_reason,stage,tokens\n"
        "hand_crafted,7,4,WebSurfer,WebSurfer,missed element,Information Seeking,12000\n",
        encoding="utf-8",
    )
    (ww_run / "eval.json").write_text(
        json.dumps(
            [
                {
                    "instance_id": "7",
                    "ground_truth_failure_id": 4,
                    "ground_truth_agent": "WebSurfer",
                    "forecast_failure_id": 4,
                    "forecast_agent": "WebSurfer",
                    "forecast_reason": "missed element",
                    "tokens": 12000,
                }
            ]
        ),
        encoding="utf-8",
    )
    ww_recs, _ = load_run_directory(ww_run)
    assert len(ww_recs) == 1
    assert ww_recs[0].benchmark == "who_and_when"
    assert ww_recs[0].ground_truth_agent == "WebSurfer"
    assert ww_recs[0].predicted_step == 4


def test_ssf_overfolding_and_upstream_parity() -> None:
    # Step 0: short no-keyword -> folded
    # Step 1 (GT): short with keyword "error" -> retained (not over-folded)
    # Step 2: diff patch > 300 chars -> retained
    # Step 3: > 300 chars without diff header -> folded
    long_patch = "--- a/foo.py\n+++ b/foo.py\n@@ -1,2 +1,2 @@\n" + ("+x = 1\n" * 60)
    inst1 = _make_rootse_instance(
        observations=[
            "File updated successfully.",
            "ValueError: bad config",
            long_patch,
            "plain output " * 40,
        ],
        gt_step=1,
    )
    aud1 = audit_ssf_instance(inst1)
    assert aud1.folded_flags == [True, False, False, True]
    assert aud1.overfolded_at_0 is False
    assert aud1.overfolded_at_pm1 is True  # step 0 is within +-1 of step 1
    assert 0.0 <= aud1.char_compression_ratio <= 1.0
    assert 0.0 <= aud1.token_compression_ratio <= 1.0

    # Verify exact parity with utils.fold_traj
    prev_flag = config.WITH_CONTEXT_AWARE_TRUNCATION
    try:
        config.WITH_CONTEXT_AWARE_TRUNCATION = True
        upstream_folded = utils.fold_traj(
            [json.dumps({"observation": s.observation}, ensure_ascii=False) for s in inst1.steps],
            ["observation"],
        )
        diag_folded, _, _ = apply_ssf_to_steps(inst1)
        for uf, df in zip(upstream_folded, diag_folded):
            assert json.loads(uf)["observation"] == df
    finally:
        config.WITH_CONTEXT_AWARE_TRUNCATION = prev_flag

    # Step 1 (GT) has silent assertion mismatch without SSF keywords -> overfolded at 0
    inst2 = _make_rootse_instance(
        observations=["ls ok", "expected 42 got 41", "ok"],
        gt_step=1,
        agent="openhands",
        language="go",
        iid="inst-2",
    )
    aud2 = audit_ssf_instance(inst2)
    assert aud2.overfolded_at_0 is True
    assert aud2.overfolded_at_pm1 is True

    corpus = audit_ssf_corpus([inst1, inst2])
    assert corpus["overall"]["n"] == 2
    assert corpus["overall"]["ofr_at_0"] == pytest.approx(0.5)
    assert corpus["overall"]["ofr_at_pm1"] == pytest.approx(1.0)
    assert corpus["missed_cue_diagnostics"]["n_overfolded_gt_steps"] == 1


def test_trace_feature_extraction() -> None:
    inst = _make_rootse_instance(["a", "b", "c", "d", "e"], gt_step=1)
    rec = RunRecord(
        instance_id="inst-0",
        raw_instance_id="swe-agent_m_inst-0",
        benchmark="rootse",
        agent="swe-agent",
        model="m",
        predicted_step=1,
        ground_truth_step=1,
        tokens=30000,
        failure_reason="bad edit",
        stage="Strategy Planning",
        traj_turns=[
            {
                "action": "view_observation 1 2",
                "thought": "Compare step 1 and step 2 against step 3.",
                "observation": "...",
                "query": [{"role": "user", "content": "originated during the **Strategy Planning** stage"}],
            },
            {
                "action": "submit_result 1 explanation",
                "thought": "Step 1 is the earliest deviation.",
                "observation": "Final",
                "query": [{"role": "user", "content": "[SYSTEM CONSTRAINT] This is your FINAL step"}],
            },
        ],
    )
    feat = extract_trace_features(rec, instance=inst, median_tokens=15000.0)
    assert feat.n_turns == 2
    assert feat.step_revisions == 3  # steps {1, 2, 3}
    assert feat.token_ratio == pytest.approx(2.0)
    assert feat.pfr_alignment == pytest.approx(1.0)  # 1/4 = 0.25 inside [0.15, 0.75]
    assert feat.parse_fallback is True  # triggered [SYSTEM CONSTRAINT]
    assert 0.0 < feat.heuristic_risk < 1.0


def test_calibration_invariants_and_metrics() -> None:
    # 1) Perfectly separable AUROC == 1.0
    y_sep = np.array([0, 0, 0, 1, 1, 1])
    s_sep = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert auroc(y_sep, s_sep) == pytest.approx(1.0)

    # 2) PAVA monotonicity and (0, 1) probability bounds
    rng = np.random.default_rng(7)
    raw_overconfident = np.concatenate([rng.uniform(0.6, 0.95, size=60), rng.uniform(0.75, 0.99, size=60)])
    y_true = np.concatenate([rng.binomial(1, 0.2, size=60), rng.binomial(1, 0.7, size=60)])

    iso = IsotonicCalibrator().fit(raw_overconfident, y_true)
    grid = np.linspace(0.5, 1.0, 25)
    iso_preds = iso.predict_proba(grid)
    assert np.all(np.diff(iso_preds) >= -1e-12)
    assert np.all((iso_preds > 0.0) & (iso_preds < 1.0))

    platt = PlattCalibrator().fit(raw_overconfident, y_true)
    platt_preds = platt.predict_proba(grid)
    assert np.all((platt_preds > 0.0) & (platt_preds < 1.0))

    temp = TemperatureScaler().fit(raw_overconfident, y_true)
    temp_preds = temp.predict_proba(grid)
    assert np.all((temp_preds > 0.0) & (temp_preds < 1.0))

    # 3) ECE reduction on synthetically overconfident probabilities via 5-fold CV
    cal_res = evaluate_calibration(y_true, raw_overconfident, n_splits=5, seed=42)
    raw_ece = cal_res["methods"]["raw_score"]["uniform_ece"]
    iso_ece = cal_res["methods"]["isotonic_pava_cv"]["uniform_ece"]
    platt_ece = cal_res["methods"]["platt_cv"]["uniform_ece"]
    assert iso_ece < raw_ece
    assert platt_ece < raw_ece
    assert brier_score(y_true, raw_overconfident) > 0.0

    # 4) Small-N and single-class graceful handling
    small_res = evaluate_calibration([1, 0, 1], [0.8, 0.2, 0.7])
    assert small_res["n"] == 3
    single_res = evaluate_calibration([1, 1, 1, 1], [0.8, 0.9, 0.7, 0.6])
    assert single_res["auroc_raw"] == 0.5

    # 5) Risk-coverage and McNemar exact test
    rc = risk_coverage_curve([1, 1, 0, 0, 1], [0.1, 0.2, 0.9, 0.8, 0.3])
    assert rc["tol0_at_80_coverage"] >= 0.75
    assert 0.0 <= rc["aurc"] <= 1.0
    mcn = mcnemar_exact_test([1, 1, 1, 0, 0], [0, 0, 1, 0, 1])
    assert mcn["b_only_a"] == 2 and mcn["c_only_b"] == 1
    assert 0.0 <= mcn["p_value"] <= 1.0


def test_online_cusum_detector_edge_cases_and_causality() -> None:
    det = OnlineCusumDetector(k=0.5, threshold=2.0, warmup=2)

    # Empty trace
    empty_res = det.detect([])
    assert empty_res.alarmed is False
    assert empty_res.warn_step is None

    # Flat benign trace -> zero false alarms
    flat_res = det.detect([0.1] * 15)
    assert flat_res.alarmed is False
    assert flat_res.warn_step is None
    assert np.allclose(flat_res.cusum, 0.0)

    # Step-change error burst -> detects within tolerance
    burst_trace = [0.10, 0.11, 0.09, 0.10, 0.10, 0.85, 0.90, 0.92, 0.88]
    burst_res = det.detect(burst_trace)
    assert burst_res.alarmed is True
    assert burst_res.warn_step is not None
    assert 5 <= burst_res.warn_step <= 7

    # Causal prefix invariance: altering future steps must NOT alter prefix signals/CUSUM
    steps_a = [
        NormalizedStep(0, "", "ls", "src tests"),
        NormalizedStep(1, "", "cat a.py", "def f(): return 1"),
        NormalizedStep(2, "", "pytest", "1 passed"),
        NormalizedStep(3, "", "str_replace src/a.py", "ok"),
        NormalizedStep(4, "", "pytest", "ok"),
    ]
    steps_b = steps_a[:3] + [
        NormalizedStep(3, "", "str_replace src/a.py", "Traceback Error Fatal Exception"),
        NormalizedStep(4, "", "str_replace src/a.py", "Traceback Error Fatal Exception"),
    ]
    sig_a = compute_causal_signals(steps_a)
    sig_b = compute_causal_signals(steps_b)
    for k_name in sig_a:
        assert np.allclose(sig_a[k_name][:3], sig_b[k_name][:3])

    inst_b = NormalizedInstance("c", "rootse", "swe-agent", "m", "Python", 3, steps=steps_b)
    cusum_out = run_online_cusum(inst_b)
    assert cusum_out["n_steps"] == 5


def test_end_to_end_cli_and_html_viewer(tmp_path: Path) -> None:
    demo_out = tmp_path / "demo_out"
    rc = diagnostics_cli_main(["--demo", "--out", str(demo_out)])
    assert rc == 0
    html_file = demo_out / "audit_report.html"
    assert html_file.exists()
    content = html_file.read_text(encoding="utf-8")

    # Verify zero external CDN links
    assert not re.search(r"<script[^>]+src=[\"']https?://", content, re.I)
    assert not re.search(r"<link[^>]+href=[\"']https?://", content, re.I)
    assert "SYNTHETIC_DEMO" in content

    # Verify embedded JSON parses cleanly and contains expected keys
    m = re.search(r'<script id="audit-data" type="application/json">(.*?)</script>', content, re.S)
    assert m is not None
    payload = json.loads(m.group(1).replace("<\\/", "</"))
    assert payload["provenance"] == "SYNTHETIC_DEMO"
    assert len(payload["instances"]) == 12

    # Verify </script> escaping safety inside trajectory observations
    xss_inst = _make_rootse_instance(["<script>alert(1)</script> error"], gt_step=0, iid="xss-test")
    xss_html = tmp_path / "xss.html"
    generate_html_report(xss_html, instances=[xss_inst], provenance="TEST")
    raw_xss = xss_html.read_text(encoding="utf-8")
    m2 = re.search(r'<script id="audit-data" type="application/json">(.*?)</script>', raw_xss, re.S)
    assert m2 is not None
    parsed2 = json.loads(m2.group(1).replace("<\\/", "</"))
    assert parsed2["instances"][0]["steps"][0]["observation_full"] == "<script>alert(1)</script> error"

    # Verify --audit-ssf-only CLI mode
    ssf_out = tmp_path / "ssf_out"
    rc2 = diagnostics_cli_main(["--audit-ssf-only", "--dataset", str(demo_out / "_demo_fixture"), "--out", str(ssf_out)])
    assert rc2 == 0
    assert (ssf_out / "ssf_audit.json").exists()
    assert (ssf_out / "audit_report.html").exists()

    # Verify --run-dir CLI mode
    run_out = tmp_path / "run_out"
    rc3 = diagnostics_cli_main(
        ["--run-dir", str(demo_out / "_demo_run"), "--dataset", str(demo_out / "_demo_fixture"), "--out", str(run_out)]
    )
    assert rc3 == 0
    assert (run_out / "calibration_report.json").exists()
    assert (run_out / "audit_report.html").exists()
    ev = evaluate_run_directory(demo_out / "_demo_run", dataset_path=demo_out / "_demo_fixture")
    assert ev["n"] == 12
