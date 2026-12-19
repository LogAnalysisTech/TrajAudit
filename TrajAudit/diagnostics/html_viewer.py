"""Standalone Academic HTML Trace Inspector (zero CDN dependencies, scientific monochrome/muted UI)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Sequence

from ._io import NormalizedInstance, RunRecord, format_action, write_text_safe
from .calibration import evaluate_run_directory
from .cusum import run_online_cusum
from .ssf_audit import apply_ssf_to_steps, audit_ssf_corpus


def _safe_json_for_html(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False)
    return raw.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _clip_step_text(text: str, limit: int = 8000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated for HTML display; total {len(text)} chars]"


def build_viewer_payload(
    instances: Sequence[NormalizedInstance],
    run_dir: str | Path | None = None,
    dataset_path: str | Path | None = None,
    provenance: str = "TRAJAUDIT_RUN",
    title: str = "TrajAudit Diagnostics & Trace Inspector",
) -> dict[str, Any]:
    """Assemble the complete JSON payload consumed by the standalone HTML viewer."""
    inst_list = list(instances)
    inst_lookup: dict[str, NormalizedInstance] = {}
    for inst in inst_list:
        inst_lookup[f"{inst.agent}_{inst.model}_{inst.instance_id}"] = inst
        inst_lookup[f"{inst.agent}:{inst.instance_id}"] = inst
        inst_lookup.setdefault(inst.instance_id, inst)

    run_summary: dict[str, Any] | None = None
    run_rows_by_id: dict[str, dict[str, Any]] = {}
    traj_turns_by_id: dict[str, list[dict[str, Any]]] = {}

    if run_dir is not None:
        from ._io import load_run_directory

        records, loaded_instances = load_run_directory(run_dir, dataset_path=dataset_path)
        if not inst_list and loaded_instances:
            seen_ids = set()
            for v in loaded_instances.values():
                uid = f"{v.agent}_{v.model}_{v.instance_id}"
                if uid not in seen_ids:
                    seen_ids.add(uid)
                    inst_list.append(v)
                    inst_lookup[uid] = v
                    inst_lookup[f"{v.agent}:{v.instance_id}"] = v
                    inst_lookup.setdefault(v.instance_id, v)

        run_summary = evaluate_run_directory(run_dir, dataset_path=dataset_path)
        for row in run_summary.get("per_instance", []):
            run_rows_by_id[row["raw_instance_id"]] = row
            run_rows_by_id.setdefault(row["instance_id"], row)
        for rec in records:
            compact_turns = []
            for idx, t in enumerate(rec.traj_turns):
                compact_turns.append(
                    {
                        "turn": idx,
                        "action": str(t.get("action", "") or ""),
                        "thought": _clip_step_text(str(t.get("thought", "") or ""), 3000),
                        "observation": _clip_step_text(str(t.get("observation", "") or ""), 3000),
                    }
                )
            traj_turns_by_id[rec.raw_instance_id] = compact_turns
            traj_turns_by_id.setdefault(rec.instance_id, compact_turns)

    ssf_report = audit_ssf_corpus(inst_list) if inst_list else {"overall": {}, "per_instance": []}
    ssf_by_id = {
        f"{x['agent']}_{x['model']}_{x['instance_id']}": x
        for x in ssf_report.get("per_instance", [])
    }

    viewer_instances: list[dict[str, Any]] = []
    # Build records from instances (or run_rows if instances missing)
    if inst_list:
        for inst in inst_list:
            uid = f"{inst.agent}_{inst.model}_{inst.instance_id}"
            rrow = run_rows_by_id.get(uid) or run_rows_by_id.get(inst.instance_id)
            ssf_info = ssf_by_id.get(uid)
            folded_texts, folded_flags, fold_reasons = apply_ssf_to_steps(inst)
            cusum_res = run_online_cusum(inst)

            pred_step = rrow["predicted_step"] if rrow else -1
            gt_step = inst.ground_truth_step
            if rrow and rrow.get("ground_truth_step") is not None:
                gt_step = rrow["ground_truth_step"]

            if rrow is None:
                match_status = "ssf_only"
            elif pred_step < 0 or gt_step is None or gt_step < 0:
                match_status = "miss"
            elif pred_step == gt_step:
                match_status = "tol0"
            elif abs(pred_step - gt_step) <= 3:
                match_status = "tol1_3"
            else:
                match_status = "miss"

            steps_payload = []
            for s, ft, fl, fr in zip(inst.steps, folded_texts, folded_flags, fold_reasons):
                steps_payload.append(
                    {
                        "index": s.index,
                        "agent": s.agent,
                        "action": _clip_step_text(format_action(s.action), 2000),
                        "thought": _clip_step_text(s.thought, 2000),
                        "observation_full": _clip_step_text(s.observation, 8000),
                        "observation_folded": _clip_step_text(ft, 2000),
                        "is_folded": bool(fl),
                        "fold_reason": fr,
                        "is_gt": bool(gt_step is not None and s.index == gt_step),
                        "is_pred": bool(pred_step >= 0 and s.index == pred_step),
                        "is_cusum_warn": bool(cusum_res["warn_step"] is not None and s.index == cusum_res["warn_step"]),
                        "cusum_val": cusum_res["cusum_values"][s.index] if s.index < len(cusum_res["cusum_values"]) else 0.0,
                    }
                )

            turns = traj_turns_by_id.get(uid) or traj_turns_by_id.get(inst.instance_id) or []
            viewer_instances.append(
                {
                    "instance_id": inst.instance_id,
                    "uid": uid,
                    "agent": inst.agent,
                    "model": inst.model,
                    "language": inst.language,
                    "ground_truth_step": gt_step,
                    "predicted_step": pred_step,
                    "abs_error": (abs(pred_step - gt_step) if (pred_step >= 0 and gt_step is not None and gt_step >= 0) else None),
                    "match_status": match_status,
                    "overfolded_at_0": bool(ssf_info["overfolded_at_0"]) if ssf_info else False,
                    "overfolded_at_pm1": bool(ssf_info["overfolded_at_pm1"]) if ssf_info else False,
                    "char_compression": round(float(ssf_info["char_compression_ratio"]), 4) if ssf_info else 0.0,
                    "tokens": rrow["tokens"] if rrow else 0,
                    "stage": rrow["stage"] if rrow else "",
                    "failure_reason": (rrow["failure_reason"] if rrow else inst.failure_reason),
                    "n_turns": rrow["n_turns"] if rrow else 0,
                    "step_revisions": rrow["step_revisions"] if rrow else 0,
                    "token_ratio": rrow["token_ratio"] if rrow else 1.0,
                    "pfr_alignment": rrow["pfr_alignment"] if rrow else 0.5,
                    "parse_fallback": bool(rrow["parse_fallback"]) if rrow else False,
                    "uncertainty_risk": rrow["calibrated_risk"] if rrow else (0.5 if not ssf_info or not ssf_info["overfolded_at_0"] else 0.85),
                    "cusum_warn_step": cusum_res["warn_step"],
                    "cusum_peak_step": cusum_res["peak_step"],
                    "mission_prompt": _clip_step_text(inst.mission_prompt, 3000),
                    "failed_test_error": _clip_step_text(inst.failed_test_error, 2000),
                    "steps": steps_payload,
                    "traj_turns": turns,
                }
            )
    elif run_summary:
        for rrow in run_summary.get("per_instance", []):
            pred_step = rrow["predicted_step"]
            gt_step = rrow["ground_truth_step"]
            if pred_step < 0 or gt_step is None or gt_step < 0:
                match_status = "miss"
            elif pred_step == gt_step:
                match_status = "tol0"
            elif abs(pred_step - gt_step) <= 3:
                match_status = "tol1_3"
            else:
                match_status = "miss"
            turns = traj_turns_by_id.get(rrow["raw_instance_id"]) or traj_turns_by_id.get(rrow["instance_id"]) or []
            viewer_instances.append(
                {
                    "instance_id": rrow["instance_id"],
                    "uid": rrow["raw_instance_id"],
                    "agent": rrow["agent"],
                    "model": rrow["model"],
                    "language": "unknown",
                    "ground_truth_step": gt_step,
                    "predicted_step": pred_step,
                    "abs_error": rrow["abs_error"],
                    "match_status": match_status,
                    "overfolded_at_0": False,
                    "overfolded_at_pm1": False,
                    "char_compression": 0.0,
                    "tokens": rrow["tokens"],
                    "stage": rrow["stage"],
                    "failure_reason": rrow["failure_reason"],
                    "n_turns": rrow["n_turns"],
                    "step_revisions": rrow["step_revisions"],
                    "token_ratio": rrow["token_ratio"],
                    "pfr_alignment": rrow["pfr_alignment"],
                    "parse_fallback": rrow["parse_fallback"],
                    "uncertainty_risk": rrow["calibrated_risk"],
                    "cusum_warn_step": None,
                    "cusum_peak_step": None,
                    "mission_prompt": "",
                    "failed_test_error": "",
                    "steps": [],
                    "traj_turns": turns,
                }
            )

    cal = run_summary.get("calibration", {}) if run_summary else {}
    methods = cal.get("methods", {})
    iso_metrics = methods.get("trace_isotonic_cv") or methods.get("isotonic_pava_cv") or {}
    rc = cal.get("risk_coverage", {})
    ssf_overall = ssf_report.get("overall", {})

    summary = {
        "n": run_summary["n"] if run_summary else len(viewer_instances),
        "tol_at_0": run_summary["tol_at_0"] if run_summary else None,
        "tol_at_1": run_summary["tol_at_1"] if run_summary else None,
        "tol_at_3": run_summary["tol_at_3"] if run_summary else None,
        "avg_tokens": run_summary["avg_tokens"] if run_summary else None,
        "ofr_at_0": ssf_overall.get("ofr_at_0"),
        "ofr_at_pm1": ssf_overall.get("ofr_at_pm1"),
        "char_compression_ratio": ssf_overall.get("char_compression_ratio"),
        "uncertainty_auroc": cal.get("auroc_trace_cv") if run_summary else None,
        "calibrated_ece": iso_metrics.get("uniform_ece") if run_summary else None,
        "tol0_at_80_coverage": rc.get("tol0_at_80_coverage") if run_summary else None,
    }

    return {
        "title": title,
        "provenance": provenance,
        "summary": summary,
        "instances": viewer_instances,
    }


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: #FFFFFF;
    color: #111111;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
    font-size: 13px;
    line-height: 1.45;
  }
  .mono, code, pre, .num {
    font-family: ui-monospace, Consolas, Menlo, monospace;
    font-variant-numeric: tabular-nums;
  }
  .container {
    max-width: 1520px;
    margin: 0 auto;
    padding: 16px 20px;
  }
  header {
    border-bottom: 1px solid #CBD5E1;
    padding-bottom: 10px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 10px;
  }
  h1 {
    font-size: 17px;
    font-weight: 600;
    margin: 0;
    color: #111111;
  }
  .provenance {
    font-family: ui-monospace, Consolas, Menlo, monospace;
    font-size: 11px;
    color: #475569;
    border: 1px solid #CBD5E1;
    background: #F8F9FA;
    padding: 2px 7px;
    border-radius: 2px;
  }
  .summary-table {
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 14px;
    background: #FFFFFF;
  }
  .summary-table th, .summary-table td {
    border: 1px solid #CBD5E1;
    padding: 6px 10px;
    text-align: left;
  }
  .summary-table th {
    background: #F8F9FA;
    color: #475569;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  .summary-table td {
    font-family: ui-monospace, Consolas, Menlo, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 13px;
    font-weight: 600;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    padding: 8px 10px;
    background: #F8F9FA;
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    margin-bottom: 12px;
  }
  .controls label {
    font-size: 12px;
    color: #475569;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .controls select, .controls input[type="text"] {
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    background: #FFFFFF;
    color: #111111;
    padding: 3px 6px;
    font-family: ui-monospace, Consolas, Menlo, monospace;
    font-size: 12px;
  }
  .count-info {
    margin-left: auto;
    font-family: ui-monospace, Consolas, Menlo, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 12px;
    color: #475569;
  }
  .list-wrap {
    max-height: 220px;
    overflow-y: auto;
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    margin-bottom: 14px;
  }
  .instance-table {
    width: 100%;
    border-collapse: collapse;
  }
  .instance-table th, .instance-table td {
    border-bottom: 1px solid #CBD5E1;
    padding: 5px 8px;
    text-align: left;
    font-size: 12px;
  }
  .instance-table th {
    position: sticky;
    top: 0;
    background: #F8F9FA;
    color: #475569;
    font-weight: 600;
    border-bottom: 1px solid #CBD5E1;
    z-index: 1;
  }
  .instance-table tr {
    cursor: pointer;
  }
  .instance-table tbody tr:hover {
    background: #F8F9FA;
  }
  .instance-table tbody tr.selected {
    background: #F1F5F9;
    outline: 1px solid #475569;
  }
  .badge {
    display: inline-block;
    padding: 1px 5px;
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    font-family: ui-monospace, Consolas, Menlo, monospace;
    font-size: 11px;
    font-weight: 600;
    background: #FFFFFF;
  }
  .sem-ok { color: #166534; border-color: #166534; }
  .sem-warn { color: #92400E; border-color: #92400E; }
  .sem-err { color: #991B1B; border-color: #991B1B; }
  .sem-muted { color: #475569; border-color: #CBD5E1; }

  .split-pane {
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 14px;
    align-items: start;
  }
  @media (max-width: 980px) {
    .split-pane { grid-template-columns: 1fr; }
  }
  .pane {
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    background: #FFFFFF;
    min-height: 460px;
    max-height: 760px;
    overflow-y: auto;
  }
  .pane-header {
    position: sticky;
    top: 0;
    background: #F8F9FA;
    border-bottom: 1px solid #CBD5E1;
    padding: 7px 10px;
    font-weight: 600;
    font-size: 12px;
    color: #111111;
    z-index: 1;
  }
  .pane-body {
    padding: 10px;
  }
  .step-card {
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    padding: 8px 10px;
    margin-bottom: 8px;
    background: #FFFFFF;
  }
  .step-card.gt-border { border-left: 3px solid #166534; }
  .step-card.pred-border { border-right: 3px solid #92400E; }
  .step-card.overfold-border { background: #F8F9FA; border-left: 3px solid #991B1B; }
  .step-head {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    margin-bottom: 5px;
    font-family: ui-monospace, Consolas, Menlo, monospace;
    font-size: 11px;
  }
  pre {
    margin: 4px 0 0 0;
    padding: 6px 8px;
    background: #F8F9FA;
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    white-space: pre-wrap;
    word-break: break-word;
    font-size: 11px;
    color: #111111;
    max-height: 260px;
    overflow-y: auto;
  }
  details summary {
    cursor: pointer;
    font-family: ui-monospace, Consolas, Menlo, monospace;
    font-size: 11px;
    color: #475569;
    margin-top: 4px;
  }
  .kv-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px;
    margin-bottom: 10px;
    padding: 8px;
    background: #F8F9FA;
    border: 1px solid #CBD5E1;
    border-radius: 2px;
  }
  .kv-item {
    font-size: 11px;
    color: #475569;
  }
  .kv-item strong {
    color: #111111;
    font-family: ui-monospace, Consolas, Menlo, monospace;
    font-variant-numeric: tabular-nums;
  }
  .turn-card {
    border: 1px solid #CBD5E1;
    border-radius: 2px;
    padding: 8px;
    margin-bottom: 8px;
    background: #FFFFFF;
  }
  .muted-note {
    color: #475569;
    font-size: 12px;
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <h1 id="page-title">__TITLE__</h1>
    <span class="provenance" id="provenance-badge">PROVENANCE: __PROVENANCE__</span>
  </header>

  <table class="summary-table" aria-label="Run Summary">
    <thead>
      <tr>
        <th>N</th>
        <th>Tol@0</th>
        <th>Tol@1</th>
        <th>Tol@3</th>
        <th>Avg Tokens</th>
        <th>SSF Compression</th>
        <th>OFR@0</th>
        <th>OFR@+-1</th>
        <th>Uncertainty AUROC</th>
        <th>Calibrated ECE</th>
        <th>Tol@0 @ 80% Cov</th>
      </tr>
    </thead>
    <tbody id="summary-tbody"></tbody>
  </table>

  <div class="controls">
    <label>Match Status:
      <select id="filter-status">
        <option value="all">All</option>
        <option value="tol0">Tol@0 Match</option>
        <option value="tol1_3">Tol@1..3</option>
        <option value="miss">Miss</option>
        <option value="ssf_only">SSF Audit Only</option>
      </select>
    </label>
    <label>Agent:
      <select id="filter-agent">
        <option value="all">All</option>
      </select>
    </label>
    <label>SSF Over-Folded:
      <select id="filter-overfold">
        <option value="all">All</option>
        <option value="yes">Over-Folded (OFR@0)</option>
        <option value="no">Unfolded GT</option>
      </select>
    </label>
    <label>Search ID:
      <input type="text" id="filter-search" placeholder="instance_id substring" />
    </label>
    <label>Sort:
      <select id="sort-by">
        <option value="risk_desc">Uncertainty Risk (desc)</option>
        <option value="abs_err_desc">Abs Error (desc)</option>
        <option value="id_asc">Instance ID (asc)</option>
        <option value="tokens_desc">Tokens (desc)</option>
      </select>
    </label>
    <span class="count-info" id="visible-count"></span>
  </div>

  <div class="list-wrap">
    <table class="instance-table">
      <thead>
        <tr>
          <th>Instance ID</th>
          <th>Agent</th>
          <th>Lang</th>
          <th>GT Step</th>
          <th>Pred Step</th>
          <th>Status</th>
          <th>OFR@0</th>
          <th>OFR@+-1</th>
          <th>Turns</th>
          <th>Revs</th>
          <th>Tokens</th>
          <th>Risk</th>
        </tr>
      </thead>
      <tbody id="instance-tbody"></tbody>
    </table>
  </div>

  <div class="split-pane">
    <section class="pane">
      <div class="pane-header" id="left-header">Trajectory Step Timeline</div>
      <div class="pane-body" id="left-body"><p class="muted-note">Select an instance above.</p></div>
    </section>
    <section class="pane">
      <div class="pane-header" id="right-header">Investigator Trace &amp; Uncertainty Breakdown</div>
      <div class="pane-body" id="right-body"><p class="muted-note">Select an instance above.</p></div>
    </section>
  </div>
</div>

<script id="audit-data" type="application/json">__JSON_DATA__</script>
<script>
(function() {
  var data = JSON.parse(document.getElementById("audit-data").textContent);
  var instances = data.instances || [];
  var summary = data.summary || {};

  function fmtPct(v) {
    return (v === null || v === undefined) ? "n/a" : (v * 100).toFixed(1) + "%";
  }
  function fmtNum(v, d) {
    if (v === null || v === undefined) return "n/a";
    return d === 0 ? String(Math.round(v)) : Number(v).toFixed(d);
  }
  function esc(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  document.getElementById("summary-tbody").innerHTML = "<tr>"
    + "<td>" + fmtNum(summary.n, 0) + "</td>"
    + "<td>" + fmtPct(summary.tol_at_0) + "</td>"
    + "<td>" + fmtPct(summary.tol_at_1) + "</td>"
    + "<td>" + fmtPct(summary.tol_at_3) + "</td>"
    + "<td>" + fmtNum(summary.avg_tokens, 0) + "</td>"
    + "<td>" + fmtPct(summary.char_compression_ratio) + "</td>"
    + "<td>" + fmtPct(summary.ofr_at_0) + "</td>"
    + "<td>" + fmtPct(summary.ofr_at_pm1) + "</td>"
    + "<td>" + fmtNum(summary.uncertainty_auroc, 3) + "</td>"
    + "<td>" + fmtNum(summary.calibrated_ece, 3) + "</td>"
    + "<td>" + fmtPct(summary.tol0_at_80_coverage) + "</td>"
    + "</tr>";

  var agentSel = document.getElementById("filter-agent");
  var agents = [];
  instances.forEach(function(inst) {
    if (inst.agent && agents.indexOf(inst.agent) === -1) agents.push(inst.agent);
  });
  agents.sort().forEach(function(ag) {
    var opt = document.createElement("option");
    opt.value = ag;
    opt.textContent = ag;
    agentSel.appendChild(opt);
  });

  var selectedUid = instances.length ? instances[0].uid : null;

  function statusBadge(st) {
    if (st === "tol0") return '<span class="badge sem-ok">Tol@0</span>';
    if (st === "tol1_3") return '<span class="badge sem-warn">Tol@1..3</span>';
    if (st === "miss") return '<span class="badge sem-err">Miss</span>';
    return '<span class="badge sem-muted">SSF-Audit</span>';
  }

  function renderInstanceDetails(inst) {
    if (!inst) return;
    document.getElementById("left-header").textContent =
      "Trajectory Step Timeline — " + inst.instance_id + " (" + inst.steps.length + " steps)";
    document.getElementById("right-header").textContent =
      "Investigator Trace & Uncertainty — " + inst.instance_id;

    var leftHtml = "";
    if (inst.mission_prompt) {
      leftHtml += '<details style="margin-bottom:8px;"><summary>Problem / Mission Prompt</summary><pre>'
        + esc(inst.mission_prompt) + '</pre></details>';
    }
    if (inst.failed_test_error) {
      leftHtml += '<details style="margin-bottom:8px;"><summary>Failed Test Error</summary><pre>'
        + esc(inst.failed_test_error) + '</pre></details>';
    }
    if (!inst.steps.length) {
      leftHtml += '<p class="muted-note">No step-level dataset attached (pass --dataset to inspect full observations and SSF folding).</p>';
    } else {
      inst.steps.forEach(function(s) {
        var cls = "step-card";
        if (s.is_gt && s.is_folded) cls += " overfold-border";
        else if (s.is_gt) cls += " gt-border";
        if (s.is_pred) cls += " pred-border";

        var markers = [];
        if (s.is_gt) markers.push('<span class="badge sem-ok">[GT]</span>');
        if (s.is_pred) markers.push('<span class="badge sem-warn">[PRED]</span>');
        if (s.is_folded) {
          var fcls = s.is_gt ? "badge sem-err" : "badge sem-muted";
          markers.push('<span class="' + fcls + '">[SSF-FOLDED: ' + esc(s.fold_reason) + ']</span>');
        }
        if (s.is_cusum_warn) markers.push('<span class="badge sem-warn">[CUSUM-WARN]</span>');

        leftHtml += '<div class="' + cls + '">'
          + '<div class="step-head">'
          + '<strong>Step ' + s.index + '</strong>'
          + (s.agent ? '<span>[' + esc(s.agent) + ']</span>' : '')
          + '<span>CUSUM=' + fmtNum(s.cusum_val, 2) + '</span>'
          + markers.join(" ")
          + '</div>'
          + (s.action ? '<div class="mono" style="font-size:11px;color:#475569;">Action: ' + esc(s.action) + '</div>' : '');

        if (s.is_folded) {
          leftHtml += '<pre>' + esc(s.observation_folded) + '</pre>'
            + '<details><summary>Show full unfolded observation (' + s.observation_full.length + ' chars)</summary>'
            + '<pre>' + esc(s.observation_full) + '</pre></details>';
        } else {
          leftHtml += '<details><summary>Observation (' + s.observation_full.length + ' chars, retained)</summary>'
            + '<pre>' + esc(s.observation_full) + '</pre></details>';
        }
        leftHtml += '</div>';
      });
    }
    document.getElementById("left-body").innerHTML = leftHtml;

    var rightHtml = '<div class="kv-grid">'
      + '<div class="kv-item">GT Step: <strong>' + (inst.ground_truth_step === null ? "n/a" : inst.ground_truth_step) + '</strong></div>'
      + '<div class="kv-item">Pred Step: <strong>' + inst.predicted_step + '</strong></div>'
      + '<div class="kv-item">PFR Stage: <strong>' + esc(inst.stage || "n/a") + '</strong></div>'
      + '<div class="kv-item">PFR Alignment: <strong>' + fmtNum(inst.pfr_alignment, 2) + '</strong></div>'
      + '<div class="kv-item">Investigator Turns: <strong>' + inst.n_turns + '</strong></div>'
      + '<div class="kv-item">Step Revisions: <strong>' + inst.step_revisions + '</strong></div>'
      + '<div class="kv-item">Token Ratio: <strong>' + fmtNum(inst.token_ratio, 2) + 'x</strong></div>'
      + '<div class="kv-item">Parse Fallback: <strong>' + (inst.parse_fallback ? "YES" : "NO") + '</strong></div>'
      + '<div class="kv-item">Uncertainty Risk: <strong>' + fmtNum(inst.uncertainty_risk, 3) + '</strong></div>'
      + '<div class="kv-item">CUSUM Warn/Peak: <strong>'
      + (inst.cusum_warn_step === null ? "none" : inst.cusum_warn_step) + ' / '
      + (inst.cusum_peak_step === null ? "none" : inst.cusum_peak_step) + '</strong></div>'
      + '</div>';

    if (inst.failure_reason) {
      rightHtml += '<div class="turn-card"><div class="mono" style="font-size:11px;font-weight:600;">Submitted Explanation</div><pre>'
        + esc(inst.failure_reason) + '</pre></div>';
    }
    if (!inst.traj_turns.length) {
      rightHtml += '<p class="muted-note">No investigator .traj turns available for this mode.</p>';
    } else {
      inst.traj_turns.forEach(function(t) {
        rightHtml += '<div class="turn-card">'
          + '<div class="mono" style="font-size:11px;font-weight:600;">Turn ' + t.turn + ' — ' + esc(t.action) + '</div>'
          + (t.thought ? '<details open><summary>Thought</summary><pre>' + esc(t.thought) + '</pre></details>' : '')
          + (t.observation ? '<details><summary>Observation</summary><pre>' + esc(t.observation) + '</pre></details>' : '')
          + '</div>';
      });
    }
    document.getElementById("right-body").innerHTML = rightHtml;
  }

  function applyFilters() {
    var st = document.getElementById("filter-status").value;
    var ag = document.getElementById("filter-agent").value;
    var ov = document.getElementById("filter-overfold").value;
    var q = document.getElementById("filter-search").value.trim().toLowerCase();
    var sortBy = document.getElementById("sort-by").value;

    var filtered = instances.filter(function(inst) {
      if (st !== "all" && inst.match_status !== st) return false;
      if (ag !== "all" && inst.agent !== ag) return false;
      if (ov === "yes" && !inst.overfolded_at_0) return false;
      if (ov === "no" && inst.overfolded_at_0) return false;
      if (q && inst.instance_id.toLowerCase().indexOf(q) === -1) return false;
      return true;
    });

    filtered.sort(function(a, b) {
      if (sortBy === "risk_desc") return (b.uncertainty_risk || 0) - (a.uncertainty_risk || 0);
      if (sortBy === "abs_err_desc") return (b.abs_error || -1) - (a.abs_error || -1);
      if (sortBy === "tokens_desc") return (b.tokens || 0) - (a.tokens || 0);
      return a.instance_id.localeCompare(b.instance_id);
    });

    document.getElementById("visible-count").textContent =
      "Showing " + filtered.length + " / " + instances.length;

    if (filtered.length && !filtered.some(function(x) { return x.uid === selectedUid; })) {
      selectedUid = filtered[0].uid;
    }

    var tbody = document.getElementById("instance-tbody");
    tbody.innerHTML = "";
    filtered.forEach(function(inst) {
      var tr = document.createElement("tr");
      if (inst.uid === selectedUid) tr.className = "selected";
      tr.innerHTML = '<td class="mono">' + esc(inst.instance_id) + '</td>'
        + '<td class="mono">' + esc(inst.agent) + '</td>'
        + '<td class="mono">' + esc(inst.language) + '</td>'
        + '<td class="num">' + (inst.ground_truth_step === null ? "n/a" : inst.ground_truth_step) + '</td>'
        + '<td class="num">' + inst.predicted_step + '</td>'
        + '<td>' + statusBadge(inst.match_status) + '</td>'
        + '<td class="mono">' + (inst.overfolded_at_0 ? '<span class="badge sem-err">YES</span>' : 'no') + '</td>'
        + '<td class="mono">' + (inst.overfolded_at_pm1 ? '<span class="badge sem-warn">YES</span>' : 'no') + '</td>'
        + '<td class="num">' + inst.n_turns + '</td>'
        + '<td class="num">' + inst.step_revisions + '</td>'
        + '<td class="num">' + inst.tokens + '</td>'
        + '<td class="num">' + fmtNum(inst.uncertainty_risk, 3) + '</td>';
      tr.addEventListener("click", function() {
        selectedUid = inst.uid;
        applyFilters();
      });
      tbody.appendChild(tr);
    });

    var current = filtered.find(function(x) { return x.uid === selectedUid; }) || filtered[0];
    renderInstanceDetails(current);
  }

  ["filter-status", "filter-agent", "filter-overfold", "sort-by"].forEach(function(id) {
    document.getElementById(id).addEventListener("change", applyFilters);
  });
  document.getElementById("filter-search").addEventListener("input", applyFilters);
  applyFilters();
})();
</script>
</body>
</html>
"""


def generate_html_report(
    out_path: str | Path,
    instances: Sequence[NormalizedInstance] = (),
    run_dir: str | Path | None = None,
    dataset_path: str | Path | None = None,
    provenance: str = "TRAJAUDIT_RUN",
    title: str = "TrajAudit Diagnostics & Trace Inspector",
) -> Path:
    """Render and write a single self-contained audit_report.html file."""
    payload = build_viewer_payload(
        instances=instances,
        run_dir=run_dir,
        dataset_path=dataset_path,
        provenance=provenance,
        title=title,
    )
    doc = (
        _HTML_TEMPLATE.replace("__TITLE__", html.escape(title))
        .replace("__PROVENANCE__", html.escape(provenance))
        .replace("__JSON_DATA__", _safe_json_for_html(payload))
    )
    target = Path(out_path)
    write_text_safe(target, doc)
    return target
