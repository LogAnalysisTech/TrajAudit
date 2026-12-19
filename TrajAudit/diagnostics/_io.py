"""Shared I/O and schema normalization for RootSE and Who&When trajectories and runs."""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def safe_path(path: str | Path) -> str:
    """Return a Windows long-path-safe string when absolute path length >= 240."""
    abs_path = os.path.abspath(str(path))
    if os.name == "nt" and len(abs_path) >= 240 and not abs_path.startswith("\\\\?\\"):
        return "\\\\?\\" + abs_path
    return abs_path


def read_text_safe(path: str | Path, encoding: str = "utf-8") -> str:
    with open(safe_path(path), "r", encoding=encoding, errors="replace") as fh:
        return fh.read()


def read_json_safe(path: str | Path) -> Any:
    return json.loads(read_text_safe(path))


def write_text_safe(path: str | Path, content: str, encoding: str = "utf-8") -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(safe_path(target), "w", encoding=encoding) as fh:
        fh.write(content)


def base_agent_name(name: str) -> str:
    """Normalize Who&When agent names like 'Orchestrator (thought)' -> 'Orchestrator'."""
    return str(name).split(" (", 1)[0].strip()


def normalize_language(lang: str | None) -> str:
    if not lang:
        return "unknown"
    low = str(lang).strip().lower()
    mapping = {"python": "Python", "py": "Python", "go": "Go", "golang": "Go", "js": "JavaScript", "javascript": "JavaScript"}
    return mapping.get(low, str(lang).strip())


def format_action(action: Any) -> str:
    """Convert string, dict (OpenHands), or list[dict] (AutoCodeRover) actions into text."""
    if action is None:
        return ""
    if isinstance(action, str):
        return action
    try:
        return json.dumps(action, ensure_ascii=False)
    except TypeError:
        return str(action)


@dataclass
class NormalizedStep:
    index: int
    thought: str
    action: Any
    observation: str
    agent: str = ""
    raw_json: str = ""


@dataclass
class NormalizedInstance:
    instance_id: str
    benchmark: str  # "rootse" | "who_and_when"
    agent: str
    model: str
    language: str
    ground_truth_step: int
    ground_truth_agent: str = ""
    steps: list[NormalizedStep] = field(default_factory=list)
    mission_prompt: str = ""
    failure_reason: str = ""
    failed_test_error: str = ""


@dataclass
class RunRecord:
    instance_id: str
    raw_instance_id: str
    benchmark: str
    agent: str
    model: str
    predicted_step: int
    ground_truth_step: int | None
    predicted_agent: str = ""
    ground_truth_agent: str = ""
    step_agent: str = ""
    tokens: int = 0
    failure_reason: str = ""
    stage: str = ""
    traj_turns: list[dict[str, Any]] = field(default_factory=list)


def _extract_rootse_step_id(record: dict[str, Any]) -> int:
    raw = record.get("failure_id", -1)
    try:
        return int(str(raw).strip())
    except (ValueError, TypeError):
        return -1


def normalize_rootse_dict(data: dict[str, Any]) -> NormalizedInstance:
    """Normalize a single RootSE JSON/JSONL record into a NormalizedInstance."""
    raw_traj = data.get("original_traj") or []
    steps: list[NormalizedStep] = []
    for idx, entry in enumerate(raw_traj):
        if isinstance(entry, str):
            try:
                entry = json.loads(entry)
            except json.JSONDecodeError:
                entry = {"observation": entry}
        step_idx = idx
        if "index" in entry:
            try:
                step_idx = int(str(entry["index"]))
            except (ValueError, TypeError):
                step_idx = idx
        obs = entry.get("observation", "")
        if not isinstance(obs, str):
            obs = json.dumps(obs, ensure_ascii=False)
        thought = entry.get("thought", "") or ""
        if not isinstance(thought, str):
            thought = str(thought)
        steps.append(
            NormalizedStep(
                index=step_idx,
                thought=thought,
                action=entry.get("action", ""),
                observation=obs,
                agent=str(data.get("agent", "")),
                raw_json=json.dumps(entry, indent=2, ensure_ascii=False),
            )
        )

    failed_test_error = ""
    failed_tests = data.get("failed_tests")
    if isinstance(failed_tests, dict) and failed_tests:
        first_test = next(iter(failed_tests.values()))
        if isinstance(first_test, dict):
            failed_test_error = str(first_test.get("error_description", "") or "")

    return NormalizedInstance(
        instance_id=str(data.get("instance_id", "")),
        benchmark="rootse",
        agent=str(data.get("agent", "unknown")),
        model=str(data.get("model", "unknown")),
        language=normalize_language(data.get("repo_language")),
        ground_truth_step=_extract_rootse_step_id(data),
        steps=steps,
        mission_prompt=str(data.get("original_mission_prompt", "") or ""),
        failure_reason=str(data.get("failure_reason", "") or ""),
        failed_test_error=failed_test_error,
    )


def normalize_who_and_when_dict(data: dict[str, Any], instance_id: str, subset: str) -> NormalizedInstance:
    """Normalize a single Who&When JSON file into a NormalizedInstance."""
    agent_key = "role" if subset == "hand_crafted" else "name"
    history = data.get("history") or []
    steps: list[NormalizedStep] = []
    for i, entry in enumerate(history):
        ag = str(entry.get(agent_key, entry.get("role", entry.get("name", "Unknown Agent"))))
        content = str(entry.get("content", ""))
        steps.append(
            NormalizedStep(
                index=i,
                thought="",
                action=ag,
                observation=content,
                agent=ag,
                raw_json=json.dumps({"step": i, "agent": ag, "content": content}, ensure_ascii=False),
            )
        )
    try:
        gt_step = int(data.get("mistake_step", -1))
    except (ValueError, TypeError):
        gt_step = -1
    return NormalizedInstance(
        instance_id=str(instance_id),
        benchmark="who_and_when",
        agent=subset,
        model="multi-agent",
        language="n/a",
        ground_truth_step=gt_step,
        ground_truth_agent=str(data.get("mistake_agent", "")),
        steps=steps,
        mission_prompt=str(data.get("question", "") or ""),
    )


def load_dataset_instances(dataset_path: str | Path) -> dict[str, NormalizedInstance]:
    """Load RootSE (JSONL or directory of JSONs) or Who&When directory."""
    path = Path(dataset_path)
    instances: dict[str, NormalizedInstance] = {}
    if not path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")

    if path.is_file():
        if path.suffix.lower() == ".jsonl":
            text = read_text_safe(path)
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                inst = normalize_rootse_dict(rec)
                key = f"{inst.agent}_{inst.model}_{inst.instance_id}"
                instances[key] = inst
                instances.setdefault(inst.instance_id, inst)
        else:
            rec = read_json_safe(path)
            if isinstance(rec, list):
                for item in rec:
                    inst = normalize_rootse_dict(item)
                    instances[f"{inst.agent}_{inst.model}_{inst.instance_id}"] = inst
            elif isinstance(rec, dict):
                inst = normalize_rootse_dict(rec)
                instances[f"{inst.agent}_{inst.model}_{inst.instance_id}"] = inst
        return instances

    # Directory: check Who&When layout first
    hc = path / "Hand-Crafted"
    ag = path / "Algorithm-Generated"
    if hc.exists() or ag.exists():
        for subset_name, folder in [("hand_crafted", hc), ("algorithm_generated", ag)]:
            if not folder.exists():
                continue
            for jf in sorted(folder.glob("*.json")):
                data = read_json_safe(jf)
                inst = normalize_who_and_when_dict(data, jf.stem, subset_name)
                instances[f"{subset_name}:{jf.stem}"] = inst
                instances.setdefault(jf.stem, inst)
        return instances

    # Otherwise RootSE directory tree
    for jf in sorted(path.rglob("*.json")):
        try:
            data = read_json_safe(jf)
        except Exception:
            continue
        if isinstance(data, dict) and "original_traj" in data:
            inst = normalize_rootse_dict(data)
            key = f"{inst.agent}_{inst.model}_{inst.instance_id}"
            instances[key] = inst
            instances.setdefault(inst.instance_id, inst)
    return instances


def _strip_agent_model_prefix(raw_id: str, agent: str, model: str) -> str:
    prefix = f"{agent}_{model}_"
    if agent and model and raw_id.startswith(prefix):
        return raw_id[len(prefix):]
    parts = raw_id.split("_", 2)
    return parts[-1] if len(parts) == 3 else raw_id


def _parse_int_safe(val: Any, default: int = -1) -> int:
    try:
        return int(float(str(val).strip()))
    except (ValueError, TypeError):
        return default


def _extract_stage_from_traj(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return ""
    first_query = turns[0].get("query") or []
    for msg in first_query:
        if not isinstance(msg, dict):
            continue
        content = str(msg.get("content", ""))
        m = re.search(r"originated during the \*\*([^*]+)\*\* stage", content)
        if m:
            return m.group(1).strip()
    return ""


def _infer_rootse_dir(run_dir: Path) -> Path | None:
    """Walk upward from run_dir looking for sibling ./RootSE or ./WhoAndWhen."""
    for parent in [run_dir, *run_dir.parents]:
        cand = parent / "RootSE"
        if cand.is_dir():
            return cand
    return None


def _infer_ww_dir(run_dir: Path) -> Path | None:
    for parent in [run_dir, *run_dir.parents]:
        cand = parent / "WhoAndWhen"
        if cand.is_dir():
            return cand
    return None


def load_run_directory(
    run_dir: str | Path,
    dataset_path: str | Path | None = None,
) -> tuple[list[RunRecord], dict[str, NormalizedInstance]]:
    """Parse a TrajAudit run directory (RootSE or Who&When) into RunRecords + instances."""
    rdir = Path(run_dir)
    if not rdir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    csv_path = rdir / "result.csv"
    eval_ww_path = rdir / "eval.json"
    eval_tol0_path = rdir / "eval_tolerance_0.json"

    rows: list[dict[str, str]] = []
    if csv_path.exists():
        with open(safe_path(csv_path), "r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row and any(v is not None and str(v).strip() != "" for v in row.values()):
                    rows.append({k: (v if v is not None else "") for k, v in row.items()})

    is_who_and_when = bool(
        eval_ww_path.exists()
        or (rows and ("subset" in rows[0] or "predicted_agent" in rows[0]))
    )

    # Load ground-truth instances if available
    instances: dict[str, NormalizedInstance] = {}
    if dataset_path is not None:
        instances = load_dataset_instances(dataset_path)
    elif is_who_and_when:
        ww_dir = _infer_ww_dir(rdir)
        if ww_dir is not None:
            instances = load_dataset_instances(ww_dir)
    else:
        rs_dir = _infer_rootse_dir(rdir)
        if rs_dir is not None:
            instances = load_dataset_instances(rs_dir)

    # Also build lookup from eval.json (Who&When) or eval_tolerance_0.json (RootSE)
    ww_eval_map: dict[str, dict[str, Any]] = {}
    if eval_ww_path.exists():
        try:
            eval_data = read_json_safe(eval_ww_path)
            if isinstance(eval_data, list):
                for rec in eval_data:
                    if isinstance(rec, dict) and "instance_id" in rec:
                        ww_eval_map[str(rec["instance_id"])] = rec
        except Exception:
            pass

    tol0_gt_map: dict[str, int] = {}
    if eval_tol0_path.exists():
        try:
            tol0_data = read_json_safe(eval_tol0_path)
            if isinstance(tol0_data, list):
                for rec in tol0_data:
                    if isinstance(rec, dict) and "instance_id" in rec and "ground_truth_failure_id" in rec:
                        tol0_gt_map[str(rec["instance_id"])] = _parse_int_safe(rec["ground_truth_failure_id"], -1)
        except Exception:
            pass

    # Deduplicate CSV rows keeping last entry per instance_id (matching upstream eval)
    dedup_rows: dict[str, dict[str, str]] = {}
    for row in rows:
        iid = str(row.get("instance_id", "")).strip()
        if iid:
            dedup_rows[iid] = row

    records: list[RunRecord] = []
    if dedup_rows:
        iterator = list(dedup_rows.values())
    elif ww_eval_map:
        iterator = [
            {
                "instance_id": k,
                "failure_id": str(v.get("forecast_failure_id", -1)),
                "predicted_agent": str(v.get("forecast_agent", "")),
                "failure_reason": str(v.get("forecast_reason", "")),
                "tokens": str(v.get("tokens", 0)),
            }
            for k, v in ww_eval_map.items()
        ]
    else:
        iterator = []

    for row in iterator:
        raw_iid = str(row.get("instance_id", "")).strip()
        if not raw_iid:
            continue

        if is_who_and_when:
            subset = str(row.get("subset", "")).strip()
            clean_iid = raw_iid
            ev = ww_eval_map.get(clean_iid, {})
            inst = instances.get(f"{subset}:{clean_iid}") or instances.get(clean_iid)
            gt_step = ev.get("ground_truth_failure_id")
            if gt_step is None and inst is not None:
                gt_step = inst.ground_truth_step
            gt_agent = str(ev.get("ground_truth_agent", inst.ground_truth_agent if inst else ""))
            traj_path = rdir / f"{clean_iid}.traj"
            traj_turns: list[dict[str, Any]] = []
            if traj_path.exists():
                try:
                    loaded = read_json_safe(traj_path)
                    if isinstance(loaded, list):
                        traj_turns = loaded
                except Exception:
                    traj_turns = []
            stage = str(row.get("stage", "")).strip() or _extract_stage_from_traj(traj_turns)
            records.append(
                RunRecord(
                    instance_id=clean_iid,
                    raw_instance_id=raw_iid,
                    benchmark="who_and_when",
                    agent=subset or (inst.agent if inst else "who_and_when"),
                    model="multi-agent",
                    predicted_step=_parse_int_safe(row.get("failure_id", -1), -1),
                    ground_truth_step=int(gt_step) if gt_step is not None else None,
                    predicted_agent=str(row.get("predicted_agent", ev.get("forecast_agent", ""))),
                    ground_truth_agent=gt_agent,
                    step_agent=str(row.get("step_agent", "")),
                    tokens=_parse_int_safe(row.get("tokens", 0), 0),
                    failure_reason=str(row.get("failure_reason", "")),
                    stage=stage,
                    traj_turns=traj_turns,
                )
            )
        else:
            agent = str(row.get("agent", "")).strip()
            model = str(row.get("model", "")).strip()
            clean_iid = _strip_agent_model_prefix(raw_iid, agent, model)
            inst = (
                instances.get(raw_iid)
                or instances.get(f"{agent}_{model}_{clean_iid}")
                or instances.get(clean_iid)
            )
            gt_step: int | None = None
            if inst is not None and inst.ground_truth_step >= 0:
                gt_step = inst.ground_truth_step
            elif clean_iid in tol0_gt_map:
                gt_step = tol0_gt_map[clean_iid]
            traj_candidates = [
                rdir / f"{raw_iid}.traj",
                rdir / f"{agent}_{model}_{clean_iid}.traj",
                rdir / f"{clean_iid}.traj",
            ]
            traj_turns = []
            for tc in traj_candidates:
                if tc.exists():
                    try:
                        loaded = read_json_safe(tc)
                        if isinstance(loaded, list):
                            traj_turns = loaded
                    except Exception:
                        traj_turns = []
                    break
            stage = str(row.get("stage", "")).strip() or _extract_stage_from_traj(traj_turns)
            records.append(
                RunRecord(
                    instance_id=clean_iid,
                    raw_instance_id=raw_iid,
                    benchmark="rootse",
                    agent=agent or (inst.agent if inst else "unknown"),
                    model=model or (inst.model if inst else "unknown"),
                    predicted_step=_parse_int_safe(row.get("failure_id", -1), -1),
                    ground_truth_step=gt_step,
                    tokens=_parse_int_safe(row.get("tokens", 0), 0),
                    failure_reason=str(row.get("failure_reason", "")),
                    stage=stage,
                    traj_turns=traj_turns,
                )
            )

    return records, instances
