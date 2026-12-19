"""CLI entry point for TrajAudit diagnostics, calibration, SSF audit, and HTML trace viewer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ._io import NormalizedInstance, NormalizedStep, load_dataset_instances, write_text_safe
from .calibration import evaluate_run_directory
from .html_viewer import generate_html_report
from .ssf_audit import audit_ssf_corpus


def _unique_instances(inst_map: dict[str, NormalizedInstance]) -> list[NormalizedInstance]:
    seen: set[str] = set()
    out: list[NormalizedInstance] = []
    for inst in inst_map.values():
        uid = f"{inst.agent}_{inst.model}_{inst.instance_id}"
        if uid not in seen:
            seen.add(uid)
            out.append(inst)
    return out


def _build_synthetic_demo(out_dir: Path) -> tuple[Path, Path]:
    """Create a schema-exact SYNTHETIC_DEMO fixture directory for offline smoke testing."""
    demo_data_dir = out_dir / "_demo_fixture"
    demo_run_dir = out_dir / "_demo_run"
    demo_data_dir.mkdir(parents=True, exist_ok=True)
    demo_run_dir.mkdir(parents=True, exist_ok=True)

    csv_lines = ["agent,model,instance_id,failure_id,failure_reason,tokens"]
    for idx in range(12):
        iid = f"instance_demo__repo-{idx:02d}"
        gt_step = 2 if idx % 2 == 0 else 1
        pred_step = gt_step if idx < 7 else (gt_step + (1 if idx < 9 else 4))
        steps = [
            {"index": "0", "thought": "Inspect repository layout", "action": "ls -la", "observation": "src/ tests/ README.md"},
            {
                "index": "1",
                "thought": "Run test suite",
                "action": "pytest tests/test_core.py",
                "observation": ("AssertionError: expected 42 != 41" if idx % 2 == 1 else "x" * 340 + " silent output"),
            },
            {
                "index": "2",
                "thought": "Apply edit",
                "action": "str_replace src/core.py",
                "observation": ("File updated without diff header" if idx % 2 == 0 else "Traceback: ValueError in parse()"),
            },
            {"index": "3", "thought": "Re-run pytest", "action": "pytest tests/test_core.py", "observation": "1 failed in 0.2s"},
        ]
        inst_json = {
            "repo": "demo/repo",
            "instance_id": iid,
            "repo_language": "python" if idx % 3 != 0 else "go",
            "original_traj": steps,
            "original_mission_prompt": f"SYNTHETIC_DEMO task {idx}",
            "failed_tests": {"t1": {"code": "assert f(1) == 42", "error_description": "AssertionError", "expected": "fail_to_pass"}},
            "failure_reason": "Synthetic demo failure",
            "failure_id": str(gt_step),
            "agent": "swe-agent" if idx % 2 == 0 else "openhands",
            "model": "demo-model",
        }
        write_text_safe(demo_data_dir / f"{iid}.json", json.dumps(inst_json, indent=2))

        turns = []
        n_t = 1 if pred_step == gt_step else 3
        for t in range(n_t - 1):
            turns.append(
                {
                    "action": f"view_observation {t}",
                    "thought": f"Checking step {t} vs step {gt_step}",
                    "observation": steps[t]["observation"],
                    "query": [{"role": "user", "content": "originated during the **Code Implementation** stage"}],
                }
            )
        turns.append(
            {
                "action": f"submit_result {pred_step} Synthetic explanation",
                "thought": f"Concluding step {pred_step}",
                "observation": f"Final Conclusion: {pred_step}",
                "query": [{"role": "user", "content": "originated during the **Code Implementation** stage"}],
            }
        )
        raw_iid = f"{inst_json['agent']}_{inst_json['model']}_{iid}"
        write_text_safe(demo_run_dir / f"{raw_iid}.traj", json.dumps(turns, indent=2))
        csv_lines.append(f"{inst_json['agent']},{inst_json['model']},{raw_iid},{pred_step},Synthetic explanation,{12000 + idx * 1500}")

    write_text_safe(demo_run_dir / "result.csv", "\n".join(csv_lines) + "\n")
    return demo_run_dir, demo_data_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m TrajAudit.diagnostics",
        description="TrajAudit SSF over-folding auditor, trace uncertainty calibration, and HTML trace viewer.",
    )
    parser.add_argument("--run-dir", type=str, default=None, help="Path to TrajAudit output run directory (with result.csv / .traj).")
    parser.add_argument("--dataset", type=str, default=None, help="Path to RootSE JSONL/directory or WhoAndWhen directory.")
    parser.add_argument("--out", type=str, required=True, help="Output directory for diagnostics JSON and audit_report.html.")
    parser.add_argument("--audit-ssf-only", action="store_true", help="Audit SSF over-folding directly on --dataset without an LLM run directory.")
    parser.add_argument("--demo", action="store_true", help="Run offline SYNTHETIC_DEMO fixture and write audit_report.html.")

    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        demo_run_dir, demo_data_dir = _build_synthetic_demo(out_dir)
        inst_list = _unique_instances(load_dataset_instances(demo_data_dir))
        ssf_res = audit_ssf_corpus(inst_list)
        cal_res = evaluate_run_directory(demo_run_dir, dataset_path=demo_data_dir)
        write_text_safe(out_dir / "ssf_audit.json", json.dumps(ssf_res, indent=2))
        write_text_safe(out_dir / "calibration_report.json", json.dumps(cal_res, indent=2))
        html_path = generate_html_report(
            out_path=out_dir / "audit_report.html",
            instances=inst_list,
            run_dir=demo_run_dir,
            dataset_path=demo_data_dir,
            provenance="SYNTHETIC_DEMO",
            title="TrajAudit Diagnostics — SYNTHETIC_DEMO",
        )
        print(f"[SYNTHETIC_DEMO] Wrote {html_path}")
        return 0

    if args.audit_ssf_only:
        if not args.dataset:
            parser.error("--audit-ssf-only requires --dataset")
        inst_list = _unique_instances(load_dataset_instances(args.dataset))
        ssf_res = audit_ssf_corpus(inst_list)
        write_text_safe(out_dir / "ssf_audit.json", json.dumps(ssf_res, indent=2))
        html_path = generate_html_report(
            out_path=out_dir / "audit_report.html",
            instances=inst_list,
            run_dir=None,
            provenance="AUDIT_SSF_ONLY",
            title="TrajAudit SSF Over-Folding Audit",
        )
        ov = ssf_res["overall"]
        print(
            f"[SSF_AUDIT] N={ov['n']} | CharComp={ov['char_compression_ratio']:.4f} "
            f"| OFR@0={ov['ofr_at_0']:.4f} | OFR@+-1={ov['ofr_at_pm1']:.4f} | HTML={html_path}"
        )
        return 0

    if not args.run_dir:
        parser.error("Provide --run-dir, --audit-ssf-only, or --demo")

    inst_list = _unique_instances(load_dataset_instances(args.dataset)) if args.dataset else []
    cal_res = evaluate_run_directory(args.run_dir, dataset_path=args.dataset)
    write_text_safe(out_dir / "calibration_report.json", json.dumps(cal_res, indent=2))
    if inst_list:
        from ._io import load_run_directory

        records, _ = load_run_directory(args.run_dir, dataset_path=args.dataset)
        ssf_res = audit_ssf_corpus(inst_list, run_records=records)
        write_text_safe(out_dir / "ssf_audit.json", json.dumps(ssf_res, indent=2))

    html_path = generate_html_report(
        out_path=out_dir / "audit_report.html",
        instances=inst_list,
        run_dir=args.run_dir,
        dataset_path=args.dataset,
        provenance="TRAJAUDIT_RUN",
        title="TrajAudit Diagnostics & Trace Inspector",
    )
    print(
        f"[RUN_AUDIT] N={cal_res['n']} | Tol@0={cal_res['tol_at_0']:.4f} "
        f"| Tol@1={cal_res['tol_at_1']:.4f} | Tol@3={cal_res['tol_at_3']:.4f} | HTML={html_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
