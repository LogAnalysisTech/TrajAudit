"""Semantic Saliency Folding (SSF) Over-Folding Auditor."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ._io import NormalizedInstance, RunRecord, base_agent_name

# Exact constants from utils.py (RootSE) and fault_localization_who_and_when.py (Who&When)
SSF_ERROR_KEYWORDS: tuple[str, ...] = (
    "exception",
    "fail",
    "error",
    "traceback",
    "invalid",
    "fatal",
)
SSF_LENGTH_THRESHOLD: int = 300
SSF_PATCH_PATTERN = re.compile(r"--- [ab]/|\+\+\+ [ab]/|@@ -\d+,\d+ \+\d+,\d+ @@")
WHO_AND_WHEN_OBS_AGENTS: frozenset[str] = frozenset(
    {"WebSurfer", "FileSurfer", "ComputerTerminal", "Computer_terminal"}
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "your", "can", "will", "all",
        "any", "use", "using", "into", "out", "file", "line", "step", "result",
        "none", "true", "false", "def", "class", "return", "import", "self",
    }
)

_CUE_PATTERNS: dict[str, re.Pattern[str]] = {
    "assertion_or_mismatch": re.compile(r"\b(assert\w*|mismatch|expected|actual|!=|==)\b", re.I),
    "empty_or_no_output": re.compile(r"(^\s*$|no matches|not found|0 results|empty|nothing to commit)", re.I),
    "path_or_missing_symbol": re.compile(r"(no such file|cannot find|does not exist|could not find|unknown)", re.I),
    "test_count_or_status": re.compile(r"\b(\d+\s+(passed|failed|skipped|errors?)|exit code\s*[1-9]\d*|status\s*[1-9]\d*)\b", re.I),
    "patch_or_edit_rejection": re.compile(r"(did not apply|no changes|already exists|hunk|not replaced|unchanged)", re.I),
    "timeout_or_warning": re.compile(r"\b(timeout|timed out|warning|deprecated|permission denied|denied)\b", re.I),
}


def _approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4.0))


def _fold_step_custom(
    text: str,
    keywords: Sequence[str],
    length_threshold: int,
    preserve_patch: bool = True,
) -> tuple[str, bool, str]:
    """Fold a single observation using SSF rules; returns (folded_text, is_folded, reason)."""
    length = len(text)
    if preserve_patch and SSF_PATCH_PATTERN.search(text):
        return text, False, "patch_retained"

    text_lower = text.lower()
    has_keyword = any(kw in text_lower for kw in keywords)

    if length > length_threshold:
        # Mirrors utils.fold_traj exact branch: length > 300 folds regardless of keywords.
        reason = "length_gt_threshold_with_kw" if has_keyword else "length_gt_threshold_no_kw"
        folded = f"[Folded {length} characters. Please invoke API to see full context.]"
        return folded, True, reason

    if has_keyword:
        return text, False, "keyword_retained"

    folded = f"[Folded {length} chars (No errors/exceptions detected). Please invoke API to see full context.]"
    return folded, True, "short_no_keyword"


def apply_ssf_to_steps(
    instance: NormalizedInstance,
    keywords: Sequence[str] | None = None,
    length_threshold: int | None = None,
    preserve_patch: bool = True,
    keyword_overrides_length: bool = False,
) -> tuple[list[str], list[bool], list[str]]:
    """Apply TrajAudit's exact SSF truncation (or parameterized variant) to an instance.

    When default parameters are used on RootSE instances, invokes `utils.fold_traj` directly
    if `utils` and `config` are importable, guaranteeing 100% upstream parity.
    """
    kws = tuple(k.lower() for k in (keywords if keywords is not None else SSF_ERROR_KEYWORDS))
    thresh = SSF_LENGTH_THRESHOLD if length_threshold is None else int(length_threshold)
    is_default_rootse = (
        instance.benchmark == "rootse"
        and kws == SSF_ERROR_KEYWORDS
        and thresh == SSF_LENGTH_THRESHOLD
        and preserve_patch
        and not keyword_overrides_length
    )

    if is_default_rootse:
        try:
            import config  # type: ignore
            from utils import fold_traj  # type: ignore

            prev = getattr(config, "WITH_CONTEXT_AWARE_TRUNCATION", True)
            raw_list = [
                json.dumps({"observation": s.observation}, ensure_ascii=False)
                for s in instance.steps
            ]
            try:
                config.WITH_CONTEXT_AWARE_TRUNCATION = True
                folded_jsons = fold_traj(raw_list, ["observation"])
            finally:
                config.WITH_CONTEXT_AWARE_TRUNCATION = prev

            folded_texts: list[str] = []
            is_folded: list[bool] = []
            reasons: list[str] = []
            for step, fj in zip(instance.steps, folded_jsons):
                obs_folded = json.loads(fj).get("observation", "")
                folded_texts.append(obs_folded)
                _, flag, reason = _fold_step_custom(step.observation, kws, thresh, preserve_patch)
                # Parity check with upstream fold_traj output
                actual_folded = obs_folded != step.observation
                is_folded.append(actual_folded)
                reasons.append(reason if actual_folded else ("patch_retained" if SSF_PATCH_PATTERN.search(step.observation) else "keyword_retained"))
            return folded_texts, is_folded, reasons
        except ImportError:
            pass

    folded_texts = []
    is_folded = []
    reasons = []
    for step in instance.steps:
        if instance.benchmark == "who_and_when" and base_agent_name(step.agent) not in WHO_AND_WHEN_OBS_AGENTS:
            folded_texts.append(step.observation)
            is_folded.append(False)
            reasons.append("non_tool_agent")
            continue

        if keyword_overrides_length:
            text_lower = step.observation.lower()
            if (preserve_patch and SSF_PATCH_PATTERN.search(step.observation)) or any(kw in text_lower for kw in kws):
                folded_texts.append(step.observation)
                is_folded.append(False)
                reasons.append("keyword_or_patch_retained")
                continue

        ft, flag, reason = _fold_step_custom(step.observation, kws, thresh, preserve_patch)
        folded_texts.append(ft)
        is_folded.append(flag)
        reasons.append(reason)

    return folded_texts, is_folded, reasons


@dataclass
class SSFInstanceAudit:
    instance_id: str
    agent: str
    model: str
    language: str
    ground_truth_step: int
    n_steps: int
    raw_chars: int
    folded_chars: int
    raw_tokens: int
    folded_tokens: int
    char_compression_ratio: float
    token_compression_ratio: float
    folded_flags: list[bool] = field(default_factory=list)
    fold_reasons: list[str] = field(default_factory=list)
    overfolded_at_0: bool = False
    overfolded_at_pm1: bool = False
    gt_fold_reason: str = ""


def audit_ssf_instance(
    instance: NormalizedInstance,
    keywords: Sequence[str] | None = None,
    length_threshold: int | None = None,
    preserve_patch: bool = True,
    keyword_overrides_length: bool = False,
) -> SSFInstanceAudit:
    """Audit SSF compression and ground-truth over-folding for a single instance."""
    folded_texts, flags, reasons = apply_ssf_to_steps(
        instance,
        keywords=keywords,
        length_threshold=length_threshold,
        preserve_patch=preserve_patch,
        keyword_overrides_length=keyword_overrides_length,
    )
    raw_chars = sum(len(s.observation) for s in instance.steps)
    folded_chars = sum(len(ft) for ft in folded_texts)
    raw_tokens = sum(_approx_tokens(s.observation) for s in instance.steps)
    folded_tokens = sum(_approx_tokens(ft) for ft in folded_texts)

    char_comp = (raw_chars - folded_chars) / raw_chars if raw_chars > 0 else 0.0
    tok_comp = (raw_tokens - folded_tokens) / raw_tokens if raw_tokens > 0 else 0.0

    gt = instance.ground_truth_step
    n_steps = len(instance.steps)
    ofr0 = False
    ofr1 = False
    gt_reason = ""
    if 0 <= gt < n_steps:
        ofr0 = bool(flags[gt])
        gt_reason = reasons[gt]
        lo = max(0, gt - 1)
        hi = min(n_steps - 1, gt + 1)
        ofr1 = any(flags[idx] for idx in range(lo, hi + 1))

    return SSFInstanceAudit(
        instance_id=instance.instance_id,
        agent=instance.agent,
        model=instance.model,
        language=instance.language,
        ground_truth_step=gt,
        n_steps=n_steps,
        raw_chars=raw_chars,
        folded_chars=folded_chars,
        raw_tokens=raw_tokens,
        folded_tokens=folded_tokens,
        char_compression_ratio=max(0.0, min(1.0, char_comp)),
        token_compression_ratio=max(0.0, min(1.0, tok_comp)),
        folded_flags=flags,
        fold_reasons=reasons,
        overfolded_at_0=ofr0,
        overfolded_at_pm1=ofr1,
        gt_fold_reason=gt_reason,
    )


def _extract_missed_cues(overfolded_texts: Sequence[str], top_k: int = 15) -> dict[str, Any]:
    unigram_counts: Counter[str] = Counter()
    bigram_counts: Counter[str] = Counter()
    pattern_counts: Counter[str] = Counter()

    for txt in overfolded_texts:
        tokens = re.findall(r"[a-z_][a-z0-9_]{2,}", txt.lower())
        filtered = [t for t in tokens if t not in _STOPWORDS and len(t) <= 32]
        # Count per-document presence + frequency cleanly
        unigram_counts.update(set(filtered))
        bigrams = {f"{filtered[i]} {filtered[i + 1]}" for i in range(len(filtered) - 1)}
        bigram_counts.update(bigrams)
        for pname, pat in _CUE_PATTERNS.items():
            if pat.search(txt):
                pattern_counts[pname] += 1

    return {
        "n_overfolded_gt_steps": len(overfolded_texts),
        "top_unigrams": [{"token": k, "doc_freq": v} for k, v in unigram_counts.most_common(top_k)],
        "top_bigrams": [{"bigram": k, "doc_freq": v} for k, v in bigram_counts.most_common(top_k)],
        "pattern_hits": dict(pattern_counts.most_common()),
    }


def _aggregate_group(audits: Sequence[SSFInstanceAudit]) -> dict[str, Any]:
    n = len(audits)
    if n == 0:
        return {
            "n": 0,
            "char_compression_ratio": 0.0,
            "token_compression_ratio": 0.0,
            "ofr_at_0": 0.0,
            "ofr_at_pm1": 0.0,
            "overfolded_at_0_count": 0,
            "overfolded_at_pm1_count": 0,
        }
    total_raw_c = sum(a.raw_chars for a in audits)
    total_fold_c = sum(a.folded_chars for a in audits)
    total_raw_t = sum(a.raw_tokens for a in audits)
    total_fold_t = sum(a.folded_tokens for a in audits)
    valid_gt = [a for a in audits if 0 <= a.ground_truth_step < a.n_steps]
    denom = max(len(valid_gt), 1)
    c0 = sum(1 for a in valid_gt if a.overfolded_at_0)
    c1 = sum(1 for a in valid_gt if a.overfolded_at_pm1)
    return {
        "n": n,
        "n_valid_gt": len(valid_gt),
        "raw_chars": total_raw_c,
        "folded_chars": total_fold_c,
        "char_compression_ratio": (total_raw_c - total_fold_c) / total_raw_c if total_raw_c > 0 else 0.0,
        "token_compression_ratio": (total_raw_t - total_fold_t) / total_raw_t if total_raw_t > 0 else 0.0,
        "mean_instance_char_compression": sum(a.char_compression_ratio for a in audits) / n,
        "ofr_at_0": c0 / denom,
        "ofr_at_pm1": c1 / denom,
        "overfolded_at_0_count": c0,
        "overfolded_at_pm1_count": c1,
    }


def audit_ssf_corpus(
    instances: Iterable[NormalizedInstance],
    run_records: Sequence[RunRecord] | None = None,
    keywords: Sequence[str] | None = None,
    length_threshold: int | None = None,
    preserve_patch: bool = True,
    keyword_overrides_length: bool = False,
) -> dict[str, Any]:
    """Audit SSF over a corpus of instances with stratified breakdowns and cue diagnostics."""
    inst_list = list(instances)
    audits: list[SSFInstanceAudit] = []
    overfolded_gt_texts: list[str] = []
    gt_fold_reason_counts: Counter[str] = Counter()

    inst_by_key: dict[str, NormalizedInstance] = {}
    audit_by_key: dict[str, SSFInstanceAudit] = {}

    for inst in inst_list:
        aud = audit_ssf_instance(
            inst,
            keywords=keywords,
            length_threshold=length_threshold,
            preserve_patch=preserve_patch,
            keyword_overrides_length=keyword_overrides_length,
        )
        audits.append(aud)
        key = f"{inst.agent}_{inst.model}_{inst.instance_id}"
        inst_by_key[key] = inst
        inst_by_key.setdefault(inst.instance_id, inst)
        audit_by_key[key] = aud
        audit_by_key.setdefault(inst.instance_id, aud)

        if 0 <= inst.ground_truth_step < len(inst.steps):
            gt_fold_reason_counts[aud.gt_fold_reason] += 1
            if aud.overfolded_at_0:
                overfolded_gt_texts.append(inst.steps[inst.ground_truth_step].observation)

    by_agent_map: dict[str, list[SSFInstanceAudit]] = defaultdict(list)
    by_lang_map: dict[str, list[SSFInstanceAudit]] = defaultdict(list)
    for aud in audits:
        by_agent_map[aud.agent].append(aud)
        by_lang_map[aud.language].append(aud)

    outcome_breakdown: dict[str, Any] = {}
    if run_records:
        unfolded_hits: list[int] = []
        overfolded_hits: list[int] = []
        for rec in run_records:
            aud = audit_by_key.get(rec.raw_instance_id) or audit_by_key.get(rec.instance_id)
            if aud is None or rec.ground_truth_step is None or rec.ground_truth_step < 0:
                continue
            hit = int(rec.predicted_step == rec.ground_truth_step)
            if aud.overfolded_at_0:
                overfolded_hits.append(hit)
            else:
                unfolded_hits.append(hit)
        outcome_breakdown = {
            "unfolded_gt": {
                "n": len(unfolded_hits),
                "tol_at_0": sum(unfolded_hits) / len(unfolded_hits) if unfolded_hits else 0.0,
            },
            "overfolded_gt": {
                "n": len(overfolded_hits),
                "tol_at_0": sum(overfolded_hits) / len(overfolded_hits) if overfolded_hits else 0.0,
            },
        }

    return {
        "overall": _aggregate_group(audits),
        "by_agent": {k: _aggregate_group(v) for k, v in sorted(by_agent_map.items())},
        "by_language": {k: _aggregate_group(v) for k, v in sorted(by_lang_map.items())},
        "by_outcome": outcome_breakdown,
        "gt_fold_reasons": dict(gt_fold_reason_counts),
        "missed_cue_diagnostics": _extract_missed_cues(overfolded_gt_texts),
        "per_instance": [
            {
                "instance_id": a.instance_id,
                "agent": a.agent,
                "model": a.model,
                "language": a.language,
                "ground_truth_step": a.ground_truth_step,
                "n_steps": a.n_steps,
                "char_compression_ratio": a.char_compression_ratio,
                "token_compression_ratio": a.token_compression_ratio,
                "overfolded_at_0": a.overfolded_at_0,
                "overfolded_at_pm1": a.overfolded_at_pm1,
                "gt_fold_reason": a.gt_fold_reason,
                "folded_flags": a.folded_flags,
            }
            for a in audits
        ],
    }
