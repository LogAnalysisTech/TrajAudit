"""Trace-based uncertainty feature extraction, pure-NumPy/SciPy calibration, and risk-coverage evaluation."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import optimize, stats

from ._io import NormalizedInstance, RunRecord, base_agent_name, load_run_directory

_STEP_MENTION_RE = re.compile(r"\b(?:step|index)\s*#?\s*(\d+)\b", re.I)
_VIEW_OBS_RE = re.compile(r"^\s*view_observation\s+(.+)$", re.I)

_PFR_EXPECTED_REGION: dict[str, tuple[float, float]] = {
    # RootSE 6-stage taxonomy
    "information seeking": (0.0, 0.45),
    "requirement analysis": (0.0, 0.45),
    "strategy planning": (0.15, 0.75),
    "code implementation": (0.20, 0.85),
    "validation & feedback": (0.45, 1.0),
    "context management": (0.35, 1.0),
    # Who&When 6-stage taxonomy
    "task understanding": (0.0, 0.45),
    "planning & delegation": (0.15, 0.75),
    "tool execution & reasoning": (0.20, 0.85),
    "verification & answer synthesis": (0.45, 1.0),
    "coordination & context management": (0.35, 1.0),
}


@dataclass
class TraceFeatures:
    instance_id: str
    n_turns: int
    step_revisions: int
    token_ratio: float
    pfr_alignment: float
    parse_fallback: bool
    view_calls: int
    norm_pred_pos: float
    heuristic_risk: float

    def to_vector(self) -> list[float]:
        return [
            float(self.n_turns),
            float(self.step_revisions),
            float(self.token_ratio),
            float(self.pfr_alignment),
            1.0 if self.parse_fallback else 0.0,
            float(self.view_calls),
            float(self.norm_pred_pos),
        ]


def _clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=float), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_prob(p)
    return np.log(pc / (1.0 - pc))


def _binary_nll(y: np.ndarray, p: np.ndarray) -> float:
    pc = _clip_prob(p)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


class TemperatureScaler:
    """Single-parameter post-hoc probability temperature scaling on logits."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, probs: Sequence[float] | np.ndarray, y_true: Sequence[int] | np.ndarray) -> "TemperatureScaler":
        y = np.asarray(y_true, dtype=float)
        p = np.asarray(probs, dtype=float)
        if len(y) < 2 or len(np.unique(y)) < 2:
            self.temperature = 1.0
            return self
        logits = _logit(p)

        def obj(t: float) -> float:
            return _binary_nll(y, _sigmoid(logits / max(t, 1e-3)))

        res = optimize.minimize_scalar(obj, bounds=(0.05, 20.0), method="bounded")
        self.temperature = float(res.x) if res.success else 1.0
        return self

    def predict_proba(self, probs: Sequence[float] | np.ndarray) -> np.ndarray:
        logits = _logit(np.asarray(probs, dtype=float))
        return _clip_prob(_sigmoid(logits / max(self.temperature, 1e-3)))


class PlattCalibrator:
    """Two-parameter logistic (Platt) calibration on logits with tiny L2 regularization."""

    def __init__(self, l2_reg: float = 1e-3) -> None:
        self.l2_reg = float(l2_reg)
        self.a: float = 1.0
        self.b: float = 0.0

    def fit(self, scores_or_probs: Sequence[float] | np.ndarray, y_true: Sequence[int] | np.ndarray, from_probs: bool = True) -> "PlattCalibrator":
        y = np.asarray(y_true, dtype=float)
        x = _logit(np.asarray(scores_or_probs, dtype=float)) if from_probs else np.asarray(scores_or_probs, dtype=float)
        if len(y) < 2 or len(np.unique(y)) < 2:
            prior = float(np.mean(y)) if len(y) else 0.5
            self.a = 0.0
            self.b = float(_logit(np.array([prior]))[0])
            return self

        def obj(params: np.ndarray) -> float:
            a, b = params[0], params[1]
            p = _sigmoid(a * x + b)
            return _binary_nll(y, p) + 0.5 * self.l2_reg * (a * a + b * b)

        res = optimize.minimize(obj, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
        if res.success or res.x is not None:
            self.a = float(res.x[0])
            self.b = float(res.x[1])
        return self

    def predict_proba(self, scores_or_probs: Sequence[float] | np.ndarray, from_probs: bool = True) -> np.ndarray:
        x = _logit(np.asarray(scores_or_probs, dtype=float)) if from_probs else np.asarray(scores_or_probs, dtype=float)
        return _clip_prob(_sigmoid(self.a * x + self.b))


class IsotonicCalibrator:
    """Pure-NumPy Pool Adjacent Violators Algorithm (PAVA) isotonic probability calibrator."""

    def __init__(self) -> None:
        self.x_thresholds: np.ndarray = np.array([0.0, 1.0], dtype=float)
        self.y_values: np.ndarray = np.array([0.5, 0.5], dtype=float)

    def fit(self, scores: Sequence[float] | np.ndarray, y_true: Sequence[int] | np.ndarray) -> "IsotonicCalibrator":
        x = np.asarray(scores, dtype=float)
        y = np.asarray(y_true, dtype=float)
        if len(x) == 0:
            self.x_thresholds = np.array([0.0, 1.0], dtype=float)
            self.y_values = np.array([0.5, 0.5], dtype=float)
            return self

        order = np.argsort(x, kind="mergesort")
        x_sorted = x[order]
        y_sorted = y[order]

        # Collapse duplicate x values first with equal weights
        uniq_x: list[float] = []
        blocks_sum: list[float] = []
        blocks_w: list[float] = []
        for xi, yi in zip(x_sorted, y_sorted):
            if uniq_x and abs(xi - uniq_x[-1]) <= 1e-12:
                blocks_sum[-1] += float(yi)
                blocks_w[-1] += 1.0
            else:
                uniq_x.append(float(xi))
                blocks_sum.append(float(yi))
                blocks_w.append(1.0)

        # PAVA pooling: maintain blocks [sum, weight, max_x]
        pava: list[list[float]] = []
        for xi, s_val, w_val in zip(uniq_x, blocks_sum, blocks_w):
            pava.append([s_val, w_val, xi, xi])  # [sum, weight, min_x, max_x]
            while len(pava) >= 2:
                prev_mean = pava[-2][0] / pava[-2][1]
                curr_mean = pava[-1][0] / pava[-1][1]
                if prev_mean > curr_mean:
                    last = pava.pop()
                    pava[-1][0] += last[0]
                    pava[-1][1] += last[1]
                    pava[-1][3] = last[3]
                else:
                    break

        xs: list[float] = []
        ys: list[float] = []
        for s_val, w_val, min_x, max_x in pava:
            val = float(np.clip(s_val / w_val, 1e-6, 1.0 - 1e-6))
            xs.append(min_x)
            ys.append(val)
            if max_x > min_x:
                xs.append(max_x)
                ys.append(val)

        self.x_thresholds = np.asarray(xs, dtype=float)
        self.y_values = np.asarray(ys, dtype=float)
        return self

    def predict_proba(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        x = np.asarray(scores, dtype=float)
        if len(self.x_thresholds) == 0:
            return np.full_like(x, 0.5, dtype=float)
        if len(self.x_thresholds) == 1:
            return np.full_like(x, float(self.y_values[0]), dtype=float)
        preds = np.interp(x, self.x_thresholds, self.y_values)
        return _clip_prob(preds)


def _fit_logistic_scorer(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, float]:
    """Fit L2-regularized logistic regression using SciPy L-BFGS-B."""
    n_samples, n_features = X.shape
    if n_samples < 2 or len(np.unique(y)) < 2:
        prior = float(np.mean(y)) if n_samples > 0 else 0.5
        return np.zeros(n_features, dtype=float), float(_logit(np.array([prior]))[0])

    def obj(params: np.ndarray) -> float:
        w = params[:-1]
        b = params[-1]
        p = _sigmoid(X @ w + b)
        return _binary_nll(y, p) + 0.5 * (l2 / max(n_samples, 1)) * float(np.dot(w, w))

    res = optimize.minimize(obj, x0=np.zeros(n_features + 1, dtype=float), method="L-BFGS-B")
    return res.x[:-1], float(res.x[-1])


def extract_trace_features(
    record: RunRecord,
    instance: NormalizedInstance | None = None,
    median_tokens: float = 1.0,
) -> TraceFeatures:
    """Extract interpretable uncertainty features from a TrajAudit .traj and RunRecord."""
    turns = record.traj_turns or []
    n_turns = len(turns)
    candidate_steps: set[int] = set()
    view_calls = 0
    hit_final_constraint = False

    for turn in turns:
        action = str(turn.get("action", "") or "").strip()
        thought = str(turn.get("thought", "") or "")
        m_view = _VIEW_OBS_RE.match(action)
        if m_view:
            view_calls += 1
            for tok in m_view.group(1).replace(",", " ").split():
                if tok.lstrip("-").isdigit():
                    val = int(tok)
                    if val >= 0:
                        candidate_steps.add(val)

        for m in _STEP_MENTION_RE.finditer(thought):
            val = int(m.group(1))
            if val >= 0:
                candidate_steps.add(val)

        query = turn.get("query") or []
        for msg in query:
            if isinstance(msg, dict) and "[SYSTEM CONSTRAINT]" in str(msg.get("content", "")):
                hit_final_constraint = True

    if record.predicted_step >= 0:
        candidate_steps.add(record.predicted_step)

    step_revisions = len(candidate_steps)
    denom_tokens = median_tokens if median_tokens > 0 else 1.0
    token_ratio = float(record.tokens) / denom_tokens if record.tokens > 0 else 1.0

    n_steps = len(instance.steps) if instance is not None else 0
    norm_pred_pos = 0.5
    if record.predicted_step >= 0 and n_steps > 1:
        norm_pred_pos = float(np.clip(record.predicted_step / float(n_steps - 1), 0.0, 1.0))

    stage_key = record.stage.strip().lower()
    if record.predicted_step < 0:
        pfr_alignment = 0.0
    elif stage_key in _PFR_EXPECTED_REGION and n_steps > 1:
        lo, hi = _PFR_EXPECTED_REGION[stage_key]
        pfr_alignment = 1.0 if (lo <= norm_pred_pos <= hi) else 0.0
    else:
        pfr_alignment = 0.5

    reason_low = (record.failure_reason or "").lower()
    parse_fallback = bool(
        record.predicted_step < 0
        or hit_final_constraint
        or "not a valid json" in reason_low
        or "no submit_result" in reason_low
    )

    # Unsupervised heuristic risk score in (0, 1) combining trace friction indicators
    raw_risk = (
        0.35 * min(1.0, max(0, n_turns - 1) / 4.0)
        + 0.25 * min(1.0, max(0, step_revisions - 1) / 5.0)
        + 0.20 * min(1.0, max(0.0, token_ratio - 1.0) / 2.0)
        + 0.15 * (1.0 - pfr_alignment)
        + 0.35 * (1.0 if parse_fallback else 0.0)
    )
    heuristic_risk = float(np.clip(_sigmoid(np.array([2.2 * (raw_risk - 0.45)]))[0], 1e-4, 1.0 - 1e-4))

    return TraceFeatures(
        instance_id=record.instance_id,
        n_turns=n_turns,
        step_revisions=step_revisions,
        token_ratio=token_ratio,
        pfr_alignment=pfr_alignment,
        parse_fallback=parse_fallback,
        view_calls=view_calls,
        norm_pred_pos=norm_pred_pos,
        heuristic_risk=heuristic_risk,
    )


def auroc(y_true: Sequence[int] | np.ndarray, y_score: Sequence[float] | np.ndarray) -> float:
    """Compute exact Mann-Whitney U AUROC (0.5 fallback on single-class inputs)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    pos = y == 1
    neg = y == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = stats.rankdata(s, method="average")
    u = float(np.sum(ranks[pos])) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def uniform_ece(y_true: Sequence[int] | np.ndarray, y_prob: Sequence[float] | np.ndarray, n_bins: int = 10) -> float:
    """Equal-width Expected Calibration Error over [0, 1]."""
    y = np.asarray(y_true, dtype=float)
    p = _clip_prob(np.asarray(y_prob, dtype=float))
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def adaptive_ece(y_true: Sequence[int] | np.ndarray, y_prob: Sequence[float] | np.ndarray, n_bins: int = 10) -> float:
    """Equal-mass (quantile-binned) Expected Calibration Error."""
    y = np.asarray(y_true, dtype=float)
    p = _clip_prob(np.asarray(y_prob, dtype=float))
    n = len(y)
    if n == 0:
        return 0.0
    order = np.argsort(p, kind="mergesort")
    y_s = y[order]
    p_s = p[order]
    bins = min(n_bins, n)
    splits = np.array_split(np.arange(n), bins)
    ece = 0.0
    for idx in splits:
        if len(idx) == 0:
            continue
        ece += (len(idx) / n) * abs(float(np.mean(y_s[idx])) - float(np.mean(p_s[idx])))
    return float(ece)


def brier_score(y_true: Sequence[int] | np.ndarray, y_prob: Sequence[float] | np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    if len(y) == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def risk_coverage_curve(
    y_true: Sequence[int] | np.ndarray,
    y_risk: Sequence[float] | np.ndarray,
    coverages: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute selective risk (1 - accuracy) & accuracy across coverage levels 1.0 -> 0.60."""
    y = np.asarray(y_true, dtype=float)
    r = np.asarray(y_risk, dtype=float)
    n = len(y)
    if coverages is None:
        coverages = [round(c, 2) for c in np.linspace(1.0, 0.60, 9)]
    if n == 0:
        return {"points": [], "aurc": 0.0, "tol0_at_80_coverage": 0.0}

    # Sort by lowest risk (highest confidence) first
    order = np.argsort(r, kind="mergesort")
    y_sorted = y[order]

    points = []
    cov_vals = []
    risk_vals = []
    for cov in sorted(coverages):
        k = max(1, int(round(cov * n)))
        acc = float(np.mean(y_sorted[:k]))
        risk = 1.0 - acc
        points.append({"coverage": float(cov), "n_kept": k, "accuracy": acc, "risk": risk})
        cov_vals.append(float(cov))
        risk_vals.append(risk)

    if hasattr(np, "trapezoid"):
        area = float(np.trapezoid(risk_vals, cov_vals))
    else:
        area = float(np.trapz(risk_vals, cov_vals))
    span = max(cov_vals[-1] - cov_vals[0], 1e-9)
    aurc = area / span

    # Exact 80% coverage lookup
    k80 = max(1, int(round(0.80 * n)))
    tol0_80 = float(np.mean(y_sorted[:k80]))
    return {
        "points": sorted(points, key=lambda d: d["coverage"], reverse=True),
        "aurc": aurc,
        "tol0_at_80_coverage": tol0_80,
    }


def mcnemar_exact_test(correct_a: Sequence[int] | np.ndarray, correct_b: Sequence[int] | np.ndarray) -> dict[str, Any]:
    """Exact two-sided binomial McNemar's test on paired correctness arrays."""
    a = np.asarray(correct_a, dtype=int)
    b = np.asarray(correct_b, dtype=int)
    if len(a) != len(b):
        raise ValueError("Paired correctness arrays must have equal length.")
    only_a = int(np.sum((a == 1) & (b == 0)))
    only_b = int(np.sum((a == 0) & (b == 1)))
    total_discordant = only_a + only_b
    if total_discordant == 0:
        return {"b_only_a": only_a, "c_only_b": only_b, "p_value": 1.0}
    res = stats.binomtest(only_a, n=total_discordant, p=0.5, alternative="two-sided")
    return {"b_only_a": only_a, "c_only_b": only_b, "p_value": float(res.pvalue)}


def _stratified_kfold_indices(y: np.ndarray, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pure-NumPy stratified k-fold splitting with graceful small-N / single-class fallback."""
    n = len(y)
    if n < 2:
        return []
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    min_class = min(len(pos_idx), len(neg_idx))
    if min_class < 2:
        # Fallback: standard k-fold (capped at n)
        k = min(n_splits, n)
        if k < 2:
            return []
        all_idx = np.arange(n)
        rng.shuffle(all_idx)
        chunks = np.array_split(all_idx, k)
        folds = []
        for i in range(k):
            val = chunks[i]
            tr = np.concatenate([chunks[j] for j in range(k) if j != i])
            folds.append((tr, val))
        return folds

    k = min(n_splits, min_class)
    pos_chunks = np.array_split(pos_idx, k)
    neg_chunks = np.array_split(neg_idx, k)
    folds = []
    for i in range(k):
        val = np.concatenate([pos_chunks[i], neg_chunks[i]])
        tr = np.concatenate([np.concatenate([pos_chunks[j], neg_chunks[j]]) for j in range(k) if j != i])
        folds.append((tr, val))
    return folds


def evaluate_calibration(
    y_true: Sequence[int] | np.ndarray,
    raw_probs: Sequence[float] | np.ndarray,
    feature_matrix: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run 5-fold stratified CV calibration comparing Raw, Temperature, Platt, and PAVA Isotonic."""
    y = np.asarray(y_true, dtype=int)
    raw = _clip_prob(np.asarray(raw_probs, dtype=float))
    n = len(y)
    if n == 0:
        return {
            "n": 0,
            "auroc_raw": 0.5,
            "auroc_trace_cv": 0.5,
            "methods": {},
            "risk_coverage": {"points": [], "aurc": 0.0, "tol0_at_80_coverage": 0.0},
            "oof_probs": {},
        }

    folds = _stratified_kfold_indices(y, n_splits=n_splits, seed=seed)
    oof_temp = raw.copy()
    oof_platt = raw.copy()
    oof_iso = raw.copy()
    oof_trace_raw = raw.copy()
    oof_trace_platt = raw.copy()
    oof_trace_iso = raw.copy()

    if folds:
        for tr_idx, val_idx in folds:
            y_tr, raw_tr = y[tr_idx], raw[tr_idx]
            raw_val = raw[val_idx]

            ts = TemperatureScaler().fit(raw_tr, y_tr)
            oof_temp[val_idx] = ts.predict_proba(raw_val)

            pl = PlattCalibrator().fit(raw_tr, y_tr, from_probs=True)
            oof_platt[val_idx] = pl.predict_proba(raw_val, from_probs=True)

            iso = IsotonicCalibrator().fit(raw_tr, y_tr)
            oof_iso[val_idx] = iso.predict_proba(raw_val)

            if feature_matrix is not None and feature_matrix.shape[0] == n:
                X_tr = feature_matrix[tr_idx]
                X_val = feature_matrix[val_idx]
                mu = np.mean(X_tr, axis=0)
                sd = np.where(np.std(X_tr, axis=0) > 1e-8, np.std(X_tr, axis=0), 1.0)
                X_tr_z = (X_tr - mu) / sd
                X_val_z = (X_val - mu) / sd
                w, b = _fit_logistic_scorer(X_tr_z, y_tr, l2=2.0)
                p_tr = _clip_prob(_sigmoid(X_tr_z @ w + b))
                p_val = _clip_prob(_sigmoid(X_val_z @ w + b))
                oof_trace_raw[val_idx] = p_val
                pl_t = PlattCalibrator().fit(p_tr, y_tr, from_probs=True)
                oof_trace_platt[val_idx] = pl_t.predict_proba(p_val, from_probs=True)
                iso_t = IsotonicCalibrator().fit(p_tr, y_tr)
                oof_trace_iso[val_idx] = iso_t.predict_proba(p_val)

    def _metrics(probs: np.ndarray) -> dict[str, float]:
        return {
            "auroc": auroc(y, probs),
            "uniform_ece": uniform_ece(y, probs),
            "adaptive_ece": adaptive_ece(y, probs),
            "brier": brier_score(y, probs),
        }

    methods = {
        "raw_score": _metrics(raw),
        "temperature_cv": _metrics(oof_temp),
        "platt_cv": _metrics(oof_platt),
        "isotonic_pava_cv": _metrics(oof_iso),
    }
    if feature_matrix is not None:
        methods["trace_logistic_cv"] = _metrics(oof_trace_raw)
        methods["trace_platt_cv"] = _metrics(oof_trace_platt)
        methods["trace_isotonic_cv"] = _metrics(oof_trace_iso)

    risk_scores = 1.0 - (oof_trace_raw if feature_matrix is not None else raw)
    rc = risk_coverage_curve(y, risk_scores)

    return {
        "n": n,
        "positive_rate": float(np.mean(y)),
        "n_folds": len(folds),
        "auroc_raw": auroc(y, raw),
        "auroc_trace_cv": auroc(y, oof_trace_raw) if feature_matrix is not None else auroc(y, raw),
        "methods": methods,
        "risk_coverage": rc,
        "oof_probs": {
            "raw": raw.tolist(),
            "temperature_cv": oof_temp.tolist(),
            "platt_cv": oof_platt.tolist(),
            "isotonic_pava_cv": oof_iso.tolist(),
            "trace_logistic_cv": oof_trace_raw.tolist(),
            "trace_isotonic_cv": oof_trace_iso.tolist(),
        },
    }


def evaluate_run_directory(
    run_dir: str | Path,
    dataset_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load a TrajAudit run directory, extract trace features, and compute all calibration & accuracy metrics."""
    records, instances = load_run_directory(run_dir, dataset_path=dataset_path)
    if not records:
        return {
            "n": 0,
            "benchmark": "unknown",
            "tol_at_0": 0.0,
            "tol_at_1": 0.0,
            "tol_at_3": 0.0,
            "avg_tokens": 0.0,
            "agent_accuracy": None,
            "calibration": evaluate_calibration([], []),
            "per_instance": [],
        }

    nonzero_tokens = [r.tokens for r in records if r.tokens > 0]
    median_tokens = float(np.median(nonzero_tokens)) if nonzero_tokens else 1.0

    features_list: list[TraceFeatures] = []
    per_instance_rows: list[dict[str, Any]] = []
    labeled_idx: list[int] = []
    y_tol0: list[int] = []
    raw_conf_labeled: list[float] = []
    X_rows: list[list[float]] = []

    tol0_hits, tol1_hits, tol3_hits = 0, 0, 0
    agent_hits = 0
    n_labeled = 0
    n_agent_labeled = 0

    for idx, rec in enumerate(records):
        inst = (
            instances.get(f"{rec.agent}:{rec.instance_id}")
            or instances.get(rec.raw_instance_id)
            or instances.get(f"{rec.agent}_{rec.model}_{rec.instance_id}")
            or instances.get(rec.instance_id)
        )
        feat = extract_trace_features(rec, instance=inst, median_tokens=median_tokens)
        features_list.append(feat)
        raw_conf = 1.0 - feat.heuristic_risk

        diff: int | None = None
        if rec.ground_truth_step is not None and rec.ground_truth_step >= 0:
            n_labeled += 1
            if rec.predicted_step >= 0:
                diff = abs(rec.predicted_step - rec.ground_truth_step)
                if diff <= 0:
                    tol0_hits += 1
                if diff <= 1:
                    tol1_hits += 1
                if diff <= 3:
                    tol3_hits += 1
            is_hit = int(diff == 0) if diff is not None else 0
            labeled_idx.append(idx)
            y_tol0.append(is_hit)
            raw_conf_labeled.append(raw_conf)
            X_rows.append(feat.to_vector())

        agent_hit: bool | None = None
        if rec.ground_truth_agent:
            n_agent_labeled += 1
            agent_hit = base_agent_name(rec.predicted_agent) == base_agent_name(rec.ground_truth_agent)
            if agent_hit:
                agent_hits += 1

        per_instance_rows.append(
            {
                "instance_id": rec.instance_id,
                "raw_instance_id": rec.raw_instance_id,
                "benchmark": rec.benchmark,
                "agent": rec.agent,
                "model": rec.model,
                "predicted_step": rec.predicted_step,
                "ground_truth_step": rec.ground_truth_step,
                "abs_error": diff,
                "tol_at_0": diff == 0 if diff is not None else None,
                "tol_at_1": diff is not None and diff <= 1,
                "tol_at_3": diff is not None and diff <= 3,
                "predicted_agent": rec.predicted_agent,
                "ground_truth_agent": rec.ground_truth_agent,
                "agent_match": agent_hit,
                "tokens": rec.tokens,
                "stage": rec.stage,
                "failure_reason": rec.failure_reason,
                "n_turns": feat.n_turns,
                "step_revisions": feat.step_revisions,
                "token_ratio": round(feat.token_ratio, 4),
                "pfr_alignment": feat.pfr_alignment,
                "parse_fallback": feat.parse_fallback,
                "view_calls": feat.view_calls,
                "heuristic_risk": round(feat.heuristic_risk, 4),
                "calibrated_risk": round(feat.heuristic_risk, 4),
            }
        )

    X_mat = np.asarray(X_rows, dtype=float) if X_rows else None
    cal = evaluate_calibration(y_tol0, raw_conf_labeled, feature_matrix=X_mat)
    if labeled_idx and "trace_isotonic_cv" in cal.get("oof_probs", {}):
        oof_p = cal["oof_probs"]["trace_isotonic_cv"]
        for pos, row_idx in enumerate(labeled_idx):
            per_instance_rows[row_idx]["calibrated_risk"] = round(float(1.0 - oof_p[pos]), 4)

    avg_tokens = sum(r.tokens for r in records) / len(records)
    return {
        "n": len(records),
        "n_labeled": n_labeled,
        "benchmark": records[0].benchmark,
        "tol_at_0": tol0_hits / n_labeled if n_labeled else 0.0,
        "tol_at_1": tol1_hits / n_labeled if n_labeled else 0.0,
        "tol_at_3": tol3_hits / n_labeled if n_labeled else 0.0,
        "avg_tokens": avg_tokens,
        "agent_accuracy": (agent_hits / n_agent_labeled) if n_agent_labeled else None,
        "calibration": cal,
        "per_instance": per_instance_rows,
    }
