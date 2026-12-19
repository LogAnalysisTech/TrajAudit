"""Causal online behavioral signal extraction and CUSUM change-point detector."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ._io import NormalizedInstance, NormalizedStep, format_action

_FAILURE_RE = re.compile(
    r"\b(error|exception|traceback|failed|failure|fatal|invalid|assert\w*|panic|errno|"
    r"syntaxerror|typeerror|keyerror|attributeerror|importerror|not found|exit code\s*[1-9]\d*)\b",
    re.I,
)
_FILE_PATH_RE = re.compile(r"(?:[A-Za-z0-9_.\-]+/)+[A-Za-z0-9_.\-]+\.[A-Za-z0-9]{1,8}")
_EDIT_ACTION_RE = re.compile(r"\b(str_replace|insert|create|write_patch|edit|patch|sed|tee|cat\s*>)\b", re.I)


def _shannon_entropy(tokens: Sequence[str]) -> float:
    if not tokens:
        return 0.0
    counts = Counter(tokens)
    total = len(tokens)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def _extract_edited_files(action_str: str) -> set[str]:
    if not _EDIT_ACTION_RE.search(action_str):
        return set()
    return set(_FILE_PATH_RE.findall(action_str))


def compute_causal_signals(
    steps: Sequence[NormalizedStep],
    lookback: int = 3,
) -> dict[str, np.ndarray]:
    """Compute strictly causal (prefix-only, zero future leakage) behavioral signals per step.

    Signals returned (each shape `(T,)`):
      - `action_loop`: max Jaccard token similarity of current action vs. prior `lookback` actions
      - `error_burst`: tool/test failure cue density in current observation
      - `edit_thrash`: cumulative prior edits to the same file(s) while failures persist
      - `obs_entropy_spike`: causal z-score magnitude of observation length & token entropy vs. prefix
    """
    n = len(steps)
    if n == 0:
        empty = np.zeros(0, dtype=float)
        return {
            "action_loop": empty,
            "error_burst": empty,
            "edit_thrash": empty,
            "obs_entropy_spike": empty,
        }

    action_loop = np.zeros(n, dtype=float)
    error_burst = np.zeros(n, dtype=float)
    edit_thrash = np.zeros(n, dtype=float)
    obs_entropy_spike = np.zeros(n, dtype=float)

    prev_action_sets: list[set[str]] = []
    file_edit_counts: Counter[str] = Counter()
    recent_error_flag = False
    prefix_obs_features: list[float] = []

    for t, step in enumerate(steps):
        act_str = format_action(step.action)
        act_tokens = set(re.findall(r"[a-z0-9_./-]+", act_str.lower()))

        # 1. Action loop: similarity to prior `lookback` steps
        if act_tokens and prev_action_sets:
            sims = []
            for prev_set in prev_action_sets[-lookback:]:
                union = act_tokens | prev_set
                if union:
                    sims.append(len(act_tokens & prev_set) / len(union))
            action_loop[t] = max(sims) if sims else 0.0
        prev_action_sets.append(act_tokens)

        # 2. Failure signal density in observation
        obs = step.observation or ""
        obs_tokens = re.findall(r"[a-z0-9_]+", obs.lower())
        hits = len(_FAILURE_RE.findall(obs))
        density = hits / max(1.0, len(obs_tokens) / 25.0)
        error_burst[t] = min(1.0, density)

        # 3. File-edit thrashing (re-editing same file without resolving prior failure)
        edited_files = _extract_edited_files(act_str)
        if edited_files:
            repeats = max(file_edit_counts[f] for f in edited_files)
            thrash_val = min(1.0, (repeats / 3.0) * (1.0 if recent_error_flag else 0.5))
            edit_thrash[t] = thrash_val
            for f in edited_files:
                file_edit_counts[f] += 1
        if hits > 0:
            recent_error_flag = True
        elif "pass" in obs.lower() and "fail" not in obs.lower():
            recent_error_flag = False

        # 4. Observation length + entropy causal anomaly vs. prefix [0..t)
        ent = _shannon_entropy(obs_tokens[:400])
        len_ent = math.log1p(len(obs)) * 0.5 + ent * 0.5
        if len(prefix_obs_features) >= 2:
            arr = np.asarray(prefix_obs_features, dtype=float)
            mu = float(np.mean(arr))
            sd = float(np.std(arr))
            if sd > 1e-8:
                obs_entropy_spike[t] = min(3.0, abs(len_ent - mu) / sd) / 3.0
            else:
                obs_entropy_spike[t] = 0.0
        else:
            obs_entropy_spike[t] = 0.0
        prefix_obs_features.append(len_ent)

    return {
        "action_loop": action_loop,
        "error_burst": error_burst,
        "edit_thrash": edit_thrash,
        "obs_entropy_spike": obs_entropy_spike,
    }


@dataclass
class CusumResult:
    scores: np.ndarray
    cusum: np.ndarray
    warn_step: int | None
    peak_step: int | None
    alarmed: bool


class OnlineCusumDetector:
    """Causal one-sided CUSUM change-point detector: C_t = max(0, C_{t-1} + (z_t - k))."""

    def __init__(self, k: float = 0.5, threshold: float = 2.0, warmup: int = 2) -> None:
        self.k = float(k)
        self.threshold = float(threshold)
        self.warmup = int(warmup)

    def detect(self, signal_series: Sequence[float] | np.ndarray) -> CusumResult:
        x = np.asarray(signal_series, dtype=float)
        n = x.shape[0]
        if n == 0:
            return CusumResult(scores=x, cusum=x.copy(), warn_step=None, peak_step=None, alarmed=False)

        cusum = np.zeros(n, dtype=float)
        warn_step: int | None = None
        c_prev = 0.0

        for t in range(n):
            if t < self.warmup:
                z_t = 0.0
            else:
                prefix = x[:t]
                mu = float(np.mean(prefix))
                sd = float(np.std(prefix))
                if sd <= 1e-9:
                    # Flat benign prefix: check absolute elevation beyond tiny tolerance
                    z_t = 0.0 if abs(x[t] - mu) <= 1e-9 else min(5.0, (x[t] - mu) / 0.1)
                else:
                    z_t = (x[t] - mu) / sd
            c_curr = max(0.0, c_prev + (z_t - self.k))
            cusum[t] = c_curr
            c_prev = c_curr
            if warn_step is None and c_curr >= self.threshold:
                warn_step = t

        if float(np.max(cusum)) > 0.0:
            peak_step = int(np.argmax(cusum))
        else:
            peak_step = int(np.argmax(x))

        return CusumResult(
            scores=x,
            cusum=cusum,
            warn_step=warn_step,
            peak_step=peak_step,
            alarmed=warn_step is not None,
        )


def run_online_cusum(
    instance: NormalizedInstance,
    weights: dict[str, float] | None = None,
    k: float = 0.5,
    threshold: float = 2.0,
    warmup: int = 2,
) -> dict[str, object]:
    """Extract causal signals and run OnlineCusumDetector on a normalized trajectory."""
    w = weights or {
        "action_loop": 0.30,
        "error_burst": 0.35,
        "edit_thrash": 0.20,
        "obs_entropy_spike": 0.15,
    }
    sigs = compute_causal_signals(instance.steps)
    n = len(instance.steps)
    if n == 0:
        combined = np.zeros(0, dtype=float)
    else:
        combined = np.zeros(n, dtype=float)
        for name, weight in w.items():
            if name in sigs:
                combined = combined + float(weight) * sigs[name]

    det = OnlineCusumDetector(k=k, threshold=threshold, warmup=warmup).detect(combined)
    return {
        "instance_id": instance.instance_id,
        "n_steps": n,
        "ground_truth_step": instance.ground_truth_step,
        "warn_step": det.warn_step,
        "peak_step": det.peak_step,
        "alarmed": det.alarmed,
        "combined_scores": [round(float(v), 4) for v in det.scores],
        "cusum_values": [round(float(v), 4) for v in det.cusum],
        "signals": {name: [round(float(v), 4) for v in arr] for name, arr in sigs.items()},
    }
