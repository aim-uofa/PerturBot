"""Reproducible PerturBot V/C/R annotation rules, validators, and manifest builders.

Implements the paper-specified annotation rules from PerturBot (arXiv:2610.04616):
- Appendix B: Auxiliary trajectory screening (5-10 s, 3-6 motion phases at 15 Hz) and relabeling.
- Appendix D: Task-preserving wrist-view perturbation (V) QC checks.
- Appendix E / E.1: Atomic-skill segmentation (V2) and unambiguous captioning (Caption V4) validation.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
CAPTION_PROMPT_PATH = REPO_ROOT / "prompts" / "caption_v4_en.txt"
WRIST_EDIT_PROMPT_PATH = REPO_ROOT / "prompts" / "wrist_perturbation.txt"

FORBIDDEN_HAND_TERMS_EN = (
    "gripper",
    "clamp",
    "robotic arm",
    "robotic hand",
    "robot arm",
    "robot hand",
    "claw",
)
FORBIDDEN_HAND_TERMS_ZH = (
    "夹爪",
    "机械臂",
    "机械手",
    "抓手",
    "钳子",
    "爪子",
)
HAND_STATE_PATTERN = re.compile(
    r"(?:opens|closes|stays\s+closed|stays\s+open|open|closed|张开|闭合|合拢|打开|保持闭合|保持张开|紧闭|松开)",
    re.IGNORECASE,
)
ACTING_HAND_PATTERN = re.compile(
    r"(?:left\s+hand|right\s+hand|both\s+hands|左手|右手|双手)",
    re.IGNORECASE,
)
DEFAULT_TRAINING_DISTRACTORS = (
    "a small wooden coaster",
    "a folded white paper napkin",
    "a beige ceramic spoon",
    "a transparent plastic bottle cap",
    "a grey rubber eraser",
    "a folded pastel sticky note pad",
    "a small cork stopper",
    "a matte silver binder clip",
    "a small cardboard box lid",
    "a coiled grey USB cable",
)
DEFAULT_PLACEMENTS = (
    "upper-left corner",
    "upper-right corner",
    "far-left edge",
    "far-right edge",
    "far background behind the workspace",
)


@dataclasses.dataclass(frozen=True)
class CaptionValidationIssue:
    segment_index: int
    code: str
    message: str


def strip_json_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` fences from model responses."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _is_two_decimal_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not np.isfinite(value) or value < 0:
        return False
    return abs(round(float(value), 2) - float(value)) < 1e-6


def validate_caption_segments(
    segments: list[dict[str, Any]],
    *,
    duration_s: float | None = None,
    tolerance_s: float = 0.05,
    require_contiguous: bool = True,
) -> list[CaptionValidationIssue]:
    """Validate Appendix E.1 segmentation and Caption V4 rules.

    Returns an empty list when all automated checks pass. Human verification
    against frames and action logs is still required before setting `reviewed: true`.
    """
    issues: list[CaptionValidationIssue] = []
    if not isinstance(segments, list) or not segments:
        return [CaptionValidationIssue(-1, "empty_segments", "Expected a non-empty JSON array of segments.")]

    prev_end: float | None = None
    for idx, seg in enumerate(segments):
        if not isinstance(seg, dict):
            issues.append(CaptionValidationIssue(idx, "invalid_entry", "Segment entry must be a JSON object."))
            continue
        start = seg.get("start")
        end = seg.get("end")
        if not _is_two_decimal_number(start) or not _is_two_decimal_number(end):
            issues.append(
                CaptionValidationIssue(idx, "invalid_timestamp", "start and end must be non-negative 2-decimal numbers.")
            )
            continue
        start_f, end_f = float(start), float(end)
        if end_f <= start_f:
            issues.append(CaptionValidationIssue(idx, "non_increasing", f"end ({end_f}) must be > start ({start_f})."))
        if prev_end is not None:
            if start_f < prev_end - 1e-6:
                issues.append(
                    CaptionValidationIssue(idx, "overlapping", f"start ({start_f}) overlaps previous end ({prev_end}).")
                )
            elif require_contiguous and abs(start_f - prev_end) > tolerance_s:
                issues.append(
                    CaptionValidationIssue(
                        idx, "non_contiguous", f"start ({start_f}) does not join previous end ({prev_end})."
                    )
                )
        prev_end = end_f

        desc = seg.get("action_zh") or seg.get("detailed") or seg.get("action_en")
        if not isinstance(desc, str) or not desc.strip():
            issues.append(CaptionValidationIssue(idx, "missing_description", "Missing non-empty action_zh / detailed."))
            continue
        desc_lower = desc.lower()
        issues.extend(
            CaptionValidationIssue(idx, "forbidden_hand_term", f"Forbidden term {term!r} found in description.")
            for term in (*FORBIDDEN_HAND_TERMS_EN, *FORBIDDEN_HAND_TERMS_ZH)
            if term in desc_lower
        )
        if not ACTING_HAND_PATTERN.search(desc):
            issues.append(
                CaptionValidationIssue(
                    idx, "missing_acting_hand", "Description must name left hand, right hand, or both hands."
                )
            )
        if not HAND_STATE_PATTERN.search(desc):
            issues.append(
                CaptionValidationIssue(
                    idx, "missing_hand_state", "Description must include hand open/closed state (opens/closes/stays)."
                )
            )

    if duration_s is not None and segments and isinstance(segments[0], dict) and isinstance(segments[-1], dict):
        first_start = segments[0].get("start")
        last_end = segments[-1].get("end")
        if isinstance(first_start, (int, float)) and abs(float(first_start) - 0.0) > tolerance_s and require_contiguous:
            issues.append(
                CaptionValidationIssue(0, "start_mismatch", f"First segment start ({first_start}) != 0.00 s.")
            )
        if isinstance(last_end, (int, float)) and abs(float(last_end) - duration_s) > tolerance_s and require_contiguous:
            issues.append(
                CaptionValidationIssue(
                    len(segments) - 1,
                    "end_mismatch",
                    f"Last segment end ({last_end}) differs from duration ({duration_s:.2f} s).",
                )
            )
    return issues


def parse_caption_json(
    raw_text: str,
    *,
    duration_s: float | None = None,
    require_contiguous: bool = True,
) -> tuple[list[dict[str, Any]], list[CaptionValidationIssue]]:
    """Parse VLM JSON array output and return (segments, validation_issues)."""
    cleaned = strip_json_fences(raw_text)
    data = json.loads(cleaned)
    if not isinstance(data, list):
        raise ValueError("Expected top-level JSON array from caption annotator.")
    issues = validate_caption_segments(data, duration_s=duration_s, require_contiguous=require_contiguous)
    return data, issues


def timestamps_to_action_segments(
    segments: list[dict[str, Any]],
    *,
    fps: int,
    num_frames: int,
    horizon: int = 16,
    default_brief: str | None = None,
    reviewed: bool = False,
) -> list[dict[str, Any]]:
    """Map continuous [start, end] seconds to sorted, non-overlapping action-row spans [start, stop)."""
    if fps <= 0 or num_frames <= 0:
        raise ValueError("fps and num_frames must be positive.")
    out: list[dict[str, Any]] = []
    prev_stop = 0
    for seg in segments:
        start_row = max(prev_stop, round(float(seg["start"]) * fps))
        stop_row = min(num_frames, round(float(seg["end"]) * fps))
        if stop_row <= start_row:
            continue
        detailed = str(seg.get("detailed") or seg.get("action_zh") or seg.get("action_en") or "").strip()
        brief = str(seg.get("brief") or default_brief or "").strip()
        entry: dict[str, Any] = {
            "start": start_row,
            "stop": stop_row,
            "reviewed": bool(reviewed),
            "brief": brief,
            "detailed": detailed,
            "eligible_windows": max(0, stop_row - start_row - horizon + 1),
        }
        if seg.get("wrist") in ("left", "right"):
            entry["wrist"] = seg["wrist"]
        if seg.get("edit_dir"):
            entry["edit_dir"] = str(seg["edit_dir"])
        out.append(entry)
        prev_stop = stop_row
    return out


def validate_wrist_edit(
    clean_rgb: np.ndarray,
    edited_rgb: np.ndarray,
    *,
    diff_threshold: float = 20.0,
    min_changed_ratio: float = 0.002,
    max_changed_ratio: float = 0.45,
) -> dict[str, Any]:
    """Automated geometric/pixel QC for a wrist-view perturbation PNG (Appendix D).

    Verifies exact shape/RGB compatibility and checks that the edit modified a localized
    region rather than producing a no-op or rewriting the whole wrist view.
    """
    if clean_rgb.ndim != 3 or clean_rgb.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB clean image, got shape {clean_rgb.shape}")
    if edited_rgb.shape != clean_rgb.shape:
        return {
            "passed": False,
            "reason": f"shape_mismatch: expected {clean_rgb.shape}, got {edited_rgb.shape}",
            "changed_ratio": 0.0,
            "mean_abs_diff": 0.0,
        }
    diff = np.abs(clean_rgb.astype(np.float32) - edited_rgb.astype(np.float32)).mean(axis=-1)
    changed_ratio = float((diff >= diff_threshold).mean())
    mean_abs_diff = float(diff.mean())
    if changed_ratio < min_changed_ratio:
        reason = f"edit_too_small ({changed_ratio:.4f} < {min_changed_ratio})"
        passed = False
    elif changed_ratio > max_changed_ratio:
        reason = f"edit_too_large ({changed_ratio:.4f} > {max_changed_ratio})"
        passed = False
    else:
        reason = "ok"
        passed = True
    return {
        "passed": passed,
        "reason": reason,
        "changed_ratio": round(changed_ratio, 6),
        "mean_abs_diff": round(mean_abs_diff, 4),
    }


def _piecewise_turns(x: np.ndarray, a: int, b: int, *, min_span: int = 18, threshold: float = 0.04) -> list[int]:
    if b - a < min_span:
        return []
    half = min_span // 2
    idx = np.arange(a + half, b - half + 1)
    if len(idx) == 0:
        return []
    predicted = x[a] + (x[b] - x[a]) * ((idx - a) / (b - a))[:, None]
    error = np.linalg.norm(x[idx] - predicted, axis=1)
    peak = int(error.argmax())
    if float(error[peak]) < threshold:
        return []
    mid = int(idx[peak])
    return [
        *_piecewise_turns(x, a, mid, min_span=min_span, threshold=threshold),
        mid,
        *_piecewise_turns(x, mid, b, min_span=min_span, threshold=threshold),
    ]


def _longest_idle(active: np.ndarray) -> int:
    loc = np.flatnonzero(np.r_[True, active, True])
    return int(np.diff(loc).max() - 1)


def propose_auxiliary_window(
    ee_positions: np.ndarray,
    states: np.ndarray,
    *,
    fps: int = 15,
    source: str = "random_motion",
) -> dict[str, Any] | None:
    """Select a 5-10 s auxiliary clip with 3-6 active kinematic phases (Appendix B.2).

    Args:
        ee_positions: (T, 2, 3) end-effector positions for left/right hands in meters.
        states: (T, 14) proprioceptive states (joints 0-11, gripper range_mm 12-13).
        fps: Control frequency (15 Hz for pi05_piperx_paper).
        source: 'random_motion' or 'failed_execution'.

    Returns:
        Dict with start, stop, bounds (relative to start), duration_s, activity, or None.
    """
    if ee_positions.ndim != 3 or ee_positions.shape[1:] != (2, 3) or states.ndim != 2 or states.shape[1] != 14:
        raise ValueError("Expected ee_positions (T, 2, 3) and states (T, 14).")
    if len(ee_positions) != len(states) or len(states) < 5 * fps + 1:
        return None
    if not np.isfinite(ee_positions).all() or not np.isfinite(states).all():
        return None

    n = len(states) - 1
    x = np.column_stack([ee_positions.reshape(-1, 6), states[:, 12:] / 1000.0, states[:, [5, 11]] * 0.04])
    speed = np.linalg.norm(np.diff(x, axis=0), axis=1) * fps
    active = speed > 0.035

    best = None
    candidate_lengths = sorted({min(n, 10 * fps - 1), 9 * fps, 8 * fps, 7 * fps, 6 * fps, 5 * fps}, reverse=True)
    for length in candidate_lengths:
        if length > n or not (5 * fps <= length <= 10 * fps):
            continue
        starts = sorted(set(range(0, n - length + 1, 5)) | {n - length})
        for a in starts:
            b = a + length
            act = active[a:b]
            if float(act.mean()) < 0.72 or _longest_idle(act) > fps:
                continue
            if source == "random_motion":
                span = np.ptp(ee_positions[a : b + 1], axis=0)
                if float(span[:, 2].max()) < 0.05 or float(span[:, :2].max()) < 0.08:
                    continue
            else:
                z = ee_positions[a : b + 1, :, 2]
                approach_withdraw = float(np.max(np.minimum(z[:9].mean(0), z[-9:].mean(0)) - z.min(0)))
                if approach_withdraw < 0.025:
                    continue
            bounds = [a, *_piecewise_turns(x, a, b), b]
            num_phases = len(bounds) - 1
            if not 3 <= num_phases <= 6:
                continue
            seconds = length / float(fps)
            score = 2.0 * float(act.mean()) + 0.16 * seconds + 0.06 * float(np.sum(np.diff(bounds) >= 16))
            if best is None or score > best[0]:
                best = (score, a, b, [k - a for k in bounds], float(act.mean()), _longest_idle(act))
    if best is None:
        return None
    score, a, b, rel_bounds, activity, idle = best
    return {
        "start": int(a),
        "stop": int(b),
        "bounds": [int(k) for k in rel_bounds],
        "duration_s": round((b - a) / float(fps), 4),
        "activity": round(activity, 4),
        "max_idle_frames": int(idle),
        "score": round(score, 5),
    }


def assemble_perturbot_manifest(
    repo_id: str,
    episodes: list[dict[str, Any]],
    *,
    horizon: int = 16,
    enable_v: bool = False,
    enable_c: bool = False,
    manifest_dir: Path | None = None,
) -> dict[str, Any]:
    """Build and validate a PerturBot training manifest (`windows.json`).

    Validates split isolation (recording_id & scene_id cannot span splits),
    segment bounds, reviewed flags, caption presence, and wrist-edit PNG coverage.
    """
    seen_ep: set[int] = set()
    id_splits: dict[tuple[str, str], str] = {}
    cleaned_episodes: list[dict[str, Any]] = []

    for ep in episodes:
        ep_idx = ep["episode_index"]
        if type(ep_idx) is not int or ep_idx < 0 or ep_idx in seen_ep:
            raise ValueError(f"Invalid or duplicate episode_index: {ep_idx}")
        seen_ep.add(ep_idx)

        split = ep["split"]
        source = ep["source"]
        if split not in ("train", "val", "eval"):
            raise ValueError(f"Invalid split {split!r} in episode {ep_idx}")
        if source not in ("demo", "random_motion", "failed_execution"):
            raise ValueError(f"Invalid source {source!r} in episode {ep_idx}")

        for field in ("recording_id", "scene_id"):
            val = ep[field]
            if not isinstance(val, str) or not val.strip() or val != val.strip():
                raise ValueError(f"Invalid {field} in episode {ep_idx}")
            prev_split = id_splits.setdefault((field, val), split)
            if prev_split != split:
                raise ValueError(f"{field} {val!r} spans multiple splits ({prev_split} vs {split}).")

        prev_stop = 0
        cleaned_segments = []
        for seg in ep["segments"]:
            start, stop = seg["start"], seg["stop"]
            if type(start) is not int or type(stop) is not int or not prev_stop <= start < stop:
                raise ValueError(f"Invalid or overlapping segment [{start}, {stop}) in episode {ep_idx}")
            prev_stop = stop
            clean_seg = {
                "start": start,
                "stop": stop,
                "reviewed": bool(seg.get("reviewed", False)),
                "brief": str(seg.get("brief", "")).strip(),
            }
            if seg.get("detailed"):
                clean_seg["detailed"] = str(seg["detailed"]).strip()
            if seg.get("wrist") in ("left", "right"):
                clean_seg["wrist"] = seg["wrist"]
            if seg.get("edit_dir"):
                clean_seg["edit_dir"] = str(seg["edit_dir"])

            if split in ("train", "val") and stop - start >= horizon:
                if not clean_seg["reviewed"]:
                    raise ValueError(f"Unreviewed eligible segment [{start}, {stop}) in episode {ep_idx}")
                if not clean_seg["brief"]:
                    raise ValueError(f"Missing brief caption in episode {ep_idx} segment [{start}, {stop})")
                if split == "train" and enable_c and not clean_seg.get("detailed"):
                    raise ValueError(f"Missing detailed caption (C enabled) in episode {ep_idx}")
                if split == "train" and enable_v:
                    if clean_seg.get("wrist") not in ("left", "right") or not clean_seg.get("edit_dir"):
                        raise ValueError(f"Missing wrist/edit_dir (V enabled) in episode {ep_idx}")
                    if manifest_dir is not None:
                        root = manifest_dir.resolve()
                        for frame in range(start, stop - horizon + 1):
                            png = (root / clean_seg["edit_dir"] / f"{frame:06d}.png").resolve()
                            if not png.is_relative_to(root) or not png.is_file():
                                raise ValueError(f"Missing wrist edit PNG for frame {frame} in episode {ep_idx}: {png}")
            cleaned_segments.append(clean_seg)

        cleaned_episodes.append(
            {
                "episode_index": ep_idx,
                "recording_id": ep["recording_id"],
                "scene_id": ep["scene_id"],
                "split": split,
                "source": source,
                "segments": cleaned_segments,
            }
        )

    return {"repo_id": repo_id, "episodes": cleaned_episodes}
