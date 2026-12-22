"""Generate or verify PerturBot wrist-view perturbations (V, Appendix D).

Reads a PerturBot manifest (`windows.json` or `windows_template.json`) and a LeRobot v2.1
dataset, extracts exact wrist frames for every eligible training start frame `[start, stop - H]`,
calls an OpenAI-compatible image-editing API (e.g. `gpt-image-2.5-flare`), runs automated QC,
and writes `<edit_dir>/<frame:06d>.png` matching `PerturBotDataset`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import random
import urllib.request
import uuid

import cv2
import numpy as np
from PIL import Image

from openpi.training.perturbot_annotation import DEFAULT_PLACEMENTS
from openpi.training.perturbot_annotation import DEFAULT_TRAINING_DISTRACTORS
from openpi.training.perturbot_annotation import WRIST_EDIT_PROMPT_PATH
from openpi.training.perturbot_annotation import validate_wrist_edit


def _extract_frame_rgb(video_path: Path, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not decode frame {frame_index} from {video_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _multipart_image_edit(
    *,
    base_url: str,
    api_key: str,
    model: str,
    png_bytes: bytes,
    prompt: str,
    size: str,
    timeout_s: int = 180,
) -> bytes:
    boundary = f"----PerturBotBoundary{uuid.uuid4().hex}"
    parts: list[bytes] = []

    def add_field(name: str, value: str) -> None:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )

    add_field("model", model)
    add_field("prompt", prompt)
    add_field("size", size)
    add_field("response_format", "b64_json")
    parts.append(
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="image"; filename="wrist.png"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode()
        + png_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)

    url = base_url.rstrip("/") + "/images/edits"
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    item = data["data"][0]
    if "b64_json" in item:
        return base64.b64decode(item["b64_json"])
    if "url" in item:
        with urllib.request.urlopen(item["url"], timeout=timeout_s) as img_resp:
            return img_resp.read()
    raise RuntimeError("Image edit response contained neither b64_json nor url.")


def _verify_coverage(manifest_path: Path, dataset_dir: Path, horizon: int) -> int:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    info = json.loads((dataset_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    root = manifest_path.resolve().parent
    missing = 0
    bad_shape = 0
    checked = 0

    for ep in manifest["episodes"]:
        if ep["split"] != "train":
            continue
        for seg in ep["segments"]:
            start, stop = int(seg["start"]), int(seg["stop"])
            if stop - start < horizon:
                continue
            wrist = seg.get("wrist")
            edit_dir = seg.get("edit_dir")
            if wrist not in ("left", "right") or not edit_dir:
                print(f"[MISSING CONFIG] ep {ep['episode_index']} [{start}, {stop}): missing wrist or edit_dir")
                missing += stop - start - horizon + 1
                continue
            cam_key = f"wrist_{wrist}_image"
            exp_h, exp_w = int(info["features"][cam_key]["shape"][0]), int(info["features"][cam_key]["shape"][1])
            for frame in range(start, stop - horizon + 1):
                checked += 1
                png = (root / edit_dir / f"{frame:06d}.png").resolve()
                if not png.is_relative_to(root) or not png.is_file():
                    missing += 1
                    continue
                with Image.open(png) as im:
                    if im.mode != "RGB" or im.size != (exp_w, exp_h):
                        bad_shape += 1
    print(f"Verified {checked} eligible training starts: {missing} missing, {bad_shape} wrong mode/size.")
    return 0 if (missing == 0 and bad_shape == 0) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="PerturBot windows.json or template.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Local LeRobot v2.1 dataset directory.")
    parser.add_argument("--verify-only", action="store_true", help="Verify PNG coverage and dimensions without editing.")
    parser.add_argument("--prompt-file", type=Path, default=WRIST_EDIT_PROMPT_PATH)
    parser.add_argument("--model", default=os.environ.get("PERTURBOT_EDIT_MODEL", "gpt-image-2.5-flare"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-size", default="1024x1024", help="Size requested from the image edit API before resize.")
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--qc-log", type=Path, default=None, help="Path to append JSONL QC records.")
    parser.add_argument("--max-edits", type=int, default=None, help="Optional cap on number of edits in one run.")
    args = parser.parse_args()

    if args.verify_only:
        raise SystemExit(_verify_coverage(args.manifest, args.dataset_dir, args.horizon))

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY before calling the image edit endpoint.")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    info = json.loads((args.dataset_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    chunks_size = int(info["chunks_size"])
    root = args.manifest.resolve().parent
    template = args.prompt_file.read_text(encoding="utf-8")
    rng = random.Random(args.seed)
    qc_log = args.qc_log or (root / "wrist_edit_qc.jsonl")

    produced = 0
    for ep in manifest["episodes"]:
        if ep["split"] != "train":
            continue
        ep_idx = int(ep["episode_index"])
        chunk = ep_idx // chunks_size
        for seg in ep["segments"]:
            start, stop = int(seg["start"]), int(seg["stop"])
            if stop - start < args.horizon:
                continue
            wrist = seg.get("wrist")
            edit_dir = seg.get("edit_dir")
            if wrist not in ("left", "right") or not edit_dir:
                raise SystemExit(f"Episode {ep_idx} segment [{start}, {stop}) must set 'wrist' and 'edit_dir'.")
            cam_key = f"wrist_{wrist}_image"
            video_path = args.dataset_dir / info["video_path"].format(
                episode_chunk=chunk, video_key=cam_key, episode_index=ep_idx
            )
            out_dir = (root / edit_dir).resolve()
            if not out_dir.is_relative_to(root):
                raise SystemExit(f"edit_dir escapes manifest root: {edit_dir}")
            out_dir.mkdir(parents=True, exist_ok=True)

            for frame in range(start, stop - args.horizon + 1):
                out_png = out_dir / f"{frame:06d}.png"
                if out_png.exists():
                    continue
                clean_rgb = _extract_frame_rgb(video_path, frame)
                h, w = clean_rgb.shape[:2]
                buf = io.BytesIO()
                Image.fromarray(clean_rgb).save(buf, format="PNG")
                distractor = rng.choice(DEFAULT_TRAINING_DISTRACTORS)
                placement = rng.choice(DEFAULT_PLACEMENTS)
                prompt = template.format(distractor=distractor, placement=placement)

                edited_bytes = _multipart_image_edit(
                    base_url=args.base_url,
                    api_key=api_key,
                    model=args.model,
                    png_bytes=buf.getvalue(),
                    prompt=prompt,
                    size=args.api_size,
                )
                with Image.open(io.BytesIO(edited_bytes)) as edited_im:
                    edited_rgb = np.asarray(edited_im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
                qc = validate_wrist_edit(clean_rgb, edited_rgb)
                Image.fromarray(edited_rgb).save(out_png, format="PNG")

                record = {
                    "episode_index": ep_idx,
                    "frame_index": frame,
                    "wrist": wrist,
                    "path": str(out_png.relative_to(root)),
                    "distractor": distractor,
                    "placement": placement,
                    "model": args.model,
                    "human_reviewed": False,
                    **qc,
                }
                with qc_log.open("a", encoding="utf-8") as log_f:
                    log_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                produced += 1
                print(f"[edit] ep={ep_idx:06d} frame={frame:06d} qc={qc['reason']} ({qc['changed_ratio']:.3f})")
                if args.max_edits is not None and produced >= args.max_edits:
                    print(f"Reached --max-edits={args.max_edits}.")
                    return


if __name__ == "__main__":
    main()
