"""Annotate or validate PerturBot atomic-skill segments and detailed captions (Appendix E / E.1).

Uses any OpenAI-compatible Vision-Language Model endpoint (`OPENAI_API_KEY` + `--base-url`)
with the exact prompt in `prompts/caption_v4_en.txt` to segment episodes into atomic skills
and generate unambiguous descriptions. Outputs `reviewed: false` until verified against frames
and action logs.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import urllib.request

import cv2

from openpi.training.perturbot_annotation import CAPTION_PROMPT_PATH
from openpi.training.perturbot_annotation import parse_caption_json
from openpi.training.perturbot_annotation import timestamps_to_action_segments
from openpi.training.perturbot_annotation import validate_caption_segments


def _sample_video_frames(video_path: Path, *, sample_fps: float, max_frames: int) -> tuple[list[tuple[float, bytes]], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / src_fps if src_fps > 0 else 0.0
    step = max(1, round(src_fps / sample_fps))
    indices = list(range(0, total_frames, step))
    if len(indices) > max_frames:
        stride = max(1, len(indices) // max_frames)
        indices = indices[::stride][:max_frames]

    frames: list[tuple[float, bytes]] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok:
            continue
        ok_enc, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok_enc:
            continue
        frames.append((round(idx / src_fps, 2), buf.tobytes()))
    cap.release()
    return frames, round(duration_s, 2)


def _call_vlm(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    frames: list[tuple[float, bytes]],
    timeout_s: int = 180,
) -> str:
    content: list[dict] = [{"type": "text", "text": prompt}]
    for ts, jpeg_bytes in frames:
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        content.append({"type": "text", "text": f"[{ts:.2f} second]"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": content}],
    }
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def _validate_directory(ann_dir: Path) -> int:
    files = sorted(ann_dir.glob("episode_*.json"))
    if not files:
        print(f"No episode_*.json files found in {ann_dir}")
        return 1
    bad = 0
    for path in files:
        record = json.loads(path.read_text(encoding="utf-8"))
        issues = validate_caption_segments(
            record.get("raw_segments", []),
            duration_s=record.get("duration_s"),
        )
        if issues:
            bad += 1
            print(f"[FAIL] {path.name}: {len(issues)} issue(s)")
            for issue in issues[:5]:
                print(f"  - seg {issue.segment_index} [{issue.code}]: {issue.message}")
    print(f"Validated {len(files)} episode caption files: {len(files) - bad} passed, {bad} with issues.")
    return 0 if bad == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, help="Local LeRobot v2.1 dataset directory.")
    parser.add_argument("--output-dir", type=Path, help="Directory to write per-episode caption JSONs.")
    parser.add_argument("--validate-only", type=Path, help="Validate existing episode_*.json annotations offline.")
    parser.add_argument("--prompt-file", type=Path, default=CAPTION_PROMPT_PATH)
    parser.add_argument("--camera-key", default="image", help="Video key to sample (default: image / head camera).")
    parser.add_argument("--sample-fps", type=float, default=2.0, help="Frame sampling rate sent to the VLM.")
    parser.add_argument("--max-frames", type=int, default=32, help="Maximum timestamped frames per VLM request.")
    parser.add_argument("--episodes", type=str, default=None, help="Optional comma-separated episode indices or start:end.")
    parser.add_argument("--model", default=os.environ.get("PERTURBOT_VLM_MODEL", "gpt-4o"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--horizon", type=int, default=16)
    args = parser.parse_args()

    if args.validate_only is not None:
        raise SystemExit(_validate_directory(args.validate_only))

    if args.dataset_dir is None or args.output_dir is None:
        parser.error("Provide --dataset-dir and --output-dir (or --validate-only).")

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY before calling the VLM endpoint.")

    info = json.loads((args.dataset_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = int(info["fps"])
    chunks_size = int(info["chunks_size"])
    episodes_meta = [
        json.loads(line) for line in (args.dataset_dir / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    if args.episodes:
        if ":" in args.episodes:
            a, b = args.episodes.split(":", 1)
            selected = set(range(int(a), int(b)))
        else:
            selected = {int(x) for x in args.episodes.split(",") if x.strip()}
        episodes_meta = [ep for ep in episodes_meta if ep["episode_index"] in selected]

    prompt = args.prompt_file.read_text(encoding="utf-8")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for ep in episodes_meta:
        ep_idx = int(ep["episode_index"])
        num_frames = int(ep["length"])
        chunk = ep_idx // chunks_size
        out_path = args.output_dir / f"episode_{ep_idx:06d}.json"
        if out_path.exists():
            print(f"[skip] {out_path.name} already exists")
            continue

        video_path = args.dataset_dir / info["video_path"].format(
            episode_chunk=chunk, video_key=args.camera_key, episode_index=ep_idx
        )
        frames, duration_s = _sample_video_frames(video_path, sample_fps=args.sample_fps, max_frames=args.max_frames)
        raw_reply = _call_vlm(
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            prompt=prompt,
            frames=frames,
        )
        raw_segments, issues = parse_caption_json(raw_reply, duration_s=duration_s)
        default_brief = ep["tasks"][0] if ep.get("tasks") else ""
        action_segments = timestamps_to_action_segments(
            raw_segments,
            fps=fps,
            num_frames=num_frames,
            horizon=args.horizon,
            default_brief=default_brief,
            reviewed=False,
        )
        record = {
            "episode_index": ep_idx,
            "fps": fps,
            "num_frames": num_frames,
            "duration_s": duration_s,
            "model": args.model,
            "reviewed": False,
            "validation_issues": [vars(i) for i in issues],
            "raw_segments": raw_segments,
            "segments": action_segments,
        }
        out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[ok] episode {ep_idx:06d}: {len(action_segments)} segments, {len(issues)} validation issue(s) -> {out_path.name}"
        )


if __name__ == "__main__":
    main()
