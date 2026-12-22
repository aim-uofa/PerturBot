"""Assemble and validate a PerturBot `windows.json` manifest from reviewed annotations.

Combines a LeRobot v2.1 dataset (`meta/perturbot_clips.jsonl` or `meta/windows_template.json`),
reviewed per-episode caption JSONs from `scripts/annotate_captions.py`, and optional verified
wrist-edit directories from `scripts/generate_wrist_edits.py`. Supports Table 4 / Table 8 nested
demo budgets (`125`, `250`, `500`, `1000`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpi.training.perturbot_annotation import assemble_perturbot_manifest
from openpi.training.perturbot_data import read_episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True, help="Input windows_template.json (e.g. from dataset meta/).")
    parser.add_argument("--output", type=Path, required=True, help="Output windows.json path.")
    parser.add_argument("--repo-id", default=None, help="Override repo_id (defaults to template repo_id).")
    parser.add_argument("--captions-dir", type=Path, default=None, help="Optional dir with episode_*.json caption files.")
    parser.add_argument("--clips-meta", type=Path, default=None, help="Optional meta/perturbot_clips.jsonl for demo_rank budgets.")
    parser.add_argument("--demo-budget", type=int, default=None, help="Keep demos with demo_rank <= N (e.g. 125, 250, 500, 1000).")
    parser.add_argument("--include-auxiliary", action="store_true", help="Include random_motion and failed_execution episodes.")
    parser.add_argument("--enable-v", action="store_true", help="Validate wrist & PNG coverage for all eligible training starts.")
    parser.add_argument("--enable-c", action="store_true", help="Validate detailed captions are present on all training segments.")
    parser.add_argument("--horizon", type=int, default=16)
    args = parser.parse_args()

    template = json.loads(args.template.read_text(encoding="utf-8"))
    repo_id = args.repo_id or template["repo_id"]

    demo_ranks: dict[int, int | None] = {}
    if args.clips_meta is not None:
        for line in args.clips_meta.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            demo_ranks[int(row["episode_index"])] = row.get("demo_rank")

    selected_episodes = []
    for ep in template["episodes"]:
        ep_idx = int(ep["episode_index"])
        source = ep["source"]
        if source != "demo" and not args.include_auxiliary:
            continue
        if source == "demo" and args.demo_budget is not None and ep["split"] == "train":
            rank = demo_ranks.get(ep_idx, ep_idx + 1)
            if rank is not None and rank > args.demo_budget:
                continue

        ep_copy = dict(ep)
        if args.captions_dir is not None:
            cap_path = args.captions_dir / f"episode_{ep_idx:06d}.json"
            if cap_path.is_file():
                cap = json.loads(cap_path.read_text(encoding="utf-8"))
                ep_copy["segments"] = cap["segments"]
        selected_episodes.append(ep_copy)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = assemble_perturbot_manifest(
        repo_id,
        selected_episodes,
        horizon=args.horizon,
        enable_v=args.enable_v,
        enable_c=args.enable_c,
        manifest_dir=args.output.parent if args.enable_v else None,
    )
    args.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Cross-check with the training loader's exact parser.
    parsed = read_episodes(str(args.output), repo_id)
    print(f"Wrote validated PerturBot manifest with {len(parsed)} episodes -> {args.output}")


if __name__ == "__main__":
    main()
