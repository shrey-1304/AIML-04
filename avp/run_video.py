"""Run the pipeline on a video / image folder / webcam and write an annotated MP4 + stats.

    python -m avp.run_video --source data/bdd100k/videos/val/b1c66a42-6f7d68ca.mov --out reports/demo.mp4
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from avp.pipeline import Pipeline, draw, load_config


def frames(source: str):
    p = Path(source)
    if p.is_dir():
        for f in sorted(x for x in p.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png"}):
            yield cv2.imread(str(f))
        return
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        yield fr
    cap.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--out", default="reports/demo.mp4")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--fps-out", type=float, default=30.0)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--save-frames", default="150,450,700,1000", help="frame indices saved as PNG next to --out")
    a = ap.parse_args()

    pipe = Pipeline(load_config(a.config))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    writer, timings, track_len = None, defaultdict(list), defaultdict(int)
    save_at = {int(x) for x in a.save_frames.split(",") if x}
    cue_pairs, per_frame, lanes_found = [], [], 0
    brakes, n, t_start = 0, 0, time.perf_counter()
    for i, fr in enumerate(frames(a.source)):
        if a.max_frames and i >= a.max_frames:
            break
        t0 = time.perf_counter()
        r = pipe.process(fr, t=i / a.fps_out)  # video time, so TTC is correct regardless of compute speed
        fps = 1.0 / max(1e-6, time.perf_counter() - t0)
        for k, v in r.timings_ms.items():
            timings[k].append(v)
        for t in r.tracks:
            track_len[t.id] += 1
        brakes += r.brake > 0
        lanes_found += bool(r.lanes.left and r.lanes.right)
        for t in r.tracks:
            zs, zg = t.distance_parts.get("size"), t.distance_parts.get("ground")
            if zs and zg:
                cue_pairs.append((zs, zg))
        per_frame.append({"frame": i, "tracks": len(r.tracks), "brake": round(r.brake, 2),
                          "total_ms": round(r.timings_ms["total"], 1),
                          "nearest_in_path_m": min((t.distance_m for t in r.tracks if t.in_ego_path and t.distance_m), default=None)})
        vis = draw(fr, r, fps)
        if i in save_at:
            cv2.imwrite(str(Path(a.out).with_name(f"frame_{i:04d}.png")), vis)
        if writer is None:
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps_out, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
        n += 1
    if writer:
        writer.release()

    lens = [v for k, v in track_len.items() if k >= 0]
    stats = {
        "frames": n, "wall_fps": round(n / (time.perf_counter() - t_start), 2),
        "mean_ms": {k: round(float(np.mean(v)), 2) for k, v in timings.items()},
        "p95_ms": {k: round(float(np.percentile(v, 95)), 2) for k, v in timings.items()},
        "unique_track_ids": len(lens), "mean_track_length_frames": round(float(np.mean(lens)), 1) if lens else 0,
        "frames_with_brake": int(brakes),
        "frames_with_both_lane_lines": int(lanes_found),
        "distance_cue_pairs": len(cue_pairs),
        "size_vs_ground_median_rel_diff": round(float(np.median([abs(x - y) / ((x + y) / 2) for x, y in cue_pairs])), 3) if cue_pairs else None,
    }
    Path(a.out).with_name("per_frame.json").write_text(json.dumps(per_frame))
    Path(a.out).with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    if a.wandb:
        import wandb

        run = wandb.init(project="avp-perception", job_type="video-demo", config=pipe.cfg)
        run.log({**{f"latency/{k}": v for k, v in stats["mean_ms"].items()}, "fps": stats["wall_fps"],
                 "demo": wandb.Video(a.out, format="mp4")})
        run.finish()


if __name__ == "__main__":
    main()
