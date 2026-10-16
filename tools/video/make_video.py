"""Render the ~95 s "How to use sprayod" video (1920x1080, 30 fps, no audio).

One command renders everything (from the repository root):

    python tools/video/make_video.py [--out B:/FTP/DJSHS/outputs/sprayod_video]

Steps: (1) gui_capture.py drives the real GUI in its own process and writes
window images + a timeline to a temp folder under %TEMP%; (2) every frame is
rendered (matplotlib Agg / Pillow) with the burned-in subtitles from
subtitles.py and piped to ffmpeg (imageio_ffmpeg) as raw RGB, H.264 yuv420p
CRF 20; (3) the .srt and one still per scene (mid-scene) are written; (4) the
temp folder is deleted.

Options for review: --capture DIR reuses an earlier capture (and keeps it);
--frames T1,T2,... writes only those frames (seconds) as PNG to --out/review.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import imageio_ffmpeg  # noqa: E402

import scene_cards  # noqa: E402
import scene_demo  # noqa: E402
import scene_title  # noqa: E402
import scene_what  # noqa: E402
import scene_why  # noqa: E402
from common import FPS, H, W, draw_subtitle  # noqa: E402
from subtitles import END, SCENES, active, check, write_srt  # noqa: E402

DEFAULT_OUT = Path(r"B:\FTP\DJSHS\outputs\sprayod_video")
NAME = "sprayod_how_to_use"


def build_scenes(ctx):
    specs = [("title", scene_title.Scene, scene_title.DURATION),
             ("why", scene_why.Scene, scene_why.DURATION),
             ("what", scene_what.Scene, scene_what.DURATION),
             ("demo", scene_demo.Scene, scene_demo.DURATION),
             ("tips", scene_cards.Tips, scene_cards.Tips.DURATION),
             ("end", scene_cards.End, scene_cards.End.DURATION)]
    scenes = []
    for name, cls, dur in specs:
        t0 = SCENES[name]
        scenes.append((name, t0, dur, cls(ctx)))
    for (n, a, d, _), nxt in zip(scenes, [s[1] for s in scenes[1:]] + [END]):
        if abs(a + d - nxt) > 1e-6:
            raise ValueError(f"scene {n} ends at {a + d}, next starts at {nxt}")
    return scenes


def render(scenes, t: float):
    for name, t0, dur, sc in scenes:
        if t0 <= t < t0 + dur:
            img = sc.frame(t - t0).convert("RGB")
            break
    else:
        raise ValueError(t)
    cue = active(t)
    if cue is not None:
        a = min(1.0, (t - cue.start) / 0.2, (cue.end - t) / 0.2)
        draw_subtitle(img, list(cue.lines), cue.position, max(0.0, a))
    return img


def capture(dirpath: Path) -> None:
    cmd = [sys.executable, str(HERE / "gui_capture.py"), str(dirpath)]
    print("capturing the GUI:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--capture", type=Path, help="reuse this capture folder (kept)")
    ap.add_argument("--frames", help="only write these frames (seconds, comma separated) to OUT/review")
    a = ap.parse_args(argv)
    check()
    a.out.mkdir(parents=True, exist_ok=True)

    tmp = None
    if a.capture is not None:
        cap = a.capture
    else:
        tmp = Path(tempfile.mkdtemp(prefix="sprayod_video_"))
        cap = tmp / "gui"
        capture(cap)
    try:
        scenes = build_scenes({"capture_dir": cap})
        if a.frames:
            rev = a.out / "review"
            rev.mkdir(exist_ok=True)
            for s in a.frames.split(","):
                t = float(s)
                render(scenes, t).save(rev / f"t{t:06.2f}.png")
                print("wrote", rev / f"t{t:06.2f}.png")
            return 0

        stills = a.out / "stills"
        if stills.exists():
            shutil.rmtree(stills)
        stills.mkdir()
        still_at = {round((t0 + dur / 2) * FPS): f"{i + 1:02d}_{name}.png"
                    for i, (name, t0, dur, _) in enumerate(scenes)}
        # the demo is long: also keep stills of its main steps
        for k, (tt, label) in enumerate(((45.0, "demo_input"), (55.5, "demo_tooltip"), (65.5, "demo_camera"),
                                         (72.6, "demo_run"), (75.5, "demo_results"), (79.2, "demo_export"))):
            still_at[round(tt * FPS)] = f"04{chr(ord('a') + k)}_{label}.png"

        mp4 = a.out / f"{NAME}.mp4"
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "20",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        n = round(END * FPS)
        t_start = time.monotonic()
        for i in range(n):
            img = render(scenes, i / FPS)
            proc.stdin.write(img.tobytes())
            if i in still_at:
                img.save(stills / still_at[i])
            if i % 150 == 0:
                print(f"frame {i}/{n}  {time.monotonic() - t_start:.0f} s", flush=True)
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        write_srt(a.out / f"{NAME}.srt")
        print("wrote", mp4, f"{mp4.stat().st_size / 1e6:.1f} MB")
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
