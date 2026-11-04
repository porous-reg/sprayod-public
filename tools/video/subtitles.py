"""Single source for the subtitles: burned into the frames and written as .srt.

Text: plain English, short sentences (ASD-STE100 style). Times in seconds of the
whole video. Each cue is at least 1.5 s and at most 2 lines.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# scene start times (s); the video ends at END
SCENES = {"title": 0.0, "why": 8.0, "what": 30.0, "demo": 40.0, "tips": 80.0, "end": 92.0}
END = 95.0

# demo steps: (name, start, end) in seconds from the demo start. gui_capture.py
# holds every step until its end time, so the cues below stay in sync.
DEMO_STEPS = [
    ("open", 0.0, 2.6),
    ("type", 2.6, 6.0),
    ("file", 6.0, 10.4),
    ("key", 10.4, 14.4),
    ("half", 14.4, 18.4),
    ("diam", 18.4, 20.4),
    ("camera", 20.4, 26.2),
    ("output", 26.2, 30.0),
    ("run", 30.0, 33.2),
    ("slider", 33.2, 37.0),
    ("export", 37.0, 40.0),
]


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    lines: tuple[str, ...]
    position: str = "bottom"  # or "top"


def _demo(step: str, text: tuple[str, ...], lead: float = 0.15, tail: float = 0.1, position="bottom") -> Cue:
    t0 = SCENES["demo"]
    for name, a, b in DEMO_STEPS:
        if name == step:
            return Cue(round(t0 + a + lead, 2), round(t0 + b - tail, 2), text, position)
    raise KeyError(step)


CUES: list[Cue] = [
    Cue(1.6, 7.4, ("This video shows how to use sprayod.",)),
    # why
    Cue(8.6, 12.6, ("We measure a spray with a diffuse backlight and a camera.",)),
    Cue(12.8, 16.4, ("Most light goes straight through the spray.", "Some light scatters on the droplets.")),
    Cue(16.6, 19.4, ("Some scattered light still goes into the lens.",)),
    Cue(19.8, 24.6, ("Simulation data: the measured OD is lower than the true OD.",)),
    Cue(24.8, 29.6, ("A larger diffuser angle gives a larger error.",
                     "At 30°, a true OD of 8 is measured as 1.36.")),
    # what
    Cue(30.4, 34.8, ("sprayod corrects the measured OD of each pixel.",)),
    Cue(35.0, 39.6, ("This is a real ECN Spray G2 frame.", "Both images use the same colour scale.")),
    # demo
    _demo("open", ("Open the sprayod window.",)),
    _demo("type", ("Set the input type. This example uses PLVF data.",)),
    _demo("file", ("Type the input file path, or click File….",)),
    _demo("key", ("Type the dataset key. Then select the PLVF unit.",)),
    _demo("half", ("Type the diffuser half-angle.", "It is half of the full diffuser angle.")),
    _demo("diam", ("Type the droplet diameter in µm.",)),
    _demo("camera", ("Type the lens data.", "The collection angle θc updates while you type.")),
    _demo("output", ("Type the output folder.", "Tick Frame PNGs and GIF animation for images.")),
    _demo("run", ("Click Run. The status line shows the result.",)),
    _demo("slider", ("Move the slider to see each frame.",)),
    _demo("export", ("Click Export to save the data and the images.",)),
    # tips and end
    Cue(80.4, 83.4, ("Four tips before you start.",)),
    Cue(83.6, 91.6, ("Pause the video to read the tips.",)),
    Cue(92.3, 94.8, ("Read the user guide for more information.",)),
]


def active(t: float) -> Cue | None:
    for c in CUES:
        if c.start <= t < c.end:
            return c
    return None


def check() -> None:
    last = 0.0
    for c in CUES:
        assert c.end - c.start >= 1.5, c
        assert c.start >= last, c
        assert 1 <= len(c.lines) <= 2, c
        last = c.end
    assert last <= END


def _ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(path: Path) -> None:
    check()
    out = []
    for i, c in enumerate(CUES, 1):
        out += [str(i), f"{_ts(c.start)} --> {_ts(c.end)}", *c.lines, ""]
    Path(path).write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    check()
    for c in CUES:
        print(f"{c.start:6.2f}-{c.end:6.2f}  {' / '.join(c.lines)}")
