"""Frame ranges "start:stop[:step]" (0-based, stop exclusive, Python slice rules)."""
from __future__ import annotations

from dataclasses import dataclass

_HELP = "start:stop[:step] (0-based, stop exclusive, step >= 1, no negative numbers), e.g. 200:400 or 0:1000:10"


@dataclass(frozen=True)
class FrameRange:
    start: int = 0
    stop: int | None = None
    step: int = 1
    flag: str = "--frames"  # the option name used in error messages

    @classmethod
    def parse(cls, text: str, flag: str = "--frames") -> FrameRange:
        parts = [p.strip() for p in str(text).split(":")]
        if len(parts) not in (2, 3):
            raise ValueError(f"{flag} must look like {_HELP}; got {text!r}")
        vals: list[int | None] = []
        for p in parts:
            if p == "":
                vals.append(None)
                continue
            try:
                v = int(p)
            except ValueError:
                raise ValueError(f"{flag} must look like {_HELP}; got {text!r}") from None
            if v < 0:
                raise ValueError(f"{flag}: negative numbers are not allowed; use {_HELP}; got {text!r}")
            vals.append(v)
        start = vals[0] if vals[0] is not None else 0
        stop = vals[1]
        step = vals[2] if len(vals) == 3 and vals[2] is not None else 1
        if step < 1:
            raise ValueError(f"{flag}: step must be 1 or more; got {text!r}")
        if stop is not None and stop <= start:
            raise ValueError(f"{flag}: stop must be larger than start (stop is exclusive); got {text!r}")
        return cls(start, stop, step, flag)

    def indices(self, n: int) -> range:
        """The selected 0-based frame indices of an n-frame file (stop is clipped to n)."""
        r = range(*slice(self.start, self.stop, self.step).indices(n))
        if len(r) == 0:
            raise ValueError(f"{self.flag} {self} selects no frames: the file has {n} frames (0 to {n - 1})")
        return r

    def __str__(self) -> str:
        s = f"{self.start}:{'' if self.stop is None else self.stop}"
        return s + (f":{self.step}" if self.step != 1 else "")
