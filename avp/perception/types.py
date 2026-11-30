from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Track:
    id: int
    cls: int
    name: str
    conf: float
    box: tuple[float, float, float, float]      # x1, y1, x2, y2 (pixels)
    distance_m: float | None = None
    distance_parts: dict = field(default_factory=dict)
    ttc_s: float | None = None
    in_ego_path: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["box"] = [round(v, 1) for v in self.box]
        for k in ("distance_m", "ttc_s", "conf"):
            if d[k] is not None:
                d[k] = round(float(d[k]), 2)
        return d


@dataclass
class LaneResult:
    left: tuple[int, int, int, int] | None = None    # x1, y1, x2, y2 (bottom -> top)
    right: tuple[int, int, int, int] | None = None
    mask: np.ndarray | None = None                    # uint8 HxW, 255 = lane marking
    center_offset_px: float | None = None             # +: lane centre is right of image centre
    method: str = "none"


@dataclass
class FrameResult:
    tracks: list[Track]
    lanes: LaneResult
    timings_ms: dict
    brake: float = 0.0
    reason: str = ""
    depth: np.ndarray | None = None
