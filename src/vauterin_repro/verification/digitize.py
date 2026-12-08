"""Digitise curves from the paper's raster figures (run once; results are committed).

``uv run python -m vauterin_repro.verification.digitize`` writes
``reference/digitized/<figure>__<curve>.csv`` (columns x, y in data units) and an overlay
image per figure (``reference/digitized/check_<figure>.png``) that redraws the digitised
points on top of the original, so that every digitisation can be checked by eye.

How it works, per figure (all plots are matplotlib defaults, which makes this robust):
1. the axes frame is the pair of rows / columns with the longest runs of dark pixels;
2. the major ticks are the dark pixels just *outside* the bottom and left frame lines;
3. the tick values are given in ``SPECS`` as (first value, step), read off the figure;
   a linear least-squares fit of value vs pixel gives the calibration (pixel -> data);
4. a curve is the set of pixels of one colour inside the frame; for each pixel column we
   keep the run of such pixels closest to the one kept in the previous column (this
   follows the curve and ignores the legend sample and other curves of the same colour).

The digitised curves are accurate to about one pixel: ~0.05 MeV in energy and 0.3-1 %
of the y range, far below the differences being measured.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger as log
from PIL import Image, ImageDraw

Mask = np.ndarray  # boolean image

COLOURS = {
    # saturated colours of matplotlib's named colours, with JPEG tolerance
    "red": lambda r, g, b: (r > 190) & (g < 80) & (b < 80),
    "blue": lambda r, g, b: (b > 190) & (r < 80) & (g < 80),
    "green": lambda r, g, b: (g > 90) & (r < 70) & (b < 70),
    "orange": lambda r, g, b: (r > 210) & (g > 120) & (g < 200) & (b < 70),
}


@dataclass(frozen=True)
class CurveSpec:
    """One curve to extract: its colour and where the tracking starts."""

    name: str
    colour: str
    start: str = "bottom"  # first column: take the lowest ("bottom") or highest ("top") run
    max_jump_px: int = 60  # larger jumps between neighbouring columns are not followed


@dataclass(frozen=True)
class FigureSpec:
    """One figure: its axis tick values and the curves to extract."""

    name: str
    x_ticks: tuple[float, float]  # (value of the first major tick, step)
    y_ticks: tuple[float, float]
    curves: tuple[CurveSpec, ...] = field(default_factory=tuple)
    # legend box to ignore, as fractions of the frame: (x0, x1, y0, y1), y from the top
    legend: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


_PRED = (CurveSpec("prediction", "red"),)
_PINN = (CurveSpec("pinn", "red"),)
# legend positions (read off the figures)
_UR, _UR_TALL, _UL, _UL_TALL = (
    (0.55, 1, 0, 0.45),
    (0.55, 1, 0, 0.62),
    (0, 0.42, 0, 0.42),
    (0, 0.42, 0, 0.62),
)
SPECS: tuple[FigureSpec, ...] = (
    FigureSpec("fig03_Ni-60", (0, 5), (0, 20), _PINN, (0.62, 1, 0, 0.3)),
    FigureSpec("fig03_Pb-208", (0, 5), (0, 200), _PINN, (0.62, 1, 0, 0.3)),
    FigureSpec("fig04_Si-30", (0, 5), (0, 5), _PINN, (0.62, 1, 0, 0.3)),
    FigureSpec("fig04_U-233", (0, 5), (0, 25), _PINN, (0.62, 1, 0, 0.3)),
    FigureSpec(
        "fig05_losses_V-51",
        (0, 500),
        (0, 0.05),
        (
            CurveSpec("data", "red", "top"),
            CurveSpec("lorentz", "blue", "top"),
            CurveSpec("mono", "green"),
            CurveSpec("threshold", "orange"),
        ),
        (0.42, 1, 0, 0.45),
    ),
    FigureSpec(
        "fig06_constraints_V-51",
        (0, 5),
        (0, 20),
        (CurveSpec("raw", "red"), CurveSpec("constrained", "orange")),
        (0, 0.5, 0, 0.42),
    ),
    FigureSpec(
        "fig09_learning_curve",
        (0, 200),
        (10, 10),
        (CurveSpec("train", "red", "top"), CurveSpec("validation", "blue", "top")),
        (0.65, 1, 0, 0.15),
    ),
    FigureSpec("fig12_Sc-45", (0, 5), (0, 20), _PRED, _UL_TALL),
    FigureSpec("fig12_Mn-55", (0, 5), (0, 20), _PRED, _UL_TALL),
    FigureSpec("fig12_Cu-65", (0, 5), (0, 50), _PRED, _UL_TALL),
    FigureSpec("fig12_Pb-208", (0, 5), (0, 200), _PRED, _UR_TALL),
    FigureSpec("fig13_Y-87", (0, 5), (0, 50), _PRED, _UL),
    FigureSpec("fig13_Y-88", (0, 5), (0, 50), _PRED, _UL),
    FigureSpec("fig13_Y-89", (0, 5), (0, 50), _PRED, _UL_TALL),
    FigureSpec("fig13_Y-90", (0, 5), (0, 50), _PRED, _UL),
    FigureSpec("fig13_Y-91", (0, 5), (0, 50), _PRED, _UL),
    FigureSpec("fig13_Y-92", (0, 5), (0, 50), _PRED, _UL),
    FigureSpec("fig14_U-235", (0, 5), (0, 100), _PRED, _UR_TALL),
    FigureSpec("fig14_U-238", (0, 5), (0, 100), _PRED, _UR_TALL),
    FigureSpec("fig15_Pa-231", (0, 5), (0, 100), _PRED, _UR),
    FigureSpec("fig15_Am-243", (0, 5), (0, 100), _PRED, _UR),
    FigureSpec("fig15_Cm-247", (0, 5), (0, 100), _PRED, _UR),
    FigureSpec("fig15_Pu-240", (0, 5), (0, 50), _PRED, _UR),
    FigureSpec("fig16_Rb-94", (5, 5), (0, 50), _PRED, _UR),
    FigureSpec("fig16_I-137", (0, 5), (0, 100), _PRED, _UR),
)


@dataclass(frozen=True)
class Frame:
    """Pixel box of the axes (inclusive outer edges of the spines)."""

    left: int
    right: int
    top: int
    bottom: int


def _dark(img: np.ndarray) -> Mask:
    return img.sum(axis=2) < 200


def find_frame(img: np.ndarray) -> Frame:
    """The axes box: the longest dark horizontal and vertical lines."""
    dark = _dark(img)
    rows = dark.sum(axis=1)
    cols = dark.sum(axis=0)
    h_lines = np.where(rows > 0.8 * rows.max())[0]
    v_lines = np.where(cols > 0.8 * cols.max())[0]
    return Frame(int(v_lines.min()), int(v_lines.max()), int(h_lines.min()), int(h_lines.max()))


def _clusters(indices: np.ndarray) -> list[float]:
    """Centres of runs of consecutive integers."""
    if len(indices) == 0:
        return []
    splits = np.where(np.diff(indices) > 1)[0] + 1
    return [float(np.mean(group)) for group in np.split(indices, splits)]


def find_ticks(img: np.ndarray, frame: Frame) -> tuple[list[float], list[float]]:
    """Pixel positions of the major ticks below the x axis and left of the y axis."""
    dark = _dark(img)
    x_ticks = _clusters(
        np.where(dark[frame.bottom + 3, frame.left : frame.right + 1])[0] + frame.left
    )
    y_ticks = _clusters(
        np.where(dark[frame.top : frame.bottom + 1, frame.left - 3])[0] + frame.top
    )
    return x_ticks, sorted(y_ticks, reverse=True)  # y: bottom tick first


def calibration(pixels: list[float], first: float, step: float) -> tuple[float, float]:
    """Least-squares (slope, intercept) of value = slope * pixel + intercept."""
    values = first + step * np.arange(len(pixels))
    slope, intercept = np.polyfit(pixels, values, 1)
    return float(slope), float(intercept)


RESET_AFTER_MISSES = 15  # columns without a match before the track is re-started


def track_curve(mask: Mask, frame: Frame, spec: CurveSpec) -> list[tuple[int, float]]:
    """(column, row) of the curve, following it from left to right.

    If no run is found near the previous point for ``RESET_AFTER_MISSES`` columns (a
    vertical drop, a stretch hidden under another curve), the track restarts with the
    ``start`` rule.
    """
    points: list[tuple[int, float]] = []
    previous: float | None = None
    misses = 0
    for col in range(frame.left + 3, frame.right - 2):
        rows = np.where(mask[frame.top + 3 : frame.bottom - 2, col])[0] + frame.top + 3
        runs = _clusters(rows)
        if not runs:
            misses += 1
            continue
        if previous is None or misses > RESET_AFTER_MISSES:
            chosen = max(runs) if spec.start == "bottom" else min(runs)
        else:
            chosen = min(runs, key=lambda r: abs(r - previous))
            if abs(chosen - previous) > spec.max_jump_px:
                misses += 1
                continue
        points.append((col, chosen))
        previous, misses = chosen, 0
    return points


def _without_legend(mask: Mask, frame: Frame, legend: tuple[float, float, float, float]) -> Mask:
    """Copy of ``mask`` with the legend box blanked out."""
    x0, x1, y0, y1 = legend
    width, height = frame.right - frame.left, frame.bottom - frame.top
    out = mask.copy()
    out[
        frame.top + int(y0 * height) : frame.top + int(y1 * height) + 1,
        frame.left + int(x0 * width) : frame.left + int(x1 * width) + 1,
    ] = False
    return out


def digitize_figure(spec: FigureSpec, src_dir: Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    """Digitise every curve of one figure; write CSVs and an overlay check image."""
    image = Image.open(src_dir / f"{spec.name}.png").convert("RGB")
    img = np.asarray(image).astype(int)
    frame = find_frame(img)
    x_px, y_px = find_ticks(img, frame)
    ax_, bx = calibration(x_px, *spec.x_ticks)
    ay, by = calibration(y_px, *spec.y_ticks)
    log.debug(
        "{}: frame {}, {} x ticks, {} y ticks, x = {:.4f} px + {:.3f}, y = {:.5f} px + {:.3f}",
        spec.name, frame, len(x_px), len(y_px), ax_, bx, ay, by,
    )  # fmt: skip
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    curves: dict[str, pd.DataFrame] = {}
    for curve in spec.curves:
        mask = _without_legend(COLOURS[curve.colour](r, g, b), frame, spec.legend)
        pts = track_curve(mask, frame, curve)
        frame_df = pd.DataFrame(
            {"x": [ax_ * c + bx for c, _ in pts], "y": [ay * row + by for _, row in pts]}
        )
        curves[curve.name] = frame_df
        frame_df.to_csv(
            out_dir / f"{spec.name}__{curve.name}.csv", index=False, float_format="%.5g"
        )
        for c, row in pts[::3]:
            draw.ellipse([c - 1.5, row - 1.5, c + 1.5, row + 1.5], outline=(0, 0, 0))
        log.info("{} / {}: {} points digitised", spec.name, curve.name, len(frame_df))
    for px in x_px:
        draw.line([px, frame.bottom, px, frame.bottom + 12], fill=(255, 0, 255), width=2)
    for py in y_px:
        draw.line([frame.left - 12, py, frame.left, py], fill=(255, 0, 255), width=2)
    overlay.save(out_dir / f"check_{spec.name}.png")
    return curves


@dataclass(frozen=True)
class MarkerSpec:
    """A scatter plot whose markers are digitised (one CSV per colour)."""

    name: str
    x_ticks: tuple[float, float]
    y_ticks: tuple[float, float]
    colours: tuple[tuple[str, str], ...]  # (colour, label)
    legend: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


MARKER_SPECS: tuple[MarkerSpec, ...] = (
    MarkerSpec("fig07_rmse_vs_A", (0, 50), (0, 50), (("red", "pinn"),), (0.8, 1, 0, 0.15)),
    MarkerSpec("fig07_ln_r2_vs_A", (0, 50), (0, 0.5), (("red", "pinn"),), (0.8, 1, 0, 0.15)),
    MarkerSpec(
        "fig08_isotope_split",
        (0, 20),
        (0, 20),
        (("blue", "train"), ("red", "test"), ("green", "validation")),
        (0, 0.3, 0, 0.2),
    ),
)


def _components(mask: Mask) -> list[tuple[float, float, int]]:
    """Connected components (4-neighbour flood fill): (column, row, size) of each blob."""
    seen = np.zeros_like(mask, dtype=bool)
    blobs = []
    for r0, c0 in zip(*np.nonzero(mask), strict=True):
        if seen[r0, c0]:
            continue
        stack, pixels = [(r0, c0)], []
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            pixels.append((r, c))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if (
                    0 <= rr < mask.shape[0]
                    and 0 <= cc < mask.shape[1]
                    and mask[rr, cc]
                    and not seen[rr, cc]
                ):
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        rows, cols = zip(*pixels, strict=True)
        blobs.append((float(np.mean(cols)), float(np.mean(rows)), len(pixels)))
    return blobs


def digitize_markers(spec: MarkerSpec, src_dir: Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    """Centres of the markers of each colour; overlapping markers form one blob, whose
    ``n_markers`` estimate is its area divided by the median blob area.
    """
    img = np.asarray(Image.open(src_dir / f"{spec.name}.png").convert("RGB")).astype(int)
    frame = find_frame(img)
    x_px, y_px = find_ticks(img, frame)
    ax_, bx = calibration(x_px, *spec.x_ticks)
    ay, by = calibration(y_px, *spec.y_ticks)
    out = {}
    for colour, label in spec.colours:
        mask = _without_legend(
            COLOURS[colour](img[..., 0], img[..., 1], img[..., 2]), frame, spec.legend
        )
        inner = np.zeros_like(mask)
        inner[frame.top + 2 : frame.bottom - 1, frame.left + 2 : frame.right - 1] = True
        blobs = [b for b in _components(mask & inner) if b[2] >= 4]
        median = float(np.median([b[2] for b in blobs])) if blobs else 1.0
        frame_df = pd.DataFrame(
            {
                "x": [ax_ * c + bx for c, _, _ in blobs],
                "y": [ay * r + by for _, r, _ in blobs],
                "n_markers": [max(1, round(n / median)) for _, _, n in blobs],
            }
        )
        frame_df.to_csv(out_dir / f"{spec.name}__{label}.csv", index=False, float_format="%.5g")
        log.info(
            "{} / {}: {} blobs, ~{} markers",
            spec.name,
            label,
            len(frame_df),
            frame_df["n_markers"].sum(),
        )
        out[label] = frame_df
    return out


def main(reference: Path = Path("reference")) -> None:
    """Digitise every figure in ``SPECS``."""
    src, out = reference / "paper_figures", reference / "digitized"
    out.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        digitize_figure(spec, src, out)
    for marker_spec in MARKER_SPECS:
        digitize_markers(marker_spec, src, out)


if __name__ == "__main__":
    main()
