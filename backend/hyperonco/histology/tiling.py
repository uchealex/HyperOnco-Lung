"""Cut a whole-slide image into tissue tiles at a fixed magnification.

    pip install openslide-python openslide-bin

Steps:
  1. thumbnail -> tissue mask (Otsu threshold on colour saturation; background glass is grey/white)
  2. grid over the slide at the target resolution (default 0.5 µm/pixel ≈ 20× objective)
  3. keep tiles that are mostly tissue; if there are more than max_tiles, take a random sample
Each tile is read from the best pyramid level and resized to tile_px × tile_px.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

# Tiles kept per slide. ONE definition: the cohort was encoded at this cap and the models were trained,
# calibrated and tested on bags this size, so new-patient intake must use it too. (They were two
# independent defaults - 300 in the batch script, 1000 here - which made intake 3.3x slower than it
# needed to be on bags larger than any the model saw.) Measured on the held-out split: subsampling the
# stored 300-tile bags down to 50 changes no call and moves slide probability by < 0.011, so the cap is
# well above what this cohort needs. That holds for bulk resections, where tumour is diffuse; a slide
# with a SMALL tumour focus is not represented in CPTAC and would be sampled more thinly at any cap.
MAX_TILES = 300


def otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=256, range=(0, 256))
    p = hist / max(hist.sum(), 1)
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    return float(edges[np.nanargmax(sb)])


@dataclass
class TileGrid:
    path: Path
    coords: np.ndarray          # (n, 2) level-0 x, y of each tile's top-left corner
    grid: np.ndarray            # (n, 2) row, col in the tile grid
    level: int
    read_size: int              # pixels read at `level`
    tile_px: int
    step0: float                # tile size in level-0 pixels
    mpp: float | None
    n_tissue: int               # tissue tiles before sampling


def open_slide(path):
    import openslide
    return openslide.OpenSlide(str(path))


def slide_mpp(slide) -> float | None:
    import openslide
    mpp = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
    if mpp:
        return float(mpp)
    obj = slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)
    return 10.0 / float(obj) if obj else None        # 40x ≈ 0.25 µm/px, 20x ≈ 0.5 µm/px


def tissue_grid(path, target_mpp: float = 0.5, tile_px: int = 224, max_tiles: int = MAX_TILES,
                min_tissue: float = 0.5, seed: int = 0, slide=None) -> TileGrid:
    slide = slide or open_slide(path)
    W, H = slide.dimensions
    mpp = slide_mpp(slide)
    down = (target_mpp / mpp) if mpp else 1.0
    step0 = tile_px * down                                       # tile size in level-0 pixels
    level = slide.get_best_level_for_downsample(max(down, 1.0))
    read_size = int(round(step0 / slide.level_downsamples[level]))

    thumb = slide.get_thumbnail((2048, 2048)).convert("RGB")
    sx, sy = thumb.width / W, thumb.height / H
    hsv = np.asarray(thumb.convert("HSV"))
    sat, val = hsv[..., 1].astype(float), hsv[..., 2].astype(float)
    mask = (sat > max(otsu(sat), 20)) & (val > 30)               # coloured (stained) and not black

    rows, cols = int(H // step0), int(W // step0)
    keep_xy, keep_rc = [], []
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * step0, r * step0
            a, b = int(y0 * sy), int(x0 * sx)
            patch = mask[a:max(a + 1, int((y0 + step0) * sy)), b:max(b + 1, int((x0 + step0) * sx))]
            if patch.size and patch.mean() >= min_tissue:
                keep_xy.append((int(x0), int(y0)))
                keep_rc.append((r, c))
    xy, rc = np.array(keep_xy, dtype=int).reshape(-1, 2), np.array(keep_rc, dtype=int).reshape(-1, 2)
    n_tissue = len(xy)
    if n_tissue > max_tiles:
        idx = np.sort(np.random.default_rng(seed).choice(n_tissue, max_tiles, replace=False))
        xy, rc = xy[idx], rc[idx]
    return TileGrid(Path(path), xy, rc, level, read_size, tile_px, step0, mpp, n_tissue)


def read_tile(slide, grid: TileGrid, i: int) -> Image.Image:
    x, y = grid.coords[i]
    im = slide.read_region((int(x), int(y)), grid.level, (grid.read_size, grid.read_size)).convert("RGB")
    return im if grid.read_size == grid.tile_px else im.resize((grid.tile_px, grid.tile_px), Image.BILINEAR)
