"""Text-prompted segmentation of a map's orthoimage into a prior: LMPath's recipe with SAM 3.

LMPath (Diller et al., 2026) asks a language model which context labels the target is found in
("parking lot", "road" for a car), segments each label in the overhead image with SAM 3 over
overlapping windows, averages the masks where windows overlap, then sums the labels and normalises.
Here:

* :class:`Sam3Segmenter` runs SAM 3 through Hugging Face Transformers (``Sam3Model``; on Apple
  silicon on the GPU, ``mps``). The weights (``facebook/sam3``) are gated: accept the licence on
  their Hugging Face page and log in (``hf auth login``) once. Loading refuses a checkpoint whose
  text encoder did not load (text prompts would then find nothing; facebook/sam3 discussion 263).
* :func:`segment_map` cuts the image (``imagery.jpg``) into windows ``window_m`` across, overlapping
  by ``overlap``, and asks for every prompt in each. A pixel's value for a prompt is the highest score
  of an instance covering it (0 where none), averaged over the windows it lies in. Each window's
  answer is cached (``sam3/windows/``), so a rerun with a new prompt only asks for that prompt.
  It writes, per prompt, ``sam3/<prompt>.npy`` (the share of each grid cell, rows up) and
  ``sam3/<prompt>.png`` (1 m, with a world file and ``.prj``, to look at in a GIS).
* :func:`sam3_prior` sums the prompts' cell shares (optionally weighted) into
  ``priors/sam3_<object>.npy``: run it with ``prior_model: map, map_prior: sam3_<object>``.
* :func:`compare_with_osm` scores a prompt's cells against an OSM label (precision, recall, IoU).

The segmenter is any callable ``(image rows-down uint8 RGB, prompts) -> {prompt: per-pixel score}``,
so another model (or a test's fake) can stand in.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from marsupial_search.sim.map_dir import map_frame, map_grid, read_map_yaml

from .imagery import load_imagery

SAM3_MODEL = "facebook/sam3"
DEFAULT_PROMPTS = {  # LMPath-style context labels per target (map_models.py labels can pick others)
    "car": ["parking lot", "road"],
    "building": ["building"],
    "hiker": ["footpath", "forest", "grass field"],
}
Segmenter = Callable[[np.ndarray, list[str]], dict[str, np.ndarray]]


@dataclasses.dataclass(frozen=True)
class SegmentConfig:
    window_m: float = 200.0  # window side (SAM 3 sees it at 1008 px: 0.2 m per pixel at 200 m)
    overlap: float = 0.5  # share of a window its neighbour overlaps (LMPath: 0.75, 4x the windows of 0.5)
    work_m: float = 1.0  # resolution the masks are averaged at


def slug(prompt: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")


class Sam3Segmenter:
    """SAM 3 (Transformers ``Sam3Model``): per prompt, each pixel's highest instance score."""

    def __init__(self, model: str = SAM3_MODEL, revision: Optional[str] = None, device: Optional[str] = None,
                 threshold: float = 0.4, mask_threshold: float = 0.5):
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else
                                 "cuda" if torch.cuda.is_available() else "cpu")
        net, info = Sam3Model.from_pretrained(model, revision=revision, output_loading_info=True)
        lost = [k for k in info.get("missing_keys", []) if "text" in k]
        if lost:
            raise RuntimeError(f"{model}: {len(lost)} text-encoder weights did not load (e.g. {lost[0]}), so text "
                               "prompts would find nothing. Try another transformers version or pin a checkpoint "
                               "revision (--revision).")
        self.model = net.to(self.device).eval()
        self.processor = Sam3Processor.from_pretrained(model, revision=revision)
        self.threshold, self.mask_threshold = threshold, mask_threshold
        self.name = f"{model}@{revision or 'main'}|t{threshold:g}|m{mask_threshold:g}"

    def __call__(self, image: np.ndarray, prompts: list[str]) -> dict[str, np.ndarray]:
        pil = Image.fromarray(image)
        inputs = self.processor(images=[pil] * len(prompts), text=list(prompts), return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs)
        results = self.processor.post_process_instance_segmentation(
            out, threshold=self.threshold, mask_threshold=self.mask_threshold,
            target_sizes=inputs.get("original_sizes").tolist())
        maps = {}
        for prompt, res in zip(prompts, results):
            m = np.zeros(image.shape[:2], dtype=np.float32)
            for mask, score in zip(res["masks"], res["scores"]):
                mk = np.asarray(mask.cpu() if hasattr(mask, "cpu") else mask, dtype=bool)
                np.maximum(m, np.where(mk, float(score), 0.0), out=m)
            maps[prompt] = m
        return maps


def _starts(total: float, window: float, stride: float) -> list[float]:
    """Window starts covering [0, total]: every ``stride``, the last flush with the end."""
    if window >= total:
        return [0.0]
    s = list(np.arange(0.0, total - window, stride))
    return s + [total - window]


def segment_map(folder: Path, segmenter: Segmenter, prompts: list[str], cfg: SegmentConfig = SegmentConfig(),
                name: Optional[str] = None, log=print) -> dict[str, np.ndarray]:
    """Per prompt, the share of each grid cell (rows up) the segmenter finds it in; also written to ``sam3/``."""
    doc = read_map_yaml(folder)
    grid, frame = map_grid(doc), map_frame(doc)
    loaded = load_imagery(folder)
    if loaded is None:
        raise FileNotFoundError(f"{folder}: no imagery.jpg; add an imagery section to area.yaml and rebuild")
    img, res = loaded
    W, H = grid.cols * grid.resolution, grid.rows * grid.resolution
    nw, nh = int(round(W / cfg.work_m)), int(round(H / cfg.work_m))
    acc = {p: np.zeros((nh, nw), dtype=np.float32) for p in prompts}
    cnt = np.zeros((nh, nw), dtype=np.float32)
    stride = cfg.window_m * (1.0 - cfg.overlap)
    xs, ys = _starts(W, cfg.window_m, stride), _starts(H, cfg.window_m, stride)
    name = name or getattr(segmenter, "name", type(segmenter).__name__)
    cache = folder / "sam3" / "windows"
    cache.mkdir(parents=True, exist_ok=True)
    k_work = int(round(cfg.window_m / cfg.work_m))
    t0, asked, n = time.time(), 0, len(xs) * len(ys)
    for j, y0 in enumerate(ys):  # y0, x0: the window's top-left in image metres (rows down from the north edge)
        for i, x0 in enumerate(xs):
            key = hashlib.sha1(f"{name}|{cfg.window_m:g}|{x0:.1f},{y0:.1f}".encode()).hexdigest()[:16]
            path = cache / f"{key}.npz"
            have = dict(np.load(path)) if path.exists() else {}
            todo = [p for p in prompts if slug(p) not in have]
            if todo:
                r0, c0 = int(round(y0 / res)), int(round(x0 / res))
                side = int(round(cfg.window_m / res))
                win = img[r0:r0 + side, c0:c0 + side]
                for p, m in segmenter(np.ascontiguousarray(win), todo).items():
                    small = Image.fromarray(np.asarray(m, dtype=np.float32)).resize((k_work, k_work), Image.BILINEAR)
                    have[slug(p)] = np.asarray(small, dtype=np.float16)
                np.savez_compressed(path, **have)
                asked += 1
                if asked % 10 == 0:
                    log(f"  sam3: window {j * len(xs) + i + 1}/{n} ({(time.time() - t0) / asked:.1f} s each)")
            r, c = int(round(y0 / cfg.work_m)), int(round(x0 / cfg.work_m))
            sl = (slice(r, r + k_work), slice(c, c + k_work))
            for p in prompts:
                acc[p][sl] += have[slug(p)].astype(np.float32)[:nh - r, :nw - c]
            cnt[sl] += 1.0
    out_dir = folder / "sam3"
    k_cell = int(round(grid.resolution / cfg.work_m))
    shares = {}
    for p in prompts:
        px = acc[p] / np.maximum(cnt, 1.0)  # rows down
        cells = px[:grid.rows * k_cell, :grid.cols * k_cell].reshape(grid.rows, k_cell, grid.cols, k_cell).mean(axis=(1, 3))
        shares[p] = cells[::-1].copy()  # rows up, as GridSpec arrays are
        np.save(out_dir / f"{slug(p)}.npy", shares[p])
        Image.fromarray(np.clip(px * 255, 0, 255).astype(np.uint8)).save(out_dir / f"{slug(p)}.png")
        (out_dir / f"{slug(p)}.pgw").write_text(f"{cfg.work_m}\n0\n0\n{-cfg.work_m}\n{cfg.work_m / 2}\n"
                                                f"{H - cfg.work_m / 2}\n")
        (out_dir / f"{slug(p)}.prj").write_text(frame.wkt())
        if not shares[p].any():
            log(f"  sam3: '{p}' was found nowhere (if every prompt finds nothing, the text encoder may not have loaded)")
    log(f"  sam3: {n} windows, {asked} asked ({(time.time() - t0) / max(asked, 1):.1f} s each)")
    return shares


def sam3_prior(folder: Path, shares: dict[str, np.ndarray], target: str,
               weights: Optional[dict[str, float]] = None) -> Path:
    """``priors/sam3_<target>.npy``: the prompts' cell shares summed (weighted), normalised."""
    total = sum((weights or {}).get(p, 1.0) * s for p, s in shares.items())
    if not np.any(total > 0):
        raise ValueError(f"no prompt ({', '.join(shares)}) was found anywhere on the map")
    out = folder / "priors" / f"sam3_{slug(target)}.npy"
    out.parent.mkdir(exist_ok=True)
    np.save(out, total / total.sum())
    return out


def compare_with_osm(folder: Path, share: np.ndarray, label: str, min_share: float = 0.3) -> dict:
    """A prompt's cells (share over ``min_share``) against an OSM label mask (``label_<label>``, or
    ``no_target`` for water): precision, recall and IoU over cells."""
    with np.load(folder / "layers.npz") as z:
        osm = z[f"label_{label}" if label != "water" else "no_target"].astype(bool)
    seg = share > min_share
    tp, fp, fn = int((seg & osm).sum()), int((seg & ~osm).sum()), int((~seg & osm).sum())
    return {"label": label, "cells_sam3": int(seg.sum()), "cells_osm": int(osm.sum()),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "iou": tp / max(tp + fp + fn, 1)}
