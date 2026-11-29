"""Local vision-language models (LM Studio, or any OpenAI-compatible server) over a map's imagery.

Every answer is cached in the map folder (``vlm/*.json``, keyed by model, prompt version and place),
so a rerun only asks what it has not asked, and a result can be traced to the question.

* :func:`rendezvous_check`: per road node outside towns (spaced out), a crop round it with the
  clearance circle drawn on, asking whether a UAV could land there. Where the answer and the
  tree-cover rule disagree it writes a *suggestion* (``suggestions.geojson``: ``rendezvous`` or
  ``no_rendezvous`` edits); :func:`accept_suggestions` moves them into ``edits.geojson``. Nothing
  changes the map without that step. Small models are poor at it (README §1.7: qwen3.5-9b calls
  nodes under full canopy open); the build's ``obstruction.png`` rule is the better source.
* :func:`patch_prior`: per patch (100 m), how likely the target is there and which context labels
  are visible: a prior (``priors/vlm_<object>.npy``, ``prior_model: map, map_prior: vlm_<object>``).
* :func:`road_check`: per road node (spaced out), a crop with the node marked, asking whether a car could drive
  there. Where the model sees no road, or a blocked one, it suggests a ``remove`` edit; a road it
  cannot see (trees, shadow) is left alone. Accept them with ``accept_suggestions(kinds=("remove",))``.
  qwen3.5-9b rarely answers "no" even off any road (README §1.7), so few suggestions prove little.
* :func:`disagreements`: from the cached patch answers, where the model and OSM disagree on what is
  in a patch (``vlm/disagreements.geojson``, polygons to review in a GIS: OSM's missing parking lots).
* :func:`pick_labels`: the language-model step of LMPath: which context labels the target is found in.
* :func:`benchmark`: the patch question on a sample of patches, scored against the OSM layers, per model.

The answers are not calibrated: categories (none / low / medium / high) are asked for, not
probabilities, and the weights they get are a choice (``LIKELIHOOD_WEIGHT``).
"""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from marsupial_search.sim.map_dir import map_frame, map_grid, read_geojson, read_map_yaml, write_geojson

from .imagery import crop, load_imagery

LIKELIHOOD = ("none", "low", "medium", "high")
LIKELIHOOD_WEIGHT = {"none": 0.0, "low": 0.1, "medium": 0.4, "high": 1.0}
VISIBLE = ("road", "parking lot", "driveway", "buildings", "trees", "grass or field", "water", "railway",
           "construction site", "sports field")
PROMPT_VERSION = {"rendezvous": 1, "patch": 1, "labels": 1, "road": 1}


@dataclasses.dataclass
class VLMConfig:
    url: str = "http://localhost:1234/v1"
    model: str = "qwen/qwen3.5-9b"
    timeout_s: float = 300.0
    max_tokens: int = 1500  # thinking models spend some on reasoning first
    image_px: int = 448  # crops are sent at this size


class VLMClient:
    """OpenAI-compatible chat completions with an optional image and a JSON-schema answer."""

    def __init__(self, cfg: VLMConfig):
        self.cfg = cfg
        self.calls, self.seconds = 0, 0.0

    def ask(self, prompt: str, schema: dict, image: Optional[np.ndarray] = None) -> dict:
        content: list = [{"type": "text", "text": prompt}]
        if image is not None:
            img = Image.fromarray(image)
            if img.size[0] != self.cfg.image_px:
                img = img.resize((self.cfg.image_px, self.cfg.image_px), Image.BICUBIC)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=90)
            content.append({"type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}})
        body = {"model": self.cfg.model, "temperature": 0, "max_tokens": self.cfg.max_tokens,
                "messages": [{"role": "user", "content": content}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}}}
        req = urllib.request.Request(self.cfg.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
            out = json.loads(resp.read())
        self.calls += 1
        self.seconds += time.time() - t
        msg = out["choices"][0]["message"]
        for text in (msg.get("content"), msg.get("reasoning_content"), msg.get("reasoning")):
            parsed = _json_in(text)
            if parsed is not None:
                return parsed
        raise ValueError(f"{self.cfg.model}: no JSON in the answer: {str(msg)[:300]}")


def _json_in(text) -> Optional[dict]:
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    for cand in [text] + re.findall(r"\{.*\}", text, flags=re.S)[::-1]:
        try:
            v = json.loads(cand)
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            continue
    return None


class _Cache:
    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        self.data[key] = value

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=0, sort_keys=True))


def _map(folder: Path):
    doc = read_map_yaml(folder)
    img = load_imagery(folder)
    if img is None:
        raise FileNotFoundError(f"{folder}: no imagery.jpg; add an imagery section to area.yaml and rebuild")
    grid = map_grid(doc)
    size = (grid.cols * grid.resolution, grid.rows * grid.resolution)
    return doc, map_frame(doc), grid, size, img[0], img[1]


def _spaced(xy: np.ndarray, spacing: float) -> np.ndarray:
    """Indices of a greedy subset of points at least ``spacing`` apart."""
    keep: list[int] = []
    for i, p in enumerate(xy):
        if all(np.hypot(*(p - xy[j])) >= spacing for j in keep):
            keep.append(i)
    return np.array(keep, dtype=int)


# ------------------------------------------------------------------ rendezvous points

RENDEZVOUS_SCHEMA = {
    "type": "object",
    "properties": {
        "trees_in_circle": {"type": "string", "enum": ["none", "few", "many"]},
        "buildings_in_circle": {"type": "boolean"},
        "open_for_landing": {"type": "boolean"},
    },
    "required": ["trees_in_circle", "buildings_in_circle", "open_for_landing"],
    "additionalProperties": False,
}


def rendezvous_prompt(side_m: float, clearance_m: float) -> str:
    return (f"Top-down aerial photo, north up, {side_m:.0f} m across. A ground vehicle is parked at the centre of the "
            f"red circle ({clearance_m:.0f} m radius). A small drone must land on it and take off vertically, so "
            "nothing may overhang the centre and the circle should be clear of trees and buildings. Looking only "
            "inside the red circle: how many trees are there, are there buildings, and is it open enough for the "
            "drone to land at the centre?")


def rendezvous_crop(img, res, size, xy, clearance_m: float, margin_m: float = 15.0) -> tuple[np.ndarray, float]:
    side = 2 * (clearance_m + margin_m)
    c = crop(img, res, size, xy, side)
    pil = Image.fromarray(c)
    d = ImageDraw.Draw(pil)
    n = c.shape[0]
    r = clearance_m / side * n
    w = max(2, n // 150)
    d.ellipse([n / 2 - r, n / 2 - r, n / 2 + r, n / 2 + r], outline=(255, 0, 0), width=w)
    d.line([n / 2 - 4 * w, n / 2, n / 2 + 4 * w, n / 2], fill=(255, 0, 0), width=w)
    d.line([n / 2, n / 2 - 4 * w, n / 2, n / 2 + 4 * w], fill=(255, 0, 0), width=w)
    return np.asarray(pil), side


def rendezvous_open(answer: dict) -> bool:
    return bool(answer.get("open_for_landing")) and answer.get("trees_in_circle") != "many" \
        and not answer.get("buildings_in_circle")


def rendezvous_check(folder: Path, client: VLMClient, spacing_m: float = 100.0, limit: Optional[int] = None,
                     seed: int = 0, log=print) -> dict:
    """Ask about the road nodes outside towns (``spacing_m`` apart); write ``vlm/rendezvous.geojson`` (every
    answer) and ``suggestions.geojson`` (where the answer and the map's rendezvous points disagree)."""
    from marsupial_search.core import RobotType, Terrain
    from marsupial_search.sim import SCENARIO_BASES, generate_scenario

    doc, frame, grid, size, img, res = _map(folder)
    cfg = SCENARIO_BASES["real"](seed)
    cfg.map_dir = str(folder)
    sc = generate_scenario(cfg)
    road = sc.graphs[RobotType.UGV]
    r, c = (np.clip((road.positions[:, k] / grid.resolution).astype(int), 0, n - 1)
            for k, n in ((1, grid.rows), (0, grid.cols)))
    outside = sc.terrain[r, c] != int(Terrain.URBAN)
    cand = np.flatnonzero(outside)
    cand = cand[_spaced(road.positions[cand], spacing_m)]
    if limit is not None:
        cand = cand[:limit]
    cache = _Cache(folder / "vlm" / "rendezvous.json")
    clearance = cfg.rendezvous_clearance_m
    verdicts, suggestions = [], []
    t0 = time.time()
    for k, i in enumerate(cand):
        xy = road.positions[i]
        key = f"{client.cfg.model}|v{PROMPT_VERSION['rendezvous']}|{clearance:g}|{xy[0]:.1f},{xy[1]:.1f}"
        ans = cache.get(key)
        if ans is None:
            image, side = rendezvous_crop(img, res, size, xy, clearance)
            ans = client.ask(rendezvous_prompt(side, clearance), RENDEZVOUS_SCHEMA, image)
            cache.put(key, ans)
            if (k + 1) % 10 == 0:
                cache.save()
                log(f"  rendezvous: {k + 1}/{len(cand)} ({(time.time() - t0) / (k + 1):.1f} s each)")
        vlm_open, cover_open = rendezvous_open(ans), bool(road.rendezvous[i])
        lonlat = frame.inverse_xy(xy)[0].tolist()
        props = {"node": int(i), "vlm_open": vlm_open, "cover_open": cover_open, "model": client.cfg.model, **ans}
        verdicts.append({"type": "Feature", "properties": props, "geometry": {"type": "Point", "coordinates": lonlat}})
        if vlm_open != cover_open:
            suggestions.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": lonlat},
                                "properties": {"edit": "rendezvous" if vlm_open else "no_rendezvous", "source": "vlm",
                                               "model": client.cfg.model, **ans}})
    cache.save()
    write_geojson(folder / "vlm" / "rendezvous.geojson", verdicts)
    write_geojson(folder / "suggestions.geojson", [f for f in read_geojson(folder / "suggestions.geojson")
                                                   if (f.get("properties") or {}).get("edit") not in
                                                   ("rendezvous", "no_rendezvous")] + suggestions)
    agree = sum(f["properties"]["vlm_open"] == f["properties"]["cover_open"] for f in verdicts)
    return {"asked": len(cand), "agree": agree, "suggest_rendezvous": sum(
        f["properties"]["edit"] == "rendezvous" for f in suggestions), "suggest_no_rendezvous": sum(
        f["properties"]["edit"] == "no_rendezvous" for f in suggestions)}


# ------------------------------------------------------------------ roads

ROAD_SCHEMA = {
    "type": "object",
    "properties": {
        "road_at_cross": {"type": "string", "enum": ["yes", "hidden by trees or shadow", "no"]},
        "surface": {"type": "string", "enum": ["paved", "unpaved", "unclear"]},
        "blocked": {"type": "boolean"},
    },
    "required": ["road_at_cross", "surface", "blocked"],
    "additionalProperties": False,
}
ROAD_CROP_M = 60.0


def road_prompt(side_m: float) -> str:
    return (f"Top-down aerial photo, north up, {side_m:.0f} m across. Is there a road or track a car could drive on "
            "under the centre of the red cross? Answer 'hidden by trees or shadow' if tree crowns or shadow cover "
            "the centre so you cannot tell. Give its surface, and whether it is blocked there (a barrier, "
            "construction, a building or water across it, or it ends).")


def road_crop(img, res, size, xy, side_m: float = ROAD_CROP_M) -> np.ndarray:
    c = crop(img, res, size, xy, side_m)
    pil = Image.fromarray(c)
    d = ImageDraw.Draw(pil)
    n = c.shape[0]
    w, arm = max(2, n // 150), n // 12
    d.line([n / 2 - arm, n / 2, n / 2 + arm, n / 2], fill=(255, 0, 0), width=w)
    d.line([n / 2, n / 2 - arm, n / 2, n / 2 + arm], fill=(255, 0, 0), width=w)
    return np.asarray(pil)


def road_flagged(answer: dict) -> bool:
    """Does the answer say the map's road is not drivable there (and not merely out of sight)?"""
    return answer.get("road_at_cross") == "no" or bool(answer.get("blocked"))


def road_check(folder: Path, client: VLMClient, spacing_m: float = 150.0, limit: Optional[int] = None,
               seed: int = 0, log=print) -> dict:
    """Ask about the road nodes (``spacing_m`` apart); write ``vlm/roads.geojson`` (every answer) and
    ``remove`` suggestions (``suggestions.geojson``) where the model sees no road or a blocked one."""
    from marsupial_search.core import RobotType
    from marsupial_search.sim import SCENARIO_BASES, generate_scenario

    doc, frame, grid, size, img, res = _map(folder)
    cfg = SCENARIO_BASES["real"](seed)
    cfg.map_dir = str(folder)
    road = generate_scenario(cfg).graphs[RobotType.UGV]
    cand = _spaced(road.positions, spacing_m)
    if limit is not None:
        cand = cand[:limit]
    cache = _Cache(folder / "vlm" / "roads.json")
    verdicts, suggestions = [], []
    t0 = time.time()
    for k, i in enumerate(cand):
        xy = road.positions[i]
        key = f"{client.cfg.model}|v{PROMPT_VERSION['road']}|{ROAD_CROP_M:g}|{xy[0]:.1f},{xy[1]:.1f}"
        ans = cache.get(key)
        if ans is None:
            ans = client.ask(road_prompt(ROAD_CROP_M), ROAD_SCHEMA, road_crop(img, res, size, xy))
            cache.put(key, ans)
            if (k + 1) % 10 == 0:
                cache.save()
                log(f"  roads: {k + 1}/{len(cand)} ({(time.time() - t0) / (k + 1):.1f} s each)")
        lonlat = frame.inverse_xy(xy)[0].tolist()
        flag = road_flagged(ans)
        props = {"node": int(i), "flagged": flag, "model": client.cfg.model, **ans}
        verdicts.append({"type": "Feature", "properties": props, "geometry": {"type": "Point", "coordinates": lonlat}})
        if flag:
            suggestions.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": lonlat},
                                "properties": {"edit": "remove", "source": "vlm", "model": client.cfg.model, **ans}})
    cache.save()
    write_geojson(folder / "vlm" / "roads.geojson", verdicts)
    write_geojson(folder / "suggestions.geojson", [f for f in read_geojson(folder / "suggestions.geojson")
                                                   if (f.get("properties") or {}).get("edit") != "remove"]
                  + suggestions)
    seen = [f["properties"]["road_at_cross"] for f in verdicts]
    return {"asked": len(cand), "road": seen.count("yes"), "hidden": seen.count("hidden by trees or shadow"),
            "no_road": seen.count("no"), "blocked": sum(bool(f["properties"]["blocked"]) for f in verdicts),
            "unpaved": sum(f["properties"]["surface"] == "unpaved" for f in verdicts),
            "suggest_remove": len(suggestions)}


def accept_suggestions(folder: Path, kinds: tuple[str, ...] = ("rendezvous", "no_rendezvous")) -> int:
    """Move suggestions of these kinds into ``edits.geojson`` (skipping ones already there)."""
    edits = read_geojson(folder / "edits.geojson")
    have = {(f["properties"].get("edit"), tuple(np.round(f["geometry"]["coordinates"], 7)))
            for f in edits if f.get("geometry", {}).get("type") == "Point"}
    keep, n = [], 0
    for f in read_geojson(folder / "suggestions.geojson"):
        kind = (f.get("properties") or {}).get("edit")
        if kind in kinds:
            k = (kind, tuple(np.round(f["geometry"]["coordinates"], 7)))
            if k not in have:
                edits.append(f)
                have.add(k)
                n += 1
        else:
            keep.append(f)
    write_geojson(folder / "edits.geojson", edits)
    write_geojson(folder / "suggestions.geojson", keep)
    return n


# ------------------------------------------------------------------ patches: prior and benchmark

PATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "likelihood": {"type": "string", "enum": list(LIKELIHOOD)},
        "visible": {"type": "array", "items": {"type": "string", "enum": list(VISIBLE)}},
    },
    "required": ["likelihood", "visible"],
    "additionalProperties": False,
}


def patch_prompt(target: str, side_m: float) -> str:
    return (f"Top-down aerial photo, north up, {side_m:.0f} m across. A search team is looking for a {target} from the "
            f"air. Judging only from what is visible, how likely is it that a {target} is somewhere in this area "
            f"(none, low, medium, high)? Also list everything from this list that is visible: {', '.join(VISIBLE)}.")


def _patches(grid, patch_m: float) -> tuple[list[tuple[float, float]], int, int]:
    k = max(1, int(round(patch_m / grid.resolution)))
    nr, nc = -(-grid.rows // k), -(-grid.cols // k)
    centres = [((pc + 0.5) * k * grid.resolution, (pr + 0.5) * k * grid.resolution) for pr in range(nr) for pc in range(nc)]
    return centres, nr, nc


def ask_patch(client: VLMClient, cache: _Cache, img, res, size, xy, target: str, patch_m: float) -> dict:
    key = f"{client.cfg.model}|v{PROMPT_VERSION['patch']}|{target}|{patch_m:g}|{xy[0]:.1f},{xy[1]:.1f}"
    ans = cache.get(key)
    if ans is None:
        ans = client.ask(patch_prompt(target, patch_m), PATCH_SCHEMA, crop(img, res, size, xy, patch_m))
        cache.put(key, ans)
    return ans


def patch_prior(folder: Path, client: VLMClient, target: str = "car", patch_m: float = 100.0,
                blur_patches: float = 0.5, log=print) -> Path:
    """``priors/vlm_<target>.npy``: each patch's likelihood weight over its cells, blurred, normalised."""
    doc, frame, grid, size, img, res = _map(folder)
    centres, nr, nc = _patches(grid, patch_m)
    cache = _Cache(folder / "vlm" / "patches.json")
    vals = np.zeros(len(centres))
    t0 = time.time()
    for i, xy in enumerate(centres):
        vals[i] = LIKELIHOOD_WEIGHT[ask_patch(client, cache, img, res, size, xy, target, patch_m)["likelihood"]]
        if (i + 1) % 20 == 0:
            cache.save()
            log(f"  prior: {i + 1}/{len(centres)} ({(time.time() - t0) / (i + 1):.1f} s each)")
    cache.save()
    k = max(1, int(round(patch_m / grid.resolution)))
    cells = np.kron(vals.reshape(nr, nc), np.ones((k, k)))[:grid.rows, :grid.cols]
    if blur_patches > 0:
        cells = gaussian_filter(cells, blur_patches * k)
    if cells.sum() <= 0:
        raise ValueError("the model rated every patch 'none'")
    out = folder / "priors" / f"vlm_{target}.npy"
    out.parent.mkdir(exist_ok=True)
    np.save(out, cells / cells.sum())
    return out


def disagreements(folder: Path, model: str = VLMConfig.model, target: str = "car", patch_m: float = 100.0) -> dict:
    """Where the cached patch answers (``patch_prior`` asked them) and the map's layers (``osm_truth``)
    disagree on what a patch holds: ``vlm/disagreements.geojson``, one polygon per patch and label, with
    ``model`` and ``osm`` (True: present). Nothing is asked; patches never asked are skipped."""
    doc, frame, grid, size, img, res = _map(folder)
    cache = _Cache(folder / "vlm" / "patches.json")
    centres, _, _ = _patches(grid, patch_m)
    feats, counts, asked = [], {}, 0
    for xy in centres:
        ans = cache.get(f"{model}|v{PROMPT_VERSION['patch']}|{target}|{patch_m:g}|{xy[0]:.1f},{xy[1]:.1f}")
        if ans is None:
            continue
        asked += 1
        seen = set(ans.get("visible", []))
        h = patch_m / 2
        ring = frame.inverse_xy(np.array([[xy[0] - h, xy[1] - h], [xy[0] + h, xy[1] - h], [xy[0] + h, xy[1] + h],
                                          [xy[0] - h, xy[1] + h], [xy[0] - h, xy[1] - h]])).tolist()
        for label, osm in osm_truth(folder, grid, xy, patch_m).items():
            if (label in seen) != osm:
                key = f"{label}: {'model only' if not osm else 'OSM only'}"
                counts[key] = counts.get(key, 0) + 1
                feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                              "properties": {"label": label, "model": not osm, "osm": osm, "vlm_model": model,
                                             "likelihood": ans.get("likelihood")}})
    if not asked:
        raise FileNotFoundError(f"no cached patch answers for {model} ({target}, {patch_m:g} m): run the prior task first")
    write_geojson(folder / "vlm" / "disagreements.geojson", feats)
    return {"patches": asked, **dict(sorted(counts.items()))}


def osm_truth(folder: Path, grid, xy, patch_m: float) -> dict[str, bool]:
    """What the OSM layers say is in a patch, for the labels they can check."""
    with np.load(folder / "layers.npz") as z:
        L = {k: z[k] for k in z.files}
    k = max(1, int(round(patch_m / grid.resolution)))
    c0, r0 = int(xy[0] / grid.resolution) - k // 2, int(xy[1] / grid.resolution) - k // 2
    sl = (slice(max(r0, 0), r0 + k), slice(max(c0, 0), c0 + k))
    # trees: the imagery's tree cover where there is one (OSM tags only woods, not yard and street trees)
    canopy = L.get("canopy_imagery", L.get("canopy_osm", L["canopy"]))[sl]
    return {
        "buildings": bool(L["building_cover"][sl].mean() > 0.05),
        "trees": bool(canopy.mean() > 0.2),
        "parking lot": bool(L["label_parking"][sl].any()),
        "water": bool(L["no_target"][sl].any()),
    }


def benchmark(folder: Path, models: list[str], n: int = 40, patch_m: float = 100.0, target: str = "car",
              url: str = VLMConfig.url, seed: int = 0, log=print) -> list[dict]:
    """The patch question on ``n`` random patches per model, scored against the map's layers (buildings,
    parking and water from OSM, trees from the imagery where there is one: present or not), with seconds per answer. OSM is incomplete (parking above
    all), so a model can be right where OSM is wrong: read the scores side by side, not as truth."""
    doc, frame, grid, size, img, res = _map(folder)
    centres, _, _ = _patches(grid, patch_m)
    pick = np.random.default_rng(seed).choice(len(centres), size=min(n, len(centres)), replace=False)
    cache = _Cache(folder / "vlm" / "patches.json")
    rows = []
    for model in models:
        client = VLMClient(VLMConfig(url=url, model=model))
        tally = {lab: [0, 0, 0, 0] for lab in ("buildings", "trees", "parking lot", "water")}  # tp, fp, fn, tn
        fresh = 0
        for i in pick:
            before = client.calls
            ans = ask_patch(client, cache, img, res, size, centres[i], target, patch_m)
            fresh += client.calls - before
            truth = osm_truth(folder, grid, centres[i], patch_m)
            for lab, t in truth.items():
                p = lab in ans["visible"]
                tally[lab][0 if p and t else 1 if p else 2 if t else 3] += 1
            cache.save()
        row = {"model": model, "patches": len(pick), "s_per_answer": client.seconds / fresh if fresh else float("nan")}
        f1s = []
        for lab, (tp, fp, fn, tn) in tally.items():
            row[f"{lab}_f1"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
            row[f"{lab}_n"] = tp + fn
            if tp + fp + fn:
                f1s.append(row[f"{lab}_f1"])
        row["mean_f1"] = float(np.mean(f1s)) if f1s else float("nan")
        rows.append(row)
        log(f"  {model}: mean F1 {row['mean_f1']:.2f}, {row['s_per_answer']:.1f} s per answer")
    return rows


# ------------------------------------------------------------------ labels (LMPath's language-model step)


def pick_labels(client: VLMClient, target: str, labels: dict[str, str]) -> dict:
    """Which of ``labels`` (name -> description) a ``target`` is likely found in."""
    schema = {"type": "object", "properties": {"labels": {"type": "array", "items": {"type": "string",
                                                                                     "enum": list(labels)}},
                                               "reason": {"type": "string"}},
              "required": ["labels", "reason"], "additionalProperties": False}
    listing = "\n".join(f"- {k}: {v}" for k, v in labels.items())
    prompt = (f"A team searches an area from the air for a {target}. Which of these map labels mark places where a "
              f"{target} is likely to be found? Pick only the ones that matter; give a one-sentence reason.\n{listing}")
    return client.ask(prompt, schema)


LABEL_DESCRIPTIONS = {
    "road": "drivable roads outside towns",
    "urban": "built-up town areas (streets, yards, roofs)",
    "parking": "parking lots",
    "building": "building footprints (roofs)",
    "park": "parks and gardens",
    "farmland": "fields, meadows and farmyards",
    "forest": "woods and forest",
    "vegetation": "any ground off the roads and outside towns",
    "road_near_vegetation": "roads next to vegetation",
    "vegetation_near_road_node": "vegetation within sight of a road",
}
