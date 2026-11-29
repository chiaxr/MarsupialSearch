"""What the map builder's web UI does, without the web: map folders, the edit layer, the preview, overlays
and background jobs. ``server.py`` maps HTTP requests onto a :class:`MapService`.

* A new map is an ``area.yaml`` (a lon/lat box from the UI) and a build job: ``scripts/build_real_map.py``
  in a subprocess (OSM download, imagery, layers, then the check), its output streamed to the UI.
* Edits only ever go into ``edits.geojson`` (``roads.geojson`` stays as built, so a rebuild is
  reproducible); each save keeps the previous file in ``edits_history/``.
* The preview loads the folder as the simulator does (``generate_scenario`` with ``base: real``), so
  what the UI shows is what a mission gets: the road graph, rendezvous points, blocked nodes, what
  each edit did, the prior, the tree cover, and the check's warnings.
"""

from __future__ import annotations

import base64
import dataclasses
import datetime
import io
import re
import shutil
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from marsupial_search.sim.map_dir import (EDIT_KINDS, edit_problem, map_frame, read_geojson, read_map_yaml,
                                          write_geojson)

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")
FOLDER_FILES = {  # files the UI may read from a map folder, and their content types
    "imagery.jpg": "image/jpeg", "nir.jpg": "image/jpeg", "terrain_preview.png": "image/png",
    "preview.png": "image/png", "roads.geojson": "application/geo+json", "report.md": "text/markdown",
    "area.yaml": "text/plain", "map.yaml": "text/plain",
}
HISTORY_KEEP = 50  # saved edits.geojson versions kept in edits_history/
MAX_SIDE_M = 10_000.0
MODEL_TASKS = ("rendezvous", "roads", "prior")


class UserError(ValueError):
    """A request the UI should show back to the user (HTTP 400)."""


# ------------------------------------------------------------------ jobs


@dataclasses.dataclass
class Job:
    id: int
    map: str
    kind: str
    cmd: list[str]
    lines: list[str] = dataclasses.field(default_factory=list)
    status: str = "running"  # running | done | failed | cancelled
    returncode: Optional[int] = None
    started: float = dataclasses.field(default_factory=time.time)
    ended: Optional[float] = None
    proc: Optional[subprocess.Popen] = None

    def to_dict(self, since: int = 0) -> dict:
        return {"id": self.id, "map": self.map, "kind": self.kind, "status": self.status,
                "returncode": self.returncode, "started": self.started, "ended": self.ended,
                "elapsed_s": (self.ended or time.time()) - self.started, "command": " ".join(self.cmd),
                "lines": self.lines[since:], "n_lines": len(self.lines)}


class JobRunner:
    """Subprocesses with their output kept line by line; one running job per map."""

    def __init__(self, cwd: Path):
        self.cwd = cwd
        self.jobs: dict[int, Job] = {}
        self._lock = threading.Lock()
        self._next = 1

    def start(self, map_name: str, kind: str, cmd: list[str]) -> Job:
        with self._lock:
            busy = [j for j in self.jobs.values() if j.map == map_name and j.status == "running"]
            if busy:
                raise UserError(f"{map_name}: a {busy[0].kind} job is still running (job {busy[0].id})")
            job = Job(self._next, map_name, kind, cmd)
            self._next += 1
            self.jobs[job.id] = job
        job.lines.append("$ " + " ".join(cmd))
        job.proc = subprocess.Popen(cmd, cwd=self.cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    bufsize=1, env=_unbuffered_env())
        threading.Thread(target=self._pump, args=(job,), daemon=True).start()
        return job

    def _pump(self, job: Job) -> None:
        assert job.proc is not None and job.proc.stdout is not None
        for line in job.proc.stdout:
            job.lines.append(line.rstrip("\n"))
        job.returncode = job.proc.wait()
        job.ended = time.time()
        if job.status == "running":
            job.status = "done" if job.returncode == 0 else "failed"
        job.lines.append(f"[{job.status} after {job.ended - job.started:.0f} s]")

    def get(self, job_id: int) -> Job:
        if job_id not in self.jobs:
            raise KeyError(f"no job {job_id}")
        return self.jobs[job_id]

    def cancel(self, job_id: int) -> Job:
        job = self.get(job_id)
        if job.status == "running" and job.proc is not None:
            job.status = "cancelled"
            job.proc.terminate()
        return job

    def wait(self, job_id: int, timeout: float = 600.0) -> Job:
        job = self.get(job_id)
        t0 = time.time()
        while job.status == "running" and time.time() - t0 < timeout:
            time.sleep(0.05)
        while job.ended is None and time.time() - t0 < timeout:  # the pump's last line
            time.sleep(0.01)
        return job


def _unbuffered_env() -> dict:
    """The server's environment, unbuffered, with this copy of the package first on the path (so a job
    runs the same code as the server, whatever is installed)."""
    import os

    import marsupial_search

    root = str(Path(marsupial_search.__file__).resolve().parent.parent)
    path = os.pathsep.join([root] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
    return {**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg", "PYTHONPATH": path}


# ------------------------------------------------------------------ the service


class MapService:
    def __init__(self, maps_dir: Path, scripts_dir: Path, python: str = sys.executable):
        self.maps_dir = Path(maps_dir).resolve()
        self.scripts_dir = Path(scripts_dir).resolve()
        self.python = python
        self.jobs = JobRunner(cwd=self.scripts_dir.parent)
        self._preview_cache: dict[tuple, dict] = {}
        self._overlay_cache: dict[tuple, bytes] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------- folders

    def folder(self, name: str, must_exist: bool = True) -> Path:
        if not NAME_RE.match(name or ""):
            raise UserError(f"map name {name!r}: letters, digits, _ and - only (up to 64)")
        folder = self.maps_dir / name
        if must_exist and not folder.is_dir():
            raise KeyError(f"no map folder {name}")
        return folder

    def list_maps(self) -> list[dict]:
        out = []
        for folder in sorted(p for p in self.maps_dir.iterdir() if p.is_dir()) if self.maps_dir.exists() else []:
            if not (folder / "area.yaml").exists() and not (folder / "map.yaml").exists():
                continue
            out.append(self.map_info(folder.name))
        return out

    def map_info(self, name: str) -> dict:
        folder = self.folder(name)
        info: dict = {"name": name, "built": (folder / "map.yaml").exists(), "files": sorted(
            f for f in FOLDER_FILES if (folder / f).exists()),
            "obstruction": (folder / "obstruction.png").exists(),
            "edits": len(read_geojson(folder / "edits.geojson")),
            "suggestions": len(read_geojson(folder / "suggestions.geojson")),
            "priors": sorted(p.stem for p in (folder / "priors").glob("*.npy")),
            "map_dir": f"maps/{name}" if self.maps_dir.name == "maps" else str(folder)}
        if (folder / "area.yaml").exists():
            info["area"] = yaml.safe_load((folder / "area.yaml").read_text()) or {}
        if info["built"]:
            doc = read_map_yaml(folder)
            info["bounds"] = self.bounds(folder, doc)
            info["size_m"], info["cell_m"], info["shape"] = doc["size_m"], doc["cell_m"], doc["shape"]
            info["imagery"] = (doc.get("imagery") or {}).get("attribution") or None
            info["built_date"] = (doc.get("built") or {}).get("date")
        running = [j.id for j in self.jobs.jobs.values() if j.map == name and j.status == "running"]
        info["running_job"] = running[0] if running else None
        return info

    @staticmethod
    def bounds(folder: Path, doc: Optional[dict] = None) -> list[list[float]]:
        """The map's extent as Leaflet bounds [[south, west], [north, east]]: its local frame is centred on
        it, so north is up along its middle and the edges lean by under 0.01 degrees on a few km."""
        doc = doc or read_map_yaml(folder)
        W, H = doc["size_m"]
        ll = map_frame(doc).inverse_xy(np.array([[0.0, 0.0], [W, 0.0], [W, H], [0.0, H]]))
        return [[float(ll[:, 1].min()), float(ll[:, 0].min())], [float(ll[:, 1].max()), float(ll[:, 0].max())]]

    # ---------------------------------------------------------- new map

    def create_map(self, req: dict) -> dict:
        """Write ``maps/<name>/area.yaml`` for a lon/lat box (as its centre and size) and start its build.
        ``req``: name, bbox [west, south, east, north], cell_m, imagery (a preset name or null), canopy_source,
        landing_in_towns, overwrite."""
        name = req.get("name", "")
        folder = self.folder(name, must_exist=False)
        if (folder / "area.yaml").exists() and not req.get("overwrite"):
            raise UserError(f"maps/{name} exists already: pick another name (or rebuild it from its own page)")
        try:
            w, s, e, n = (float(v) for v in req["bbox"])
        except (KeyError, TypeError, ValueError):
            raise UserError("bbox: [west, south, east, north] in degrees")
        if not (-180 <= w < e <= 180 and -85 <= s < n <= 85):
            raise UserError(f"bbox {req['bbox']}: west < east and south < north, in degrees")
        cell = float(req.get("cell_m") or 25.0)
        if not 5.0 <= cell <= 100.0:
            raise UserError("cell_m: 5 to 100 m")
        from marsupial_search.sim.geo import LocalFrame

        probe = LocalFrame((s + n) / 2, (w + e) / 2)
        xs, ys = probe.forward(np.array([w, e, e, w]), np.array([s, s, n, n]))
        width, height = float(xs.max() - xs.min()), float(ys.max() - ys.min())
        if max(width, height) > MAX_SIDE_M or min(width, height) < 4 * cell:
            raise UserError(f"the box is {width:.0f} m x {height:.0f} m: keep each side between {4 * cell:.0f} m "
                            f"and {MAX_SIDE_M:.0f} m")
        # the box as its centre and size to whole cells (a bbox would be measured round all four corners and
        # rounded up: a 1000 m box drawn in lon/lat comes out 1025 m wide at 25 m cells)
        width, height = (float(max(1, round(v / cell)) * cell) for v in (width, height))
        lon_c, lat_c = probe.inverse(np.array([(xs.max() + xs.min()) / 2]), np.array([(ys.max() + ys.min()) / 2]))
        area: dict = {"name": name, "center": [round(float(lat_c[0]), 7), round(float(lon_c[0]), 7)],
                      "size_m": [width, height], "cell_m": cell}
        imagery = req.get("imagery")
        if imagery:
            from marsupial_search.realmap.imagery import PRESETS

            if imagery not in PRESETS:
                raise UserError(f"imagery {imagery!r}: one of {sorted(PRESETS)}, or none")
            area["imagery"] = {"preset": imagery}
            source = req.get("canopy_source") or "max"
            if source not in ("osm", "imagery", "max"):
                raise UserError("canopy_source: osm, imagery or max")
            area["canopy_source"] = source
            if req.get("landing_in_towns"):
                area["landing"] = {"in_towns": True}
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "area.yaml", "w") as f:
            yaml.safe_dump(area, f, sort_keys=False)
        job = self.build(name, force=bool(req.get("overwrite")))
        return {"name": name, "area": area, "size_m": [width, height], "job": job.to_dict()}

    # ---------------------------------------------------------- jobs

    def build(self, name: str, refetch: bool = False, force: bool = False) -> Job:
        folder = self.folder(name)
        cmd = [self.python, "-u", str(self.scripts_dir / "build_real_map.py"), str(folder)]
        cmd += ["--refetch"] * refetch + ["--force"] * force
        return self.jobs.start(name, "build", cmd)

    def check(self, name: str, target_object: str = "car", seed: int = 0) -> Job:
        folder = self.folder(name)
        cmd = [self.python, "-u", str(self.scripts_dir / "build_real_map.py"), str(folder), "--check",
               "--object", _word(target_object), "--seed", str(int(seed))]
        return self.jobs.start(name, "check", cmd)

    def run_model(self, name: str, task: str, model: Optional[str] = None, url: Optional[str] = None,
                  target_object: str = "car", limit: Optional[int] = None) -> Job:
        folder = self.folder(name)
        if task not in MODEL_TASKS:
            raise UserError(f"model task {task!r}: one of {MODEL_TASKS}")
        if not (folder / "map.yaml").exists() or not any((folder / f).exists() for f in ("imagery.jpg",)):
            raise UserError(f"{name}: the model steps need a map built with imagery (imagery.jpg)")
        cmd = [self.python, "-u", str(self.scripts_dir / "map_models.py"), task, str(folder)]
        if model:
            cmd += ["--model", _word(model)]
        if url:
            if not re.match(r"^https?://[\w.\-:\[\]]+(/[\w.\-/]*)?$", url):
                raise UserError(f"url {url!r}: an http(s) address")
            cmd += ["--url", url]
        if task == "prior":
            cmd += ["--object", _word(target_object)]
        if limit:
            cmd += ["--limit", str(int(limit))]
        return self.jobs.start(name, f"model:{task}", cmd)

    # ---------------------------------------------------------- edits

    def get_edits(self, name: str) -> list[dict]:
        return read_geojson(self.folder(name) / "edits.geojson")

    def save_edits(self, name: str, features: list) -> dict:
        """Check every feature, keep the old file in ``edits_history/``, write the new one."""
        folder = self.folder(name)
        if not isinstance(features, list):
            raise UserError("edits: a list of GeoJSON features")
        problems = [f"edit {i}: {p}" for i, f in enumerate(features) if (p := edit_problem(f))]
        if problems:
            raise UserError("; ".join(problems))
        clean = [{"type": "Feature", "properties": dict(f.get("properties") or {}), "geometry": f["geometry"]}
                 for f in features]
        path = folder / "edits.geojson"
        if path.exists():
            hist = folder / "edits_history"
            hist.mkdir(exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            shutil.copy2(path, hist / f"edits-{stamp}.geojson")
            for old in sorted(hist.glob("edits-*.geojson"))[:-HISTORY_KEEP]:
                old.unlink()
        write_geojson(path, clean)
        return {"saved": len(clean), "kinds": {k: sum(1 for f in clean if f["properties"]["edit"] == k)
                                               for k in EDIT_KINDS if any(f["properties"]["edit"] == k for f in clean)}}

    def get_suggestions(self, name: str) -> list[dict]:
        return read_geojson(self.folder(name) / "suggestions.geojson")

    def save_suggestions(self, name: str, features: list) -> dict:
        """What is left to review (the UI moves accepted ones into the edits and drops rejected ones)."""
        folder = self.folder(name)
        if not isinstance(features, list):
            raise UserError("suggestions: a list of GeoJSON features")
        write_geojson(folder / "suggestions.geojson", features)
        return {"saved": len(features)}

    # ---------------------------------------------------------- preview

    def preview(self, name: str, seed: int = 0, target_object: str = "car", prior: Optional[str] = None) -> dict:
        """The folder as a mission loads it: graph, rendezvous points, blocked nodes, edit outcomes, rasters
        (data URLs), report and warnings. Cached until a file in the folder changes."""
        folder = self.folder(name)
        if not (folder / "map.yaml").exists():
            raise UserError(f"{name} is not built yet")
        stamp = tuple((f, (folder / f).stat().st_mtime_ns) for f in
                      ("map.yaml", "edits.geojson", "layers.npz", "roads.geojson", "obstruction.png")
                      if (folder / f).exists())
        key = (name, int(seed), target_object, prior, stamp)
        with self._lock:
            if key in self._preview_cache:
                return self._preview_cache[key]
        out = _preview(folder, int(seed), _word(target_object), prior)
        out["bounds"] = self.bounds(folder)
        with self._lock:
            self._preview_cache = {k: v for k, v in self._preview_cache.items() if k[0] != name}
            self._preview_cache[key] = out
        return out

    def obstruction_overlay(self, name: str) -> bytes:
        """``obstruction.png`` as a see-through PNG (obstructed ground red, the rest clear)."""
        from PIL import Image

        folder = self.folder(name)
        path = folder / "obstruction.png"
        if not path.exists():
            raise KeyError(f"{name}: no obstruction.png (built without imagery)")
        key = (name, path.stat().st_mtime_ns)
        if key not in self._overlay_cache:
            obs = np.asarray(Image.open(path)) > 127
            rgba = np.zeros(obs.shape + (4,), dtype=np.uint8)
            rgba[obs] = (230, 40, 40, 150)
            buf = io.BytesIO()
            Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=False)
            self._overlay_cache = {k: v for k, v in self._overlay_cache.items() if k[0] != name}
            self._overlay_cache[key] = buf.getvalue()
        return self._overlay_cache[key]

    def folder_file(self, name: str, filename: str) -> tuple[bytes, str]:
        if filename not in FOLDER_FILES:
            raise KeyError(filename)
        path = self.folder(name) / filename
        if not path.exists():
            raise KeyError(f"{name}/{filename}")
        return path.read_bytes(), FOLDER_FILES[filename]


def _word(s: str) -> str:
    """A model name or target object for a command line: no spaces or shell syntax (no shell is used)."""
    if not re.match(r"^[\w.\-/:@]{1,128}$", str(s)):
        raise UserError(f"{s!r}: letters, digits and . - / : @ only")
    return str(s)


def _png_data_url(rgba: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _ramp(values: np.ndarray, colors: list[tuple[int, int, int]], alpha: np.ndarray) -> np.ndarray:
    """Grid values in [0, 1] (rows up) to an RGBA image (rows down) through a colour ramp."""
    v = np.clip(values, 0.0, 1.0)[::-1]
    stops = np.linspace(0, 1, len(colors))
    rgb = np.stack([np.interp(v, stops, [c[k] for c in colors]) for k in range(3)], axis=-1)
    return np.concatenate([rgb, (np.clip(alpha[::-1], 0, 1) * 255)[..., None]], axis=-1).astype(np.uint8)


def _preview(folder: Path, seed: int, target_object: str, prior: Optional[str]) -> dict:
    from marsupial_search.core import RobotType
    from marsupial_search.realmap.report import map_report
    from marsupial_search.sim import SCENARIO_BASES, generate_scenario
    from marsupial_search.sim.map_dir import load_world

    cfg = SCENARIO_BASES["real"](seed)
    cfg.map_dir = str(folder)
    cfg.target_object = target_object
    if prior:
        cfg.prior_model, cfg.map_prior = "map", _word(prior)
    doc = read_map_yaml(folder)
    frame = map_frame(doc)
    out: dict = {"name": folder.name, "seed": seed, "object": target_object, "error": None}
    t0 = time.time()
    try:
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # the report's means over empty masks
            sc = generate_scenario(cfg)
            text, warns = map_report(sc)
    except (ValueError, FileNotFoundError) as e:  # the map loads, but no scenario on it (no label cells, ...)
        out["error"] = f"{type(e).__name__}: {e}"
        world, _ = load_world(cfg)
        road = world.road
        rv = np.zeros(road.n_nodes, dtype=bool)
        blocked: list[int] = []
        log, stats = world.meta["map_edits"], world.meta["map_road_stats"]
        out.update(report="", warnings=[out["error"]], rasters={})
    else:
        mm = sc.road_mismatch
        road = mm.apply(sc.graphs[RobotType.UGV], blocked=False)  # every node, with its edges
        rv, blocked = road.rendezvous, list(mm.blocked)
        log, stats = sc.meta["map_edits"], sc.meta["map_road_stats"]
        p = sc.prior / max(sc.prior.max(), 1e-12)
        tree = np.asarray(sc.meta["tree_cover"], dtype=float)
        out.update(report=text, warnings=warns, target=frame.inverse_xy([sc.target_xy])[0].tolist(),
                   ugv_start=frame.inverse_xy([road.positions[sc.init["ugv0"].node]])[0].tolist(),
                   rasters={
                       "prior": _png_data_url(_ramp(p, [(40, 0, 90), (220, 50, 90), (255, 220, 60)], 0.15 + 0.6 * p)),
                       "tree_cover": _png_data_url(_ramp(tree, [(200, 240, 160), (10, 90, 20)], 0.75 * tree)),
                   },
                   stats={"rendezvous": int(rv.sum()), "blocked": len(blocked),
                          "confirmable_prior_mass": sc.meta["confirmable_prior_mass"]})
    ll = frame.inverse_xy(road.positions) if road.n_nodes else np.zeros((0, 2))
    out.update(
        nodes=np.round(ll, 8).tolist(), edges=road.edges.tolist(),
        rendezvous=np.flatnonzero(rv).tolist(), blocked=blocked,
        edit_log=log, road_stats=stats, seconds=round(time.time() - t0, 2),
        edit_outcomes=_edit_outcomes(log, len(read_geojson(folder / "edits.geojson"))),
    )
    out.setdefault("stats", {"rendezvous": int(rv.sum()), "blocked": len(blocked)})
    out["stats"].update(nodes=road.n_nodes, edges=len(road.edges))
    return out


def _edit_outcomes(log: list[str], n: int) -> list[dict]:
    """Per edit in the file, the log lines about it, and whether one says it was ignored."""
    out = [{"lines": [], "ignored": False} for _ in range(n)]
    for line in log:
        m = re.match(r"edit (\d+): (.*)", line)
        if m and int(m.group(1)) < n:
            o = out[int(m.group(1))]
            o["lines"].append(m.group(2))
            o["ignored"] = o["ignored"] or "ignored" in line
    return out
