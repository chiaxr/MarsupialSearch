"""A map folder's check: what the road graph, rendezvous points, terrain and prior came out as, what
each edit did, and what looks wrong (``report.md``, written by ``scripts/build_real_map.py``)."""

from __future__ import annotations

import collections
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra

from marsupial_search.core import RobotType, Terrain
from marsupial_search.sim import Scenario
from marsupial_search.sim.map_dir import read_geojson


def rendezvous_gaps(scenario: Scenario) -> np.ndarray:
    """Per mapped road node outside towns, the road distance to the nearest rendezvous point (inf: none)."""
    road = scenario.graphs[RobotType.UGV]
    rv = np.flatnonzero(road.rendezvous)
    d = dijkstra(road.csr, directed=False, indices=rv, min_only=True) if len(rv) else np.full(road.n_nodes, np.inf)
    r = np.clip(((road.positions[:, 1] - scenario.grid.origin[1]) / scenario.grid.resolution).astype(int), 0,
                scenario.grid.rows - 1)
    c = np.clip(((road.positions[:, 0] - scenario.grid.origin[0]) / scenario.grid.resolution).astype(int), 0,
                scenario.grid.cols - 1)
    return d[scenario.terrain[r, c] != int(Terrain.URBAN)]


def map_report(scenario: Scenario) -> tuple[str, list[str]]:
    """Markdown report and its warnings."""
    m, g = scenario.meta, scenario.grid
    cfg = m["config"]
    road = scenario.graphs[RobotType.UGV]
    stats = m.get("map_road_stats", {})
    warn: list[str] = []
    W, H = g.cols * g.resolution, g.rows * g.resolution
    deg = np.diff(road.csr.indptr)
    border = ((road.positions < g.resolution) | (road.positions > np.array([W, H]) - g.resolution)).any(axis=1)
    gaps = rendezvous_gaps(scenario)
    reach = cfg.fleet.rendezvous_reach()  # how far from one a node may be (core.rendezvous_reach)
    tf = m["terrain_fractions"]

    lines = [f"# Map check: {m.get('map_name', scenario.name)}", ""]
    lines += [f"- area: {W / 1e3:.2f} km x {H / 1e3:.2f} km, {g.resolution:g} m cells ({g.cols} x {g.rows})",
              f"- frame: `{m.get('map_frame', '')}`",
              f"- terrain: road {tf['road']:.1%}, urban {tf['urban']:.1%}, vegetation {tf['vegetation']:.1%}; "
              f"target never in {m.get('map_no_target_fraction', 0):.1%} of the cells (water, no_target edits)",
              ""]
    lines += ["## Road graph", "",
              f"- {road.n_nodes} nodes, {m['road_length_m'] / 1e3:.1f} km, edges {np.median(road.lengths):.0f} m "
              f"(median) to {road.lengths.max():.0f} m (longest; the UGV sensor reaches {cfg.fleet.ugv_sensor_range:g} m)",
              f"- {stats.get('road_lines', '?')} lines in, {stats.get('road_pieces', '?')} pieces inside the map; "
              f"{stats.get('road_nodes_dropped', 0)} nodes dropped as not joined to the largest part"
              + (f"; {stats['road_nodes_removed']} removed by edits" if stats.get("road_nodes_removed") else ""),
              f"- {int((deg == 1).sum())} dead ends ({int(((deg == 1) & border).sum())} of them at the map's edge, "
              "where a road leaves the map)"]
    if m.get("road_blocked_nodes"):
        lines += [f"- {m['road_blocked_nodes']} nodes blocked: on the robots' map but impassable, found by looking "
                  "(`blocked` edits, and any synthetic ones)"]
    lines += [""]
    folder = Path(m["map_dir"]) if "map_dir" in m else None
    if folder is not None:
        kinds = collections.Counter((f.get("properties") or {}).get("highway", "?")
                                    for f in read_geojson(folder / "roads.geojson"))
        lines += ["OSM lines by `highway` (before clipping): " +
                  ", ".join(f"{k} {v}" for k, v in kinds.most_common()), ""]
    n_rv = int(road.rendezvous.sum())
    finite = gaps[np.isfinite(gaps)]
    rule = (f"from the imagery: no more than {landing['max_obstructed']:.0%} tree crowns or buildings within "
            f"{landing['radius_m']:g} m" + ("" if landing.get("in_towns") else ", not in towns")) \
        if (landing := m.get("map_landing")) else \
        (f"open ground: no tree cover over {cfg.rendezvous_max_canopy:g} or town within {cfg.rendezvous_clearance_m:g} m")
    lines += ["## Rendezvous points", "",
              f"- {n_rv} of the road nodes ({rule})",
              f"- road distance from a node outside towns to the nearest one: median "
              f"{np.median(finite) if len(finite) else float('nan'):.0f} m, longest "
              f"{gaps.max() if len(gaps) else 0:.0f} m; {int((gaps > reach.soft_m).sum())} nodes over "
              f"{reach.soft_m:.0f} m (where the search slows), {int((gaps > reach.hard_m).sum())} over "
              f"{reach.hard_m:.0f} m (half a UAV's flight), {int(np.isinf(gaps).sum())} with none they can reach",
              ""]
    if n_rv == 0:
        warn.append("no rendezvous points: with rendezvous_points_only (the default) the UAVs can never dock; "
                    "add `rendezvous` edits, or set docking.rendezvous_points_only: false")
    elif (gaps > reach.hard_m).any():
        warn.append(f"{int((gaps > reach.hard_m).sum())} road nodes are over {reach.hard_m:.0f} m by road from a "
                    "rendezvous point, half a UAV's flight: the UGV cannot search there and get back before a UAV "
                    "must land, so UAVs run flat or the search stalls; add `rendezvous` edits where the imagery "
                    "shows open ground")
    elif (gaps > reach.soft_m).any():
        warn.append(f"{int((gaps > reach.soft_m).sum())} road nodes are over {reach.soft_m:.0f} m by road from a "
                    "rendezvous point (the UGV's drive while a UAV hovers on its landing slack and reserve): the "
                    "search slows there; add `rendezvous` edits where the imagery shows open ground")
    lines += ["## Prior and target", "",
              f"- prior: {cfg.prior_model}"
              + (f", labels {list(cfg.prior_labels or ())}" if cfg.prior_labels else f", object '{cfg.target_object}'"),
              f"- prior mass within UGV sensor range of a road it can reach: {m['confirmable_prior_mass']:.1%}",
              f"- label cells (the target is drawn from these): "
              f"{int(m['label_mask'].sum()) if m.get('label_mask') is not None else 'n/a'}",
              f"- target (map seed {cfg.seed}): {tuple(round(v) for v in scenario.target_xy)} "
              f"({scenario.target_layer.name})", ""]
    if m["confirmable_prior_mass"] < 0.5:
        warn.append(f"only {m['confirmable_prior_mass']:.0%} of the prior is within UGV reach: much of the search "
                    "is where the UGV cannot confirm a sighting")
    if folder is not None and (folder / "layers.npz").exists():
        with np.load(folder / "layers.npz") as z:
            if "canopy_imagery" in z.files:
                im, osm_c, forest = z["canopy_imagery"], z["canopy_osm"], z["label_forest"]
                veg = z["terrain_base"] != int(Terrain.URBAN)
                lines += ["## Tree cover: imagery and OSM", "",
                          f"- in OSM forest: imagery {im[forest].mean():.2f}, OSM {osm_c[forest].mean():.2f}; "
                          f"elsewhere outside towns: imagery {im[veg & ~forest].mean():.2f}, "
                          f"OSM {osm_c[veg & ~forest].mean():.2f}",
                          f"- in use: {(yaml_canopy_source(folder))}", ""]
    edits = m.get("map_edits", [])
    lines += ["## Edits (edits.geojson)", ""] + ([f"- {e}" for e in edits] or ["- none"]) + [""]
    warn += [e for e in edits if "ignored" in e]
    if stats.get("road_nodes_dropped", 0) > 0.2 * (road.n_nodes + stats.get("road_nodes_dropped", 0)):
        warn.append(f"{stats['road_nodes_dropped']} road nodes are not joined to the largest part (over 20 %): "
                    "check for roads joined only outside the map, or missing junction vertices")
    lines += ["## Warnings", ""] + ([f"- {w}" for w in warn] or ["- none"]) + [""]
    return "\n".join(lines), warn


def yaml_canopy_source(folder: Path) -> str:
    import yaml

    with open(folder / "map.yaml") as f:
        return ((yaml.safe_load(f) or {}).get("imagery") or {}).get("canopy_source", "osm")
