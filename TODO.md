# TODO: bring the code in line with interfaces.md

`interfaces.md` describes the deployment interface: what collaborators supply (occlusion map,
visibility split, look-alike density, calibration), what perception reports online, and what the
controllers consume. The models that turn these into the planners' maps are in `parameters.md`. The code still uses the simulator's own representation (tree cover, street
canyon, a town mask from the terrain map, the class split in `TargetVisibility`) and builds the
derived inputs inside the `sim` package, which deployment code must not import. This file lists
the changes, roughly in order. Each item names where the code is today.

Constraint throughout: the simulator's results must not change. Every refactor below should be
checked against the current code on generated maps. See the equivalence test in §8.

---

## 1. An interface layer between the controller types and inter-module comms

Add a package, e.g. `marsupial_search/interface/`, that sits between the outside world (offline
map tools, perception, localisation, the dock, the radio) and the controller types in
`marsupial_search/core/messages.py`. It depends on `core` only. `core` and `controllers` must not
import it, and it must not import `sim`, `viz` or `realmap`.

- [x] **Input types** (what collaborators supply, matching interfaces.md §1): in
  `marsupial_search/interface/inputs.py`, each validating itself on construction
  (`tests/test_interface.py`), with the default target classes in `TARGET_CLASSES` (checked
  against the simulator by `tests/test_occlusion_equivalence.py`). `DetectorCalibration.recall`
  is derived from the scores, not a field; `clutter_per_m2` is one rate or a per-cell map (§9).
  - `OcclusionMap`: `degree` `(H, W)` float in $[0, 1]$, `occlusion_type` `(H, W)` enum
    `OcclusionType {TREE, BUILDING, OTHER}`. Put the enum in `core/types.py` next to `Layer`.
  - `VisibilitySplit`: per target class and occluder type, `(ground, air, both)` summing to 1.
    Validate the sum on construction.
  - `TargetClassSpec`: name, `air_p`, `ground_p`, the split per occluder type. Today these live in
    `TargetVisibility` / `TARGET_VISIBILITY` in `sim/generator.py:309`.
  - `DetectorCalibration`: `sigma_m`, `SightingScores`, clutter rate (per cell or per occluder
    type: see §9), recall.
  - `SiteInputs`: grid, prior, occlusion map, UGV graph, optional UAV graph, optional look-alike
    density, optional no-fly mask (§4).
- [x] **One builder from inputs to `MissionSetup`**, e.g.
  `build_mission_setup(site, target_class, robots, docking, calibration, ...) -> MissionSetup`.
  It fills defaults for optional inputs (§4), derives `layer_fractions`, `detection` and
  `sightings` (§3), validates shapes and units, and normalises the prior (§6). Both the simulator
  and a deployment should go through it, so the two cannot drift apart.
  Done: `build_mission_setup` in `marsupial_search/interface/setup.py` (tests:
  `tests/test_mission_setup.py`, including that a deployment given the simulator's inputs gets its
  `MissionSetup` bit for bit). The simulator goes through it with four simulator-only keywords:
  `layer_fractions` (its occlusion-free mode has no occlusion map), `allow_range_test`,
  `fill_rendezvous=False` and `omit_empty_sighting_models=False`.
- [ ] **Online adapters** (perception and robot topics to controller types; §5):
  - occlusion report + target detections + footprint → `LocalBeliefUpdate`;
  - road report (local keys, §5) + occlusion report → `TraversabilityUpdate` (global ids,
    including `hidden`);
  - localisation, battery and dock state → `RobotState` and `Event`;
  - `Command` → motion goals, dock requests and radio sends.

  Keep them free of ROS: plain functions on plain types, with a thin ROS node elsewhere calling
  them.
- [ ] **Message schemas for the online reports** (interfaces.md §2.1, `occlusion`): `OcclusionReport` (query:
  position or window, robot pose and viewpoint; per cell `degree`, `occlusion_type`, `valid`),
  plus whatever the target detector and road checker return.
- [x] **Radio payloads.** `MsgpackCodec` in `core/radio.py` is the default (the simulator's too):
  versioned msgpack with extension types for tuples, numpy arrays and scalars, and registered
  dataclasses and enums (`register_payload_type`; `Booking` registers itself). Schemas for
  `"status"`, `"book"` and `"sync"` are in interfaces.md §3.1. Tests: `tests/test_radio_codec.py`,
  including real missions whose every message must decode as pickle's round trip does, types
  included. `PickleCodec` stays for Python-only experiments. New dependency: `msgpack`.
- [x] **Import-boundary test.** `IMPORT_BANS` in `tests/test_core_and_generator.py`: `core` and
  `controllers` cannot import `sim`, `viz`, `realmap`, matplotlib or `interface`; `interface`
  cannot import `sim`, `viz`, `realmap`, matplotlib or `controllers`. Relative imports are resolved.

## 2. Occlusion map and visibility split in the code

- [x] Replace the simulator's `Occlusion` (`sim/visibility.py:47`: `canopy`, `canyon`,
  `ground_veg_occlusion`, `air_p`, `ground_p`) with the new `OcclusionMap`, keeping the ground
  truth in the simulator. Conversion from what the generator and map folders produce today:
  - non-town cells: `TREE`, $o$ = `canopy`;
  - town cells (`terrain == URBAN`): `BUILDING`, $o = 1 - \min(1,\ 1/(2\,\text{canyon}))$.
  Done: `Scenario.occlusion` is an `OcclusionMap`, converted once at the end of
  `assemble_scenario` (`sim.visibility.occlusion_map`). The generator and map folders still draw
  tree cover and canyons (`sim.visibility.Cover`: the unmapped roads under trees and the
  rendezvous clearing work on them); they stay in `meta["tree_cover"]`, `meta["building_canyon"]`.
- [x] Move `ground_veg_occlusion` ($k$) to the sensor: a field on `SensorSpec` (default 0.3 for a
  ground viewpoint). Move `air_p` and `ground_p` to `TargetClassSpec`. Done: the builders read
  them there (`maps.detection_map(spec, occlusion, target)`); `Scenario.target` holds the class.
- [x] Replace `TargetVisibility.urban_roof` / `urban_open` (`sim/generator.py:309`) with the split
  per occluder type. Defaults: `TREE` $(1, 0, 0)$ for every class; `BUILDING` car $(1, 0, 0)$, hiker
  $(0.8, 0.2, 0)$, building $(0, 0, 1)$; `OTHER` $(1, 0, 0)$. Done: the generator uses
  `interface.TARGET_CLASSES`; what is left of `TargetVisibility` is the clutter weights per
  terrain (`CLUTTER_WEIGHTS`, an open decision: §9).
- [x] Implement `OTHER` (no code handles it yet): permanent like `TREE`; from the air, nothing
  beneath it; from the ground, no loss ($v_{\text{ground}} = 1$). Done in the builders (layer
  fractions, detection, roads, rendezvous flags; `tests/test_interface.py`). Nothing produces it
  yet: the generator and map folders draw only trees and buildings.
- [x] Map folders (`sim/map_dir.py`, `layers.npz` holds `canopy` and `canyon`): convert on load, or
  store `degree` and `occlusion_type` directly. Decide how the `canopy` edit (`map_dir.py:52`) maps
  onto the new layers, and whether to add an `occlusion_type` edit. Done: converted on load (as
  the generator's); a `canopy` edit sets the tree degree outside towns, as before. No
  `occlusion_type` edit yet: add it with the first map that has `OTHER` cells or trees in town
  (§9, mixed cells), with `occlusion.npz` (§7).
- [ ] The map builder UI (`realmap/ui/service.py`, its tree-cover layer from `meta["tree_cover"]`):
  keep the tree cover (a tree's degree is its tree cover, and it sets the rendezvous points), and
  with occlusion on, shade town cells by their building degree instead of one flat colour, with a
  colour for `OTHER` cells once a map has any. As the plots (§7).

## 3. Move the builders into `core` (or the interface package)

Done: they are in `marsupial_search/interface/maps.py`, on the `OcclusionMap` and
`DetectorCalibration` of §1, and `sim` calls them through thin wrappers (since §2 they take the
scenario's occlusion map and target class). `sim.visibility.occlusion_map` converts the
simulator's canopy, canyon and town mask (it refuses tree cover in a town cell, which no map has
today: §9, mixed cells), and the target classes are `interface.TARGET_CLASSES` (since §2).

- [x] **Layer fractions:** `maps.layer_fractions` (the generator's inline code without occlusion stays:
  that mode is simulator-only).
- [x] **Detection maps:** `maps.detection_map`, with `air_p`, `ground_p`, $k$ and the recall as
  arguments until §2 moves them onto `TargetClassSpec` and `SensorSpec`.
- [x] **Recall factor:** the `recall` argument of `maps.detection_map`; `sim.false_alarms.air_detection`
  still multiplies it on separately, as before.
- [x] **Road visibility:** `maps.road_detection_map` and `maps.road_observability`.
- [x] **False-sighting model:** `maps.sighting_model`, taking a `DetectorCalibration` and the
  look-alike density map; the simulator passes `FalseAlarms.decoy_density` as the density.
  `SightingBelief` (what the robots assume) maps onto its `scale`, `use_scores` and `cue`.
- [x] Thin wrappers in `sim` (`sim/visibility.py`, `sim/false_alarms.py`).

Checked by `tests/test_occlusion_equivalence.py` against the simulator's formulas from before the
move, frozen in the test. Layer fractions match bit for bit; detection and road visibility differ by
at most 6e-17 in town cells, since the street term now goes through $1 - (1 - s)$. The mission
regression (§8) is identical: all 80 missions match the baseline.

## 4. Defaults for optional inputs

The builder of §1 fills these when the caller leaves them out. Each default should be logged, so
a deployment knows what it is running with.

- [x] **UAV graph** (`graphs[UAV]`): the square grid of `_grid_graph`, `sim/generator.py:1113`,
  spaced by `uav_grid_spacing` ($\sqrt{2}\times$ the smallest UAV sensor range). interfaces.md also
  says the default respects no-fly zones, which the code does not have: add an optional no-fly
  mask to `SiteInputs` and drop grid nodes (and edges) inside it.
  Done: `interface.setup.square_grid_graph` (the generator's `_grid_graph` now calls it) and
  `without_cells` for `SiteInputs.no_fly`.
- [x] **Rendezvous flags** (`graphs[UGV].rendezvous`): today `_rendezvous`,
  `sim/generator.py:1201` (no cell within 25 m with tree cover over 0.1, nor in a town), or
  `landing_open`, `sim/map_dir.py:492` (the 1 m obstruction raster from imagery). Restate the
  generator's rule on the occlusion map: closed where $o >$ `rendezvous_max_occlusion` for `TREE` or
  `OTHER`, or where the occluder is `BUILDING`. Keep the obstruction raster as an optional, finer
  input when imagery exists. Do not carry over `_clear_for_rendezvous`
  (`sim/generator.py:1214`): it edits the map to guarantee points and is simulator-only.
  Done for the occlusion-map rule (`interface.setup.rendezvous_flags`, equal to `_rendezvous` on
  generated maps), applied when the UGV graph has no rendezvous node. Still open: the obstruction
  raster as an optional finer input.
- [x] **Look-alike density** (default 0 per interfaces.md): with a zero density and a zero clutter
  rate, the robot should get no `SightingModel` at all, so its sightings count as certain, which is
  today's behaviour with `false_alarms: false`. With zero density but non-zero clutter, build a
  model with clutter only.
- [x] **Detection for a robot not in `detection`**: `SensorSpec.layer_p()` everywhere (already the
  behaviour in `core`; keep it).
  The builder gives every robot a detection map anyway.
- [x] **Visibility split for an unknown target class**: currently
  `TargetVisibility(0, 0, 1, 1)` with all-`(1, 1, 1)` clutter weights (`sim/generator.py:1265`).
  Pick an explicit default, e.g. ground only under every occluder, and warn.
  Done: `interface.setup.target_class(name)` falls back to `default_target_class` (ground only
  everywhere) with a warning. The generator refuses an unknown class with occlusion, and without
  it gives the scenario no target class (the simulator then uses `default_target_class`).
- [x] **Calibration**: the `SightingScores` defaults and `sigma_m` = 15 m are placeholders. Warn when
  a robot that may sight falsely runs on them.
  Done when no calibrations are given (every robot that may sight falsely gets the placeholders,
  with a warning). Calibrations given explicitly are not checked against the placeholders.

## 5. Online perception

- [ ] `p_detect` from an `OcclusionReport` (interfaces.md §2.1, `occlusion`): the same per-type rules as §3, using
  the reported $\hat o$ and type for cells with a valid report, and the prior occlusion map for
  cells without one or with `valid` false.
- [ ] **`occlusion` is optional** (interfaces.md §2.1). With no report, `p_detect` over the cells
  in view is the prior `MissionSetup.detection[robot_id]` there, the same as every cell `valid`
  false. The footprint then cannot come from the report's window, so the adapter computes it from
  the robot's pose (`RobotState.position`) and `SensorSpec.range_m`, as the simulator does
  (`grid.disk_window`, cells not in view last step; `sim/simulator.py:684-689`). Do it in the
  adapter, so `LocalBeliefUpdate.p_detect` stays required and the controllers are unchanged.
- [ ] **Infer `hidden` in the adapter** (interfaces.md §2.2; the VLM's `hidden` is optional). For
  each node of the known UGV graph within sensor range of the robot's pose: from the air, hidden
  if its cell's `degree` $\hat o$ exceeds `hidden_max_degree` or has `valid` false; with no
  report, the prior occlusion map's $o$ against the same threshold; from the ground, never. Take
  the union with the VLM's `hidden` (it can only add nodes). Add `hidden_max_degree` to the
  config and calibrate it: the $\hat o$ above which the VLM cannot reliably judge a blockage. The
  adapter also re-sends `hidden` per look, so the VLM need not track changes.
- [ ] **Running occlusion map** (interfaces.md §5, "Occlusion reports act per look"). The adapter
  keeps a copy of the prior occlusion map and overwrites a cell's `degree` and `occlusion_type` with each
  valid report. The fallbacks above (no report, `valid` false, `hidden` without a report) then
  read this map instead of the prior, so a look without a report benefits from earlier ones.
  Decide:
  - Per robot, or shared by radio (a new topic, merged by latest time per cell)? Per robot first.
  - Overwrite or average. A building's degree depends on the viewing angle, so one look's
    $\hat o$ is a noisy estimate for the next; a running mean may suit `building`, the latest
    value `tree` and `other`.
  - Which viewpoint may update which type: the ground cannot judge how much street floor a look
    from above sees, so ground reports should not overwrite a `building` degree.
  - Whether the planners' `detection` maps (used to choose where to look) are rebuilt from it,
    or only the per-look `p_detect`. Rebuilding changes plans mid-mission; start with `p_detect`.
  It does not change the layer fractions (how much belief sits under trees); that stays a gap.
  Update interfaces.md §5 when done.
- [ ] **Node ids for new roads** (interfaces.md §2.2). The VLM's road report names known nodes by
  id and new ones by `str` keys local to the report; the adapter turns it into a
  `TraversabilityUpdate` with global ids. Today `new_nodes` ids are expected to continue after
  the prior's `n_nodes`, unique across robots, which only the simulator can guarantee (its true
  graph already holds every unmapped node). Steps:
  - **Query.** Give the VLM the known nodes in range (prior plus `GraphKnowledge` finds) with
    their ids and positions, so it can answer `blocked` / `hidden` per node.
  - **Snap.** A reported new node within `merge_radius_m` of a known node (blocked or not)
    is that node: rewrite its key to the known id. Edges then reuse it. Suggested default: half
    the UGV graph's node spacing. Drop changes already in `GraphKnowledge`.
  - **Assign.** Otherwise give it id $n_{\text{prior}} + kR + r$: robot index $r$ of $R$
    (from `MissionSetup.robots`, in a fixed order), its $k$-th new node. No two robots collide,
    with no coordination. `TraversabilityGraph.with_changes` (`core/graph.py:100`) indexes dense
    arrays by id and makes skipped ids blocked placeholders, so the gaps (at most $R - 1$ per
    node) stay cheap; check that nothing counts placeholders as real nodes (node counts,
    coverage, frontier rewards).
  - **Merge duplicates.** Two robots may find the same road before they sync. When finds arrive
    by radio (`GraphKnowledge.add`, `core/graph.py:275`), a new node within `merge_radius_m` of a
    different known new node is an alias: keep the lower id, rewrite edges, `blocked`,
    `rendezvous` and `hidden` to it, and keep the alias table so later messages naming the other
    id still resolve. All robots must reach the same choice (lowest id wins), whatever order
    messages arrive in. Until merged, a duplicate is a short parallel road: mostly harmless, but
    it adds a frontier reward.
  - `GraphKnowledge.add` today keeps the first position per id (`setdefault`), so a collision
    silently drops one robot's node; after this change a collision is a bug, so assert on it.
- [ ] The simulator should produce its per-look `p_detect` and `hidden` through the same functions
  (from ground truth), so sim and deployment share one code path.
- [ ] Newly found roads: decide what occlusion a node missing from the prior map gets before a
  report arrives (today the generator's ground truth).

## 6. `MissionSetup` and other type changes

- [x] **`MissionSetup.terrain`** (`core/messages.py:239`): no controller reads it. Remove it, or
  make it optional, and keep the terrain map in `Scenario` for plots and statistics.
  Done: optional, last, `None` from the builder; the simulator still sets it (tests and plots read
  it).
- [x] **Prior normalisation**: the builder should check `prior` is non-negative with a positive sum,
  and normalise it. Today only the generator does (`_map_prior`, `sim/generator.py:733`).
  Done in the builder (`SiteInputs` checks the values; a prior already summing to 1 within 1e-9 is
  kept as given, so the simulator's is unchanged).
- [x] **`confirm_test`**: parameters.md (*Mission settings*) specifies `"sighting"` for deployment. Keep `"range"` for
  the simulator, but have the deployment builder refuse it.
  Done: `build_mission_setup` refuses `"range"` unless `allow_range_test`.
- [x] **`SightingModel`**: unchanged, but document that its maps are derived (`decoys` from the
  density, `false_alarms` = clutter + decoys). Done in its docstring.
- [ ] Consider a `MissionSetup.target_class` field, so controllers and logs know which split and
  factors were used.
- [ ] **Merge certain detections into `sightings`** (interfaces.md §2.1). `LocalBeliefUpdate` today
  has `detected` + `detection_xy` (certain, sent every step in view, robots without a
  `SightingModel`) apart from `sightings` + `scores` (`core/messages.py:296`). Replace them with one
  list of `(x, y, score, detected)`, each object reported once. Changes:
  - `BeliefMap.apply` (`core/belief.py:158`): a `detected` sighting is the $F = 0$ limit of the
    sighting update. Mass collapses onto the cells near $z$ as $p\,g\,m$ (with $g$ from `sigma_m`),
    zero elsewhere, instead of leaving the mass alone and recording `detection_xy`. Accept it from
    robots without a `SightingModel`, which today skip the sighting path. Keep `detection_xy` (or
    an equivalent) for the radio status and sync (`belief.py:349`, `controllers/dock_booking.py:199`).
  - The hard lead (`controllers/common.py:74`) and the sortie mask
    (`controllers/sortie_planner.py:135`) read `detection_xy`; keep them working off the
    certain sighting. Decide what happens if a later look with $p = 1$ empties the collapsed cells.
  - Simulator (`sim/simulator.py:700-731`): emit one certain sighting per object instead of
    `detected` every step, with position error. Mission results may shift slightly (the
    detection now has position error); compare before and after.

## 7. Simulator and generator

- [x] Generator: produce the occlusion map in the new form (or convert at the end of
  `_occlusion`, `sim/generator.py:1177`), and the look-alike density map from
  `decoys_per_km2` × terrain weights (`_false_alarms`, `sim/generator.py:1260`), then place decoys
  from that map. Done: the occlusion map at the end of `assemble_scenario` (§2); the density was
  already a map (`FalseAlarms.decoy_density`), the decoys placed from it.
- [x] `Simulator` (`sim/simulator.py:264-311`, where `detection` and `sightings` are built): call the
  interface builder instead of `detection_map`, `air_detection` and `sighting_model` directly.
  Done: `Simulator.__init__` calls `build_mission_setup`; `sim.simulator.robot_sensing` (the truth
  the simulator draws from) calls `interface.setup.robot_sensing`.
- [ ] Map folders: optional `lookalikes/<class>.npy` (per m²) and `occlusion.npz`; fall back to the
  current layers when absent.
- [ ] Plots (`viz/plot.py`, `draw_cover`): keep the tree-cover panel (outside towns it is the
  trees' occlusion degree, its dotted contour is the rendezvous limit, and with occlusion off it
  still explains the rendezvous points). With occlusion on, shade town cells by their building
  degree (the share of street floor a look from above misses, 0 to about 0.75 at the generator's
  canyons) instead of the flat town colour, and give `OTHER` cells a colour of their own once a
  map has any.

## 8. Tests

- [x] **Equivalence test** for the new builders against today's code:
  `tests/test_occlusion_equivalence.py`. On generated small maps with `occlusion: true` (seeds 0,
  3, 7; `car`, `hiker`, `building`; also with uav0 at street level and road-map mismatch), it
  converts canopy, canyon and the town mask to (`degree`, `occlusion_type`), applies the rules of
  parameters.md, and compares with `Scenario.layer_fractions`, every robot's detection map
  (`robot_sensing`) and `visibility.road_detection_map`. All match to 1e-12. The rules are
  written out in the test (`_ref_*`); when §3 moves the builders, call them there instead.
- [x] Same with `false_alarms: true` (with and without uav0 as confirmer), covering the recall
  factor and `sighting_model` with `decoy_density` as the look-alike density.
- [ ] Mission-level regression: after each refactor, run `scripts/compare.py` with
  `configs/small_hiker_occluded.yaml` and `configs/small_car_false_alarms.yaml` (their 10 maps, 2
  targets, both teams: 40 missions each, under a minute)
  with `--out outputs/regression_after/<config>`, then
  `python scripts/regression_diff.py outputs/regression_baseline outputs/regression_after`; it
  must report `identical`. The baseline is in `outputs/regression_baseline/` (git-ignored: local
  only). Two runs of it on the same code matched exactly (missions are deterministic apart from
  wall-clock columns, which the diff skips). Recorded with the msgpack radio codec; the pickle-codec
  one (commit c9e6faa) is kept in `outputs/regression_baseline_pickle/`: the two match except
  for the radio byte columns (`--ignore 'radio_*bytes*'`), msgpack being 15 % smaller.
- [x] Defaults: a `SiteInputs` with every optional input missing builds a valid `MissionSetup`
  (`tests/test_mission_setup.py`).
- [x] Validation: a split not summing to 1, a `degree` outside $[0, 1]$, an unknown occluder
  value or a negative prior are rejected (`tests/test_interface.py`).
- [ ] Online adapters: an `OcclusionReport` with `valid` false gives the prior-map `p_detect` there
  and marks road nodes `hidden`; a node over `hidden_max_degree` is hidden; a VLM `hidden` node
  stays hidden whatever the occlusion; no report and no VLM list still gives hidden nodes from the
  prior map.
- [ ] Road reports: two robots reporting the same new road before syncing end with one set of
  nodes after the radio exchange, whatever the message order; ids never collide; a re-reported
  road adds nothing; a node within `merge_radius_m` of a prior node snaps to it.

## 9. Open decisions

- **Clutter rate** is a per-terrain-class weight today (`TargetVisibility.clutter`, by road /
  vegetation / urban). With terrain gone from the interface, either take it as a per-cell map in
  `DetectorCalibration`, or key it by occluder type.
- **Mixed cells** (street trees in town) have one occluder type. Fine for now (the code never
  mixes), but real maps with imagery may want a rule for picking the dominant type.
- **`OTHER`**: confirm the placeholder behaviour (opaque from above, no loss from below) with the
  people who will supply it.
- **Online correction of the layer fractions** (interfaces.md §5) is out of scope: online occlusion
  reports change only `p_detect` and `hidden`.
- **Removing a prior-map rendezvous flag online** (an obstructed landing spot): would need a way
  to clear flags in `TraversabilityUpdate`. Not in scope unless needed.
- **Road reports as polylines**: the VLM could report a new road as a polyline, and the adapter
  place nodes along it at the graph's spacing (at most one UGV sensor range apart, interfaces.md
  §1.1), including predicted ones beyond view. Less for the VLM to get right; decide once the
  node-key form is working.
- **Merge radius vs real junctions**: two genuinely distinct nodes closer than `merge_radius_m`
  (a fork right after a junction) would be merged. Fine at half the node spacing; revisit if
  roads are dense.
- **No-fly zones** for the UAV graph: also affect `GoToPoint` targets and the UAV planners, not
  just the default grid. Scope separately.
