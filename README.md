# MarsupialSearch

Development environment for a marsupial multi-robot team concept, consisting of one ground vehicle (UGV: road-bound, long endurance) and two aerial vehicles (UAVs: free motion, short endurance).

The team searches a large area for a stationary target, starting from a prior belief map. One UAV starts docked on the UGV and another starts hovering over it. The dock takes one UAV at a time, and UAVs must plan their battery swaps while the team explores the environment.

Each robot runs its own controller (a *policy*), so the two UAVs can run the same policy or
different ones. A centralised oracle that plans for the whole team is the reference they are
measured against.

![joint_planner on the small map: a UAV sights the car, then the UGV drives over and confirms it](docs/media/small_car_joint_planner.gif)

*`joint_planner` on the `small` map (1.5 km × 1.5 km) searching for a car, at 30× real time. The heatmap is the target probability not yet searched.
Reproduce with `python scripts/run_mission.py --config configs/small_car.yaml --teams joint_planner`.*

## Contents

- [Quick start](#quick-start)
- [Layout](#layout)
- [1. Problem and simulator](#1-problem-and-simulator)
  - [1.1 Team and mission](#11-team-and-mission)
  - [1.2 Simulator model](#12-simulator-model)
  - [1.3 Visibility layers](#13-visibility-layers-urban-needs-both-robot-types)
  - [1.4 Radio channel](#14-radio-channel)
  - [1.5 Environments](#15-environments)
  - [1.6 Road-map mismatch](#16-road-map-mismatch)
  - [1.7 Real maps](#17-real-maps)
- [2. Controllers](#2-controllers) (algorithm details in [controllers.md](controllers.md))
  - [2.1 Controller interface](#21-controller-interface-the-deployment-boundary)
  - [2.2 Radio messages](#22-radio-messages)
  - [2.3 Teams](#23-teams)
  - [2.4 Available controllers](#24-available-controllers)
- [3. Benchmarking](#3-benchmarking)
  - [3.1 Running one mission](#31-running-one-mission)
  - [3.2 Experiment files (YAML)](#32-experiment-files-yaml)
  - [3.3 Comparing teams](#33-comparing-teams)
  - [3.4 Results](#34-results)
  - [3.5 Compute and messages](#35-compute-and-messages)

## Quick start

```bash
conda env create -f environment.yml   # creates env "marsupial-search" and installs marsupial_search in editable mode
conda activate marsupial-search
pytest

python scripts/run_mission.py --scenario small --teams joint_planner         # one mission: plots + MP4 in outputs/
python scripts/compare.py --scenario small --maps 0 1 2  # the greedy-tour team vs the default team (the scouts)
```

## Layout

```
marsupial_search/
  core/          portable: messages, graph, grid, belief map, controller interface
  controllers/   portable: policies and the oracle (depend only on marsupial_search.core + numpy/scipy)
  sim/           research only: scenario generator, simulator (with what occlusion lets each sensor see, and what a
                 high UAV mistakes for the target), evaluation, real map folders (map_dir.py, geo.py)
  realmap/       research only: build a real map folder from OpenStreetMap, and check it; ui/: the map builder
  viz/           research only: matplotlib plots / MP4 (ffmpeg)
configs/         YAML experiment files (example.yaml documents the format; small_car_mismatch.yaml: a wrong road map;
                 small_car_ctp.yaml: the UGV planning round blockages not yet seen; small_car_cutoff.yaml: blockages
                 that cut off parts of the network; small_car_scout.yaml: a near and a far scout;
                 small_car_verify.yaml: the near scout verifying sightings the UGV cannot reach;
                 small_hiker_occluded.yaml: tree cover and street canyons hiding the target and the roads;
                 small_car_false_alarms.yaml: decoys and clutter a high UAV mistakes for the target;
                 real_example.yaml: a real map)
maps/            real map folders (scripts/build_real_map.py, or the map builder)
scripts/
  run_mission.py one mission + plots + MP4
  compare.py     teams x map seeds x target seeds -> CSV + summary + plot
  build_real_map.py  a real map folder from OpenStreetMap (+ imagery) and its check (report.md, preview.png)
  map_models.py  local vision models on a map: rendezvous suggestions, a patch prior, labels, a benchmark
  map_builder.py a web UI: pick an area on satellite imagery, build its map folder, edit it
tests/
controllers.md   how each controller works, and how to add one
```

`tests/test_core_and_generator.py` enforces that `marsupial_search.core` and
`marsupial_search.controllers` never import `marsupial_search.sim`, `marsupial_search.viz` or matplotlib.

## 1. Problem and simulator

### 1.1 Team and mission

The fleet is fixed (`FleetConfig` in `marsupial_search/sim/generator.py`); the simulator rejects
any scenario without exactly one UGV.

| | UGV (`ugv0`) | UAVs (`uav0`, `uav1`) |
|---|---|---|
| start | a random non-urban road node | `uav0` docked on the UGV; `uav1` hovering over it |
| motion | road graph only, 5 m/s; road nodes at most 55 m apart (the sensor range) | free, 10 m/s, between nodes of an 85 m UAV grid (√2 × the sensor range: the widest square grid whose footprints leave no gaps) or to any point |
| sensor | 55 m disk; ground and shared layers | 60 m disk; aerial and shared layers (per UAV: `fleet.uav_sensor_ranges`, e.g. `{uav0: 20, uav1: 50}` for a low and a high UAV; the UAV grid then follows the smaller), and street level with probability `fleet.uav_ground_p_detect` per pass (default 0; per UAV: `fleet.uav_ground_p_detects`). A UAV with the `ground` viewpoint (`fleet.uav_viewpoints`, e.g. `{uav0: ground}`) flies at street level with a front-facing camera instead: it sees the ground and shared layers, as the UGV does (§1.3) |
| energy | 250 000 units; 2.0 /s + 1.0 /m | 2000 units; 1.0 /s (hovering included) + 0.04 /m, so 1.4 /s at full speed |
| endurance | about 10 h of driving (`small` base: 34 000 units, about 80 min) | about 24 min flying (14 km), 33 min hovering |

**The dock** (`DockingSpec`) takes one UAV at a time:

| field | default | meaning |
|---|---|---|
| `dock_duration_s` | 30 s | landing; the UGV must stand still |
| `undock_duration_s` | 15 s | take-off; the UGV must stand still |
| `swap_duration_s` | 60 s | battery swap after landing; the UAV can't take off before it is done |
| `swap_while_moving` | true | false: the swap only progresses while the UGV stands still |
| `dock_tolerance_m` | 3 m | how close the UAV must be to start landing |
| `rendezvous_points_only` | true | UAVs land and take off only at rendezvous points (§1.6); false: anywhere on the road |

Spare batteries are unlimited and cost the UGV nothing. A stay on the dock (landing + swap +
take-off) is about 3 min, during which the other UAV cannot land.

**The mission** ends when the hidden, stationary target is within sensor range of the UGV
(`TARGET_FOUND`). UAVs only report it (`TARGET_SIGHTED`), so a sighting needs the UGV to drive over
and confirm it, unless a UAV's own sighting ends the mission (`sim.confirm_by`, e.g. `[uav0]`: the
near scout, flying low to verify a sighting). Sensors are perfect by default (`p_detect = 1`). A
mission also ends when the UGV is depleted, or at the 6 h limit.

The target is drawn within UGV sensor range of the roads the UGV can reach on the map. With
`scenario.target_ugv_confirmable: false` it may lie anywhere the target distribution allows, e.g.
in a part of the road network blockages cut off: only a UAV in `confirm_by` can then end the
mission there (`ugv_timed_route` sends the near scout to verify such a sighting; see
[controllers.md](controllers.md#ugv_timed_route) and `configs/small_car_verify.yaml`).

### 1.2 Simulator model

| Aspect | Model |
|---|---|
| Time | fixed step `dt` (default 1 s) |
| UGV motion | along road-graph edges only. A path must start at the current node, a neighbouring node, or an endpoint of the edge being driven. Vegetation has no roads. With a [road-map mismatch](#16-road-map-mismatch), it drives the true roads and stops before a blocked node. |
| UAV motion | free: straight lines between UAV-grid nodes or to any point |
| Energy | `idle_power·dt + energy_per_m·distance`, drawn whenever the robot is not docked (UAV hover included). A robot at 0 energy is `DEPLETED` for good. Optional noise on the energy estimate. |
| Docking | UAV within `dock_tolerance_m` of the UGV, which has not moved this step and has its dock free. Landing takes `dock_duration_s`; the dock **aborts** if the UGV moves during it. One UAV at a time. |
| Docked | UAV rides with the UGV and draws no power. Its battery is swapped for a full one in `swap_duration_s`, while the UGV drives or (with `swap_while_moving: false`) only while it stands still. A docked UAV's `mode_time_remaining` is what is left of its swap. |
| Undocking | take-off takes `undock_duration_s`; it **aborts** if the UGV moves during it, and is rejected while the swap is in progress |
| Sensing | disk footprint per robot, sent to the controller each step as a `LocalBeliefUpdate`: a window of per-layer detection probabilities. Each pass over a cell is one look: a layer seen with probability `p < 1` gets its look when the cell enters the footprint, not again while it stays in view, and the target is rolled for once per pass (hovering over it does not help). The probability is per layer and cell: the sensor's own, times what occlusion lets it see from its viewpoint (§1.3). Road-map mismatches in range come as a `TraversabilityUpdate`, each seen once per pass with the chance occlusion leaves it (1 without occlusion). A UAV flying high may also sight things that are not the target, and sights all of them off by a position error (§1.3, *False sightings*). |
| Termination | `TARGET_FOUND` when the target is inside the sensor range of a robot whose type is in `SimConfig.terminate_on` (default: UGV only; perfect, distance-only test; with `confirm_test: sighting`, when it sights it instead, so occlusion applies to it too), or when a robot in `SimConfig.confirm_by` (by id, e.g. the near scout `uav0`) sights it (with its layer's `p_detect`, as any sighting). Other robots report `TARGET_SIGHTED`. The controllers are told who ends the mission (`MissionSetup.confirmers`). Other outcomes: `ugv_depleted` (`stop_when_ugv_depleted`, on by default), `all_depleted`, `controller_done`, `timeout`. |

### 1.3 Visibility layers ("urban needs both robot types")

Each cell's probability mass is split across visibility layers (`marsupial_search.core.types.Layer`):

* road / vegetation: 100 % `SHARED` (seen by either type)
* urban: `urban_aerial_fraction` (default 50 %) `AERIAL` (rooftops, courtyards, seen only
  by UAVs) and the rest `GROUND` (street level, seen by the UGV, and by UAVs only with
  `fleet.uav_ground_p_detect` > 0)

A UAV pass therefore halves an urban cell's mass, and the cell only reaches zero
once the UGV has also passed within range. The belief update is Bayesian:
`mass *= 1 - p_detect` over the footprint, per layer (`SensorSpec.layer_p()`). With
`uav_ground_p_detect: 0.3`, a UAV pass leaves 35 % of an urban cell's mass (its street-level
half × 0.7) instead of 50 %.

**Occlusion** (`scenario.occlusion: true`; `marsupial_search/sim/visibility.py`). What hides
the target and the roads is the simulator's ground truth, never shown to the robots: tree cover per cell
(`canopy`: smooth noise over vegetation, `canopy_mean` 0.4; `road_canopy` 50 % of the trees
round a road over it) and, in each town, the building height over street width (`canyon`,
drawn from `urban_canyon`, 0.5 to 2). The scenario holds them as the deployment's occlusion map
(`Scenario.occlusion`: trees with degree = canopy, buildings with degree = the share of street floor
a look from above misses; interfaces.md §1.1). The layers then hold what hides the target for good,
by target class (`Scenario.target`, from `TARGET_CLASSES` in `marsupial_search/interface/inputs.py`):

| | outside towns | in a town |
|---|---|---|
| `SHARED` | the open: 1 − canopy | in the open (`building`: all) |
| `AERIAL` | – | on a roof (`hiker`: 20 %) |
| `GROUND` | under the trees: canopy | at street level (the rest) |

What varies from look to look is the detection probability, per viewpoint:

| viewpoint | who | per look |
|---|---|---|
| `air` | a UAV (default) | roofs and the open; street level only near overhead, `min(1, 1 / (2·canyon))` (the share of a 45° camera's footprint from which the street floor clears the buildings either side, the same at any altitude); never under the trees; times the class's `air_p` (`hiker`: 0.8) |
| `ground` | the UGV, and a UAV with `uav_viewpoints: {uav0: ground}` (street level, front-facing camera) | street level and under the trees, but through them only `1 − ground_veg_occlusion · canopy` (0.3 · canopy hidden); never a roof; times `ground_p` |

Each is times the sensor's own probability (with occlusion, `uav_ground_p_detect` defaults to 1:
the canyon sets the chance). A road node's blockage (or a road missing from the map) is seen
from the air with probability `1 − canopy` (times the street term in town), once per pass,
and always from the ground; roads under trees are also more often missing from the map.

The robots get what this means for their sensors, not the occlusion itself:

* the layer fractions in the prior (how much of a cell's mass hides under trees, on roofs, at
  street level), as before;
* `MissionSetup.detection`: per robot, layer and cell, the chance a look by its sensor detects
  the target, which the planners weigh belief by (the belief updates after a look already carry
  the simulator's probabilities);
* `TraversabilityUpdate.hidden`: the prior-map road nodes in a robot's range now that its look
  cannot make out. A robot passes them on in its `"status"`, and the UGV, which counts the road
  nodes in a robot's range as seen open unless it reports a blockage, leaves those out: they
  stay as unknown as before (`ctp.BlockageModel`).

With
the default `confirm_test: range` the UGV still finds the target by range alone; use
`confirm_test: sighting` so its looks are occluded too (a missed pass is then tried again,
`ugv_timed_route`'s `pursue_passes`). A confirmable target (`target_ugv_confirmable`) is then
also in a layer the UGV can detect. With `occlusion: false` (the default) every look detects
with the sensor's own probability, and missions are as before. `configs/small_hiker_occluded.yaml`
runs it.

**False sightings** (`scenario.false_alarms: true`; `marsupial_search/sim/false_alarms.py`). A UAV
flying high (the `air` viewpoint) mistakes things for the target: transient clutter (a shadow, a
glint: `clutter_per_km2` per look, drawn afresh on every pass over a cell) and decoys (a parked car
like the one sought, a rock like a hiker: `decoys_per_km2`, placed at random, so the next pass may
well sight one again). Both are weighted per terrain by the target class
(`CLUTTER_WEIGHTS` in the generator: for a car, twice as many in town, a tenth in vegetation). Every air
sighting, true or not, is off by Gaussian error `sighting_sigma_m` (15 m) per axis. Ground looks
(the UGV, a UAV at street level) and the robots whose sighting ends the mission (`confirm_by`)
never sight wrongly: they are the check. False sightings never end the mission, and they come
from their own random streams, so a target-free run makes the same ones (§3.3).

**Scores** (`core.SightingScores`). Every air sighting comes with its detector score `s`: how well
it matches the target. An object in view scores `s = μ + ε` on each look (`ε ~ N(0, score_noise²)`,
afresh) and is sighted when `s > score_threshold`. `μ` is its likeness to the target:

| object | mean score `μ` | default |
|---|---|---|
| target | `target_score` | 1.28: in view, sighted 9 times in 10 from the air |
| each decoy | drawn once from `N(decoy_score, decoy_score_spread²)`: that car's likeness, the same every pass | 0.5 ± 0.5: on average sighted 0.75 times as often as the target; a few nearly as often |
| each clutter sighting | afresh from `N(clutter_score, clutter_score_spread²)` | −1 ± 0.5 |

So nothing is certain from the air (the target's recall caps an air look's detection), each decoy
is sighted with its own chance, and a sighting's score tells a little of what it is. A decoy that
scores as the target does cannot be told from it from the air.

The robots get, per robot that may sight wrongly, a `SightingModel` (`MissionSetup.sightings`): the
position error, the score distributions, and per cell the false sightings to expect per look (the
clutter, plus the decoy density times the chance a look sights one; not where the decoys are, nor
their likenesses), and the decoys' share of them. Such a robot's sightings come in
`LocalBeliefUpdate.sightings`, each once, with its score (`LocalBeliefUpdate.scores`) and the
update's looks. The belief weighs each by its likelihood ratio, per cell `c` of the look:

| looks at `c` | multiplies the cell's mass by |
|---|---|
| sights nothing | `1 − p(c)`, as before |
| sights `z` scoring `s` | `(1 − p(c)) + p(c) · g(z; c) · h_T(s) / F(z, s)`: `g` the position error's density round `c`, `h_T` the target's score density, `F` a false sighting's density there with that score (clutter's rate and score density, plus decoys', over their likenesses) |
| sights `z` within `3σ + one cell` of an earlier sighting `a` (a repeat) | as a sighting, with `F` plus the anchor's decoy sighted again (per likeness: the chance it is in view times its score's density, at `g₂(z − a)`, twice the variance) |
| sights nothing near an earlier sighting `a` it could have sighted (a miss) | `1 − p(c)`, and `a`'s own ratio is divided by the chance a decoy at `a` was missed too (in view with `p̄(a)`, the look's chance averaged round `a`, times its chance to clear the threshold) |

Were an anchor not the target, the belief keeps the chance it was clutter or a decoy of each
likeness (`BeliefMap.spots`, on 25 points). Clutter does not come back but a decoy does, so a
repeat counts against clutter; its score says which likeness a decoy would need. A target sighted
again where false sightings are mostly clutter soon becomes likely; where they are mostly decoys,
repeats that score as the target does raise it, and ones that score as a decoy does hardly. A miss
lowers it less where a decoy is likely, as a decoy would have been missed too, and makes decoys,
the target-like ones above all, less likely. A pass comes in slivers (each step's update holds
the cells newly in view), so `p̄` is averaged over where the decoy may be: the slivers add up to one
miss. Only looks after the first sighting count as misses. Without scores (`use_scores: false`)
and with decoys all alike, this is the chance `π` of a decoy and a repeat weighs with
`λ + π · decoy_p · p(a) · g₂(z − a)`, `decoy_p` a decoy's recall over the target's.

A sighting thus raises the belief near it as far as the false sightings it could be allow: where
they are rare, one sighting makes the target likely there; in a town full of parked cars, much
less. A later pass that misses it lowers it again; only a pass that misses it (or a ground look)
clears it. Beliefs fuse as before: the looks by element-wise minimum and the sightings by union
(`BeliefMap.fuse`). The controllers pursue a sighting (the *lead*, `controllers.common.Lead`) once the
belief puts the target within the gate of it with chance `lead_pursue_p` (0.5), until it falls
below `lead_drop_p` (0.1), or until the controller has no try left at it (its passes and verify
flights all made). A look that may miss can leave the chance above `lead_drop_p` for good, and a
lead held with nothing left to do would block the next one, so a spent lead is let go
(`Lead.spend`, `"spent"` in `MissionResult.leads`) and taken up again only on a new sighting near
it. In between, the search gets to it as the belief says. The run summary
counts `sightings_target`, `sightings_decoy`, `sightings_clutter` (and `false_sightings`, the
last two; each sighting and its score are in `MissionResult.sightings` and `sighting_scores`), `leads`, `false_leads` (pursued with no target there), `false_lead_s` (for how long) and
`false_verify_flights`. With `false_alarms: false` (the default), sightings are certain and
missions are as before. `configs/small_car_false_alarms.yaml` runs it. The video draws each false
sighting (repeats near it are one, `MissionResult.false_spots`) as a yellow diamond once sighted,
greyed once ruled out: the looks since would have sighted the target near it 4 times in 5 (the
belief near it down to a fifth).

By default the robots know the false sightings' rates and scores (their `SightingModel` is the
truth's). `SimConfig.sighting_belief` makes them assume others: `false_alarm_scale` times the true
false sightings; ignore the scores (`use_scores: false`); or, with `mode: cue`, weigh no sighting
at all. A cue is only a
place to check from close up: the controllers pursue each in turn (`BeliefMap.lead_chance`: the
share of the target's chance round it, prior times the position error's Gaussian, that the looks
of robots that never sight wrongly have not yet ruled out, counting only the layers and cells
those robots can detect the target in, `SightingModel.checkable`: a roof the ground never sees
would hold it up for good) and drop it once that share is below `lead_drop_p`. A cue needs no
rates, at the cost of checking every false sighting.

### 1.4 Radio channel

Robots running their own policies share information only by radio (`SimConfig.radio`,
`marsupial_search/sim/radio.py`). The controller-side API is in [Radio messages](#22-radio-messages).

| `RadioConfig` field | default | meaning |
|---|---|---|
| `range_m` | 2 km for both types | a link needs `distance ≤ min(range[sender], range[receiver])` at send time |
| `latency_s` | 0 | extra delay. Messages always arrive in the next observation at the earliest. |
| `drop_prob` | 0 | independent loss per message and recipient |
| `max_bytes_per_s` | none | per-sender budget; anything over it in a step is dropped |
| `max_payload_bytes` | none | larger payloads are rejected with a `COMMAND_REJECTED` event |
| `simulate_channel` | true | false gives an ideal channel: range, loss, latency, bandwidth and payload limits are ignored, and every message arrives in the next observation |
| `enabled` | true | false turns the radio off entirely (`Transmit` is ignored) |

Depleted robots can't send or receive, even on an ideal channel. Docked UAVs can. There is no acknowledgement
and no multi-hop routing: algorithms that need reliability or relaying re-send messages
themselves. `marsupial_search/core/relay.py` is a simple store-and-forward relay (each robot's
latest state, versioned by its send time, with a vector clock in every broadcast so a robot only
passes on what a neighbour lacks); the dock-booking policies always use it. Per-robot counters (`radio_sent`, `radio_received`, `radio_dropped_range`, `radio_dropped_offline`, …)
appear in `robot_stats` and in the run summary. Centralised controllers ignore the radio.

### 1.5 Environments

Environments are generated procedurally by `generate_scenario(ScenarioConfig)` in
`marsupial_search/sim/generator.py`. They are not stored on disk: a map is fully determined by
`ScenarioConfig.seed`, and the target by `target_seed` (or `sample_target`).

A scenario starts from a named **base** (`marsupial_search/sim/scenario_bases.py`; `scenario.base`
in YAML, `--scenario` on both scripts), and any `ScenarioConfig` field can be overridden on top of
it: the map size, towns, road density, prior, fleet or dock. Both bases use the same fleet, and
the same simulator settings (`SimConfig()`).

| `scenario.base` | map | sets (besides the size) |
|---|---|---|
| `large` (default) | 5 km × 5 km, 3 towns | the `ScenarioConfig` defaults |
| `small` | 1.5 km × 1.5 km, 1 town | a smaller town; 15 rural road nodes at least 200 m apart (denser for its size than `large`'s 70); finer roadless regions; a 34 000-unit UGV battery; smaller modes for the optional Gaussian-mixture prior |

A run ends when the UGV finds the target or is depleted (6 h limit). The `small` UGV battery is
sized for about 80 min of driving, so a `small` run either finds the target in time or ends with
`ugv_depleted`.

```yaml
scenario:
  base: small
  n_urban: 2           # two towns on the small map
  n_rural_nodes: 30    # and denser rural roads
```

**Generator.** Terrain has three classes: **road**, **urban** and **vegetation**. Vegetation is
all remaining ground, and the UGV cannot drive on it. The `large` map has 25 m cells, 3 towns
(rotated street grids, 100 m blocks), highways joining the towns, and rural roads (a
relative-neighbourhood graph). Rural roads stay out of smoothed "roadless" regions
(`roadless_fraction`, 30 % of the map) that only highways cross. These leave large stretches of
vegetation that the UGV can't get close to. Rural roads that no highway or street reaches are
dropped (only the largest connected road network is kept), so with fewer than two towns, and so
no highways, the roads often cover only part of the map.

With `road_layout: backbone` (default `towns`), the highways come first: `backbone_hubs` (8) hubs
at least `backbone_min_spacing_m` (1200 m) apart, joined by a minimum spanning tree, plus each
Delaunay edge not in it (up to 1.5 times the tree's longest link) with chance
`backbone_loop_prob` (0.3), and `backbone_exits` (3) roads from the map edge to the nearest hub.
Towns then sit on hubs (where one has room; otherwise anywhere, joined to the backbone), and
rural roads join the backbone. On the large map without towns, the backbone puts 90 % of the map
within 500 m of a road, against 66 % without it (the emptiest quadrant: 87 % against 53 %; map
seeds 0–9). The backbone has its own random stream.

#### Prior: lightweight LMPath proxy

[LMPath](https://arxiv.org/abs/2605.13782) builds its prior in three steps. A
language model picks the context labels the target object is found in (a car: road,
parking lot). A segmentation model masks those labels in satellite imagery. The masks
are then summed and normalised: `H = Σ_l M_l / ∬ Σ_l M_l`. The default `prior_model="semantic"`
keeps that structure but replaces the expensive steps:

| LMPath | here (`ScenarioConfig`) |
|---|---|
| language model picks labels | lookup `SEMANTIC_LABELS[target_object]`: `car` → road, urban (default); `building` → urban; `hiker` → road cells next to vegetation, or vegetation within UGV sensor range of the nearest road node. Override with `prior_labels` (names in `generator.LABELS`). |
| SAM segmentation of satellite tiles | the terrain map, with spatially correlated mislabelling (`prior_segmentation_error`, default 10 % of label area, half missed, half spurious, in blobs of `prior_error_blob_m`) |
| sliding-window mask averaging | Gaussian blur of `prior_mask_blur_m` (25 m) |
| sum of masks, normalised | the same, plus a uniform floor `prior_background_weight` (2 %; LMPath has none). The floor lets the Bayesian belief recover where a label was missed. |

It costs a few array operations per map (well under 0.1 s for the `large` map).

**The hidden target is placed uniformly on the *true* label cells** (as LMPath places
its cars), restricted to cells the UGV can get within sensor range of. Under UGV-only
termination, any other target could never be found. The prior is therefore informative
but imperfect: a target can sit in a missed label, and spurious labels attract wasted effort.
`resample_target(scenario, rng)` draws new targets the same way. The old Gaussian-mixture
prior is still available with `prior_model="gaussian_mixture"`.

### 1.6 Road-map mismatch

The road map the robots are given (`MissionSetup.graphs[UGV]`, the *prior* map) can differ
from the true roads (`Scenario.road_mismatch`, a `MapMismatch`), in two ways:

| `ScenarioConfig` field | default | the true roads |
|---|---|---|
| `road_unmapped_fraction` | 0 | about this share of road nodes is missing from the map: whole stretches of road between junctions, or out to a dead end |
| `road_blocked_fraction` | 0 | this share of mapped road nodes cannot be traversed |
| `road_cutoff_fraction` | 0 | blocked nodes may cut off up to this share of the road nodes from the rest (a bridge out, a closed valley) |
| `road_unmapped_mode` | `spread` | how the map stays connected: `spread` leaves off random stretches the map can do without (up to about 45 % of the nodes); `grow` maps one network grown from a junction (any share) |
| `target_confirmable_roads` | `mapped` | `all`: the target is placed within UGV sensor range of any road the UGV can reach on the true network, mapped or not |

Both are off by default, and the [results](#34-results) are without them;
`configs/small_car_mismatch.yaml` turns them on (10 % missing, 5 % blocked). They are drawn
from their own random stream, so the rest of a map seed's map is unchanged, but the UGV's start
can differ (it must be a mapped node that is not blocked, and the mapped nodes are re-indexed).

* **Mismatches cut off little of the network, or none.** A stretch of road is left off the map
  only if the map stays connected without it, and a node is blocked only if both the map and
  the true roads stay connected without it. A blockage then forces a detour; every other road
  node stays reachable. With `road_cutoff_fraction`, a node may also be blocked if the nodes cut
  off from the largest part of the network stay within that share of the nodes, on the map and
  on the ground (`configs/small_car_cutoff.yaml`: 10 %). The UGV starts in the largest part.
* **The target is always reachable.** It is placed within UGV sensor range of a *mapped*
  road the UGV can reach from its start without passing a blocked node, so a mission can end
  without the team ever finding a missing road. With `target_confirmable_roads: all`, of any
  road it can reach on the true network: the target may then be by a missing road only.
* **Mostly unknown roads.** Leaving off only stretches the map can do without stops at about
  45 % of the nodes. With `road_unmapped_mode: grow`, the map is instead one network grown from
  a random junction, a whole stretch at a time (each picked at random among those that start at
  a mapped node; with occlusion, less often the more trees cover it) until it holds
  `1 - road_unmapped_fraction` of the nodes; the rest is missing. `configs/large_car_unmapped.yaml`
  uses it with `target_confirmable_roads: all` on the large map without towns and with a road
  backbone (`road_layout: backbone`, about 94 % vegetation): 66–70 % of the road nodes are
  missing on map seeds 0–9, and on 7 of them the target is out of UGV range of every mapped road.
* **Robots find mismatches by looking.** A robot's sensor finds a blocked node or a missing
  road node once it is in range (UGV 55 m, UAV 60 m; road nodes are at most 55 m apart, so the
  UGV sees a blocked node from the node before it). Each robot gets a `TraversabilityUpdate` the
  first time it sees each one: the blocked nodes, and the missing nodes with their edges and
  the position of the node at each edge's far end. Missing nodes keep their true indices, which
  come after the prior map's; `GraphKnowledge` (`marsupial_search/core/graph.py`) keeps a prior
  map plus what has been found, and gives the current map as a `TraversabilityGraph` (blocked
  nodes keep their index but have no edges, and node queries skip them).
* **Driving into a blockage.** A `FollowPath` may use any edge of the map or of the true roads.
  A UGV whose next node is blocked stops at the node before it with a `PATH_BLOCKED` event (it
  then knows the node is blocked even if it is out of sensor range) and waits there, the rest
  of its path pending, until it gets a new command.

The prior is built from the road map the robots are given: roads missing from it look like
vegetation, there and in the terrain the robots get (`MissionSetup.terrain`; the true terrain,
`Scenario.terrain`, is what the simulator and plots use). The target may still be on a missing
road, within UGV sensor range of a mapped one. `robot_stats` and the run summary count
`map_changes_found` (per robot, each mismatch once) and `path_blocked`. In plots, roads missing
from the map are dashed blue and blocked nodes are red crosses.

How the controllers use what they find is in [controllers.md](controllers.md#road-map-mismatch).

**Rendezvous points.** Some road nodes are *rendezvous points*: open ground where a UAV can dock
and undock safely. A node is one if no cell within `rendezvous_clearance_m` (25 m) of it, nor
its own, has tree cover over `rendezvous_max_canopy` (0.1) or is in a town (buildings). The tree
cover is the generator's, with or without `occlusion` (it then only sets these points; the
sensors ignore it). Open ground alone leaves some maps with none (every node under trees), so
the generator then clears the trees round the clearest road node wherever no rendezvous point is
within half of `rendezvous_guaranteed_spacing_m` (1000 m) by road, or within the practical reach
below if that is shorter, until every node outside a town has one that close (0: off). Clearing changes the tree cover, and with `occlusion` what the
sensors see, only round those nodes. On the large maps about 9–10 % of the nodes are rendezvous
points, in runs through clearings; the small maps have 5–40. The prior map marks its own (`TraversabilityGraph.rendezvous`); a robot learns
whether a missing node is one when it looks at it (`TraversabilityUpdate.rendezvous`, kept by
`GraphKnowledge` and passed on with the other road finds). With `docking.rendezvous_points_only`
(on by default) UAVs land and take off only there: the simulator refuses a dock or undock anywhere else, and the
controllers place landings, take-offs, recoveries and standby calls on rendezvous points. If the
next one after the battery swap is far, the UGV waits for the swap where the UAV landed (or at the
last rendezvous point before the far one) whenever that wait is shorter than the delay; a take-off
with none ahead waits at the route's end, the UAV riding along. Another UAV may land right after a
take-off at the same rendezvous point (a hand-over: the plan offers it as `handover`). The UGV's
search route does not seek them out. With it off, UAVs dock anywhere on the road.
Plots mark them in orange (hollow on missing roads), and the scenario plot has a tree-cover
panel with the 0.1 limit dotted.

**How far apart they may be** (`core.rendezvous_reach`; `FleetConfig.rendezvous_reach` with the
controllers' default reserve and slack). Two limits on $g$, the road distance from a road node to the
nearest rendezvous point, computed from the robots and the team's settings (closer is never worse):

* *practical*, $g_{soft} = v_{ugv}\,(t_{slack} + rE/p_{idle})$, about 1450 m: a landing falls due
  wherever the UGV is on its search route, and it drives to the nearest point while the UAV hovers on
  its landing slack (`rendezvous_slack_s`, 90 s) and its reserve (`uav_reserve_fraction` $r$ of its
  battery $E$, 200 units, at the hover drain $p_{idle}$ of 1 /s: 200 s). Past it the search slows.
* *hard*, $g_{hard} = \tfrac12\,(1-r)E/(p_{idle} + e_m v_{uav}) \cdot v_{ugv}$, about 3.2 km: one UAV is
  always in the air (the dock takes one), and the UGV must get back to a point before it has to land,
  so it can go at most half that UAV's flight at full speed (less the reserve) from one.
  `ugv_timed_route` cuts its route there; past it UAVs run flat, or the search stalls.

The generator's guarantee is capped at $g_{soft}$, and the map check (§1.7) warns past each.
With the near and far scouts on the large maps (rendezvous points thinned to a minimum spacing,
8 maps × 2 targets per spacing, paired by map and target), maps whose longest gap stayed under 1.5 km
were no slower (+4 ± 12 min at 1–1.5 km), those at 1.5–4 km took 40–54 min longer, and with a single
point (gaps of 6–11 km) 5 of 16 missions never found the target in 6 h. No UAV ran flat below 3.6 km.

![Change in time to find, and missions not found or with a UAV run flat, against the longest road distance to a rendezvous point, with the practical (1.45 km) and hard (3.2 km) limits marked](docs/media/rendezvous_gap.svg)

Each mission is paired with the same map and target with every point kept; the means are per bin of
longest gap (≤ 1, 1–1.5, 1.5–2, 2–3, 3–4 and over 4 km: 22, 30, 16, 28, 12 and 20 missions).

**With road blockages** (`rendezvous_reach(..., blocked_fraction, detours, confidence)`). The UGV
finds a blocked node from the node before it and goes round, so each one it meets costs its *detour
excess* $\Delta$, the extra length of the shortest way round it. `BlockageDetours.of(road map)` measures
$\Delta$ for every node the generator may block (not one that would cut off part of the map; dead ends
cost nothing) and pair of its neighbours, and $\bar s$, the mean edge length. A drive of $g$ metres passes
about $g/\bar s$ nodes, each blocked with probability $p$ (`road_blocked_fraction`), so it is on average
$g\,(1 + p\,\bar\Delta/\bar s)$ long, and both limits shrink by that factor. On the large maps
$\bar s$ = 47.5 m and $\bar\Delta$ = 742 m (median 296 m: a town block; the rest long rural loops), so
$\bar\Delta/\bar s$ = 15.6. With `confidence` the limit is instead the largest gap whose drive stays
within it that often (blocked nodes met are Poisson, each costing a detour drawn from the map's):

| $p$ | soft | hard | soft, 90 % | hard, 90 % |
|---|---|---|---|---|
| 0 | 1450 m | 3214 m | 1450 m | 3214 m |
| 1 % | 1254 | 2780 | 1075 | 2275 |
| 2 % | 1105 | 2450 | 825 | 1675 |
| 5 % | 815 | 1806 | 450 | 950 |
| 10 % | 566 | 1255 | 250 | 575 |

Driving the UGV from 120,000 road nodes to the nearest rendezvous point as it drives (the shortest way
on the map as known, planning again at each blocked node found; 20 large maps, points thinned to 6
spacings), the drive was 1.15–1.22 times the prior gap at 1 % (1.16 predicted), 1.26–1.37 at 2 % (1.31)
and 1.52–1.82 at 5 % (1.78), with the tails as predicted; at 10 % 1.9–2.3 (2.56: blockages sharing a
way round make it too high, so on the safe side).

The spacing is not what blockages cost the missions, though: UAVs lost. 660 target-free 3 h missions
of the near and far scouts (20 large maps; $p$ from 0 to 10 %; points thinned to a longest gap of 500 m
to 3.2 km, or all kept) lost no UAV at $p$ = 0 in about 1,600 flights, at any spacing. With blockages
1.5–3.7 % of flights ran flat at 1 %, 2–5.6 % at 2 %, 4.5–9.4 % at 5 % and 7–22 % at 10 %, with no trend
in the spacing, and keeping every point did not help. A blockage found during a flight makes the UGV
late for the booked landing; a UAV out of radio contact waits there, and runs flat once the lateness
passes its slack and reserve ($B = g_{soft}$, 1450 m of driving): flights the re-routes made 290 s late
or more were lost 32 % of the time, against 0.3 % with none. `loss_per_flight` bounds this from the
parameters: the share of flights in which the detours met while the UGV drives one flight
($W = v_{ugv}T_f$, 6.4 km; Poisson, mean $pW/\bar s$) add up to more than $B$. It held in every
condition, but 5–10 times too high (22 % at 1 %, 90 % at 5 %). Measured, the UGV met 0.5–0.7 of the
blockages it counts (the UAVs see many first), only 3–5 % of re-routes made a landing more than 1450 m
late (the UGV may skip part of its route; 9–26 % of the detours are that long), and 30–45 % of the
UAVs concerned were in radio contact and met elsewhere: together 2.0, 4.6, 8.0 and 13.9 % lost per
flight at 1, 2, 5 and 10 %, as seen. These depend on the controllers, not on the parameters. In the same
runs the search slowed steadily with the gap rather than past $g_{soft}$ (at $p$ = 0, +6 min at 0.8 km,
+11 at 1.45 km, +14 at 2.2 km on the time to find up to 3 h), and with blockages too noisily (±3 min) to
place a limit.

![The drive to the nearest rendezvous point against the gap, with the prediction; and the share of UAV flights lost against the blocked share, one dot per spacing, with the bound](docs/media/rendezvous_blockages.svg)

### 1.7 Real maps

A scenario can run on a real place instead of a generated map: `scenario: {base: real, map_dir:
maps/<name>}`. The map folder holds the ground truth the generator would otherwise make (terrain,
roads, tree cover, buildings); everything from the robots' road map on is made as for a generated
map (`generate_scenario` = `build_world` or `map_dir.load_world`, then `assemble_scenario`), so the
seed still draws the target, the UGV's start, any synthetic map errors (§1.6) and false alarms.

```bash
python scripts/build_real_map.py maps/freiburg_east --center 47.99 7.88 --size 2000   # download, build, check
python scripts/run_mission.py --config configs/real_example.yaml
python scripts/map_builder.py     # or all of it in the browser: pick, build, edit (below)
```

**Building** (`marsupial_search/realmap/`, standard library + numpy/scipy/Pillow/PyYAML, no GIS stack).
`area.yaml` gives the place (centre and size, or a lon/lat box), the cell size and the OSM tag
choices (`realmap/build.py` documents every key). The OpenStreetMap download (Overpass API,
retried on mirrors when busy) is cached in `raw/osm.json`, so a rebuild is offline and repeatable.
The map lives in a local transverse Mercator frame centred on it (`sim/geo.py`; `map.yaml` has its
PROJ string and `map.prj` its WKT for a GIS), with (0, 0) at the south-west corner.

| layer | from OSM |
|---|---|
| roads | `highway=*` values the UGV drives (`ugv_highways`: motorway to residential, `service`, `track`), without `access`/`vehicle`/`motor_vehicle` `no` or `private`, nor tunnels. Kept as **lines** (`roads.geojson`, lon/lat) |
| urban | building footprints over 12 % of the ground round a cell (Gaussian, 50 m), or 6 % inside built-up landuse; towns under 4 cells dropped |
| tree cover | the share of a cell under each tree tag times its density (`natural=wood` 0.8, `natural=scrub` 0.4, `leisure=park` 0.25, …) |
| building canyon | mean building height round a cell (`height`, else `building:levels` × 3 m, else 2 levels) over a 12 m street |
| no target | water over half the cell: no label, no prior, no target there |
| labels | `label_<name>` masks for `prior_labels`: `parking`, `building`, `park`, `farmland`, `forest` (e.g. `prior_labels: [road, parking]` for a car) |

**The road graph is rebuilt from the lines on every load.** Lines join only where they share a
vertex, as OSM ways do at junctions, so a bridge does not join the road under it. Each stretch
between junctions gets nodes at most `road_node_spacing` (55 m) apart along its curve; edges under
10 m are contracted; only the largest connected part is kept (roads that join the rest only
outside the map, or only by footpaths, are dropped and counted in the check). The road cells of
the terrain are drawn from this graph, so terrain and graph always agree.

**Editing.** Open `roads.geojson` and `edits.geojson` in QGIS (or any GeoJSON editor) over satellite
imagery; `terrain_preview.png` is georeferenced for a side-by-side look. Put changes in
`edits.geojson`, one feature each with an `edit` property; a rebuild never overwrites it (and
refuses to overwrite a `roads.geojson` edited by hand, unless `--force`):

| `edit` | geometry | effect |
|---|---|---|
| `road` | LineString | a road to add; an end within 10 m of a road vertex or line joins it there |
| `remove` | Point / Polygon | the road node nearest it (within 10 m) / every road node inside is removed (and what that cuts off) |
| `rendezvous` | Point | the nearest road node (within 30 m) is a rendezvous point whatever the tree cover |
| `no_rendezvous` | Point / Polygon | that node / the nodes inside are not |
| `no_target` | Polygon | the target is never there |
| `label` | Polygon | the cells inside carry the label in its `label` property (e.g. `parking`, for a lot OSM lacks); `"remove": true` takes it away |
| `move` | Point | the road node nearest its `from` property (`[lon, lat]`, within 10 m) moves to the point; edges it stretches past 55 m are split |
| `remove_edge` | LineString (2 points) | the edge between the road nodes nearest its two ends (each within 10 m) is removed (and what that cuts off) |
| `blocked` | Point / Polygon | that node (within 10 m) / the nodes inside stay on the robots' map but cannot be traversed: a blockage they find by looking (§1.6), where `remove` takes the road off the map and the ground alike |
| `canopy` | Polygon | tree cover in the cells inside (outside towns) is its `canopy` property, 0 to 1: what hides the target and roads with `occlusion`, and without imagery the rendezvous points |
| `obstruction` | Polygon | with imagery: the 1 m ground inside counts as obstructed (`"obstructed": true`) or open (`false`) for the rendezvous rule |

`move` and `remove_edge` act on the graph built from the lines, in file order; `remove`, the rendezvous
edits and `blocked` then act on the result (`sim/map_dir.py` has the details).

`python scripts/build_real_map.py maps/<name> --check` then rewrites `report.md` and `preview.png`:
road nodes and dead ends (at the map's edge too), what was dropped, the rendezvous points and the
longest road distance to one, the prior mass within UGV reach, what each edit did (and which
matched nothing), and warnings.

**Map builder** (`scripts/map_builder.py`, a web UI). Everything above, in the browser, with no extra
Python packages (a standard library server on 127.0.0.1; the page loads Leaflet and Leaflet-Geoman from
unpkg, and the basemap tiles, so it needs the internet like the build does):

```bash
conda activate air-ground
python scripts/map_builder.py              # opens http://127.0.0.1:8765/ (--port, --no-browser, --maps DIR)
```

* **New map**: pan and zoom over the basemap (USGS imagery, public domain, US only; Esri World Imagery,
  worldwide, view only; or OpenStreetMap), draw a box or drop a 1–3 km one and drag it into place, name it,
  pick an imagery source (`usgs_naip_plus` in the US, `nrw_dop` in North Rhine-Westphalia, or none) and
  build. It writes `maps/<name>/area.yaml` (the box's centre and size, to whole cells) and runs
  `build_real_map.py` on it as a background job, its output shown as it runs (OSM download, imagery, layers,
  check); a 1 km area with imagery takes a few minutes, most of it the imagery.
* **Edit**: the map is shown as a mission loads it (the road graph, rendezvous points in yellow, blocked nodes,
  the UGV start and target for the seed), over the build's imagery, with the obstruction raster, the prior,
  the tree cover and the OSM lines as layers. Click a node to move, remove or block it, or to make it a
  rendezvous point or not; click an edge to remove it; *Connect* joins two nodes; draw a road, or an area to
  remove, block, close to landing, set tree cover or obstruction in, keep the target out of, or label.
  Edits are listed with what each did on the last load (in amber when it matched nothing). *Save & refresh*
  writes `edits.geojson` (the previous one kept in `edits_history/`) and reloads the map, in well under a second
  on the 2 km maps; `roads.geojson` is never touched, so a rebuild stays reproducible and keeps the edits.
* **Check and pipeline**: the check's warnings and report for any seed, target and prior in `priors/`;
  *Write check files* (`report.md`, `preview.png`), *Rebuild* and *Refetch OSM* as jobs. The local-model
  steps (rendezvous and road checks, the patch prior) run as jobs too; their suggestions are drawn on the
  map to accept or reject one by one (or all), and only accepted ones go into `edits.geojson`.

The folder it writes is the same as the command line's: run it with `scenario: {base: real, map_dir: maps/<name>}`.

**Imagery** (`realmap/imagery.py`, optional). With an `imagery:` section in `area.yaml` the build also
fetches orthoimagery onto the map's frame (`imagery.jpg`, and `nir.jpg` where the source has a
near-infrared band; each with a world file and `.prj`, so QGIS shows it under the roads and edits).
Requests are cached in `raw/imagery/`. Open-data presets only, as commercial basemaps restrict caching
and use as model input:

| preset | where | resolution | bands | licence |
|---|---|---|---|---|
| `usgs_naip_plus` | United States (USGS The National Map: NAIP + city orthoimagery) | 0.15–1 m (Philadelphia about 0.3 m) | R, G, B, NIR | public domain |
| `nrw_dop` | North Rhine-Westphalia, Germany | 0.1–0.2 m | RGB, colour infrared | dl-de/zero-2-0 |

An ArcGIS export keeps its pixels square in the request's units, here degrees: asked for a box with
pixels square in metres, it grows the box round its centre and returns an image squashed north–south
(30 % at 40° N, so things sit up to 12 m off on a 250 m map, more on a 2 km one). The requests now ask
for square degree pixels (`tests/test_imagery.py` fakes such a server). The `philly_*` maps are
rebuilt with it, and their numbers below (rendezvous points, tree cover, the local models' answers and
priors, the mission times) are measured on the rebuilt imagery.

Other sources: `type: wms | arcgis | xyz` with a `url` (`imagery.py` documents the keys). Scenario and
mission plots (`plot_scenario`, `plot_result`, the check's `preview.png`) draw the image under the roads
in place of the terrain colours.
`canopy_source: imagery` (or `max`, with OSM) takes the tree cover from the image instead of the OSM
tree tags (`realmap/canopy.py`: NDVI, or excess green without NIR, then texture to tell crowns from
lawns). Both are kept in `layers.npz` (`canopy_osm`, `canopy_imagery`). On `maps/philly_wissahickon`
the two are close in OSM's forest (imagery 0.79, OSM 0.72), but outside it the imagery finds 0.47 where
OSM has 0.04: OSM tags woods, not yard and street trees. Texture tells crowns from lawns only so far
(cells OSM labels park or farmland, outside towns: 0.42, many of them wooded).

**Rendezvous points from the imagery.** With imagery the build also writes `obstruction.png` (1 m:
tree crowns from the imagery, building footprints from OSM), and a road node is a rendezvous point
when at most 5 % of the ground within 8 m of it is obstructed (`landing` in `area.yaml`; not in towns
unless `in_towns: true`). This replaces the generator's cell rule (no 25 m cell within 25 m over 10 %
tree cover), which suits its smooth synthetic canopy but on real imagery rules out nearly every
street with trees along it (0 rendezvous points on `philly_wissahickon`, against 35 with the new rule).
Edits still win.

**Local models** (`realmap/vlm.py`, `scripts/map_models.py`), over any OpenAI-compatible server with a
vision model (LM Studio: `lms server start`, `lms load qwen/qwen3.5-9b`). Every answer is cached in
`vlm/` by model, prompt version and place.

* `rendezvous`: per road node outside towns (100 m apart), a crop with the 25 m clearance circle drawn
  on: could a UAV land here? Where the answer and the map's rule disagree it writes
  **suggestions** (`suggestions.geojson`, `rendezvous` / `no_rendezvous` edits; every answer in
  `vlm/rendezvous.geojson`). Review them in QGIS; `accept` moves them into `edits.geojson`.
  Nothing changes the map before that. **The small models are not reliable at this**: on
  `philly_wissahickon` qwen3.5-9b called 53 of 58 nodes open (the obstruction rule: 7), 16 of them with
  crowns over more than 60 % of the circle, and asked for the share of the circle under crowns it
  answered under 10 % for 51 of 58 nodes where the imagery finds none (correlation 0.30; qwen3.5-4b
  answered under 10 % for all 58). Prefer the obstruction rule above; treat these as a second opinion.
* `prior`: per 100 m patch, how likely the target is there (none / low / medium / high, weighted
  0 / 0.1 / 0.4 / 1) and what is visible: `priors/vlm_<object>.npy`. Run with
  `prior_model: map, map_prior: vlm_car`; the target is still drawn from the OSM labels.
* `roads`: per road node (150 m apart), a crop with the node marked: could a car drive there? Where the
  model sees no road, or a blocked one, it suggests a `remove` edit (`accept --kinds remove`); a road
  hidden by trees or shadow is left alone. Every answer is in `vlm/roads.geojson`. qwen3.5-9b is a poor
  judge: on `philly_navy_yard` it flagged none of 94 OSM road nodes (83 road, 11 hidden), but at 20
  points over 60 m from the road graph it also said "road" to roofs, rail tracks and a ballfield,
  "hidden" to grass, water and a stadium's seats, and "no" only twice (both gravel roofs). Read an
  empty suggestion list as "not checked", not as "the roads are right".
* `disagreements`: from the cached `prior` answers (no new questions), the patches where the model and
  the map disagree on what is there (`vlm/disagreements.geojson`, to review in a GIS). On
  `philly_navy_yard` the model saw parking in 89 patches where OSM has none; of 12 checked by eye, 4
  hold a lot OSM does not tag (one only at the patch's edge), the rest streets with cars parked along
  them, highways, a rail yard and park. Draw the real ones as `label` edits.
* `sam3`: LMPath's segmentation prior (`realmap/segment.py`). SAM 3 segments each text prompt
  (for a car: "parking lot", "road") in windows 200 m across overlapping by half (LMPath: 0.75); a
  pixel's score is the best instance covering it, averaged over its windows; the prompts' cell shares
  are summed into `priors/sam3_<object>.npy`. `sam3/<prompt>.png` (1 m, georeferenced) shows each mask
  in a GIS, and each window's answer is cached. Setup: `pip install -e ".[sam]"` (PyTorch, Transformers
  ≥ 5; runs on the Apple GPU), request access to [`facebook/sam3`](https://huggingface.co/facebook/sam3)
  (approved by hand), then `hf auth login` once; the first run downloads 3.4 GB. Loading refuses a
  checkpoint whose text encoder did not load, which a checkpoint change once caused.
* `labels`: LMPath's language-model step, which labels a target is found in (for `prior_labels`).
* `benchmark`: the patch question on a sample of patches per model, scored against the OSM layers
  (buildings, trees, parking, water), with seconds per answer.
* `import-prior`: a prior made elsewhere (an LMPath / SAM 3 heatmap with a world file, in the map frame
  or lon/lat, or a `.npy` on the grid) into `priors/<name>.npy`.

Which model: on this machine (Apple M5, 32 GB), the patch benchmark on `philly_wissahickon` (120 patches):

| model | s / answer | buildings F1 | trees F1 | parking F1 | water F1 |
|---|---|---|---|---|---|
| qwen3.5-4b (MLX 4-bit) | 1.0 | 0.95 | 0.92 | 0.51 | 0.27 |
| qwen3.5-9b (MLX 4-bit) | 1.7 | 0.96 | 0.92 | 0.49 | 0.75 |

Parking scores mostly measure OSM: many patches the models call parking hold small lots OSM does not
tag (or covers under the label's 30 % of a cell), the rest driveways; parking had 13 positives, water 6. The 9B is
the default; larger models that fit 32 GB (e.g. Qwen3.5-35B-A3B, about 20 GB at 4 bits; Gemma 4
26B-A4B, about 15 GB) are untested here: run `benchmark` with them before trusting their answers.

Does the model prior help? On `philly_navy_yard` (2 × 2 km, NAIP), the greedy-tour team looking for a car,
8 seeds × 2 targets, all found (`configs/real_philly_navy_yard*.yaml`). The car is drawn apart from
every prior (`target_label_weights: {parking: 4, road: 1}`: 4 to 1 in an OSM parking lot over a road).
The UGV starts and targets are the same in all four runs (`prior_segmentation_error: 0` keeps the
random stream the same):

| prior | mass on OSM parking | effective cells (of 6400) | expected time to find [min] | median | p90 |
|---|---|---|---|---|---|
| OSM labels, exact (`road, urban, parking`, equal weight) | 0.35 | 4667 | 25.3 ± 2.1 | 13.1 | 43.6 |
| uniform (`priors/uniform.npy`) | 0.25 | 5784 | 27.9 ± 2.1 | 17.8 | 50.9 |
| qwen3.5-9b, per 100 m patch (`priors/vlm_car.npy`) | 0.27 | 4953 | 33.4 ± 1.8 | 22.5 | 56.4 |
| SAM 3, "parking lot" + "road" (`priors/sam3_car.npy`) | 0.53 | 3359 | 25.1 ± 1.7 | 11.7 | 49.1 |

(88 % of the targets are on OSM parking, which is 23 % of the map.) The 9B's prior is no better
informed than uniform (0.27 against 0.25 on parking) but sharper, so it sends the search the wrong
way. Its likelihood answers follow what it sees (75 of its 76 "high" patches have a parking lot in
them), but it sees parking in 257 of 400 patches: in this area of lots, at 100 m, that singles out
little. SAM 3 (`map_models.py sam3`, 361 windows at 4.7 s each on the M5's GPU, 28 min) draws the
lots and roads closely (`sam3/*.png`); its parking agrees with OSM's at IoU 0.61 (precision and
recall 0.76), many of its extra lots being real but untagged, and a few windows over the river
return faint whole-window masks. It puts half its mass on OSM parking, far more than the label
prior, and matches the exact labels on the mean with the best median; its sharpness still costs it
a longer tail than the labels' where a target lies where it put little (an untagged road edge, a lot
it missed). With the target drawn from the prior's own labels instead (`target_label_weights: null`)
the label prior is the target distribution itself: 35.4 ± 1.8, uniform 37.6 ± 1.9, the 9B 38.6 ± 1.6.

**What differs from a generated map.**

* **No trees are cleared for rendezvous points** (`base: real` sets `rendezvous_guaranteed_spacing_m: 0`):
  a forested area may have few, and with `rendezvous_points_only` UAVs can run flat between them.
  The check warns past the practical and the hard reach (§1.6: 1450 m and 3.2 km by default); add
  `rendezvous` edits where imagery shows open ground (or allow docking anywhere). With imagery they come from `obstruction.png` (above).
* **The prior's truth is OSM.** With the default `semantic` prior the label masks come from OSM,
  degraded by the synthetic segmentation error as before, and the target is drawn from the
  undegraded masks. `prior_model: map` uses the folder's `prior.npy` instead (LMPath / SAM 3,
  a local model, anything on the grid) while the target is still drawn from the OSM labels, so a
  prior's real errors cost what they would.
* **Where the target is.** By default it is drawn uniformly over the prior labels' true cells, so the
  semantic prior with no segmentation error is the target distribution. `target_label_weights`
  (`{label: weight}`) draws it apart from the prior, e.g. a car mostly in parking lots, to compare
  priors fairly.
* **Dense maps.** `philly_center_city` has 2631 road nodes (2 × 2 km). With towns closed to landing
  (`in_towns: false`, the default) it has only 46 rendezvous points.
  `joint_planner` lands UAVs only at rendezvous points, including sorties still open when the plan
  ends (every route ends at one), and when the route passes none near the time a UAV must land,
  the greedy plans leave the route to reach the nearest one in time (`_rv_detour`). Over map seeds
  0–11 it finds the car in 36.0 ± 9.5 min on average (median 29.8), with no UAV run flat. Before
  this change it took 33.4 ± 7.8 min (median 24.0), but ran 10 UAVs flat in 5 of the 12 missions.
  Docking anywhere takes 37.8 ± 12.7 min and the greedy-tour team 55.9 ± 20.9. The greedy-tour team takes
  about 3 ms per step there, `joint_planner` 12–39 ms by mission (3.1 s at most, about the same as
  with docking anywhere). Allowing town streets
  (`landing: {in_towns: true}`) gives 1144 rendezvous points.
* **OSM is incomplete and dated**: tracks and parking are often missing, and the true road network
  is unknown. Synthetic map errors (§1.6) still work on top.
* Map data © OpenStreetMap contributors, under the ODbL: credit it wherever a map folder or its
  plots are shared.

On `maps/freiburg_east` (2 km × 2 km: a town in a valley, forest above; 1065 road nodes, 44 km of
road, 35 rendezvous points), map seed 0: `joint_planner` finds the car in 94 min (61 s wall time),
the greedy-tour team in 99 min (7 s).

**A traversability graph instead of OSM roads.** `maps/pennovation` (225 m × 250 m, Pennovation in
Philadelphia; `configs/real_pennovation.yaml`) came with a waypoint graph, a red-car heat map and
imagery made elsewhere (`waypoints.json`, `prior.jpg`, `composed_tiles.jpg`), georeferenced by the
waypoints' own pixel and lon/lat pairs. The graph covered only the hot parts of the heat map, some of
it on roofs. `graph/build_graph.py` fills it in and writes it as the folder's `roads.geojson`, one
line per edge (`road_options: {merge_m: 0.5}` keeps its 4–16 m edges): traversable ground is the
supplied mask plus ground that looks paved, minus OSM buildings, one roof OSM lacks and the areas a
review ruled out (the arterial roads at the edges); the supplied generator's coverage rule adds nodes
where ground is left uncovered, edges follow paths on the ground, hand-traced mowed tracks and the
review's connections join the meadow, and separate parts are joined along their cheapest path. 513
road nodes (325 supplied, the rest added), 172 rendezvous points (8 m clear); the prior imports with
a world file (`priors/red_car.npy`). The fleet is scaled to the site: a UGV that sees 4.7 m (the supplied
graph's coverage radius) at 1.5 m/s, UAVs that see 10 m at 5 m/s for about 15 minutes. Over 8 map
seeds × 2 targets both teams find the car every time: the greedy-tour team in 3.3 ± 0.2 min (median
2.8, p90 6.3), the near/far scouts in 5.8 ± 0.2 (median 5.1, p90 13.6), 2.5 ± 0.3 min slower paired by
map. On a site this small the first sorties find most cars; the near scout waits on the dock until
the UGV calls it, which with no blockages to scout it seldom does (it took off in 1 mission in 5;
the greedy team's `uav0` in every one), so the scouts mostly search with one UAV (`uav1`, which
starts airborne) where the greedy team uses two.

The supplied heat map does not say how brightness maps to chance. Taken as the weight, as above
(`priors/red_car.npy`), its high floor (median 121 of 255) leaves the prior nearly flat: 93 % of the
cells effectively in play, and the ground the supplier calls cold (below 110, its own waypoint
threshold) a quarter of the weight. Read as brightness above 110 only (`priors/red_car_hot.npy`,
`maps/pennovation/import_priors.py`, `configs/real_pennovation_hot.yaml`; same starts and cars) it puts
64 % of its weight where the car can be, against 46 %, though 9 % of the cars lie where it puts none
(the 2 % uniform floor of every map prior keeps them findable). Paired mission by mission, the
sharper prior finds the car sooner on average: the greedy-tour team by 1.0 ± 0.6 min (2.5 against
3.5 min, faster in 9 of 16), the scouts by 2.7 ± 1.3 (3.4 against 6.1, faster in 10, slower in 5;
one 21-minute search falls to under a minute). All 32 found; the scouts' near scout never flies.

## 2. Controllers

### 2.1 Controller interface (the deployment boundary)

Algorithms come in two kinds:

```python
class RobotController:                  # a policy: one instance per robot
    def reset(self, robot_id: str, setup: MissionSetup) -> None
    def step(self, obs: RobotObservation) -> Command | list[Command] | None
    def is_done(self) -> bool

class MissionController:                # centralised: the whole team at once
    def reset(self, setup: MissionSetup) -> None
    def step(self, obs: Observation) -> dict[str, Command | list[Command]]
    def is_done(self) -> bool
```

* **Policies** (`RobotController`) are the normal case. A `RobotObservation` holds only what
  one robot knows by itself: its own `RobotState`, its own sensor updates (belief and road
  map), events involving it, and its radio `inbox`. Other robots' positions, plans, visited nodes and sightings must
  arrive by radio. In simulation, `DecentralizedTeam` runs one isolated controller per robot
  (each with its own deep copy of the `MissionSetup`) and stops stepping robots that are
  depleted. On hardware, each robot runs its `RobotController` directly.
* **Centralised** (`MissionController`) sees every robot's state and sensor data
  instantly and ignores the radio. The oracle is of this kind: a reference with perfect,
  free, unlimited-range communication.

The data passed across the boundary:

* `MissionSetup` (once at start): grid, terrain, global prior, visibility-layer
  split, traversability graphs per robot type, robot specs (speed, energy model,
  sensor), docking parameters and `radio_range_m` (so controllers can plan to stay connected).
* `Observation` (every step): `RobotState` per robot (position, mode, energy
  estimate, current or last graph node, nodes reached this step, remaining path,
  dock relationships), the `LocalBeliefUpdate`s from each sensing robot, the
  `TraversabilityUpdate`s of [road-map mismatches](#16-road-map-mismatch) found, and
  events (docked, dock aborted, depleted, target sighted/found, command rejected, path blocked, …).
* `Command`: `FollowPath(nodes)`, `GoToPoint(xy)` (free-motion robots only),
  `Hold()`, `Dock(ugv_id)`, `Undock()`, `Transmit(topic, payload, to=None)`. A robot
  can be given a list of commands, e.g. a motion command plus radio messages.

On hardware, an adapter (e.g. a ROS node) builds the same `Observation` from
localisation, battery and perception topics, and turns `Command`s into motion
goals, dock requests and radio transmissions. The controller code does not change.

### 2.2 Radio messages

```python
cmds["uav0"] = [FollowPath(path), Transmit("claims", {"node": 42, "utility": 0.7})]          # broadcast
cmds["ugv0"] = Transmit("rendezvous", Rendezvous(xy=(1200, 800), eta_s=95.0), to=("uav1",))  # unicast
...
for msg in obs.inbox("uav1", topic="claims"):   # RadioMessage: sender, topic, payload, recipients,
    handle(msg.sender, msg.payload)            # sent_time, received_time, size_bytes, seq
```

* The payload is algorithm-defined: a dict, a dataclass, numpy arrays, bytes, or anything
  the codec can serialise. `topic` is a free-form channel name that algorithms use to route messages.
* Each transmission is encoded once, which sets its size for bandwidth accounting, and
  decoded separately for each recipient. Robots never share mutable objects. The default
  `PickleCodec` (`marsupial_search/core/radio.py`) can be swapped for msgpack, protobuf or ROS messages
  on hardware.

How messages are delivered (range, loss, bandwidth) is set by the [radio channel](#14-radio-channel).

**Relaying** (`core.Relay`). Each robot keeps, per robot, the latest record of that robot's
state it knows, versioned by the time its origin sent it, and merged key by key (so a key sent
only now and then, like the UGV's plan, stays in it). Each broadcast carries the sender's vector
clock (the version it holds per robot) and the records a neighbour heard in the last
`relay_period_s` (5 s) lacks, by more than that much. A UGV plan then reaches a UAV out of the
UGV's range through the other UAV, at once if it is between them, or later if it carries the
plan until it meets that UAV. Only state that may be applied twice is relayed: the dock-booking
policies relay their `"status"` without that step's belief updates and road nodes reached;
bookings and belief syncs stay direct.

### 2.3 Teams

A mission is run by a *team*, which is controlled by either:

* **a policy per robot**: `{ugv0: ugv_timed_route, uav0: uav_near_scout, uav1: uav_far_scout}`
  (the default team, `DEFAULT_TEAM`: a near scout on standby on the dock and a far scout searching
  wide), or `{ugv0: ugv_timed_route, uav0: uav_greedy_tour, uav1: uav_greedy_tour}` (the greedy-tour
  team, `GREEDY_TEAM`, the default before the scouts and the team behind most results below). A
  policy's name starts with the robot type it is for (`ugv_` / `uav_`), and assigning one to the wrong
  robot fails. Giving both UAVs the same policy is the shared-policy case.
* **a centralised controller** that commands the whole team, such as the oracle `joint_planner`.

A run without `teams` (in the file or on the command line) compares the greedy-tour team with the default
team (`DEFAULT_TEAMS`); the configs in `configs/` compare the same two.

On the command line and in YAML, a per-robot team is written as `robot=policy` pairs
(`ugv0=ugv_timed_route,uav0=uav_greedy_tour,uav1=uav_greedy_tour`) and a centralised one by its
name. Results label a team by its policies, UGV first (`ugv_timed_route+uav_greedy_tour+uav_greedy_tour`),
and print its kind (centralised or decentralised).

### 2.4 Available controllers

| name | kind | for | idea |
|---|---|---|---|
| `ugv_timed_route` | policy | UGV | commits to a timed road route; UAVs book landings on it |
| `ugv_ctp_route` | policy | UGV | `ugv_timed_route`, planning its way on the road as a Canadian Traveller's Problem: it weighs the risk of blockages not yet seen |
| `uav_greedy_tour` | policy | UAV | books the next landing slot on that route and flies a greedy tour to it |
| `uav_near_scout` | policy | UAV | flies low, on standby on the dock: the UGV calls it to make room for another UAV's landing or to scout a blocked node |
| `uav_far_scout` | policy | UAV | flies high, searching the wider area on sorties it books itself (for now as `uav_greedy_tour`) |
| `joint_planner` | centralised **oracle** | the whole team | plans the UGV route, the dock schedule and both UAVs' tours jointly, over a horizon, with perfect information |

The two policies share the dock through a booking protocol (`dock_booking.py`): the UGV commits to
a timed route, and each UAV books a landing on it before take-off, so a sortie needs no radio in
flight. A new UAV heuristic only has to plan its own sortie on that route.

[controllers.md](controllers.md) describes each controller and the protocol, and how to add a new
one. `python -m marsupial_search.sim.config_io` lists every controller parameter with its default.

## 3. Benchmarking

### 3.1 Running one mission

```bash
python scripts/run_mission.py --scenario small --teams joint_planner --seed 0 --target-seed 7
python scripts/run_mission.py --teams ugv0=ugv_timed_route,uav0=uav_greedy_tour,uav1=uav_greedy_tour \
    ugv0=ugv_timed_route,uav0=uav_near_scout,uav1=uav_far_scout
python scripts/run_mission.py --no-animate        # skip the videos (faster)
python scripts/run_mission.py --video-speedup 20  # playback: 20 mission seconds per video second
python scripts/run_mission.py --video-format gif  # GIFs instead of MP4s
python scripts/run_mission.py --no-terminate    # ignore the target; run to full coverage
```

It runs each team once on the same map and target, so their plots can be compared side by side.
Without `--teams` it runs the experiment file's `teams` (default: `joint_planner` and the default
team). It writes to `outputs/` (`--out`): the map (`<map>_map.png`), a plot and video per team
(`<map>[_t<target seed>]_<team>.png` / `.mp4`) and the resolved settings
(`<map>[_t<target seed>]_config.yaml`). Here `<map>` is the base scenario and map seed, e.g. `small_s0`.
Videos are H.264 MP4s encoded by ffmpeg (which must be on `PATH`); `mission.video_format: gif`
(or `--video-format gif`) writes GIFs instead. They play at 10 frames per second. By default each
frame covers 1/150 of the mission (10–60 s), i.e. 100–600× real time; `mission.video_speedup` (or
`--video-speedup`) sets the speed instead. A
dashed line in a robot's colour joins the UGV to the sighting it pursues, and a UAV flying to
verify it, until it is closest to it; false sightings are diamonds (§1.3).

### 3.2 Experiment files (YAML)

Both scripts take `--config file.yaml`. Settings are resolved in this order: the base
scenario and `SimConfig()` defaults, then the file, then any command-line flag you pass explicitly. Settings both scripts
use are at the top level, and each script's own settings are in its section (`mission:` for
`run_mission.py`, `compare:` for `compare.py`). `teams` is what runs, in both scripts.

```bash
python scripts/run_mission.py --config configs/small_hiker.yaml
python scripts/compare.py     --config configs/small_hiker.yaml
python scripts/run_mission.py --config configs/example.yaml --seed 3   # the flag wins
python -m marsupial_search.sim.config_io --scenario small              # every settable key + default
```

```yaml
teams:                       # what runs, in both scripts
  - joint_planner
  - {ugv0: ugv_timed_route, uav0: uav_greedy_tour, uav1: uav_greedy_tour}
controller_params: {uav_greedy_tour: {plan_lead_s: 45}}   # per policy: applies to every robot running it
out: outputs/my_experiment
scenario:
  base: small                # large: 5 km x 5 km, 3 towns | small: 1.5 km x 1.5 km, 1 town
  target_object: hiker       # then any ScenarioConfig field (marsupial_search/sim/generator.py)
  fleet: {uav_energy: {capacity: 2500, idle_power: 1.0, energy_per_m: 0.04}}
  docking: {swap_duration_s: 180, swap_while_moving: false}
sim:                         # any SimConfig field (marsupial_search/sim/simulator.py)
  terminate_on: [ugv]
  radio: {range_m: {uav: 1500}, drop_prob: 0.05}

mission:                     # run_mission.py only
  seed: 0                    # map seed
  target_seed: 7             # resample the hidden target (optional)
  animate: true              # a video per team
  video_format: mp4          # mp4 (needs ffmpeg) | gif
  video_speedup: 20          # playback: mission seconds per video second (optional)
compare:                     # compare.py only
  maps: [0, 1, 2]            # map seeds
  targets: 2                 # missions per team and map (default: 2 for cv, 10 for plain)
  estimator: cv              # see "Comparing teams"
  workers: 8
```

`configs/example.yaml` documents every key.

* A key in the wrong place fails with where it belongs, e.g. `seed` under `compare:`. Files in
  the older layout (`preset` or `env_size`, `team`, a top-level `seed` or `maps`) fail the same way.
* Nested sections are partial overrides. `fleet: {uav_speed: 12}` keeps the base's other
  fleet values, and dicts such as `radio.range_m` are merged.
* Values are converted from the config dataclasses' type annotations: lists become tuples,
  and names become enums (`ugv`, `road`). A misspelt key or wrong type fails immediately,
  with the path and the valid keys.
* Each run writes its fully resolved settings next to its outputs: `<map>[_t<target seed>]_config.yaml`
  for `run_mission.py`, `config.yaml` for `compare.py`. These files can be passed back in with
  `--config` to reproduce the run.

### 3.3 Comparing teams

`compare.py` runs every team on the same map seeds (`compare.maps`, default 0–4) and estimates each team's
**expected time to find**, counting a mission that never finds the target at its end time. In the
summary, `±` is the standard error over maps, and each team is also compared with the first one,
paired by map. It writes `maps.csv` (one row per team and map), `runs.csv` (one row per mission),
the resolved `config.yaml` and a `time_to_find.png` plot to `outputs/compare_<base>` (`--out`).

There are two estimators (`compare.estimator` / `--estimator`):

* **`cv`** (default): per team and map, one *target-free* run (`SimConfig.target = False`) and
  `targets` real missions (default 2). Until a robot first gets within sensor range of the target,
  nothing any robot observes depends on where the target is, so every mission follows the
  target-free run's trajectory up to that moment. From that one run, `marsupial_search/sim/evaluation.py`
  predicts the find time `T̂` of every possible target: exactly when the UGV reaches it first, and
  as the sighting time plus the UGV's drive when a UAV sights it first. The estimate is
  `E[T̂] + mean(T − T̂)`: the prediction averaged over the whole target distribution, corrected by
  its error on the real missions. It is unbiased whatever the quality of `T̂`, and because
  `T − T̂` varies far less than `T` (0.1–9 min against 3–40 min), 2 missions per map do the work of
  20 or more. Median, p90 and the plot come from the predicted distribution.
* **`plain`**: the mean over `targets` missions per map (default 10). Everything reported comes
  from missions that actually ran.

**Which to use.** `cv` for comparing mean time to find, which is what the results below report.
The summary's `sd(T-T̂)` column shows how well it is working: the smaller it is against the spread
of `T`, the more `cv` gains. Use `plain`, or `cv` with more `targets`, when:

* you need the distribution of real outcomes: found rates, outcome counts (depletions, timeouts)
  or real quantiles, which `cv` only has from 2 missions per map;
* the prediction is poor (`sd(T-T̂)` close to the spread of `T`), for example a team that is slow
  to confirm sightings;
* the target-free run no longer replays the missions up to first contact: energy-estimate noise,
  or controllers that randomise. `cv` stays unbiased but removes less variance. Imperfect sensors
  (`p_detect < 1`, such as `uav_ground_p_detect`) are fine: a missed look reads the same as an
  empty cell, and `T̂` is the expectation over which pass, if any, sights the target;
* you are checking `cv` itself: run both on the same maps and compare the means.

```bash
python scripts/compare.py --scenario small --maps 0 1 2 3 4 --estimator cv
python scripts/compare.py --scenario small --maps 0 1 2 3 4 --estimator plain --targets 10
```

### 3.4 Results

All results use the semantic `car` prior, 120 s battery swaps (the default is now 60 s) with the UGV free to drive during
them, UAVs flying at 10 m/s, and a 300 m radio range for every robot. Missions are reproducible
from their seeds. Expected minutes to find the target (`cv` estimator: per team and map, one
target-free run and 2 missions), ± the standard error over 5 maps; median and p90 are predicted
over every possible target. Commands:

```bash
python scripts/compare.py --config configs/large_car.yaml
python scripts/compare.py --config configs/small_car.yaml
```

| map | team | expected | median | p90 | vs `joint_planner` (paired by map) |
|---|---|---|---|---|---|
| `large` | `joint_planner` | **56.4 ± 3.7** | 45.8 | 113.5 | |
| `large` | `ugv_timed_route+uav_greedy_tour+uav_greedy_tour` | 72.4 ± 4.5 | 55.7 | 138.0 | +16.1 ± 3.4 |
| `small` | `joint_planner` | **6.7 ± 0.8** | 5.6 | 13.6 | |
| `small` | `ugv_timed_route+uav_greedy_tour+uav_greedy_tour` | 7.9 ± 1.1 | 6.5 | 15.5 | +1.2 ± 0.7 |

Every mission found the target; no UAV was lost and no landing or take-off aborted. Before the
UGV re-checked its detour to a sighting at every node (it used to check only once, when it heard
of the sighting, and otherwise went there after its last promised stop), the greedy-tour team took
78.2 ± 6.8 min on `large` and 9.9 ± 1.8 on `small` (−5.8 ± 2.8 and −2.0 ± 1.3 min since, paired
by map; −3.9 ± 1.0 min on 20 `small` maps); the results after this table predate that change.
The greedy-tour team relays the robots' status (always, since); before it did, it took
75.6 ± 5.9 min on `large` (relaying: +2.6 ± 2.6 min paired by map, within noise) and the same on
`small`.

- **Joint planning is worth about 16 min on `large`** against the per-robot policies, and its
  tail is shorter (p90 114 against 138 min). The oracle needs no radio, so part of the gap could
  be information; but the greedy-tour team was no faster with the default 2 km range (79.7 ± 6.0 min
  on `large`, 9.9 ± 1.8 on `small`, before relaying), so the gap is mostly planning.
- **The greedy-tour team copes with a short radio range.** At 300 m it receives about a quarter as
  many messages as at 2 km on `large` (63 k against 244 k), with no loss in time to find: a
  sortie's landing is agreed before take-off, so it needs no radio in flight.
- **The greedy-belief baseline** that `joint_planner` replaced (perfect information, one leg of
  look-ahead) was last measured with the earlier fleet (15 m/s UAVs, fixed 80 m UAV grid and
  50 m road nodes, 2 km radio): 61.4 ± 6.2 min on `large`, 12 min slower than `joint_planner`
  then (49.5 ± 3.0), and 5.3 ± 0.5 on `small`, 0.2 min faster (`small` missions end within
  minutes, before a planned sortie pays off).

**Road-map mismatch: planning round blockages not yet seen.** The greedy-tour team with its UGV on
`ugv_timed_route` (shortest ways) or on `ugv_ctp_route` (the
[Canadian Traveller's Problem](controllers.md#road-map-mismatch) policy), 10 % of the roads
missing from the map and 5 % of the mapped nodes blocked (`configs/small_car_ctp.yaml`; on
`large`, the same with `configs/large_car_mismatch.yaml`'s settings). Paired by map, against
`ugv_timed_route`:

| map | maps × missions | CTP on | `ugv_ctp_route` − `ugv_timed_route` | UGV ms/step |
|---|---|---|---|---|
| `small` | 20 × 4 | detours, pursuits, moved landings (default) | +0.1 ± 0.1 min | 0.52 |
| `small` | 20 × 4 | also the search legs (`ctp_search_legs`), distance only (`ctp_belief_weight: 0`) | +0.1 ± 0.1 min | 0.68 |
| `small` | 20 × 4 | also the search legs, weighing the belief swept | −0.2 ± 0.4 min | 1.25 |
| `small` | 20 × 4 | the same with no risk (`block_prior: 0`): belief-weighted legs alone | −0.2 ± 0.4 min | 0.58 |
| `large` | 10 × 2 | detours, pursuits, moved landings (default) | +2.1 ± 2.7 min | 1.45 |
| `large` | 10 × 2 | also the search legs, distance only | +2.8 ± 3.2 min | 2.75 |
| `large` | 10 × 2 | also the search legs, weighing the belief swept | +2.6 ± 4.6 min | 4.75 |
| `large` | 10 × 2 | the same with no risk: belief-weighted legs alone | +6.3 ± 6.5 min | 1.61 |
| `small`, no mismatch | 20 × 4 | also the search legs, distance only | −0.0 ± 0.0 min | 0.62 |

`ugv_timed_route` takes 0.5–0.7 ms per step on `small` and 1.0–1.4 on `large` (timings vary by
about 20 % between runs). The CTP finds no time to gain here. The blockages cost the shortest-way
planner little: the UGV sees a blocked node from the node before it, the UAVs find most of them
first (on `small` with the car prior, 86 % against the UGV's 6 %: the prior puts the belief on
the roads, so the UAVs fly along them), and a detour round one node is short (on `small`, about
4 re-routes per mission add a few hundred metres in all). On the search legs, distance alone
favours the roads a robot has seen, which are those already searched. Weighing the belief swept
on the way does not help either, with or without the risk; probably because the greedy route
already picks its next node by belief, and a leg that sweeps more on the way reaches it later.

**Blockages that cut off parts of the network.** As above, with blockages that may cut off up
to 10 % of the road nodes (`road_cutoff_fraction: 0.1`; `configs/small_car_cutoff.yaml`, and on
`large` with `large_car_mismatch.yaml`'s settings). On `large` that cuts off about 9 % of the
mapped nodes in many pieces, the largest about 60 nodes (3 km of road); on `small`, a few pieces
of 1 to 10 nodes. `ugv_ctp_route` either knows that limit (`max_cutoff_fraction: 0.1`) or not
(`1.0`: any node may be blocked).

| map | maps × missions | `ugv_ctp_route` | − `ugv_timed_route` | missions losing a UAV (UAVs lost) | not found |
|---|---|---|---|---|---|
| `small` | 20 × 4 | `ugv_timed_route` itself (without relaying) | | 3 (3) | 1 |
| `small` | 20 × 4 | told the limit | +0.0 ± 0.0 min | 3 (3) | 1 |
| `small` | 20 × 4 | not told | +0.0 ± 0.0 min | 3 (3) | 1 |
| `large` | 40 × 2 | `ugv_timed_route` itself (114.2 ± 3.9 min) | | 16 (24) | 0 |
| `large` | 40 × 2 | told the limit | −3.5 ± 2.0 min | 16 (22) | 1 |
| `large` | 20 × 2 | not told (maps 0–19, without relaying; told: −4.1 ± 2.5) | −3.2 ± 2.1 min | 7 (10) | 1 |

The UGV's ms per step is about the same with either planner. On `large` the CTP is ahead on
average, by less than two standard errors, but not on the typical map: the median difference is
−0.6 min, and it is better on 21 maps and worse on 17. It pays off now and then, where a blockage
would send the optimistic planner a long way round, and otherwise makes little difference.

Most UAVs are lost the same way, with either planner: a blockage puts the UGV's route the long
way round, delaying the landings ahead by 10 to 20 min, while the UAVs are out of radio range
(300 m). They never hear the new plan, wait at the landing node they booked, and run flat there.
What was tried against it, on the same 40 maps (maps 0–19 for seeking the UGV):

| change | UAVs lost (missions losing one) | time to find, paired by map |
|---|---|---|
| none (no relaying), `ugv_timed_route` / `ugv_ctp_route` | 27 (18) / 28 (19) | |
| relaying (now always on) | 24 (16) / 22 (16) | −2.0 ± 1.0 / −0.7 ± 1.9 min |
| a UAV down to its reserve goes to look for the UGV (`seek_ugv`, no relaying; since removed) | 6 against 4 / 9 against 8 | +0.3 ± 0.6 / +0.2 ± 0.6 min |
| with relaying, landings only where the UGV gets with a long detour at most half the time (`max_landing_risk: 0.5`, `ugv_ctp_route`) | 12 (11) | +17.0 ± 3.9 min |

- **Relaying** reaches few UAVs (with three robots and a 300 m radio, a few dozen relayed records
  per mission), but saves some, at no cost.
- **Seeking** starts too late: at its reserve a UAV has about 1 km of flight left, and the UGV is
  usually further away than that. Removed ([controllers.md](controllers.md#tried-and-removed)).
- **Risk-aware landings** halve the UAVs lost but cost 17 min. `ugv_ctp_route` publishes, per
  route index, the chance it gets there with no detour longer than the hover slack a UAV keeps
  (90 s): one in the way of no node that may be blocked (its blockage model) and whose blockage
  would send it further round. On these maps that chance is small almost everywhere (0 to 0.2
  past the last promised stop): about 5 % of the nodes are blocked, most unseen ones on sparse
  roads have a long way round, and the UGV passes dozens of them before any landing. So UAVs land
  at the first index they may, sorties are half as long (18 per mission against 9), and the
  search is slower. Off by default (`max_landing_risk: 1`).

**A messenger.** With a standby UAV on the team (`ugv_timed_route` + `uav_near_scout` +
`uav_far_scout`), the UGV sends it to a UAV out of touch that it can no longer meet in time where
that UAV waits (always on since; [controllers.md](controllers.md#dock-booking-dock_bookingpy-how-the-uavs-share-the-dock)).
Same 40 large maps with cut-offs, relaying on:

| messenger | expected | UAVs lost (missions losing one) | not found |
|---|---|---|---|
| off | 107.5 ± 2.9 min | 18 (16) | 1 |
| on | −2.3 ± 2.2 min (21 maps unchanged: it was never called) | 6 (5) | 0 |

It saves two UAVs in three. Of the 6 still lost, none was the messenger on its way: in one map
(two missions) a messenger was out but did not save the far scout, and for the others none was
sent. The other teams have no standby UAV, so it changes nothing for them.

### 3.5 Compute and messages

- Per simulated second, on an Apple-silicon Mac: the greedy-tour team 0.3–0.7 ms for the whole team;
  `joint_planner` 13 ms on average, nearly all of it in re-plans (1000 search iterations, 1–2 s
  each, every 2 min and after every dock event).
- An average message is about 2 kB on `large` (status broadcasts and bookings). The largest is
  the belief map a landed UAV sends the UGV: 3 layers of 200 × 200 float32 cells, 480 kB. It goes
  to a UGV a few metres away, but a real link would want it compressed or sent as a diff.
