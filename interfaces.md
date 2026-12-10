# Interfaces

Module interfaces for the marsupial robot team, both inter-module and inter-robot:

- **Offline inputs** (§1), once at mission start: the environment prior, detector calibration and
  platform specs.
- **Online inputs** (§2), every step: target, occlusion and road reports from perception, and
  robot state from each robot's autonomy stack.
- **Outputs** (§3): commands to each robot's autonomy stack, and radio messages between robots.

The controller types are in `marsupial_search/core/messages.py`; the offline inputs of §1.1–1.2
(occlusion map, visibility split, target class, detector calibration, site inputs) in
`marsupial_search/interface/inputs.py`. Controller settings, and the models that turn
these inputs into the planners' internal maps, are in [parameters.md](parameters.md).

```mermaid
flowchart TB
    subgraph OFF["Offline, before the mission"]
        direction LR
        SRC["Imagery, OSM roads,<br/>supplied graphs"] --> MOD["VLM / SAM 3,<br/>map edits"]
        MOD --> PRIOR[["Environment prior §1.1"]]
        CAL[["Detector calibration §1.2"]]
        SPEC[["Platform specs §1.3"]]
        CAL ~~~ SPEC
    end

    subgraph ON["Online, every step"]
        ROBOTS["Robot autonomy stacks<br/>UGV + 2 UAVs"] -->|images, pose| PERC["Perception<br/>detector, VLM"]
        PERC --> REP[["Reports §2.1–2.2<br/>targets, occlusion, roads"]]
        ROBOTS --> STATE[["State and events §2.3"]]
        CTRL["Search controllers<br/>one per robot"]
        REP --> CTRL
        STATE --> CTRL
        CTRL --> CMD[["Commands §3"]]
        CMD --> ROBOTS
        CTRL -.->|radio between robots| CTRL
    end

    OFF -->|once| CTRL
```

Double-bordered boxes are the interfaces in this document. One controller runs on each robot and
learns about the others only by radio. No VLM runs online yet; VLMs and SAM 3 are used offline for
the prior and road checks.

---

## 1. Offline inputs (once, at mission start)

Grid arrays are `(H, W)`, indexed `[row, col]` with rows along $+y$ and columns along $+x$;
positions are in metres in the map frame (`GridSpec`: origin, resolution, shape).

### 1.1 Environment prior (estimated offline from imagery / OSM / VLMs)

| Input | Field | Description | Source |
|---|---|---|---|
| Target belief | `prior` | $P(\text{target in cell})$ for target class(es) (§4).<br>`(H, W)` float, $\ge 0$ | Map prior or semantic label masks for the target class (e.g. car → road, parking, urban) |
| Visibility split | (input to `layer_fractions`; [parameters.md](parameters.md#occlusion-model)) | Where a target that is in among the occluder can be seen from. Not per cell. This is where the target can be seen from at all, not a per-look detection probability (those are derived; [parameters.md](parameters.md#occlusion-model)).<br><br>One tuple per target class and occluder type, summing to 1:<br>$s_{\text{ground}}$: float. From the ground only (under trees, at street level)<br>$s_{\text{air}}$: float. From the air only (on a roof)<br>$s_{\text{both}}$: float. From both | Judgement or data on the target class. Defaults: `tree` $(1, 0, 0)$ for every class; `building` car $(1, 0, 0)$, hiker $(0.8, 0.2, 0)$; `other` $(1, 0, 0)$ |
| Occlusion map | (input to `layer_fractions`, `detection`; [parameters.md](parameters.md#occlusion-model)) | Whether there is occlusion in the cell, how much, and of what type (one type per cell). Not specific to a target class or robot.<br><br> `(H, W, 2)`, with layers`degree` and `occlusion_type`.<br>`degree`: float in $[0, 1]$. The degree $o$, by their type. `tree` and `other`: the share of the cell's ground under the occluder; `building`: the share of the street floor hidden from a look from above. Open ground is `tree` or `other` with $o = 0$<br>`occlusion_type`: enum (`tree`, `building`, `other`). The occluder type | Tree cover from imagery (NDVI, or excess green without NIR) or OSM tree tags. For `building` cells, from a 3D city models with building height, possibly considering sensor incidence angles and building heights. |
| UGV traversability graph | `graphs[RobotType.UGV]` | Road map on which the UGV may drive. <br><br>`TraversabilityGraph`:<br>`positions`: `(N, 2)` float (m). Node positions<br>`edges`: `(E, 2)` int. Node-id pairs (symmetric)<br>`blocked`: `(N,)` bool. Blocked nodes keep their index but lose their edges<br>`rendezvous`: `(N,)` bool. Nodes where a UAV can land and take off (open ground) | OSM roads (`roads.geojson`) or a supplied waypoint graph, plus `edits.geojson`. Rendezvous flags are optional: if not provided, generated from the occlusion map |
| UAV traversability graph<br>(optional) | `graphs[RobotType.UAV]` | Square grid that UAV tours are planned on, spaced $\sqrt{2}\times$ the smallest UAV sensor range.<br><br>`TraversabilityGraph`, as per above | If not provided, generated based on UAV sensor footprint and no-fly-zones (`uav_grid_spacing`) |
| Look-alike density<br>(optional) | (input to `sightings`; [parameters.md](parameters.md#false-sighting-model-sightingmodel)) | Density of persistent things a high UAV may mistake for the target: parked cars for a car, rocks and people for a hiker. Specific to the target class.<br><br>`(H, W)` float, look-alikes per m² | Derive it from the prior ([parameters.md](parameters.md#look-alike-density-from-the-prior)) or count look-alikes in imagery. Defaults to 0, i.e. no look-alikes. |

The planners do not read the occlusion map, visibility split or density directly. They are turned
into per-layer detection maps and a false-sighting model; see [parameters.md](parameters.md#occlusion-model).

### 1.2 Detector calibration

Needed for each detector that may sight falsely (a UAV flying high), per target class. Measure it
on the real detector. Sightings reported with `detected` true (§2.1) need none: they are taken as
certain, so their acceptance test needs its own false-positive check.

| Input | Meaning |
|---|---|
| Position error `sigma_m` | Std per axis of a sighting's position (m) |
| Score model (`SightingScores`) | Reporting threshold, look-to-look score noise, and the mean score of the target, of look-alikes and of clutter. Sets the recall on each |
| Clutter rate | Transient false sightings (shadows, glints) per m² per look, per cell or terrain class |

### 1.3 Platform specs

| Input | Meaning |
|---|---|
| Robots (`RobotSpec`) | Per robot: type (UGV or UAV), speed, battery capacity and power use (idle, per metre), sensor range and viewpoint (air or ground) |
| Dock (`DockingSpec`) | Dock, undock and battery-swap times; landing tolerance; whether the UGV may move during a swap; whether UAVs land only at rendezvous nodes |
| Radio (`radio_range_m`) | Link range per robot type |
| Control period (`dt`) | Seconds between controller steps |

---

## 2. Online inputs (every step)

Perception sends one report per robot per step, covering the cells and road nodes that came into
view. Each controller gets its own robot's reports and its radio inbox.

### 2.1 Target reports (`LocalBeliefUpdate`)

| Input | Field | Description | Source |
|---|---|---|---|
| Header | `robot_id`, `robot_type`, `time` | Who looked, and when.<br><br>`robot_id`: `str`<br>`robot_type`: `RobotType` (`UGV`, `UAV`)<br>`time`: float (s) | Robot autonomy stack |
| Target sightings | `sightings` | One per object made out in this look, each reported once (track objects across frames). <br><br>List of `(x, y, score, detected)`:<br>`x`, `y`: float (m). The bounding box centre projected onto the ground, in the map frame<br>`score`: float. The box's class confidence (e.g. its logit) on the calibrated scale (§1.2); a box is reported when it clears the threshold<br>`detected`: bool. True if the sighting is certain, which pins the target there; false if it may be a look-alike or clutter, so the belief weighs it by its score | Object detector. `detected` from a verification step: a UGV close-up, or a low UAV pass with a VLM check |
| Occlusion report<br>(optional) | `occlusion` | The occlusion seen in this look, per cell. The adapter turns it into the look's detection probability per layer ([parameters.md](parameters.md#occlusion-model)). If omitted, every cell in view falls back on the prior occlusion map, as if all were `valid` false. The cells newly in view come from the robot's pose and sensor range, not from the window.<br><br> `(row0, col0, grid)`:<br>`row0`, `col0`: int. Top-left cell on the global grid of the window the report covers<br>`grid`: `(h, w, 3)`. The window's cells, with layers:<br>&nbsp;&nbsp;`degree`: float in $[0, 1]$. $\hat o$, as in the occlusion map (§1.1)<br>&nbsp;&nbsp;`occlusion_type`: enum (`tree`, `building`, `other`)<br>&nbsp;&nbsp;`valid`: bool. False if the cell is uncertain; it then falls back on the prior occlusion map | VLM, per queried cell or patch; the window placed on the grid from the robot's pose |

### 2.2 Road reports (to `TraversabilityUpdate`)

The VLM reports road geometry and does not keep track of node ids. It names nodes already in the prior map by the ids, and refers to new nodes by keys local to the report. The controller module assigns the global ids, and associates reported nodes by position to ones in the prior map or those previously reported (by self or other robots).

| Input | Field | Description | Source |
|---|---|---|---|
| Header | `robot_id`, `time`, `graph` | Who saw it, when, and which graph it refers to.<br>`robot_id`: `str`<br>`time`: float (s)<br>`graph`: `RobotType`, always `UGV` | Robot autonomy stack |
| Blocked nodes | `blocked` | Nodes a vehicle cannot pass, on the map or new.<br>List of node refs: an int id for a node already on the map, or the `str` key of a node in `new_nodes` | VLM: can a vehicle pass this node? |
| New nodes | `new_nodes` | Drivable road missing from the map. Should include predicted nodes beyond the sensor range (otherwise the newly added node may already be considered visited just by observing it). A node within a radius of a known node is taken to be that node.<br>Dict of {`str` local key → `(x, y)` float (m)}; keys need only be unique within this report | VLM or road segmentation: drivable ground not on the map |
| New edges | `new_edges` | Each new node's edges, to other new nodes or to nodes on the map.<br>List of `(u, v)` pairs of node refs: an int id for a node already on the map, or the `str` key of a node in `new_nodes` | As above: where the new road leads |
| New rendezvous | `rendezvous` | New nodes where a UAV can land and take off.<br>List of `str` local keys (new nodes only) | VLM: landing-zone check |
| Hidden nodes<br>(optional) | `hidden` | Nodes in range whose traversability could not be determined based on this look. A node in range that is not reported hidden counts as observed to be traversable.<br>List of node refs: an int id for a node already on the map, or the `str` key of a node in `new_nodes` | Optional, VLM's road check: nodes where it could not see the road surface (vehicles parked over it, smoke, shadow, glare, image edge) |

Prior-map rendezvous flags are not re-checked online.

### 2.3 Robot state and events (from each robot's autonomy stack)

| Message | Content |
|---|---|
| `RobotState` | Position, mode (active, docking, docked, undocking, depleted), energy, graph node and path progress, which UAV is docked on which UGV |
| `Event` | Required: dock and undock started, done, aborted. Optional: path blocked, command rejected, battery depleted |

Ending the mission once the target is confirmed is up to mission supervision.

---

## 3. Outputs (commands)

Each controller returns one command per step, or a motion command plus radio messages.

| Command | Meaning |
|---|---|
| `FollowPath(nodes)` | UGV: drive along graph nodes, starting at or next to the current node |
| `GoToPoint(xy)` | UAV: fly to a point |
| `Hold` | Stop (UAV: hover) |
| `Dock(ugv_id)` | UAV: land on the UGV (within tolerance, UGV stopped, dock free, at a rendezvous node) |
| `Undock` | UAV: take off once the swap is done and the UGV is stopped |
| `Transmit(topic, payload, to)` | Radio broadcast or unicast, no acknowledgement. Encoded with the radio codec (§3.1) |

### 3.1 Radio messages

**Wire format** (`MsgpackCodec`, `marsupial_search/core/radio.py`): one version byte (1), then
[msgpack](https://msgpack.org). `None`, bool, int (64-bit), float (64-bit), str, bytes, lists and
maps (str or int keys) are msgpack's own. The rest are msgpack extension types whose data is
itself msgpack:

| Ext code | Type | Data |
|---|---|---|
| 1 | tuple | array of the items |
| 2 | numpy array | `[dtype, shape, bytes]`: numpy type string (`"<f4"`, `"<f8"`, `"<i8"`, `"\|b1"`), shape, C-order little-endian buffer |
| 3 | registered dataclass | `[name, {field: value}]` |
| 4 | registered enum | `[name, value]` |
| 5 | numpy scalar | `[dtype, bytes]` |

Registered types: `LocalBeliefUpdate`, `SightingEvent`, `RobotType`, `RobotMode`, `Layer` (core)
and `Booking` (`controllers/dock_booking.py`). A policy that sends its own types registers them
(`register_payload_type`). Anything else is refused on sending, and a receiver builds only
registered types: a message cannot run code.

**Topics** (`controllers/dock_booking.py`, `controllers/ugv_timed_route.py`):

| Topic | From → to | Payload |
|---|---|---|
| `status` | every robot → all, every step | `type` (`"ugv"`/`"uav"`), `pos` (x, y), `mode` (`RobotMode` value), `energy`, `energy_fraction`, `visited` [node ids reached this step], `updates` [`LocalBeliefUpdate` this step], `sighting` (x, y) or `None` (the certain sighting), `done` bool, `clock` {robot: time} (relay versions held); optional: `map` (road changes: `blocked` [ids], `new_nodes` {id: (x, y)}, `new_edges` [(a, b)], `rendezvous` [ids]), `hidden` [ids], `relay` {robot: (time, status without `updates`, `visited`, `clock`, `relay`)}.<br>UAV adds `home` (UGV id), `phase`, `standby` (optional), `free` (x, y, time, spare energy) during a sortie.<br>UGV adds `stationary`, `holding` ({`uav`, `kind`} or `None`), and `plan` when it changed or every `relay_period_s`: route `version`, `cur`, `nodes`, `arrive`, `pin`, `last_land`, `queue` (accepted bookings), `takeoffs` {uav: (idx, time)}, `calls`, `lost`, `standby`, `free_from`, `busy`, and optionally `map`, `rv`, `handover`, `detour` (`TimedRouteUgv._plan_payload`) |
| `book` | UAV → its UGV | `Booking`: `uav`, `plan_id`, `version`, `land_idx`, `t_land`, `e_land`, `slack_s`, `tour` |
| `sync` | docked UAV → UGV, and UGV → UAV as the reply | `mass` (float32 `(N_LAYERS, H, W)`, what is left after looks), `sighting` (x, y) or `None`; optional `events` [`SightingEvent`], `checked` (float32, cue mode); the UGV's reply adds `ack` (the UAV's send time) |

---

## 4. Scale of the prior

- **One target:** normalise `prior` to sum to 1. The scale does not change decisions, but all
  robots must use the same one.
- **Several targets or classes:** read the prior as an intensity (expected targets per cell), one
  map per class with its own calibration. The scale then matters for sightings, stop rules and
  class weights. Not implemented yet.
- **"Maybe no target"** is not supported: a prior summing to less than 1 is renormalised.

---

## 5. Gaps

- **Occlusion reports act per look, not on the map.** The `occlusion` field (§2.1) sets how much
  that one look counts, and which road nodes it marks hidden. It does not update the prior
  occlusion map, so the next look without a report falls back on the prior again. Nor does it
  change how much of a cell's belief sits under trees: that split is fixed at start. So a UAV's
  tree-occlusion report has no effect, and a prior that underestimates tree cover lets UAV passes
  clear belief that is really hidden.
- **The prior and visibility split are fixed at start.** Semantics seen mid-mission (an unmapped
  parking lot, say) do not change the target belief's prior.
- **Blockages are per node, binary and permanent.** No edge blockages, partial passability or
  traversal costs.
- **The planners trust their calibration.** An overconfident occlusion report, prior occlusion map
  or detector calibration clears ground too early or chases false sightings. Validate on the real
  detector first.
- **Offline VLM answers have been weak** (README §1.7). Benchmark any online semantic estimate
  before trusting it.
