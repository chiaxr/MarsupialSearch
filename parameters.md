# Controller parameters

Every tunable setting the controllers take (the `controller_params` of an experiment file), with
its current default, what it does and the evidence for it. The focus is the scout team
`{ugv0: ugv_timed_route, uav0: uav_near_scout, uav1: uav_far_scout}`; the greedy team and
`joint_planner` share most of these. `configs/example.yaml` lists every key with its default, and
`controllers.md` explains each mechanism (its *Tried and removed* section records what was cut
and why).

The last sections (from *Mission settings* on) cover the models behind the deployment inputs of
`interfaces.md`: how the occlusion map, visibility split, look-alike density and detector
calibration become the planners' `layer_fractions`, `detection` and `sightings`.

**Size.** The scout team's YAML takes **66 settings** under 41 distinct names: the UGV policy
takes 31, the near scout 19 and the far scout 16. Before the trim it took 111 under 69 names.

## Defaults in use

- **Teams.** `DEFAULT_TEAM` (a robot with no policy named) is `ugv_timed_route` with two
  `uav_greedy_tour` UAVs; the scripts' default `teams` are `joint_planner` and that team. The
  scout configs (`small_car_scout`, `small_car_verify`, `large_car_mismatch`,
  `large_car_unmapped`) add the scout team. `ugv_ctp_route` is `ugv_timed_route` with
  `road_planner: ctp`.
- **Overrides in the shipped configs.** Every config runs on the code defaults below, except
  `small_car_cutoff.yaml` and `small_hiker_occluded.yaml`, which set `ugv_ctp_route:
  {max_cutoff_fraction: 0.1}` to match their `road_cutoff_fraction`.
- **On by default:** relaying, the messenger, pursuing sightings, verifying from the air (only
  acts with `sim.confirm_by`), the frontier reward (`frontier_length_m: 250`) and UAV frontier
  tracing (`trace_frontiers_m: 150`, both scouts and the greedy UAVs, including the near scout's
  blockage calls).
- **Off by default:** UGV frontier tracing, the CTP road planner and its options, landing only
  where the CTP plan is safe (`max_landing_risk`).
- **Frontier settings act only where roads are missing from the map.** With no road missing
  there are no frontiers, so they change nothing on `small_car`, `large_car`, `small_hiker`.

**Columns.** *Who* is the policy that reads it: U = `ugv_timed_route`, N = `uav_near_scout`, F =
`uav_far_scout`. *Evidence* is a measured result (paired by map; ± is the standard error) or,
marked *untested*, a judgement from the setting's role.

## Shared search settings (`SearchConfig`, `SortieConfig`)

| param | default | who | use | evidence |
|---|---|---|---|---|
| `uav_reserve_fraction` | 0.10 | U N F | energy a UAV keeps at landing; sets the landing spacing. A UAV drops the rest of its tour below half of it | **High** (safety and pacing). U, N and F must agree |
| `belief_distance_offset_m` | 100 | U N F | the next road node or tour node scores belief / (distance + offset) | **Med–High**, untested |
| `lead_pursue_p`, `lead_drop_p` | 0.5, 0.1 | U | start and stop pursuing an uncertain sighting | matters only with false alarms; untested |
| `rendezvous_slack_s` | 90 | N F (U with CTP) | hover a UAV budgets at each landing beyond the dock itself: a margin for a late UGV and room for it to divert | Med, untested (was 60 + 30 s hover margin) |
| `frontier_length_m` | **250** | U N F | a found road node no robot has looked at scores this much road's target chance | `large_car_unmapped`: −28 ± 12 min for the scouts alone, −53 ± 17 with UAV tracing. `large_car_mismatch`: +5.4 ± 4.0 with tracing |

## Dock booking and comms (`DockBookingConfig`, `BookingUavConfig`)

| param | default | who | use | evidence |
|---|---|---|---|---|
| `slot_s` | 0 (auto) | U F | landing-spacing override (0: one UAV flight / number of UAVs) | Low |
| `stop_margin_s` | 3 | U N F | padding on each landing and take-off stop | Low |
| `relay_period_s` | 5 | U N F | relay a status to a neighbour whose copy is this much older; also how often a plan or a belief sync is re-sent | Low |
| `stale_s` | 10 | U N F | another robot's status older than this: out of touch | Low |
| `plan_lead_s` | 30 | N F | book a sortie this long before its take-off | Low–Med, untested |
| `dock_retry_s` | 3 | N F | wait after a rejected or aborted landing | Low |
| `max_landing_risk` | 1.0 | N F | land only where the CTP plan gives at least 1 − this chance of no long detour (1: anywhere) | needs `ugv_ctp_route`; halves UAVs lost but costs 17 min |
| `trace_frontiers_m` | **150** | N F | in flight, detour to the nearest frontier within this distance; on a near scout's blockage call, its tour also takes in the frontiers this close to the cut-off roads | `large_car_unmapped`: −41 ± 20 min for the scouts alone. On calls, against the old `trace_roads` with the same settings: −12.5 ± 6.9 min (`large_car_mismatch`) |

## UGV (`ugv_timed_route`, `ugv_ctp_route`)

| param | default | use | evidence |
|---|---|---|---|
| `route_horizon_s` | 0 (auto) | how far ahead the route is kept planned (0: one slot per UAV, plus one, plus a full UAV flight) | Low |
| `route_replan_s` | 60 | re-plan the unpromised part of the route this often | Med, untested |
| `max_late_s` | 120 | give up on a UAV this long past its landing time and slack | Low (safety) |
| `recover_gain_s` | 60 | after a re-route, move a late landing if it lands the UAV this much sooner | Low–Med, untested |
| `call_radius_m` | 250 | call the near scout for road nodes within 2× this by road that a blockage puts 0.8× this further away, or cuts off | Med, untested |
| `call_min_belief` | 0.005 | ... if the belief round them reaches this (round nodes out of reach: twice) | Med, untested |
| `call_timeout_s` | 15 | a called scout with no landing booked by then stays docked | Low |
| `verify` | true | a sighting the UGV cannot reach is verified from the air (needs `sim.confirm_by`) | only acts with `confirm_by` |
| `verify_radius_m`, `verify_detour_m` | 500, 300 | call the verifier from where the UGV is, if this close, once a blockage makes the drive this much longer | only with `confirm_by`; untested |
| `pursue_passes` | 3 | passes at a sighting a look may miss (`sim.confirm_test: sighting`) | Low |
| `road_planner` | optimistic | `optimistic` (shortest paths on the known map) or `ctp` (Canadian Traveller's Problem) | CTP: −3.5 to −4.8 min with cut-offs, about 0 otherwise |
| `ctp_samples`, `ctp_reuse_s` | 16, 60 | CTP: blockage scenarios per decision, and how long a planned way is re-used | Low |
| `ctp_search_legs`, `ctp_belief_weight` | false, 1.0 | CTP on the search route's legs too | **None** (+0.1 and +2.8 min); candidates to delete |
| `block_prior`, `block_prior_weight` | 0.05, 20 | CTP: prior share of road nodes blocked, worth this many road nodes seen | Med for CTP |
| `max_cutoff_fraction` | 0 | CTP: blockages cut off at most this share of the mapped road nodes (match the scenario's `road_cutoff_fraction`) | set in the cut-off configs |
| `trace_frontiers_m` | 0 (off) | drive to the nearest frontier this far by road, if no UAV waits past `trace_slack_share` of its slack | −31 ± 17 min alone for the scouts, −4 ± 8 on top of the reward and UAV tracing (which are now on) |
| `trace_slack_share` | 0.5 | UGV tracing delays a landing by at most this share of the UAV's slack | 1.0 ran a UAV flat once in 40 missions |

Derived in code: the call's reach and gain (2× and 0.8× `call_radius_m`), and when the roads in
reach are covered, the radius the UGV relocates within (a disc the size of one full sortie's
sweep, about 700 m).

## Near scout (`uav_near_scout`)

| param | default | use | evidence |
|---|---|---|---|
| `scout_min_s`, `scout_max_s` | 60, 600 | on a call, fly at least this long, and judge cover against the longest tour landing within this | Low–Med, untested |
| `cover_fraction` | 0.9 | land at the first stop by which the tour sweeps this share of what the longest would | Low–Med, untested. Calls fly a median 225 s (small) and 433 s (large) of a 1200 s battery, hovering 1 % of it |
| `nearby_m` | 300 | making room: search UAV-grid nodes this close to the UGV's route until it lands back (a leash: about 30 s of flight) | With rendezvous points, no leash against 300 m: +0.09 ± 0.06 min (`small_car_scout`, 20 maps), −1.4 ± 1.9 (`large_car_mismatch`, 20), +9.0 ± 6.0 (`large_car_partial`, 10). Without it, 60–71 % of making-room tours go past 300 m (median 450 m, p90 1.5–2.2 km), so it binds, but no gain shown either way |
| `deliver_wait_s` | 180 | a messenger's landing leaves it this long to wait for the UAV it was sent to | Low |

Derived in code: on a blockage call it searches UAV-grid nodes within the UGV's sensor range plus
its own (55 + 20 = 75 m) of the cut-off road nodes, every node whose look overlaps the strip the UGV
would have searched. It sets the strip's width; the call's reach (500 m by road) sets how far past
the blockage it goes. (Was `scout_radius_m`; 150 m: −5.3 ± 3.8 min on 10 large maps, +0.0 ± 0.4 on
20 small; 300 m: −3.3 ± 3.2 and −0.4 ± 0.4: leans faster, not significant.)

## Far scout (`uav_far_scout`)

| param | default | use | evidence |
|---|---|---|---|
| `near_ugv_route_m`, `near_ugv_route_weight` | 300, 0.25 | belief near the UGV's route during a sortie counts this much on the route, rising to full at this distance (0: off) | **High**: −13.5 ± 8.0 min (30 large maps), −1.5 ± 1.4 (10 small) |

## `joint_planner` (the centralised oracle)

It takes the shared search and dock settings (`slot_s`, `relay_period_s` and `stale_s` unused),
plus `horizon_s` 2700, `replan_s` 120, `iterations` 1000, `anneal_t0` 0.002,
`sighting_delay_weight` 1.0, `insert_radius_m` 400, `verify` true, `pursue_passes` 3, `seed` 0.
The frontier reward default (250) applies to its planner too; it was not measured with it.

## Accepted but never read by that policy

- **Both scouts and the greedy UAVs:** `lead_pursue_p`, `lead_drop_p`.
- **Near scout:** `slot_s` (it lands where the dock is free).
- **UGV:** `rendezvous_slack_s`, unless the CTP planner is on.

The config classes inherit from one shared base, so every policy accepts these keys.

## Mission settings (`MissionSetup`)

| setting | default | use |
|---|---|---|
| `confirmers` | the UGV | robots whose detection ends the mission |
| `confirm_test` | `sighting` for deployment (`range` in the simulator) | a confirmer ends the mission when it sights the target, so its misses count; a missed confirmation pass is retried up to `pursue_passes` times |
| `use_scores` (`SightingModel`) | true | weigh each sighting's score, or only that it was made |
| `cue` (`SightingModel`) | false | treat sightings as places to check, not as evidence |

The controller-side priors are in the tables above: the CTP blockage prior (`block_prior`,
`block_prior_weight`, `max_cutoff_fraction`) and the sighting thresholds (`lead_pursue_p`,
`lead_drop_p`).

## Occlusion model

Turns the occlusion map and visibility split (`interfaces.md` §1.1) into `layer_fractions` and
per-robot `detection` maps, and the online occlusion reports (§2.1) into `p_detect` and `hidden`.
The model is fixed for now: changing it means changing the builders, not the interface. The
split's shares map to the layers as ground only → `GROUND`, air only → `AERIAL`, both → `SHARED`.

| param | group | default | use |
|---|---|---|---|
| `air_p` ($a$) | target class | car 1, hiker 0.8 | per-look factor from the air |
| `ground_p` ($g$) | target class | 1 | per-look factor from the ground |
| `viewpoint` | `SensorSpec` | UAV `air`, UGV `ground` | which rules below apply |
| `layer_p()` ($p_l$) | `SensorSpec` | 1 on visible layers, 0 otherwise | the sensor's own per-look detection probability |
| `ground_veg_occlusion` ($k$) | `SensorSpec` | 0.3 | from the ground, the share of tree occlusion that still hides a look |
| recall $r_T$ | detector calibration | 0.9 (1 for robots that never sight falsely) | the detector's recall on the target |

Rules by occluder type, with $o$ the occlusion degree:

| | `tree` | `building` | `other` |
|---|---|---|---|
| What $o$ is | permanent: share of the cell under the occluder | per look: how often a look from the air misses the street floor | as `tree` |
| Seen from the air beneath it ($v_{\text{air}}$) | 0 | $1 - o$ | 0 |
| Seen from the ground past it ($v_{\text{ground}}$) | $1 - k\,o$ | 1 | 1 |
| Road node made out from the air | $1 - o$ | $1 - o$ | $1 - o$ |

`other` (bridges, awnings, tarps) is a placeholder; nothing in the code uses it yet.

**Layer fractions**, with $s$ the split for the cell's type. For `tree` and `other`:

$$\lambda_{\text{SHARED}} = (1 - o) + o\,s_{\text{both}}, \quad \lambda_{\text{AERIAL}} = o\,s_{\text{air}}, \quad \lambda_{\text{GROUND}} = o\,s_{\text{ground}}$$

For `building`, the split directly: $\lambda = (s_{\text{both}}, s_{\text{air}}, s_{\text{ground}})$.
Building occlusion is per look, not permanent, so UAV passes gradually clear street level.

**Detection maps.** From the air:

$$d_{\text{SHARED}} = d_{\text{AERIAL}} = p\,a\,r_T, \quad d_{\text{GROUND}} = p\,a\,r_T\,v_{\text{air}}$$

From the ground, on `SHARED` and `GROUND` ($d_{\text{AERIAL}} = 0$): $d_l = p_l\,g\,v_{\text{ground}}$.

Online, the same rules give `p_detect` from a report's $\hat o$ and type; cells with `valid` false use the prior occlusion map.
From the air a road node is `hidden` when its cell's $\hat o$ (the prior $o$ without a report) is
over `hidden_max_degree`, set in calibration, or `valid` is false, or the VLM lists it as hidden.
From the ground a node is always made out unless the VLM lists it.

**Builders.** `layer_fractions`, `detection_map`, `road_detection_map` and `road_observability` in
`marsupial_search/interface/maps.py`. The simulator's generator draws tree cover (`canopy`) and
street canyons (`canyon`), and `sim.visibility.occlusion_map` turns them into the scenario's
occlusion map once (tree $o$ = canopy; building $o = 1 - \min(1, 1/(2\,\text{canyon}))$). Its target
classes are `TARGET_CLASSES`, and $k$ is each sensor's `SensorSpec.ground_veg_occlusion`.

## Detector calibration placeholders

The defaults in code, per robot that may sight falsely and per target class. Measure them for the
real detector.

| param | default | use |
|---|---|---|
| `sigma_m` | 15 m | sighting position error, std per axis |
| `scores.threshold`, `scores.noise` | 0, 1 | a sighting is reported when its score clears the threshold; look-to-look noise |
| `scores.target` | 1.28 | target's mean score; recall $r_T = \Phi((\mu_T - \text{threshold})/\text{noise}) = 0.9$ |
| `scores.decoy`, `decoy_spread` | 0.5, 0.5 | look-alikes' mean scores; sets the decoy recall $r_D$ |
| `scores.clutter`, `clutter_spread` | −1, 0.5 | clutter's scores (shadows, glints) |
| clutter rate | 0.5 per km² per look | transient false sightings that clear the threshold |

## False-sighting model (`SightingModel`)

Built per robot from the look-alike density $\rho$ (`interfaces.md` §1.1), the calibration and the
derived maps ($\lambda$, $d$). Per cell, per m² per look:

$$\text{inView}_c = \frac{\sum_l \lambda_{l,c}\, d_{l,c}}{r_T}, \quad \text{decoys}_c = \rho_c\,\text{inView}_c\,r_D, \quad \text{false\_alarms}_c = \text{clutter}_c + \text{decoys}_c$$

`checkable` (cue mode only) marks where a robot that never sights falsely can detect the target.
The builder is `sighting_model` in `marsupial_search/interface/maps.py`. A zero density
and zero clutter means no `SightingModel`: the robot's sightings count as certain.

### Look-alike density from the prior

If the target is a typical member of its look-alike class (a sought car is parked where cars
park), look-alikes are spread like the prior less its uniform floor $\pi_0$:

$$\rho_c = \rho_{\text{hot}} \cdot \frac{\max(\pi_c - \pi_0,\ 0)}{\pi_{\text{hot}} - \pi_0}$$

with $\pi_{\text{hot}}$ the prior in its high areas (a high quantile) and $\rho_{\text{hot}}$ a
physical density there (a full lot holds about one car per 25 m², times its occupancy). The prior
gives the shape, not the scale; $\rho_{\text{hot}}$ has to be supplied. Where look-alikes dominate,
a sighting's weight then barely depends on the prior, since more look-alikes cancel a higher prior.

It fails when the prior holds more than look-alikes (a last-known position), when the target is a
rare member of its class (scale $\rho_{\text{hot}}$ by that share), or when look-alikes sit where
the target cannot be (prior zero there). The alternative is to count look-alikes in orthoimagery
with a detector.

## Changes since the first inventory (2026-11-24)

- **Merged:** `hover_margin_s` into `rendezvous_slack_s` (now 90 s); `sync_resend_s` and
  `route_resend_s` into `relay_period_s`; `partner_stale_s` and `uav_stale_s` into `stale_s`.
- **Always on (switch removed):** `pursue_sightings`, `fill_tours`, `relay`, `messenger`.
- **Derived or tied:** `abort_reserve_fraction` (half of `uav_reserve_fraction`), `call_reach_m`
  and `call_gain_m` (2× and 0.8× `call_radius_m`), `pocket_weight` (folded in as "counts
  twice"), `relocation_radius_m` (one sortie's sweep).
- **Deleted:** `seek_ugv`; the far scout's 12 recon options and `confirm_scale_s`;
  `belief_radius_m`; `trace_roads` and `trace_radius_m` (a blockage call uses frontier tracing).
- **Renamed:** `near_route_*` to `near_ugv_route_*`.
- **Derived (later):** `scout_radius_m`, the UGV's sensor range plus the near scout's (75 m in every
  config with a near scout).
- **Defaults changed:** `frontier_length_m` 0 → 250 and the UAVs' `trace_frontiers_m` 0 → 150.

## Still open

- `ctp_search_legs` and `ctp_belief_weight` showed no gain and could go.
- `nearby_m`: it binds on most making-room sorties, but removing it showed no significant change
  (leaning slower on `large_car_partial`); more large maps would settle whether to keep it.
- UGV tracing (`trace_frontiers_m`, `trace_slack_share`) adds little on top of the reward and UAV
  tracing, which are now on; a candidate to delete.
- Timers and margins (`stop_margin_s`, `dock_retry_s`, `call_timeout_s`, `max_late_s`,
  `deliver_wait_s`, `plan_lead_s`, `recover_gain_s`) and the auto overrides (`slot_s`,
  `route_horizon_s`) could become constants; none has been swept.
