# Controller parameters: the UGV + near scout + far scout team

An inventory of every tunable parameter the team `{ugv0: ugv_timed_route, uav0: uav_near_scout,
uav1: uav_far_scout}` sees (the `controller_params` of an experiment file), with its default, its
use, whether it matters, and whether it could be trimmed.

There are 69 distinct parameter names (73 counting the far scout's own copies of `block_prior`,
`block_prior_weight` and `max_cutoff_fraction`, and the UGV's own `trace_frontiers_m`). The team's
YAML exposes **111 settings**: the UGV policy takes 42, the near scout 31 and the far scout 38.
Much of that is inheritance: every policy accepts the shared `SearchConfig` / `SortieConfig`
fields, even ones it never reads. `configs/small_car_scout.yaml` sets no `controller_params`, so
the team runs entirely on the code defaults below.

**Status (2026-11-24).** The tables below are the inventory *before* the first trim. Since then:

- Merged: `hover_margin_s` into `rendezvous_slack_s` (now 90 s); `sync_resend_s` and
  `route_resend_s` into `relay_period_s`; `partner_stale_s` and `uav_stale_s` into `stale_s`.
- Hard-coded on: `pursue_sightings`, `fill_tours`, `relay`, `messenger`.
- Derived or tied: `abort_reserve_fraction` (half of `uav_reserve_fraction`); `call_reach_m` and
  `call_gain_m` (2 and 0.8 times `call_radius_m`); `pocket_weight` (folded in as "counts twice");
  `relocation_radius_m` (the radius of a disc one full sortie sweeps, about 700 m).
- Deleted: `seek_ugv`, the 12 far-scout recon options, `confirm_scale_s`, `belief_radius_m`,
  `trace_roads` and `trace_radius_m` (a blockage call now uses frontier tracing,
  `trace_frontiers_m`).
- Renamed: the far scout's `near_route_m`, `near_route_weight` to `near_ugv_route_m`,
  `near_ugv_route_weight`.

`controllers.md` (*Tried and removed*) records what each removed option did and why it went.

**Columns**

- **who**: the policy that reads it. U = `ugv_timed_route`, N = `uav_near_scout`, F = `uav_far_scout`.
- **active**: whether it changes behaviour at the defaults on `small_car_scout` (5 % blocked road
  nodes, 10 % unmapped, no false alarms, empty `sim.confirm_by`, `sim.confirm_test: range`).
- **importance**: effects are measured results recorded in `controllers.md`, `README.md` and the
  commit messages (paired by map). *Untested* means the grade is a judgement from the parameter's
  role in the code, not a measurement.
- **trim?**: *Keep*; *Merge* (with another parameter); *Constant* (fix in code); *Derive* (compute
  from other settings); *Hard-code on* (drop the switch, keep the behaviour); *Delete* (remove the
  option and its code).

## Shared search settings (accepted by all policies)

| param | default | who | use | active | importance | trim? |
|---|---|---|---|---|---|---|
| `uav_reserve_fraction` | 0.10 | U N F | energy left at landing; sets the landing spacing | yes | **High** (safety and pacing) | Keep. Make it one team-level setting, since U, N and F must agree |
| `hover_margin_s` | 30 | N F (U only with CTP) | extra hover budgeted at landing | yes | Med | **Merge** with `rendezvous_slack_s`. Every reader uses only their sum, so merging changes nothing |
| `rendezvous_slack_s` | 60 | N F (U only with CTP) | spare hover so the UGV can divert to a sighting | yes | Med | Merge (above) |
| `belief_radius_m` | 1500 | U | radius for picking the UGV's next road node | yes (does nothing on the 1.5 km small map) | Low, untested | Constant |
| `belief_distance_offset_m` | 100 | U N F | next node scored as belief / (distance + offset) | yes | **Med–High**, untested | Keep, or tie it to sensor range |
| `pursue_sightings` | true | U | UGV drives over to confirm sightings | yes | Core behaviour | Hard-code on |
| `lead_pursue_p`, `lead_drop_p` | 0.5, 0.1 | U | when to start and stop pursuing an uncertain sighting | no (only with false alarms) | Med with false alarms, untested | Keep |
| `relocation_radius_m` | 800 | U | when nearby roads are covered, drive to UAV belief within this radius | yes | Low, untested | Constant |
| `fill_tours` | true | N F | use the whole energy budget vs. only the best-rate part of the tour | yes | untested | Hard-code on |
| `frontier_length_m` | 0 | U N F | reward for found road nodes no robot has looked at | off | **High on unmapped maps** (−28 ± 12 min for the scouts at 250 m) | Keep; turn on for unmapped scenarios |

## Dock booking and comms

| param | default | who | use | active | importance | trim? |
|---|---|---|---|---|---|---|
| `slot_s` | 0 (auto) | U F | landing-spacing override | auto | Low | Delete the override |
| `stop_margin_s` | 3 | U N F | padding on each landing and take-off stop | yes | Low | Constant |
| `relay` | true | U N F | store-and-forward of robot status | yes | Med: −2.0 ± 1.0 min, UAVs lost 27 → 24; the messenger needs it | Hard-code on |
| `relay_period_s`, `sync_resend_s`, `route_resend_s` | 5 each | U N F | resend periods | yes | Low | **Merge** into one comms period |
| `partner_stale_s` (N F), `uav_stale_s` (U) | 10 each | U N F | the same idea from each side: out of touch after 10 s | yes | Low | **Merge** |
| `plan_lead_s` | 30 | N F | book the next sortie this long before take-off | yes | Low–Med, untested | Constant |
| `abort_reserve_fraction` | 0.05 | N F | energy level at which to abort the rest of a tour | yes | Low (safety) | Derive as `uav_reserve_fraction` / 2 |
| `dock_retry_s` | 3 | N F | wait after a rejected landing | yes | Low | Constant |
| `seek_ugv` | false | N F | out of touch: fly back along the route to find the UGV | off | **None**: saved no UAVs, +0.3 min | **Delete** |
| `max_landing_risk` | 1.0 | N F | land only on low-risk route stops (needs the CTP UGV) | no effect (optimistic UGV) | halves UAVs lost but costs 17 min | Keep only if CTP stays |
| `trace_frontiers_m` (UAV) | 0 | N (only while making room) F | in flight, detour to the nearest frontier | off | **High on unmapped maps** (−41 to −45 min for the scouts) | Keep; turn on for unmapped scenarios |

## UGV route (`ugv_timed_route`)

| param | default | use | active | importance | trim? |
|---|---|---|---|---|---|
| `route_horizon_s` | 0 (auto) | how far ahead the route is planned | auto | Low | Delete the override |
| `route_replan_s` | 60 | re-plan period | yes | Med, untested | Keep, sweep it |
| `max_late_s` | 120 | give up on a late UAV | yes | Low (safety) | Constant |
| `recover_gain_s` | 60 | move a late landing if it saves this much | yes | Low–Med, untested | Constant |
| `call_radius_m`, `call_reach_m`, `call_gain_m` | 250, 500, 200 | when a blockage justifies calling the near scout | yes | Med, untested | Six knobs for one decision (these three and the next three). Keep `call_radius_m` and `call_min_belief`; tie reach and gain to the radius |
| `call_min_belief`, `pocket_weight` | 0.005, 2 | belief threshold for a call, and extra weight on cut-off belief | yes | Med / Low | Keep the threshold; fold in `pocket_weight` |
| `call_timeout_s` | 15 | a called scout that hasn't booked a landing stays docked | yes | Low | Constant |
| `messenger` | true | send the near scout to a UAV that is out of touch | yes | **High**: UAVs lost 18 → 6 | Hard-code on |
| `verify`, `verify_radius_m`, `verify_detour_m` | true, 500, 300 | near scout verifies sightings the UGV can't reach | no (`confirm_by` is empty) | Med, only with `confirm_by` | Drop the switch (`confirm_by` already implies it); keep the two distances |
| `pursue_passes` | 3 | retries at a missed sighting | no (`confirm_test` is `range`) | Low | Constant |
| `road_planner` | optimistic | optimistic vs. CTP road planning | optimistic | CTP: −3.5 to −4.8 min with cut-offs, about 0 otherwise | Keep as an option |
| `ctp_samples`, `ctp_reuse_s` | 16, 60 | CTP sample count and path cache | no | Low | Constants |
| `ctp_search_legs`, `ctp_belief_weight` | false, 1.0 | CTP on the search legs too | no | **None** (+0.1, +2.8 min) | **Delete** |
| `block_prior`, `block_prior_weight`, `max_cutoff_fraction` | 0.05, 20, 0 | CTP blockage prior | no | Med for CTP | Keep if CTP stays; `max_cutoff_fraction` should come from the scenario |
| `trace_frontiers_m` (UGV), `trace_slack_share` | 0, 0.5 | UGV detours to follow found roads | off | −31 ± 17 min alone for the scouts, but only −4 ± 8 on top of UAV tracing plus the reward | Delete if UAV tracing is adopted |

## Near scout (`uav_near_scout`)

| param | default | use | importance | trim? |
|---|---|---|---|---|
| `scout_radius_m` | 75 | search radius around cut-off road nodes | Med, untested | Keep, or derive from sensor range |
| `scout_min_s`, `scout_max_s`, `cover_fraction` | 60, 600, 0.9 | when to land after a blockage call | Low–Med, untested | Three knobs for one decision; keep `cover_fraction` and `scout_max_s` |
| `trace_roads`, `trace_radius_m` | true, 200 | follow unmapped roads near the blockage | untested | Drop the switch |
| `nearby_m` | 300 | width of the search band along the route while making room | Med, untested | **Merge** with the far scout's `near_ugv_route_m` (also 300 m, the same idea) |
| `deliver_wait_s` | 180 | how long a messenger waits for the other UAV | Low | Constant |

## Far scout (`uav_far_scout`)

| param | default | use | importance | trim? |
|---|---|---|---|---|
| `near_ugv_route_m`, `near_ugv_route_weight` | 300, 0.25 | discount belief near the UGV's route | **High**: −13.5 ± 8.0 min (large), −1.5 ± 1.4 (small) | Keep |
| `recon_weight`, `recon_from_s`, `recon_to_s`, `recon_window`, `recon_react_s`, `recon_horizon_s`, `recon_mode`, `recon_floor`, `recon_belief_s`, and its own `block_prior`, `block_prior_weight`, `max_cutoff_fraction` | off (`recon_weight: 0`) | road reconnaissance (12 params) | **None** across 4 experiments | **Delete** |
| `confirm_scale_s` | 0 | discount belief by the UGV's drive to confirm a sighting there | **None** (+1.2 ± 12.1 min) | **Delete** |

## Accepted but never read by that policy

- **UGV:** `fill_tours`. Also `hover_margin_s` and `rendezvous_slack_s`, unless the CTP planner is
  on (it reads their sum for the per-stop `clear` probabilities). `configs/example.yaml` marks
  these two as "unused" for the UGV, which is not quite right with CTP.
- **Both scouts:** `belief_radius_m`, `pursue_sightings`, `lead_pursue_p`, `lead_drop_p`,
  `relocation_radius_m`.
- **Near scout:** `slot_s`.

The cause is that the config classes all inherit from one shared base. Splitting it removes these
keys without changing any behaviour.

## Where trimming lands

- **Delete, measured no gain (16):** the 12 recon options, `confirm_scale_s`, `seek_ugv`,
  `ctp_search_legs`, `ctp_belief_weight`.
- **Merge, no or almost no behaviour change (about 5):** hover margin with slack, the two stale
  timeouts, the three resend periods, `nearby_m` with `near_ugv_route_m`.
- **Fix as constants or derive (about 12):** `stop_margin_s`, the retry and timeout timers,
  `slot_s`, `route_horizon_s`, `plan_lead_s`, `abort_reserve_fraction`, `belief_radius_m`,
  `relocation_radius_m`, `max_late_s`, `recover_gain_s`, `pursue_passes`, `deliver_wait_s`,
  `ctp_samples`, `ctp_reuse_s`.
- **Hard-code on (6 switches):** `pursue_sightings`, `relay`, `messenger`, `fill_tours`,
  `trace_roads`, `verify`.
- **Result:** about 30 names remain, and each robot sees roughly 10–15 once the unread fields are
  hidden.

The parameters that matter, or are measured to matter:

- `uav_reserve_fraction`
- the merged landing slack (`hover_margin_s` + `rendezvous_slack_s`)
- `belief_distance_offset_m`
- `near_ugv_route_m` and `near_ugv_route_weight`
- `frontier_length_m` and `trace_frontiers_m`, on unmapped maps
- `call_min_belief` and `call_radius_m`
- `route_replan_s`
- `lead_pursue_p` and `lead_drop_p`, with false alarms
- the CTP prior (`block_prior`, `block_prior_weight`), if CTP stays

## Caveats

- The *Constant* and *Merge* calls for untested parameters are judgement. A one-at-a-time
  sensitivity sweep on `small_car_scout` before cutting them would confirm it. The 16 deletions
  already have measurements behind them.
- There are only three hard-coded constants in the controllers (`ctp.MIN_COST_FRACTION`,
  `belief.GATE_SIGMAS`, `belief.LIKENESS_POINTS`), so no further knobs are hiding in the code.
