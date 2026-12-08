# Controllers

How the controllers in `marsupial_search/controllers/` work. The interface they implement, and
how they are combined into teams, are in the [README](README.md#2-controllers).

| name | kind | for | idea | file |
|---|---|---|---|---|
| `ugv_timed_route` | policy | UGV | commits to a timed road route; UAVs book landings on it | `ugv_timed_route.py` |
| `ugv_ctp_route` | policy | UGV | `ugv_timed_route`, planning its way on the road as a Canadian Traveller's Problem (`road_planner: ctp`) | `ugv_timed_route.py`, `ctp.py` |
| `uav_greedy_tour` | policy | UAV | books the next landing slot on that route and flies a greedy tour to it | `uav_greedy_tour.py` |
| `uav_near_scout` | policy | UAV | flies low, on standby on the dock: the UGV calls it to make room for another UAV's landing, to scout a blocked node, as a messenger to a UAV out of touch, or to verify a sighting the UGV cannot reach | `uav_near_scout.py` |
| `uav_far_scout` | policy | UAV | flies high, searching the wider area on sorties it books itself (for now as `uav_greedy_tour`) | `uav_far_scout.py` |
| `joint_planner` | centralised **oracle** | the whole team | plans the UGV route, the dock schedule and both UAVs' tours jointly, over a horizon, with perfect information | `joint_planner.py` |

Shared building blocks: `common.py` (search settings, sensor footprints, pursuit paths),
`core/relay.py` (each robot's latest status passed on to robots out of its range; see the
[README](README.md#22-radio-messages)),
`sortie_planner.py` (UAV energy model, greedy road routes and chain tours), `dock_booking.py`
(the protocol the two policies speak) and `ctp.py` (road paths that weigh the risk of blockages
not yet seen).

**What they optimise.** All of them score a place by the same quantity: the target probability
(*belief*) still left inside a sensor footprint there, each layer weighted by the chance a look
detects it. The UGV sees the ground and shared layers; a UAV sees the aerial and shared layers,
and street level with probability `fleet.uav_ground_p_detect` (default 0; see
[Visibility layers](README.md#13-visibility-layers-urban-needs-both-robot-types)); a UAV at street
level (`fleet.uav_viewpoints`, e.g. the near scout) sees what the UGV sees. With occlusion that
chance is per cell as well as per layer: the simulator, which knows the canopy, the street
canyons and the target class, gives each robot its own (`MissionSetup.detection`), and the
planners weigh each cell's belief by it (`SortiePlanner.p_ugv` and `p_air` are per layer and
cell). The controllers never see the occlusion itself. Only the UGV can
end the mission, so a UAV sighting is worth something only once the UGV drives over to confirm it,
unless the near scout's own sighting ends it (`sim.confirm_by: [uav0]`): then it can verify a
sighting the UGV cannot reach (`ugv_timed_route`, *verifying a sighting*).

**Leads.** A UAV flying high may sight things that are not the target
([False sightings](README.md#13-visibility-layers-urban-needs-both-robot-types)): its sighting
raises the belief near it, by how rare false sightings are there and how much its detector score
is like the target's, and a pass that misses it lowers it again. A controller pursues one sighting
at a time (its *lead*, `common.Lead`: the one most likely to be the target), and only while the
belief makes the target likely near it (`BeliefMap.lead_chance`). With
`sim.sighting_belief.mode: cue` a sighting raises nothing: its chance is that it is still
unchecked, until the looks of robots that never sight wrongly have ruled out the target near it,
where they can detect it.

```mermaid
stateDiagram-v2
    state "In the belief only" as Belief
    state "Pursued (the lead)" as Lead
    state "Let go" as Spent
    state "Certain (a lead for good)" as Hard

    [*] --> Belief : sighted
    Belief --> Lead : chance near it ≥ lead_pursue_p (0.5)
    Lead --> Belief : looks that miss it bring it below lead_drop_p (0.1)
    Lead --> Spent : no try left (passes and verify flights made)
    Spent --> Belief : a new sighting near it
    [*] --> Hard : sighted by a robot that never sights wrongly
    Lead --> [*] : confirmed
    Hard --> [*] : confirmed
```

*In the belief only*, the search gets to it, or not, as the belief says, as it does any belief.
*Pursued*, the controllers drive and fly to it (`ugv_timed_route`'s *sightings*, *passes* and
*verifying a sighting*). *Let go* (`Lead.spend`) is for a look that may miss: it can leave the
chance above 0.1 for good, and a lead held with nothing left to do would block the next one.

**What constrains them.** The dock shapes every plan. A UAV that is not docked has nowhere to wait
except in the air, and a stay on the dock takes landing + swap + take-off (just under 2 min), during
which the other UAV cannot land. The numbers are in
[Team and mission](README.md#11-team-and-mission).

## Decentralised policies

### Dock booking (`dock_booking.py`): how the UAVs share the dock

The UGV and UAV policies speak a small protocol. **The UGV only plans and commits to its own
route, and each UAV picks its own stretch of that route and plans its tour on it.** A sortie
⟨i, j…, k⟩ takes off from the UGV at road node i, visits points j…, and lands at a later road
node k agreed before take-off (Murray and Chu's flying sidekick TSP, with an orienteering
objective). Because the landing point and time are fixed in advance, **a sortie needs no radio in
flight**.

![Two UAVs booking landings on the UGV's route: UAV A flies its tour from one road node to a later one, B has booked a landing after the pin, and the landings on the dock are a slot apart](docs/media/dock_booking_sorties.svg)

The route the UGV has committed to, read left to right in route index (and so in its arrival
time). Each UAV's sortie takes off from one road node and lands at a later one, after its tour;
each stay on the dock (land, swap, take off) is a pair of stops the UGV has promised. The route up
to the *pin*, the last promised stop, never changes; after it the UGV keeps re-planning, and the
next booking must land there. Landings come a slot apart (see
[`uav_greedy_tour`](#uav_greedy_tour)).

1. **The UGV commits to a route.** Positions along it are *route indices*, and the UGV broadcasts
   the route with its arrival time at each one.
2. **Stops are promised on the route.** A booking adds a *landing* stop and, after that UAV's
   battery swap, a *take-off* stop. A stop starts at `max(arrival, ready)`: an early UGV waits, and a late
   one delays everything after it. The UGV holds at a stop and announces `holding` until the dock
   or undock is complete. The last route index with a promised stop is the *pin*. The route up to
   the pin never changes.
3. **A UAV books a landing** after the pin, shortly before it takes off, or at once if it is
   airborne without a booking. The booking names the landing index and time, the energy it
   expects to land with, its hover slack, and its tour (other UAVs skip those nodes).
4. **The UGV accepts or refuses.** It accepts a booking planned on its current route *version*
   that lands after the pin. Accepting adds the two stops and bumps the version, so other bookings
   planned on the old route are refused and those UAVs re-plan. Bookings only ever append, so an
   accepted booking is never moved by a later one.
5. **Flight and landing.** The UAV takes off when the UGV holds for it, flies its tour (cutting it
   short if its energy margin requires), and docks when the UGV announces it is holding there for
   it. Once its tour is done, it flies straight to a UGV that holds for it, wherever that is.
   In flight it reports in its status where and when its tour ends and the energy it can spend
   after that (`free`), so a late UGV can meet it elsewhere (see the recovery below). Out of
   radio contact, it waits at its landing node (with no radio at all, it tries to land once the
   UGV is due), until it is down to the energy it keeps in reserve (`uav_reserve_fraction`): the
   UGV has not come in the time it could afford, perhaps because a blockage sent it the long way
   round and the UAV never heard the new plan. It keeps waiting there: the UGV meets it within
   radio range of that point, or sends a standby UAV to bring it the new plan (the messenger,
   below). Going to look for the UGV was tried and removed ([tried and removed](#tried-and-removed)).
   After landing, it swaps belief maps with the UGV (`sync`, re-sent every `relay_period_s` until
   the fused map comes back), so the next tour includes what the other UAV reported.

One sortie of UAV A, with UAV B booking at the same time. Open arrows are the `"status"` each robot
broadcasts every step (the UGV's carries its `plan`), filled ones are messages to one robot
(`"book"`, re-sent until it shows up in the queue, and `"sync"`); "takes off" and "docks" are the
UAV's own commands. A refused booking gets no reply: the UAV sees the plan's version change and
plans again.

```mermaid
sequenceDiagram
    participant A as UAV A (docked)
    participant U as UGV
    participant B as UAV B

    U-)A: plan, version v: route, arrival times, pin, queue
    U-)B: plan, version v
    Note over A: shortly before its take-off, plans a sortie:<br/>a landing after the pin, a tour on the way
    A->>U: book (planned on v): landing index and time, slack, tour
    B->>U: book (planned on v)
    Note over U: accepts A's: adds a landing stop and,<br/>after the swap, a take-off stop, version v+1
    U-)A: plan v+1: A's booking in the queue
    U-)B: plan v+1: B's booking not in it
    Note over B: planned on an old version: re-plans on v+1
    Note over U: at A's take-off stop, A's swap done<br/>(rendezvous_points_only: B may book a landing right after it there)
    U-)A: holding for A's take-off
    A->>U: takes off
    Note over A: flies its tour, no radio needed,<br/>reports where and when it ends (free)
    opt the UGV runs late (a detour, a blockage)
        U-)A: plan: landing moved to where it best meets A
    end
    Note over U: at A's landing stop
    U-)A: holding for A's landing
    A->>U: docks (the battery swap starts)
    A->>U: sync: its belief map
    U->>A: fused belief map
```

With `swap_while_moving: false` the UGV also holds at a landing stop until the swap is done.

**Rendezvous points only** (`docking.rendezvous_points_only`, on by default). The simulator then refuses
a dock or undock unless the UGV stands at a [rendezvous point](README.md#16-road-map-mismatch), so every
landing, take-off, recovery and standby call goes on one; the plan lists them (`rv`). A take-off
goes to the first rendezvous point the UGV reaches once the battery is swapped, unless that one
is far: if holding at the landing node (or the last rendezvous point before the far one) until
the swap is done is the shorter delay, the UGV holds there and the UAV takes off from it. A
take-off with no rendezvous point ahead goes to the route's end and moves on as the route grows,
the UAV riding along. And another UAV may land right after a take-off at the same rendezvous
point: when the pin is a take-off, the plan offers a *hand-over* (`handover`: the pin and when
that take-off is done), so the other UAV may book its landing at the pin itself, not only after it.
A UAV on the dock that has booked no landing `call_timeout_s` (15 s) after the UGV holds for its
take-off (it can reach no rendezvous point on the route) rides along too: its take-off moves on to
the next rendezvous point, where it tries again. And the UGV's route keeps one in reach: where a
newly planned stretch would run on more than half a UAV's flight (with its reserve, about 11 min
of driving) past the last rendezvous point, it is cut there and goes the shortest way to the
nearest one, and is planned on from it. The search route takes no account of them: on the large
maps 40 % of the UGV's driving was over 800 s from one, and with the cut 17 %.

Docking only at rendezvous points first made the scouts (`ugv_timed_route` + `uav_near_scout` +
`uav_far_scout`) much slower on the large maps, mostly through three bugs: the stale recovery
meeting (see `ugv_timed_route`), a docked UAV booking a landing it could not reach (see
`uav_greedy_tour`), and the route running far from any rendezvous point. Expected time to find
(20 maps, 2 targets each; UAVs run flat out of 40 missions):

| | `small_car_scout` | `large_car_mismatch` | UAVs flat (large) |
|---|---|---|---|
| docking anywhere, before rendezvous points | 11.2 ± 0.8 min | 111.5 ± 6.4 | 6 |
| rendezvous points only, before the fixes | 13.6 ± 1.1 | 163.1 ± 6.8 | 22 |
| rendezvous points only, with the fixes | 12.6 ± 0.9 | 138.1 ± 6.4 | 9 |
| docking anywhere, with the fixes | 11.9 ± 0.8 | 115.1 ± 5.6 | 8 |

Paired by map, the fixes save 24.9 ± 5.6 min on the large maps (1.0 ± 1.1 on the small ones),
and change docking anywhere by no significant amount (+0.3 ± 5.1 large, +0.7 ± 0.7 small). Docking only at
rendezvous points still costs +23.0 ± 8.2 min on the large maps (+0.7 ± 1.0 on the small): the
detours to them, the holds there for the swap, a UAV riding along, and the ways round blockages,
which still ignore them. The shorter swap (60 s, from 120 s) is not a factor: back at 120 s, the
large maps took +3.0 ± 2.7 min.

**Relaying** (always on). Each robot passes on the other robots' latest `"status"`
(`core.Relay`: versioned by when its origin sent it, with a vector clock in every broadcast, so a
robot sends only what a neighbour lacks by more than `relay_period_s`, 5 s). A UAV out of the
UGV's range thus hears its plan through the other UAV, at once or when that UAV gets to it, and
the UGV hears that UAV's status the same way. A relayed status counts like one heard directly:
a robot is *in touch* if the status it holds was sent within `stale_s` (10 s). A relayed status leaves out that step's belief updates and road nodes reached
(applying a belief update twice would count it twice); bookings and belief syncs are never
relayed.

*Why.* With blockages that send the UGV the long way round, its new plan moves the landings, and
a UAV out of the 300 m radio range never heard it: it waited where it had booked and ran flat.
Relaying is meant to be as simple as possible, as it is not the subject of this project. The
period exists because the UGV's status changes every step: without it, a robot would forward the
UGV's whole plan to a neighbour every step. The same period paces the other re-sends: the UGV
re-broadcasts an unchanged plan, and a docked UAV re-sends its belief until it is fused, every
`relay_period_s`. Bookings stay direct because the UGV only accepts one
planned on its current plan version, which a relayed booking would often have missed. A direct
status's belief updates are applied even when a newer relayed copy of that robot's state came
first. With three robots and a 300 m radio, few UAVs are reachable through another, so it saves
some UAVs, not most (on 40 large maps with cut-offs, 27 lost against 24 with `ugv_timed_route`, 28
against 22 with `ugv_ctp_route`).

**Standby UAVs.** A UAV whose status says `standby` (`uav_near_scout`) does not book sorties of its
own: it stays on the dock until the UGV *calls* it, with a take-off stop marked as a call in the
plan (`calls`). The UGV calls it in four cases:

```mermaid
flowchart LR
    R1["Another UAV is about to land<br/>(the dock takes one UAV)"] --> C1["<b>Make room</b><br/>take-off timed to end<br/>just as it lands"]
    R2["The route runs into a blocked node<br/>within call_radius_m (250 m), cutting off<br/>enough belief; its battery swapped"] --> C2["<b>Scout a blockage</b><br/>search round the<br/>cut-off road nodes"]
    R3["A UAV out of touch that the UGV can<br/>no longer meet where it waits"] --> C3["<b>Messenger</b><br/>fly to that UAV and<br/>wait to hear it"]
    R4["A lead the UGV cannot get within<br/>sensor range of on its roads<br/>(verify, the near scout a confirmer)"] --> C4["<b>Verify a sighting</b><br/>fly to the sighting"]
    C1 --> L1["Leaves either way,<br/>books its landing in the air"]
    C2 --> B{"Landing booked within<br/>call_timeout_s (15 s)?"}
    C3 --> B
    C4 --> B
    B -->|yes| T["Takes off"]
    B -->|no| W["Call withdrawn<br/>(messenger, verify: not repeated there)"]
```

- *To make room.* Another UAV is about to land while it is on the dock (the dock takes one UAV):
  its take-off goes right before that landing, timed to end just as the other UAV lands. It leaves
  whether or not its own landing is booked.
- *To search what a blockage cuts off.* The UGV's route runs into a blocked node within
  $r$ = `call_radius_m` (250 m) of the UGV. With $d_0$ and $d_1$ the distances by road from the
  UGV's node $g$ on the map before and after the blockage, the road nodes it *cuts off* are those
  within $2r$ (500 m) before that are now $0.8r$ (200 m) further away, or out of reach
  (`_cut_off`):

  $$N_{cut} = \lbrace n : d_0(g, n) \le 2r, \ d_1(g, n) - d_0(g, n) \ge 0.8 r \rbrace$$

  Those now out of reach are a *pocket*:

  $$N_{pocket} = \lbrace n \in N_{cut} : d_1(g, n) = \infty \rbrace$$

  The belief the standby UAV can see round a set of nodes $N$ sums, over the cells $c$ in the
  UGV's footprints $F(n)$ there, the belief left times that UAV's chance of detecting the target:

  $$m(N) = \sum_{c \in \bigcup_{n \in N} F(n)} p_{uav}(c) b(c)$$

  The UGV calls it (if its battery is swapped) only if that belief reaches `call_min_belief`
  (0.005), with belief round the pocket counting twice (the UGV can no longer search it at all):

  $$m(N_{cut}) + m(N_{pocket}) \ge 0.005$$

  ![A blocked node 225 m ahead of the UGV cuts off a road node past it (2 km by the way round) and a dead-end spur (out of reach); their footprints are summed](docs/media/blockage_cut_off.svg)

  Belief already searched by any robot is gone from the UGV's map, so ground that has been looked
  at calls nobody. The call lists the cut-off nodes; the UAV takes off where the UGV is, once it
  has booked its landing (a call it has not booked within `call_timeout_s`, 15 s, is withdrawn).
  The generated maps keep the roads connected round blocked nodes (unless `road_cutoff_fraction`
  lets blockages cut off part of the network), so there a blockage only makes the way longer.
- *As a messenger.* The UGV can no longer meet a UAV in time where it
  waits, and that UAV is out of radio contact, so it never hears the new plan: typically a blockage
  sent the UGV the long way round. If the standby UAV is on the dock (its battery swapped within a
  minute), the UGV calls it to fly to that point (`deliver`). Its other take-offs go, and the
  take-offs pull back, so the dock is free as early as it can be when it books its landing. It
  flies to the UAV-grid node nearest the point and waits there until it hears the other UAV
  (relaying hands over the UGV's plan, and brings that UAV's status back), or until it must leave
  to land on time; its landing leaves it `deliver_wait_s` (180 s) there. If it could not land
  anywhere in time, it books nothing and the call is withdrawn (not repeated for that landing).
  From the moment the messenger should get there, the UGV plans to meet the other UAV as if in
  touch: anywhere on its route that UAV can afford, not only within radio range of where it waits.

  *Why.* With the scout team on 20 large maps with cut-offs (relaying on), the far scout was lost
  in 7 of 40 missions, each time after one put-back of its landing by 5 to 8 min while it was out
  of touch. Put-backs beyond its slack were common (116) but the short ones were nearly always
  survived, so the trigger is the UGV finding no meeting the UAV can afford, not any put-back. At
  those moments the near scout was on the dock and could get there in time in 6 of 7. The UGV
  re-plans the meeting as if in touch before the messenger leaves, or the messenger would carry a
  landing the UAV still could not afford. The rest came from testing:
  - *Its other take-offs go, and the take-offs pull back.* At first the messenger booked a landing
    41 min ahead: an old take-off of its own (to make room for that same UAV's original landing)
    kept that UAV's take-off far down the route, so the dock looked taken until then.
  - *No landing in reach, no sortie.* It used to book the first free landing anyway; in flight its
    energy check then dropped the leg to the other UAV at once (it could not hover until that
    landing), and it flew straight to its landing. On one map that lost a far scout that survived
    without a messenger.
  - *Not repeated for that landing.* The UGV holds at the call (up to 15 s) while the standby UAV
    tries to book; calling again and again would stall it.
  - *It waits at the point.* The other UAV may still be on its tour; flying past would miss it.

  On 40 large maps with cut-offs it cut the UAVs lost from 18 to 6 ([results](README.md#34-results)).
- *To verify a sighting* (`verify`, when the near scout's own sighting ends the mission). The UGV
  cannot get within sensor range of its lead on its road map; it calls the near scout from the
  road node it can reach nearest the lead (or sooner, if a blockage makes the drive there long).
  See *verifying a sighting* under
  [`ugv_timed_route`](#ugv_timed_route).

A called UAV books its landing wherever the dock is free, not only after the pin: the plan lists
the route indices each UAV is on the dock (`busy`). The UGV adds no take-off after that landing.
The other UAVs keep booking after the pin, and once their battery swap is done (`free_from`);
they don't book while a standby UAV is in the air without a landing. With a standby UAV, the
landing slots are shared by the other UAVs only.

`BookingUav` implements the UAV side (booking, take-off, flight, landing, sync). A UAV policy
subclasses it and implements one method, `plan_sortie`, which picks the landing and the tour.

### `ugv_timed_route`

Plans its road route greedily (chaining the road node with the best `belief in footprint /
(distance by road + 100 m)`, among all it can reach) and keeps it planned
at least one landing slot per UAV, plus one, plus a full UAV flight ahead (`route_horizon_s`,
when not set):

$$H = (n + 1) s + \frac{E}{P_{idle} + \epsilon v}$$

with $n$ the UAVs that book sorties (not standby, not lost), $s$ the slot spacing and the last
term a flight on a full battery (see [`uav_greedy_tour`](#uav_greedy_tour)). After the pin, the
route is re-planned on the current belief every 60 s.

Once every road node it can reach is swept, the UGV moves towards the UAVs' belief instead: to
the road node, within half the horizon's drive, with the most unclaimed UAV-grid belief within
$R$ of it, per (distance by road + 100 m). $R$ is the radius of a disc the size of what one
sortie on a full battery sweeps, its flight above the reserve times its sensor's swath $2r$:

$$R = \sqrt{\frac{2 r v (1 - \rho) E}{\pi (P_{idle} + \epsilon v)}}$$

about 700 m for the default UAV ($E$ = 2000, $\rho$ = 0.1, $P_{idle}$ = 1, $\epsilon$ = 0.04,
$v$ = 10 m/s, $r$ = 60 m).

- *Sightings:* the UGV pursues its lead (above): a new lead starts the pursuit, its passes and
  its verifying afresh (a call to verify the old one that has not taken off is withdrawn), and a
  dropped one leaves the route to the next re-plan. On the line map with a decoy under a UAV at
  the start (`tests/test_false_alarms.py`), the UGV takes it up at once and drops it 13 to 20 s
  later, once it has driven within sensor range of it and seen nothing; the UAVs' later sightings
  of it are repeats of a decoy, which raise it too little to take it up again.
  The UGV detours at once, from the node it is at or driving to, if no UAV still
  to land would wait past its hover slack (about 90 s: `rendezvous_slack_s`). Otherwise it goes straight after the pin, and
  checks the detour again at every node it gets to (and once a stop there is done) while a stop
  still comes before the sighting.
- *Verifying a sighting* (`verify`). With a standby UAV whose sighting ends the mission
  (`MissionSetup.confirmers`: the near scout with `sim.confirm_by: [uav0]`), a sighting the UGV
  cannot get within sensor range of on its road map (in a part of it blockages cut off, or off
  the road) is verified from the air. The UGV's pursuit goes to the road node it can reach that is
  nearest the sighting, and there it calls the near scout to fly to the sighting itself. If a
  blockage found on the way makes the drive to the end of its pursuit `verify_detour_m` (300 m)
  longer, or cuts it off, the UGV calls it at once from the node it is at or driving to, if that
  is within `verify_radius_m` (500 m) of the sighting; farther away, it drives round as before. A
  near scout away from the dock is called once it is back, if the UGV is still that close (else
  the UGV drives back); a call it books no landing for is withdrawn and not repeated at that node.
  On the line map with the road cut 150 m before the target (`tests/test_scouts.py`), the near
  scout confirms it 21 s after it takes off, in each of the three missions there.
- *Passes* (`pursue_passes`). With `sim.confirm_test: sighting`, the UGV's look at a sighting may
  miss it (through trees, with occlusion). It then drives past again once out of sensor range of
  it, and the near scout flies to it again once back on the dock, up to 3 passes each, while its
  chance of detecting the target there (over the layers a UAV may have sighted it in) is above
  0; a verifier with no chance there (a roof, from street level) is not called.
- *A missing UAV:* the UGV drops a landing 120 s after the UAV's slack runs out, or 120 s after a
  landing that started should have ended (the UAV ran out of energy on the way down: it sends
  nothing more).
- *Recovery (a landing the UGV can't make):* when the UAV can no longer afford to wait for the UGV
  at its landing node (from the energy and tour end it reports, or as booked), when that node turns
  out to be blocked, or when after a re-route the UGV would get there more than `recover_gain_s` (60
  s) late, the UGV moves the landing to where it best meets the UAV: any node of its route between
  the stops around it, or of the shortest way to the landing node (it then skips the route in
  between). The UAV flies to a candidate $m$ from where its tour ends ($x_0$, at $t_0$), a
  distance $d_m$ at speed $v$, and the UGV gets there at $t^{ugv}_m$; they meet once both are
  there:

  $$t^{uav}_m = t_0 + \frac{d_m}{v}, \quad t_m = \max\left(t^{ugv}_m, \ t^{uav}_m\right)$$

  The best meeting lands the UAV soonest plus the time the UGV waits for it (`_meet`):

  $$m^* = \arg\min_m \ t_m + \max\left(0, \ t^{uav}_m - t^{ugv}_m\right)$$

  among those the UAV can afford, flying there and hovering until the meeting on the energy it
  can spend ($E_{spare}$, from its status, or as booked):

  $$\epsilon d_m + P_{idle} (t_m - t_0) \le E_{spare}$$

  The booking then names the new meeting as the UAV's tour end, so once the UAV is out of touch
  the UGV keeps to it. It used to keep the tour end as first booked, and on the next check, out
  of touch, moved the landing back to where it had been and held there for a UAV that was waiting
  elsewhere (16 min on one small map, with that UAV hovering 9 min).

  ![Recovery: the candidate meetings are the route nodes between the stops around UAV A's landing and the nodes on the shortest way to it; out of touch, only those within radio range of where A's tour ends](docs/media/recovery_meeting.svg)

  The take-off follows to the first node the UGV reaches once the
  battery is swapped. A landing moved onto its own take-off's index goes before it: a re-route that
  skips both can put them on one index, and with the take-off first the UGV waited for good for a
  UAV not yet on the dock (on `large` with a mismatch, map 0 timed out with both planners until this
  was fixed). A UAV out of touch (no status for `stale_s`, 10 s, direct or relayed) is only met
  within radio range of the end of its tour, where it waits, so it hears the UGV arrive; if no
  meeting there is affordable, the UGV may send a standby UAV as a messenger (see standby UAVs
  above), and from when it should get there plans to meet that UAV as if in touch. Two other answers
  to a UAV out of touch were tried and dropped. A detour by the UGV to within radio range of where
  the UAV waits was mixed in tests: it saved both UAVs in one mission and lost both in two others
  that had lost none. A backup rendezvous agreed before take-off, on a node the UGV had already
  driven (sure to be passable), would have saved 1 of 20 UAVs lost if it were the sortie's take-off
  node, and 4 had every sortie kept 10 % of its battery for it: by the time the UGV is overdue, the
  UAV is at its reserve, and the UGV was 0.4 to 5 km by road from that take-off node.

```mermaid
stateDiagram-v2
    direction LR
    state "Driving" as Driving
    state "Holding for a landing" as HoldLand
    state "Holding for the swap" as HoldSwap
    state "Holding for a take-off" as HoldOff

    [*] --> Driving
    Driving --> HoldLand : at a landing stop
    HoldLand --> Driving : docked, or landing moved / dropped
    HoldLand --> HoldSwap : docked (no swap while moving)
    HoldSwap --> Driving : swap done
    HoldLand --> HoldOff : docked, take-off here (rendezvous_points_only, next point far)
    Driving --> HoldOff : at a take-off stop
    HoldOff --> Driving : UAV took off
```

The UGV holds at each stop until it is done; the re-planning above (route, sightings, blockages,
recovery) goes on in any state, and the mission ends once the target is within its sensor range.
`ugv_ctp_route` has the same states. With a standby UAV on the team, it has one more (see
[`uav_near_scout`](#uav_near_scout-and-uav_far_scout)).

### `uav_greedy_tour`

1. **Landing slot (the split).** It aims to land a slot $s$ (`slot_s`) after the last booked
   landing (`dock_booking.slot_spacing`). The $n$ UAVs share the dock, so in one cycle each flies
   a sortie $S$ and stays on the dock $R$, and their landings take turns; a slot is never shorter
   than one stay:

   $$s = \max\left(R, \frac{S + R}{n}\right)$$

   The sortie is what the battery flies at speed $v$ above its reserve fraction $\rho$
   (`uav_reserve_fraction`), and the stay is the landing, swap and take-off with a margin
   (`stop_margin_s`) on each stop:

   $$S = \frac{(1 - \rho) E}{P_{idle} + \epsilon v}, \quad R = t_{dock} + t_{swap} + t_{undock} + 2 t_{margin}$$

   ($E$ the battery capacity, $P_{idle}$ the power drawn while airborne, $\epsilon$ the energy per
   metre.) With 60 s swaps and two UAVs:

   $$s = \max\left(110, \frac{1290 + 110}{2}\right) = 700 \mathrm{\ s}$$

   If it can't reach that
   landing node in time, the UAV takes the latest earlier one it can. With
   `docking.rendezvous_points_only`, a UAV on the dock that can reach no rendezvous point on the
   route books nothing and stays on (the simulator lets it undock only with a booking): the UGV
   carries it on to the next one (see [`ugv_timed_route`](#ugv_timed_route)). It used to book the
   earliest one anyway and run flat on the way. The UAVs therefore land in
   turn, each searching the stretch between its take-off and its landing. With
   `max_landing_risk` below 1 (off by default), it only considers landings that the UGV's plan
   (`ugv_ctp_route`'s `clear`, see [road-map mismatch](#road-map-mismatch)) says it gets to with no
   long detour, with at least 1 − that chance.
2. **Tour.** A greedy chain to the landing node, arriving no later than the UGV: the next node has
   the best `belief / (distance + 100 m)` among those that still leave range to reach the landing.
   It skips nodes in the other UAV's booked tour, and counts shared belief only where it gets there
   before the UGV's route. Its range is the energy it may spend flying and hovering before the
   landing: its energy $E_0$ at take-off, less the reserve and the hover it keeps for the landing
   (the dock itself, and $t_{slack}$ = `rendezvous_slack_s`, 90 s, for a UGV that runs late or
   diverts):

   $$B = E_0 - \rho E - P_{idle} (t_{dock} + t_{slack})$$

   The tour goes on while a node is in range, so it uses the whole budget. In flight, the UAV
   drops the rest of its tour (and flies to its landing) once flying it, waiting for the UGV and
   landing would leave it less than half its reserve, $\rho E / 2$: that half covers flying more
   or waiting longer than planned.
3. **Out of touch:** it flies to where it last heard the UGV and books again.

It assumes both UAVs have its speed and battery (`slot_spacing`); their sensors may differ.

```mermaid
stateDiagram-v2
    state "Docked" as Docked
    state "Airborne, no landing" as Airborne
    state "Sortie" as Sortie
    state "Landing" as Landing

    [*] --> Docked : uav0
    [*] --> Airborne : uav1
    Docked --> Sortie : UGV holds for its take-off
    Docked --> Airborne : took off, no landing ahead
    Airborne --> Sortie : landing booked
    Sortie --> Landing : UGV holds for it
    Landing --> Docked : docked
    Landing --> Sortie : rejected, retries
    Sortie --> Airborne : landing dropped
```

Both UAVs of the greedy-tour team run it: `uav0` starts docked, `uav1` hovering over the UGV. The
transitions are the steps of [dock booking](#dock-booking-dock_bookingpy-how-the-uavs-share-the-dock).
Out of touch at its landing, it stays in *Sortie*, waiting there. A UAV whose battery runs out is
lost, whatever its state.

### `uav_near_scout` and `uav_far_scout`

A pair of roles for a low and a high UAV: give the near scout the smaller sensor
(`fleet.uav_sensor_ranges`, e.g. `{uav0: 20, uav1: 50}`). With the near scout mostly on the dock,
the team searches with the UGV and one UAV most of the time.

**`uav_far_scout`** flies high and searches the wider area on sorties it books itself, taking
every landing slot. It plans as `uav_greedy_tour`, on the belief weighed to complement the UGV and
the near scout, and has its states (diagram above). The UGV's route here is the stretch it drives
during one full sortie.

| option | what it does | default | effect (near + far scout team, `cv`, paired by map) |
|---|---|---|---|
| `near_ugv_route_m`, `near_ugv_route_weight` | belief near the UGV's route counts less: 0.25 on it, rising to full at 300 m (the UGV sweeps it, and the near scout searches there while the far scout is on the dock) | on, 300 m | −13.5 ± 8.0 min on 30 large maps with road mismatches (faster on 19); −1.5 ± 1.4 min on 10 small ones |

Road reconnaissance and a confirmation-delay weight were tried too, and removed: see
[tried and removed](#tried-and-removed). New scores for picking the next tour node go in
`uav_far_scout.py` (`_tour_mass`).

**`uav_near_scout`** is a standby UAV (see dock booking above) that flies low, next to the UGV. In
the scout configs it flies at street level with a front-facing camera (`fleet.uav_viewpoints:
{uav0: ground}`): it sees what the UGV sees, street level and under the trees but never a roof:

1. **Making room.** It lands at the first route index where the dock is free (after the other
   UAV has left it) and that it can reach. Its tour is the `uav_greedy_tour` chain tour, on
   UAV-grid nodes within `nearby_m` (300 m) of the UGV's route from its take-off to its landing.
   With rendezvous points on, making-room sorties last a median 4–12 min on the large maps, and
   without the leash 60–71 % of their tours go past 300 m (median 450 m, p90 1.5–2.2 km from the
   route). Yet removing it changed the time to find by no significant amount: +0.09 ± 0.06 min on
   `small_car_scout` (20 maps), −1.4 ± 1.9 on `large_car_mismatch` (20), +9.0 ± 6.0 on
   `large_car_partial` (10).
2. **Called to a blockage.** It first syncs its belief with the UGV's, so it knows everything
   any robot has searched. Its tour is the chain tour on UAV-grid nodes within the scout radius
   of the cut-off road nodes, the UGV's sensor range plus its own (55 + 20 = 75 m in the scout
   configs): every node whose look overlaps the strip the UGV would have searched along those
   roads. The radius sets only the strip's width; how far past the blockage it reaches is set by
   which road nodes are cut off (within 500 m by road of the UGV, see the figure below). It picks
   each next node by the belief left in its footprint,
   so nothing already searched. It lands at the first route index, from `scout_min_s` (60 s) on,
   by which that tour sweeps `cover_fraction` (90 %) of what the longest one it may fly
   (`scout_max_s`, 600 s) would: as soon as it has covered them.
3. **Frontiers on a call** (with `trace_frontiers_m`, see
   [roads beyond the map](#road-map-mismatch)). Its tour may also visit UAV-grid nodes within
   the scout radius of the frontiers within `trace_frontiers_m` of the cut-off road nodes, where
   roads found near the blockage go on; with the frontier reward (`frontier_length_m`) on, those
   frontiers count towards what it must cover, so it may land later to reach them. In flight it
   traces frontiers as on any sortie (not a messenger's or a verifier's). It reports the roads
   it finds like any UAV, so the UGV uses them, e.g. as a way round, from its next re-plan.

   ![Called to a blockage: the near scout searches within 75 m (the UGV's 55 m sensor plus its own 20 m) of the road nodes the blockage cuts off within 500 m by road of the UGV, and of a frontier within 150 m of them; in flight it traces on to the next frontier, then lands at a rendezvous point on the UGV's way round](docs/media/blockage_scout_call.svg)
4. **As a messenger** (`deliver`). Its tour is one UAV-grid node, the nearest to where the other
   UAV waits; it lands at the first route index that leaves it `deliver_wait_s` (180 s) there
   (else the first it can reach, and if it can reach none, it books nothing and stays on the
   dock). At that node it holds until it hears the other UAV directly (relaying then hands over
   the UGV's plan, and carries that UAV's status back), or until it must leave to land on time.
5. **To verify a sighting** (`verify`, when its sighting ends the mission). It flies to the
   sighting itself (booking the UAV-grid node nearest it as its tour), then lands at the first
   route index it can reach in time; if it can reach none, it books nothing and stays on the dock.

Each time, it lands only where the dock is free, and early enough that its battery is swapped
before the other UAV's next landing.

```mermaid
stateDiagram-v2
    state "On the dock, standby" as OnDock
    state "Making room" as Room
    state "Scouting a blockage" as Scout
    state "Verifying a sighting" as Verify
    state "Landing" as Landing
    state "Messenger" as Msg {
        state "To the far scout" as ToPoint
        state "Waiting for it" as Waiting
        state "To its landing" as ToLanding
        [*] --> ToPoint
        ToPoint --> Waiting : there
        Waiting --> ToLanding : heard it, or must leave
    }

    [*] --> OnDock : uav0
    OnDock --> Room : called, far scout about to land
    OnDock --> Scout : called to a blockage
    OnDock --> Msg : called as messenger
    OnDock --> Verify : called to a sighting
    Verify --> [*] : sights the target (mission found)
    Verify --> Landing : UGV holds for it
    OnDock --> OnDock : no landing booked in time
    Room --> Landing : UGV holds for it
    Scout --> Landing : UGV holds for it
    ToLanding --> Landing : UGV holds for it
    Landing --> OnDock : docked
```

A call to a blockage, as a messenger or to verify a sighting is withdrawn if it books no landing within
`call_timeout_s` (15 s); called to make room, it leaves either way and books from the air.

With a standby UAV on the team, the UGV holds at a call (highlighted) as at any take-off, until
the near scout has left or the call is withdrawn:

```mermaid
stateDiagram-v2
    direction LR
    state "Driving" as Driving
    state "Holding for a landing" as HoldLand
    state "Holding for the swap" as HoldSwap
    state "Holding for a take-off" as HoldOff
    state "Holding for a call" as HoldCall

    [*] --> Driving
    Driving --> HoldLand : at a landing stop
    HoldLand --> Driving : docked, or landing moved / dropped
    HoldLand --> HoldSwap : docked (no swap while moving)
    HoldSwap --> Driving : swap done
    HoldLand --> HoldOff : docked, take-off here (rendezvous_points_only, next point far)
    Driving --> HoldOff : at the far scout's take-off
    HoldOff --> Driving : far scout took off
    Driving --> HoldCall : at a call for the near scout
    HoldCall --> Driving : near scout took off, or call withdrawn

    classDef added fill:#fde68a,stroke:#d97706,stroke-width:2px
    class HoldCall added
```

## Oracle: `joint_planner`

The reference the per-robot policies are measured against: it sees everything at once *and*
plans better, by optimising one plan for the whole team over a horizon of several sorties
(`horizon_s`, 45 min). It plans on the belief, never on the true target.

- **Plan.** The UGV's road route; the dock schedule (each visit a landing and a take-off at route
  indices, one UAV docked at a time); and a tour of UAV-grid nodes for each sortie. The last
  sortie may stay open, if the UAV could still reach the UGV and land once the dock can be free.
- **Timeline.** One pass over the dock events: the UGV waits at a landing until the UAV is there,
  and at a take-off until that UAV's swap is done. Feasible if every sortie lands with 10 % left.
- **Objective.** `J = Σ_k p_k · (H − t_k)`: the belief swept by each look, applied in time order
  across all three robots (shared-layer belief counts once, for whoever gets there first). Over
  the horizon this is the reduction in expected time to find. A UAV only sights the target and
  the UGV must confirm it, so a UAV look counts at `t + λ·c`, with `c` the UGV's drive from where
  it is then (`sighting_delay_weight` λ, default 1); a look by a UAV whose own sighting ends the
  mission (`sim.confirm_by`) counts at `t`.
- **Search.** Large-neighbourhood search with simulated annealing (`iterations`, default 1000 per
  re-plan, so runs are reproducible), from the best of the previous plan and greedy starting
  plans (the dock handed over in turn; with a UAV docked, also launching it at once, with either
  UAV landing first; with `docking.rendezvous_points_only` and a UAV docked or in the air, also
driving to the nearest rendezvous point first, so a greedy route that keeps away from them cannot
leave a UAV hovering until its battery runs out). Moves edit tours (insert, remove, replace, reverse, rebuild), shift dock
  events along the route, add or remove a dock visit, and re-route the UGV between stops.
  Infeasible plans are repaired by trimming tours, or rejected.
- **Re-planning** every `replan_s` (120 s), after every dock event, on a new lead (or a dropped one), and when a UAV
  on an open sortie runs out of tour. Dock manoeuvres in progress are kept; everything else may
  change, including a UAV's tour and landing in flight. After a sighting the route starts with the
  pursuit path; dock events go after it unless a UAV could not wait. If no plan is feasible it
  flies the one that leaves the emptiest UAV the most energy.
- **Verifying a lead** (`verify`). A lead the UGV cannot confirm (no road it can reach comes within
  its sensor range, as in a pocket a blockage cut off, or the UGV is not a confirmer) is flown over
  by a UAV whose sighting ends the mission, if its chance of detecting the target there is above
  0. Every re-plan also starts from the plans with the sighting put in that UAV's first sortie (at
  its start, and where it adds least), and the UAV flies to the sighting itself. With cues the
  belief holds no sighting, so its pass there counts the lead's chance when it gets there;
  otherwise the belief round it already does. Each time it comes within sensor range is a pass,
  up to `pursue_passes` (3) with `sim.confirm_test: sighting` (else one). The lead is let go
  once the UGV's pursuit and the passes are all made. Before this, the oracle only drove the UGV
  to the road nearest such a lead, and a UAV got there only if the belief drew its tour there.

It replaced `greedy_belief` (perfect information, one leg of look-ahead); that baseline's last
numbers are in [Results](README.md#34-results).

## Road-map mismatch

With a [road-map mismatch](README.md#16-road-map-mismatch), the road map the controllers are
given is wrong in places: some nodes are blocked, and some roads are missing from it. Each
controller keeps a `GraphKnowledge` (the prior map plus what has been found) and plans on its
current map, never on the true one. `common.bypass` takes a route round blocked nodes.

- **Reporting (dock booking).** Each robot adds what its own sensor finds to its map. A UAV puts
  the changes it knows and the UGV does not yet (as of the UGV's last `plan`) in its `"status"`
  (`"map"`), every step until the UGV's plan shows them, so a report made out of radio range
  gets through once the UAV is back in range (at the latest when it lands). The UGV puts every
  change it knows in its `plan`, which also tells the UAVs where any newly found nodes on its
  route are.
- **`ugv_timed_route`.** A road found missing is used from the next re-plan of the route. If the
  route runs into a blocked node, the UGV goes round it at once: the shortest way back to the
  first node of the route after it that keeps the next landing within the hover slack of the
  UAVs still to land (with none to come, that keeps the route no longer than planned); if no
  node of the route after it can be reached (a blockage cut the rest off), the route ends there
  and is planned on from there. Its
  landings stay where they are, put back to when the UGV now gets there (which uses up that much
  of the UAV's slack: later re-routes have only the rest to spend), and the take-offs move back
  to the first node the UGV reaches once the battery is swapped. A landing on a blocked node,
  or one the UGV now reaches too late, goes to where the UGV best meets that UAV (the recovery
  above); a UAV on its way flies to the new landing node once it hears the plan.
- **`ugv_ctp_route` (`road_planner: ctp`).** The optimistic planner above takes the shortest way on
  the map as known, as if every node not yet found blocked were passable. `ugv_ctp_route` plans the
  ways it drives to get somewhere as a [Canadian Traveller's
  Problem](https://en.wikipedia.org/wiki/Canadian_traveller_problem) instead: round a blocked node
  (to the node `bypass` rejoins at, and only if its way keeps the landings within the hover slack
  left; else the shortest way), to a sighting and to a moved landing. The slack check came from
  testing: `bypass` picks the node to rejoin by the shortest way, and driving the CTP's longer way
  there made the landings later than the UAVs could wait, so more UAVs were lost. The optimistic
  planner keeps its own shortest paths: routing it through the same hook would change which of
  several equally short ways it takes, and so its missions. With `ctp_search_legs` it also plans the
  ways between the nodes the greedy route picks (by shortest distance, as before), weighing the
  belief swept on the way. Distance alone would favour the roads a robot has seen, which are those
  already searched. That is off by default: it gained nothing in the
  [results](README.md#34-results), at up to 3× the compute. On most maps the CTP gains little: the
  UGV sees a blocked node from the node before it, so going round it is short, and the UAVs find
  most blockages before the UGV gets there (86 % on `small` with the car prior, which puts the
  belief on the roads). It pays off now and then where a blockage cuts off part of the network.
  - *Blockage model* (`ctp.BlockageModel`). A road node is open once a robot has seen it for sure:
    the UGV from where it drives, a UAV from where its status says it was (a UAV's sensor finds a
    blockage in range, and its status carries it: a position heard means what the UAV found there
    is heard too, while one not heard counts as unseen). With occlusion, a look may not make out
    a node (under trees, or deep in a street, from the air): the simulator says which
    (`TraversabilityUpdate.hidden`), the robot passes them on in its status (`"hidden"`), and the
    UGV leaves them out of what that look saw open, so they stay as unknown as before. So is a node whose blockage would cut off more of
    the map than blockages may still cut off (`max_cutoff_fraction`, the generator's
    `road_cutoff_fraction`; by default 0: no node the map needs to stay in one piece is ever
    blocked), and a node missing from the map. Every other node is blocked with the share of the
    nodes seen that were blocked, under a Beta prior (mean `block_prior`, 5 %, worth
    `block_prior_weight`, 20, nodes): the controllers are not told how many nodes are blocked.
  - *Policy* (`ctp.CtpPlanner`): optimistic rollout (ORO; Eyerich, Keller and Helmert, AAAI 2010).
    At each junction the next node `v` minimises `len(u, v) + E[cost of the optimistic policy
    from v]`, averaged over `ctp_samples` (16) blockage scenarios drawn from the model. A rollout
    drives the optimistic policy through one scenario: it finds each blocked node once within
    UGV sensor range (55 m) and plans again when its path runs into one. A rollout never costs
    less than the shortest distance, so a candidate whose shortest distance is already worse than
    the best rollout cost is skipped. When no node within sensor range of the shortest way may be
    blocked, that is the answer. The way stored in the route is what the policy drives if it
    finds no blockage: nodes passed within sensor range count as open from there on. A blockage
    found later re-routes as above, again with the CTP. Optimistic rollout was chosen over
    hindsight optimisation, which plans as if it will know where the blockages are and so
    undervalues the way back from one, and over tree search (UCT), which needs many more rollouts
    per decision. Its rollouts drive the optimistic policy because that is what the UGV does once
    it finds a blockage.
  - *Search legs* (`ctp_search_legs`). The leg minimises E[metres driven − μ · belief swept]. A
    road node's reward is its share of the belief left in its footprint (a cell seen from k road
    nodes gives each 1/k), and μ is the greedy route's own rate: `ctp_belief_weight` (1) / the
    chosen node's `belief / (distance + 100 m)`. A detour of x metres pays if it sweeps x times
    that rate. Driving into a node costs its length less its reward, but at least 10 % of the
    length, and the full length where the leg or the rollout has been already (a backtrack
    sweeps nothing new). The rollouts then use two optimistic policies, shortest at these costs
    and shortest by length, and a candidate scores the cheaper expectation (rollout with several
    base policies, Bertsekas). The first heads for the belief from wherever it starts, so on its
    own a safe road without belief would never be valued: in a test it chose a road blocked
    somewhere 62 % of the time (expected 1485 m) over a known clear one (1000 m).
  - *Compute.* A way planned between the same two nodes is re-used for `ctp_reuse_s` (60 s),
    or until the map changes: the greedy route re-plans the same ways every minute. On `large`
    the first version ran 6.5 times slower than the optimistic UGV (92 s against 14 s for a 6 h
    mission), almost all in its rollouts and their path searches. Re-use halved the queries, and each
    search stops at 3 times the shortest distance plus 500 m (a rollout that strays further counts
    as cut off).
  - *Landing risk.* Its plan carries `clear`: per route index, the chance it gets there with no
    detour longer than the hover slack a UAV keeps (`rendezvous_slack_s`), from
    the blockage model and a capped search round each node that may be blocked
    (`ctp.clear_probabilities`). A UAV with `max_landing_risk` below 1 books only where `clear`
    is at least 1 − that (or the safest index). Off by default: it halves the UAVs lost on maps
    with cut-offs, but makes the sorties much shorter ([results](README.md#34-results)).
- **`uav_greedy_tour`.** Plans its tours on the UGV's route, which may now use roads found
  missing; its own finds only change where the UGV goes.
- **`joint_planner`.** Sees every robot's finds at once. A blocked node on the route triggers a
  re-plan, warm-started from the current plan taken round the blocked node; a road found missing
  is used from the next scheduled re-plan.
- **Roads beyond the map (frontiers).** A *frontier* is a road node found missing from the map that
  no robot has looked at: its cell still has most of its belief (`SortiePlanner.frontiers`). A robot
  that looks at a node learns all its roads, with the position of the node at each one's far end
  even out of range, so a frontier is where a found road goes on unseen. There are none at the
  start; they come only with finds. Three ways to go after them; the reward (250 m) and UAV
  tracing (150 m) are on by default, UGV tracing is off:
  - *A reward* (`frontier_length_m`, any controller with a `SortiePlanner`): `searchable_mass` adds,
    at each frontier's cell, the target chance of that much road, at the prior's rate per metre of
    mapped road (`road_density`), times the share of the area within half that distance of it not
    yet searched (a robot there would have found the road too). With $L$ = `frontier_length_m`,
    $\pi$ the prior, $C_{road}$ the cells within UGV sensor range of the mapped roads (of total
    length $\ell$), $\pi_{10}$ the prior's 10th percentile, $b$ the belief the looks leave
    (sightings aside) and $S_L(f)$ the cells of the $L \times L$ square centred on frontier $f$,
    the reward at $f$'s cell is

    $$V(f) = \rho \, L \, a(f), \quad \rho = \frac{\max\left(0, \ \sum_{c \in C_{road}} \pi(c) - \pi_{10} |C_{road}|\right)}{\ell}, \quad a(f) = \frac{1}{|S_L(f)|} \sum_{c \in S_L(f)} \frac{b(c)}{\pi(c)}$$

    split over the layers as the prior at that cell is (cells off the map count as searched in
    $a$). It is in the belief's own unnormalised units: a frontier in unsearched ground is worth
    $L$ metres of mapped road not yet searched (on `large_car_unmapped`, $\rho \approx 5 \times 10^{-5}$
    per metre; a mapped road node's footprint holds about 110 m of it, so a frontier with
    $L$ = 250 m is worth about 2.3 of them). Every UGV route and UAV tour then scores it like
    belief, wherever it is. Tours are planned at take-off, so a UAV goes after a
    frontier found on an earlier sortie, often across the map.
  - *Tracing* (`trace_frontiers_m`, the UAV policies): in flight, a UAV detours to the nearest
    frontier within that distance it has not flown to yet, dropping tour nodes from the end to
    land on time with its reserve. Looking at it shows the next stretch, often the next frontier
    nearby: it follows the roads it finds while it can. The near scout traces while making room
    and on a blockage call (whose tour also takes in the frontiers near the cut-off roads), not as
    a messenger or a verifier.
  - *UGV tracing* (`ugv_timed_route`'s `trace_frontiers_m`): from the node it is at or driving to,
    with no stop there and no sighting to pursue, the UGV drives to the nearest frontier that far
    by road it has not driven to yet, and on to its next stop (with no stop ahead, the way there
    replaces the route, and re-plans keep it). All its detours together may delay a landing by
    `trace_slack_share` (half) of that UAV's hover slack. Using all of it ran a UAV flat once in 40
    missions: it had used more energy than it booked, and the landing the UGV moved for it while
    briefly in touch never reached it.

  On `configs/large_car_unmapped.yaml` (70 % of the roads missing, the target usually by one;
  map seeds 0–9, 2 targets each, expected time to find against all off, paired by map):

  | | greedy tours (off: 228 min) | near + far scouts (off: 215 min) |
  |---|---|---|
  | reward, 250 m (every robot) | −44 ± 18 min, 9/10 maps faster | −28 ± 12, 9/10 |
  | tracing, 150 m | −83 ± 14, 9/10 | −41 ± 20, 7/10 |
  | tracing, 400 m | −106 ± 16, 10/10 | −45 ± 21, 8/10 |
  | both (250 m, 150 m) | −125 ± 17, 10/10 | −53 ± 17, 9/10 |
  | UGV tracing, 400 m | −15 ± 17, 7/10 | −31 ± 17, 9/10 |
  | both + UGV tracing, 400 m | −112 ± 18, 10/10 | −57 ± 20, 8/10 |

  Tracing beats the reward: it follows a road as it is found, where the reward sends tours after
  frontiers anywhere. The two add up: the reward picks the frontiers to fly to, tracing follows
  each one. The scouts gain less, since the near scout stays on the dock until called, and
  tracing makes them slower on map 1 (by 30–65 min). A reward for the UGV alone did nothing
  (maps 0–4: +6 ± 4 and +2 ± 4 min): the UGV is slow, and its route is tied to the UAVs'
  landings. UGV tracing helps on its own, the scouts more, but adds nothing to UAV tracing and
  the reward (+13 ± 7 min for the greedy tours, −4 ± 8 for the scouts):
  the UAVs reach a found road first, and the UGV's detours delay their landings. Using the whole
  slack did better on its own (−45 ± 18 and −48 ± 12), but for the flat UAV. Tracing costs the
  controllers more time per step (about 2 ms against 1.4).

  The defaults are the "both" row. With no road missing from the map there are no frontiers, so
  they change nothing there. They cost a little where only a few roads are missing: on
  `configs/large_car_mismatch.yaml` (10 % of roads missing, 5 % blocked; maps 0–19, scouts),
  +5.4 ± 4.0 min against both off (+0.3 ± 0.4 on `small_car_scout`, 20 maps), since a frontier
  there is usually a short stub, worth less than the belief a tour gives up to reach it. Set
  `frontier_length_m: 0` and `trace_frontiers_m: 0` per policy to turn them off.

## Tried and removed

Options that were tried and taken out, so that each robot has fewer settings. At the remaining
defaults, missions are unchanged by the removal: 52 small-map missions over seven configs (the
scout, greedy, CTP, cut-off, verifier, false-alarm and occluded teams, and the scouts with
tracing on) give the same trajectories before and after. The one exception is
`belief_radius_m`, which changes routes (below) for no measurable difference in time.

**Removed: no gain shown.**

- *Seeking the UGV* (`seek_ugv`, `dock_booking.py`). A UAV out of touch at its landing, down to
  its reserve, flew back along the UGV's last planned route from its landing node, in steps of
  half a radio range, then to where it last heard the UGV, until it heard the UGV again. On
  `large` with blockages that cut off parts of the network (maps 0–19, no relaying), 6 UAVs were
  lost against 4 without it with `ugv_timed_route`, and 9 against 8 with `ugv_ctp_route`
  (+0.3 ± 0.6 and +0.2 ± 0.6 min): it starts too late. At its reserve a UAV has about 1 km of
  flight left, and the UGV was usually 1 to 1.6 km away on its detour. Leaving earlier, once past
  its landing time and slack, was tried too: better on one map, worse on another. The messenger
  (a standby UAV sent with the new plan) does the job instead.
- *Road reconnaissance by the far scout* (`recon_weight`, `recon_from_s`, `recon_to_s`,
  `recon_window`, `recon_react_s`, `recon_horizon_s`, `recon_mode`, `recon_floor`,
  `recon_belief_s`, and its own `block_prior`, `block_prior_weight` and `max_cutoff_fraction`).
  The idea: the far scout looks at the road ahead of the UGV first, so the team finds blockages
  and missing roads before the UGV drives into them. With it went what only it used: the far
  scout's own blockage model (it tracked every robot's looks), `MissionSetup.road_detection` (per
  robot and cell, the chance a look makes out a road node) and `chain_tour`'s `extra` row (value a
  UAV collects with its own chance of seeing it). In four rounds of tests it never showed a gain,
  in time or in UAVs lost:

  | option | what it did | effect (near + far scout team, `cv`, paired by map) |
  |---|---|---|
  | `recon_weight`, `recon_from_s`, `recon_to_s` | once a blocked node is known, each road node on the UGV's route 2–30 min ahead that no robot has looked at is worth that many average footprints of belief | +0.7 ± 9.0 min (10 large maps), none on small. Weight 2, 20 large maps (300 m radio): −2.1 ± 2.8 min with cut-offs, +0.3 ± 2.6 without |
  | `recon_window: landing`, `recon_react_s`, `recon_horizon_s` | the window set by when the UGV hears of a find instead of from take-off: out of radio range, the far scout reports what it finds when it lands, so a road node counts only if the UGV reaches the last junction before it on its route (where it can still turn off) 60 s to one full sortie after the landing | weight 2, 20 large maps (300 m radio): −1.0 ± 2.5 min with cut-offs, +1.2 ± 2.3 without; against the take-off window +1.1 ± 3.2 and +0.9 ± 2.5. UAVs lost 8, 6 and 5 (landing, take-off window, recon off) with cut-offs; 6, 7 and 8 without. Its premise holds but does not matter: in target-free runs on 10 of those maps with cut-offs, a blockage the far scout finds reaches the UGV a median 8 min later (only 6 % within 30 s), yet the UGV ran into one found but not yet heard of only 1–2 times in 60 h. It ran into blockages 23 times in all against 33 with recon off and 28 with the take-off window |
  | `recon_mode: gated`, `recon_floor`, `recon_belief_s`, `block_prior`, `block_prior_weight`, `max_cutoff_fraction` | from the start, each road node in the window is worth `recon_weight · H · V · G` footprints: `H` the chance it is blocked over `block_prior` (its own blockage model, as `ugv_ctp_route`'s), `V` the chance its pass makes the node out (`MissionSetup.road_detection`), `G = recon_floor + (1 − recon_floor) · max(L, B)`, `L` 1 if its blockage would send the UGV further round than the UAVs can wait or cut it off (as `clear`), `B` the belief the UGV's route sweeps in the 10 min after it, over the window's 90th percentile (after the gated rewards of [Oerlemans, Shi and Popović](https://arxiv.org/abs/2606.12306), which beat additive ones). In both modes the tour counts this apart from the target's belief (`chain_tour`'s `extra`): by `V`, not also by the chance of seeing a target there, and a pass leaves `1 − V` of it | weight 2, `max_cutoff_fraction` 0.1, 300 m radio. 60 large maps with cut-offs: −3.5 ± 2.6 min with the landing window (faster on 36), +3.3 ± 2.9 with the take-off window; UAVs lost 16, 23 and 23 (landing, take-off, recon off; −0.12 ± 0.13 per map), and the UGV runs into a blockage about 20 % less often per hour with either. With occlusion as well, 20 maps gave −10.1 ± 4.0 min with the landing window, but 60 fresh ones did not repeat it: +1.9 ± 3.9 (take-off window +1.8 ± 2.3; UAVs lost 13, 11 and 13), −1.1 ± 3.1 over all 80. No gain shown, in time or in UAVs lost. The occlusion runs predate counting recon apart from the target's belief (it was also weighed by the air's chance of seeing a car there); without occlusion that change leaves runs identical (20 checked, flat and gated) |

- *A confirmation-delay weight* (`confirm_scale_s`, far scout). Only the UGV could end the
  mission, so belief counted $\tau / (\tau + d)$, $d$ the UGV's drive from its route to within
  sensor range of the cell (to confirm a sighting there), $\tau$ = `confirm_scale_s`: +1.2 ± 12.1
  min on 10 large maps, none on small. With it, reconnaissance and the near-route weight all on,
  the near-route weight's gain dropped from −13.5 ± 8.0 to −6.1 ± 8.0 min (30 large maps).

- *A search radius for the UGV's next road node* (`belief_radius_m`, 1500 m by road). The UGV
  now picks its next road node among all it can reach: the score's distance term (belief /
  (distance + 100 m)) already favours near nodes. With it went the fallback to the nearest road
  node with belief left, for when none was within the radius. It changes routes later in a
  mission (21 of the 52 missions above), but not the time to find: on 20 small maps, −0.10 ± 0.09
  min for the scout team, −0.00 ± 0.01 for the greedy team, +0.03 ± 0.11 for `joint_planner`
  (its greedy starts use the same route); on 10 large maps with road mismatches, −2.3 ± 3.4 min
  for the scout team (faster on 5). Searching the whole road graph costs no measurable control
  time (1.54 against 1.52 ms per step on `large`).

- *The near scout's own road tracing on a blockage call* (`trace_roads`, `trace_radius_m`). In
  flight on a call, it flew to the far end of any road found missing from the map within 200 m of
  the blocked node that it had not seen itself, dropping tour nodes from the end to land on time.
  It duplicated frontier tracing (`trace_frontiers_m`), with a worse test for unexplored (only
  its own looks, where `frontiers()` uses every robot's), and it could only cut into the call's
  tour, never lengthen it. It never showed a gain (scouts, against off): −0.02 ± 0.03 min on 20
  small maps, +2.3 ± 1.7 on 10 large maps with mismatches; at 600 m, −0.14 ± 0.09 and −1.2 ± 2.6.
  A call now uses frontier tracing instead, and its tour also takes in the frontiers within
  `trace_frontiers_m` of the cut-off roads (see
  [`uav_near_scout`](#uav_near_scout-and-uav_far_scout)). With the frontier settings off (then the
  default), the change is +0.02 ± 0.03 min (small, 20 maps) and −0.8 ± 1.4 (large mismatch, 20
  maps); with them on (reward 250 m, tracing 150 m), −0.13 ± 0.12 and −12.5 ± 6.9 (faster on 11
  of 20) against `trace_roads` with the same settings.
- *Making room: landing back at the hand-over* (`land_at_handover`, near scout). With rendezvous
  points on, the UGV does not wait for a near scout making room: it stands still only for the far
  scout's landing, swap and take-off (median 75 s), then drives on, and the near scout lands at the
  next rendezvous point on its route (in 139 of 143 episodes the first one), a median 2.3–6 min
  after the far scout's take-off (p90 8–18 min). The switch let it book its landing at the far
  scout's take-off point, right after it, as the UGV already allows for other UAVs. It did so in
  about 70 % of episodes on `small_car_scout` and `large_car_partial` (a quarter on
  `large_car_mismatch`), cutting the median time off the dock from 6.1 to 2.7 min and from 4.6 to
  3.0 min, but not the time to find (on against off): +0.01 ± 0.02 min (`small_car_scout`, 20 maps),
  +1.0 ± 3.6 (`large_car_mismatch`, 20), −1.0 ± 6.2 (`large_car_partial`, 10); UAVs run flat 18
  against 22, and 9 against 7. The minutes it saves are search time near the route, which does
  not matter much either (see `nearby_m`).

**Always on: the switch is gone.**

- *Relaying* (`relay`). On 40 large maps with cut-offs it cut the UAVs lost from 27 to 24 with
  `ugv_timed_route` (−2.0 ± 1.0 min) and from 28 to 22 with `ugv_ctp_route` (−0.7 ± 1.9 min), and
  the messenger needs it. Its cost is a few dozen relayed records per mission.
- *The messenger* (`messenger`). It cut the scout team's UAVs lost from 18 to 6 on the same maps
  (−2.3 ± 2.2 min); on 21 of the 40 it was never called, so it changed nothing there.
- *Pursuing sightings* (`pursue_sightings`). Off, the UGV never drove to confirm a UAV's
  sighting, and only it can end the mission (bar a confirmer): there is no team without it.
- *Whole-budget tours* (`fill_tours`). Off, a UAV kept only the start of its chain tour with the
  best rate, the belief it sweeps over $t_{undock} + t_{dock} + \max(\tau, L / v)$ for a tour of
  length $L$ landing $\tau$ after take-off. But the UGV sets the landing time: a tour is never
  longer than $v \tau$, so the denominator is the same for every start of the tour, and the belief
  swept only grows with each node. The best-rate start is the whole tour, bar nodes that add
  nothing.

**Merged, tied or derived: the same behaviour at the defaults.**

- `hover_margin_s` (30 s) into `rendezvous_slack_s` (60 s, now 90 s). Every policy only ever used
  their sum: the hover a UAV budgets at its landing (its energy budget, the UAVs' slack in
  `ugv_ctp_route`'s `clear`). `joint_planner` also padded an open sortie's landing by
  `hover_margin_s` alone; that is now its constant `OPEN_LANDING_MARGIN_S` (30 s).
- `sync_resend_s` and `route_resend_s` into `relay_period_s` (5 s each): how often a docked UAV
  re-sends its belief until it is fused, and how often the UGV re-sends an unchanged plan.
- `partner_stale_s` (the UAVs') and `uav_stale_s` (the UGV's) into `stale_s` (10 s each): when a
  robot is out of touch, seen from either side.
- `abort_reserve_fraction` (0.05) is now half of `uav_reserve_fraction` (0.10): in flight, a UAV
  drops the rest of its tour below half the reserve its tour was planned to keep.
- `call_reach_m` (500 m) and `call_gain_m` (200 m) are now $2r$ and $0.8r$, $r$ = `call_radius_m`
  (250 m), and `pocket_weight` (2) is folded in: belief round road nodes out of reach counts
  twice. They were set by hand with the near scout and never tuned; the three distances scale
  together with how near a blockage must be to call it.
- `relocation_radius_m` (800 m) is now derived: the radius of a disc the size of what one sortie
  sweeps (about 700 m; see [`ugv_timed_route`](#ugv_timed_route)). Relocation itself stays: it
  fires in long missions once the roads the UGV can reach are swept (16 times in a 271 min
  mission on `large_car_unmapped` map 0, twice on `small_car_verify` map 1), on none of the
  other maps checked (maps 0–3 of six other configs). In the 52 missions above, 700 m and 800 m
  give the same trajectories.
- `scout_radius_m` (75 m) is now derived: the UGV's sensor range plus the near scout's (55 + 20 m
  in every config with a near scout, so the same 75 m). A wider radius leaned faster on large maps
  (150 m: −5.3 ± 3.8 min on 10 maps; 300 m: −3.3 ± 3.2), not significantly, and a call now also
  searches round the frontiers near the cut-off roads.

## Adding an algorithm

**A UAV heuristic** that uses dock booking: subclass `BookingUav` and implement `plan_sortie`
(see `uav_greedy_tour.py`). It may use `SortiePlanner` (`sortie_planner.py`) for the energy model,
the UGV's sweep times and the chain tour.

**Any policy or centralised controller:**

1. Implement a `RobotController` (one robot) or a `MissionController` (the whole team) in
   `marsupial_search/controllers/<name>.py`, importing only from `marsupial_search.core`.
   `BeliefMap` and `TraversabilityGraph` provide belief fusion and path search,
   `GraphKnowledge` keeps the road map up to date from `obs.map_updates`,
   `Transmit` / `obs.messages(topic)` handle communication, and `Relay` passes a robot's latest
   state on to robots out of its origin's range.
2. Register it in `marsupial_search/controllers/__init__.py`, optionally with a config
   dataclass so its parameters can be set from YAML (`controller_params`):

   ```python
   POLICIES["uav_my_tour"] = PolicyEntry(MyTourUav, RobotType.UAV, BookingUavConfig)   # name starts with uav_
   CENTRALISED["my_oracle"] = CentralisedEntry(MyOracle, MyOracleConfig)
   ```

   (`register(name, entry)` does the same and checks the prefix.)

3. Compare it, e.g. with one UAV on the new policy:
   `python scripts/compare.py --teams joint_planner ugv0=ugv_timed_route,uav0=uav_greedy_tour,uav1=uav_my_tour`.

`tests/test_decentralized.py` has a minimal example policy (`GossipCoverage`): the UAVs cover the
UAV grid nearest node first, sharing visited nodes and their current goals by radio.
