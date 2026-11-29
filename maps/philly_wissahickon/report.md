# Map check: philly_wissahickon

- area: 2.00 km x 2.00 km, 25 m cells (80 x 80)
- frame: `+proj=tmerc +lat_0=40.035 +lon_0=-75.207 +k=1.0 +x_0=1000.0 +y_0=1000.0 +ellps=WGS84 +units=m +no_defs`
- terrain: road 7.0%, urban 44.4%, vegetation 48.6%; target never in 2.1% of the cells (water, no_target edits)

## Road graph

- 1261 nodes, 50.5 km, edges 38 m (median) to 55 m (longest; the UGV sensor reaches 55 m)
- 659 lines in, 660 pieces inside the map; 49 nodes dropped as not joined to the largest part
- 274 dead ends (63 of them at the map's edge, where a road leaves the map)

OSM lines by `highway` (before clipping): service 394, residential 150, primary 48, tertiary 40, secondary 26, primary_link 1

## Rendezvous points

- 13 of the road nodes (from the imagery: no more than 5% tree crowns or buildings within 8 m, not in towns)
- road distance from a node outside towns to the nearest one: median 382 m, longest 1897 m; 123 nodes over 500 m, 0 with none they can reach

## Prior and target

- prior: semantic, object 'car'
- prior mass within UGV sensor range of a road it can reach: 93.5%
- label cells (the target is drawn from these): 3291
- target (map seed 0): (712, 838) (GROUND)

## Tree cover: imagery and OSM

- in OSM forest: imagery 0.72, OSM 0.72; elsewhere outside towns: imagery 0.58, OSM 0.04
- in use: max

## Edits (edits.geojson)

- none

## Warnings

- 68 road nodes are over 1000 m by road from a rendezvous point: the UAVs may run flat waiting there; add `rendezvous` edits where the imagery shows open ground
