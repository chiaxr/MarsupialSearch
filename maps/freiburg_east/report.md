# Map check: freiburg_east

- area: 2.00 km x 2.00 km, 25 m cells (80 x 80)
- frame: `+proj=tmerc +lat_0=47.99 +lon_0=7.88 +k=1.0 +x_0=1000.0 +y_0=1000.0 +ellps=WGS84 +units=m +no_defs`
- terrain: road 12.3%, urban 37.1%, vegetation 50.6%; target never in 1.1% of the cells (water, no_target edits)

## Road graph

- 1065 nodes, 43.7 km, edges 40 m (median) to 55 m (longest; the UGV sensor reaches 55 m)
- 543 lines in, 553 pieces inside the map; 172 nodes dropped as not joined to the largest part
- 187 dead ends (35 of them at the map's edge, where a road leaves the map)

OSM lines by `highway` (before clipping): service 250, residential 78, track 75, secondary 46, tertiary 36, unclassified 29, living_street 20, secondary_link 5, trunk 4

## Rendezvous points

- 35 of the road nodes (open ground: no tree cover over 0.1 or town within 25 m)
- road distance from a node outside towns to the nearest one: median 387 m, longest 2572 m; 167 nodes over 500 m, 0 with none they can reach

## Prior and target

- prior: semantic, object 'car'
- prior mass within UGV sensor range of a road it can reach: 87.5%
- label cells (the target is drawn from these): 3135
- target (map seed 0): (712, 838) (GROUND)

## Edits (edits.geojson)

- none

## Warnings

- 95 road nodes are over 1000 m by road from a rendezvous point: the UAVs may run flat waiting there; add `rendezvous` edits where the imagery shows open ground
