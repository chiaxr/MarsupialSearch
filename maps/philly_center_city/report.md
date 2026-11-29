# Map check: philly_center_city

- area: 2.00 km x 2.00 km, 25 m cells (80 x 80)
- frame: `+proj=tmerc +lat_0=39.952 +lon_0=-75.165 +k=1.0 +x_0=1000.0 +y_0=1000.0 +ellps=WGS84 +units=m +no_defs`
- terrain: road 1.8%, urban 97.5%, vegetation 0.7%; target never in 0.1% of the cells (water, no_target edits)

## Road graph

- 2631 nodes, 116.9 km, edges 38 m (median) to 55 m (longest; the UGV sensor reaches 55 m)
- 1402 lines in, 1404 pieces inside the map; 85 nodes dropped as not joined to the largest part
- 295 dead ends (108 of them at the map's edge, where a road leaves the map)

OSM lines by `highway` (before clipping): service 520, residential 250, primary 213, secondary 177, tertiary 177, motorway 21, unclassified 18, motorway_link 16, secondary_link 4, primary_link 2, living_street 2, tertiary_link 1, trunk_link 1

## Rendezvous points

- 15 of the road nodes (from the imagery: no more than 5% tree crowns or buildings within 8 m, not in towns)
- road distance from a node outside towns to the nearest one: median 89 m, longest 1259 m; 6 nodes over 500 m, 0 with none they can reach

## Prior and target

- prior: semantic, object 'car'
- prior mass within UGV sensor range of a road it can reach: 98.5%
- label cells (the target is drawn from these): 6351
- target (map seed 0): (462, 1012) (GROUND)

## Tree cover: imagery and OSM

- in OSM forest: imagery 0.00, OSM 0.51; elsewhere outside towns: imagery 0.35, OSM 0.14
- in use: max

## Edits (edits.geojson)

- none

## Warnings

- 1 road nodes are over 1000 m by road from a rendezvous point: the UAVs may run flat waiting there; add `rendezvous` edits where the imagery shows open ground
