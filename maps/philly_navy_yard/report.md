# Map check: philly_navy_yard

- area: 2.00 km x 2.00 km, 25 m cells (80 x 80)
- frame: `+proj=tmerc +lat_0=39.9 +lon_0=-75.172 +k=1.0 +x_0=1000.0 +y_0=1000.0 +ellps=WGS84 +units=m +no_defs`
- terrain: road 28.3%, urban 32.3%, vegetation 39.3%; target never in 9.6% of the cells (water, no_target edits)

## Road graph

- 2056 nodes, 91.4 km, edges 38 m (median) to 55 m (longest; the UGV sensor reaches 55 m)
- 706 lines in, 711 pieces inside the map; 75 nodes dropped as not joined to the largest part
- 119 dead ends (55 of them at the map's edge, where a road leaves the map)

OSM lines by `highway` (before clipping): service 504, primary 58, residential 49, unclassified 40, primary_link 16, secondary 15, motorway_link 14, motorway 5, tertiary 4, track 1

## Rendezvous points

- 1013 of the road nodes (from the imagery: no more than 5% tree crowns or buildings within 8 m, not in towns)
- road distance from a node outside towns to the nearest one: median 0 m, longest 298 m; 0 nodes over 1450 m (where the search slows), 0 over 3214 m (half a UAV's flight), 0 with none they can reach

## Prior and target

- prior: semantic, object 'car'
- prior mass within UGV sensor range of a road it can reach: 89.1%
- label cells (the target is drawn from these): 3848
- target (map seed 0): (1612, 1188) (GROUND)

## Tree cover: imagery and OSM

- in OSM forest: imagery nan, OSM nan; elsewhere outside towns: imagery 0.17, OSM 0.07
- in use: max

## Edits (edits.geojson)

- none

## Warnings

- none
