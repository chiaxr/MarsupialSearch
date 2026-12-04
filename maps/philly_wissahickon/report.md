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

- 35 of the road nodes (from the imagery: no more than 5% tree crowns or buildings within 8 m, not in towns)
- road distance from a node outside towns to the nearest one: median 158 m, longest 1107 m; 0 nodes over 1450 m (where the search slows), 0 over 3214 m (half a UAV's flight), 0 with none they can reach

## Prior and target

- prior: semantic, object 'car'
- prior mass within UGV sensor range of a road it can reach: 93.5%
- label cells (the target is drawn from these): 3291
- target (map seed 0): (712, 838) (GROUND)

## Tree cover: imagery and OSM

- in OSM forest: imagery 0.79, OSM 0.72; elsewhere outside towns: imagery 0.47, OSM 0.04
- in use: max

## Edits (edits.geojson)

- none

## Warnings

- none
