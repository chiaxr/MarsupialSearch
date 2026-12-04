# Map check: pennovation

- area: 0.23 km x 0.25 km, 2.5 m cells (91 x 101)
- frame: `+proj=tmerc +lat_0=39.94100546 +lon_0=-75.198980895 +k=1.0 +x_0=113.75 +y_0=126.25 +ellps=WGS84 +units=m +no_defs`
- terrain: road 33.5%, urban 14.2%, vegetation 52.3%; target never in 0.0% of the cells (water, no_target edits)

## Road graph

- 513 nodes, 11.8 km, edges 9 m (median) to 14 m (longest; the UGV sensor reaches 4.7 m)
- 1317 lines in, 1317 pieces inside the map; 0 nodes dropped as not joined to the largest part
- 11 dead ends (0 of them at the map's edge, where a road leaves the map)

OSM lines by `highway` (before clipping): ? 1317

## Rendezvous points

- 172 of the road nodes (from the imagery: no more than 5% tree crowns or buildings within 8 m)
- road distance from a node outside towns to the nearest one: median 8 m, longest 102 m; 0 nodes over 270 m (where the search slows), 0 over 506 m (half a UAV's flight), 0 with none they can reach

## Prior and target

- prior: map, labels ['road', 'parking']
- prior mass within UGV sensor range of a road it can reach: 58.9%
- label cells (the target is drawn from these): 3434
- target (map seed 0): (104, 111) (SHARED)

## Tree cover: imagery and OSM

- in OSM forest: imagery 0.41, OSM 0.80; elsewhere outside towns: imagery 0.19, OSM 0.02
- in use: max

## Edits (edits.geojson)

- edit 0: obstruction: ground inside marked obstructed

## Warnings

- none
