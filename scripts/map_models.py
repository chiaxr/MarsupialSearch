"""Local models and outside priors on a real map folder (scripts/build_real_map.py made it, with imagery).

Needs an OpenAI-compatible server with a vision model, e.g. LM Studio (`lms server start`, `lms load <model>`).

    # which road nodes a UAV could land at: suggestions.geojson where the model and the tree cover disagree
    python scripts/map_models.py rendezvous maps/philly_wissahickon --model qwen/qwen3.5-9b
    python scripts/map_models.py accept maps/philly_wissahickon          # move them into edits.geojson

    # roads the model sees no road at, or a blocked one: remove suggestions
    python scripts/map_models.py roads maps/philly_navy_yard
    python scripts/map_models.py accept maps/philly_navy_yard --kinds remove

    # a prior from per-patch answers: priors/vlm_car.npy (prior_model: map, map_prior: vlm_car)
    python scripts/map_models.py prior maps/philly_navy_yard --object car
    # ... and where those answers and OSM disagree: vlm/disagreements.geojson, to review in a GIS
    python scripts/map_models.py disagreements maps/philly_navy_yard --object car

    # LMPath's language-model step: labels for prior_labels
    python scripts/map_models.py labels maps/philly_navy_yard --object car --model openai/gpt-oss-20b

    # compare models on a sample of patches, scored against OSM
    python scripts/map_models.py benchmark maps/philly_wissahickon --models qwen/qwen3.5-4b qwen/qwen3.5-9b

    # a prior made elsewhere (LMPath heatmap with a world file, or a .npy on the grid)
    python scripts/map_models.py import-prior maps/philly_navy_yard lmpath_heatmap.png --name lmpath --crs EPSG:4326
"""

from __future__ import annotations

import argparse
import json
import pathlib

from marsupial_search.realmap import vlm
from marsupial_search.realmap.priors import import_prior


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["rendezvous", "roads", "accept", "prior", "disagreements", "labels", "benchmark",
                                       "import-prior"])
    ap.add_argument("folder", type=pathlib.Path)
    ap.add_argument("source", nargs="?", type=pathlib.Path, help="import-prior: the file")
    ap.add_argument("--url", default=vlm.VLMConfig.url, help="OpenAI-compatible server (default LM Studio's)")
    ap.add_argument("--model", default=vlm.VLMConfig.model)
    ap.add_argument("--models", nargs="+", help="benchmark: the models to compare")
    ap.add_argument("--object", default="car", help="the target (prior, labels, benchmark)")
    ap.add_argument("--patch", type=float, default=100.0, help="patch side in metres (prior, benchmark)")
    ap.add_argument("--spacing", type=float, help="rendezvous, roads: road nodes asked about, this far apart "
                    "(default 100 m, 150 m)")
    ap.add_argument("--limit", type=int, help="rendezvous, roads: ask about at most this many nodes")
    ap.add_argument("--kinds", nargs="+", default=["rendezvous", "no_rendezvous"],
                    help="accept: the suggestion kinds to move (rendezvous, no_rendezvous, remove)")
    ap.add_argument("-n", type=int, default=40, help="benchmark: patches per model")
    ap.add_argument("--name", help="import-prior: priors/<name>.npy")
    ap.add_argument("--crs", default="map", help="import-prior: the world file's frame: map | EPSG:4326")
    args = ap.parse_args()
    client = vlm.VLMClient(vlm.VLMConfig(url=args.url, model=args.model))

    if args.task == "rendezvous":
        out = vlm.rendezvous_check(args.folder, client, spacing_m=args.spacing or 100.0, limit=args.limit)
        print(f"rendezvous: {out}; {client.calls} questions, {client.seconds / max(client.calls, 1):.1f} s each")
        print(f"review {args.folder / 'suggestions.geojson'} (and vlm/rendezvous.geojson) in a GIS, then: accept")
    elif args.task == "roads":
        out = vlm.road_check(args.folder, client, spacing_m=args.spacing or 150.0, limit=args.limit)
        print(f"roads: {out}; {client.calls} questions, {client.seconds / max(client.calls, 1):.1f} s each")
        print(f"review {args.folder / 'suggestions.geojson'} (and vlm/roads.geojson) in a GIS, then: "
              "accept --kinds remove")
    elif args.task == "disagreements":
        out = vlm.disagreements(args.folder, args.model, args.object, args.patch)
        print(f"disagreements: {out}; review {args.folder / 'vlm' / 'disagreements.geojson'} in a GIS")
    elif args.task == "accept":
        print(f"moved {vlm.accept_suggestions(args.folder, tuple(args.kinds))} suggestion(s) into edits.geojson; "
              f"re-check with scripts/build_real_map.py {args.folder} --check")
    elif args.task == "prior":
        out = vlm.patch_prior(args.folder, client, args.object, args.patch)
        print(f"wrote {out} ({client.calls} questions); run with prior_model: map, map_prior: {out.stem}")
    elif args.task == "labels":
        ans = vlm.pick_labels(client, args.object, vlm.LABEL_DESCRIPTIONS)
        out = args.folder / "priors" / f"labels_{args.object}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({"model": args.model, **ans}, indent=1))
        print(f"{args.object}: prior_labels: {ans['labels']}  ({ans['reason']})")
    elif args.task == "benchmark":
        rows = vlm.benchmark(args.folder, args.models or [args.model], n=args.n, patch_m=args.patch,
                             target=args.object, url=args.url)
        keys = ["model", "s_per_answer", "mean_f1", "buildings_f1", "trees_f1", "parking lot_f1", "water_f1"]
        print(" | ".join(keys))
        for r in rows:
            print(" | ".join(f"{r[k]:.2f}" if isinstance(r[k], float) else str(r[k]) for k in keys))
        print("positives in the sample (OSM):", {k[:-2]: rows[0][k] for k in rows[0] if k.endswith("_n")})
    elif args.task == "import-prior":
        if args.source is None or not args.name:
            ap.error("import-prior needs the source file and --name")
        print(f"wrote {import_prior(args.folder, args.source, args.name, args.crs)}")


if __name__ == "__main__":
    main()
