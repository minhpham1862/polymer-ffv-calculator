"""Whole copolymer picture -> units -> Wu Vw and FFV.   No cropping needed.

    python copolymer_from_image.py copolymer.png --x 0.25 --density 1.2989
    python copolymer_from_image.py copolymer.png --table series.csv

Draw (or screenshot) the copolymer like   [ ( unit A )x ( unit B )1-x ]n :
one round bracket pair around each repeat unit, the outer [ ]n optional.
Units are read left to right: the FIRST unit gets x, the SECOND gets 1-x.
(A single bracketed unit gets fraction 1.)  series.csv has columns
name,x,density.  The script saves bracket_detection.png (what it found) and
unit_1.png, unit_2.png (what it cut out); check them if a result looks wrong.
If a bracket is missed, give the x pixel positions yourself:
    --cuts 102,824,850,1610     (left, right, left, right of each pair)
"""
import argparse
import csv
from pathlib import Path

from main_fixed import analyze_unit
from annotate import annotate_unit
from image_to_units import recognize, confirm, combine
from split_copolymer import cut_units
from uncertainty import ffv_with_error


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--x", type=float, help="fraction of the first (left) unit")
    ap.add_argument("--density", type=float, help="g/cm^3 (with --x)")
    ap.add_argument("--table", help="CSV with columns name,x,density"
                    "[,sigma_density,sigma_x]")
    ap.add_argument("--sigma-density", type=float, default=0.0,
                    help="uncertainty of the density, g/cm^3 (default 0)")
    ap.add_argument("--sigma-x", type=float, default=0.0,
                    help="uncertainty of the fraction x (default 0)")
    ap.add_argument("--cuts", help="manual bracket x positions, comma separated")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--out", default="series_results.csv")
    args = ap.parse_args()

    if args.table is None and args.density is None:
        ap.error("give --density (and --x if the labels are not numbers), or --table series.csv")

    cuts = [int(v) for v in args.cuts.split(",")] if args.cuts else None
    try:
        crops = cut_units(args.image, ".", cuts)
    except ValueError as e:
        raise SystemExit(f"Bracket detection: {e}. Open bracket_detection.png, "
                         "then pass --cuts with the x positions of the round brackets.")
    print(f"Found {len(crops)} bracketed unit(s); see bracket_detection.png and unit_*.png")
    labels = list(getattr(cut_units, "labels", [None] * len(crops)))
    print(f"Labels read next to the brackets: {labels}")
    if len(crops) > 2:
        raise SystemExit("More than two units: not supported yet (first unit = x, second = 1-x).")

    units = []
    for k, crop in enumerate(crops, start=1):
        label = f"unit{k}"
        smiles, engine = recognize(crop)
        print(f"[{label}] {engine} read {crop}")
        smiles = confirm(smiles, label, args.yes)
        try:
            r = analyze_unit(smiles)
        except ValueError as e:
            raise SystemExit(f"[{label}] {e}")
        print(f"[{label}] groups={r['groups']}  MW={r['molecular_weight']:.3f}  "
              f"Vw(alone)={r['vdw_volume']:.3f}")
        print(f"[{label}] annotated: {Path(annotate_unit(r, f'annotated_{label}.png')).resolve()}")
        units.append(r)

    if args.table:
        with open(args.table, newline="") as f:
            rows = [(r["name"], float(r["x"]), float(r["density"]),
                     float(r.get("sigma_density") or args.sigma_density),
                     float(r.get("sigma_x") or args.sigma_x))
                    for r in csv.DictReader(f)]
    else:
        numeric = all(isinstance(v, float) for v in labels)
        if args.x is not None:
            x = args.x
            if numeric and len(labels) == 2 and abs(labels[0] - x) > 1e-6:
                print(f"NOTE: the picture says {labels[0]} but --x {x} was given; using --x.")
        elif len(units) == 1:
            x = 1.0
        elif numeric and abs(sum(labels) - 1.0) < 1e-6:
            x = labels[0]
            print(f"Using the fractions written in the picture: {labels}")
        else:
            raise SystemExit("Could not read numeric fractions from the picture "
                             f"(got {labels}). Add --x 0.25 (first unit = x, second = 1-x).")
        rows = [("sample", x, args.density, args.sigma_density, args.sigma_x)]

    out = []
    print(f"\n{'name':<14}{'x':>6}{'density':>9}{'MW':>10}{'Vw':>10}{'FFV':>8}{'  +/-':>9}")
    for name, x, d, sd, sx in rows:
        c = ffv_with_error(units, x, d, sd, sx)
        out.append({"name": name, "x": x, "density": d, "sigma_density": sd, "sigma_x": sx,
                    "MW": round(c["molecular_weight"], 4), "Vw": round(c["vdw_volume"], 4),
                    "sigma_Vw": round(c["sigma_Vw"], 4), "FFV": round(c["ffv"], 4),
                    "sigma_FFV": round(c["sigma_FFV"], 4),
                    "from_density": round(c["from_density"], 4),
                    "from_Vw": round(c["from_Vw"], 4), "from_x": round(c["from_x"], 4)})
        print(f"{name:<14}{x:>6g}{d:>9.4f}{c['molecular_weight']:>10.3f}"
              f"{c['vdw_volume']:>10.3f}{c['ffv']:>8.4f}{c['sigma_FFV']:>9.4f}")
        print(f"{'':<14}  of which: density {c['from_density']:.4f}, "
              f"group volumes {c['from_Vw']:.4f}, x {c['from_x']:.4f}")
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"\nSaved {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
