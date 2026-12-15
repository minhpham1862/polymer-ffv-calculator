"""Run a whole copolymer series from two unit images.

    python series_from_images.py unitA.png matrimid_unit.png series.csv [--yes]

unitA is the comonomer written with subscript x, the second unit the one with
1-x.  Either can be an image or a SMILES with two [*].  series.csv has the
columns  name,x,density  (one row per film), e.g.

    name,x,density
    MM_CL0,0,1.2382
    MM_CL0.25,0.25,1.2989

Each image is read once, you confirm it once, and the script writes
series_results.csv with MW, Vw, FFV for every row.
"""
import argparse
import csv
from pathlib import Path

from main_fixed import analyze_unit
from annotate import annotate_unit
from image_to_units import recognize, confirm, combine, IMAGE_EXT


def load_unit(src, label, auto_yes):
    if Path(src).suffix.lower() in IMAGE_EXT:
        smiles, engine = recognize(src)
        print(f"[{label}] {engine} read {src}")
    else:
        smiles = src
    smiles = confirm(smiles, label, auto_yes)
    r = analyze_unit(smiles)
    print(f"[{label}] groups={r['groups']}  MW={r['molecular_weight']:.3f}  "
          f"Vw(alone)={r['vdw_volume']:.3f}")
    print(f"[{label}] annotated: {Path(annotate_unit(r, f'annotated_{label}.png')).resolve()}")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("unit_a", help="comonomer (fraction x): image or SMILES")
    ap.add_argument("unit_b", help="second unit (fraction 1-x): image or SMILES")
    ap.add_argument("table", help="CSV with columns name,x,density")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--out", default="series_results.csv")
    args = ap.parse_args()

    ua = load_unit(args.unit_a, "unitA", args.yes)
    ub = load_unit(args.unit_b, "unitB", args.yes)

    with open(args.table, newline="") as f:
        rows = list(csv.DictReader(f))

    out = []
    print(f"\n{'name':<14}{'x':>6}{'density':>9}{'MW':>10}{'Vw':>10}{'FFV':>8}")
    for row in rows:
        x = float(row["x"])
        d = float(row["density"])
        if not 0 <= x <= 1:
            raise SystemExit(f"{row['name']}: x must be between 0 and 1")
        c = combine([ua, ub], [x, 1 - x], d)
        out.append({"name": row["name"], "x": x, "density": d,
                    "MW": round(c["molecular_weight"], 4),
                    "Vw": round(c["vdw_volume"], 4),
                    "FFV": round(c["ffv"], 4)})
        print(f"{row['name']:<14}{x:>6g}{d:>9.4f}{c['molecular_weight']:>10.3f}"
              f"{c['vdw_volume']:>10.3f}{c['ffv']:>8.4f}")

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"\nSaved {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
