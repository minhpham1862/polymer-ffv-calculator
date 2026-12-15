"""ChemDraw (.cdxml) -> repeat units, mole fractions -> Wu Vw / FFV.

Draw the copolymer in ChemDraw with one bracket pair around each repeat unit
(like the figure: unit A with subscript x, unit B with subscript 1-x; an outer
bracket with n is allowed and ignored).  The subscript next to each bracket
can be a number (0.25) or an expression in x (x, 1-x) -- give x with --x.

    python cdxml_to_units.py copolymer.cdxml --density 1.2989 --x 0.25 [--yes]

The script cuts each innermost bracket group out of the drawing, caps the two
bonds that cross the bracket with [*] (left bracket first), shows you the
recognised unit for confirmation, then runs the same Wu calculation as
image_to_units.py and saves annotated_unitN.png for each unit.
"""
import argparse
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from rdkit import Chem

from main_fixed import analyze_unit
from annotate import annotate_unit
from image_to_units import confirm, combine


# ----------------------------------------------------------------------
# 1. read the drawing
# ----------------------------------------------------------------------
def _xy(el):
    x, y = el.get("p").split()[:2]
    return float(x), float(y)


def read_cdxml(path):
    root = ET.parse(path).getroot()
    nodes, bonds = {}, []
    for n in root.iter("n"):
        label = "".join("".join(s.itertext()) for s in n.iter("s")).strip()
        nodes[n.get("id")] = {
            "el": int(n.get("Element", 6)),
            "xy": _xy(n),
            "label": label,
        }
    for b in root.iter("b"):
        bonds.append((b.get("B"), b.get("E"), int(float(b.get("Order", 1)))))

    graphics = {}
    for g in root.iter("graphic"):
        if g.get("GraphicType") == "Bracket":
            x1, y1, x2, y2 = map(float, g.get("BoundingBox").split())
            graphics[g.get("id")] = (x1, y1, x2, y2)

    groups = []
    for bg in root.iter("bracketedgroup"):
        ids = set(bg.get("BracketedObjectIDs", "").split())
        atts = [a.get("GraphicID") for a in bg.iter("bracketattachment")]
        cross = [(c.get("BondID"), c.get("InnerAtomID")) for c in bg.iter("crossingbond")]
        groups.append({"id": bg.get("id"), "ids": ids, "atts": atts, "cross": cross})

    # free text labels (not atom labels): direct children of the page
    texts = []
    for page in root.iter("page"):
        for t in page.findall("t"):
            txt = "".join("".join(s.itertext()) for s in t.iter("s")).strip()
            if txt:
                texts.append((txt, _xy(t)))
    return nodes, bonds, graphics, groups, texts


def leaf_groups(groups):
    leaves = []
    for g in groups:
        inside = [h for h in groups if h is not g and h["ids"] < g["ids"]]
        if not inside and len(g["cross"]) == 2:
            leaves.append(g)
    return leaves


# ----------------------------------------------------------------------
# 2. one bracket group -> [*]...[*] SMILES
# ----------------------------------------------------------------------
def group_to_smiles(g, nodes, bonds, graphics):
    atom_ids = [i for i in g["ids"] if i in nodes]
    # left bracket first
    order = sorted(range(2), key=lambda k: graphics[g["atts"][k]][0])
    cross = [g["cross"][k] for k in order]

    rw = Chem.RWMol()
    left_star = rw.AddAtom(Chem.Atom(0))
    idx = {}
    for i in sorted(atom_ids, key=int):
        idx[i] = rw.AddAtom(Chem.Atom(nodes[i]["el"]))
    right_star = rw.AddAtom(Chem.Atom(0))

    bond_of = {}
    for b, e, o in bonds:
        bond_of[(b, e)] = o
    for b, e, o in bonds:
        if b in idx and e in idx:
            rw.AddBond(idx[b], idx[e], Chem.BondType.DOUBLE if o == 2
                       else Chem.BondType.TRIPLE if o == 3 else Chem.BondType.SINGLE)
    for star, (bond_id, inner) in zip((left_star, right_star), cross):
        rw.AddBond(star, idx[inner], Chem.BondType.SINGLE)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol, canonical=False, rootedAtAtom=left_star)


# ----------------------------------------------------------------------
# 3. mole-fraction labels
# ----------------------------------------------------------------------
def eval_fraction(text, x):
    t = text.replace("−", "-").replace(" ", "").lower()
    if not re.fullmatch(r"[0-9x+\-*/().]+", t):
        return None
    if "x" in t:
        if x is None:
            raise SystemExit(f"Label '{text}' needs the composition: add --x 0.25")
        t = t.replace("x", f"({x})")
    try:
        return float(eval(t, {"__builtins__": {}}, {}))
    except Exception:
        return None


def fraction_for(g, graphics, texts, x):
    right = max(g["atts"], key=lambda a: graphics[a][0])
    x1, y1, x2, y2 = graphics[right]
    bx, by = x2, max(y1, y2)                   # bottom of the right bracket
    best = None
    for txt, (tx, ty) in texts:
        if txt.lower() == "n":
            continue
        val = eval_fraction(txt, x)
        if val is None:
            continue
        d = math.hypot(tx - bx, ty - by)
        if d < 80 and (best is None or d < best[0]):
            best = (d, val, txt)
    return best


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cdxml")
    ap.add_argument("--density", type=float, required=True, help="g/cm^3")
    ap.add_argument("--x", type=float, default=None,
                    help="value of x if the subscripts are written x and 1-x")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    nodes, bonds, graphics, groups, texts = read_cdxml(args.cdxml)
    leaves = leaf_groups(groups)
    if not leaves:
        raise SystemExit("No bracket group with two crossing bonds found. Put one "
                         "bracket pair around each repeat unit in ChemDraw.")
    leaves.sort(key=lambda g: min(graphics[a][0] for a in g["atts"]))

    smiles_list, fractions = [], []
    for k, g in enumerate(leaves, start=1):
        smi = group_to_smiles(g, nodes, bonds, graphics)
        if len(leaves) == 1:
            frac, how = 1.0, "single unit"
        else:
            hit = fraction_for(g, graphics, texts, args.x)
            if hit is None:
                raise SystemExit(f"[unit{k}] no subscript label found next to its bracket")
            frac, how = hit[1], f"label '{hit[2]}'"
        print(f"[unit{k}] fraction {frac:g} ({how})")
        smiles_list.append(smi)
        fractions.append(frac)

    if abs(sum(fractions) - 1.0) > 1e-6:
        raise SystemExit(f"Fractions add up to {sum(fractions):g}, not 1. "
                         "Check the labels (or give --x).")

    results = []
    for k, smi in enumerate(smiles_list, start=1):
        label = f"unit{k}"
        smi = confirm(smi, label, args.yes)
        try:
            r = analyze_unit(smi)
        except ValueError as e:
            raise SystemExit(f"[{label}] {e}")
        print(f"[{label}] x={fractions[k-1]:g}  groups={r['groups']}  "
              f"MW={r['molecular_weight']:.3f}  Vw(alone)={r['vdw_volume']:.3f}")
        out = annotate_unit(r, f"annotated_{label}.png")
        print(f"[{label}] annotated groups/overlaps: {Path(out).resolve()}")
        results.append(r)

    c = combine(results, fractions, args.density)
    print("\n--- RESULT ---")
    print(f"Group volume        {c['group_volume']:.4f} cm^3/mol")
    print(f"Overlap (groups)    {c['inter_group_volume']:.4f} cm^3/mol")
    print(f"Overlap (connect.)  {c['connection_volume']:.4f} cm^3/mol")
    print(f"Vw                  {c['vdw_volume']:.4f} cm^3/mol")
    print(f"MW (per avg. unit)  {c['molecular_weight']:.4f} g/mol")
    print(f"Density             {args.density} g/cm^3")
    print(f"FFV                 {c['ffv']:.4f}")


if __name__ == "__main__":
    main()
