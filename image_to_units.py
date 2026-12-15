"""
Structure image(s) -> FFV.

Usage (one image per repeat unit, drawn with two * attachment points):
    python image_to_units.py unitA.png:0.25 unitB.png:0.75 --density 1.30
    python image_to_units.py polysulfone.png --density 1.24

A source may also be a SMILES string instead of an image (skips recognition):
    python image_to_units.py "[*]CC[*]:0.5" "[*]C(F)(F)C(F)(F)[*]:0.5" --density 1.5

Convention: in each SMILES the FIRST [*] is the left end and the SECOND [*] is
the right end. The right end of a unit bonds to the left end of the next unit.
"""
import argparse
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Draw

from overlaps import BOND_OVERLAPS
from calculator import detect_connection_sites, classify_connection
from main_fixed import analyze_unit
from annotate import annotate_unit

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_model = None


# ----------------------------------------------------------------------
# 1. image -> SMILES
# ----------------------------------------------------------------------
def stars_from_ends(molfile):
    """Repair a MolScribe result for a cut-out repeat-unit picture.

    Two things go wrong with the '*' connection marks of a unit picture:
      1. a '*' is read as a methyl group at a chain end;
      2. a bond drawn into a ring (an attachment to the middle of an aromatic
         ring, as in the indane of Matrimid) is read as a loose fragment such
         as '*CC' that is not bonded to anything.
    (2) is fixed by joining the fragment's outer atom (the '*') to the nearest
    aromatic C-H of the main molecule; (1) by turning the left-most and
    right-most terminal carbons back into '*'.  Returns a SMILES that starts
    at the left star, or None when the picture does not look like that.
    """
    from rdkit import Chem

    mol = Chem.MolFromMolBlock(molfile, sanitize=False, removeHs=False)
    if mol is None or mol.GetNumConformers() == 0:
        return None
    mol.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(mol)
    Chem.SetAromaticity(mol)              # the molfile is Kekule: find aromatic rings
    pos = mol.GetConformer().GetPositions()
    rw = Chem.RWMol(mol)

    # --- (2) loose fragments -> bond them to the nearest aromatic C-H ---
    frags = [list(f) for f in Chem.GetMolFrags(mol)]
    if len(frags) > 1:
        frags.sort(key=len, reverse=True)
        main = frags[0]
        drop = []
        for frag in frags[1:]:
            best = None
            for i in frag:
                for j in main:
                    a = mol.GetAtomWithIdx(j)
                    if not a.GetIsAromatic() or a.GetAtomicNum() != 6 or a.GetDegree() >= 3:
                        continue
                    d = float(((pos[i] - pos[j]) ** 2).sum())
                    if best is None or d < best[0]:
                        best = (d, i, j)
            if best is None:
                return None
            _, inner, target = best
            # the outer atom of the fragment becomes the star
            stars = [i for i in frag if mol.GetAtomWithIdx(i).GetAtomicNum() == 0]
            if stars:
                star = stars[0]
            else:
                star = max(frag, key=lambda i: float(((pos[i] - pos[target]) ** 2).sum()))
            rw.ReplaceAtom(star, Chem.Atom(0))
            rw.AddBond(star, target, Chem.BondType.SINGLE)
            drop += [i for i in frag if i != star]
        for i in sorted(drop, reverse=True):
            rw.RemoveAtom(i)
        mol = rw.GetMol()
        pos = mol.GetConformer().GetPositions()
        rw = Chem.RWMol(mol)

    # --- (1) end carbons -> '*' ---
    order = sorted(range(mol.GetNumAtoms()), key=lambda i: pos[i][0])
    left = order[0]
    right = order[-1]
    n_star = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 0)
    if n_star < 2:
        for idx in (left, right):
            a = rw.GetAtomWithIdx(idx)
            if a.GetAtomicNum() == 0:
                continue
            if a.GetAtomicNum() != 6 or a.GetDegree() != 1 or n_star >= 2:
                continue
            rw.ReplaceAtom(idx, Chem.Atom(0))
            n_star += 1
    new = rw.GetMol()
    try:
        Chem.SanitizeMol(new)
    except Exception:
        return None
    stars = [a.GetIdx() for a in new.GetAtoms() if a.GetAtomicNum() == 0]
    if len(stars) != 2 or len(Chem.GetMolFrags(new)) != 1:
        return None
    start = min(stars, key=lambda i: pos[i][0])
    return Chem.MolToSmiles(new, rootedAtAtom=start)


def recognize(image_path):
    """Return (smiles, engine). Tries MolScribe, then DECIMER."""
    global _model
    try:
        import torch
        from molscribe import MolScribe
        from huggingface_hub import hf_hub_download

        if _model is None:
            ckpt = hf_hub_download("yujieq/MolScribe", "swin_base_char_aux_1m.pth")
            _model = MolScribe(ckpt, device=torch.device("cpu"))
        out = _model.predict_image_file(str(image_path))
        smi = out["smiles"]
        if (smi.count("*") != 2 or "." in smi) and out.get("molfile"):
            smi = stars_from_ends(out["molfile"]) or smi
        return smi, "MolScribe"
    except ImportError:
        pass

    try:
        from DECIMER import predict_SMILES

        return predict_SMILES(str(image_path)), "DECIMER"
    except ImportError:
        pass

    raise SystemExit(
        "No structure-recognition package found. In your .venv run:\n"
        "    pip install molscribe\n"
        "(or: pip install decimer). The first run downloads model weights."
    )


# ----------------------------------------------------------------------
# 2. confirm what was recognised
# ----------------------------------------------------------------------
def confirm(smiles, label, auto_yes):
    """Draw the recognised structure and let the user accept or correct it."""
    while True:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"[{label}] recognised SMILES is invalid: {smiles}")
        else:
            out = Path(f"recognised_{label}.png")
            Draw.MolToFile(mol, str(out), size=(700, 400))
            print(f"[{label}] SMILES: {smiles}")
            print(f"[{label}] redrawn as: {out.resolve()}")
            n_star = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 0)
            if n_star != 2:
                print(f"[{label}] WARNING: found {n_star} [*] atoms, need exactly 2")
            elif auto_yes:
                return smiles
        if auto_yes and mol is not None and n_star == 2:
            return smiles
        ans = input("Enter = accept, or type a corrected SMILES, or q = quit: ").strip()
        if ans.lower() == "q":
            raise SystemExit("Aborted.")
        if ans:
            smiles = ans
        elif mol is not None and n_star == 2:
            return smiles


# ----------------------------------------------------------------------
# 3. copolymer combination
# ----------------------------------------------------------------------
def combine(units, fractions, density):
    """units: list of analyze_unit() results; fractions: mole fractions."""
    sites = [detect_connection_sites(u["mol"]) for u in units]

    vw = 0.0
    mw = 0.0
    group_volume = 0.0
    inter_group = 0.0
    connection = 0.0
    for i, u in enumerate(units):
        xi = fractions[i]
        # right end of unit i (second *) joins left end of the next unit j
        conn_i = 0.0
        for j, xj in enumerate(fractions):
            cid = classify_connection(sites[i][1], sites[j][0])
            if cid is None:
                raise ValueError(f"Connection {i}->{j} not in the overlap table")
            conn_i += xj * BOND_OVERLAPS[cid]["overlap_volume"]
        group_volume += xi * u["group_volume"]
        inter_group += xi * u["inter_group_volume"]
        connection += xi * conn_i
        mw += xi * u["molecular_weight"]
    vw = group_volume - inter_group - connection
    ffv = 1 - 1.3 * density * vw / mw
    return {
        "group_volume": group_volume,
        "inter_group_volume": inter_group,
        "connection_volume": connection,
        "vdw_volume": vw,
        "molecular_weight": mw,
        "ffv": ffv,
    }


# ----------------------------------------------------------------------
def parse_item(item, n_items):
    src, frac = item, None
    if ":" in item:
        head, tail = item.rsplit(":", 1)
        try:
            frac, src = float(tail), head
        except ValueError:
            pass
    if frac is None:
        if n_items > 1:
            raise SystemExit(f"Give a fraction for each unit, e.g. {item}:0.5")
        frac = 1.0
    return src, frac


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("units", nargs="+", help="image_or_SMILES[:mole_fraction]")
    ap.add_argument("--density", type=float, required=True, help="g/cm^3")
    ap.add_argument("--yes", action="store_true",
                    help="accept recognised structures without asking")
    args = ap.parse_args()

    items = [parse_item(u, len(args.units)) for u in args.units]
    fractions = [f for _, f in items]
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise SystemExit(f"Fractions must sum to 1 (got {sum(fractions)})")

    results = []
    for k, (src, frac) in enumerate(items, start=1):
        label = f"unit{k}"
        if Path(src).suffix.lower() in IMAGE_EXT:
            smiles, engine = recognize(src)
            print(f"[{label}] {engine} read {src}")
        else:
            smiles = src
        smiles = confirm(smiles, label, args.yes)
        try:
            r = analyze_unit(smiles)
        except ValueError as e:
            raise SystemExit(f"[{label}] {e}")
        print(f"[{label}] x={frac}  groups={r['groups']}  "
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
