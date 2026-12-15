"""Draw a repeat unit with its Wu groups boxed and the bond overlaps marked.

annotate_unit(result_of_analyze_unit, "out.png") -> path of the PNG.
Coloured box + label = Wu group; red dot + label = overlap bond (Cn, volume
subtracted); a table below lists every group and overlap with its volume.
"""
from collections import Counter
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
import io

from wu_groups import WU_GROUPS
from overlaps import BOND_OVERLAPS
from calculator import classify_bond_overlap, detect_connection_sites, classify_connection

COLORS = [(46, 160, 67), (230, 160, 0), (30, 144, 220), (220, 40, 40),
          (150, 70, 200), (0, 170, 170), (230, 90, 160), (120, 120, 120)]


def _font(size, bold=False):
    names = (["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold
             else ["arial.ttf", "DejaVuSans.ttf"])
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default()


def annotate_unit(r, out_path, size=(1300, 560)):
    mol = Chem.Mol(r["mol"])
    inst = r["instances"]

    # ---- which bonds are overlaps (between two different groups) ----
    atom_inst = {a: k for k, (_, atoms) in enumerate(inst) for a in atoms}
    overlaps = []                     # (begin, end, id, volume)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in atom_inst and j in atom_inst and atom_inst[i] != atom_inst[j]:
            oid = classify_bond_overlap(mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j), b)
            if oid:
                overlaps.append((i, j, oid, BOND_OVERLAPS[oid]["overlap_volume"]))
    stars = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]

    # ---- draw the molecule ----
    d = rdMolDraw2D.MolDraw2DCairo(*size)
    d.drawOptions().padding = 0.14
    d.DrawMolecule(mol)
    d.FinishDrawing()
    img = Image.open(io.BytesIO(d.GetDrawingText())).convert("RGBA")
    xy = {a.GetIdx(): (lambda p: (p.x, p.y))(d.GetDrawCoords(a.GetIdx()))
          for a in mol.GetAtoms()}

    # ---- group boxes ----
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dl = ImageDraw.Draw(layer)
    f_lab = _font(26, True)
    order = sorted(set(n for n, _ in inst) | set(r['groups']))
    color_of = {n: COLORS[k % len(COLORS)] for k, n in enumerate(order)}
    pad = 26
    for name, atoms in inst:
        xs = [xy[a][0] for a in atoms]; ys = [xy[a][1] for a in atoms]
        box = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
        c = color_of[name]
        dl.rectangle(box, fill=c + (38,), outline=c + (255,), width=4)
        dl.text(((box[0] + box[2]) / 2, box[3] + 4), name, font=f_lab,
                fill=c + (255,), anchor="ma")
    img = Image.alpha_composite(img, layer)
    dr = ImageDraw.Draw(img)

    # ---- overlap bond markers ----
    f_ov = _font(20, True)
    for i, j, oid, v in overlaps:
        mx, my = (xy[i][0] + xy[j][0]) / 2, (xy[i][1] + xy[j][1]) / 2
        dr.ellipse((mx - 7, my - 7, mx + 7, my + 7), fill=(210, 0, 0))
        dr.text((mx, my - 12), oid, font=f_ov, fill=(210, 0, 0), anchor="ms")
    h_atoms = r.get("h_atoms", [])
    if h_atoms:
        layer2 = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d2 = ImageDraw.Draw(layer2)
        c40 = color_of["P40"]
        for idx in h_atoms:
            # put the H box outside the ring, away from the ring centre
            ring = [a_ for a_ in range(mol.GetNumAtoms())
                    if any(idx in at_ for n_, at_ in inst if n_ == "S20" and idx in at_)
                    and a_ in next(at_ for n_, at_ in inst if n_ == "S20" and idx in at_)]
            cx = sum(xy[k][0] for k in ring) / len(ring); cy = sum(xy[k][1] for k in ring) / len(ring)
            vx, vy = xy[idx][0] - cx, xy[idx][1] - cy
            L = (vx * vx + vy * vy) ** 0.5 or 1
            hx, hy = xy[idx][0] + vx / L * 42, xy[idx][1] + vy / L * 42
            d2.rectangle((hx - 17, hy - 17, hx + 17, hy + 17), fill=c40 + (50,), outline=c40 + (255,), width=3)
            bx, by = (xy[idx][0] + hx) / 2, (xy[idx][1] + hy) / 2
            d2.ellipse((bx - 6, by - 6, bx + 6, by + 6), fill=(210, 0, 0))
        img = Image.alpha_composite(img, layer2)
        dr = ImageDraw.Draw(img)
        dr.text((20, 20), "small boxes = aromatic H (P40), joined by C2 overlaps",
                font=_font(20), fill=color_of["P40"])
    sites = detect_connection_sites(mol)
    conn_id = classify_connection(sites[0], sites[1])
    conn_v = BOND_OVERLAPS[conn_id]["overlap_volume"]
    for s in stars[-1:]:   # only the right-hand link is counted per unit
        nb = mol.GetAtomWithIdx(s).GetNeighbors()[0].GetIdx()
        mx, my = (xy[s][0] + xy[nb][0]) / 2, (xy[s][1] + xy[nb][1]) / 2
        dr.ellipse((mx - 7, my - 7, mx + 7, my + 7), outline=(210, 0, 0), width=3)
    sx = xy[stars[-1]]
    dr.text((sx[0], sx[1] - 40), f"link {conn_id}", font=f_ov, fill=(210, 0, 0), anchor="ms")

    # ---- table below ----
    cnt = r['groups']
    f_t, f_h = _font(22), _font(24, True)
    rows = []
    for n in order:
        v = WU_GROUPS[n]["volume"]
        rows.append((color_of[n], f"{cnt[n]} x {n}", f"{cnt[n]} x {v:.2f} = {cnt[n]*v:.2f}"))
    oc = Counter(o[2] for o in overlaps)
    if h_atoms:
        oc['C2'] += len(h_atoms)
    orows = [(f"{oc[k]} x {k}  ({_pair(k)})", f"- {oc[k]} x {BOND_OVERLAPS[k]['overlap_volume']:.3f} = "
              f"- {oc[k]*BOND_OVERLAPS[k]['overlap_volume']:.3f}") for k in sorted(oc, key=lambda s: int(s[1:]))]
    orows.append((f"1 x {conn_id}  (polymer link)", f"- {conn_v:.3f}"))
    h = 60 + 34 * (len(rows) + len(orows) + 5)
    canvas = Image.new("RGB", (img.width, img.height + h), "white")
    canvas.paste(img.convert("RGB"), (0, 0))
    t = ImageDraw.Draw(canvas)
    y = img.height + 10
    t.text((30, y), "Wu groups (cm3/mol)", font=f_h, fill="black"); y += 38
    for c, a, b in rows:
        t.rectangle((30, y + 4, 52, y + 26), fill=c)
        t.text((64, y), a, font=f_t, fill="black"); t.text((330, y), b, font=f_t, fill="black"); y += 32
    t.text((330, y), f"sum = {r['group_volume']:.3f}", font=f_h, fill="black"); y += 46
    t.text((30, y), "Overlaps subtracted (cm3/mol)", font=f_h, fill=(210, 0, 0)); y += 38
    for a, b in orows:
        t.text((64, y), a, font=f_t, fill="black"); t.text((520, y), b, font=f_t, fill="black"); y += 32
    t.text((30, y + 10),
           f"Vw = {r['group_volume']:.3f} - {r['inter_group_volume']:.3f} - {conn_v:.3f}"
           f" = {r['vdw_volume']:.3f} cm3/mol", font=f_h, fill="black")
    canvas.save(out_path)
    return out_path


def _pair(oid):
    o = BOND_OVERLAPS[oid]
    for k in ("bond_type",):
        if k in o:
            return str(o[k])
    return oid
