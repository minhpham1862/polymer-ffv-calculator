"""Split a whole copolymer picture into one image per bracketed repeat unit.

The drawing is expected like:  [ ( unit A )x ( unit B )1-x ]n   (the outer
[ ]n is optional).  Round brackets are found as tall, curved, centred strokes,
the arcs are erased, each unit is cut out between its bracket pair, and a '*'
is drawn on the bond that crossed each bracket so MolScribe sees the two
connection points.  A picture 'bracket_detection.png' shows what was found.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _runs(mask):
    """longest vertical dark run (length, top, bottom) for every column"""
    H, W = mask.shape
    out = np.zeros((W, 3), int)
    for x in range(W):
        best = cur = 0
        b = (0, 0, 0)
        for y in range(H):
            if mask[y, x]:
                cur += 1
                if cur > best:
                    best = cur
                    b = (cur, y - cur + 1, y)
            else:
                cur = 0
        out[x] = b
    return out


def find_brackets(mask):
    ys, xs = np.where(mask)
    ink_h = ys.max() - ys.min() + 1
    mid = (ys.max() + ys.min()) / 2
    runs = _runs(mask)
    thr = 0.20 * ink_h
    bands, s = [], None
    for x in range(mask.shape[1] + 1):
        on = x < mask.shape[1] and runs[x, 0] >= thr
        if on and s is None:
            s = x
        if not on and s is not None:
            e = x - 1
            k = s + int(np.argmax(runs[s:e + 1, 0]))
            bands.append((s, e, k, *runs[k]))
            s = None
    found = []
    for s, e, k, ln, top, bot in bands:
        square = ln >= 0.85 * ink_h
        if abs((top + bot) / 2 - mid) > 0.18 * ink_h:
            continue
        if not square:
            # a round bracket's arc keeps going sideways past both ends of
            # the straight part; a free-ended bond (e.g. a methyl) does not
            def ink_beyond(y0, y1):
                lo, hi = sorted((y0, y1))
                win = mask[max(lo, 0):hi, max(k - 22, 0):k + 22]
                cols = np.where(win.any(axis=0))[0] + max(k - 22, 0)
                return any(abs(c - k) >= 5 for c in cols)
            if not (ink_beyond(top - 18, top - 3) and ink_beyond(bot + 3, bot + 18)):
                continue
        found.append({"x0": s, "x1": e, "xc": k, "top": top, "bot": bot, "square": square})
    return found, ink_h


def pair_units(brackets):
    """round brackets, left to right, in pairs ( )  ->  [(left, right), ...]"""
    rnd = sorted([b for b in brackets if not b["square"]], key=lambda b: b["xc"])
    if len(rnd) % 2:
        raise ValueError(f"found {len(rnd)} round brackets (need an even number)")
    return [(rnd[i], rnd[i + 1]) for i in range(0, len(rnd), 2)]


def _erase_arc(mask, b, side=None):
    """remove one round bracket (its arc) but keep the bond that crosses it"""
    import cv2
    k, top, bot = b["xc"], b["top"], b["bot"]
    W = mask.shape[1]
    lo, hi = max(k - 45, 0), min(k + 46, W)
    win = mask[:, lo:hi].copy()
    kk = k - lo
    # cut the crossing bond away from the arc so the arc is its own piece
    for y in range(top, bot + 1):
        if win[y, max(kk - 12, 0):kk + 13].sum() >= 20:
            win[max(y - 5, 0):y + 6, max(kk - 5, 0):kk + 6] = False
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(win.astype("uint8"), connectivity=8)
    seeds = set()
    for yy in (top + 3, bot - 3):                 # upper half and lower half
        cols = np.where(lab[yy] > 0)[0]
        if len(cols):
            seeds.add(int(lab[yy, cols[np.argmin(np.abs(cols - kk))]]))
    arc_top, arc_bot = top, bot
    for sd in seeds:
        if stats[sd, cv2.CC_STAT_HEIGHT] > 1.2 * (bot - top + 1) + 80:
            continue                              # leaked into something else
        arc_top = min(arc_top, stats[sd, cv2.CC_STAT_TOP])
        arc_bot = max(arc_bot, stats[sd, cv2.CC_STAT_TOP] + stats[sd, cv2.CC_STAT_HEIGHT])
        mask[:, lo:hi][lab == sd] = False
    b["arc_top"], b["arc_bot"] = int(arc_top), int(arc_bot)


_ocr = None


_ocr_error_shown = False


def _read_text(arr):
    """OCR a small black-on-white label image with RapidOCR (optional)."""
    global _ocr, _ocr_error_shown
    try:
        from rapidocr_onnxruntime import RapidOCR
        if _ocr is None:
            _ocr = RapidOCR()
        res, _ = _ocr(arr)
    except Exception as e:                       # not installed / failed to load / failed to run
        if not _ocr_error_shown:
            print(f"[labels] text reader unavailable: {type(e).__name__}: {e}")
            print("[labels] install it in this environment with:  pip install rapidocr-onnxruntime")
            _ocr_error_shown = True
        return None
    return "".join(str(r[1]) for r in (res or []))


def parse_label(text):
    """'0.25' -> 0.25 ; 'x' / '1-x' -> 'x' / '1-x' (symbolic) ; else None"""
    import re
    if not text:
        return None
    t = text.lower().replace(" ", "").replace(",", ".").replace("−", "-")
    if re.fullmatch(r"1?-?\(?x\)?", t) or t in ("x", "1-x"):
        return "1-x" if "1" in t else "x"
    m = re.search(r"(?<![\d.])(0?\.\d+|[01](?:\.0+)?)(?!\d)", t)
    if m:
        v = float(m.group(1))
        if 0.0 <= v <= 1.0:
            return v
    # OCR often glues a bracket piece in front: "70.75" -> take the last 0.xx
    m = re.search(r"(0?\.\d+)$", t)
    if m:
        return float(m.group(1))
    return None


def read_unit_labels(gray_mask, pairs, squares, ink_h):
    """Fraction label under the right bracket of each unit (None if unreadable)."""
    import cv2
    print("[labels] label reader v3")
    clean = gray_mask.copy()
    for b in squares:                              # outer [ ]n bracket
        clean[:, b["x0"]:b["x1"] + 1] = False
    out = []
    for i, (left, right) in enumerate(pairs):
        x_lo = right["xc"] - 35
        x_hi = right["xc"] + 90
        if i + 1 < len(pairs):
            # the next unit's bracket arc was already erased, so the label may
            # run up to (and a little past) it without being clipped
            x_hi = min(x_hi, pairs[i + 1][0]["xc"] + 14)
        r0 = right.get("arc_bot", right["bot"]) - 30
        region = clean[max(r0, 0):r0 + 130, max(x_lo, 0):x_hi]
        if region.size == 0 or not region.any():
            out.append(None)
            continue
        img = np.where(region, 0, 255).astype("uint8")
        img = cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        img = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(f"label_{i + 1}.png", img)            # what the reader was shown
        txt = _read_text(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))
        print(f"[labels] unit {i + 1}: text reader saw {txt!r}  (picture: label_{i + 1}.png)")
        out.append(parse_label(txt) if txt is not None else None)
    return out


def cut_units(image_path, outdir=".", cuts=None):
    img = Image.open(image_path).convert("RGB")
    gray = np.array(img.convert("L"))
    mask = gray < 140
    if cuts:
        xs = sorted(cuts)
        if len(xs) % 2:
            raise ValueError("--cuts needs an even number of x positions")
        brackets = [{"x0": x, "x1": x, "xc": x, "top": 0, "bot": 0, "square": False} for x in xs]
        ys, _ = np.where(mask)
        ink_h = ys.max() - ys.min() + 1
    else:
        brackets, ink_h = find_brackets(mask)
    pairs = pair_units(brackets)

    # debug picture
    dbg = img.copy()
    d = ImageDraw.Draw(dbg)
    for b in brackets:
        col = (0, 160, 0) if b["square"] else (230, 0, 0)
        d.line([(b["xc"], 0), (b["xc"], dbg.height)], fill=col, width=2)
    dbg.save(Path(outdir) / "bracket_detection.png")

    work = mask.copy()
    for left, right in pairs:
        if left["top"]:
            _erase_arc(work, left, "L")
            _erase_arc(work, right, "R")

    squares = [b for b in brackets if b["square"]]
    cut_units.labels = read_unit_labels(work, pairs, squares, ink_h)   # numbers under the brackets
    # now wipe the labels so they cannot disturb the structure recognition
    for left, right in pairs:
        if left["top"]:
            r0 = right.get("arc_bot", right["bot"]) - 14
            work[max(r0, 0):r0 + 90, max(right["xc"] - 28, 0):right["xc"] + 30] = False
    import cv2
    paths = []
    for n, (left, right) in enumerate(pairs, start=1):
        xa, xb = left["xc"] + 8, right["xc"] - 8
        sub = work[:, xa:xb].astype("uint8")
        # keep only the biggest connected piece = the repeat unit; arc tips and
        # the x / 1-x subscripts are separate small pieces and are dropped
        # atom letters (N, O, Cl) do not touch their bonds, so join pieces that
        # are close together before looking for the biggest one
        r = max(5, int(0.032 * ink_h))
        joined = cv2.dilate(sub, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        nlab, lab, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        unit = (lab == big) & (sub > 0)
        ys_, xs_ = np.where(unit)
        x0, x1, y0, y1 = xs_.min(), xs_.max(), ys_.min(), ys_.max()
        pad = 90
        margin = 25
        h = (y1 - y0 + 1) + 2 * margin
        w = (x1 - x0 + 1) + 2 * pad
        canvas = Image.new("L", (w, h), 255)
        piece = np.where(unit[y0:y1 + 1, x0:x1 + 1], 0, 255).astype("uint8")
        canvas.paste(Image.fromarray(piece), (pad, margin))
        dr = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("arial.ttf", 34)
        except OSError:
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", 34)
            except OSError:
                font = ImageFont.load_default()
        # bond stub at each end of the unit -> extend it and add '*'
        lrows = np.where(unit[y0:y1 + 1, x0:x0 + 3].any(axis=1))[0]
        rrows = np.where(unit[y0:y1 + 1, x1 - 2:x1 + 1].any(axis=1))[0]
        if len(lrows):
            ry = margin + int(np.median(lrows))
            dr.line([(pad - 50, ry), (pad, ry)], fill=0, width=4)
            dr.text((pad - 84, ry - 22), "*", fill=0, font=font)
        if len(rrows):
            ry = margin + int(np.median(rrows))
            xe = pad + (x1 - x0 + 1)
            dr.line([(xe, ry), (xe + 50, ry)], fill=0, width=4)
            dr.text((xe + 54, ry - 22), "*", fill=0, font=font)
        p = Path(outdir) / f"unit_{n}.png"
        canvas.save(p)
        paths.append(str(p))
    return paths
