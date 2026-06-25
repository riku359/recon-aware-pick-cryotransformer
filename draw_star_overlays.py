#!/usr/bin/env python
"""Draw star-file picks as bounding boxes on micrographs (CryoSegNet & CryoTransformer).

Reusable: identical copy lives in both recon-aware-pick/cryosegnet/ and
recon-aware-pick/cryotransformer/. Run it from either folder.

Outputs (full-resolution annotated JPGs):
  CryoSegNet      (green): recon-aware-pick/cryosegnet/output/star_overlays/<id>_<name>_cryosegnet.jpg
  CryoTransformer (red)  : recon-aware-pick/cryotransformer/output/star_overlay/<id>_<name>_cryotransformer.jpg

Coordinate conventions (both vertically flipped vs the displayed jpg, so we draw cy = h - Y):
  * CryoSegNet : generate_starfile.py feeds SAM a mask that is np.rot90(pred,3).T == flipud(pred),
                 so the stored Y is measured from the bottom. Box size = star's _rlnDiameter.
  * CryoTransformer: predict.py stores Y = h - y_center (CryoSparc convention).
                 Box size = per-EMPIAR nominal particle diameter (CT star has no per-pick size).

Requires numpy + opencv. With the prebuilt venvs broken, run via the base uv python + /tmp overlay:
  CSBASE=~/.local/share/uv/python/cpython-3.8.20-linux-x86_64-gnu/bin/python3.8
  PYTHONPATH=<overlay-with-cv2> $CSBASE draw_star_overlays.py

Optional CLI: pairs of "EMPIAR:N" to override which micrographs to sample, e.g.
  draw_star_overlays.py 10081:2 10345:2
"""
import os
import sys
import glob
import cv2
import numpy as np

CS_REPO = "/shared/home/v_riku_itsuji/shared_code/recon-aware-pick/cryosegnet"
CT_REPO = "/shared/home/v_riku_itsuji/shared_code/recon-aware-pick/cryotransformer"
TESTDS = "/shared/home/v_riku_itsuji/shared_data/test_dataset"
CS_OUT = os.path.join(CS_REPO, "output", "star_overlays")
CT_OUT = os.path.join(CT_REPO, "output", "star_overlay")

# Nominal particle diameters (px) per EMPIAR; used for CryoTransformer box size.
NOMINAL_DIAM = {10028: 224, 10081: 154, 10345: 149, 11056: 164,
                10532: 174, 10093: 172, 10017: 108}

# Default (empiar_id, number_of_micrographs_to_sample)
DEFAULT_TARGETS = [(10081, 2), (10028, 1), (10345, 2), (10093, 1), (10532, 1)]


def parse_star(path):
    """micrograph_basename -> list of (x, y, diam_or_None)."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            t = line.split()
            if len(t) < 3 or not t[0].endswith(".mrc"):
                continue
            try:
                x, y = float(t[1]), float(t[2])
            except ValueError:
                continue
            diam = None
            if len(t) >= 4:
                try:
                    d = float(t[3])
                    if d > 0:
                        diam = d
                except ValueError:
                    pass
            out.setdefault(t[0][:-4], []).append((x, y, diam))
    return out


def ct_star_for(empiar):
    g = glob.glob(os.path.join(CT_REPO, "output", "predictions",
                               f"*EMPIAR_{empiar}_*", "*star_file.star"))
    return g[0] if g else None


def draw(img_bgr, coords, color, default_diam):
    """Boxes centered at (x, h - y); both pickers store Y from the bottom."""
    h, w = img_bgr.shape[:2]
    th = max(2, default_diam // 18)
    n = 0
    for (x, y, diam) in coords:
        cx, cy = int(round(x)), int(round(h - y))
        r = int(diam) // 2 if diam else default_diam // 2
        cv2.rectangle(img_bgr, (cx - r, cy - r), (cx + r, cy + r), color, th)
        n += 1
    return n


def main(targets):
    os.makedirs(CS_OUT, exist_ok=True)
    os.makedirs(CT_OUT, exist_ok=True)
    for empiar, k in targets:
        diam = NOMINAL_DIAM.get(empiar, 150)
        cs_star = parse_star(os.path.join(CS_REPO, "output", "star_files", f"{empiar}.star"))
        ct_star = parse_star(ct_star_for(empiar))
        imgs = sorted(glob.glob(os.path.join(TESTDS, str(empiar), "images", "*.jpg")))[:k]
        for ip in imgs:
            name = os.path.basename(ip)[:-4]
            base = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
            if base is None:
                print("skip (unreadable):", ip); continue
            bgr = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)

            cs_img = bgr.copy()
            n_cs = draw(cs_img, cs_star.get(name, []), (0, 255, 0), diam)
            cv2.imwrite(os.path.join(CS_OUT, f"{empiar}_{name}_cryosegnet.jpg"),
                        cs_img, [cv2.IMWRITE_JPEG_QUALITY, 90])

            ct_img = bgr.copy()
            n_ct = draw(ct_img, ct_star.get(name, []), (0, 0, 255), diam)
            cv2.imwrite(os.path.join(CT_OUT, f"{empiar}_{name}_cryotransformer.jpg"),
                        ct_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(f"{empiar} {name}: CS={n_cs} CT={n_ct}")
    print("DONE  CS ->", CS_OUT, "\n      CT ->", CT_OUT)


if __name__ == "__main__":
    tg = DEFAULT_TARGETS
    if len(sys.argv) > 1:
        tg = [(int(a.split(":")[0]), int(a.split(":")[1])) for a in sys.argv[1:]]
    main(tg)
