"""Register two retinal images of one eye (any modalities / fields of view) and write the vessel masks and the result.

    python register.py FIXED MOVING --fixed-mod UWF --moving-mod CFP -o out/

Outputs in -o (default: ./outputs/<fixed-stem>__<moving-stem>/):
    fixed_vessels.png, moving_vessels.png        vessel masks (SGP-TTA)
    fixed_vessels_overlay.png, moving_vessels_overlay.png
    transform.json                               H (moving px -> fixed px) + polynomial field + statistics
    moving_warped.png                            moving image in the fixed frame
    checkerboard.png, blend.png                  fixed vs warped moving
    vessel_overlay.png                           fixed vessels red, warped moving vessels green, agreement yellow

The wide-field image of a wide <-> narrow pair must be the FIXED image (the search locates the narrow image inside it).
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vimer
from vimer import visualize as vis


def _save(path, rgb):
    cv2.imwrite(path, cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR))


def _downscale(img, max_size):
    h, w = img.shape[:2]
    s = max_size / max(h, w)
    if not max_size or s >= 1:
        return img, 1.0
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA), s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('fixed'); ap.add_argument('moving')
    ap.add_argument('--fixed-mod', required=True, help='modality of the fixed image, e.g. CFP, FFA, ICGA, FAF, IR, UWF, UWFFA (see vimer.PROFILES)')
    ap.add_argument('--moving-mod', required=True)
    ap.add_argument('--fixed-wide', action='store_true', help='override: treat the fixed image as wide-field (for unregistered modality names)')
    ap.add_argument('--moving-wide', action='store_true')
    ap.add_argument('--fixed-bright', action='store_true', help='override: vessels are bright (angiography)')
    ap.add_argument('--moving-bright', action='store_true')
    ap.add_argument('-o', '--out', default=None)
    ap.add_argument('--device', default=None, help='cuda / cpu (default: cuda if available)')
    ap.add_argument('--tta', default='SGP-TTA', choices=vimer.vessel.METHODS, help='vessel segmentation: SGP-TTA (default) or Source (no adaptation)')
    ap.add_argument('--checkpoint', default=vimer.vessel.DEFAULT_CHECKPOINT)
    ap.add_argument('--max-size', type=int, default=0, help='downscale images whose longest side exceeds this (0 = keep)')
    ap.add_argument('--no-refine', action='store_true', help='homography only (no polynomial refinement)')
    ap.add_argument('--rematch', action='store_true', help='two-stage variant: run the matcher again after the homography')
    ap.add_argument('--save-prob', action='store_true', help='also save the vessel probability maps')
    a = ap.parse_args()

    def prof(mod, wide, bright):
        kw = {}
        if wide:
            kw['wide'] = True
        if bright:
            kw['bright_vessel'] = True
        try:
            return vimer.get_profile(mod, **kw)
        except ValueError:
            return vimer.get_profile(mod, wide=wide, bright_vessel=bright)

    pf, pm = prof(a.fixed_mod, a.fixed_wide, a.fixed_bright), prof(a.moving_mod, a.moving_wide, a.moving_bright)
    if pm.wide and not pf.wide:
        sys.exit('The wide-field image must be the FIXED image: swap the two inputs (and their --*-mod options).')

    out = a.out or os.path.join('outputs', f'{os.path.splitext(os.path.basename(a.fixed))[0]}__{os.path.splitext(os.path.basename(a.moving))[0]}')
    os.makedirs(out, exist_ok=True)
    fixed_img, sf_ = _downscale(vimer.load_rgb(a.fixed), a.max_size)
    moving_img, sm_ = _downscale(vimer.load_rgb(a.moving), a.max_size)
    print(f'fixed  {a.fixed}  {pf.name} {fixed_img.shape[1]}x{fixed_img.shape[0]}{" (scaled %.3f)" % sf_ if sf_ != 1 else ""}')
    print(f'moving {a.moving}  {pm.name} {moving_img.shape[1]}x{moving_img.shape[0]}{" (scaled %.3f)" % sm_ if sm_ != 1 else ""}')

    # 1. vessel masks
    t0 = time.time()
    seg = vimer.VesselSegmenter(a.tta, a.checkpoint, a.device)
    segf, segm = seg(fixed_img, pf), seg(moving_img, pm)
    print(f'vessels ({a.tta}): {time.time() - t0:.1f} s  fixed {segf["mask"].mean() * 100:.1f} % of px, moving {segm["mask"].mean() * 100:.1f} %')
    for tag, img, s in (('fixed', fixed_img, segf), ('moving', moving_img, segm)):
        cv2.imwrite(os.path.join(out, f'{tag}_vessels.png'), (s['mask'] > 0).astype(np.uint8) * 255)
        _save(os.path.join(out, f'{tag}_vessels_overlay.png'), vis.overlay_mask(img, s['mask']))
        if a.save_prob:
            cv2.imwrite(os.path.join(out, f'{tag}_vessels_prob.png'), (np.clip(s['prob'], 0, 1) * 255).astype(np.uint8))

    # 2. registration
    reg = vimer.Registrar(refine=not a.no_refine, rematch=a.rematch, device=seg.device)
    fixed = vimer.make_sample(vimer.matcher_input(fixed_img, segf['roi'], pf), segf['roi'], segf['mask'], pf.wide)
    moving = vimer.make_sample(vimer.matcher_input(moving_img, segm['roi'], pm), segm['roi'], segm['mask'], pm.wide)
    r = reg(fixed, moving)
    st = r['stats']
    vimer.save_transform(os.path.join(out, 'transform.json'), r['H'], r['poly'], st)
    if r['H'] is None:
        sys.exit(f'registration failed: {st.get("error")}  ({st.get("sec")} s)')
    print(f'registration: {st["sec"]} s | matches {st.get("n_matches")} | RANSAC inliers {st.get("n_inliers")} | '
          f'vessel-gated {st.get("n_vessel", "-")} | polynomial fit on {st.get("n_poly", "-")} points'
          + (f' | search score {st["search"]["score"]:.3f} ({st["search"]["sec"]} s)' if 'search' in st else '')
          + (f' | fallback: {st["filt_fallback"]}' if 'filt_fallback' in st else '')
          + ('' if r['poly'] else ' | homography only'))

    # 3. result images (fixed frame)
    shape = fixed_img.shape[:2]
    warped = vimer.warp_image(moving_img, r['H'], shape, r['poly'])
    valid = vimer.warp_image((segm['roi'] > 0).astype(np.uint8), r['H'], shape, r['poly'], nearest=True)
    wmask = vimer.warp_image(segm['mask'].astype(np.uint8), r['H'], shape, r['poly'], nearest=True) > 0
    _save(os.path.join(out, 'moving_warped.png'), np.where(valid[..., None] > 0, warped, 0))
    _save(os.path.join(out, 'checkerboard.png'), vis.checkerboard(fixed_img, warped, valid=valid))
    _save(os.path.join(out, 'blend.png'), vis.contour(vis.blend(fixed_img, warped, valid=valid), valid))
    _save(os.path.join(out, 'vessel_overlay.png'), vis.vessel_agreement(segf['mask'] & (valid > 0), wmask, fixed_img))
    f, m = segf['mask'] & (valid > 0), wmask
    dice = 2 * (f & m).sum() / max(1, f.sum() + m.sum())
    print(f'vessel Dice inside the overlap: {dice:.3f}')
    print(f'written to {out}')


if __name__ == '__main__':
    main()
