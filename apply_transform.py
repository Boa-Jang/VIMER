"""Apply a saved transform.json (numpy + OpenCV only; no model needed).

    python apply_transform.py out/transform.json --points 500 400 620 410        # moving px -> fixed px
    python apply_transform.py out/transform.json --inverse --points 1200 900      # fixed px -> moving px
    python apply_transform.py out/transform.json --warp moving.png fixed.png warped.png
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vimer.transform import load_transform, map_points, map_points_inverse, warp_image, moving_footprint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('transform')
    ap.add_argument('--points', type=float, nargs='+', help='x y x y ... in moving px (or fixed px with --inverse)')
    ap.add_argument('--inverse', action='store_true')
    ap.add_argument('--warp', nargs=3, metavar=('MOVING', 'FIXED', 'OUT'), help='warp MOVING into the frame of FIXED and save as OUT')
    a = ap.parse_args()
    T = load_transform(a.transform)
    if a.points:
        p = np.asarray(a.points, float).reshape(-1, 2)
        q = map_points_inverse(T['H'], p, T['poly']) if a.inverse else map_points(T['H'], p, T['poly'])
        for s, d in zip(p, q):
            print(f'({s[0]:.1f}, {s[1]:.1f}) -> ({d[0]:.1f}, {d[1]:.1f})')
    if a.warp:
        mov, fix, out = a.warp
        moving, fixed = cv2.imread(mov), cv2.imread(fix)
        w = warp_image(moving, T['H'], fixed.shape[:2], T['poly'])
        cv2.imwrite(out, w)
        print('footprint of the moving image in the fixed frame (px):', np.round(moving_footprint(T['H'], moving.shape, T['poly']), 1).tolist())
        print('written', out)


if __name__ == '__main__':
    main()
