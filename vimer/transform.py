"""The registration transform: a homography H followed by a polynomial field P.

    moving -> fixed :  p_fixed  = P_fwd( H . p_moving )
    fixed  -> moving:  p_moving = H^-1 . P_fwd^-1( p_fixed )     (P_bwd is the starting guess, refined by Newton steps)

transform.json
    H     : 3 x 3, moving px -> fixed px (pixel coordinates of the images given to the registrar)
    poly  : {'deg', 'norm', 'fwd', 'bwd', 'exact': 'fwd'} or null
    stats : match counts, crop box, timing
Only numpy and OpenCV are needed to apply a saved transform.
"""
import json

import cv2
import numpy as np


# --------------------------------------------------------------------------- polynomial field
def poly_terms(p, norm, deg):
    """All monomials up to degree deg in order of total degree (x^(d-k) y^k, k = 0..d): deg 3 -> 10 terms."""
    x, y = p[:, 0] / norm, p[:, 1] / norm
    t = [np.ones_like(x)]
    for d in range(1, deg + 1):
        t += [x ** (d - k) * y ** k for k in range(d + 1)]
    return np.stack(t, 1)


def fit_poly(src, dst, norm, deg):
    C, *_ = np.linalg.lstsq(poly_terms(np.asarray(src, float), norm, deg), np.asarray(dst, float) / norm, rcond=None)
    return C


def apply_poly(C, p, norm, deg):
    return poly_terms(np.asarray(p, float), norm, deg) @ np.asarray(C, float) * norm


def poly_map(poly, p, direction='fwd'):
    """Apply the polynomial field. The 'bwd' direction is made exact by Newton iterations on the 'fwd' field."""
    deg, norm = poly.get('deg', 3), poly['norm']
    q = apply_poly(poly[direction], p, norm, deg)
    exact = poly.get('exact')
    if exact and exact != direction:
        C, p = poly[exact], np.asarray(p, float)
        for _ in range(20):
            r = apply_poly(C, q, norm, deg) - p
            e = 0.5
            jx = (apply_poly(C, q + [e, 0], norm, deg) - apply_poly(C, q - [e, 0], norm, deg)) / (2 * e)
            jy = (apply_poly(C, q + [0, e], norm, deg) - apply_poly(C, q - [0, e], norm, deg)) / (2 * e)
            det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
            det = np.where(np.abs(det) < 1e-9, 1e-9, det)
            dq = np.stack([(jy[:, 1] * r[:, 0] - jy[:, 0] * r[:, 1]) / det,
                           (-jx[:, 1] * r[:, 0] + jx[:, 0] * r[:, 1]) / det], 1)
            q = q - dq
            if np.abs(dq).max() < 1e-3:
                break
    return q


# --------------------------------------------------------------------------- apply
def map_points(H, pts, poly=None):
    """moving px -> fixed px."""
    p = cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), np.asarray(H, float)).reshape(-1, 2)
    return poly_map(poly, p, 'fwd') if poly else p


def map_points_inverse(H, pts, poly=None):
    """fixed px -> moving px."""
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    if poly:
        p = poly_map(poly, p, 'bwd')
    return cv2.perspectiveTransform(p.reshape(-1, 1, 2), np.linalg.inv(np.asarray(H, float))).reshape(-1, 2)


def warp_image(img, H, shape, poly=None, nearest=False, step=4):
    """moving image / mask -> fixed frame of size shape = (h, w).
    step > 1 evaluates the (smooth) polynomial on a coarse grid and interpolates in between (much faster on large images)."""
    flag = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    out = cv2.warpPerspective(img, np.asarray(H, float), (shape[1], shape[0]), flags=flag)
    if not poly:
        return out
    if step > 1:
        gy, gx = np.arange(0, shape[0] + step, step), np.arange(0, shape[1] + step, step)
        xx, yy = np.meshgrid(gx, gy)
        src = poly_map(poly, np.c_[xx.ravel(), yy.ravel()], 'bwd').astype(np.float32).reshape(len(gy), len(gx), 2)
        fy, fx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32) / step
        src = cv2.remap(src, fx, fy, cv2.INTER_LINEAR)
        return cv2.remap(out, src[..., 0], src[..., 1], flag)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    src = poly_map(poly, np.c_[xx.ravel(), yy.ravel()], 'bwd').astype(np.float32)
    return cv2.remap(out, src[:, 0].reshape(shape), src[:, 1].reshape(shape), flag)


def moving_footprint(H, shape, poly=None):
    """Corners of the moving image (h, w) in the fixed frame -> (4, 2); the region where fixed -> moving is meaningful."""
    h, w = shape[:2]
    return map_points(H, [[0, 0], [w, 0], [w, h], [0, h]], poly)


# --------------------------------------------------------------------------- save / load
def save_transform(path, H, poly=None, stats=None):
    d = {'H': None if H is None else np.asarray(H, float).tolist(), 'poly': poly, 'stats': stats or {}}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(d, f, indent=1)


def load_transform(path):
    """-> {'H': 3x3 array, 'poly': dict or None, 'stats': dict}"""
    with open(path, encoding='utf-8') as f:
        d = json.load(f)
    if d.get('H') is None:
        raise ValueError(f'{path}: registration failed, no transform ({d.get("stats", {}).get("error")})')
    return {'H': np.asarray(d['H'], float), 'poly': d.get('poly'), 'stats': d.get('stats', {})}
