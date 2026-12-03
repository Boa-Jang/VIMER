"""Vessel-guided multimodal retinal registration (single pass).

    fixed F, moving M  (+ vessel masks V_F, V_M)
     |- [search]  only when F is wide-field and M is not: chamfer search of M's thick-vessel skeleton over V_F
     |            (FFT correlation over a scale x rotation grid, Powell refinement) -> similarity A -> crop F to M's scale (F')
     |- [match]   dense matcher (MINIMA-RoMa) once on (M, F') -> ~10,000 correspondences -> RANSAC homography H1
     |- [refine]  residuals of the SAME correspondences after H1 -> local-coherence filter AND vessel gate
     |            (both end points on vessels) -> trimmed-least-squares cubic polynomial P
     '- output: H = crop frame o H1 (moving px -> fixed px) and P in fixed coordinates:  moving -> fixed = P(H p)

Inputs are dicts (see `make_sample`):
    {'img': H x W x 3 uint8 (matcher input: dark vessels, 0 outside the ROI), 'roi': H x W bool/uint8,
     'mask': H x W bool vessel mask, 'wide': bool}
"""
import time

import cv2
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from . import matcher as _matcher
from .transform import fit_poly, apply_poly


def make_sample(img_matcher, roi, mask, wide):
    return {'img': np.ascontiguousarray(img_matcher), 'roi': np.asarray(roi) > 0, 'mask': np.asarray(mask) > 0, 'wide': bool(wide)}


class Registrar:
    """
    s_rel, ang   : search grid: relative scale (moving ROI width / fixed width) range (lo, hi, n_log_steps) and rotation (lo, hi, step) in degrees
    margin       : crop box margin per side (fraction)
    deg, thr     : polynomial degree and trimmed-LS residual threshold (fixed px); thr also sets the coherence tolerance
    knn          : neighbours of the local-coherence graph
    filt         : 'coh+vessel' (default) | 'coh' | 'mag'
    refine       : False -> homography only
    rematch      : True -> two-stage variant (re-run the matcher on the warped moving image before the polynomial)
    matcher, thr_match : MINIMA variant and confidence threshold
    """

    def __init__(self, s_rel=(0.20, 0.40, 15), ang=(-12, 12, 3), margin=0.15, deg=3, thr=3.0, knn=30, filt='coh+vessel',
                 refine=True, rematch=False, matcher='roma', thr_match=0.2, device=None):
        self.s_rel, self.ang, self.margin, self.deg, self.thr, self.knn, self.filt = s_rel, ang, margin, deg, thr, knn, filt
        self.refine, self.rematch, self.matcher, self.thr_match = refine, rematch, matcher, thr_match
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    # ------------------------------------------------------------------ search
    @staticmethod
    def _similarity(s, a, t, c0):
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        A = np.eye(3); A[:2, :2] = s * R; A[:2, 2] = t - s * R @ c0
        return A

    @staticmethod
    def _wide_dt(mask, width, tau):
        m = mask.astype(np.uint8)
        f = m.shape[1] / width
        dt = cv2.resize(cv2.distanceTransform(1 - m, cv2.DIST_L2, 3) / f, (width, int(round(m.shape[0] / f))), interpolation=cv2.INTER_AREA)
        return np.minimum(dt, tau).astype(np.float32), f

    def search(self, fixed, moving, W=512, tau_w=1.5, r_min=2.0 / 770):
        """-> (similarity A: moving px -> fixed px, best score, second-best score)."""
        mm = moving['mask'].astype(np.uint8)
        dtm = cv2.distanceTransform(mm, cv2.DIST_L2, 3)
        ys, xs = np.nonzero(skeletonize(mm > 0) & (dtm >= r_min * mm.shape[1]))          # skeleton of thick vessels
        if len(xs) < 20:
            raise RuntimeError('moving vessel mask too sparse for the search')
        pts = np.stack([xs, ys], 1).astype(np.float32)
        ry, rx = np.nonzero(moving['roi'])
        c0, mw = np.array([rx.mean(), ry.mean()]), float(rx.max() - rx.min())
        dt, f = self._wide_dt(fixed['mask'], W, tau_w)
        phi = 1 - dt / tau_w                                                             # soft chamfer map of the fixed vessels
        H_, W_ = phi.shape
        N = 1 << int(np.ceil(np.log2(max(H_, W_) * 2)))
        dev = self.device
        Phi = torch.zeros(N, N, device=dev); Phi[:H_, :W_] = torch.from_numpy(phi).to(dev)
        FPhi = torch.fft.rfft2(Phi)
        pc = torch.from_numpy(pts - c0.astype(np.float32)).to(dev)
        ones = torch.ones(len(pc), device=dev)
        lo, hi, n = self.s_rel
        scales = np.exp(np.linspace(np.log(lo), np.log(hi), n))
        angs = np.arange(self.ang[0], self.ang[1] + 1e-6, self.ang[2])
        cand = []
        for s_rel in scales:
            sig = s_rel * W / mw
            for a in np.radians(angs):
                R = torch.tensor([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=torch.float32, device=dev)
                q = (pc @ R.T) * sig
                T = torch.zeros(N, N, device=dev)
                T.index_put_((torch.round(q[:, 1]).long() % N, torch.round(q[:, 0]).long() % N), ones, accumulate=True)
                sc = torch.fft.irfft2(FPhi * torch.conj(torch.fft.rfft2(T)), s=(N, N))[:H_, :W_] / len(q)
                k = int(torch.argmax(sc)); ty, tx = divmod(k, W_)
                cand.append((float(sc[ty, tx]), float(s_rel), float(a), tx, ty))
        cand.sort(reverse=True)
        sc, s_rel, a, tx, ty = cand[0]
        A0 = self._similarity(f * s_rel * W / mw, a, f * np.array([tx, ty], float), c0)
        A = self._powell(A0, pts, c0, fixed['mask'])
        return A, sc, cand[1][0]

    def _powell(self, A0, pts, c0, fmask, width=1024, tau=4.0):
        """Refine the 4 similarity parameters (log scale, rotation, translation) on the truncated distance transform."""
        dt, f = self._wide_dt(fmask, width, tau)
        M = A0[:2, :2]; t0 = (A0 @ np.r_[c0, 1])[:2]
        x0 = np.array([np.log(np.sqrt(abs(np.linalg.det(M)))), np.arctan2(M[1, 0], M[0, 0]), t0[0], t0[1]])
        pc = pts - c0
        n = len(pc); cols = 1024; pad = (-n) % cols

        def cost(x):
            A = self._similarity(np.exp(x[0]), x[1], x[2:4], c0)
            q = np.pad((pc @ A[:2, :2].T + x[2:4]) / f, ((0, pad), (0, 0)), constant_values=-1).astype(np.float32).reshape(-1, cols, 2)
            v = cv2.remap(dt, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderValue=tau).ravel()[:n]
            return float(v.mean())

        r = minimize(cost, x0, method='Powell', options={'xtol': 1e-3, 'ftol': 1e-4, 'maxfev': 600})
        return self._similarity(np.exp(r.x[0]), r.x[1], r.x[2:4], c0)

    def crop(self, fixed, moving, A, mask=None):
        """Crop the fixed image around the projected moving ROI (+ margin) and resample it to the moving scale.
        -> (crop, frame = (x0, y0, s)[, cropped mask]) with crop px -> fixed px: p * s + (x0, y0)."""
        im = fixed['img']
        ry, rx = np.nonzero(moving['roi'])
        c = np.array([[rx.min(), ry.min()], [rx.max(), ry.min()], [rx.max(), ry.max()], [rx.min(), ry.max()]], float)
        q = cv2.perspectiveTransform(c.reshape(-1, 1, 2), A).reshape(-1, 2)
        (x0, y0), (x1, y1) = q.min(0), q.max(0); w, h = x1 - x0, y1 - y0
        m = self.margin
        x0, y0 = max(0, int(x0 - m * w)), max(0, int(y0 - m * h))
        x1, y1 = min(im.shape[1], int(x1 + m * w)), min(im.shape[0], int(y1 + m * h))
        s = float(np.sqrt(abs(np.linalg.det(A[:2, :2]))))
        size = (int(round((x1 - x0) / s)), int(round((y1 - y0) / s)))
        out = cv2.resize(np.ascontiguousarray(im[y0:y1, x0:x1]), size, interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR)
        if mask is None:
            return out, (x0, y0, s)
        return out, (x0, y0, s), cv2.resize(np.ascontiguousarray(mask[y0:y1, x0:x1]).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

    # ------------------------------------------------------------------ match + refine
    def _match(self, img_m, img_f):
        return _matcher.match(img_m, img_f, self.matcher, self.thr_match)

    def _poly(self, src, dst, norm):
        """Trimmed least squares: refit after dropping points with residual > max(thr, 3 x median), up to 5 times."""
        keep = np.ones(len(src), bool)
        C = None
        for _ in range(5):
            if keep.sum() < 30:
                break
            C = fit_poly(src[keep], dst[keep], norm, self.deg)
            r = np.linalg.norm(apply_poly(C, src, norm, self.deg) - dst, axis=1)
            new = r < max(self.thr, 3 * np.median(r[keep]))
            if (new == keep).all():
                break
            keep = new
        return C, keep

    @staticmethod
    def _on(pts, mask):
        x, y = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
        out = np.zeros(len(pts), bool); out[ok] = mask[y[ok], x[ok]]
        return out

    def _filter(self, pw, pf, H1, mask_f, mask_m, st):
        """Which residual vectors (pw -> pf) are trusted for the polynomial: local coherence AND vessel gate.
        Falls back to looser filters when fewer than 50 points survive (recorded in st['filt_fallback'])."""
        r = np.linalg.norm(pf - pw, axis=1)
        mag = r < max(self.thr, 3 * np.median(r))
        if self.filt == 'mag':
            return mag
        v = pf - pw
        k = min(self.knn, len(pf) - 1)
        dist, idx = cKDTree(pf).query(pf, k=k + 1)
        i = np.repeat(np.arange(len(pf)), k); j = idx[:, 1:].ravel()
        ok = np.linalg.norm(v[i] - v[j], axis=1) < 2 * self.thr + 0.1 * dist[:, 1:].ravel()   # smooth fields stay connected
        n_comp, lab = connected_components(coo_matrix((np.ones(ok.sum()), (i[ok], j[ok])), shape=(len(pf),) * 2), directed=False)
        seed = r <= max(self.thr, np.median(r))                                                # component with most small residuals
        coh = lab == np.bincount(lab[seed], minlength=n_comp).argmax()
        if 'vessel' in self.filt and mask_f is not None and mask_m is not None:
            wm = cv2.warpPerspective(mask_m.astype(np.uint8), H1, (mask_f.shape[1], mask_f.shape[0]), flags=cv2.INTER_NEAREST) > 0
            gate = self._on(pw, wm) & self._on(pf, mask_f)
            st['n_vessel'] = int((coh & gate).sum())
            if (coh & gate).sum() >= 50:
                return coh & gate
            st['filt_fallback'] = 'coh'
        if coh.sum() >= 50:
            return coh
        st['filt_fallback'] = 'mag'
        return mag

    def match_and_refine(self, img_f, img_m, mask_f=None, mask_m=None):
        """-> (H1: moving px -> fixed px, poly in fixed coordinates or None, stats)."""
        pm, pf, _ = self._match(img_m, img_f)
        st = {'n_matches': int(len(pm))}
        if len(pm) < 4:
            return None, None, st
        H1, inl = cv2.findHomography(pm, pf, cv2.RANSAC)
        if H1 is None:
            return None, None, st
        st['n_inliers'] = int(inl.sum())
        if not self.refine:
            return H1, None, st
        if self.rematch:                                                   # two-stage variant
            warped = cv2.warpPerspective(img_m, H1, (img_f.shape[1], img_f.shape[0]))
            pw, pf2, _ = self._match(warped, img_f)
        else:                                                              # single pass: residuals of the same correspondences
            pw = cv2.perspectiveTransform(np.asarray(pm, np.float64).reshape(-1, 1, 2), H1).reshape(-1, 2)
            pf2 = np.asarray(pf, np.float64)
        st['n_residuals'] = int(len(pw))
        if len(pw) < 50:
            return H1, None, st
        keep = self._filter(pw, pf2, H1, mask_f, mask_m, st)
        if keep.sum() < 50:
            return H1, None, st
        norm = float(max(img_f.shape[:2]))
        Cf, kf = self._poly(pw[keep], pf2[keep], norm)
        if Cf is None:
            return H1, None, st
        st['n_poly'] = int(kf.sum())
        Cb, _ = self._poly(pf2[keep][kf], pw[keep][kf], norm)
        return H1, {'deg': self.deg, 'fwd': Cf.tolist(), 'bwd': Cb.tolist(), 'norm': norm, 'exact': 'fwd'}, st

    @staticmethod
    def _poly_to_full(poly, frame, shape):
        """Polynomial in crop coordinates -> fixed-image coordinates (exact: an affine change of frame keeps the degree)."""
        x0, y0, s = frame
        h, w = shape
        yy, xx = np.mgrid[0:h:max(1, h // 40), 0:w:max(1, w // 40)]
        g = np.c_[xx.ravel(), yy.ravel()].astype(float)
        F = lambda p: p * s + [x0, y0]
        deg, norm = poly['deg'], poly['norm'] * s
        return {'deg': deg, 'norm': norm, 'exact': 'fwd',
                'fwd': fit_poly(F(g), F(apply_poly(poly['fwd'], g, poly['norm'], deg)), norm, deg).tolist(),
                'bwd': fit_poly(F(g), F(apply_poly(poly['bwd'], g, poly['norm'], deg)), norm, deg).tolist()}

    # ------------------------------------------------------------------
    def __call__(self, fixed, moving):
        """-> {'H': 3x3 or None, 'poly': dict or None, 'stats': {...}}"""
        t0 = time.time()
        st = {}
        try:
            H, poly, st = self._run(fixed, moving)
        except Exception as e:
            H, poly = None, None
            st['error'] = f'{type(e).__name__}: {e}'
        st['sec'] = round(time.time() - t0, 3)
        return {'H': H, 'poly': poly, 'stats': st}

    def _run(self, fixed, moving):
        use_mask = 'vessel' in self.filt and self.refine
        extra = {}
        if fixed['wide'] and not moving['wide']:
            t1 = time.time()
            A, sc, sc2 = self.search(fixed, moving)
            img_f, frame, _ = self.crop(fixed, moving, A, fixed['roi'])
            mask_f = self.crop(fixed, moving, A, fixed['mask'])[2] if use_mask else None
            extra['search'] = {'frame': [float(v) for v in frame], 'score': sc, 'score2': sc2, 'A': A.tolist(), 'sec': round(time.time() - t1, 3)}
        else:
            img_f, frame = fixed['img'], None
            mask_f = fixed['mask'] if use_mask else None
        H1, poly, st = self.match_and_refine(img_f, moving['img'], mask_f, moving['mask'] if use_mask else None)
        st.update(extra)
        if H1 is None:
            st['error'] = 'too few matches' if st['n_matches'] < 4 else 'homography failed'
            return None, None, st
        if frame is not None:
            x0, y0, s = frame
            H1 = np.array([[s, 0, x0], [0, s, y0], [0, 0, 1]]) @ H1
            if poly is not None:
                poly = self._poly_to_full(poly, frame, img_f.shape[:2])
        return H1, poly, st
