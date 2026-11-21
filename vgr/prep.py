"""Image loading, field-of-view (ROI) masks and U-Net inference helpers (full image / tiled)."""
import cv2
import numpy as np
import torch
from PIL import Image


def load_rgb(path):
    """Image file -> H x W x 3 uint8 RGB."""
    return np.array(Image.open(path).convert('RGB'))


# --------------------------------------------------------------------------- binary mask utilities
def largest_cc(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask.astype(np.uint8)
    k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (lab == k).astype(np.uint8)


def fill_holes(mask):
    """Fill background components that do not touch the image border."""
    m = mask.astype(np.uint8)
    n, lab = cv2.connectedComponents(1 - m, connectivity=4)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    holes = ~np.isin(lab, border) & (m == 0)
    return (m | holes).astype(np.uint8)


def remove_small_cc(mask, min_size):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_size
    return keep[lab].astype(np.uint8)


def _kern(n, s):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(n * s)) | 1,) * 2)


# --------------------------------------------------------------------------- ROI (field of view)
def fov_roi(img, thr=3):
    """Generic field-of-view mask: everything that is not black background.
    max(R, G, B) > thr -> open / close -> largest component -> fill holes. uint8 0/1."""
    s = img.shape[1] / 780.0
    m = (img.max(axis=2) > thr).astype(np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, _kern(5, s)), cv2.MORPH_CLOSE, _kern(15, s))
    return fill_holes(largest_cc(m))


def roi_mask_optos(img, red_ratio=1.05, min_val=25, max_val=250, close=15, erode=9, hull=True):
    """Retina ROI of an Optos pseudo-colour ultra-widefield image (R = red laser, G = green laser):
    excludes eyelids / lashes (green-dominant or saturated) and the black frame. uint8 0/1."""
    s = img.shape[1] / 780.0
    r = img[..., 0].astype(np.float32)
    g = img[..., 1].astype(np.float32)
    m = ((r > red_ratio * g) & (r > min_val)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _kern(5, s))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _kern(close, s))
    m = fill_holes(largest_cc(m))
    if hull:
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m = cv2.fillPoly(np.zeros_like(m), [cv2.convexHull(np.vstack(cnts))], 1)
    valid = ((np.maximum(r, g) > min_val) & (g < max_val)).astype(np.uint8)
    valid = cv2.morphologyEx(valid, cv2.MORPH_OPEN, _kern(5, s))
    m = largest_cc(m & valid)
    if erode > 0:
        m = cv2.erode(m, _kern(erode, s))
    return m


def center_roi(roi, frac=0.5):
    """Central disc of the ROI (centre = ROI centroid, radius = frac x equivalent radius)."""
    ys, xs = np.nonzero(roi)
    if len(xs) == 0:
        return roi
    r = frac * np.sqrt(len(xs) / np.pi)
    yy, xx = np.ogrid[:roi.shape[0], :roi.shape[1]]
    disk = (yy - ys.mean()) ** 2 + (xx - xs.mean()) ** 2 <= r ** 2
    return (roi.astype(bool) & disk).astype(np.uint8)


# --------------------------------------------------------------------------- U-Net inference
def _blend_window(n):
    w = np.hanning(n + 2)[1:-1]
    w = np.outer(w, w).astype(np.float32)
    return np.maximum(w, 1e-3)


def to_tensor(img, invert=False):
    """H x W x 3 uint8 -> 1 x 3 x H x W float tensor in [0, 1]."""
    x = torch.from_numpy(img.astype(np.float32) / 255.).permute(2, 0, 1)[None]
    return 1.0 - x if invert else x


def fill_outside(img, roi):
    """Fill the area outside the ROI with the mean colour inside it (keeps the ROI border from being segmented as a vessel)."""
    fill = img[roi > 0].mean(axis=0).astype(img.dtype)
    return np.where(roi[..., None] > 0, img, fill)


def predict_full(model, img, device, net_size=512, invert=False, use_grad=False):
    """Whole image resized to net_size, one forward pass -> probability map at the original resolution."""
    H, W = img.shape[:2]
    x = to_tensor(cv2.resize(img, (net_size, net_size), interpolation=cv2.INTER_AREA), invert)
    with torch.set_grad_enabled(use_grad):
        p = torch.sigmoid(model(x.to(device)))[0, 0].detach().cpu().numpy()
    return cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR)


def predict_tiles(model, img, roi, device, tile, stride=None, net_size=512, min_cov=0.2, invert=False, use_grad=False):
    """Tiles that overlap the ROI by at least min_cov are resized to net_size, predicted and blended with a Hann window.
    Returns (probability map, number of tiles); outside the ROI the map is 0."""
    H, W = img.shape[:2]
    stride = stride or tile // 2
    ys = list(range(0, max(H - tile, 0) + 1, stride))
    xs = list(range(0, max(W - tile, 0) + 1, stride))
    if ys[-1] + tile < H:
        ys.append(H - tile)
    if xs[-1] + tile < W:
        xs.append(W - tile)
    img_f = fill_outside(img, roi)
    win = _blend_window(tile)
    acc = np.zeros((H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    n = 0
    for y in ys:
        for x in xs:
            if roi[y:y + tile, x:x + tile].mean() < min_cov:
                continue
            patch = cv2.resize(img_f[y:y + tile, x:x + tile], (net_size, net_size), interpolation=cv2.INTER_CUBIC)
            t = to_tensor(patch, invert).to(device)
            with torch.set_grad_enabled(use_grad):
                p = torch.sigmoid(model(t))[0, 0].detach().cpu().numpy()
            p = cv2.resize(p, (tile, tile), interpolation=cv2.INTER_AREA)
            acc[y:y + tile, x:x + tile] += p * win
            wsum[y:y + tile, x:x + tile] += win
            n += 1
    prob = np.where(wsum > 0, acc / np.maximum(wsum, 1e-6), 0)
    return prob * (roi > 0), n
