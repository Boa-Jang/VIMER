"""Simple visualisations of a registration result (all inputs RGB uint8 / bool masks, all outputs RGB uint8)."""
import cv2
import numpy as np


def to_gray3(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return np.repeat(g[..., None], 3, 2)


def overlay_mask(img, mask, color=(255, 0, 0), alpha=0.6):
    """Vessel mask drawn over the image."""
    out = img.copy()
    out[mask > 0] = (np.array(color) * alpha + out[mask > 0] * (1 - alpha)).astype(np.uint8)
    return out


def checkerboard(fixed, warped, n=8, valid=None):
    """Alternate fixed and warped-moving tiles. valid: mask of the fixed frame covered by the moving image (else all)."""
    h, w = fixed.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    cell = max(1, max(h, w) // n)
    use = ((yy // cell + xx // cell) % 2 == 1)
    if valid is not None:
        use &= valid > 0
    out = fixed.copy()
    out[use] = warped[use]
    return out


def blend(fixed, warped, alpha=0.5, valid=None):
    out = cv2.addWeighted(fixed, 1 - alpha, warped, alpha, 0)
    if valid is not None:
        out = np.where(valid[..., None] > 0, out, fixed)
    return out


def vessel_agreement(fixed_mask, warped_mask, background=None):
    """Fixed vessels red, warped moving vessels green, agreement yellow (over a grey background if given)."""
    h, w = fixed_mask.shape
    out = to_gray3(background) // 2 if background is not None else np.zeros((h, w, 3), np.uint8)
    f, m = fixed_mask > 0, warped_mask > 0
    out[f & ~m] = (255, 60, 60)
    out[m & ~f] = (60, 220, 60)
    out[f & m] = (255, 255, 0)
    return out


def contour(img, mask, color=(0, 255, 255), lw=1):
    """Outline of a mask (e.g. the moving footprint) drawn on the image."""
    out = img.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, lw)
    return out
