"""Modality profiles and vessel segmentation with test-time adaptation (SGP-TTA).

A modality is described by two properties:
    wide          : wide-field image -> tiled inference (tile = W / 4, resized to 512), Hann blending, noise clean-up
                    narrow image     -> whole image resized to 512, one pass
    bright_vessel : vessels brighter than the background (angiography) -> input is inverted (the U-Net was trained on dark vessels)

The source model is a ResNet-50 U-Net trained on DRIVE (colour fundus photographs, 45 deg). SGP-TTA adapts its
BatchNorm affine parameters to every image separately (episodic) before predicting.

    seg = VesselSegmenter('SGP-TTA', checkpoint='weights/DRIVE_unet.pth', device='cuda')
    out = seg(img_rgb, get_profile('UWF'))        # {'mask', 'prob', 'raw', 'roi'}
"""
from dataclasses import dataclass, replace
import os

import cv2
import numpy as np
import torch
from skimage.morphology import skeletonize

from . import prep

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CHECKPOINT = os.path.join(ROOT, 'weights', 'DRIVE_unet.pth')

# fixed settings (identical to the paper experiments)
IMAGE_SIZE, LR, THR = 512, 1e-4, 0.5
TILE_DIV, MIN_COV = 4, 0.2
BAND = 0.015                 # clean-up (1): strip along the ROI border (fraction of width)
DENS_WIN, DENS_THR = 41, 0.12  # clean-up (2): mesh-like noise, window at 780 px and skeleton density threshold
PROTECT = 0.6                #                central disc that is never cleaned
MIN_CC = 30                  # clean-up (3): minimum component size (px at 780 px width)
METHODS = ('SGP-TTA', 'Source')


# --------------------------------------------------------------------------- modality profiles
@dataclass(frozen=True)
class Profile:
    name: str
    wide: bool                   # wide-field -> tiled inference, vessel-guided search when used as the fixed image
    bright_vessel: bool          # angiography -> invert the input of the U-Net and of the matcher
    optos: bool = False          # Optos pseudo-colour -> dedicated retina ROI (eyelids / lashes excluded)
    clean: bool = None           # None = rule (wide and not bright_vessel)
    note: str = ''

    @property
    def do_clean(self):
        return (self.wide and not self.bright_vessel) if self.clean is None else self.clean


PROFILES = {}
ALIASES = {}


def register(name, wide, bright_vessel, optos=False, clean=None, note='', aliases=()):
    PROFILES[name] = Profile(name, wide, bright_vessel, optos, clean, note)
    for a in aliases:
        ALIASES[a.upper()] = name
    return PROFILES[name]


register('CFP', wide=False, bright_vessel=False, note='colour fundus photograph (validated)', aliases=('color', 'colour', 'fundus'))
register('FAF', wide=False, bright_vessel=False, note='fundus autofluorescence', aliases=('AF',))
register('IR', wide=False, bright_vessel=False, note='infrared reflectance')
register('RFFP', wide=False, bright_vessel=False, note='red-free fundus photograph', aliases=('RNFL', 'redfree'))
register('DP', wide=False, bright_vessel=False, note='disc photograph', aliases=('SDP',))
register('FFA', wide=False, bright_vessel=True, note='fluorescein angiography', aliases=('FA', 'CFAG'))
register('ICGA', wide=False, bright_vessel=True, note='indocyanine green angiography', aliases=('ICG', 'CICG'))
register('UWF', wide=True, bright_vessel=False, optos=True, note='Optos ultra-widefield pseudo-colour (validated)')
register('UWFFA', wide=True, bright_vessel=True, note='ultra-widefield fluorescein angiography (validated)', aliases=('WFAG', 'UWFA'))
register('UWFICGA', wide=True, bright_vessel=True, note='ultra-widefield ICGA', aliases=('WICG',))
register('WFAF', wide=True, bright_vessel=False, note='wide-field autofluorescence', aliases=('WAF',))
register('WCFP', wide=True, bright_vessel=False, note='wide-field colour (non-Optos)')


def get_profile(mod, wide=None, bright_vessel=None, optos=None, clean=None):
    """Registered profile (optionally overridden). Unknown names need wide= and bright_vessel=."""
    key = ALIASES.get(str(mod).upper(), mod)
    key = key if key in PROFILES else next((k for k in PROFILES if k.upper() == str(mod).upper()), key)
    kw = {k: v for k, v in dict(wide=wide, bright_vessel=bright_vessel, optos=optos, clean=clean).items() if v is not None}
    if key in PROFILES:
        return replace(PROFILES[key], **kw) if kw else PROFILES[key]
    if wide is None or bright_vessel is None:
        raise ValueError(f'{mod!r} is not a registered modality: give wide=True/False and bright_vessel=True/False. Registered: {list(PROFILES)}')
    return Profile(str(mod), **{'optos': False, 'clean': None, **kw})


def roi_for(img, profile):
    """Field-of-view mask for an image of this modality (uint8 0/1)."""
    return prep.roi_mask_optos(img) if profile.optos else prep.fov_roi(img)


def matcher_input(img, roi, profile):
    """Image as the matcher sees it: dark vessels (angiography inverted inside the ROI), 0 outside the ROI."""
    inside = roi[..., None] > 0
    return np.where(inside, 255 - img if profile.bright_vessel else img, 0).astype(np.uint8)


# --------------------------------------------------------------------------- clean-up of wide-field masks
def clean_mask(b, roi):
    """(1) drop a strip along the ROI border, (2) drop mesh-like noise outside the central disc, (3) drop small components."""
    k = max(3, int(BAND * roi.shape[1])) | 1
    b = b & (cv2.erode(roi.astype(np.uint8), np.ones((k, k), np.uint8)) > 0)
    h7 = int(round(b.shape[0] * 780 / b.shape[1]))
    sk = skeletonize(cv2.resize(b.astype(np.uint8), (780, h7), interpolation=cv2.INTER_NEAREST) > 0)
    dense = cv2.dilate((cv2.blur(sk.astype(np.float32), (DENS_WIN,) * 2) > DENS_THR).astype(np.uint8), np.ones((9, 9), np.uint8))
    dense = cv2.resize(dense, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    outer = ~prep.center_roi(roi, PROTECT).astype(bool)
    b = b & ~(dense & outer)
    return prep.remove_small_cc(b, int(MIN_CC * (b.shape[1] / 780) ** 2)) > 0


# --------------------------------------------------------------------------- segmenter
_STATE = {}


def _load_state(checkpoint, device):
    key = (checkpoint, str(device))
    if key not in _STATE:
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f'U-Net checkpoint not found: {checkpoint} (see weights/README.md)')
        _STATE[key] = torch.load(checkpoint, map_location=device, weights_only=False)
    return _STATE[key]


def build_model(method, device, checkpoint=DEFAULT_CHECKPOINT):
    """Fresh model from the source weights: plain U-Net ('Source') or wrapped by SGP-TTA."""
    import segmentation_models_pytorch as smp
    m = smp.Unet(encoder_name='resnet50', encoder_weights=None, in_channels=3, classes=1, activation=None).to(device)
    m.load_state_dict(_load_state(checkpoint, device))
    if method == 'Source':
        return m.eval()
    if method == 'SGP-TTA':
        from .sgp_tta import SGPTTA
        return SGPTTA(model=m, temperature=5.0, lr=LR, num_steps=1, entropy_weight=1.0, skeleton_weight=1.0, dilate_radius=2)
    raise ValueError(f'unknown method {method!r}, one of {METHODS}')


class VesselSegmenter:
    """Vessel probability / mask for one image, with test-time adaptation restarted from the source weights for every image.

    method     : 'SGP-TTA' (default) or 'Source' (no adaptation)
    checkpoint : DRIVE U-Net weights
    """

    def __init__(self, method='SGP-TTA', checkpoint=DEFAULT_CHECKPOINT, device=None):
        assert method in METHODS, f'method must be one of {METHODS}'
        self.method, self.checkpoint = method, checkpoint
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    def __call__(self, img, profile, roi=None):
        """img: H x W x 3 uint8 RGB in the ORIGINAL polarity (not inverted) -> {'mask', 'prob', 'raw', 'roi'} at full resolution."""
        if isinstance(profile, str):
            profile = get_profile(profile)
        roi = roi_for(img, profile) if roi is None else (roi > 0).astype(np.uint8)
        model = build_model(self.method, self.device, self.checkpoint)        # episodic: fresh weights for every image
        use_grad = self.method != 'Source'
        if profile.wide:
            prob, _ = prep.predict_tiles(model, img, roi, self.device, tile=img.shape[1] // TILE_DIV, net_size=IMAGE_SIZE,
                                         min_cov=MIN_COV, invert=profile.bright_vessel, use_grad=use_grad)
            raw = (prob > THR) & (roi > 0)
            mask = clean_mask(raw, roi) if profile.do_clean else raw
        else:
            prob = prep.predict_full(model, img, self.device, IMAGE_SIZE, invert=profile.bright_vessel, use_grad=use_grad)
            raw = mask = (prob > THR) & (roi > 0)
        del model
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        return {'mask': mask, 'raw': raw, 'prob': prob * (roi > 0), 'roi': roi}
