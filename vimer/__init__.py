"""VIMER: Vessel-Informed Matching Enhancement for Retinal Registration (test-time-adapted vessel masks + dense matcher + vessel-gated polynomial refinement)."""
from .vessel import VesselSegmenter, Profile, get_profile, register, roi_for, matcher_input, PROFILES
from .register import Registrar, make_sample
from .transform import map_points, map_points_inverse, warp_image, moving_footprint, save_transform, load_transform
from .prep import load_rgb
from . import visualize

__all__ = ['VesselSegmenter', 'Profile', 'get_profile', 'register', 'roi_for', 'matcher_input', 'PROFILES',
           'Registrar', 'make_sample', 'map_points', 'map_points_inverse', 'warp_image', 'moving_footprint',
           'save_transform', 'load_transform', 'load_rgb', 'visualize', 'register_pair']


def register_pair(fixed_img, moving_img, fixed_mod, moving_mod, segmenter=None, registrar=None, fixed_roi=None, moving_roi=None):
    """Convenience: RGB images + modality names -> (result, fixed_seg, moving_seg).
    result = {'H', 'poly', 'stats'}; *_seg = {'mask', 'prob', 'raw', 'roi'}."""
    pf, pm = get_profile(fixed_mod), get_profile(moving_mod)
    if pm.wide and not pf.wide:
        raise ValueError('the wide-field image must be the fixed image (swap fixed and moving)')
    segmenter = segmenter or VesselSegmenter()
    registrar = registrar or Registrar(device=segmenter.device)
    sf, sm = segmenter(fixed_img, pf, fixed_roi), segmenter(moving_img, pm, moving_roi)
    fixed = make_sample(matcher_input(fixed_img, sf['roi'], pf), sf['roi'], sf['mask'], pf.wide)
    moving = make_sample(matcher_input(moving_img, sm['roi'], pm), sm['roi'], sm['mask'], pm.wide)
    return registrar(fixed, moving), sf, sm
