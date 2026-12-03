"""Dense cross-modal matcher: MINIMA-RoMa (RoMa re-trained on MINIMA's synthetic multimodal data).

The MINIMA repository is used unmodified as a git submodule (third_party/MINIMA) with its weights in
third_party/MINIMA/weights/minima_roma.pth. The DINOv2 ViT-L backbone is downloaded by RoMa on first use.
"""
import os
import sys
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MINIMA_DIR = os.path.join(ROOT, 'third_party', 'MINIMA')
CKPT = {'roma': 'minima_roma.pth', 'roma_orig': None}       # roma_orig = original RoMa weights (torch hub download)
_MODEL = {}


def available(variant='roma'):
    return os.path.isdir(MINIMA_DIR) and (CKPT[variant] is None or os.path.exists(os.path.join(MINIMA_DIR, 'weights', CKPT[variant])))


def _kornia_compat():
    """LoFTR-style code imports `kornia.utils.grid.create_meshgrid`, which newer kornia versions removed."""
    if 'kornia.utils.grid' not in sys.modules:
        import kornia.utils
        sys.modules['kornia.utils.grid'] = types.SimpleNamespace(create_meshgrid=kornia.utils.create_meshgrid)


class _repo_context:
    """Import a third-party repository from its own root (sys.path + cwd) without polluting our modules."""

    def __init__(self, repo):
        self.repo = os.path.abspath(repo)

    def __enter__(self):
        sys.path.insert(0, self.repo)
        self.cwd = os.getcwd()
        os.chdir(self.repo)
        return self

    def __exit__(self, *exc):
        os.chdir(self.cwd)
        if self.repo in sys.path:
            sys.path.remove(self.repo)
        return False


def load(variant='roma', thr=0.2):
    """-> callable(bgr_moving, bgr_fixed) -> {'mkpts0', 'mkpts1', 'mconf'} (pixel coordinates of the input images)."""
    key = (variant, thr)
    if key not in _MODEL:
        if not os.path.isdir(MINIMA_DIR):
            raise FileNotFoundError(f'MINIMA not found at {MINIMA_DIR}: run `git submodule update --init --recursive`')
        ckpt = CKPT[variant]
        if ckpt is not None:
            ckpt = os.path.join(MINIMA_DIR, 'weights', ckpt)
            if not os.path.exists(ckpt):
                raise FileNotFoundError(f'MINIMA weights not found: {ckpt} (see weights/README.md)')
        if not hasattr(np, 'float'):                      # np.float was removed in numpy >= 1.24, MINIMA still uses it
            np.float = float
        _kornia_compat()
        args = types.SimpleNamespace(ckpt=ckpt, thr=thr, ckpt2='large')
        grad = torch.is_grad_enabled()
        with _repo_context(MINIMA_DIR):
            from load_model import load_model
            _MODEL[key] = load_model('roma', args, use_path=False)
        torch.set_grad_enabled(grad)                      # MINIMA's wrapper disables grad globally; TTA needs it back
    return _MODEL[key]


def match(img_m, img_f, variant='roma', thr=0.2):
    """RGB uint8 moving / fixed images -> (moving px, fixed px, confidence), seeded for reproducibility."""
    fn = load(variant, thr)
    torch.manual_seed(0); np.random.seed(0)
    bgr = lambda im: np.ascontiguousarray(im[..., ::-1]).astype(np.uint8)
    with torch.no_grad():
        o = fn(bgr(img_m), bgr(img_f))
    return np.asarray(o['mkpts0'], np.float32), np.asarray(o['mkpts1'], np.float32), np.asarray(o['mconf'], np.float32)
