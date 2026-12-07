# VIMER: Vessel-Informed Matching Enhancement for Retinal Registration

Code for *VIMER: Vessel-Informed Matching Enhancement for Retinal Registration Across Modalities, Devices, and Fields of View* (paper in preparation).

Registers two retinal images of the same eye across **modalities** (colour fundus, FA, ICGA, autofluorescence, infrared, ...), **devices** and **fields of view** (45° to 200° ultra-widefield) without any training on the target data. Given two images it returns their vessel masks and a transform (homography + cubic polynomial field) that maps the moving image onto the fixed one.

![VIMER overview](images/overview.png)

- **(A)** Eight modalities of one eye are segmented (step 1) and registered to the colour fundus photograph (step 2).
- **(B)** One DRIVE-trained U-Net is adapted to every image with [SGP-TTA](https://github.com/Boa-Jang/SGP-TTA); ultra-widefield images are processed in tiles.
- **(C)** When the fixed image is ultra-widefield, the thick-vessel skeleton of the moving image is matched to a soft chamfer map of the fixed vessels over scale, rotation and translation, and the fixed image is cropped around the best pose.
- **(D)** A dense matcher and RANSAC give a homography; correspondences that are locally consistent and lie on vessels are kept and fit a cubic polynomial.

```
fixed F, moving M  (+ vessel masks V_F, V_M from a test-time-adapted U-Net)
 ├─ search   only when F is wide-field and M is not: the thick-vessel skeleton of M is matched to a soft
 │           chamfer map of V_F over a scale × rotation grid (FFT correlation) → crop F around M at M's scale
 ├─ match    dense cross-modal matcher (MINIMA-RoMa), run once → ~10,000 correspondences → RANSAC homography H
 └─ refine   residuals of the same correspondences after H → keep only those that are locally coherent AND lie
             on vessels in both images → trimmed-least-squares cubic polynomial P
 output: moving → fixed = P(H · p)
```

Vessels are used for two decisions the matcher cannot make reliably across modalities: *where to look* (search) and *which correspondences to trust* (gate). The displacement itself is always measured by the matcher. Nothing is trained: the matcher uses public weights and the vessel network is adapted at test time, per image, from a single DRIVE-trained U-Net with [SGP-TTA](https://github.com/Boa-Jang/SGP-TTA). One pair takes about 1 s on a GPU after the models are loaded (plus the vessel segmentation, 5–25 s per image depending on size).

## Example: eight modalities of one eye

![Multimodal registration of one eye](images/multi_registration.png)

- **(A)** Top: original images with the rTRE of each pair (\* = wide-field fixed image, rTRE relative to its diagonal). Bottom: each image mapped into the colour-fundus coordinates with the colour-fundus vessel outline (green) on top, and the vessel Dice.
- **(B)** Sector mosaic and **(C)** checkerboard of all modalities in colour-fundus coordinates.
- **(D)** Footprints of the registered images on the ultra-widefield image.

## Installation

```bash
git clone --recursive <this repository>
cd VIMER
# PyTorch with CUDA from https://pytorch.org, then
pip install -r requirements.txt
```

Weights (see `weights/README.md`):

| file | what |
|---|---|
| `weights/DRIVE_unet.pth` | ResNet-50 U-Net trained on DRIVE (source model of the vessel segmentation), the checkpoint released with [SGP-TTA](https://github.com/Boa-Jang/SGP-TTA): [Google Drive](https://drive.google.com/drive/folders/1QS-IQ3GwHPEJgSvr_lJzYCkiFbkuqFcn?usp=drive_link) |
| `third_party/MINIMA/weights/minima_roma.pth` | MINIMA-RoMa matcher (`third_party/MINIMA/weights/download.sh`) |

The DINOv2 backbone used by RoMa is downloaded automatically on first use. If you cloned without `--recursive`: `git submodule update --init --recursive`.

## Usage

```bash
python register.py FIXED.png MOVING.png --fixed-mod UWF --moving-mod CFP -o out/
python register.py CFP.png FA.png --fixed-mod CFP --moving-mod FFA
```

`--fixed-mod` / `--moving-mod` name the modalities (`CFP`, `FAF`, `IR`, `RFFP`, `DP`, `FFA`, `ICGA`, `UWF`, `UWFFA`, `UWFICGA`, `WFAF`, `WCFP`; aliases such as `AF`, `FA`, `RNFL`, `SDP`, `ICG`, `WFAG`, `UWFA` work). A modality is fully described by two properties, so an unlisted one can be given with `--fixed-wide` / `--fixed-bright` (vessels brighter than the background, i.e. angiography) and the same for the moving image. **For a wide-field ↔ narrow-field pair the wide-field image must be the fixed image.**

Outputs (all in the fixed-image frame):

| file | content |
|---|---|
| `fixed_vessels.png`, `moving_vessels.png` (+ `_overlay.png`) | vessel masks from SGP-TTA |
| `transform.json` | `H` (moving px → fixed px), `poly` (cubic field), `stats` (match counts, search score, timing) |
| `moving_warped.png` | moving image warped onto the fixed image |
| `checkerboard.png`, `blend.png` | fixed vs warped moving; the yellow outline is the footprint of the moving image |
| `vessel_overlay.png` | fixed vessels red, warped moving vessels green, agreement yellow |

Options: `--tta Source` (no test-time adaptation), `--no-refine` (homography only), `--rematch` (two-stage variant that re-runs the matcher after the homography; same accuracy with a dense matcher, twice the time), `--max-size N` (downscale very large images), `--device cpu`.

A saved transform can be applied again without re-running the registration (numpy and OpenCV only):

```bash
python apply_transform.py out/transform.json --warp MOVING.png FIXED.png warped.png
```

**Corresponding points (optional).** No points are needed for the registration itself. To find where a location in one image lies in the other (e.g. to transfer a lesion annotation), give its pixel coordinates `x y` (origin at the top-left corner; several points as `x1 y1 x2 y2 ...`):

```bash
python apply_transform.py out/transform.json --points 500 400              # point (x, y) in the moving image -> fixed image
python apply_transform.py out/transform.json --inverse --points 1200 900   # point (x, y) in the fixed image -> moving image
```

Each point is printed as `(x, y) -> (x', y')`. Only points inside the area covered by both images are meaningful.

Python:

```python
import vimer
fixed, moving = vimer.load_rgb('UWF.png'), vimer.load_rgb('CFP.png')
result, seg_f, seg_m = vimer.register_pair(fixed, moving, 'UWF', 'CFP')      # result = {'H', 'poly', 'stats'}
warped = vimer.warp_image(moving, result['H'], fixed.shape[:2], result['poly'])
pts_fixed = vimer.map_points(result['H'], [[400, 300]], result['poly'])       # optional: point (x, y) in moving -> fixed
```

`vimer.VesselSegmenter` and `vimer.Registrar` can be used separately (e.g. with your own vessel masks: build the inputs with `vimer.make_sample`).

`demo.ipynb` walks through the same steps interactively (images → vessel masks → registration → visual check → point mapping); put your two images in `samples/` (not tracked) or edit the paths in its first cell.

## Layout

```
register.py           command line: two images -> masks + transform + visualisations
apply_transform.py    apply transform.json to points / images (numpy + OpenCV only)
demo.ipynb            notebook version of register.py with figures
vimer/
  vessel.py           modality profiles, SGP-TTA vessel segmenter (tiled inference for wide-field images)
  sgp_tta.py          SGP-TTA (progressive BatchNorm, entropy + skeleton-consistency adaptation), from https://github.com/Boa-Jang/SGP-TTA
  prep.py             image loading, field-of-view masks, U-Net inference helpers
  matcher.py          MINIMA-RoMa loader (third_party/MINIMA)
  register.py         Registrar: search -> match -> refine
  transform.py        homography + polynomial field: apply, invert, warp, save / load
  visualize.py        checkerboard, blend, vessel agreement
third_party/MINIMA    git submodule (https://github.com/LSXI7/MINIMA)
weights/              DRIVE_unet.pth (not in git)
```

## Hyper-parameters (shared by every modality and dataset)

| stage | parameter | value |
|---|---|---|
| vessels | U-Net input 512 px; wide-field tiles of W/4; [SGP-TTA](https://github.com/Boa-Jang/SGP-TTA) lr 1e-4, 1 step, temperature 5 | |
| search | chamfer map width 512 px, softness 1.5 px; relative scale [0.20, 0.40] in 15 log steps; rotation ±12° in 3° steps; crop margin 15 % | |
| match | MINIMA-RoMa (longer side 640 px), 10,000 certainty-sampled matches; OpenCV RANSAC homography, 3 px | |
| refine | coherence: k = 30 neighbours, residual vectors connected when they differ by < 6 px + 0.1 × distance, largest low-residual component; vessel gate on both end points; cubic polynomial (10 monomials per coordinate), trimmed LS with threshold max(3 px, 3 × median), ≤ 5 iterations; ≥ 50 surviving matches | |

## License

VIMER is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (Attribution-NonCommercial 4.0 International): you may use, share and adapt it for **non-commercial** purposes with appropriate credit. Commercial use requires separate written permission from the copyright holder (Boa Jang). See [`LICENSE`](LICENSE). `vimer/sgp_tta.py` comes from [SGP-TTA](https://github.com/Boa-Jang/SGP-TTA) (same license); `third_party/MINIMA` keeps its own license (Apache 2.0).

<!-- Citation: hidden until the paper is out
## Citation

Paper in preparation. The vessel segmentation uses SGP-TTA (https://github.com/Boa-Jang/SGP-TTA); please cite it as well:

```bibtex
@inproceedings{jang2027sgptta,
  title     = {Skeleton-Guided Progressive Test-Time Adaptation for Thin Curvilinear Structures},
  author    = {Jang, Boa and Lee, JunGyu and Lee, Gwanho and Choi, Jinwook and Kim, Young-Gon},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

Please also cite MINIMA (Jiang et al., CVPR 2025) and RoMa (Edstedt et al., CVPR 2024) for the matcher, and DRIVE for the vessel training data.
-->
