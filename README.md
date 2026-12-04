# wst_21cm

Wavelet scattering transform (WST) coefficients and the Fréchet Scattering Distance (FSD) for 2D 21cm slices.
Extracted from [astro-ML/21cmDiffusion2](https://github.com/astro-ML/21cmDiffusion2). For now, until publication of the accompanying paper, please cite this code repository https://github.com/astro-ML/wst_21cm when making use of the code. 

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python wst_21cm.py compare simulated.npz generated.npz --out results/   # FSD + plot
python wst_21cm.py coefs slices.npz --out results/                      # one set only
python wst_21cm.py selftest                                             # quick check
```

**Input:** `.npy`/`.npz` with shape `(N, W, H)` or `(N, C, W, H)`. W and H must be divisible by 2^J. For a `.npz` with several arrays, pick one with `--key`.

**Options:** `--J 4` (scales) · `--L 4` (orientations) · `--mode reduced|full|reduced_spatial`

**Output:** `wst_results.json` (FSD per field, settings), `coefs_*.npy`, `coefficients.png`.

Both sets are scaled to [0, 1] with a shared range before the transform. The FSD is computed on log10(c + 1), one value per field. Lower means more similar.

MIT license, see `LICENSE`.
