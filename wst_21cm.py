"""
wst_21cm.py — Wavelet scattering transform (WST) analysis of 2D 21cm slices.

Extracted and made standalone from astro-ML/21cmDiffusion2 (commit e63e570):
  - src/utils.py:    compute_s1_spatial_avg, get_scatter_coefs,
                     scattering_distance, get_scatter_distances
  - src/evaluate.py: the "scatter distance" evaluation step (normalise to
                     [0, 1], J=L=4, mode="reduced", log10(c + 1), FSD per field)
  - src/plotting.py: coefficient comparison plot (simplified)
Dependencies on 21cmFAST, powerbox, torch and the diffusion code are removed.

Usage:
    # coefficients of one set of slices
    python wst_21cm.py coefs slices.npz --out results/

    # compare two sets (e.g. simulated vs generated): coefficients, Frechet
    # Scattering Distance (FSD) per field, comparison plot
    python wst_21cm.py compare simulated.npz generated.npz --out results/

    # self-test on synthetic Gaussian random fields (no data needed)
    python wst_21cm.py selftest --out results/

Input files: .npy or .npz with an array of shape (N, W, H) or (N, C, W, H)
(N slices, C fields such as brightness temperature and density). For .npz the
array is taken from --key (default: the first array in the file).
W and H must be divisible by 2**J.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from kymatio.numpy import Scattering2D
from scipy.linalg import sqrtm


# --- Scattering coefficients (from src/utils.py) -------------------------------


def compute_s1_spatial_avg(coefs, j, J):
    """Average (and std) of first-order coefficients over directions, per scale j1."""
    avg, std = [], []
    for j1 in range(J):
        avg.append(coefs[:, :, j[:, 0] == j1].mean(axis=2, keepdims=True))
        std.append(coefs[:, :, j[:, 0] == j1].std(axis=2, keepdims=True))
    return avg, std


def get_scatter_coefs(slices: np.ndarray, J: int, L: int, mode: str = "reduced"):
    """
    Compute scattering coefficients for each slice.

    slices: array (N, C, W, H). Coefficients are averaged over space unless
    2**J equals the image size.

    Modes:
    - full: all coefficients (with j2 > j1)
            number of coefficients = 1 + J*L + J*(J-1)*L**2/2
            returns (coefs, s_order, j, l)
    - reduced: average over all directions
            number of coefficients = 1 + J + J*(J-1)/2
            returns (coefs, s_order, j, l_std)   l_std = spread over directions
    - reduced_spatial: average only over coefficients with the same |l1 - l2|
            number of coefficients = 1 + J + J*(J-1)*L/2
            returns (coefs, s_order, j, l_diff)

    coefs has shape (N, C, n_coefs); s_order gives the scattering order (0, 1, 2)
    of each coefficient and j its scale(s).
    """
    N, C, W, H = slices.shape
    if W % 2**J or H % 2**J:
        raise ValueError(f"slice size {W}x{H} must be divisible by 2**J = {2**J}")

    scattering = Scattering2D(J=J, L=L, shape=(W, H), out_type="list")
    res = scattering(slices)

    spatial_avg = not (2**J == W and 2**J == H)

    c_arr, j_arr, l_arr = [[], [], []], [[], [], []], [[], [], []]
    for coef in res:
        s = len(coef["j"])  # scattering order: 0, 1 or 2
        c = np.mean(coef["coef"], axis=(-1, -2)) if spatial_avg else coef["coef"]
        c_arr[s].append(c.reshape(N, C, -1))
        j_arr[s].append(coef["j"])
        l_arr[s].append(coef["theta"])

    c_arr = [np.concatenate(c, axis=2) for c in c_arr]

    if mode == "full":
        coefs = np.concatenate(c_arr, axis=2)
        s_order = [0] + [1] * (J * L) + [2] * (J * (J - 1) * L**2 // 2)
        return coefs, s_order, j_arr[0] + j_arr[1] + j_arr[2], l_arr[0] + l_arr[1] + l_arr[2]

    if mode == "reduced":
        reduced_j = [()] + [(j1,) for j1 in range(J)]
        avg, l_std = compute_s1_spatial_avg(c_arr[1], np.array(j_arr[1]), J)

        c, j = c_arr[2], np.array(j_arr[2])
        for j1 in range(J - 1):
            for j2 in range(j1 + 1, J):
                mask = (j[:, 0] == j1) & (j[:, 1] == j2)
                avg.append(c[:, :, mask].mean(axis=2, keepdims=True))
                l_std.append(c[:, :, mask].std(axis=2, keepdims=True))
                reduced_j.append((j1, j2))

        coefs = np.concatenate([c_arr[0], np.concatenate(avg, axis=2)], axis=2)
        s_order = [0] + [1] * J + [2] * (J * (J - 1) // 2)
        return coefs, s_order, reduced_j, np.concatenate(l_std, axis=2)

    if mode == "reduced_spatial":
        reduced_j = [()] + [(j1,) for j1 in range(J)]
        s2_ldif = []
        avg, _ = compute_s1_spatial_avg(c_arr[1], np.array(j_arr[1]), J)

        c, j, l = c_arr[2], np.array(j_arr[2]), np.array(l_arr[2])
        for j1 in range(J - 1):
            for j2 in range(j1 + 1, J):
                for ldif in range(L):
                    mask = (j[:, 0] == j1) & (j[:, 1] == j2) & (np.abs(l[:, 0] - l[:, 1]) == ldif)
                    avg.append(c[:, :, mask].mean(axis=2, keepdims=True))
                    reduced_j.append((j1, j2))
                    s2_ldif.append(ldif)

        coefs = np.concatenate([c_arr[0], np.concatenate(avg, axis=2)], axis=2)
        s_order = [0] + [1] * J + [2] * (J * (J - 1) * L // 2)
        return coefs, s_order, reduced_j, s2_ldif

    raise ValueError(f"unknown mode {mode!r}; use 'full', 'reduced' or 'reduced_spatial'")


# --- Frechet Scattering Distance (from src/utils.py) ---------------------------


def scattering_distance(coef1: np.ndarray, coef2: np.ndarray) -> float:
    """
    Frechet Scattering Distance (FSD) between two sets of coefficient vectors,
    each of shape (n_samples, n_coefs): the Frechet distance between Gaussians
    fitted to the two sets (same formula as the FID).
    """
    mean1, mean2 = coef1.mean(axis=0), coef2.mean(axis=0)
    cov1, cov2 = np.cov(coef1.T), np.cov(coef2.T)

    sqrt_cov1 = sqrtm(cov1)
    cov1cov2 = sqrtm(sqrt_cov1 @ cov2 @ sqrt_cov1)

    d2 = ((mean1 - mean2) ** 2).sum() + np.trace(cov1) + np.trace(cov2) - 2 * np.trace(cov1cov2)
    # sqrtm can return tiny imaginary parts / negative round-off; not in the original
    return float(np.sqrt(max(np.real(d2), 0.0)))


def get_scatter_distances(slices1, slices2, J: int = 4, L: int = 4, mode: str = "reduced", log: bool = True) -> list[float]:
    """FSD between two sets of slices (N, C, W, H), one value per field C."""
    c1 = get_scatter_coefs(slices1, J, L, mode)[0]
    c2 = get_scatter_coefs(slices2, J, L, mode)[0]
    if log:
        c1, c2 = np.log10(c1 + 1), np.log10(c2 + 1)
    return [scattering_distance(c1[:, i], c2[:, i]) for i in range(c1.shape[1])]


# --- Preprocessing (as in src/evaluate.py) -------------------------------------


def normalise(slices: np.ndarray, data_rng: np.ndarray) -> np.ndarray:
    """
    Map each field to [0, 1] with a fixed range per field and clip, as evaluate.py
    does before the scattering transform. data_rng has shape (C, 2): (min, max).
    Use the SAME range for both sets you compare, otherwise the FSD is meaningless.
    """
    lo = data_rng[:, 0].reshape(1, -1, 1, 1)
    hi = data_rng[:, 1].reshape(1, -1, 1, 1)
    return np.clip((slices - lo) / (hi - lo), 0, 1)


def joint_range(*sets: np.ndarray) -> np.ndarray:
    """Per-field (min, max) over all given sets, shape (C, 2)."""
    stacked = np.concatenate([s.reshape(s.shape[0], s.shape[1], -1) for s in sets], axis=0)
    return np.stack([stacked.min(axis=(0, 2)), stacked.max(axis=(0, 2))], axis=1)


# --- Plot (simplified from src/plotting.py) ------------------------------------


def plot_coefficients(orders, j_values, coefs_a, coefs_b=None, labels=("A", "B"), field_names=None, path=None):
    """Mean ± std of log10(c + 1) per coefficient, one panel per field, S=0/1/2 marked."""
    orders = np.asarray(orders)
    n_fields, n_coefs = coefs_a.shape[1], coefs_a.shape[2]
    field_names = field_names or [f"field {i}" for i in range(n_fields)]
    x = np.arange(n_coefs)

    fig, axs = plt.subplots(n_fields, 1, figsize=(12, 3.5 * n_fields), squeeze=False)
    for i, ax in enumerate(axs[:, 0]):
        sets = [(coefs_a, labels[0], "k", "o", -0.05)]
        if coefs_b is not None:
            sets.append((coefs_b, labels[1], "tab:red", "^", 0.05))
        for coefs, label, color, marker, shift in sets:
            c = np.log10(coefs[:, i] + 1)
            ax.errorbar(x + shift, c.mean(axis=0), yerr=c.std(axis=0), label=label, color=color,
                        marker=marker, linewidth=0, elinewidth=1, capsize=2, fillstyle="none")

        bounds = np.cumsum([np.sum(orders == s) for s in (0, 1, 2)])
        for b in bounds[:-1]:
            ax.axvline(b - 0.5, color="k", linestyle="--", linewidth=1)
        for s, (start, stop) in enumerate(zip([0, *bounds[:-1]], bounds)):
            ax.text((start + stop - 1) / 2, 1.02, f"S = {s}", ha="center", transform=ax.get_xaxis_transform())

        ax.set_xticks(x, ["–" if len(j) == 0 else ",".join(map(str, j)) for j in j_values], fontsize=8)
        ax.set_xlim(-0.5, n_coefs - 0.5)
        ax.set_yscale("log")
        ax.set_ylabel(r"$\log_{10}(c + 1)$")
        ax.set_title(field_names[i], pad=18)
        ax.legend()
    axs[-1, 0].set_xlabel("scale j (S=1: j1, S=2: j1,j2)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    plt.close(fig)


# --- I/O and CLI ----------------------------------------------------------------


def load_slices(path: str, key: str | None = None) -> np.ndarray:
    """Load (N, W, H) or (N, C, W, H) slices from .npy or .npz; returns (N, C, W, H) float64."""
    data = np.load(path)
    if isinstance(data, np.lib.npyio.NpzFile):
        key = key or data.files[0]
        arr = data[key]
    else:
        arr = data
    if arr.ndim == 3:
        arr = arr[:, np.newaxis]
    if arr.ndim != 4:
        raise ValueError(f"{path}: expected shape (N, W, H) or (N, C, W, H), got {arr.shape}")
    return arr.astype(np.float64)


def gaussian_random_fields(n: int, size: int, slope: float, seed: int) -> np.ndarray:
    """n Gaussian random fields with power spectrum P(k) ∝ k**slope, shape (n, 1, size, size)."""
    rng = np.random.default_rng(seed)
    k = np.sqrt(np.add.outer(np.fft.fftfreq(size) ** 2, np.fft.fftfreq(size) ** 2))
    k[0, 0] = np.inf
    amplitude = k ** (slope / 2)
    noise = np.fft.fft2(rng.standard_normal((n, size, size)))
    fields = np.real(np.fft.ifft2(noise * amplitude))
    return fields[:, np.newaxis]


def analyse(sets: dict[str, np.ndarray], J: int, L: int, mode: str, out: Path, data_rng=None, field_names=None) -> dict:
    """Normalise with a shared range, compute coefficients, FSD (if two sets), plot and save."""
    out.mkdir(parents=True, exist_ok=True)
    data_rng = joint_range(*sets.values()) if data_rng is None else data_rng
    names = list(sets)

    coefs, orders, j_values = {}, None, None
    for name, slices in sets.items():
        coefs[name], orders, j_values, _ = get_scatter_coefs(normalise(slices, data_rng), J, L, mode)
        np.save(out / f"coefs_{name}.npy", coefs[name])

    result = {
        "settings": {"J": J, "L": L, "mode": mode, "log": True, "data_rng": data_rng.tolist()},
        "n_slices": {name: int(len(s)) for name, s in sets.items()},
        "coefficients": {"s_order": list(map(int, orders)), "j": [list(map(int, j)) for j in j_values]},
    }
    if len(names) == 2:
        a, b = (np.log10(coefs[n] + 1) for n in names)
        result["fsd"] = [scattering_distance(a[:, i], b[:, i]) for i in range(a.shape[1])]

    plot_coefficients(
        orders, j_values, coefs[names[0]], coefs[names[1]] if len(names) == 2 else None,
        labels=names, field_names=field_names, path=out / "coefficients.png",
    )
    (out / "wst_results.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Wavelet scattering transform analysis of 21cm slices.")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--J", type=int, default=4, help="number of scales (default 4)")
        p.add_argument("--L", type=int, default=4, help="number of orientations (default 4)")
        p.add_argument("--mode", default="reduced", choices=["full", "reduced", "reduced_spatial"])
        p.add_argument("--out", default="wst_results", help="output folder")

    p_coefs = sub.add_parser("coefs", help="scattering coefficients of one set of slices")
    p_coefs.add_argument("slices")
    p_coefs.add_argument("--key", help="array name inside a .npz file")
    common(p_coefs)

    p_cmp = sub.add_parser("compare", help="compare two sets of slices (FSD + plot)")
    p_cmp.add_argument("slices_a")
    p_cmp.add_argument("slices_b")
    p_cmp.add_argument("--key", help="array name inside the .npz files")
    p_cmp.add_argument("--names", nargs=2, default=["simulated", "generated"])
    common(p_cmp)

    p_test = sub.add_parser("selftest", help="sanity check on synthetic Gaussian random fields")
    p_test.add_argument("--n", type=int, default=64, help="fields per set")
    p_test.add_argument("--size", type=int, default=64)
    common(p_test)

    args = parser.parse_args()
    out = Path(args.out)

    if args.command == "coefs":
        result = analyse({"slices": load_slices(args.slices, args.key)}, args.J, args.L, args.mode, out)
    elif args.command == "compare":
        sets = {args.names[0]: load_slices(args.slices_a, args.key), args.names[1]: load_slices(args.slices_b, args.key)}
        result = analyse(sets, args.J, args.L, args.mode, out)
        print("FSD per field:", [round(d, 5) for d in result["fsd"]])
    else:
        a1 = gaussian_random_fields(args.n, args.size, slope=-2.0, seed=1)
        a2 = gaussian_random_fields(args.n, args.size, slope=-2.0, seed=2)
        b = gaussian_random_fields(args.n, args.size, slope=-3.0, seed=3)
        rng = joint_range(a1, a2, b)
        same = analyse({"P_k^-2_seed1": a1, "P_k^-2_seed2": a2}, args.J, args.L, args.mode, out / "same", data_rng=rng)
        diff = analyse({"P_k^-2": a1, "P_k^-3": b}, args.J, args.L, args.mode, out / "different", data_rng=rng)
        print(f"FSD, same statistics (expect small):      {same['fsd'][0]:.5f}")
        print(f"FSD, different statistics (expect larger): {diff['fsd'][0]:.5f}")
        if not diff["fsd"][0] > 3 * same["fsd"][0]:
            raise SystemExit("selftest FAILED: FSD does not separate the two power spectra")
        print("selftest passed")
        return

    print(f"Wrote {out / 'wst_results.json'} and {out / 'coefficients.png'}")


if __name__ == "__main__":
    main()
