"""
Generate the NRHybSur3dq8 training dataset used for AESur3dq8.

Defaults reproduce the paper's dataset: a uniform 50 x 50 x 50 grid in
q in [1, 8], chi1z, chi2z in [-0.8, 0.8] (125,000 waveforms), sampled at
dt = 0.5 M on t in [-3996, 100) M (8192 samples, amplitude peak 100 M before
the end), in geometric units scaled by total mass.

Output HDF5 layout (what newest_utils.get_hm_approximant_data expects):
    Waveforms  : (N, n_modes, n_samples) complex128, mode order as given by --modes
    Parameters : (N, 3) float32 [q, chi_1, chi_2], q >= 1

Usage:
    uv sync --extra dataset
    uv run python generate_nrsur_dataset.py -o NRHybSur3dq8_dataset.hdf
    uv run python generate_nrsur_dataset.py -o test.hdf --sampling random -n 1000
    export AESUR_NRHYBSUR_PATH=$PWD/NRHybSur3dq8_dataset.hdf

The first run downloads the NRHybSur3dq8 surrogate data (213 MB, Zenodo record 3348115).

Tested (output identical to the paper dataset) with Python 3.10-3.15,
gwsurrogate 1.1.8-1.2.0, numpy 2.2-2.5, h5py 3.16. gwsurrogate is built from
source, so a C and C++ compiler is required.
"""

import argparse
import os
import time
import warnings
from datetime import datetime

import h5py
import numpy as np

warnings.filterwarnings("ignore")

DT = 0.5
N_SAMPLES = 8192
T_END = 100.0


def make_parameters(sampling, n, n_grid, q_range, chi_range, seed):
    if sampling == "grid":
        q = np.linspace(*q_range, n_grid)
        chi = np.linspace(*chi_range, n_grid)
        Q, C1, C2 = np.meshgrid(q, chi, chi, indexing="ij")
        return np.column_stack([Q.ravel(), C1.ravel(), C2.ravel()])
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.uniform(*q_range, n),
        rng.uniform(*chi_range, n),
        rng.uniform(*chi_range, n),
    ])


def parse_modes(s):
    # "22,33,21,44" -> [(2,2), (3,3), (2,1), (4,4)]
    return [(int(m[0]), int(m[1:])) for m in s.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", default="NRHybSur3dq8_dataset.hdf")
    ap.add_argument("--sampling", choices=["grid", "random"], default="grid")
    ap.add_argument("--n-grid", type=int, default=50, help="points per axis for --sampling grid")
    ap.add_argument("-n", "--n-samples", type=int, default=125000, help="for --sampling random")
    ap.add_argument("--q-range", type=float, nargs=2, default=(1.0, 8.0))
    ap.add_argument("--chi-range", type=float, nargs=2, default=(-0.8, 0.8))
    ap.add_argument("--modes", type=parse_modes, default=parse_modes("22"),
                    help='comma-separated "lm" list, e.g. "22,33,21,44" (default: 22)')
    ap.add_argument("-s", "--seed", type=int, default=42)
    args = ap.parse_args()

    import gwsurrogate

    params = make_parameters(args.sampling, args.n_samples, args.n_grid,
                             args.q_range, args.chi_range, args.seed)
    n = len(params)
    times = np.arange(N_SAMPLES) * DT + (T_END - N_SAMPLES * DT)  # [-3996, 100)

    print(f"Generating {n} NRHybSur3dq8 waveforms ({args.sampling}), modes {args.modes}")
    print(f"t in [{times[0]}, {times[-1]}] M, dt = {DT} M, {N_SAMPLES} samples")
    sur = gwsurrogate.LoadSurrogate("NRHybSur3dq8")

    waveforms = np.zeros((n, len(args.modes), N_SAMPLES), dtype=np.complex128)
    valid = np.ones(n, dtype=bool)
    t0 = time.time()
    for i, (q, c1, c2) in enumerate(params):
        try:
            _, h, _ = sur(q, [0, 0, c1], [0, 0, c2], times=times, f_low=0)
            for j, mode in enumerate(args.modes):
                waveforms[i, j] = h[mode]
        except Exception as e:  # noqa: BLE001
            print(f"  failed at {i} (q={q:.3f}, chi1={c1:.3f}, chi2={c2:.3f}): {e}")
            valid[i] = False
        if (i + 1) % 5000 == 0 or i + 1 == n:
            el = time.time() - t0
            print(f"  {i + 1}/{n}  {el:.0f}s elapsed, ~{el / (i + 1) * (n - i - 1):.0f}s left")

    waveforms, params = waveforms[valid], params[valid]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with h5py.File(args.output, "w") as f:
        f.create_dataset("Waveforms", data=waveforms)
        p = f.create_dataset("Parameters", data=params.astype(np.float32))
        p.attrs["names"] = np.array(["mass_ratio", "chi_1", "chi_2"], dtype="S")
        f.attrs["surrogate_model"] = "NRHybSur3dq8"
        f.attrs["modes"] = np.array([f"({l},{m})" for l, m in args.modes], dtype="S")
        f.attrs["dt"] = DT
        f.attrs["t_start"] = times[0]
        f.attrs["sampling"] = args.sampling
        f.attrs["q_range"] = args.q_range
        f.attrs["chi_range"] = args.chi_range
        f.attrs["seed"] = args.seed
        f.attrs["generation_date"] = datetime.now().isoformat()
    print(f"Saved {waveforms.shape} to {args.output}")


if __name__ == "__main__":
    main()
