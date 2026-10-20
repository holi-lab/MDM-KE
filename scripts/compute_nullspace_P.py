"""Compute the AlphaEdit null-space projector P for MDMs.

Same procedure as get_project in the original AlphaEdit code (experiments/evaluate.py):
  cov = mom2/count (cached wikipedia stats) → SVD → projector U_s @ U_s^T onto the
  directions with singular value < threshold. Saved per layer.

Note: mom2/P are hidden-space statistics, so they are unaffected by the Dream logit shift
(the shift only applies to logit readout; the AlphaEdit-MDM z optimization reuses
compute_z_mdm, which has the shift built in).

Usage:
  python -m scripts.compute_nullspace_P --model llada
  python -m scripts.compute_nullspace_P --model dream
Output: <STATS_DIR>/<MODEL>/nullspace_P/P_L{4..7}_thr0.02.pt
Sanity check (recommended after computing): ||cov·P||_2 < threshold (spectral, not Frobenius); P is idempotent.
"""

import argparse
import numpy as np
import torch
from pathlib import Path

from util.globals import STATS_DIR

CFG = {
    "llada": {
        "dir": "LLaDA-8B-Instruct",
        "module": "model.transformer.blocks.{}.ff_out",
    },
    "dream": {
        "dir": "Dream-v0-Instruct-7B",
        "module": "model.layers.{}.mlp.down_proj",
    },
}
STATS_ROOT = Path(STATS_DIR)
LAYERS = [4, 5, 6, 7]
THRESHOLD = 0.02  # AlphaEdit/SUIT convention (hparams nullspace_threshold)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(CFG), default="llada")
    args = p.parse_args()
    cfg = CFG[args.model]

    stats = STATS_ROOT / cfg["dir"] / "wikipedia_stats"
    out = STATS_ROOT / cfg["dir"] / "nullspace_P"
    out.mkdir(parents=True, exist_ok=True)

    for l in LAYERS:
        npz = stats / f"{cfg['module'].format(l)}_float32_mom2_100000.npz"
        d = np.load(npz)
        cov = torch.from_numpy(d["mom2.mom2"]).double() / float(d["mom2.count"])
        cov = cov.cuda()
        print(f"[L{l}] cov {tuple(cov.shape)}, starting SVD...")
        U, S, _ = torch.linalg.svd(cov, full_matrices=False)
        small = (S < THRESHOLD).nonzero(as_tuple=True)[0]
        print(f"[L{l}] null-space dim: {len(small)}/{len(S)} (S range {S.min():.2e}~{S.max():.2e})")
        Us = U[:, small]
        P = (Us @ Us.T).float().cpu()
        torch.save(P, out / f"P_L{l}_thr0.02.pt")
        print(f"[L{l}] saved → {out}/P_L{l}_thr0.02.pt ({P.shape})")
        del cov, U, S, Us, P
        torch.cuda.empty_cache()

    print("DONE")


if __name__ == "__main__":
    main()
