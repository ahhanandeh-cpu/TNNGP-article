"""Quick-start example / smoke test for the AT-NNGP research code.

Runs in well under a minute (most of that is one-time Numba compilation) and
exercises the two mechanisms at the center of the paper:

  1. the cost-constrained adaptive selection of radius, cap and covariance
     modification under a Kullback-Leibler information-loss tolerance
     (Section 2.4 / 2.5 of the article), and
  2. the matched dense-vs-block factorization of the identical
     target-preserving residual-tapered covariance (Section 2.3 / 3.2),
     which is the solver check behind Table "atsolver" / the main-article
     2.57x speedup figure at k=100 neighbors.

It does not reproduce any specific number reported in the paper -- the
neighborhood sizes and repeat counts below are deliberately small so the
script finishes quickly. For the full experiments, see "Reproducing the
paper" in README.md.

Usage:
    python quickstart.py
"""
import time
import numpy as np

from adaptive_benchmark import calibrate
from residual_benchmark import augment
from block_solver_check import batch


def part1_adaptive_selection():
    print("=" * 70)
    print("Part 1: adaptive selection under a KL information-loss tolerance")
    print("=" * 70)

    rng = np.random.default_rng(0)
    k = 40  # candidate reference neighbors, split into two compact clusters
    x = np.r_[
        rng.normal([-0.6, 0.0], [0.03, 0.03], size=(k // 2, 2)),
        rng.normal([0.6, 0.0], [0.03, 0.03], size=(k - k // 2, 2)),
    ]
    x = x[np.argsort(np.linalg.norm(x, axis=1))]  # ordered by distance to target
    z = np.zeros((1, 2))
    idx = np.arange(k, dtype=np.int32)[None, :]
    counts = np.array([k], dtype=np.int16)

    phi, r, eps = 1.0, 0.1, 0.005  # distance scale, nugget/variance ratio, KL tolerance
    plan = calibrate(x, z, idx, counts, phi, r, eps, True)     # allow ordinary Wendland taper
    plan = augment(x, z, idx, counts, phi, r, eps, plan)       # also try the residual-block taper

    retained, loss, cubic_cost = int(plan[2][0]), float(plan[6][0]), int(plan[7][0])
    reference_cubic = k ** 3

    print(f"  reference neighbors: {k} (cubic-cost proxy {reference_cubic})")
    print(f"  selected plan: {retained} retained neighbor(s), cubic-cost proxy {cubic_cost} "
          f"({100 * cubic_cost / reference_cubic:.1f}% of the reference)")
    print(f"  parent-relative KL loss of the selected plan: {loss:.5f} (tolerance {eps})")

    assert loss <= eps + 1e-9, "selected plan violates its own information-loss tolerance"
    assert cubic_cost <= reference_cubic, "selected plan is not cheaper than the untapered reference"
    print("  OK -- the selected plan meets its KL tolerance and costs no more than the reference.\n")


def part2_matched_solver_check():
    print("=" * 70)
    print("Part 2: matched dense-vs-block residual-taper solver check")
    print("=" * 70)

    rng = np.random.default_rng(992)
    n_systems, k = 50, 40  # paper uses n_systems=1000, k in {20,30,50,100}; smaller here for speed
    xs = np.concatenate([
        rng.uniform([-0.72, -0.02], [-0.68, 0.02], (n_systems, k // 2, 2)),
        rng.uniform([0.68, -0.02], [0.72, 0.02], (n_systems, k - k // 2, 2)),
    ], axis=1)
    ds = np.linalg.norm(xs, axis=2)
    Ds = np.linalg.norm(xs[:, :, None, :] - xs[:, None, :, :], axis=3)
    labels = np.arange(k) >= k // 2

    kind = 1  # 1 = residual-block covariance (0 = ordinary Wendland taper)
    dense, f_dense = batch(Ds, ds, kind, False, labels)
    block, f_block = batch(Ds, ds, kind, True, labels)
    max_err = float(max(np.max(np.abs(dense - block)), np.max(np.abs(f_dense - f_block))))

    print(f"  {n_systems} independent two-cluster systems, k={k} neighbors each")
    print(f"  max|dense - block| coefficient/variance difference: {max_err:.2e}")
    assert max_err < 1e-8, "dense and block solves disagree beyond numerical round-off"

    reps = 20
    t0 = time.perf_counter()
    for _ in range(reps):
        batch(Ds, ds, kind, False, labels)
    t_dense = (time.perf_counter() - t0) / reps
    t0 = time.perf_counter()
    for _ in range(reps):
        batch(Ds, ds, kind, True, labels)
    t_block = (time.perf_counter() - t0) / reps

    print(f"  timing over {reps} repeats: dense {1000 * t_dense:.3f} ms, "
          f"block {1000 * t_block:.3f} ms ({t_dense / max(t_block, 1e-9):.2f}x)")
    print("  OK -- dense and block solves of the identical residual-tapered covariance "
          "agree to numerical precision.\n")


if __name__ == "__main__":
    part1_adaptive_selection()
    part2_matched_solver_check()
    print("Quick-start checks passed. See README.md for the full experiments reported in the paper.")
