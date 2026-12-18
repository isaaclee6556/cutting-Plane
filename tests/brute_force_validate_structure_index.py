"""
Standalone brute-force validator for StructureIndex (external-review item 1,
2026-12-18). NOT collected by pytest (filename doesn't match test_*.py) --
run manually:

    python tests/brute_force_validate_structure_index.py

For a given finite point set H, builds every structure's *mathematical
ground truth* directly from its definition (not by re-deriving the
incremental INSERT algorithm's own trigger logic -- the whole point of a
brute-force oracle is to be independent of that), inserts the same points
into a real StructureIndex (in a given order), and diffs the two:
  - missing   : ground truth has it, the index doesn't (completeness bug)
  - false_pos : the index has it, ground truth doesn't (soundness bug)
  - stale     : both have the key, but the index's recorded leaf/blade/
                extra-leaf mask doesn't match the maximal ground-truth mask
                (completeness bug on the *value*, not just presence)

Ground-truth definitions (independent of StructureIndex's own code):
  edges      : {(min(z,z^i), i) : z in H, z^i in H}
  squares    : (base=min(4 corners), {i,j}) for every i<j, p with all 4
               corners {p,p^i,p^j,p^ij} subset of H
  stars      : center z -> full neighbor mask D[z] (all i with z^i in H),
               kept only when popcount(D[z]) >= 3
  cubes      : (base=min(8 corners), {i,j,k}) for every i<j<k, p with all 8
               corners of that 3-face subset of H
  tulips     : (hub, K={i,j,k}) -> maximal L = {m not in K : hub^m in H},
               for every hub, i<j<k with the 7 "cube-minus-one-corner"
               points {hub,hub^i,hub^j,hub^k,hub^ij,hub^ik,hub^jk} subset
               of H (hub^ijk may or may not also be in H -- see
               project_context.md's item-2 note on L=empty tulips; this
               brute force validates the code's actual intended semantics,
               it does not re-litigate whether L=empty should count as a
               "tulip" in the paper's sense)
  propellers : (canon=min(z,z^a), a) -> maximal B = {i != a : z^i in H and
               (z^a)^i in H}, for every edge {z,z^a} subset of H, kept only
               when |B| >= 3
"""
from __future__ import annotations
import itertools
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from structural_fp.bitops import bit, bits, popcount
from structural_fp.structure_index import StructureIndex


def ground_truth(H: set[int], n: int) -> dict:
    H = set(H)

    def nbr_mask(z):
        return sum(bit(i) for i in range(n) if (z ^ bit(i)) in H)

    D = {z: nbr_mask(z) for z in H}

    edges = set()
    for z in H:
        for i in bits(D[z]):
            nb = z ^ bit(i)
            edges.add((min(z, nb), max(z, nb), i))

    squares = {}
    for p in H:
        for i, j in itertools.combinations(range(n), 2):
            corners = [p, p ^ bit(i), p ^ bit(j), p ^ bit(i) ^ bit(j)]
            if all(c in H for c in corners):
                squares[(min(corners), frozenset({i, j}))] = True

    stars = {z: D[z] for z in H if popcount(D[z]) >= 3}

    cubes = {}
    tulips = {}
    for p in H:
        for i, j, k in itertools.combinations(range(n), 3):
            core7 = [p, p ^ bit(i), p ^ bit(j), p ^ bit(k),
                     p ^ bit(i) ^ bit(j), p ^ bit(i) ^ bit(k), p ^ bit(j) ^ bit(k)]
            if not all(c in H for c in core7):
                continue
            K = frozenset({i, j, k})
            L = D[p] & ~sum(bit(d) for d in K)
            tulips[(p, K)] = tulips.get((p, K), 0) | L
            far = p ^ bit(i) ^ bit(j) ^ bit(k)
            if far in H:
                corners8 = core7 + [far]
                cubes[(min(corners8), K)] = K

    propellers = {}
    for (lo, hi, a) in edges:
        z, nb = lo, hi
        B = (D[z] & D[nb]) & ~bit(a)
        if popcount(B) >= 3:
            key = (min(z, nb), a)
            propellers[key] = propellers.get(key, 0) | B

    return dict(edges=edges, squares=set(squares), stars=stars,
                cubes=cubes, tulips=tulips, propellers=propellers)


def actual_from_index(idx: StructureIndex) -> dict:
    edges = set(idx.get_edges())
    edges = {(min(z, nb), max(z, nb), a) for (z, nb, a) in edges}
    squares = {(sq.base, sq.dirs) for sq in idx.get_squares()}
    stars = dict(idx.stars)
    cubes = dict(idx.cubes)
    tulips = dict(idx.tulips)
    propellers = dict(idx.propellers)
    return dict(edges=edges, squares=squares, stars=stars,
                cubes=cubes, tulips=tulips, propellers=propellers)


def diff(name: str, gt, actual) -> list[str]:
    problems = []
    if isinstance(gt, set):
        missing = gt - actual
        extra = actual - gt
        if missing:
            problems.append(f"{name}: MISSING {len(missing)} e.g. {list(missing)[:3]}")
        if extra:
            problems.append(f"{name}: FALSE POSITIVE {len(extra)} e.g. {list(extra)[:3]}")
    else:  # dict: key-level + value-level (stale) comparison
        gt_keys, act_keys = set(gt), set(actual)
        missing = gt_keys - act_keys
        extra = act_keys - gt_keys
        if missing:
            problems.append(f"{name}: MISSING KEY {len(missing)} e.g. {list(missing)[:3]}")
        if extra:
            problems.append(f"{name}: FALSE POSITIVE KEY {len(extra)} e.g. {list(extra)[:3]}")
        stale = [k for k in (gt_keys & act_keys) if gt[k] != actual[k]]
        if stale:
            problems.append(
                f"{name}: STALE VALUE {len(stale)} e.g. "
                + ", ".join(f"{k}: want={gt[k]} got={actual[k]}" for k in stale[:3])
            )
    return problems


def check_one(H: set[int], n: int, order: list[int]) -> list[str]:
    idx = StructureIndex(n)
    for p in order:
        idx.insert(p)
    assert idx.H == set(H), "idx.H itself diverged from the inserted point set"
    gt = ground_truth(H, n)
    act = actual_from_index(idx)
    problems = []
    for key in ("edges", "squares", "stars", "cubes", "tulips", "propellers"):
        problems += diff(key, gt[key], act[key])
    return problems


def run_exhaustive(n: int, max_subsets: int | None = None) -> None:
    universe = list(range(1 << n))
    all_points = list(range(1 << n))
    n_subsets = 0
    n_bad = 0
    t0 = time.perf_counter()
    for size in range(0, len(all_points) + 1):
        for H in itertools.combinations(all_points, size):
            if max_subsets is not None and n_subsets >= max_subsets:
                break
            n_subsets += 1
            order = list(H)
            random.Random(n_subsets).shuffle(order)
            problems = check_one(set(H), n, order)
            if problems:
                n_bad += 1
                print(f"  [n={n} exhaustive] H={H} order={order}")
                for p in problems:
                    print(f"      {p}")
        if max_subsets is not None and n_subsets >= max_subsets:
            break
    dt = time.perf_counter() - t0
    print(f"n={n} exhaustive: {n_subsets} subsets, {n_bad} with discrepancies ({dt:.1f}s)")


def run_randomized(n: int, n_trials: int, orders_per_trial: int, seed: int) -> None:
    rng = random.Random(seed)
    universe = list(range(1 << n))
    n_bad = 0
    t0 = time.perf_counter()
    for t in range(n_trials):
        size = rng.randint(0, min(len(universe), 2 * n))
        H = set(rng.sample(universe, size))
        for _o in range(orders_per_trial):
            order = list(H)
            rng.shuffle(order)
            problems = check_one(H, n, order)
            if problems:
                n_bad += 1
                print(f"  [n={n} randomized] H={sorted(H)} order={order}")
                for p in problems:
                    print(f"      {p}")
    dt = time.perf_counter() - t0
    print(f"n={n} randomized: {n_trials} point-sets x {orders_per_trial} orders, "
          f"{n_bad} with discrepancies ({dt:.1f}s)")


def main() -> None:
    print("=== Exhaustive (all visited-point subsets, n<=3; sampled for n=4) ===")
    run_exhaustive(2)
    run_exhaustive(3)
    run_exhaustive(4, max_subsets=20000)

    print("\n=== Randomized point sets + insertion orders ===")
    run_randomized(4, n_trials=300, orders_per_trial=8, seed=1)
    run_randomized(5, n_trials=300, orders_per_trial=8, seed=2)
    run_randomized(6, n_trials=200, orders_per_trial=6, seed=3)

    print("\n=== External-review repro (n=4, X={14,15,12,13,10,11,6,7}) ===")
    X = [14, 15, 12, 13, 10, 11, 6, 7]
    bad = 0
    for i, perm in enumerate(itertools.permutations(X)):
        problems = check_one(set(X), 4, list(perm))
        if problems:
            bad += 1
    print(f"{bad} / 40320 orderings had discrepancies")


if __name__ == "__main__":
    main()
