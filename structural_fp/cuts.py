r"""
Symbolic cut classes for conv({0,1}^n \ X).

Each class represents a structural cut symbolically (center point + metadata).
Call .to_inequality() to get (coeffs, rhs) in x-space:
    sum_i coeffs[i] * x[i] >= rhs

Reference: spec Section 3 — Structure catalog and cut formulas.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Union

from .bitops import Point, bits

# A cut row in x-space: coefficients dict + rhs scalar.
CutRow = tuple[dict[int, float], float]


# ---------------------------------------------------------------------------
# Core conversion helper
# ---------------------------------------------------------------------------

def _delta_to_x(z: Point, weighted_dirs: dict[int, float], rhs_delta: float) -> CutRow:
    """
    Convert  sum_i w[i] * delta_i(x; z) >= rhs_delta  (delta-space)
    to       sum_i c[i] * x[i]           >= rhs_x      (x-space).

    delta_i(x; z) = z_i*(1-x_i) + (1-z_i)*x_i
      z_i = 0  →  delta_i = x_i          (coefficient +w, constant 0)
      z_i = 1  →  delta_i = 1 - x_i      (coefficient -w, constant +w)
    """
    coeffs: dict[int, float] = {}
    rhs_x = rhs_delta
    for i, w in weighted_dirs.items():
        if (z >> i) & 1:   # z_i = 1
            coeffs[i] = -w
            rhs_x -= w     # move constant w to rhs: ...>= rhs_delta - w
        else:              # z_i = 0
            coeffs[i] = w
    return coeffs, rhs_x


# ---------------------------------------------------------------------------
# Symbolic cut classes  (spec Section 3 table)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VertexCut:
    """
    No-good for a single visited point z.
    sum_{i=0}^{n-1} delta_i(x; z) >= 1
    """
    z: Point
    n: int

    def to_inequality(self) -> CutRow:
        weighted = {i: 1.0 for i in range(self.n)}
        return _delta_to_x(self.z, weighted, 1.0)


@dataclass(frozen=True)
class EdgeCut:
    """
    Cut for an edge (z, z^a).
    sum_{i != a} delta_i(x; z) >= 1
    """
    z: Point
    axis: int   # direction a of the edge
    n: int

    def to_inequality(self) -> CutRow:
        weighted = {i: 1.0 for i in range(self.n) if i != self.axis}
        return _delta_to_x(self.z, weighted, 1.0)


@dataclass(frozen=True)
class SquareCut:
    """
    Cut for a 2-face (square).
    sum_{i not in free} delta_i(x; z) >= 1
    """
    z: Point
    free: frozenset   # {a, b}: the two free directions of the square
    n: int

    def to_inequality(self) -> CutRow:
        weighted = {i: 1.0 for i in range(self.n) if i not in self.free}
        return _delta_to_x(self.z, weighted, 1.0)


@dataclass(frozen=True)
class StarCut:
    """
    Cut for a star (center z with |L| >= 3 leaf directions).
    sum_{i in L} 1 * delta_i(x; z) + sum_{i not in L} 2 * delta_i(x; z) >= 2
    """
    z: Point
    leaves: frozenset   # L: set of direction indices
    n: int              # overall dimension n

    def to_inequality(self) -> CutRow:
        L = self.leaves
        weighted: dict[int, float] = {}
        for i in range(self.n):
            if i in L:
                weighted[i] = 1.0
            else:
                weighted[i] = 2.0
        return _delta_to_x(self.z, weighted, 2.0)


@dataclass(frozen=True)
class CubeCut:
    """
    Cut for a k-face of the hypercube (2^k corners, all confirmed outside X).
    sum_{i not in free} delta_i(x; z) >= 1

    The spec's "cube" structure (detected incrementally via StructureIndex)
    always has |free| == 3, but the formula itself is valid for any k — it
    only requires that every one of the 2^k corners of the face spanned by
    `free` (with z as the all-zero/base corner on those directions) lies
    outside X. fp_loop's face-probe step (face_k param) uses this generality
    to build cuts with |free| != 3 directly, bypassing structure_index.
    """
    z: Point
    free: frozenset   # free directions spanning the face (size k, k>=1)
    n: int

    def to_inequality(self) -> CutRow:
        weighted = {i: 1.0 for i in range(self.n) if i not in self.free}
        return _delta_to_x(self.z, weighted, 1.0)


@dataclass(frozen=True)
class TulipCut:
    """
    Cut for a tulip (center z, 3 core directions K, extra leaves L).
    sum_{i in K}     1 * delta_i
    + sum_{i in L}   2 * delta_i
    + sum_{i not in K|L}  3 * delta_i  >=  3
    """
    z: Point
    K: frozenset   # 3 core directions {a, b, c}
    L: frozenset   # extra leaf directions
    n: int

    def to_inequality(self) -> CutRow:
        KuL = self.K | self.L
        weighted: dict[int, float] = {}
        for i in range(self.n):
            if i in self.K:
                weighted[i] = 1.0
            elif i in self.L:
                weighted[i] = 2.0
            else:
                weighted[i] = 3.0
        return _delta_to_x(self.z, weighted, 3.0)


@dataclass(frozen=True)
class PropellerCut:
    """
    Cut for a propeller (axis (z, z^a), blade set B, |B| >= 3).
    sum_{i in B}         1 * delta_i
    + sum_{i not in B|{a}}  2 * delta_i  >=  2
    (axis direction a is excluded from the sum entirely)
    """
    z: Point      # canonical axis base (min of z, z^a)
    axis: int     # direction a
    blades: frozenset   # B
    n: int

    def to_inequality(self) -> CutRow:
        weighted: dict[int, float] = {}
        for i in range(self.n):
            if i == self.axis:
                continue   # axis direction: coefficient 0
            elif i in self.blades:
                weighted[i] = 1.0
            else:
                weighted[i] = 2.0
        return _delta_to_x(self.z, weighted, 2.0)


SymbolicCut = Union[
    VertexCut, EdgeCut, SquareCut, StarCut, CubeCut, TulipCut, PropellerCut
]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate(coeffs: dict[int, float], rhs: float, x: dict[int, float]) -> float:
    """Return LHS - RHS.  Negative → cut is violated by x."""
    return sum(c * x.get(i, 0.0) for i, c in coeffs.items()) - rhs


def is_violated(
    coeffs: dict[int, float], rhs: float, x: dict[int, float], tol: float = 1e-9
) -> bool:
    return evaluate(coeffs, rhs, x) < -tol


# ---------------------------------------------------------------------------
# Extract symbolic cuts from a StructureIndex
# ---------------------------------------------------------------------------

def cuts_from_index(idx) -> list[SymbolicCut]:
    """
    Generate one symbolic cut per detected structure.
    Dominance pruning (edge > vertex, square > edge, etc.) is deferred
    to the cut pool layer (Milestone 3).
    """
    n = idx.n
    result: list[SymbolicCut] = []

    # Vertices
    for z in idx.H:
        result.append(VertexCut(z=z, n=n))

    # Edges — use the lower endpoint as the reference z
    for z, nb, a in idx.get_edges():
        result.append(EdgeCut(z=min(z, nb), axis=a, n=n))

    # Squares
    for sq in idx.get_squares():
        result.append(SquareCut(z=sq.base, free=sq.dirs, n=n))

    # Stars
    for center, d_mask in idx.stars.items():
        result.append(StarCut(z=center, leaves=frozenset(bits(d_mask)), n=n))

    # Cubes
    for (min_corner, dirs), _ in idx.cubes.items():
        result.append(CubeCut(z=min_corner, free=dirs, n=n))

    # Tulips. L=empty ("no extra leaf") is outside the paper's own definition
    # (Cornuejols & Lee 2018, Eq. (6): a tulip requires t>=4, i.e. at least
    # one extra leaf beyond the 3 core directions) -- idx.tulips registers a
    # (center, K) slot as soon as the 3 core directions are detected, before
    # any leaf may exist yet (see StructureIndex.insert() step 4), so without
    # this check every such slot would emit a TulipCut even with L=0. Proved
    # (delta-space algebra, 2026-12-18 external-review item 2) that the L=0
    # inequality is then *exactly* the sum of the 3 SquareCut inequalities
    # for the 3 pairwise squares spanning K -- always valid but strictly
    # redundant given those 3 squares (which cuts_from_index already emits
    # independently, from idx.squares above), so skipping it loses no cutting
    # power and keeps cut-count statistics from being inflated by a structure
    # that was never a real tulip in the first place.
    for (center, K), extra_mask in idx.tulips.items():
        if not extra_mask:
            continue
        L = frozenset(bits(extra_mask))
        result.append(TulipCut(z=center, K=K, L=L, n=n))

    # Propellers
    for (canon_z, a), b_mask in idx.propellers.items():
        result.append(PropellerCut(z=canon_z, axis=a, blades=frozenset(bits(b_mask)), n=n))

    return result