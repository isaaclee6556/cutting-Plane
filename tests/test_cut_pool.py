"""
Unit tests for cut_pool.py (Milestone 3).

Tests are organized around:
  - dominance_prune()
  - select_cuts()  (end-to-end pipeline: dominance_prune, keep every survivor)

All fractional points are synthetic; no Gurobi required.
"""

from structural_fp import StructureIndex
from structural_fp.cuts import (
    VertexCut, EdgeCut, SquareCut, StarCut, CubeCut, TulipCut, PropellerCut,
    cuts_from_index,
)
from structural_fp.cut_pool import dominance_prune, select_cuts


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def square_index(n=3) -> StructureIndex:
    """StructureIndex with square {4,5,6,7}, n=3."""
    idx = StructureIndex(n=n)
    for p in [4, 5, 6, 7]:
        idx.insert(p)
    return idx


def star_index(n=3) -> StructureIndex:
    """StructureIndex with star at 0, leaves {1,2,4}, n=3."""
    idx = StructureIndex(n=n)
    for p in [0, 1, 2, 4]:
        idx.insert(p)
    return idx


def embedded_cube_index(n=5, free=(0, 1, 2)) -> StructureIndex:
    """StructureIndex with one 3-cube spanning `free`, embedded in a larger
    space (n > len(free)) so the cube's own inequality is a real,
    non-vacuous constraint (at least one direction stays outside `free`)."""
    idx = StructureIndex(n=n)
    for combo in range(8):
        p = 0
        for j, pos in enumerate(free):
            if (combo >> j) & 1:
                p |= 1 << pos
        idx.insert(p)
    return idx


def full_cube_index(n=3) -> StructureIndex:
    """StructureIndex with all 8 points, n=3."""
    idx = StructureIndex(n=n)
    for p in range(8):
        idx.insert(p)
    return idx


# ---------------------------------------------------------------------------
# dominance_prune()
# ---------------------------------------------------------------------------

class TestDominancePruneEdgeVertex:
    """Edge cuts dominate vertex cuts at both endpoints."""

    def test_edge_removes_both_vertex_cuts(self):
        # EdgeCut(z=4, axis=0): endpoints {4, 5}
        cuts = [
            VertexCut(z=4, n=3),
            VertexCut(z=5, n=3),
            EdgeCut(z=4, axis=0, n=3),
        ]
        result = dominance_prune(cuts)
        types = [type(c) for c in result]
        assert VertexCut not in types
        assert EdgeCut in types

    def test_vertex_survives_without_edge(self):
        cuts = [VertexCut(z=4, n=3), VertexCut(z=5, n=3)]
        result = dominance_prune(cuts)
        assert len(result) == 2  # nothing to dominate them


class TestDominancePruneSquareEdge:
    """Square cuts dominate edge cuts on their boundary."""

    def test_square_removes_all_four_edges(self):
        idx = square_index()
        cuts = cuts_from_index(idx)
        result = dominance_prune(cuts)
        # After pruning: only the SquareCut should remain (no VertexCuts, no EdgeCuts)
        assert all(isinstance(c, SquareCut) for c in result)
        assert len(result) == 1

    def test_square_cut_is_kept(self):
        idx = square_index()
        cuts = cuts_from_index(idx)
        result = dominance_prune(cuts)
        sq = result[0]
        assert sq.z == 4
        assert sq.free == frozenset({0, 1})


class TestDominancePruneCubeSquare:
    """Cube cuts dominate all 6 face squares."""

    def test_full_cube_prune(self):
        idx = full_cube_index()
        cuts = cuts_from_index(idx)
        result = dominance_prune(cuts)
        # Should have: 1 CubeCut + 8 StarCuts (one per vertex)
        cube_cuts = [c for c in result if isinstance(c, CubeCut)]
        star_cuts = [c for c in result if isinstance(c, StarCut)]
        assert len(cube_cuts) == 1
        assert len(star_cuts) == 8
        # No vertex, edge, or square cuts should survive
        assert not any(isinstance(c, VertexCut) for c in result)
        assert not any(isinstance(c, EdgeCut) for c in result)
        assert not any(isinstance(c, SquareCut) for c in result)


class TestDominancePruneCubeStarTulip:
    """
    Cube cuts dominate Star/Tulip cuts anchored at their own corners, when
    the star's/tulip's directions are confined to the cube's free dirs.

    This guards against fp_loop's face-probe step: inserting all 2^k
    corners of a face at once (face_k=3) simultaneously re-detects the
    identical cube AND forms a Star + Tulip at every one of those corners
    (each corner has exactly 3 freshly-created edges), so without this
    rule a single face-probe cut would be shadowed by up to 16 redundant
    weaker cuts.
    """

    def test_embedded_cube_prunes_its_own_star(self):
        idx = embedded_cube_index(n=5, free=(0, 1, 2))
        cuts = cuts_from_index(idx)
        # Sanity: the raw (unpruned) pool really does contain the echo
        # this rule is meant to remove.
        assert any(isinstance(c, StarCut) for c in cuts)
        # No echoed TulipCut to find here any more (2026-12-18): for a
        # *native* (k=3) cube, K always equals the cube's own free (all 3
        # core directions are used up by K itself), leaving zero room for a
        # non-empty L within free -- so the only tulip this specific
        # scenario could ever produce is the L=empty case, which
        # cuts_from_index() now refuses to emit at all (see cuts.py: an
        # empty-L "tulip" is outside the paper's own t>=4 definition and
        # always exactly equals the sum of the 3 constituent SquareCuts).
        # The dominance rule below is still real and still needed for a
        # genuine (L!=empty) tulip anchored at a cube corner -- see
        # test_cube_prunes_its_own_tulip, which exercises it directly
        # (only reachable at a face-probe cube with |free| >= 4, same as
        # TestDominancePruneCubePropeller below).
        assert not any(isinstance(c, TulipCut) for c in cuts)

        result = dominance_prune(cuts)
        cube_cuts = [c for c in result if isinstance(c, CubeCut)]
        assert len(cube_cuts) == 1
        assert not any(isinstance(c, StarCut) for c in result)

    def test_cube_prunes_its_own_tulip(self):
        # K uses 3 of the cube's 4 free directions, leaving the 4th as a
        # genuine (non-empty) leaf L -- K|L == free, anchored at the cube's
        # own corner z=0, so the dominance proof applies.
        cube = CubeCut(z=0, free=frozenset({0, 1, 2, 3}), n=6)
        tulip = TulipCut(z=0, K=frozenset({0, 1, 2}), L=frozenset({3}), n=6)
        result = dominance_prune([cube, tulip])
        assert not any(isinstance(c, TulipCut) for c in result)

    def test_star_with_leaf_outside_free_survives(self):
        # Star's leaves are not a subset of the cube's free dirs -> the
        # dominance proof doesn't apply, so it must survive.
        cube = CubeCut(z=0, free=frozenset({0, 1, 2}), n=5)
        star = StarCut(z=0, leaves=frozenset({0, 1, 3}), n=5)
        result = dominance_prune([cube, star])
        assert any(isinstance(c, StarCut) for c in result)

    def test_tulip_anchored_off_cube_survives(self):
        # Tulip's anchor disagrees with the cube's base outside free (bit 3
        # differs) -> not one of the cube's own corners, so it must survive.
        cube = CubeCut(z=0, free=frozenset({0, 1, 2}), n=5)
        tulip = TulipCut(z=0b01000, K=frozenset({0, 1, 2}), L=frozenset(), n=5)
        result = dominance_prune([cube, tulip])
        assert any(isinstance(c, TulipCut) for c in result)

    def test_degenerate_full_free_cube_keeps_stars(self):
        # free spans every direction (n == len(free)): cc's inequality is
        # the unsatisfiable "0 >= 1", so it must not be used to prune
        # anything (also covered by TestDominancePruneCubeSquare above).
        idx = full_cube_index()  # n=3, free={0,1,2}
        cuts = cuts_from_index(idx)
        result = dominance_prune(cuts)
        assert any(isinstance(c, StarCut) for c in result)


class TestDominancePruneCubePropeller:
    """
    Cube cuts dominate Propeller cuts anchored at their own corners, when
    the propeller's axis+blades are confined to the cube's free dirs.
    Mirrors TestDominancePruneCubeStarTulip. A native propeller needs >= 4
    directions (axis + >= 3 blades) but a native 3-dim cube's free is
    always size 3, so this rule is only reachable against a face-probe
    cube with |free| >= 4 -- built directly here rather than through
    StructureIndex/embedded_cube_index.
    """

    def test_cube_prunes_its_own_propeller(self):
        cube = CubeCut(z=0, free=frozenset({0, 1, 2, 3}), n=6)
        propeller = PropellerCut(z=0, axis=0, blades=frozenset({1, 2, 3}), n=6)
        result = dominance_prune([cube, propeller])
        assert not any(isinstance(c, PropellerCut) for c in result)

    def test_propeller_with_blade_outside_free_survives(self):
        # blade 4 is outside the cube's free={0,1,2,3} -> dominance proof
        # doesn't apply.
        cube = CubeCut(z=0, free=frozenset({0, 1, 2, 3}), n=6)
        propeller = PropellerCut(z=0, axis=0, blades=frozenset({1, 2, 4}), n=6)
        result = dominance_prune([cube, propeller])
        assert any(isinstance(c, PropellerCut) for c in result)

    def test_propeller_anchored_off_cube_survives(self):
        # anchor disagrees with the cube's base outside free (bit 4 differs)
        # -> not one of the cube's own corners.
        cube = CubeCut(z=0, free=frozenset({0, 1, 2, 3}), n=6)
        propeller = PropellerCut(z=0b010000, axis=0, blades=frozenset({1, 2, 3}), n=6)
        result = dominance_prune([cube, propeller])
        assert any(isinstance(c, PropellerCut) for c in result)

    def test_degenerate_full_free_cube_keeps_propeller(self):
        # free spans every direction: cc's inequality is the unsatisfiable
        # "0 >= 1", so it must not be used to prune anything.
        cube = CubeCut(z=0, free=frozenset({0, 1, 2, 3}), n=4)
        propeller = PropellerCut(z=0, axis=0, blades=frozenset({1, 2, 3}), n=4)
        result = dominance_prune([cube, propeller])
        assert any(isinstance(c, PropellerCut) for c in result)


class TestDominancePruneStar:
    """Only the maximal leaf-set star is kept per center."""

    def test_max_star_kept(self):
        # Two stars at center=0: one with 3 leaves, one with 2 (subset) → keep 3
        cuts = [
            StarCut(z=0, leaves=frozenset({0, 1, 2}), n=3),
            StarCut(z=0, leaves=frozenset({0, 1}), n=3),      # subset → dominated
        ]
        result = dominance_prune(cuts)
        assert len(result) == 1
        assert result[0].leaves == frozenset({0, 1, 2})

    def test_different_centers_both_kept(self):
        cuts = [
            StarCut(z=0, leaves=frozenset({0, 1, 2}), n=3),
            StarCut(z=7, leaves=frozenset({0, 1, 2}), n=3),
        ]
        result = dominance_prune(cuts)
        assert len(result) == 2


class TestDominancePruneTulip:
    """Only the max extra-leaf-set tulip is kept per (center, K)."""

    def test_max_tulip_kept(self):
        K = frozenset({0, 1, 2})
        cuts = [
            TulipCut(z=0, K=K, L=frozenset({3}), n=5),   # more leaves
            TulipCut(z=0, K=K, L=frozenset(), n=5),        # fewer → dominated
        ]
        result = dominance_prune(cuts)
        assert len(result) == 1
        assert result[0].L == frozenset({3})

    def test_different_K_both_kept(self):
        cuts = [
            TulipCut(z=0, K=frozenset({0, 1, 2}), L=frozenset(), n=4),
            TulipCut(z=0, K=frozenset({1, 2, 3}), L=frozenset(), n=4),
        ]
        result = dominance_prune(cuts)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# select_cuts() — end-to-end pipeline (dominance_prune, keep every survivor)
# ---------------------------------------------------------------------------

class TestSelectCuts:
    def test_basic_pipeline(self):
        # Square index: after prune → 1 SquareCut(4, {0,1}); no vertex/edge
        # cuts survive since the square dominates all of them.
        idx = square_index()
        cuts = cuts_from_index(idx)
        result = select_cuts(cuts)
        assert len(result) == 1
        assert isinstance(result[0], SquareCut)

    def test_matches_dominance_prune(self):
        idx = star_index()
        cuts = cuts_from_index(idx)
        assert select_cuts(cuts) == dominance_prune(cuts)

    def test_prune_false_includes_dominated(self):
        # Without pruning, vertex/edge cuts are also returned.
        idx = square_index()
        cuts = cuts_from_index(idx)
        result_pruned   = select_cuts(cuts, prune=True)
        result_unpruned = select_cuts(cuts, prune=False)
        assert result_unpruned == cuts
        assert len(result_unpruned) > len(result_pruned)

    def test_star_cuts_not_dominated_by_cube(self):
        # In the full cube, star cuts should survive dominance pruning
        idx = full_cube_index()
        cuts = cuts_from_index(idx)
        result = select_cuts(cuts)
        assert any(isinstance(c, StarCut) for c in result)
