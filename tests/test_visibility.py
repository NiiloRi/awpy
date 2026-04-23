"""Test the visibility module."""

import pytest
from click.testing import CliRunner

import awpy.cli
import awpy.data
import awpy.vector
import awpy.visibility
from awpy.vector import Vector3
from awpy.visibility import (
    BODY_SAMPLE_OFFSETS,
    DEFAULT_BODY_SAMPLES,
    PlayerVisibilityResult,
    Triangle,
    VisibilityChecker,
    VisibilityQuery,
    VisibilityResult,
)


def check_visibility_brute_force(
    start: awpy.vector.Vector3 | tuple | list,
    end: awpy.vector.Vector3 | tuple | list,
    triangles: list[awpy.visibility.Triangle],
) -> bool:
    """Check visibility by testing against all triangles directly."""
    start_vec = awpy.vector.Vector3.from_input(start)
    end_vec = awpy.vector.Vector3.from_input(end)

    # Calculate ray direction and length
    direction = end_vec - start_vec
    distance = direction.length()

    if distance < 1e-6:
        return True

    direction = direction.normalize()

    # Check intersection with each triangle
    for triangle in triangles:
        t = awpy.visibility.VisibilityChecker._ray_triangle_intersection(None, start_vec, direction, triangle)
        if t is not None and t <= distance:
            return False

    return True


class TestVisibility:
    """Tests the Awpy calculation functions."""

    @pytest.fixture(autouse=True)
    def setup_runner(self):
        """Setup CLI runner."""
        self.runner = CliRunner()
        self.runner.invoke(awpy.cli.get, ["usd", "de_dust2"])

    def test_basic_visibility(self):
        """Tests basic visibility for de_dust2."""
        de_dust2_tri = awpy.data.TRIS_DIR / "de_dust2.tri"
        tris = awpy.visibility.VisibilityChecker.read_tri_file(de_dust2_tri)
        vc = awpy.visibility.VisibilityChecker(path=de_dust2_tri)

        test_points = [
            # Structured as (point1, point2, expected_visibility)
            (
                (-651, -831, 179),  # t_spawn_pos_1
                (-992, -766, 181),  # t_spawn_pos_2
                True,
            ),
            (
                (-651, -831, 179),  # t_spawn_pos_1
                (15, 2168, -65),  # ct_spawn_pos
                False,
            ),
            (
                (-485.90, 1737.51, -60.28),  # mid_doors_ct
                (-489.97, 1532.02, -61.08),  # mid_doors_t
                False,
            ),
            (
                (-515.23, 2251.36, -55.76),  # ct_spawn_towards_b
                (1318.11, 2027.95, 62.41),  # long_a_near_site
                True,
            ),
            (
                (195.87492752075195, 2467.874755859375, -52.5000057220459),
                (-860.0001831054688, -733.0000610351562, 190.00000254313153),
                False,
            ),
        ]

        # Test both BVH and brute force methods
        for start, end, expected in test_points:
            bvh_result = vc.is_visible(start, end)
            brute_force_result = check_visibility_brute_force(start, end, tris)

            # Test visibility in both directions
            bvh_result_reverse = vc.is_visible(end, start)
            brute_force_result_reverse = check_visibility_brute_force(end, start, tris)

            # Assert all results match the expected outcome
            assert bvh_result == expected, f"BVH visibility from {start} to {end} failed"
            assert brute_force_result == expected, f"Brute force visibility from {start} to {end} failed"
            assert bvh_result == brute_force_result, f"BVH and brute force results differ for {start} to {end}"

            # Assert reverse direction matches
            assert bvh_result == bvh_result_reverse, f"BVH visibility not symmetric for {start} and {end}"
            assert brute_force_result == brute_force_result_reverse, (
                f"Brute force visibility not symmetric for {start} and {end}"
            )


def _wall_triangles(
    *, x_min: float = -100.0, x_max: float = 100.0, z_min: float = 0.0, z_max: float = 100.0
) -> list[Triangle]:
    """A single vertical wall at y=0 spanning the given x / z rectangle."""
    p1 = Vector3(x_min, 0.0, z_min)
    p2 = Vector3(x_max, 0.0, z_min)
    p3 = Vector3(x_max, 0.0, z_max)
    p4 = Vector3(x_min, 0.0, z_max)
    return [Triangle(p1, p2, p3), Triangle(p1, p3, p4)]


@pytest.fixture
def tall_wall_checker() -> VisibilityChecker:
    """Checker with a wall tall enough to block every body sample."""
    return VisibilityChecker(triangles=_wall_triangles(z_max=100.0))


@pytest.fixture
def low_wall_checker() -> VisibilityChecker:
    """Checker with a wall reaching z=40 — blocks feet/pelvis, not chest/head."""
    return VisibilityChecker(triangles=_wall_triangles(z_max=40.0))


class TestBackwardCompatibility:
    """The original boolean API must keep working exactly as before."""

    def test_is_visible_still_returns_bool(self, tall_wall_checker: VisibilityChecker):
        """`is_visible` returns a raw bool, not a result object."""
        assert tall_wall_checker.is_visible((-50, -10, 10), (-50, 10, 10)) is False
        assert tall_wall_checker.is_visible((500, -10, 10), (500, 10, 10)) is True

    def test_is_visible_same_point_is_true(self, tall_wall_checker: VisibilityChecker):
        """Degenerate zero-length segment is trivially visible."""
        assert tall_wall_checker.is_visible((0, 50, 50), (0, 50, 50)) is True

    def test_is_visible_almost_same_point(self, tall_wall_checker: VisibilityChecker):
        """Extremely short segment (<1e-6) is treated as visible."""
        assert tall_wall_checker.is_visible((0, 50, 50), (0, 50, 50.0000001)) is True


class TestBatchIsVisible:
    """Batch wrapper returns one boolean per input pair."""

    def test_returns_list_of_bool_in_order(self, tall_wall_checker: VisibilityChecker):
        """Order preservation plus per-pair correctness."""
        pairs = [
            ((-50, -10, 10), (-50, 10, 10)),  # blocked
            ((500, -10, 10), (500, 10, 10)),  # clear (past wall edge)
            ((-50, -10, 10), (-50, -20, 10)),  # same side → clear
        ]
        result = tall_wall_checker.batch_is_visible(pairs)
        assert result == [False, True, True]
        assert all(isinstance(item, bool) for item in result)

    def test_empty_input_gives_empty_output(self, tall_wall_checker: VisibilityChecker):
        """An empty iterable returns an empty list, not an error."""
        assert tall_wall_checker.batch_is_visible([]) == []

    def test_matches_per_call_is_visible(self, tall_wall_checker: VisibilityChecker):
        """Batch result equals per-call `is_visible` — the wrapper contract."""
        pairs = [
            ((-50, -10, 10), (-50, 10, 10)),
            ((500, -10, 10), (500, 10, 10)),
        ]
        per_call = [tall_wall_checker.is_visible(s, e) for s, e in pairs]
        assert tall_wall_checker.batch_is_visible(pairs) == per_call


class TestVisibilityInfo:
    """Structured batch output via `visibility_info`."""

    def test_tuple_pairs_produce_unidentified_results(self, tall_wall_checker: VisibilityChecker):
        """Plain 2-tuple input yields a result with null IDs."""
        results = tall_wall_checker.visibility_info([((-50, -10, 10), (-50, 10, 10))])
        assert len(results) == 1
        r = results[0]
        assert isinstance(r, VisibilityResult)
        assert r.visible is False
        assert r.start_id is None
        assert r.end_id is None

    def test_4_tuple_pairs_carry_ids_through(self, tall_wall_checker: VisibilityChecker):
        """4-tuple input surfaces IDs into the result dataclass."""
        results = tall_wall_checker.visibility_info(
            [((-50, -10, 10), (-50, 10, 10), "attacker1", "victim1")]
        )
        r = results[0]
        assert r.start_id == "attacker1"
        assert r.end_id == "victim1"

    def test_query_objects_pass_through(self, tall_wall_checker: VisibilityChecker):
        """`VisibilityQuery` input preserves identifiers."""
        q = VisibilityQuery(
            start=(500, -10, 10),
            end=(500, 10, 10),
            start_id=42,
            end_id=99,
        )
        results = tall_wall_checker.visibility_info([q])
        r = results[0]
        assert r.visible is True
        assert r.start_id == 42
        assert r.end_id == 99

    def test_mixed_input_shapes_are_supported(self, tall_wall_checker: VisibilityChecker):
        """Callers can freely mix query shapes in the same iterable."""
        results = tall_wall_checker.visibility_info(
            [
                ((500, -10, 10), (500, 10, 10)),  # bare tuple
                VisibilityQuery(start=(-50, -10, 10), end=(-50, 10, 10), start_id="A"),
            ]
        )
        assert [r.visible for r in results] == [True, False]
        assert results[1].start_id == "A"

    def test_result_positions_are_vector3(self, tall_wall_checker: VisibilityChecker):
        """The output's `start` / `end` are always `Vector3` regardless of input."""
        results = tall_wall_checker.visibility_info([((1, 2, 3), (4, 5, 6))])
        assert isinstance(results[0].start, Vector3)
        assert isinstance(results[0].end, Vector3)
        assert (results[0].start.x, results[0].start.y, results[0].start.z) == (1, 2, 3)

    def test_invalid_shape_raises_type_error(self, tall_wall_checker: VisibilityChecker):
        """A 3-tuple is not a supported query shape."""
        with pytest.raises(TypeError):
            tall_wall_checker.visibility_info([((0, 0, 0), (1, 1, 1), "extra")])

    def test_empty_iterable_returns_empty_list(self, tall_wall_checker: VisibilityChecker):
        """Empty input yields an empty list, not an exception."""
        assert tall_wall_checker.visibility_info([]) == []


class TestMutualVisibility:
    """Mutual visibility mirrors single-direction LOS in v1."""

    def test_mutual_true_when_clear(self, tall_wall_checker: VisibilityChecker):
        """Clear line of sight → mutual visibility is True."""
        a = (500, -10, 10)
        b = (500, 10, 10)
        assert tall_wall_checker.mutual_visibility(a, b) is True

    def test_mutual_false_when_blocked(self, tall_wall_checker: VisibilityChecker):
        """Blocked line of sight → mutual visibility is False."""
        a = (-50, -10, 10)
        b = (-50, 10, 10)
        assert tall_wall_checker.mutual_visibility(a, b) is False

    def test_mutual_matches_both_directions(self, tall_wall_checker: VisibilityChecker):
        """Symmetry invariant of the first-pass ray-cast engine."""
        a = (500, -10, 10)
        b = (500, 10, 10)
        assert tall_wall_checker.mutual_visibility(a, b) == tall_wall_checker.is_visible(a, b)
        assert tall_wall_checker.mutual_visibility(a, b) == tall_wall_checker.is_visible(b, a)


class TestPlayerVisibility:
    """Player-level helper with body-sample fan-out."""

    def test_single_sample_default(self, tall_wall_checker: VisibilityChecker):
        """Default sample is `chest`. A tall wall blocks it."""
        result = tall_wall_checker.player_visibility((0, -50, 0), (0, 50, 0))
        assert isinstance(result, PlayerVisibilityResult)
        assert result.a_to_b is False
        assert result.b_to_a is False
        assert result.mutual is False
        assert result.body_samples == DEFAULT_BODY_SAMPLES

    def test_any_body_sample_clear_means_visible(self, low_wall_checker: VisibilityChecker):
        """With a low wall, head-to-head is clear → players are visible."""
        result = low_wall_checker.player_visibility(
            (0, -50, 0), (0, 50, 0), body_samples=("head",)
        )
        assert result.a_to_b is True
        assert result.mutual is True

    def test_pelvis_only_is_blocked_by_low_wall(self, low_wall_checker: VisibilityChecker):
        """With only a low sample point, the low wall blocks it."""
        result = low_wall_checker.player_visibility(
            (0, -50, 0), (0, 50, 0), body_samples=("pelvis",)
        )
        assert result.a_to_b is False
        assert result.b_to_a is False
        assert result.mutual is False

    def test_multi_sample_any_clear_wins(self, low_wall_checker: VisibilityChecker):
        """``head`` clears the low wall; mixing head+pelvis still yields visible."""
        result = low_wall_checker.player_visibility(
            (0, -50, 0), (0, 50, 0), body_samples=("head", "pelvis")
        )
        assert result.a_to_b is True
        assert result.mutual is True
        assert set(result.body_samples) == {"head", "pelvis"}

    def test_ids_flow_through(self, low_wall_checker: VisibilityChecker):
        """Player IDs supplied to ``player_visibility`` appear in the result."""
        result = low_wall_checker.player_visibility(
            (0, -50, 0), (0, 50, 0),
            body_samples=("head",),
            a_id="steam_A",
            b_id="steam_B",
        )
        assert result.a_id == "steam_A"
        assert result.b_id == "steam_B"

    def test_positions_normalized_to_vector3(self, tall_wall_checker: VisibilityChecker):
        """Result positions are normalised to ``Vector3`` regardless of input type."""
        result = tall_wall_checker.player_visibility((1, 2, 3), (4, 5, 6))
        assert isinstance(result.a_pos, Vector3)
        assert isinstance(result.b_pos, Vector3)

    def test_empty_body_samples_falls_back_to_default(self, tall_wall_checker: VisibilityChecker):
        """Passing ``()`` uses the module default instead of raising."""
        result = tall_wall_checker.player_visibility((0, 50, 0), (0, 50, 0), body_samples=())
        assert result.body_samples == DEFAULT_BODY_SAMPLES

    def test_unknown_sample_name_raises_keyerror(self, tall_wall_checker: VisibilityChecker):
        """Unknown ``body_samples`` name surfaces a KeyError pointing at the typo."""
        with pytest.raises(KeyError):
            tall_wall_checker.player_visibility((0, 0, 0), (1, 1, 1), body_samples=("eyeballs",))

    def test_same_player_position_is_mutually_visible(self, tall_wall_checker: VisibilityChecker):
        """Two players at the exact same spot are trivially mutually visible."""
        result = tall_wall_checker.player_visibility((500, 50, 0), (500, 50, 0))
        assert result.a_to_b is True
        assert result.b_to_a is True
        assert result.mutual is True


class TestAnalysisLayerDeterminism:
    """Repeated calls with identical inputs must produce identical outputs."""

    def test_batch_is_deterministic(self, tall_wall_checker: VisibilityChecker):
        """``batch_is_visible`` returns identical output across repeated calls."""
        pairs = [
            ((-50, -10, 10), (-50, 10, 10)),
            ((500, -10, 10), (500, 10, 10)),
        ]
        assert tall_wall_checker.batch_is_visible(pairs) == tall_wall_checker.batch_is_visible(pairs)

    def test_player_visibility_is_deterministic(self, low_wall_checker: VisibilityChecker):
        """``player_visibility`` returns identical output across repeated calls."""
        a = low_wall_checker.player_visibility(
            (0, -50, 0), (0, 50, 0), body_samples=("head", "pelvis")
        )
        b = low_wall_checker.player_visibility(
            (0, -50, 0), (0, 50, 0), body_samples=("head", "pelvis")
        )
        assert a == b


class TestBodySampleOffsets:
    """Module-level offsets sanity-check — documentation anchor for callers."""

    def test_all_defaults_are_vector3(self):
        """Every entry in ``BODY_SAMPLE_OFFSETS`` is a ``Vector3``."""
        for name, offset in BODY_SAMPLE_OFFSETS.items():
            assert isinstance(offset, Vector3), f"{name} offset is not a Vector3"

    def test_head_is_above_feet(self):
        """Sanity: the head offset sits above the feet offset."""
        assert BODY_SAMPLE_OFFSETS["head"].z > BODY_SAMPLE_OFFSETS["feet"].z

    def test_chest_is_between_pelvis_and_head(self):
        """Sanity: vertical ordering pelvis < chest < head."""
        assert (
            BODY_SAMPLE_OFFSETS["pelvis"].z
            < BODY_SAMPLE_OFFSETS["chest"].z
            < BODY_SAMPLE_OFFSETS["head"].z
        )
