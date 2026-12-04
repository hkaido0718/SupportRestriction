"""Specification tests for the Andrews–Soares test.

The three groups cover inference from moments, estimation from data and graphs, and
the committed R comparisons. Expected values come from the assignment, closed forms,
observation-by-observation influence calculations, or the shared R reference CSV.
Graph inequalities are aligned by their vertex sets, never by NetworkX's MIS order.
No test runs R; the only CSV written by a test goes into pytest's temporary directory.
"""

import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from as_test import (
    ASTestResult,
    MomentEstimates,
    as_test,
    as_test_from_moments,
    estimate_moments,
)
from graph_analysis_utils import GraphAnalyzer
from iv_model import IVModel
from partial_monotonicity_model import PartialMonotonicityModel


# --------------------------------------------------------------------------- helpers

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "as_test"
VERTICES = [(0, 0), (1, 0), (0, 1), (1, 1)]
SETS = [frozenset([(1, 0), (0, 1)]), frozenset([(0, 0), (1, 1)])]
A4 = np.array([[0, 1, 1, 0], [1, 0, 0, 1]])
P4 = np.array([0.75, 0.25, 0.25, 0.75])
M4 = np.array([-0.5, 0.5])
SIGMA4 = np.array([[0.75, -0.75], [-0.75, 0.75]])
DATA_OPTIONS = dict(node_cols=("y", "d"), group_cols=("d",))
IV_OPTIONS = dict(node_cols=("y", "d", "z"), group_cols=("z",))


@pytest.fixture
def five_draws():
    return np.array([(0, 0), (1, 0), (1, -1), (2, -1), (2, -2)], dtype=float)


@pytest.fixture
def section4_data():
    return pd.DataFrame(
        [(0, 0)] * 6 + [(1, 0)] * 2 + [(0, 1)] * 2 + [(1, 1)] * 6,
        columns=["y", "d"],
    )


@pytest.fixture
def section4_analyzer():
    graph = nx.Graph()
    # Deliberately differ from save_vertex_mis_incidence's default column order.
    graph.add_nodes_from((y, d) for y in (0, 1) for d in (0, 1))
    graph.add_edges_from(((y, 0), (y, 1)) for y in (0, 1))
    return GraphAnalyzer(graph, lambda node: node[1])


@pytest.fixture
def section4_incidence():
    return pd.DataFrame(A4.copy(), columns=pd.Index(VERTICES, tupleize_cols=False))


@pytest.fixture
def iv_data():
    return pd.DataFrame({
        "z": [0, 0, 0, 0, 1, 1, 1, 1],
        "y": [0, 0, 0, 1, 0, 1, 1, 1],
        "d": [0, 0, 1, 1, 0, 0, 1, 1],
        "id": list(range(8)),
    })


@pytest.fixture
def iv_analyzer():
    model = IVModel((0, 1), (0, 1), (0, 1))
    return GraphAnalyzer(model.build_graph(), model.group_fn)


@pytest.fixture(scope="module")
def shared_draws():
    return pd.read_csv(EXAMPLES / "synthetic_draws.csv").to_numpy()


@pytest.fixture(scope="module")
def r_reference():
    return pd.read_csv(EXAMPLES / "r_reference.csv").set_index("case")


def row_vertex_sets(table):
    return [
        frozenset(vertex for vertex, entry in zip(table.columns, row) if entry == 1)
        for row in table.to_numpy()
    ]


def section4_row_order(table):
    members = row_vertex_sets(table)
    assert len(members) == 2 and set(members) == set(SETS)
    return [members.index(vertices) for vertices in SETS]


def aligned_section4_incidence(table):
    aligned = table.iloc[section4_row_order(table)].loc[:, VERTICES].copy()
    aligned.index = pd.RangeIndex(2)
    return aligned


def assert_section4_moments(moments):
    assert isinstance(moments, MomentEstimates)
    assert isinstance(moments.incidence, pd.DataFrame)
    assert isinstance(moments.p_hat, pd.Series)
    assert not isinstance(moments.incidence.columns, pd.MultiIndex)
    assert not isinstance(moments.p_hat.index, pd.MultiIndex)
    order = section4_row_order(moments.incidence)
    np.testing.assert_array_equal(aligned_section4_incidence(moments.incidence), A4)
    np.testing.assert_allclose(moments.p_hat.reindex(VERTICES), P4, rtol=0, atol=1e-14)
    np.testing.assert_allclose(moments.m_hat[order], M4, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        moments.Sigma_hat[np.ix_(order, order)], SIGMA4, rtol=0, atol=1e-14
    )
    assert moments.n == 16
    assert moments.group_counts == {(0,): 8, (1,): 8}


def assert_simulation(result, maxima, statistic, *, selected, n, alpha=0.05):
    """Check all inference fields against independently supplied simulated maxima."""
    critical = float(np.quantile(maxima, 1 - alpha, method="linear"))
    exceedances = int(np.count_nonzero(maxima >= statistic))
    assert isinstance(result, ASTestResult)
    assert type(result.statistic) is float
    assert type(result.critical_value) is float
    assert type(result.reject) is bool
    assert type(result.p_value) is float
    assert result.statistic == pytest.approx(statistic, rel=0, abs=1e-12)
    assert result.critical_value == pytest.approx(critical, rel=0, abs=1e-12)
    assert result.reject is bool(statistic > critical)
    assert result.exceedances == exceedances
    assert result.p_value == exceedances / len(maxima)
    assert tuple(result.selected) == tuple(selected)
    assert result.n == n
    assert result.n_draws == len(maxima)
    assert result.alpha == alpha


def assert_same_results(left, right):
    """Compare equivalent calls, allowing only floating-point summation differences."""
    for name in ("statistic", "critical_value", "p_value"):
        assert getattr(left, name) == pytest.approx(getattr(right, name), rel=0, abs=1e-12)
    for name in ("reject", "selected", "n", "n_draws", "exceedances", "labels", "alpha"):
        assert getattr(left, name) == getattr(right, name)
    np.testing.assert_allclose(left.t_stats, right.t_stats, rtol=0, atol=1e-12)


def influence_reference(data, table, node_cols, group_cols):
    """Assignment Section 2, using plain loops to count and match observations."""
    observations = list(data.loc[:, list(node_cols)].itertuples(index=False, name=None))
    vertices = list(table.columns)
    positions = [node_cols.index(name) for name in group_cols]

    def group(vertex):
        return tuple(vertex[position] for position in positions)

    n = len(observations)
    counts = {group(v): sum(group(row) == group(v) for row in observations) for v in vertices}
    probabilities = np.array([
        sum(row == vertex for row in observations) / counts[group(vertex)]
        for vertex in vertices
    ])
    psi = np.zeros((n, len(vertices)))
    for i, observation in enumerate(observations):
        for k, vertex in enumerate(vertices):
            if group(observation) == group(vertex):
                psi[i, k] = (n / counts[group(vertex)]) * (
                    int(observation == vertex) - probabilities[k]
                )
    incidence = table.to_numpy(dtype=float)
    h = psi @ incidence.T
    return probabilities, incidence @ probabilities - 1, h.T @ h / n, counts


def assert_r_result(result, row):
    assert result.statistic == pytest.approx(float(row.statistic), rel=0, abs=1e-12)
    assert result.critical_value == pytest.approx(float(row.critical_value), rel=0, abs=1e-12)
    assert result.reject is bool(int(row.reject))
    assert result.exceedances == int(row.K)
    assert result.n_draws == int(row.n_draws)
    assert result.p_value == pytest.approx(float(row.p_value), rel=0, abs=1e-15)
    selected = tuple(int(position) - 1 for position in str(row.selected_rows_1based).split())
    assert tuple(result.selected) == selected


# --------------------------------------------------------------------------- moments

def test_section4_from_moments(five_draws):
    """Assignment Section 4 fixes the statistic, five-draw quantile, K and selection."""
    result = as_test_from_moments(M4, SIGMA4, 16, draws=five_draws)
    maxima = np.abs(five_draws[:, 0] - five_draws[:, 1]) / math.sqrt(2)
    assert_simulation(result, maxima, 4 / math.sqrt(3), selected=(0, 1), n=16)
    assert result.statistic == pytest.approx(2.309401, rel=0, abs=5e-7)
    assert result.critical_value == pytest.approx(2.687006, rel=0, abs=5e-7)
    assert result.reject is False
    assert result.exceedances == 1
    assert result.p_value == 0.2
    assert tuple(result.labels) == (0, 1)
    np.testing.assert_allclose(result.t_stats, [-4 / math.sqrt(3), 4 / math.sqrt(3)])
    assert result.inequalities is None and result.moments is None


@pytest.mark.parametrize("supplied", [False, True], ids=["requested-B", "supplied-B"])
def test_empty_selection_reports_B_without_generating_draws(monkeypatch, supplied):
    """Empty selection returns the specified sentinel fields and preserves B."""
    def unexpected_rng(*args, **kwargs):
        pytest.fail("empty selection must not generate draws")

    monkeypatch.setattr(np.random, "default_rng", unexpected_rng)
    options = {"n_draws": 17}
    if supplied:
        options["draws"] = np.zeros((7, 2))
    result = as_test_from_moments(
        [-1, -2], np.eye(2), 100, labels=("first", "second"), **options
    )
    assert result.statistic == 0.0
    assert result.critical_value is None
    assert result.reject is False
    assert result.p_value == 1.0
    assert tuple(result.selected) == ()
    assert result.exceedances is None
    assert result.n_draws == (7 if supplied else 17)
    assert result.n == 100
    assert result.alpha == 0.05
    assert tuple(result.labels) == ("first", "second")
    np.testing.assert_array_equal(result.t_stats, [-10, -20])


@pytest.mark.parametrize("above", [False, True], ids=["exact-boundary", "one-ulp-above"])
def test_selection_boundary_is_strict(above):
    """At n=4, exactly -log(n) is excluded and the next representable value is selected."""
    moment = -math.log(4) / 2
    if above:
        moment = np.nextafter(moment, 0.0)
    result = as_test_from_moments([moment], [[1.0]], 4, draws=[[-1], [1]], labels=["edge"])
    assert result.t_stats[0] == 2 * moment
    assert tuple(result.selected) == (("edge",) if above else ())
    if above:
        assert result.t_stats[0] > -math.log(4)
        assert_simulation(result, np.array([-1, 1]), 0.0, selected=("edge",), n=4)
    else:
        assert result.t_stats[0] == -math.log(4)
        assert result.critical_value is None
        assert result.reject is False and result.p_value == 1.0


def test_one_selected_moment_uses_full_correlation_root(five_draws):
    """Selection of one of two correlated rows happens after taking the full root."""
    covariance = np.array([[1.0, 0.6], [0.6, 1.0]])
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    root = eigenvectors @ np.diag(np.sqrt(eigenvalues)) @ eigenvectors.T
    maxima = (five_draws @ root)[:, 0]
    expected_critical = np.quantile(maxima, 0.95, method="linear")
    assert not np.isclose(expected_critical, np.quantile(five_draws[:, 0], 0.95, method="linear"))
    result = as_test_from_moments(
        [0.1, -1], covariance, 100, draws=five_draws, labels=("kept", "excluded")
    )
    assert_simulation(result, maxima, 1.0, selected=("kept",), n=100)
    assert tuple(result.labels) == ("kept", "excluded")
    np.testing.assert_array_equal(result.t_stats, [1, -10])


def test_exact_tie_at_critical_value_counts_toward_K():
    """An exactly representable tie is not rejected and all tied maxima count in K."""
    draws = np.array([0.0] * 10 + [1.0] * 10).reshape(-1, 1)
    result = as_test_from_moments([0.5], [[1.0]], 4, draws=draws)
    assert result.statistic == result.critical_value == 1.0
    assert result.reject is False
    assert result.exceedances == 10
    assert result.p_value == 0.5
    assert_simulation(result, draws[:, 0], 1.0, selected=(0,), n=4)


@pytest.mark.parametrize("alpha", [0.05, 0.9])
def test_zero_statistic_uses_raw_simulated_maxima(alpha):
    """Raw maxima give p<1 at T=0, and a negative critical value rejects T=0."""
    draws = np.array([-2.0, -1.0, 0.0, 1.0, 2.0]).reshape(-1, 1)
    result = as_test_from_moments([-0.1], [[1.0]], 4, draws=draws, alpha=alpha)
    assert_simulation(result, draws[:, 0], 0.0, selected=(0,), n=4, alpha=alpha)
    assert result.p_value == 3 / 5 < 1
    if alpha == 0.9:
        assert result.critical_value < 0
        assert result.reject is True


def test_statistic_above_all_draws_has_no_pseudocount():
    """The empirical tail is exactly K/B, including zero exceedances."""
    draws = np.array([[-1.0], [0.0], [1.0]])
    result = as_test_from_moments([1.0], [[1.0]], 4, draws=draws)
    assert_simulation(result, draws[:, 0], 2.0, selected=(0,), n=4)
    assert result.exceedances == 0 and result.p_value == 0.0


def test_quantile_rejection_can_disagree_with_p_value(five_draws):
    """Plan Section 7: the five-draw interpolated cutoff can reject with p=0.2."""
    maxima = np.abs(five_draws[:, 0] - five_draws[:, 1]) / math.sqrt(2)
    cutoff = np.quantile(maxima, 0.95, method="linear")
    target = (cutoff + maxima.max()) / 2
    moments = np.array([-target, target]) * math.sqrt(0.75) / 4
    result = as_test_from_moments(moments, SIGMA4, 16, draws=five_draws)
    assert cutoff < result.statistic < maxima.max()
    assert_simulation(result, maxima, target, selected=(0, 1), n=16)
    assert result.reject is True
    assert result.p_value == 0.2 > result.alpha


@pytest.mark.parametrize("rho", [-1.0, 1.0 + 1e-13], ids=["minus-one", "rounding-negative"])
def test_singular_and_rounding_negative_eigenvalues_are_accepted(rho, five_draws):
    """Correlation -1 is admissible and a roughly -1e-13 eigenvalue is clipped."""
    covariance = np.array([[1.0, rho], [rho, 1.0]])
    if rho == -1:
        maxima = np.abs(five_draws[:, 0] - five_draws[:, 1]) / math.sqrt(2)
    else:
        # Clipping the eigenvalue 1-rho leaves the all-ones rank-one root.
        maxima = math.sqrt(1 + rho) * five_draws.sum(axis=1) / 2
    result = as_test_from_moments([0.1, 0.1], covariance, 4, draws=five_draws)
    assert_simulation(result, maxima, 0.2, selected=(0, 1), n=4)


@pytest.mark.parametrize("moments", [[0.1, 0.1], [-1.0, -1.0]], ids=["selected", "empty"])
def test_materially_negative_eigenvalue_raises_even_without_selection(moments):
    """Decision 11 checks positive semidefiniteness before any empty-selection return."""
    with pytest.raises(ValueError, match="positive semidefinite|eigenvalue"):
        as_test_from_moments(moments, [[1, 2], [2, 1]], 100)


@pytest.mark.parametrize("variance", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_invalid_variance_names_only_the_offending_row(variance):
    """Zero, negative and non-finite variances must identify the offending inequality."""
    with pytest.raises(ValueError, match="bad-row") as error:
        as_test_from_moments([0, 0], [[1, 0], [0, variance]], 4, labels=["good-row", "bad-row"])
    assert "good-row" not in str(error.value)


@pytest.mark.parametrize("covariance", [np.eye(1), np.ones((2, 3)), np.ones(2)])
def test_covariance_shape_must_match_moments(covariance):
    """The covariance must have one row and column per input moment."""
    with pytest.raises(ValueError, match="shape|Sigma_hat"):
        as_test_from_moments([0, 0], covariance, 4)


@pytest.mark.parametrize(
    "covariance, pattern",
    [([[1, 0.3], [0.1, 1]], "symmetric"), ([[1, np.nan], [np.nan, 1]], "finite|nan")],
    ids=["asymmetric", "nonfinite-off-diagonal"],
)
def test_invalid_covariance_entries(covariance, pattern):
    """Covariance symmetry and finiteness apply to off-diagonal entries too."""
    with pytest.raises(ValueError, match=pattern):
        as_test_from_moments([0, 0], covariance, 4)


@pytest.mark.parametrize(
    "draws",
    [np.zeros((3, 1)), [[0, np.nan]], [[0, np.inf]], np.zeros(2), np.zeros((1, 1, 2)), np.empty((0, 2))],
    ids=["wrong-columns", "nan", "infinity", "one-dimensional", "three-dimensional", "no-rows"],
)
def test_invalid_draws(draws):
    """Supplied draws must be finite, nonempty and B by the full number of moments."""
    with pytest.raises(ValueError, match="draws"):
        as_test_from_moments([0, 0], np.eye(2), 4, draws=draws)


@pytest.mark.parametrize("alpha", [0, 1, 1.5])
def test_invalid_alpha(alpha):
    """The significance level lies strictly between zero and one."""
    with pytest.raises(ValueError, match="alpha"):
        as_test_from_moments([0], [[1]], 4, alpha=alpha)


@pytest.mark.parametrize("n", [0, 2.5, True])
def test_invalid_sample_size(n):
    """The sample size is a positive integer, excluding booleans."""
    with pytest.raises((TypeError, ValueError), match=r"\bn\b.*positive integer"):
        as_test_from_moments([0], [[1]], n)


def test_no_input_moments_raises():
    """J=0 is an error, distinct from selecting none of the supplied inequalities."""
    with pytest.raises(ValueError, match="no inequalities to test"):
        as_test_from_moments([], np.empty((0, 0)), 4)


def test_asymmetry_is_judged_on_correlations():
    """A large variance in another row must not hide an asymmetric pair of covariances."""
    covariance = [[1e12, 0.0, 0.0], [0.0, 1.0, 0.8], [0.0, -0.8, 1.0]]
    with pytest.raises(ValueError, match="symmetric"):
        as_test_from_moments([0, 0, 0], covariance, 100, draws=[[0.0, 1.0, 0.0]])


def test_overflowing_correlation_raises_value_error():
    """Finite inputs whose correlation overflows are refused before the eigensolver."""
    covariance = [[1e-200, 1e200], [1e200, 1e-200]]
    with pytest.raises(ValueError, match="not finite"):
        as_test_from_moments([0, 0], covariance, 100, draws=[[0.0, 0.0]])


def test_huge_finite_covariance_is_not_positive_semidefinite():
    """A covariance near the largest float must not overflow past the eigenvalue check."""
    covariance = [[1, 1e308], [1e308, 1]]
    with pytest.raises(ValueError, match="positive semidefinite"):
        as_test_from_moments([0, 0], covariance, 4, draws=[[0, 0], [1, 1]])


@pytest.mark.parametrize(
    "replacement",
    [dict(m_hat=[0.5 + 3j]), dict(Sigma_hat=[[1.0 + 2j]]), dict(draws=[[1.0 + 4j]]),
     dict(m_hat=["0.5"]),
     dict(m_hat=np.array([np.complex128(0.5 + 3j)], dtype=object))],
    ids=["complex-moment", "complex-covariance", "complex-draws", "text-moment",
         "complex-in-object-array"],
)
def test_non_real_inputs_are_refused(replacement):
    """Complex numbers and text are not silently converted to real numbers."""
    arguments = dict(m_hat=[0.5], Sigma_hat=[[1.0]], draws=[[1.0]]) | replacement
    with pytest.raises(TypeError, match="real numbers"):
        as_test_from_moments(
            arguments["m_hat"], arguments["Sigma_hat"], 16, draws=arguments["draws"]
        )


def test_seed_reproducibility_and_default_rng():
    """A seed reproduces draws from default_rng with all J columns."""
    draws = np.random.default_rng(123).standard_normal((37, 2))
    maxima = np.abs(draws[:, 0] - draws[:, 1]) / math.sqrt(2)
    first = as_test_from_moments(M4, SIGMA4, 16, n_draws=37, seed=123)
    second = as_test_from_moments(M4, SIGMA4, 16, n_draws=37, seed=123)
    assert_same_results(first, second)
    assert_simulation(first, maxima, 4 / math.sqrt(3), selected=(0, 1), n=16)


def test_supplied_draws_override_seed_and_n_draws(five_draws):
    """Supplied draws determine B and make seed and requested B irrelevant."""
    first = as_test_from_moments(M4, SIGMA4, 16, draws=five_draws, seed=1, n_draws=999)
    second = as_test_from_moments(M4, SIGMA4, 16, draws=five_draws, seed=987, n_draws=13)
    assert_same_results(first, second)
    assert first.n_draws == 5


def test_single_draw_keeps_simulation_row_dimension():
    """Plan Section 3.1 keeps B=1 even when several inequalities are selected."""
    result = as_test_from_moments([0.1, 0.2], np.eye(2), 4, draws=[[-1, 2]])
    assert_simulation(result, np.array([2.0]), 0.4, selected=(0, 1), n=4)
    assert result.n_draws == 1 and result.critical_value == 2.0


# ------------------------------------------------------------------------------ data

def test_section4_graph_moments_and_result_fields(section4_data, section4_analyzer, five_draws):
    """The 16 observations give the assignment's A, p, m, covariance and result metadata."""
    moments = estimate_moments(section4_data, analyzer=section4_analyzer, **DATA_OPTIONS)
    assert_section4_moments(moments)
    assert list(moments.incidence.index) == [0, 1]
    incidence = aligned_section4_incidence(moments.incidence)
    result = as_test(section4_data, incidence=incidence, draws=five_draws, **DATA_OPTIONS)
    assert_section4_moments(result.moments)
    maxima = np.abs(five_draws[:, 0] - five_draws[:, 1]) / math.sqrt(2)
    assert_simulation(result, maxima, 4 / math.sqrt(3), selected=(0, 1), n=16)
    assert tuple(result.labels) == (0, 1)
    np.testing.assert_allclose(result.t_stats, [-4 / math.sqrt(3), 4 / math.sqrt(3)])
    assert isinstance(result.inequalities, dict)
    assert set(result.inequalities) == {0, 1}
    for label, members in enumerate(SETS):
        assert isinstance(result.inequalities[label], list)
        assert set(result.inequalities[label]) == members
    with pytest.raises(FrozenInstanceError, match="cannot assign"):
        result.n = 1
    with pytest.raises(FrozenInstanceError, match="cannot assign"):
        result.moments.n = 1


def test_unequal_group_sizes_covariance_from_three_independent_formulas(section4_incidence):
    """Section 2 scaling agrees with block multinomial, binary and influence formulas."""
    data = pd.DataFrame(
        [(0, 0)] * 3 + [(1, 0)] * 2 + [(0, 1)] * 2 + [(1, 1)] * 5,
        columns=["y", "d"],
    )
    n = len(data)
    p = np.array([3 / 5, 2 / 5, 2 / 7, 5 / 7])
    block_covariance = np.zeros((4, 4))
    for positions, count in [(slice(0, 2), 5), (slice(2, 4), 7)]:
        probabilities = p[positions]
        block_covariance[positions, positions] = (n / count) * (
            np.diag(probabilities) - np.outer(probabilities, probabilities)
        )
    expected = A4 @ block_covariance @ A4.T
    binary_variance = n * ((2 / 5) * (3 / 5) / 5 + (5 / 7) * (2 / 7) / 7)
    binary_covariance = binary_variance * np.array([[1, -1], [-1, 1]])
    loop_p, loop_m, loop_covariance, counts = influence_reference(
        data, section4_incidence, **DATA_OPTIONS
    )
    result = estimate_moments(data, incidence=section4_incidence, **DATA_OPTIONS)
    np.testing.assert_allclose(result.p_hat, p, rtol=0, atol=1e-14)
    np.testing.assert_allclose(result.p_hat, loop_p, rtol=0, atol=1e-14)
    np.testing.assert_allclose(result.m_hat, [2 / 5 - 5 / 7, 5 / 7 - 2 / 5], atol=1e-14)
    np.testing.assert_allclose(result.m_hat, loop_m, rtol=0, atol=1e-14)
    for covariance in (expected, binary_covariance, loop_covariance):
        np.testing.assert_allclose(result.Sigma_hat, covariance, rtol=0, atol=1e-14)
    assert result.group_counts == counts == {(0,): 5, (1,): 7}
    assert result.n == n


@pytest.mark.parametrize("permutation", ["vertices", "data-columns", "observations"])
def test_permutations_preserve_results(section4_data, section4_incidence, five_draws, permutation):
    """Vertex columns, named data columns and observations may be independently permuted."""
    data, incidence = section4_data, section4_incidence
    baseline = as_test(data, incidence=incidence, draws=five_draws, **DATA_OPTIONS)
    if permutation == "vertices":
        incidence = incidence.iloc[:, [3, 0, 2, 1]]
    elif permutation == "data-columns":
        data = data[["d", "y"]]
    else:
        data = data.iloc[np.random.default_rng(41).permutation(len(data))]
    result = as_test(data, incidence=incidence, draws=five_draws, **DATA_OPTIONS)
    assert_same_results(result, baseline)
    assert_section4_moments(result.moments)
    assert {label: set(v) for label, v in result.inequalities.items()} == dict(enumerate(SETS))


@pytest.mark.parametrize("simulation", ["seed", "draws"])
def test_numpy_and_dataframe_calls_agree(iv_data, iv_analyzer, simulation):
    """Section 1's NumPy and DataFrame calls agree with either a seed or supplied draws."""
    options = dict(analyzer=iv_analyzer, **IV_OPTIONS)
    if simulation == "seed":
        options.update(seed=123)
    else:
        rows = len(iv_analyzer.find_mis_excluding_single_group())
        options.update(draws=np.random.default_rng(91).standard_normal((31, rows)))
    frame_result = as_test(iv_data, **options)
    array_result = as_test(
        iv_data[["z", "y", "d"]].to_numpy(), columns=("z", "y", "d"), **options
    )
    assert_same_results(frame_result, array_result)
    pd.testing.assert_series_equal(frame_result.moments.p_hat, array_result.moments.p_hat)
    np.testing.assert_array_equal(frame_result.moments.m_hat, array_result.moments.m_hat)
    np.testing.assert_array_equal(frame_result.moments.Sigma_hat, array_result.moments.Sigma_hat)


@pytest.mark.parametrize(
    "kind, pattern",
    [("missing-names", "columns"), ("one-dimensional", "dimension"),
     ("three-dimensional", "dimension"), ("duplicate-names", "columns"),
     ("wrong-name-count", "columns"), ("frame-with-names", "columns")],
)
def test_invalid_numpy_column_contract(iv_data, iv_analyzer, kind, pattern):
    """Arrays require two dimensions and unique names; DataFrames reject columns=."""
    data = iv_data[["z", "y", "d"]].to_numpy()
    options = dict(columns=("z", "y", "d"))
    if kind == "missing-names":
        options = {}
    elif kind == "one-dimensional":
        data = data[0]
    elif kind == "three-dimensional":
        data = data[:, :, None]
    elif kind == "duplicate-names":
        options["columns"] = ("z", "y", "y")
    elif kind == "wrong-name-count":
        options["columns"] = ("z", "y")
    else:
        data = iv_data
    with pytest.raises(ValueError, match=pattern):
        estimate_moments(data, analyzer=iv_analyzer, **IV_OPTIONS, **options)


def test_iv_example_probabilities_and_ignored_id(iv_data, iv_analyzer):
    """Section 1 counts repeated IV observations and ignores the extra ID column."""
    result = as_test(iv_data, analyzer=iv_analyzer, seed=123, **IV_OPTIONS)
    without_id = as_test(iv_data.drop(columns="id"), analyzer=iv_analyzer, seed=123, **IV_OPTIONS)
    assert_same_results(result, without_id)
    assert result.moments.p_hat[(0, 0, 0)] == 2 / 4
    assert result.moments.group_counts == {(0,): 4, (1,): 4}
    assert type(result.statistic) is float
    assert type(result.critical_value) is float
    assert type(result.reject) is bool
    assert type(result.p_value) is float
    p, m, covariance, counts = influence_reference(iv_data, result.moments.incidence, **IV_OPTIONS)
    np.testing.assert_allclose(result.moments.p_hat, p, rtol=0, atol=1e-14)
    np.testing.assert_allclose(result.moments.m_hat, m, rtol=0, atol=1e-14)
    np.testing.assert_allclose(result.moments.Sigma_hat, covariance, rtol=0, atol=1e-14)
    assert result.moments.group_counts == counts


def test_saved_incidence_matches_analyzer(section4_data, section4_analyzer, five_draws, tmp_path):
    """The returned incidence table works despite different vertex-column order."""
    saved = section4_analyzer.save_vertex_mis_incidence(filename=tmp_path / "incidence.csv")
    estimated = estimate_moments(section4_data, analyzer=section4_analyzer, **DATA_OPTIONS)
    assert list(saved.columns) != list(estimated.incidence.columns)
    graph_sets = row_vertex_sets(estimated.incidence)
    saved_sets = row_vertex_sets(saved)
    aligned = saved.iloc[[saved_sets.index(members) for members in graph_sets]].copy()
    aligned.index = estimated.incidence.index
    from_graph = as_test(section4_data, analyzer=section4_analyzer, draws=five_draws, **DATA_OPTIONS)
    from_table = as_test(section4_data, incidence=aligned, draws=five_draws, **DATA_OPTIONS)
    assert_same_results(from_graph, from_table)
    assert_section4_moments(from_table.moments)
    assert_section4_moments(from_graph.moments)
    assert {k: set(v) for k, v in from_table.inequalities.items()} == {
        k: set(v) for k, v in from_graph.inequalities.items()
    }


@pytest.mark.parametrize("both", [False, True], ids=["neither", "both"])
def test_exactly_one_graph_source(section4_data, section4_analyzer, section4_incidence, both):
    """Exactly one of analyzer and incidence is required."""
    options = dict(analyzer=section4_analyzer, incidence=section4_incidence) if both else {}
    with pytest.raises(ValueError, match="exactly one|analyzer.*incidence"):
        as_test(section4_data, **DATA_OPTIONS, **options)


def test_csv_string_vertex_labels_are_rejected(section4_data, section4_analyzer, tmp_path):
    """CSV round trips produce string vertex labels, which must not be silently parsed."""
    filename = tmp_path / "incidence.csv"
    section4_analyzer.save_vertex_mis_incidence(filename=filename)
    string_table = pd.read_csv(filename)
    assert all(isinstance(column, str) for column in string_table.columns)
    with pytest.raises(ValueError, match="tuple|CSV|string"):
        estimate_moments(section4_data, incidence=string_table, **DATA_OPTIONS)


@pytest.mark.parametrize("entry", [-1, 0.5, 2, np.nan])
def test_incidence_entries_must_be_binary(section4_data, section4_incidence, entry):
    """An incidence row may contain only 0 and 1."""
    incidence = section4_incidence.astype(float)
    incidence.iloc[0, 0] = entry
    with pytest.raises(ValueError, match="0.*1"):
        estimate_moments(section4_data, incidence=incidence, **DATA_OPTIONS)


@pytest.mark.parametrize("kind", ["duplicate-vertices", "duplicate-row-ids", "wrong-vertex-arity"])
def test_incidence_labels_are_validated(section4_data, section4_incidence, kind):
    """Plan Section 3.2 requires unique vertex tuples and row IDs with correct arity."""
    incidence = section4_incidence.copy()
    if kind == "duplicate-vertices":
        incidence.columns = pd.Index([VERTICES[0], VERTICES[0], *VERTICES[2:]], tupleize_cols=False)
        # Not just "vertex": dropping (1, 0) also makes observations fall outside the
        # support, and that later error mentions vertices too.
        pattern = "two columns for the same vertex"
    elif kind == "duplicate-row-ids":
        incidence.index = ["same", "same"]
        pattern = "row IDs.*unique"
    else:
        incidence.columns = pd.Index([(0,), *VERTICES[1:]], tupleize_cols=False)
        pattern = "tuple|component"
    with pytest.raises(ValueError, match=pattern):
        estimate_moments(section4_data, incidence=incidence, **DATA_OPTIONS)


@pytest.mark.parametrize("dtype", [complex, object])
def test_complex_incidence_entries_are_refused(section4_data, section4_incidence, dtype):
    """An entry whose real part is 0 or 1 but which is not real is not a valid entry."""
    incidence = section4_incidence.astype(dtype)
    incidence.iloc[0, 0] = np.complex128(2j)
    with pytest.raises(ValueError, match="0.*1"):
        estimate_moments(section4_data, incidence=incidence, **DATA_OPTIONS)


def test_nan_row_id_still_finds_its_inequality(section4_data, section4_incidence, five_draws):
    """Every selected ID is a key of ``inequalities``, also nan (unequal to its copies)."""
    incidence = section4_incidence.copy()
    incidence.index = [float("nan"), 1.0]
    result = as_test(section4_data, incidence=incidence, draws=five_draws, **DATA_OPTIONS)
    assert len(result.selected) == 2
    assert [set(result.inequalities[label]) for label in result.selected] == SETS


def test_incidence_row_labels_and_unused_support_are_preserved(section4_data, section4_incidence, five_draws):
    """Caller-supplied rows are used verbatim, with custom IDs and zero support columns."""
    incidence = section4_incidence.iloc[[1, 1]].copy()
    incidence.index = ["custom-a", "custom-b"]
    result = as_test(section4_data, incidence=incidence, draws=five_draws, **DATA_OPTIONS)
    pd.testing.assert_frame_equal(result.moments.incidence, incidence)
    assert tuple(result.labels) == tuple(result.selected) == ("custom-a", "custom-b")
    np.testing.assert_allclose(result.moments.p_hat, P4)
    np.testing.assert_allclose(result.moments.m_hat, [0.5, 0.5])
    np.testing.assert_allclose(result.moments.Sigma_hat, np.full((2, 2), 0.75))
    assert set(result.inequalities["custom-a"]) == set(result.inequalities["custom-b"]) == SETS[1]


def test_empty_cell_in_nonempty_group_is_kept(section4_analyzer):
    """Section 2 keeps an unobserved cell at probability zero without dropping its column."""
    data = pd.DataFrame([(0, 0)] * 3 + [(0, 1), (1, 1)], columns=["y", "d"])
    moments = estimate_moments(data, analyzer=section4_analyzer, **DATA_OPTIONS)
    assert set(moments.p_hat.index) == set(VERTICES)
    assert moments.p_hat[(1, 0)] == 0.0
    expected_p = {(0, 0): 1, (1, 0): 0, (0, 1): 0.5, (1, 1): 0.5}
    assert moments.p_hat.to_dict() == expected_p
    order = section4_row_order(moments.incidence)
    np.testing.assert_allclose(moments.m_hat[order], [-0.5, 0.5])
    np.testing.assert_allclose(
        moments.Sigma_hat[np.ix_(order, order)], (5 / 8) * np.array([[1, -1], [-1, 1]])
    )


def test_group_without_observations_is_named(section4_data, section4_analyzer):
    """A graph group with n_z=0 raises and names the missing assignment value."""
    data = section4_data[section4_data.d == 0]
    with pytest.raises(ValueError, match=r"\(1,\)"):
        estimate_moments(data, analyzer=section4_analyzer, **DATA_OPTIONS)


@pytest.mark.parametrize("column", ["y", "d"])
def test_missing_required_value_names_row(section4_data, section4_analyzer, column):
    """Missing response or assignment values raise with the observation's row label."""
    data = section4_data.astype(float)
    data.index = [f"participant-{i}" for i in range(len(data))]
    data.loc["participant-3", column] = np.nan
    with pytest.raises(ValueError, match="participant-3"):
        as_test(data, analyzer=section4_analyzer, **DATA_OPTIONS)


@pytest.mark.parametrize("string_coded", [False, True], ids=["unknown-number", "string-codes"])
def test_observation_outside_support_names_values(section4_data, section4_analyzer, string_coded):
    """Unsupported values, including numeric-looking strings, are reported without coercion."""
    data = section4_data.copy()
    if string_coded:
        data["y"] = data.y.astype(str)
        offender = "('0', 0)"
    else:
        data.loc[0, "y"] = 17
        offender = "(17, 0)"
    with pytest.raises(ValueError, match="outside.*support") as error:
        estimate_moments(data, analyzer=section4_analyzer, **DATA_OPTIONS)
    assert offender in str(error.value)


@pytest.mark.parametrize("dtype", [float, np.int64], ids=["floats", "numpy-int64"])
def test_numeric_vertex_codes_match_integer_support(section4_data, section4_analyzer, dtype):
    """Python numeric equality permits float and NumPy integer codes for integer vertices."""
    data = section4_data.astype(dtype)
    moments = estimate_moments(data, analyzer=section4_analyzer, **DATA_OPTIONS)
    assert_section4_moments(moments)


def test_rounding_zero_variance_names_only_the_offending_row():
    """Decision 3 detects exact zero variance from occupied cells despite a positive residual."""
    vertices = [(response, group) for group in (0, 1) for response in (0, 1, 2)]
    zero_set = {(0, 0), (1, 0), (2, 0), (1, 1)}
    positive_set = {(0, 0), (0, 1)}
    table = pd.DataFrame(
        [[int(v in members) for v in vertices] for members in (zero_set, positive_set)],
        columns=pd.Index(vertices, tupleize_cols=False), index=["rounding-zero", "positive-row"],
    )
    data = pd.DataFrame([(i % 3, 0) for i in range(7)] + [(0, 1)] * 5, columns=["y", "d"])
    _, _, naive_covariance, _ = influence_reference(data, table, **DATA_OPTIONS)
    assert 0 < naive_covariance[0, 0] < 1e-28
    assert naive_covariance[1, 1] > 0.1
    with pytest.raises(ValueError, match="rounding-zero") as error:
        estimate_moments(data, incidence=table, **DATA_OPTIONS)
    assert "positive-row" not in str(error.value)
    assert "zero estimated variance" in str(error.value)
    positive = estimate_moments(data, incidence=table.iloc[[1]], **DATA_OPTIONS)
    np.testing.assert_allclose(positive.Sigma_hat, naive_covariance[1:, 1:], rtol=0, atol=1e-14)


@pytest.mark.parametrize("source", ["graph", "incidence"])
def test_no_inequalities_raises(section4_data, section4_incidence, source):
    """Decision 4 rejects both a graph with only single-group MISs and a zero-row table."""
    if source == "graph":
        graph = nx.Graph()
        graph.add_nodes_from(VERTICES)
        graph.add_edges_from(((y, 0), (other_y, 1)) for y in (0, 1) for other_y in (0, 1))
        options = dict(analyzer=GraphAnalyzer(graph, lambda node: node[1]))
    else:
        options = dict(incidence=section4_incidence.iloc[:0])
    with pytest.raises(ValueError, match="no inequalities to test"):
        as_test(section4_data, **DATA_OPTIONS, **options)


def test_iv_group_columns_must_match_analyzer(iv_data, iv_analyzer):
    """Decision 6 forbids conditioning on treatment when the IV graph groups by z."""
    with pytest.raises(ValueError, match="group_cols|group_fn"):
        estimate_moments(iv_data, analyzer=iv_analyzer, node_cols=("y", "d", "z"), group_cols=("d",))


def test_partial_monotonicity_tuple_instrument():
    """Decision 10 accepts a tuple-valued z column and nested tuple group keys."""
    model = PartialMonotonicityModel((0, 1), (0, 1), ((0, 1), (0, 1)))
    analyzer = GraphAnalyzer(model.build_graph(), model.group_fn)
    data = pd.DataFrame(list(model.nodes), columns=["y", "d", "z"])
    assert all(isinstance(value, tuple) for value in data.z)
    result = as_test(data, analyzer=analyzer, seed=321, n_draws=31, **IV_OPTIONS)
    assert isinstance(result, ASTestResult)
    assert result.n == 16 and result.n_draws == 31
    assert result.moments.group_counts == {(z,): 4 for z in model.z_support}
    assert result.moments.p_hat.to_dict() == {node: 0.25 for node in model.nodes}
    p, m, covariance, counts = influence_reference(data, result.moments.incidence, **IV_OPTIONS)
    np.testing.assert_allclose(result.moments.p_hat, p, rtol=0, atol=1e-14)
    np.testing.assert_allclose(result.moments.m_hat, m, rtol=0, atol=1e-14)
    np.testing.assert_allclose(result.moments.Sigma_hat, covariance, rtol=0, atol=1e-14)
    assert result.moments.group_counts == counts


@pytest.mark.parametrize(
    "representation",
    ["categorical", "nullable-integer", "object-array", "multiindex-rows",
     "duplicated-row-labels"],
)
def test_data_representations_give_the_same_moments(
    section4_data, section4_analyzer, representation
):
    """Column dtypes and the row index do not change how observations match vertices."""
    data, options = section4_data, dict(DATA_OPTIONS)
    if representation == "categorical":
        data = data.astype("category")
    elif representation == "nullable-integer":
        data = data.astype("Int64")
    elif representation == "object-array":
        data = data.to_numpy(dtype=object)
        options["columns"] = ("y", "d")
    elif representation == "multiindex-rows":
        data = data.set_index(pd.MultiIndex.from_product([range(4), range(4)]))
    else:
        data = data.set_index(pd.Index([0] * len(data)))
    assert_section4_moments(estimate_moments(data, analyzer=section4_analyzer, **options))


def test_missing_nullable_integer_value_raises(section4_data, section4_analyzer):
    """``pd.NA`` in a nullable column is a missing value, not a code outside the support."""
    data = section4_data.astype("Int64")
    data.loc[2, "y"] = pd.NA
    with pytest.raises(ValueError, match="missing value"):
        estimate_moments(data, analyzer=section4_analyzer, **DATA_OPTIONS)


def test_string_coded_vertices_and_observations(section4_data):
    """Vertices and observations may share any hashable coding, for example strings."""
    outcome, arm = {0: "low", 1: "high"}, {0: "control", 1: "treated"}
    graph = nx.Graph()
    graph.add_nodes_from((y, d) for d in arm.values() for y in outcome.values())
    graph.add_edges_from(((y, "control"), (y, "treated")) for y in outcome.values())
    analyzer = GraphAnalyzer(graph, lambda node: node[1])
    data = pd.DataFrame({"y": section4_data.y.map(outcome), "d": section4_data.d.map(arm)})
    moments = estimate_moments(data, analyzer=analyzer, **DATA_OPTIONS)
    assert moments.p_hat.to_dict() == {
        ("low", "control"): 0.75, ("high", "control"): 0.25,
        ("low", "treated"): 0.25, ("high", "treated"): 0.75,
    }
    assert moments.group_counts == {("control",): 8, ("treated",): 8}
    moment_of = dict(zip(row_vertex_sets(moments.incidence), moments.m_hat))
    assert moment_of == {
        frozenset([("high", "control"), ("low", "treated")]): -0.5,
        frozenset([("low", "control"), ("high", "treated")]): 0.5,
    }


def test_empty_dataset_raises(section4_data, section4_incidence):
    """Plan Section 3.2 rejects data with no observations."""
    with pytest.raises(ValueError, match="no observations|empty"):
        estimate_moments(section4_data.iloc[:0], incidence=section4_incidence, **DATA_OPTIONS)


# --------------------------------------------------------------------------------- R

@pytest.mark.parametrize("case", ["section4", "section5"])
def test_r_synthetic_cases(case, section4_analyzer, five_draws, shared_draws, r_reference):
    """Assignment Sections 4–5 agree with both the printed table and saved R outputs."""
    data = pd.read_csv(EXAMPLES / "synthetic_data.csv")
    moments = estimate_moments(data, analyzer=section4_analyzer, **DATA_OPTIONS)
    assert_section4_moments(moments)
    incidence = aligned_section4_incidence(moments.incidence)
    draws = five_draws if case == "section4" else shared_draws
    result = as_test(data, incidence=incidence, draws=draws, **DATA_OPTIONS)
    assert_section4_moments(result.moments)
    critical, exceedances, p_value, reject = (
        (2.687006, 1, 0.2, False) if case == "section4" else (1.951316, 206, 0.0206, True)
    )
    assert result.statistic == pytest.approx(2.309401, rel=0, abs=5e-7)
    assert result.critical_value == pytest.approx(critical, rel=0, abs=5e-7)
    assert result.exceedances == exceedances
    assert result.p_value == p_value
    assert result.reject is reject
    assert tuple(result.selected) == (0, 1)
    assert_r_result(result, r_reference.loc[case])
    maxima = np.abs(draws[:, 0] - draws[:, 1]) / math.sqrt(2)
    assert_simulation(result, maxima, 4 / math.sqrt(3), selected=(0, 1), n=16)
    if case == "section5":
        swapped = as_test(data, incidence=incidence, draws=draws[:, [1, 0]], **DATA_OPTIONS)
        assert swapped.exceedances == result.exceedances == 206
        assert_same_results(result, swapped)


def test_r_three_inequalities_detects_draw_column_mixups(shared_draws, r_reference):
    """The adopted second R case has unequal correlations and only rows 0 and 2 selected."""
    moments = np.array([0.15, -0.9, 0.02])
    covariance = np.array([[1.0, 0.5, -0.2], [0.5, 2.0, 0.3], [-0.2, 0.3, 0.5]])
    draws = np.column_stack([shared_draws[:, 0], shared_draws[:, 1], shared_draws[::-1, 0]])
    result = as_test_from_moments(moments, covariance, 100, draws=draws)
    assert_r_result(result, r_reference.loc["three_inequalities"])
    assert tuple(result.selected) == (0, 2)
    np.testing.assert_allclose(result.t_stats, 10 * moments / np.sqrt(np.diag(covariance)))
    swapped = as_test_from_moments(moments, covariance, 100, draws=draws[:, [1, 0, 2]])
    assert not np.isclose(swapped.critical_value, result.critical_value, rtol=0, atol=1e-12)


def test_r_scalar_branch_differs_by_standard_deviation(shared_draws, r_reference):
    """J=1 stays studentized in Python; R multiplies its critical value by s=2."""
    draws = shared_draws[:, [0]]
    result = as_test_from_moments([0.2], [[4.0]], 100, draws=draws)
    rescaled = as_test_from_moments([0.1], [[1.0]], 100, draws=draws)
    row = r_reference.loc["scalar_branch"]
    assert result.statistic == rescaled.statistic == float(row.statistic) == 1.0
    assert_simulation(result, draws[:, 0], 1.0, selected=(0,), n=100)
    assert_same_results(result, rescaled)
    assert float(row.critical_value) == pytest.approx(2 * result.critical_value, rel=0, abs=1e-12)
