"""Andrews-Soares test of the inequalities implied by a potential response graph.

Each maximal independent set (MIS) of the graph that spans more than one assignment
group gives one inequality: the conditional probabilities of its vertices sum to at most
one (Kaido and Ponomarev, 2025). With the incidence table A (one row per inequality, one
column per vertex, entries 0 or 1) and the vector p of conditional probabilities, the
null hypothesis is

    A p - 1 <= 0    (jointly, in every row).

This module tests it with the generalized moment selection procedure of Andrews and
Soares (2010, Econometrica 78, 119-157), following the numerical specification of the R
function ``AS_test`` in ``app_spillover_covariance.R``.

Three functions
---------------
``estimate_moments``      data + graph -> p_hat, m_hat = A p_hat - 1, and Sigma_hat, the
                          estimated covariance of sqrt(n) * m_hat, for an i.i.d.
                          cross-section (one row of the data per observation).
``as_test_from_moments``  m_hat, Sigma_hat, n -> test statistic, simulated critical
                          value, decision and p-value. It does not look at data, so it
                          also serves covariances estimated for other sampling designs.
``as_test``               the two steps in a row; this is the function most users call.

Data and vertices
-----------------
A vertex is a tuple such as ``(y, d, z)``. ``node_cols`` names, in vertex order, the
data columns that hold its components, and ``group_cols`` names the components that
define the assignment group, so that the probability attached to a vertex is the share
of the vertex among the observations of its group. An observation is matched to a vertex
by ordinary Python equality of the two tuples: ``0``, ``0.0`` and ``numpy.int64(0)`` are
the same code (and so is ``False``), while the string ``"0"`` is a different one.

The test
--------
With s_j = sqrt(Sigma_hat[j, j]) and t_j = sqrt(n) * m_hat[j] / s_j:

* statistic        T = max(0, max_j t_j);
* selection        the rows with t_j > -log(n) (strict);
* simulation       B rows of J independent standard normal draws are multiplied by the
                   symmetric positive semidefinite square root of the J x J correlation
                   matrix, and the maximum over the selected columns is taken in each
                   row, without a positive part;
* critical value   the 1 - alpha quantile of the B maxima (linear interpolation, R's
                   type 7);
* decision         reject when T > critical value (strict);
* p-value          K / B, where K counts the maxima that are >= T.

The decision and the p-value come from the same maxima but are different rules, and
they can disagree: with q = ceil(B * (1 - alpha)), p <= alpha holds exactly when T
exceeds the q-th smallest maximum, while the critical value is interpolated between two
neighbouring maxima. When alpha * B is an integer (the defaults B = 10,000 and alpha =
0.05), a rejection implies p <= alpha, but not conversely. Because the maxima have no
positive part, the critical value can be negative (alpha above one half, or very few
draws), and then a statistic of zero is rejected; this is the behaviour of ``AS_test``.

Differences from ``AS_test``: one inequality (J = 1) goes through the same steps as any
other number, whereas the R function has a separate scalar branch that multiplies the
draws by s_1, skips the selection and floors the variance at 1e-12; and with a single
draw the simulated values keep their B x (number of selected rows) shape.
"""

import dataclasses
import math
import numbers

import numpy as np
import pandas as pd

__all__ = [
    "ASTestResult",
    "MomentEstimates",
    "as_test",
    "as_test_from_moments",
    "estimate_moments",
]

# How many offending rows, values or vertices an error message lists.
_MAX_LISTED = 5


@dataclasses.dataclass(frozen=True, eq=False)
class MomentEstimates:
    """Output of ``estimate_moments``.

    incidence     The incidence table A as used: a DataFrame with one row per inequality
                  (the index holds the row IDs) and one column per vertex (the labels
                  are the vertex tuples).
    p_hat         Series of the estimated conditional probabilities, indexed by vertex
                  in the column order of ``incidence``; read one with ``p_hat[vertex]``.
    m_hat         ``A @ p_hat - 1``, one entry per row of ``incidence``.
    Sigma_hat     Estimated covariance matrix of ``sqrt(n) * m_hat``.
    n             Number of observations.
    group_counts  Dict from the group key (the tuple of ``group_cols`` values, also when
                  there is a single group column) to the number of observations.
    """

    incidence: pd.DataFrame
    p_hat: pd.Series
    m_hat: np.ndarray
    Sigma_hat: np.ndarray
    n: int
    group_counts: dict


@dataclasses.dataclass(frozen=True, eq=False)
class ASTestResult:
    """Output of ``as_test`` and ``as_test_from_moments``.

    statistic       T = max(0, max_j t_j).
    critical_value  Simulated 1 - alpha quantile; ``None`` when no row is selected.
    reject          ``statistic > critical_value``; ``False`` when no row is selected.
    p_value         K / B; 1.0 when no row is selected.
    selected        IDs of the rows with t_j > -log(n), in row order.
    n               Number of observations.
    n_draws         B, the number of simulation draws (supplied or requested).
    exceedances     K, the number of simulated maxima >= statistic; ``None`` when no row
                    is selected.
    alpha           Level of the test.
    labels          IDs of all rows, in row order.
    t_stats         The studentized moments t_j, in row order.
    inequalities    ``as_test`` only: dict from row ID to the list of its vertices.
    moments         ``as_test`` only: the ``MomentEstimates`` the test used.
    """

    statistic: float
    critical_value: float | None
    reject: bool
    p_value: float
    selected: tuple
    n: int
    n_draws: int
    exceedances: int | None
    alpha: float
    labels: tuple
    t_stats: np.ndarray
    inequalities: dict | None = None
    moments: MomentEstimates | None = None


# ----------------------------------------------------------------------------- helpers
def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(
            f"{name} must be a positive integer, got {value!r} of type "
            f"{type(value).__name__}"
        )
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def _float_array(value, name):
    """``value`` as a float array; complex numbers, strings and dates are refused."""
    try:
        array = np.asarray(value)
        if array.dtype.kind == "O":
            # An object array is converted element by element, and NumPy would drop the
            # imaginary part of a complex element with no more than a warning.
            if not all(isinstance(item, numbers.Real) for item in array.flat):
                raise TypeError
        elif array.dtype.kind not in "biuf":
            raise TypeError
        return np.asarray(array, dtype=float)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be an array of real numbers") from None


def _listed(items):
    """The first few of ``items`` as text, with a count of the rest."""
    items = list(items)
    text = ", ".join(repr(item) for item in items[:_MAX_LISTED])
    if len(items) > _MAX_LISTED:
        text += f", ... ({len(items) - _MAX_LISTED} more)"
    return text


# --------------------------------------------------------------------------- inference
def as_test_from_moments(
    m_hat, Sigma_hat, n, *, alpha=0.05, n_draws=10_000, seed=None, draws=None, labels=None
):
    """Andrews-Soares test of ``m <= 0`` from estimated moments.

    Parameters
    ----------
    m_hat : array of J numbers
        Estimated moments; the null hypothesis is that every population moment is <= 0.
    Sigma_hat : J x J array
        Estimated covariance matrix of ``sqrt(n) * m_hat``. It may be singular, but
        every diagonal entry must be positive.
    n : int
        Number of observations.
    alpha : float
        Level of the test, strictly between 0 and 1.
    n_draws : int
        Number B of simulation draws; used only when ``draws`` is not given.
    seed : int or None
        Seed of ``numpy.random.default_rng`` for the draws; used only when ``draws`` is
        not given. It reproduces results in Python only (R's ``rnorm`` produces other
        numbers from the same seed).
    draws : B x J array, optional
        Draws to use in place of generated ones, for replication. Column k belongs to
        row k of the moments. They are meant to be independent standard normal draws,
        but only their shape and finiteness are checked. B is their number of rows.
    labels : sequence of J distinct hashable IDs, optional
        Row IDs reported in ``selected``; ``0, ..., J - 1`` by default.

    Returns
    -------
    ASTestResult
        When no row is selected: ``statistic=0.0``, ``critical_value=None``,
        ``reject=False``, ``p_value=1.0``, ``exceedances=None``, and no draws are
        generated.

    Raises
    ------
    ValueError
        No moments at all ("no inequalities to test"); a variance that is zero, negative
        or not finite (the rows are named); a covariance matrix that is not symmetric or
        whose correlation matrix has a materially negative eigenvalue (below
        ``-1e-10 * max(1, largest absolute eigenvalue)``, the tolerance of ``AS_test``;
        smaller negative eigenvalues are set to zero); and arguments of the wrong shape
        or range. The covariance matrix is checked before the selection, so an invalid
        one raises even when no row would be selected.
    """
    m = _float_array(m_hat, "m_hat")
    if m.ndim == 0:
        m = m.reshape(1)
    if m.ndim != 1:
        raise ValueError(f"m_hat must be one-dimensional, got shape {m.shape}")
    n_rows = m.size
    if n_rows == 0:
        raise ValueError("no inequalities to test: m_hat is empty")

    Sigma = _float_array(Sigma_hat, "Sigma_hat")
    if Sigma.ndim == 0:
        Sigma = Sigma.reshape(1, 1)
    if Sigma.shape != (n_rows, n_rows):
        raise ValueError(
            f"Sigma_hat must have shape ({n_rows}, {n_rows}) to match the {n_rows} "
            f"entries of m_hat, got {Sigma.shape}"
        )

    if labels is None:
        labels = tuple(range(n_rows))
    else:
        labels = tuple(labels)
        if len(labels) != n_rows:
            raise ValueError(
                f"labels has {len(labels)} entries for {n_rows} inequalities"
            )
        if len(set(labels)) != n_rows:
            raise ValueError("labels must be distinct")

    n = _positive_int(n, "n")
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real):
        raise TypeError(f"alpha must be a number strictly between 0 and 1, got {alpha!r}")
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")

    if draws is None:
        n_draws = _positive_int(n_draws, "n_draws")
    else:
        draws = _float_array(draws, "draws")
        if draws.ndim != 2 or draws.shape[0] < 1 or draws.shape[1] != n_rows:
            raise ValueError(
                f"draws must have one row per simulation draw and one column per "
                f"inequality ({n_rows} here), got shape {draws.shape}"
            )
        if not np.isfinite(draws).all():
            raise ValueError("draws contains nan or infinite values")
        n_draws = draws.shape[0]

    if not np.isfinite(m).all():
        raise ValueError("m_hat contains nan or infinite values")
    variances = np.diag(Sigma)
    invalid = ~np.isfinite(variances) | (variances <= 0)
    if invalid.any():
        rows = [labels[j] for j in np.flatnonzero(invalid)]
        raise ValueError(
            f"zero, negative or non-finite estimated variance for inequality "
            f"{_listed(rows)}: the moment cannot be studentized"
        )
    if not np.isfinite(Sigma).all():
        raise ValueError("Sigma_hat contains nan or infinite values")

    # The arithmetic below keeps the order of operations of AS_test: D_inv %*% m_bar and
    # D_inv %*% Sigma %*% D_inv with D_inv = diag(1 / sqrt(variances)).
    with np.errstate(over="ignore", invalid="ignore"):  # checked right below
        inverse_sd = 1.0 / np.sqrt(variances)
        t_stats = math.sqrt(n) * (inverse_sd * m)
        Omega = (inverse_sd[:, None] * Sigma) * inverse_sd[None, :]
    if not (np.isfinite(t_stats).all() and np.isfinite(Omega).all()):
        raise ValueError(
            "the studentized moments or the correlations are not finite: the entries of "
            "m_hat and Sigma_hat differ too much in scale"
        )
    # Symmetry is judged on the correlations, which have no scale, so that one large
    # variance cannot hide an asymmetric pair of small covariances.
    if np.abs(Omega - Omega.T).max() > 1e-10:
        raise ValueError("Sigma_hat is not symmetric")
    # (Omega + t(Omega)) / 2 of AS_test, halved before adding: the same numbers, without
    # an overflow when an entry is near the largest float.
    Omega = Omega / 2.0 + Omega.T / 2.0
    statistic = max(float(t_stats.max()), 0.0)

    eigenvalues, eigenvectors = np.linalg.eigh(Omega)
    tolerance = 1e-10 * max(1.0, float(np.abs(eigenvalues).max()))
    if not np.isfinite(eigenvalues).all() or eigenvalues.min() < -tolerance:
        raise ValueError(
            f"Sigma_hat is not positive semidefinite: its correlation matrix has the "
            f"eigenvalue {float(eigenvalues.min()):.3g}"
        )
    # The symmetric root is unique, so it does not depend on the eigenvectors that the
    # solver happens to return, also when Omega is singular.
    root = (eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))) @ eigenvectors.T

    selected = t_stats > -math.log(n)
    common = dict(
        selected=tuple(labels[j] for j in np.flatnonzero(selected)),
        n=n,
        n_draws=n_draws,
        alpha=alpha,
        labels=labels,
        t_stats=t_stats,
    )
    if not selected.any():
        return ASTestResult(
            statistic=0.0,
            critical_value=None,
            reject=False,
            p_value=1.0,
            exceedances=None,
            **common,
        )

    if draws is None:
        draws = np.random.default_rng(seed).standard_normal((n_draws, n_rows))
    # Root of the full matrix first, then the selected columns, as in AS_test: the root
    # of the selected sub-matrix would give other numbers for the same draws.
    maxima = (draws @ root)[:, selected].max(axis=1)
    critical_value = float(np.quantile(maxima, 1 - alpha, method="linear"))
    exceedances = int(np.count_nonzero(maxima >= statistic))
    return ASTestResult(
        statistic=statistic,
        critical_value=critical_value,
        reject=bool(statistic > critical_value),
        p_value=exceedances / n_draws,
        exceedances=exceedances,
        **common,
    )


# ----------------------------------------------------------------------------- moments
def _as_frame(data, columns):
    """The data as a DataFrame; a NumPy array is converted once, with ``columns``."""
    if isinstance(data, pd.DataFrame):
        if columns is not None:
            raise ValueError(
                "columns= names the columns of a NumPy array; a DataFrame already has "
                "column names, so leave it out"
            )
        frame = data
    elif isinstance(data, np.ndarray):
        if data.ndim != 2:
            raise ValueError(
                f"a NumPy array must be two-dimensional, with observations in rows and "
                f"variables in columns; got {data.ndim} dimension(s)"
            )
        if columns is None:
            raise ValueError(
                "data is a NumPy array, so its columns have no names: pass columns=(...) "
                "with one name per column, in the array's left-to-right order"
            )
        if isinstance(columns, str):
            raise TypeError("columns must be a sequence of names, not a single string")
        columns = list(columns)
        if len(columns) != data.shape[1]:
            raise ValueError(
                f"columns has {len(columns)} name(s) for an array with {data.shape[1]} "
                f"column(s); give one name per column, in left-to-right order"
            )
        if len(set(columns)) != len(columns):
            raise ValueError(f"columns must be distinct names, got {columns!r}")
        frame = pd.DataFrame(data, columns=pd.Index(columns, tupleize_cols=False))
    else:
        raise TypeError(
            f"data must be a pandas DataFrame or a two-dimensional NumPy array, got "
            f"{type(data).__name__}"
        )
    if len(frame) == 0:
        raise ValueError("data has no observations")
    return frame


def _incidence_table(analyzer, incidence):
    """The incidence table as an integer DataFrame with flat tuple column labels."""
    if (analyzer is None) == (incidence is None):
        raise ValueError("pass exactly one of analyzer= and incidence=")

    if analyzer is not None:
        vertices = list(analyzer.G.nodes)
        sets = [set(members) for members in analyzer.find_mis_excluding_single_group()]
        if not sets:
            raise ValueError(
                "no inequalities to test: the graph has no maximal independent set "
                "that spans more than one group"
            )
        values = np.array(
            [[int(vertex in members) for vertex in vertices] for members in sets],
            dtype=int,
        )
        index = pd.RangeIndex(len(sets))
    else:
        if not isinstance(incidence, pd.DataFrame):
            raise TypeError(
                "incidence must be a pandas DataFrame whose column labels are the "
                "vertex tuples, for example the return value of "
                "GraphAnalyzer.save_vertex_mis_incidence(); an array has no labels"
            )
        vertices = list(incidence.columns)
        if incidence.shape[0] == 0:
            raise ValueError("no inequalities to test: the incidence table has no rows")
        if not incidence.index.is_unique:
            raise ValueError("the index of incidence (the row IDs) must be unique")
        try:
            numeric = _float_array(incidence.to_numpy(), "incidence")
        except TypeError:
            raise ValueError("incidence entries must be 0 or 1") from None
        if not np.isin(numeric, (0.0, 1.0)).all():
            raise ValueError("incidence entries must be 0 or 1")
        values = numeric.astype(int)
        index = incidence.index

    if not vertices:
        raise ValueError("the incidence table has no vertex columns")
    # pandas would turn a list of tuples into a MultiIndex; the labels stay flat tuples.
    columns = pd.Index(vertices, tupleize_cols=False)
    return pd.DataFrame(values, index=index, columns=columns)


def _check_names(frame, vertices, node_cols, group_cols):
    """Validate the column names and the vertex labels; return the names as tuples."""
    for name, value in (("node_cols", node_cols), ("group_cols", group_cols)):
        if isinstance(value, str):
            raise TypeError(
                f"{name} must be a sequence of column names such as ('y', 'd', 'z'), "
                f"not the single string {value!r}"
            )
    node_cols, group_cols = tuple(node_cols), tuple(group_cols)
    if not node_cols:
        raise ValueError("node_cols must name at least one column")
    if not group_cols:
        raise ValueError("group_cols must name at least one column")
    for name, value in (("node_cols", node_cols), ("group_cols", group_cols)):
        if len(set(value)) != len(value):
            raise ValueError(f"{name} must not repeat a column name, got {value!r}")
    outside = [name for name in group_cols if name not in node_cols]
    if outside:
        raise ValueError(
            f"group_cols must be a subset of node_cols; {_listed(outside)} is not in "
            f"node_cols={node_cols!r}"
        )

    available = list(frame.columns)
    for name in node_cols:
        count = available.count(name)
        if count == 0:
            raise ValueError(
                f"column {name!r} of node_cols is not in the data; the data has the "
                f"columns {available!r}"
            )
        if count > 1:
            raise ValueError(f"the data has {count} columns named {name!r}")

    for vertex in vertices:
        if isinstance(vertex, tuple) and len(vertex) == len(node_cols):
            continue
        hint = ""
        if isinstance(vertex, str):
            hint = (
                " A string label usually means that the table was read back from a "
                "CSV file; pass the DataFrame itself, or turn the labels back into "
                "tuples (for example with ast.literal_eval)."
            )
        raise ValueError(
            f"every vertex must be a tuple with one component per entry of "
            f"node_cols={node_cols!r}, got the column label {vertex!r}.{hint}"
        )
    if len(set(vertices)) != len(vertices):
        raise ValueError("the incidence table has two columns for the same vertex")
    return node_cols, group_cols


def _check_groups(analyzer, vertices, keys, group_cols):
    """``group_cols`` must split the vertices exactly as ``analyzer.group_fn`` does."""
    first_by_key, first_by_label = {}, {}
    for vertex, key in zip(vertices, keys):
        label = analyzer.group_fn(vertex)
        by_key = first_by_key.setdefault(key, (label, vertex))
        by_label = first_by_label.setdefault(label, (key, vertex))
        if by_key[0] != label:
            other = by_key[1]
            relation = "the same group_cols values but different group_fn labels"
        elif by_label[0] != key:
            other = by_label[1]
            relation = "different group_cols values but the same group_fn label"
        else:
            continue
        raise ValueError(
            f"group_cols={group_cols!r} does not split the vertices the way "
            f"analyzer.group_fn does: the vertices {other!r} and {vertex!r} have "
            f"{relation}. The inequalities were derived for the groups of group_fn, so "
            f"the probabilities must condition on the same groups."
        )


def estimate_moments(
    data, *, analyzer=None, incidence=None, node_cols, group_cols, columns=None
):
    """Estimate the moments ``A p - 1`` and their covariance from i.i.d. observations.

    Parameters
    ----------
    data : DataFrame or two-dimensional NumPy array
        One row per observation. A DataFrame may have further columns, which are
        ignored. An array needs ``columns``.
    analyzer : GraphAnalyzer, optional
        The incidence table is built from it: one column per vertex of ``analyzer.G``
        and one row per set returned by ``analyzer.find_mis_excluding_single_group()``,
        in that order, with the row IDs 0, 1, .... networkx does not promise the order
        of the sets; use ``incidence`` to fix it.
    incidence : DataFrame, optional
        A ready incidence table, in place of ``analyzer``: entries 0 or 1, column labels
        the vertex tuples (all vertices of the support, also those in no inequality),
        index the row IDs. The return value of ``save_vertex_mis_incidence()`` has this
        form. The rows are taken as the inequalities to test; they are not checked
        against a graph.
    node_cols : sequence of column names
        The columns that hold the components of a vertex, in vertex order.
    group_cols : sequence of column names, a subset of ``node_cols``
        The components that define the assignment group. With ``analyzer`` they must
        split the vertices exactly as ``analyzer.group_fn`` does.
    columns : sequence of names, required for a NumPy array
        The names of the array's columns in left-to-right order.

    Returns
    -------
    MomentEstimates
        With n_z observations in group z and n_rz of them at the vertex (r, z):
        p_hat = n_rz / n_z (0 for a cell without observations in a nonempty group),
        m_hat = A p_hat - 1, and Sigma_hat = H'H / n with H = Psi A' and
        Psi[i, (r, z)] = 1{Z_i = z} / (n_z / n) * (1{R_i = r} - p_hat[(r, z)]).

    Raises
    ------
    ValueError
        A missing value in a named column; an observation that matches no vertex; a
        group of the graph without observations; an inequality with zero estimated
        variance (within every group, the observed cells are all inside or all outside
        its vertex set); no inequalities at all; ``group_cols`` inconsistent with
        ``analyzer.group_fn``; and malformed arguments. Nothing is dropped silently.
    """
    frame = _as_frame(data, columns)
    table = _incidence_table(analyzer, incidence)
    vertices = list(table.columns)
    node_cols, group_cols = _check_names(frame, vertices, node_cols, group_cols)

    positions = [node_cols.index(name) for name in group_cols]
    keys = [tuple(vertex[i] for i in positions) for vertex in vertices]
    if analyzer is not None:
        _check_groups(analyzer, vertices, keys, group_cols)

    # ---- match every observation to its vertex
    available = list(frame.columns)
    series = [frame.iloc[:, available.index(name)] for name in node_cols]
    missing = np.zeros(len(frame), dtype=bool)
    for column in series:
        missing |= pd.isna(column).to_numpy()
    if missing.any():
        raise ValueError(
            f"{int(missing.sum())} observation(s) have a missing value in the columns "
            f"{node_cols!r} (first row labels: {_listed(frame.index[missing])}). They "
            f"are not dropped automatically, because that would change n."
        )

    n = len(frame)
    position_of = {vertex: k for k, vertex in enumerate(vertices)}
    observed = list(zip(*(column.tolist() for column in series)))
    try:
        codes = np.fromiter(
            (position_of.get(row, -1) for row in observed), dtype=np.intp, count=n
        )
    except TypeError:
        raise TypeError(
            f"the values in the columns {node_cols!r} must be hashable (numbers, "
            f"strings or tuples)"
        ) from None
    if (codes < 0).any():
        unmatched = list(dict.fromkeys(observed[i] for i in np.flatnonzero(codes < 0)))
        raise ValueError(
            f"{int((codes < 0).sum())} observation(s) are outside the support of the "
            f"graph: their {node_cols!r} values match no vertex (distinct values: "
            f"{_listed(unmatched)}). The data must use the coding of the vertices; for "
            f"example the number 0 and the string '0' are different values."
        )

    # ---- counts and probabilities
    groups = list(dict.fromkeys(keys))
    group_position = {key: g for g, key in enumerate(groups)}
    group_of_vertex = np.array([group_position[key] for key in keys])
    cell_counts = np.bincount(codes, minlength=len(vertices))
    counts = np.zeros(len(groups), dtype=np.int64)
    np.add.at(counts, group_of_vertex, cell_counts)
    empty = [key for key, count in zip(groups, counts) if count == 0]
    if empty:
        raise ValueError(
            f"no observation has {group_cols!r} = {_listed(empty)}: the conditional "
            f"probabilities of that group cannot be estimated"
        )

    A = table.to_numpy().astype(float)
    p_hat = cell_counts / counts[group_of_vertex]
    m_hat = A @ p_hat - 1.0

    # ---- zero variance, decided from the counts. A row has zero variance exactly when,
    # in every group, its entries are equal on all occupied cells. The entry of Sigma_hat
    # cannot be used for this: rounding leaves about 1e-32 where the exact value is 0.
    occupied = cell_counts > 0
    varies = np.zeros(len(table), dtype=bool)
    for g in range(len(groups)):
        cells = A[:, occupied & (group_of_vertex == g)]
        varies |= cells.max(axis=1) != cells.min(axis=1)
    if not varies.all():
        described = [
            f"{table.index[j]!r} (vertices {[v for v, a in zip(vertices, A[j]) if a]})"
            for j in np.flatnonzero(~varies)[:_MAX_LISTED]
        ]
        raise ValueError(
            f"{int((~varies).sum())} inequality(ies) have zero estimated variance: "
            f"within every group, the observed cells are all inside or all outside the "
            f"vertex set, so the moment cannot be studentized. Row ID(s): "
            f"{'; '.join(described)}"
        )

    # ---- influence functions and covariance of sqrt(n) * m_hat
    same_group = group_of_vertex[codes][:, None] == group_of_vertex[None, :]
    is_vertex = np.zeros((n, len(vertices)))
    is_vertex[np.arange(n), codes] = 1.0
    Psi = same_group * (n / counts[group_of_vertex]) * (is_vertex - p_hat)
    H = Psi @ A.T
    Sigma_hat = H.T @ H / n

    return MomentEstimates(
        incidence=table,
        p_hat=pd.Series(p_hat, index=table.columns, name="p_hat"),
        m_hat=m_hat,
        Sigma_hat=Sigma_hat,
        n=n,
        group_counts={key: int(count) for key, count in zip(groups, counts)},
    )


# -------------------------------------------------------------------------------- test
def as_test(
    data,
    *,
    analyzer=None,
    incidence=None,
    node_cols,
    group_cols,
    columns=None,
    alpha=0.05,
    n_draws=10_000,
    seed=None,
    draws=None,
):
    """Joint Andrews-Soares test of the inequalities of a graph, from observations.

    ``estimate_moments(data, analyzer=..., incidence=..., node_cols=..., group_cols=...,
    columns=...)`` followed by ``as_test_from_moments(m_hat, Sigma_hat, n, alpha=...,
    n_draws=..., seed=..., draws=...)``; see those two functions for the arguments and
    the errors. Column k of ``draws`` belongs to row k of the incidence table.

    Example (IV model, vertices ``(y, d, z)``, groups defined by the instrument)::

        analyzer = GraphAnalyzer(model.build_graph(), model.group_fn)
        result = as_test(
            data, analyzer=analyzer,
            node_cols=("y", "d", "z"), group_cols=("z",),
            alpha=0.05, n_draws=10_000, seed=123,
        )
        print(result.statistic, result.critical_value, result.reject, result.p_value)

    The result also carries ``inequalities`` (row ID -> vertices), so that
    ``[result.inequalities[j] for j in result.selected]`` lists the selected
    inequalities, and ``moments`` (p_hat, m_hat, Sigma_hat and the incidence table).
    """
    moments = estimate_moments(
        data,
        analyzer=analyzer,
        incidence=incidence,
        node_cols=node_cols,
        group_cols=group_cols,
        columns=columns,
    )
    table = moments.incidence
    result = as_test_from_moments(
        moments.m_hat,
        moments.Sigma_hat,
        moments.n,
        alpha=alpha,
        n_draws=n_draws,
        seed=seed,
        draws=draws,
        labels=tuple(table.index),
    )
    vertices = list(table.columns)
    # Keyed by the very objects in result.labels, so that every ID in result.selected
    # finds its entry (also an ID such as nan, which is not equal to a copy of itself).
    inequalities = {
        label: [vertex for vertex, entry in zip(vertices, row) if entry]
        for label, row in zip(result.labels, table.to_numpy())
    }
    return dataclasses.replace(result, inequalities=inequalities, moments=moments)
