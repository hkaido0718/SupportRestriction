"""Andrews-Soares test on the synthetic cross-section, compared with R.

Run from anywhere:

    python examples/as_test/run_synthetic.py

The script needs no R. It reads the two shared input files of this folder
(``synthetic_data.csv``: 16 fictional observations; ``synthetic_draws.csv``: 10,000 x 2
standard normal draws) and ``r_reference.csv``, the results of the R function
``AS_test`` written by ``make_reference.R``. It prints the inputs to the test, then one
table per case with the R value, the Python value and their difference, and exits with
status 1 if any check fails.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# Use the modules of this checkout, also when the package is not installed.
sys.path.insert(0, str(HERE.parents[1]))

from as_test import as_test, as_test_from_moments, estimate_moments  # noqa: E402
from graph_analysis_utils import GraphAnalyzer  # noqa: E402

TOLERANCE = 1e-12  # R against Python: statistic and critical value
ROUNDED = 5e-7  # against the six-decimal numbers printed in the assignment

# Row and column order of Section 4 of the assignment.
VERTEX_ORDER = [(0, 0), (1, 0), (0, 1), (1, 1)]
ROW_ORDER = [{(1, 0), (0, 1)}, {(0, 0), (1, 1)}]

failures = []


def check(description, passed):
    print(f"  [{'ok' if passed else 'MISMATCH'}] {description}")
    if not passed:
        failures.append(description)


def no_spillover_analyzer():
    """Graph of Section 4: a vertex is (y, d), and (y, 0) is joined to (y, 1)."""
    nodes = [(y, d) for d in (0, 1) for y in (0, 1)]

    def group_fn(node):
        return node[1]

    def different_outcomes(u, v):
        return u[0] != v[0]

    graph = GraphAnalyzer.build_graph_pairwise(nodes, different_outcomes, group_fn)
    return GraphAnalyzer(graph, group_fn)


def section4_incidence(analyzer, data):
    """Incidence table of the graph with rows and columns in the order of Section 4.

    Column k of a supplied draw matrix belongs to row k of the table, and networkx does
    not promise the order of the maximal independent sets, so the rows are put in the
    assignment's order by their vertex sets.
    """
    table = estimate_moments(
        data, analyzer=analyzer, node_cols=("y", "d"), group_cols=("d",)
    ).incidence
    members = [
        {vertex for vertex, entry in zip(table.columns, row) if entry}
        for row in table.to_numpy()
    ]
    order = [members.index(vertex_set) for vertex_set in ROW_ORDER]
    return table.iloc[order].reset_index(drop=True)[VERTEX_ORDER]


def compare(title, result, reference):
    """Print R against Python for one case and check the agreement."""
    r_selected = [int(i) - 1 for i in str(reference["selected_rows_1based"]).split()]
    rows = [
        ("statistic", reference["statistic"], result.statistic, True),
        ("critical value", reference["critical_value"], result.critical_value, True),
        ("exceedances K", int(reference["K"]), result.exceedances, False),
        ("p-value K/B", reference["p_value"], result.p_value, True),
        ("reject", bool(reference["reject"]), result.reject, False),
        ("selected rows", r_selected, list(result.selected), False),
    ]
    print(f"\n{title}")
    print(f"  {'quantity':<16}{'R':<22}{'Python':<22}difference")
    for name, r_value, py_value, numeric in rows:
        # repr of a float is the shortest text that reads back as the same number.
        difference = f"{abs(r_value - py_value):.1e}" if numeric else ""
        r_text = repr(float(r_value)) if numeric else str(r_value)
        py_text = repr(float(py_value)) if numeric else str(py_value)
        print(f"  {name:<16}{r_text:<22}{py_text:<22}{difference}".rstrip())
    print("  (selected rows count from 0; R's positions are shifted by one to match)")
    check(
        f"statistic and critical value agree with R within {TOLERANCE:g}",
        abs(reference["statistic"] - result.statistic) < TOLERANCE
        and abs(reference["critical_value"] - result.critical_value) < TOLERANCE,
    )
    check(
        "K, the decision and the selected rows are identical to R",
        int(reference["K"]) == result.exceedances
        and bool(reference["reject"]) == result.reject
        and r_selected == list(result.selected),
    )


def main():
    data = pd.read_csv(HERE / "synthetic_data.csv")
    draws = pd.read_csv(HERE / "synthetic_draws.csv").to_numpy()
    reference = pd.read_csv(HERE / "r_reference.csv").set_index("case")
    print(f"R results from: {reference['r_version'].iloc[0]}")

    analyzer = no_spillover_analyzer()
    options = dict(node_cols=("y", "d"), group_cols=("d",), alpha=0.05)

    # ---- the plain call: graph and data in, test out (draws generated in Python)
    result = as_test(data, analyzer=analyzer, n_draws=10_000, seed=123, **options)
    print("\nas_test(data, analyzer=analyzer, node_cols=('y', 'd'), group_cols=('d',),")
    print("        alpha=0.05, n_draws=10_000, seed=123)")
    print(
        f"  statistic {result.statistic:.6f}, critical value "
        f"{result.critical_value:.6f}, reject {result.reject}, p-value {result.p_value}"
    )
    print(f"  selected inequalities: {[result.inequalities[j] for j in result.selected]}")

    # ---- inputs to the test, compared with Section 4
    incidence = section4_incidence(analyzer, data)
    moments = estimate_moments(data, incidence=incidence, **{
        key: options[key] for key in ("node_cols", "group_cols")
    })
    print("\nIncidence table A (rows: inequalities, columns: vertices (y, d))")
    print("  " + incidence.to_string().replace("\n", "\n  "))
    print(f"p_hat     = {moments.p_hat.to_numpy()}")
    print(f"m_hat     = {moments.m_hat}")
    print(f"Sigma_hat = {moments.Sigma_hat.tolist()}")
    check(
        "A, p_hat, m_hat and Sigma_hat equal the values of Section 4",
        incidence.to_numpy().tolist() == [[0, 1, 1, 0], [1, 0, 0, 1]]
        and np.allclose(moments.p_hat.to_numpy(), [0.75, 0.25, 0.25, 0.75], atol=1e-15)
        and np.allclose(moments.m_hat, [-0.5, 0.5], atol=1e-15)
        and np.allclose(moments.Sigma_hat, [[0.75, -0.75], [-0.75, 0.75]], atol=1e-14),
    )

    # ---- Section 4: five fixed draws
    five = np.array([(0, 0), (1, 0), (1, -1), (2, -1), (2, -2)], dtype=float)
    result4 = as_test(data, incidence=incidence, draws=five, **options)
    compare("Section 4: five fixed draws", result4, reference.loc["section4"])
    check(
        "Section 4 values of the assignment: T = 2.309401, critical value = 2.687006, "
        "reject = False, p = 0.2",
        abs(result4.statistic - 2.309401) < ROUNDED
        and abs(result4.critical_value - 2.687006) < ROUNDED
        and result4.reject is False
        and result4.p_value == 0.2,
    )

    # ---- Section 5: the 10,000 shared draws
    result5 = as_test(data, incidence=incidence, draws=draws, **options)
    compare("Section 5: 10,000 shared draws", result5, reference.loc["section5"])
    check(
        "Section 5 values of the assignment: T = 2.309401, critical value = 1.951316, "
        "K = 206, p = 0.0206, reject = True, both inequalities selected",
        abs(result5.statistic - 2.309401) < ROUNDED
        and abs(result5.critical_value - 1.951316) < ROUNDED
        and result5.exceedances == 206
        and result5.p_value == 0.0206
        and result5.reject is True
        and result5.selected == (0, 1),
    )

    # ---- three inequalities (not in the assignment; same numbers as make_reference.R)
    m3 = [0.15, -0.9, 0.02]
    Sigma3 = [[1.0, 0.5, -0.2], [0.5, 2.0, 0.3], [-0.2, 0.3, 0.5]]
    draws3 = np.column_stack([draws[:, 0], draws[:, 1], draws[::-1, 0]])
    result3 = as_test_from_moments(m3, Sigma3, 100, alpha=0.05, draws=draws3)
    compare(
        "Three inequalities, unequal correlations, one row not selected",
        result3,
        reference.loc["three_inequalities"],
    )

    # ---- one inequality: R's scalar branch against the studentized algorithm
    scalar = reference.loc["scalar_branch"]
    result1 = as_test_from_moments([0.2], [[4.0]], 100, alpha=0.05, draws=draws[:, [0]])
    print("\nOne inequality (J = 1), Sigma = 4, so s_1 = 2")
    print(f"  statistic:      R {scalar['statistic']!r}, Python {result1.statistic!r}")
    print(
        f"  critical value: R scalar branch {scalar['critical_value']!r}, "
        f"Python (studentized) {result1.critical_value!r}, "
        f"ratio {scalar['critical_value'] / result1.critical_value:.15g}"
    )
    check(
        "J = 1: same statistic, and R's scalar-branch critical value is s_1 = 2 times "
        "the studentized one",
        abs(scalar["statistic"] - result1.statistic) < TOLERANCE
        and abs(scalar["critical_value"] - 2.0 * result1.critical_value) < TOLERANCE,
    )

    print()
    if failures:
        print(f"{len(failures)} check(s) failed:")
        for description in failures:
            print(f"  - {description}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
