# Andrews–Soares test: synthetic example and comparison with R

This folder runs `as_test` (in `as_test.py` at the repository root) on a small synthetic
cross-section and compares the result with the R function `AS_test`, the numerical
reference, on the same observations and the same simulation draws.

| File | Content |
|---|---|
| `run_synthetic.py` | The example and the comparison in Python. Needs no R. |
| `make_reference.R` | A verbatim copy of `AS_test` and the R side of the comparison. Writes the three CSV files. |
| `synthetic_data.csv` | 16 fictional observations `(y, d)`. |
| `synthetic_draws.csv` | 10,000 × 2 standard normal draws from `set.seed(123)`. |
| `r_reference.csv` | What R returns for each case below. |

```bash
python examples/as_test/run_synthetic.py           # from the repository root; exit status 1 on any mismatch
cd examples/as_test && Rscript make_reference.R    # only to regenerate the CSV files
```

## The example

Sixteen fictional participants, with outcome `y` and treatment assignment `d`:

| Count | `d = 0` | `d = 1` |
|---|---:|---:|
| `y = 0` | 6 | 2 |
| `y = 1` | 2 | 6 |

A vertex is `(y, d)`, and the no-spillover graph joins `(y, 0)` to `(y, 1)` for each `y`.
Its two maximal independent sets across groups give the inequalities
P(Y=1|D=0) + P(Y=0|D=1) ≤ 1 and P(Y=0|D=0) + P(Y=1|D=1) ≤ 1.

```python
import pandas as pd
from as_test import as_test
from graph_analysis_utils import GraphAnalyzer

nodes = [(y, d) for d in (0, 1) for y in (0, 1)]
group_fn = lambda node: node[1]
graph = GraphAnalyzer.build_graph_pairwise(nodes, lambda u, v: u[0] != v[0], group_fn)
analyzer = GraphAnalyzer(graph, group_fn)

data = pd.read_csv("examples/as_test/synthetic_data.csv")
result = as_test(data, analyzer=analyzer, node_cols=("y", "d"), group_cols=("d",),
                 alpha=0.05, n_draws=10_000, seed=123)
print(result.statistic, result.critical_value, result.reject, result.p_value)
```

In vertex order `(0,0), (1,0), (0,1), (1,1)`, Python obtains from the 16 rows the inputs
that the assignment lists: p̂ = (0.75, 0.25, 0.25, 0.75), m̂ = (−0.5, 0.5), and
Σ̂ = [[0.75, −0.75], [−0.75, 0.75]].

## Comparison with R

10,000 shared draws, 5% level. Both languages read the draws from `synthetic_draws.csv`.

| Output | R `AS_test` | Python `as_test` | Difference |
|---|---:|---:|---:|
| Selected inequalities | Both | Both | |
| Test statistic | 2.3094010767585034 | 2.3094010767585034 | 0 |
| 95% critical value | 1.951315584655485 | 1.9513155846554848 | 2.2e-16 |
| Exceedances K | 206 | 206 | 0 |
| Joint p-value K/B | 0.0206 | 0.0206 | 0 |
| Reject at 5% | Yes | Yes | |

`AS_test` returns the decision, the statistic and the critical value. K is computed next
to it in `make_reference.R`: here the correlation is −1, so the simulated maximum is
|draw₁ − draw₂|/√2. `write.csv` keeps 15 significant digits; with the draws as they are in
R's memory, the critical value is 1.9513155846554866 and K is again 206.

With the five fixed draws `(0,0), (1,0), (1,−1), (2,−1), (2,−2)`, R and Python both give
the statistic 2.3094010767585034, the critical value 2.68700576850888, K = 1, p = 0.2,
and no rejection.

## Two further cases

**Three inequalities.** In the example above the two inequalities are exchangeable:
swapping them, or the two draw columns, changes no output, so that comparison cannot
detect a mix-up of rows. This case, which is not part of the assignment, has unequal
correlations and one inequality below the selection threshold (m̂ = (0.15, −0.9, 0.02),
Σ̂ = [[1, 0.5, −0.2], [0.5, 2, 0.3], [−0.2, 0.3, 0.5]], n = 100; the third draw column is
the first one in reverse order).

| Output | R `AS_test` | Python `as_test_from_moments` | Difference |
|---|---:|---:|---:|
| Selected inequalities | First and third | First and third | |
| Test statistic | 1.5 | 1.5 | 0 |
| 95% critical value | 1.9631622012940726 | 1.9631622012940713 | 1.3e-15 |
| Exceedances K | 1328 | 1328 | 0 |
| Joint p-value K/B | 0.1328 | 0.1328 | 0 |
| Reject at 5% | No | No | |

**One inequality.** Here the two functions differ on purpose. With a scalar covariance,
`AS_test` takes a separate branch that multiplies the draws by s₁ = √Σ̂ although the
statistic is already studentized, and it skips the moment selection. `as_test_from_moments`
applies the studentized algorithm for any number of inequalities. With m̂ = 0.2, Σ̂ = 4
(s₁ = 2), n = 100 and the first draw column:

| Output | R scalar branch | Python |
|---|---:|---:|
| Test statistic | 1 | 1 |
| 95% critical value | 3.2837228680397526 | 1.6418614340198763 |

The R value is exactly s₁ times the Python value.

## Reading the two decision outputs

`reject` compares the statistic with the interpolated 95% quantile of the simulated
maxima, and the p-value is the share of maxima at or above the statistic. They are two
rules and can disagree near the cutoff. With 10,000 draws and a 5% level, a rejection
implies p ≤ 0.05, but p ≤ 0.05 does not always imply a rejection.

Versions used for the numbers above: R 4.5.2; Python 3.12.13, numpy 2.5.5, pandas 3.1.2,
networkx 3.7.
