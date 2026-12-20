# Fixed-budget retrieval

Run from the repository root with the project installed in the active environment.

```sh
python -m benchmarks.run_benchmark
python -m benchmarks.run_benchmark --budgets 2000 4000 8000 --output benchmarks/results.json
python -m pytest -v tests/test_benchmark.py
```

The CLI uses no network, model, randomness or wall-clock fields. Each run writes
the [fixtures](dataset.py) to a fresh temporary directory. Only Python source
files enter the index. The evaluator keeps the labels outside those files.
The benchmark reads the buggy checkout without running it. The separate pytest
suite executes each fixture and checks that precisely the labelled tests fail.

## Cases

| Case | Defect | Test-to-defect calls | Failing tests |
| --- | --- | ---: | ---: |
| `parcel_rounding` | Freight billing rounds a fractional kilogram down | 3 | 1 |
| `session_boundary` | An exclusive deadline admits an expired session | 2 | 1 |
| `csv_quotes` | Embedded quotes break a CSV round trip | 3 | 1 |
| `coupon_cap` | A coupon can exceed the subtotal, with a named test in the issue | 1 | 1 |
| `long_intervals` | A timedelta conversion discards complete days across ten consumers | 2 | 10 |

Each case declares the faulty symbol first in `gold_symbols`, followed by
intermediate callers. `gold_files` includes the implementation and regression
test files. `gold_tests` lists the failing tests. A passing test that calls the
same function is still an extra prediction for this experiment.

## Strategies and scoring

All three orders use the production source renderer. It skips overlapping ranges
and charges headers, separators and code against the same Unicode character cap.
No strategy pads short results. Graph metadata and label lists consume no
source budget and cannot earn credit on their own.

| Method | Ranking | Proposed tests |
| --- | --- | --- |
| `text_grep` | Whole Python files by distinct matching query tokens, then total hits and module name. Matching uses the locator's identifier splitting and stop words. | All complete tests in the slice |
| `lexical_only` | All positive BM25+ and TF-IDF symbol matches, in score order, without expansion | All complete tests in the slice |
| `graph_hybrid` | The production locator's top three seeds, reverse dependencies through depth two and related tests at any call distance | Complete tests in the slice that the call-path selector recommends |

The JSON contains one row per case, budget and method in `results`. Inspect
`visible_tests` alongside `tests` to distinguish incidental text matches from
recommendations. A file counts when it contributes non-whitespace source.
Qualified symbols and tests count only when their complete definitions appear
at the correct source location. An import or a namesake in another file earns
no symbol credit.

For each case, recall divides correct unique predictions by the size of the
corresponding gold set. Test precision divides correct tests by proposed tests,
with zero for an empty prediction. The `summary` averages each metric across
cases and reports `ceil(avg_chars / 4)` as an approximate token count.

The [published run](../README.md#fixed-budget-benchmark) used Python 3.12.16,
NetworkX 3.7, rank-bm25 0.2.2, scikit-learn 1.10.0 and NumPy 2.5.5.

## Planned historical repair experiment

1. Select bug reports with a reproducible failure and a known fixing commit.
   Pin the repository, parent revision, Python version and dependencies.
2. Build the index from the parent revision. Keep the fix and hidden regression
   tests out of the retrieval corpus. Derive the seed from the report or traceback
   and record cases where it cannot be identified.
3. Run lexical search and graph retrieval with the same model, prompt, source
   token budget, tool-call budget and timeout. Repeat each case with paired seeds.
4. Evaluate proposed patches in isolated checkouts against the regression tests
   and full suite. Record timeouts and unparseable files alongside failures.

| Metric | Measurement |
| --- | --- |
| Retrieval recall at k | Fraction of reference-patch symbols present in the first k results |
| Test selection recall | Fraction of known failing tests included in the selected set |
| Repair rate | Fraction of tasks where the patch passes regression and full-suite checks |
| Cost | Input tokens, indexing time, query latency and total time per attempt |

Report per-repository and aggregate results. Review misses manually because
alternative correct fixes can touch different symbols. Separate cold indexing
time from subsequent queries.
