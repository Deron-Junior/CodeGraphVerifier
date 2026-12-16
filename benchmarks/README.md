# Evaluating graph-assisted bug repair

This is a proposed experiment. No benchmark results are included.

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
