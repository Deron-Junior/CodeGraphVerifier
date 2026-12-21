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
| `graph_hybrid` | Three seeds, private local callees, direct callers, reserved tests, then public local callees interleaved with lexical matches and graph expansion | Complete tests in the slice with a call path to a seed or a direct local callee |

All three methods use the same tokenizer for queries and indexed text. It
preserves plural acronyms such as `IDs` and `URLs` before splitting camel case.
The English stop list now also includes `after`, `before`, `during`, `since`,
`until`, `first`, `later`, `still`, `using` and `several`.

The graph method ranks once. Only the first three matches seed the depth-two
reverse impact graph. The locator separately follows outgoing `calls` edges
one hop to methods of the same class and top-level functions of the same
module. It skips double-underscore names, including implicit constructors.
The impact graph retains its original reverse distances.

Local callees with one leading underscore follow the seeds immediately.
Direct callers come next, followed by up to three additional tests.
Tests reaching a seed take precedence over those reaching only a helper.
Within each group, positive matches come first in descending order of
their unrounded BM25+ and TF-IDF hybrid scores from the seed query. Equal
scores, including zeros, sort by impact distance and then qualified name.
Tests outside the impact graph use `depth + 1` for this tie-break.
The same queue fills test slots among direct callers and the additional
reserved slots. Other direct callers keep their positions. The full
`related_tests` list stays alphabetical.

The next slots rotate between public local callees, the next
three lexical matches and remaining tests or more distant dependants.
Within each callee group, lexical rank breaks ties before qualified name.
Each symbol gets one slot. Functions that only import or
enclose a seed come last unless independently ranked.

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

Compared with `71aa8f1`, ranking tests across depths left the synthetic JSON
unchanged across all five projects, three budgets and three strategies.

| Character cap | Test recall before | Test recall after | Mean chars before | Mean chars after |
| ---: | ---: | ---: | ---: | ---: |
| 2000 | 80.0% | 80.0% | 1118.4 | 1118.4 |
| 4000 | 84.0% | 84.0% | 1518.4 | 1518.4 |
| 8000 | 100.0% | 100.0% | 1900.6 | 1900.6 |

## Historical bugs

The runner reads local Git objects and needs no model, API or network. Install
the dependencies once in a Python 3.12 environment. The constraints capture
the Windows environment used for the published run.

```sh
python -m pip install -c benchmarks/historical-constraints.txt -e ".[test]"
python -m benchmarks.historical
python -m benchmarks.historical --manifest benchmarks/historical_cases.json --validate --token-budgets 500 1000 2000 --k 5 --output benchmarks/historical_results.json
python -m pytest -v tests/test_historical_benchmark.py
```

By default the command only retrieves code. Use `--validate` to replay every
declared test individually on the parent with the test overlay and on the fix.
The runner requires a failing test followed by a pass. A collection error,
timeout or skipped fix cannot establish a regression. Both validation and patch
evaluation run trusted code through `verify_patch_in_sandbox` in disposable
copies. The subprocess can access the host filesystem and network. Set
`CGV_TEST_TIMEOUT` in seconds per invocation (default 60).

### Manifest and isolation

[historical_cases.json](historical_cases.json) is a JSON array with a unique
`task_id` per entry. Use a local `repo_path` relative to the manifest or an
absolute path. Clone other repositories separately and make both commits
available locally. Supply full Git object IDs for `parent_commit` and its direct
child `fix_commit`, an `issue_description`, fully qualified parent definitions in
`reference_symbols` and relative pytest node IDs in `regression_tests`.
Pin the target project's test dependencies in the active environment.

The runner exports tracked parent blobs into a temporary directory without
`.git`, working tree edits or untracked files. It rejects symlinks and
submodules. It compares Git tree entries to exclude every new or changed
regression file, including its previous contents. Only unchanged tests can
contribute to `searchable_tests`. The fix contents and test overlay are exported
separately after all retrieval queries for that task.

Use the optional `seed_hint` only for a symbol named in the issue or traceback.
The runner appends a resolved hint to the same query for all methods. It records
`missing` or `unknown` otherwise and uses the description alone. Reference symbols,
test names and proposed patches never enter ranking. Keep the report private
when generating patches. It contains labels, absolute paths and validation
logs. Give the agent only the query and its budgeted `code_slice`.

### Scoring and local results

Each task uses the three strategies above. One estimated token buys four
Unicode characters including headers and separators. The report charges
`ceil(chars / 4)` for the resulting slice. The first k complete, unique
non-test definitions in slice order form `top_k`. Within a chunk the order is
the AST declaration order. A selected test function covers its parametrized
cases. Both recalls divide by the complete reference set, including hidden
tests. The CLI prints per-repository and aggregate task means, then lists
misses. JSON retains every slice, prediction and missing label.

The local Python 3.12.16 run used three reconstructed reports from one
CodeGraphVerifier commit pair, `8200dab` to `0080a5f`. All three tests failed
on the parent and passed on the fix. No LLM ran. Since there was one repository,
its means equal the aggregate over all 27 slices. Mean cold time to construct
the shared graph and lexical index was **156.8 ms** per task, excluding Git
export. Warm times cover ranking and rendering on that index, excluding scoring
and test execution. Timings vary with hardware and load.

| Token cap | Method | Recall@5 | Test recall | Mean warm query | Mean estimated tokens |
| ---: | --- | ---: | ---: | ---: | ---: |
| 500 | `text_grep` | 0.0% | 0.0% | 16.77 ms | 500.0 |
| 500 | `lexical_only` | 22.2% | 0.0% | 1.74 ms | 500.0 |
| 500 | `graph_hybrid` | 22.2% | 0.0% | 6.50 ms | 500.0 |
| 1000 | `text_grep` | 0.0% | 0.0% | 15.58 ms | 1000.0 |
| 1000 | `lexical_only` | 33.3% | 0.0% | 1.84 ms | 1000.0 |
| 1000 | `graph_hybrid` | 33.3% | 0.0% | 6.11 ms | 1000.0 |
| 2000 | `text_grep` | 0.0% | 0.0% | 16.52 ms | 2000.0 |
| 2000 | `lexical_only` | 44.4% | 0.0% | 2.77 ms | 1769.7 |
| 2000 | `graph_hybrid` | 33.3% | 0.0% | 6.31 ms | 1999.7 |

Graph Recall@5 stayed at 22.2%, 33.3% and 33.3% after ranking tests across depths.
All three tests were introduced in the fix, so this sample cannot distinguish
test selectors. The fixture in pytest also includes a searchable failing test.
Manual review of the historical misses found three patterns.

- `cgv-diamond` provided the only seed hint. Both symbol rankers missed
  `Resolver.resolve` at 500 tokens and found all three labels at 1000.
- `cgv-parameters` missed both labels throughout. At 2000 tokens the two
  symbol rankers returned parameter extraction helpers ahead of name resolution.
- On `cgv-fields` at 2000 tokens, the graph's first five results include
  two non-test seeds, `_Visitor._definition`, `_Visitor._body` and the caller
  `HybridIssueLocator.slice_sources`. The lexical match `_node_ids` now falls
  outside the first five. Only a prefix of `Resolver.resolve` fits. In raw
  lexical search it ranks sixth, but the first match is a test, so
  `lexical_only` gets credit for it in fifth place. Neither strategy retrieved
  the two assignment helpers in its first five results.

### Evaluating supplied patches

```sh
python -m benchmarks.historical --patches patches.json --token-budgets 2000 --output attempts.json
```

Key the JSON by task ID and method. The example shows the record layout.
Replace the placeholder with a unified diff against the parent.

```json
{
  "cgv-diamond": {
    "graph_hybrid": [
      {"patch": "<unified diff>", "token_budget": 2000, "seed": 7,
       "input_tokens": 2120, "generation_sec": 4.2}
    ]
  }
}
```

A method accepts a list, one record or a diff string. The default seed is 0.
Omitting `token_budget` replays the same patch at every requested budget.
For paired comparisons supply a separate record per budget and seed for each
method. Only seeds shared by all three methods for that task and budget count
toward `paired_repair_rate`. It averages binary successes over shared seeds
within each task, then across covered tasks. Check `paired_tasks` for coverage.
Raw `patch_pass_rate` includes unpaired attempts. Missing measurements are null.

The runner validates tasks with proposals, measures the original suite baseline
and applies each Python implementation diff to a fresh parent. It runs the
entire original suite before overlaying the declared test files from the fix
and running just the regression targets. This preserves existing coverage when
a test file changes. New failures are identified by JUnit class and test name
relative to the baseline. An incomplete suite leaves the regression count null.

- `passed` requires both checks to pass. An empty original suite is accepted
  only if the baseline was also empty.
- `failed` records a failed check, including failures outside the target tests.
- `timeout` records either suite exceeding its deadline.
- `unparseable` covers inapplicable or unsupported diffs and Python compile errors.

`total_sec` includes warm retrieval, patch evaluation and generation time when
provided. Report generator input tokens separately in `input_tokens`. Without
generator telemetry only the estimated source token count is available.

As a separate positive control we replayed the known `src/analyzer` diff on
`cgv-diamond`. The hidden regression and all 34 original tests passed with zero
new failures. This unpaired control verifies the harness. Agent repair rates
remain unmeasured.

## TinyDB external corpus

The [tracked manifest](external_corpus.json) pins two direct parent/fix pairs
from [TinyDB](https://github.com/msiemens/tinydb). We reconstructed each issue
from the observed behavior without a symbol hint. We used the original pytest
tests and made no changes to either revision.

| Task | Parent | Fix | Test origin | Validated failures |
| --- | --- | --- | --- | ---: |
| `tinydb-document-ids` | [cd03e43](https://github.com/msiemens/tinydb/commit/cd03e43212052730203d5b28b2b0970e39132e12) | [6f8663d](https://github.com/msiemens/tinydb/commit/6f8663d3ed845f943e2c065abffb1f4d1147ed54) | `existing` | 6 |
| `tinydb-regex-flags` | [18d73a1](https://github.com/msiemens/tinydb/commit/18d73a15066a04c77f19ae9a8c03d582bd344c0d) | [e83efcd](https://github.com/msiemens/tinydb/commit/e83efcdf7df0a57db52c650f4bdf4fd9ae084f87) | `added_in_fix` | 1 |

The first fix changed only `tinydb/table.py`. All six tests in the unchanged
`tests/test_tinydb.py` failed with missing IDs or unexpected ID types. The
second fix added a test to `tests/test_queries.py`. We excluded that file
from retrieval and overlaid it only for verification. The new test failed on
the parent because two queries with different flags compared equal by hash.
All seven targets passed on the corresponding fixed revisions.

### Reproduce the TinyDB run

Start in the CodeGraphVerifier root with the historical environment active.
TinyDB's pytest configuration requires coverage options. The local run used
Windows, CPython 3.12.16, pytest 9.2.0 and the two additional packages below.
The clone needs full history. Copy the manifest beside the clone to resolve
its relative `tinydb` path. The reports and diffs stay outside the project.

```powershell
uv pip install pytest-cov==7.0.0 coverage==7.10.7
$work = Join-Path ([IO.Path]::GetTempPath()) ([IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $work
git clone --no-checkout https://github.com/msiemens/tinydb.git "$work/tinydb"
$manifest = "$work/external_corpus.json"
Copy-Item benchmarks/external_corpus.json $manifest
python -m benchmarks.historical --manifest $manifest --validate --token-budgets 500 1000 2000 --k 5 --output "$work/retrieval.json"
python -m benchmarks.tinydb_controls --manifest $manifest --output "$work/controls.json"
python -m benchmarks.historical --manifest $manifest --token-budgets 2000 --k 5 --patches "$work/controls.json" --output "$work/control-results.json"
```

To measure graph reachability separately from selection within a slice,
run this diagnostic with the same manifest. It prints the number of related
tests, the number of known failures among them and the total known failures.

```powershell
@'
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from analyzer import DependencyGraph
from benchmarks.historical import load_tasks
from benchmarks._historical_git import export, tree

task = next(t for t in load_tasks(Path(sys.argv[1])) if t.task_id == "tinydb-document-ids")
with TemporaryDirectory() as tmp:
    root = Path(tmp) / "tinydb"
    export(task.repo_path, tree(task.repo_path, task.parent_commit), root)
    graph = DependencyGraph.from_directory(root)
    related = set(graph.find_related_tests(task.reference_symbols[0]))
    expected = {s.replace(".py::", ".").replace("/", ".") for s in task.regression_tests}
    print(len(related), len(related & expected), len(expected))
'@ | python - $manifest
```

### Measured results

One repository contributed two equally weighted tasks. The repository and
aggregate means therefore coincide. The existing-test column covers only
the document ID task. Cold indexing averaged 203.5 ms per task. The source
cap includes headers and separators at four characters per estimated token.

| Budget | Method | Recall@5 | Existing test recall | Warm query | Mean estimated tokens |
| ---: | --- | ---: | ---: | ---: | ---: |
| 500 | `text_grep` | 0% | 0% | 19.67 ms | 500 |
| 500 | `lexical_only` | 50% | 0% | 3.11 ms | 500 |
| 500 | `graph_hybrid` | 50% | 0% | 8.64 ms | 500 |
| 1000 | `text_grep` | 0% | 0% | 18.83 ms | 1000 |
| 1000 | `lexical_only` | 50% | 0% | 2.99 ms | 1000 |
| 1000 | `graph_hybrid` | **100%** | **33.3%** | 6.99 ms | 1000 |
| 2000 | `text_grep` | 0% | 0% | 19.24 ms | 2000 |
| 2000 | `lexical_only` | 50% | 16.7% | 3.06 ms | 2000 |
| 2000 | `graph_hybrid` | **100%** | **33.3%** | 7.40 ms | 2000 |

Both symbol rankers found `Query.matches` and `Query.search` at every budget.
On the document ID parent, the diagnostic printed **`38 6 6`**.
All six failures remain among the 38 tests that reach `Table._update_table`.
The three seeds still take 866 characters. One seed, `Table.truncate`,
calls the helper directly. The helper ranked third among complete non-test
definitions at both 1000 and 2000 tokens. Mean graph Recall@5 stayed at
**100%** for both budgets and 50% at 500 tokens.

**Existing test recall rose from 1/6 (16.7%) to 2/6 (33.3%)** for the graph
method at both larger budgets. At `71aa8f1`, the only selected failure was
`test_doc_ids_json` at impact distance two. The new order gives priority to
`test_update_ids` and `test_remove_ids`. Both reach the helper and score
higher than `test_doc_ids_json`, even though both lie outside the depth-two
impact graph. At 2000 tokens, the last chunk contained just 104 characters
of `test_update_returns_ids` including its header. The scorer excludes this
incomplete test.

The CLI averages over both tasks, including the hidden regex regression.
It reports 16.7% mean test recall for the graph method at 1000 and 2000
tokens. At 2000 tokens `lexical_only` selected just `test_update_ids`,
giving 16.7% existing test recall and 8.3% overall. Timings are single
local measurements.

The [control exporter](tinydb_controls.py) takes only the upstream diff under
`tinydb/`. It uses one unpaired `graph_hybrid` slot per task at 2000 tokens
to pass the known patch to the evaluator. Neither retrieval nor generation
produced the patches.

| Task | Original suite before | Original suite after | Regression rerun | New failures |
| --- | --- | --- | ---: | ---: |
| Document IDs | 110 passed, 6 failed, 1 skipped | 116 passed, 1 skipped | 6/6 | 0 |
| Regex flags | 225 passed, 1 skipped | 225 passed, 1 skipped | 1/1 | 0 |

The regression checks run separately and can overlap the original suite.
No endpoint was configured and local Ollama refused the connection.
**Paired agent repair rate is unmeasured.** To complete the experiment with
a local model, set `CGV_OPENAI_BASE_URL` and `CGV_MODEL` in the environment,
then run the following command using the same staged manifest.

```powershell
$adapter = 'python -I "{0}" --timeout 90' -f (Resolve-Path .\benchmarks\openai_adapter.py).Path
python -m benchmarks.agent_eval --manifest $manifest --agent-cmd $adapter --pass-env CGV_OPENAI_BASE_URL --model $env:CGV_MODEL --token-budgets 500 1000 2000 --seeds 7 8 --timeout 120 --output "$work/agent-results.json"
```

## Protocol for an external agent experiment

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

## Paired agent runner

The local checks used a mock and a scripted process on a temporary two-commit
Git repository. The CLI fixture returned a correct diff, a patch that broke
an existing test and a malformed diff for three different seeds. Each method
received all three seeds. The [TinyDB run](#tinydb-external-corpus) separately
tested retrieval and reference patches. **No live LLM has been evaluated.**

### Prepare a run

1. Copy [external_cases.example.json](external_cases.example.json) to
   `benchmarks/external_cases.json`. The two entries are fictional examples.
   Replace the paths, repeated-digit hashes and labels with real cases.
   Use local clones with both revisions available. Pin the interpreter, test
   dependencies, adapter version, model revision and decoding settings.
2. Set `test_origin` per task. Use `existing` for failing tests already defined
   on the parent and `added_in_fix` for new ones. Split mixed sets into separate
   tasks. The runner checks the declared origin and infers it for legacy tasks.
   For changed files it checks parent definitions by class and function name
   without adding those files to the index. A changed file remains hidden even
   when it contains an existing regression. Such a test must also fail before
   the overlay. Prefer unchanged test files when measuring test selection.
3. Check the trusted repositories with `--validate` before spending model calls.
   Use an absolute adapter path because each command starts in an empty
   temporary directory. On Windows, for example, use
   `--agent-cmd "python C:/models/adapter.py"`.

```sh
python -m pytest -v tests/test_agent_eval.py tests/test_openai_adapter.py
python -m benchmarks.historical --manifest benchmarks/external_cases.json --validate
python -m benchmarks.agent_eval --manifest benchmarks/external_cases.json --agent-cmd "python /absolute/path/adapter.py" --model pinned-model-id --token-budgets 500 1000 2000 --seeds 7 8 9 --timeout 120 --output benchmarks/agent_results.json
```

For an offline smoke test on the bundled history use the following command.
It still executes trusted pytest suites. The default mock tries a simple
integer rounding change in visible source and returns an empty patch when
it finds no match. In the local run below all nine attempts on the three
dispatch bugs were `unparseable` because the mock found no rounding change.
All tests were added in the fix, so existing-test recall was null.

```sh
python -m benchmarks.agent_eval --mock --token-budgets 500 --seeds 7 --output benchmarks/agent_results.json
```

### OpenAI-compatible adapter

[openai_adapter.py](openai_adapter.py) runs on the Python standard library.
The runner starts each adapter in an empty directory, so the commands below
resolve its absolute path from the checkout root. Use your prepared external
manifest and replace the example URLs and model IDs. See the
[PowerShell commands](../README.md#openai-compatible-endpoints) for Windows.

For a local server with a Chat Completions endpoint, such as Ollama, vLLM
or LM Studio, forward only the API root. Include the version prefix required
by the server. An API key in the parent environment stays out of this run.

```sh
export CGV_OPENAI_BASE_URL=http://127.0.0.1:11434/v1
python -m benchmarks.agent_eval --manifest benchmarks/external_cases.json \
  --agent-cmd "python -I \"$PWD/benchmarks/openai_adapter.py\" --timeout 90" \
  --pass-env CGV_OPENAI_BASE_URL --model local-model-id \
  --token-budgets 500 1000 2000 --seeds 7 8 9 --timeout 120 \
  --output benchmarks/agent_results.json
```

For a remote provider, load `CGV_OPENAI_API_KEY` into the environment from a
secret store. Select an HTTPS endpoint approved to receive the issue query
and code slices. Each task below sends 27 requests across three strategies,
three budgets and three seeds. Provider charges may apply.

```sh
export CGV_OPENAI_BASE_URL=https://api.example.org/v1
python -m benchmarks.agent_eval --manifest benchmarks/external_cases.json \
  --agent-cmd "python -I \"$PWD/benchmarks/openai_adapter.py\" --timeout 90" \
  --pass-env CGV_OPENAI_BASE_URL CGV_OPENAI_API_KEY --model remote-model-id \
  --token-budgets 500 1000 2000 --seeds 7 8 9 --timeout 120 \
  --output benchmarks/agent_results.json
```

- `--pass-env` takes variable names only. It adds those present in the host
  environment to the trusted command's minimal environment. It leaves the
  pytest sandbox unchanged. Keep secret values out of the command and JSON.
- The adapter appends `/chat/completions` to `CGV_OPENAI_BASE_URL`. Its
  `--base-url` option overrides that variable. It uses Bearer authentication
  only when a key is available and refuses redirects. The adapter's HTTP
  timeout defaults to 60 seconds. Give the outer runner enough time to start
  the process and receive its response.
- Select a model that accepts `temperature=0` and `seed`. The two messages
  contain the exact system prompt and the query joined to the slice with one
  blank line. The adapter reads the first completion as text and accepts
  plain unified diffs or Markdown blocks with an optional `diff` label.
- `usage.prompt_tokens` and `usage.completion_tokens` populate the input and
  output counts. Missing counts remain null. The adapter measures the HTTP
  exchange in `generation_sec`, saved by the runner as `reported_generation_sec`.
  An HTTP error, timeout or malformed JSON causes a nonzero exit with no
  stdout. A text reply without a patch keeps the usage and produces an empty
  diff for the evaluator to classify as `unparseable`.

The loopback integration test sent all three methods through the adapter to
a fixture that returned a known fix and fixed usage values. It verified the
paired results and token accounting. A live external model run remains open.

### Adapter contract

The runner launches one process per task, budget, method and seed, with no
shell and a minimal environment. Read one UTF-8 JSON object from stdin and
write one JSON object to stdout. Only the values of `query` and `code_slice`
carry task data. The example abbreviates the fixed system instruction.

```json
{
  "model": "pinned-model-id",
  "seed": 7,
  "system_prompt": "Repair the reported Python bug using only the supplied source. ...",
  "query": "A partial weight unit is dropped.",
  "code_slice": "# rates.py:1  rates.units\ndef units(g):\n    return g // 1000"
}
```

Use the supplied model, seed and system prompt unchanged. Pass only the query
and slice as user content. Disable tools, repository access and conversation
history in the adapter. Keep sampling parameters fixed. The generator runs
before the fix and overlay are exported for the task. It receives no strategy
name, task ID, paths from the report, reference lists, test targets or logs.
Source identifiers and unchanged tests may naturally occur in parent code.
Review issue descriptions and hints for accidental spoilers.

The response requires a `patch` string. Optional provider telemetry uses
non-negative counts and seconds. Missing telemetry stays null.

```json
{
  "patch": "--- a/rates.py\n+++ b/rates.py\n@@ -1,2 +1,2 @@\n def units(g):\n-    return g // 1000\n+    return (g + 999) // 1000\n",
  "input_tokens": 84,
  "output_tokens": 39,
  "generation_sec": 0.8
}
```

`--timeout` limits each command. `CGV_TEST_TIMEOUT` sets the separate pytest
deadline for every method. A timeout, invalid response or nonzero agent exit
counts as an unsuccessful attempt for its seed. A valid response goes directly
to the historical patch evaluator. The JSON retains the diff, test outcomes,
generation failures and token counts. Keep it private. Temporary directories
and reduced environments do not prevent trusted programs from accessing the
host or network. The runner cannot enforce model settings inside an adapter.

### Reading the report

- `by_repository` and `summary` group by budget and method. The paired seed
  intersection and equal task weighting follow the supplied-patch protocol
  above. Compare `paired_tasks` with `tasks` and check `paired_attempts`.
  The raw `patch_pass_rate` also counts unmatched attempts.
- In agent summaries, `test_selection_recall` averages **existing** tasks only.
  It is null if `existing_tasks` is zero. Report `added_in_fix_tasks` separately.
  Per-attempt detail remains under `results[].attempts`. Review `misses` for
  retrieval errors independently of patch success.
- `regressions`, `input_tokens`, `output_tokens`, `generation_sec` and `total_sec`
  are means over available attempts with corresponding `_count` fields.
  `generation_sec` measures wall time including startup. Adapter-reported time
  is stored separately as `reported_generation_sec`. Total time includes warm
  retrieval, generation and evaluation. Shared cold indexing, baseline tests
  and task validation are outside the per-attempt timer. The source cap uses
  the same four-character approximation as the historical benchmark.
