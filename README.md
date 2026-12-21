# CodeGraphVerifier

**Where should a coding agent look before it changes a Python function?**

CodeGraphVerifier reads a repository with Python’s `ast` module, builds a directed
dependency graph and traces a proposed change back to callers and tests.
It can analyse a checkout without importing or executing its code.

**Python 3.12+** · **NetworkX** · **FastMCP** · [Quick start](#quick-start) · [Issue retrieval](#issue-retrieval) · [MCP Integration](#mcp-integration) · [Benchmark](#fixed-budget-benchmark)

## A change in three hops

Suppose a bug report points to `normalize`. A text search for its name misses
the test that exercises it through a public API.

```mermaid
flowchart LR
    T["test_export"] -->|calls| E["export"]
    E -->|calls| R["Report.render"]
    R -->|calls| N["normalize"]
    U["test_preview"] -->|calls| P["preview"]
    P -->|imports from| M["core"]
    M -->|contains| N
```

Starting at `normalize`, reverse traversal finds `Report.render`, `export` and
`test_export`. The broader impact graph also includes importers of `core`.
Test selection follows call edges only, so the import alone does not select
`test_preview`.

## Quick start

From the repository root, create a Python 3.12 environment and install the
package with its test dependencies.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q
```

On Windows with [uv](https://github.com/astral-sh/uv), use PowerShell.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[test]"
.\.venv\Scripts\python.exe -m pytest -q
```

Try the analyser on this checkout. Run this example with the environment’s Python.

```python
from analyzer import DependencyGraph
from retriever.context import find_context

index = DependencyGraph.from_directory(".")
symbol = "retriever.context.find_context"

for row in find_context(index, symbol, depth=2, limit=5):
    print(row["distance"], row["name"], row["path"], row["line"])

print(index.find_related_tests(symbol))
# ['tests.test_tools.test_context_locations_and_limits']

impact = index.get_impact_subgraph(symbol, depth=2)
print(impact.number_of_nodes(), index.find_circular_dependencies())
print(index.project.errors)  # Files skipped due to syntax, encoding or I/O errors
```

## Issue retrieval

Start with a bug report when the affected symbol is unknown. Try this query
against CodeGraphVerifier itself.

```python
from retriever.issue_locator import HybridIssueLocator

locator = HybridIssueLocator(".")
issue = "pytest exceeds timeout and leaves child processes running"
result = locator.locate(issue, top_k=3, depth=2, max_chars=4000)
print(result["seeds"][0]["name"])  # mcp_server.sandbox._stop
print(result["code_slice"])
print(result["impact"]["affected_files"], result["related_tests"])
assert len(result["code_slice"]) <= 4000
```

1. **Index.** Each module, class, function and method gets a document with its
   qualified name, path, signature details and docstring. Identifier splitting
   turns `parseHTTPResponse` and `parse_http_response` into the same three words.
   Plural acronyms stay intact, so `IDs` matches `user_ids` and `URLs` matches
   `fetch_urls`. The tokenizer filters common words such as `after` and `before`
   from both the issue and the index.
2. **Rank.** BM25+ and TF-IDF cosine similarity each contribute half of the score
   after scaling by the best match for that query. Scores are relative to the
   query. Use `locator.search(issue, top_k=5)` for just the ranked candidates.
3. **Expand.** The impact graph records the shortest reverse distance from
   any seed. With positive depth, the locator also follows one outgoing call
   to a method of the same class or a function defined in the same module.
   These helpers can reveal tests that reach shared code through a different
   public entry point. Test discovery follows call paths beyond the depth limit.
4. **Read.** The slice starts with the seeds. Private local helpers called
   directly by a seed come next. Their names start with a single underscore.
   Direct callers and up to `top_k` additional related tests follow. Tests
   reaching a seed take precedence over those reaching only a helper. Within
   each group, higher issue scores win even beyond the impact depth. Distance
   and qualified name break ties. This ranking fills every test slot, including
   those among direct callers. The remaining slots rotate
   between public local callees, the next `top_k` lexical matches and more
   distant expansion.
   The character budget includes headers and separators. The final snippet
   may be cut short. Graph metadata, seed scores and test names are returned
   separately. Use `max_chars=0` for metadata alone.

Retrieval runs locally with `rank-bm25` and scikit-learn. It downloads no model
weights and uses no embedding API. Queries need some vocabulary in common with
the indexed documents. No overlap produces an empty result. Reuse a locator for
multiple queries and call `locator.refresh()` after editing the working tree.

## Incremental indexing

The Python API keeps an in-memory snapshot until you refresh it. A locator can
share a graph. Refreshing the locator updates both, including uncommitted edits.

```python
from analyzer import DependencyGraph
from retriever.issue_locator import HybridIssueLocator

index = DependencyGraph.from_directory(".")
locator = HybridIssueLocator(index)

# After saving, adding, renaming or deleting Python files
changed = locator.refresh()
print(changed, locator.search("pytest timeout", top_k=2))
```

For graph-only callers, `index.refresh()` returns whether the graph needed a
rebuild. Inspect `index.project.files` by relative `Path` for the module facts,
nanosecond modification time, byte size and SHA-256 digest. Every refresh reads
and hashes the Python files, catching even same-size edits with preserved
timestamps. Only new paths and changed contents require AST parsing. A rename
removes the old path and indexes the new one. Changes trigger repository-wide
name resolution and edge reconstruction, including callers in unchanged files.
BM25+ and TF-IDF are refitted only if symbol names or indexed terms change.

Disk caching is opt-in. Pass `cache_dir` to `DependencyGraph.from_directory`
or to `HybridIssueLocator` when constructing it from a path. For example,
`DependencyGraph.from_directory(".", cache_dir=Path.home() / ".cgv_cache")`
uses a directory outside the checkout after importing `Path` from `pathlib`.
Use a private directory because the versioned JSON contains source-derived
information such as docstrings and argument defaults. Reopening the same root
rechecks file hashes before reusing parsed modules.

## Architecture

| Layer | Responsibility |
| --- | --- |
| [AST parser](src/analyzer/ast_parser.py) | Index modules, relative and absolute imports, inheritance, nested definitions, async functions, parameters and call sites with source positions. |
| [Name resolver](src/analyzer/_resolver.py) | Resolve aliases, re-exports, typed receivers, factory results, inherited methods and typed `__getattr__` delegation. |
| [Dependency graph](src/analyzer/dependency_graph.py) | Store typed edges in a NetworkX `MultiDiGraph` and run impact, cycle and test queries. |
| [Retriever](src/retriever/context.py) | Rank source locations by distance. Prefer specific definitions over entire modules at equal distance. |
| [Issue locator](src/retriever/issue_locator.py) | Rank entry points from a bug description and build a bounded slice of source code. |
| [MCP server](src/mcp_server/server.py) | Expose five FastMCP tools over stdio with structured responses. |
| [Test verifier](src/mcp_server/sandbox.py) | Translate graph names into pytest targets and run tests in a disposable copy. |

The parser treats a top-level `src/` directory as an import root unless it is
itself a package. A package’s `__init__.py` represents the package node.
Use `index.project.symbols[name]` to inspect parameters, calls and imports,
including calls whose targets could not be resolved.

### Graph queries

Each edge points from a dependant to its dependency. The edge key is
`calls`, `imports`, `references` (an imported symbol), `inherits` or `contains`.
Queries accept a fully qualified name or a unique dotted suffix.
Unknown names raise `KeyError`. Ambiguous suffixes raise `ValueError` with candidates.

| Method | Result |
| --- | --- |
| `get_impact_subgraph(symbol_name, depth=2)` | An independent subgraph in original edge direction. Each node has a shortest reverse `distance`. Depth zero includes only the selected symbol. |
| `find_circular_dependencies()` | A dictionary with separate `imports` and `calls` lists of simple cycles. A one-element call cycle indicates direct recursion. |
| `find_related_tests(symbol_name)` | Sorted qualified names of `test_*` functions and methods with a direct or transitive call path to the symbol. |

### Limits of static analysis

The resolver follows simple class annotations on parameters, locals, fields
and return values, including quoted names and import aliases. It can connect
`factory().method()` and `self.service.method()` when the result type is known
from a declaration or an assignment in `__init__`. For `self`, `cls` and
zero-argument `super()`, C3 lookup starts from the class defining the method.
Runtime subclass overrides can change that lookup.

For `with expr as handle`, the resolver looks up `__enter__` in C3 order.
Its return annotation can identify a different class. A `Self` annotation or
an unambiguous `return self` preserves the receiver type. If the class has
no entry method, only a direct call to a known local constructor can supply
the type. `async with` requires a matching `async def __aenter__`. Inference
applies to simple names and skips unpacking and attribute targets. Conflicting
assignments anywhere in the same scope invalidate the inferred type.

For a missing instance method, the resolver recognises a plain `__getattr__`
that returns `getattr(self.backend, name)` or `getattr(self.factory(...), name)`.
The field or factory must resolve to one repository class. Lookup checks the
facade's C3 order first, then the delegate's. A match creates a normal `calls`
edge from the caller to the implementation. Double-underscore names, dynamic
registries and conditional forwarding are excluded. Cycles stop at the first
repeated type.

Unions, conflicting assignments, unknown factory results and incomplete or
inconsistent base orders can leave calls unresolved. The analyser does not
execute annotations, narrow types by control flow or model arbitrary descriptors,
dynamic imports and monkey patches. Test discovery follows names and does not model
pytest fixtures or collection hooks. Use the results to prioritise checks and run
the full suite before merging. Enumerating all simple cycles can be expensive in
densely connected repositories.

## MCP Integration

Install with the quick start above. The client launches the [official Python SDK](https://github.com/modelcontextprotocol/python-sdk)
server over stdio. The installed `codegraphverifier` command and
`python -I -m mcp_server.server` start the same server.

The examples use a Windows checkout at `G:/AI_projects/CodeGraphVerifier`.
Replace the interpreter path if your installation is elsewhere. Set
`CGV_REPO_ROOT` to the trusted checkout you want to analyse. On macOS or Linux
use the absolute path to `.venv/bin/python`.

### Codex

Merge this table into [`~/.codex/config.toml`](https://developers.openai.com/codex/mcp/).

```toml
[mcp_servers.codegraph-verifier]
command = "G:/AI_projects/CodeGraphVerifier/.venv/Scripts/python.exe"
args = ["-I", "-m", "mcp_server.server"]
startup_timeout_sec = 20
tool_timeout_sec = 90

# Optional restriction to a single trusted checkout
# [mcp_servers.codegraph-verifier.env]
# CGV_REPO_ROOT = "G:/AI_projects/CodeGraphVerifier"
# CGV_TEST_TIMEOUT = "60"
```

Check the registration with `codex mcp get codegraph-verifier --json`.
In a new chat, try asking the agent to use `locate_bug_context` on this checkout
for the issue above and explain the first match before making changes.

### Claude Desktop

Open **Settings → Developer → Edit Config**, merge this entry into
[`claude_desktop_config.json`](https://modelcontextprotocol.io/docs/develop/connect-local-servers)
and restart Claude Desktop.

```json
{
  "mcpServers": {
    "codegraph-verifier": {
      "command": "G:/AI_projects/CodeGraphVerifier/.venv/Scripts/python.exe",
      "args": ["-I", "-m", "mcp_server.server"],
      "env": {
        "CGV_REPO_ROOT": "G:/AI_projects/CodeGraphVerifier",
        "CGV_TEST_TIMEOUT": "60"
      }
    }
  }
}
```

### Agent workflow

Supply the absolute checkout path as `repo_path` on every call.
The optional `CGV_REPO_ROOT` restricts which checkout paths the server accepts.
The server keeps up to four recently used repository indexes in memory.
Each analysis request refreshes its index against the current working tree,
including uncommitted changes. The test verifier takes a fresh copy each time.

| Tool | Additional arguments | Structured response |
| --- | --- | --- |
| `locate_bug_context` | `issue_description`, optional `max_chars` (default 8000) | Up to three ranked seeds, code slice, merged impact graph at depth two and related tests |
| `analyze_impact` | `symbol_name`, optional `depth` (default 2) | Nodes with distances, relative paths and inclusive line ranges, typed edges and sorted affected files |
| `find_related_tests` | `symbol_name` | Sorted dotted test names in `structuredContent.result` |
| `find_cycles` | None | Separate `imports` and `calls` cycle lists |
| `verify_patch_in_sandbox` | Optional `test_targets` | Status, counts, elapsed seconds, exit code, timeout flag, resolved pytest targets and error log |

For example, ask the agent to find tests for `retriever.context.find_context`,
then pass the returned names directly to `verify_patch_in_sandbox`. You can also
supply pytest node IDs such as `tests/test_tools.py::test_context_locations_and_limits`.
**Omitting targets or sending an empty list runs the full suite.** Invalid names
produce a tool error. A failing test returns a normal report with `status: "failed"`.

### Verification boundaries

Use the verifier only on **trusted repositories**. It runs pytest with the
server's interpreter in a temporary copy with a reduced environment, separate
home and temporary directories, and a 60-second subprocess timeout by default.
Set `CGV_TEST_TIMEOUT` in seconds and allow extra time in the client for copying
and cleanup. The report includes up to 16 KiB of captured output on failure.
Install the project's test dependencies in the server environment first.

The copy skips VCS metadata, virtual environments, caches, symlinks, junctions
and common dotenv files. The subprocess retains host permissions, including
network and absolute filesystem access. Use an external container or VM when
stronger isolation is required.

Run `python -m pytest -v tests/test_mcp_stdio.py` to check tool discovery,
selection, failure reporting and timeout recovery with a real stdio client.

## Fixed-budget benchmark

After the quick start, run from the checkout root. The benchmark builds five
synthetic projects in temporary directories and runs offline. Omit `--output`
for a table only or pass `--budgets 500 1000` to change the character limits.

```sh
python -m benchmarks.run_benchmark --output benchmarks/results.json
```

In a local Python 3.12.16 run, **graph retrieval reached 80% mean test recall at
2,000 characters**. Each project has equal weight. The cap includes headers and
separators. The last two columns show actual mean characters and estimated tokens
per slice, using four characters per token.

| Cap | Method | Symbol recall | File recall | Test recall | Test precision | Avg chars | ≈ tokens |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2000 | `text_grep` | 54.2% | 48.3% | 40.0% | 16.7% | 875.0 | 219 |
| 2000 | `lexical_only` | 45.2% | 37.6% | 20.0% | 6.7% | 530.0 | 133 |
| 2000 | `graph_hybrid` | 90.9% | 86.7% | 80.0% | 46.7% | 1118.4 | 280 |
| 4000 | `text_grep` | 63.3% | 52.1% | 40.0% | 16.7% | 1161.2 | 291 |
| 4000 | `lexical_only` | 45.2% | 37.6% | 20.0% | 6.7% | 530.0 | 133 |
| 4000 | `graph_hybrid` | 100.0% | 93.3% | 84.0% | 66.7% | 1518.4 | 380 |
| 8000 | `text_grep` | 63.3% | 52.1% | 40.0% | 16.7% | 1161.2 | 291 |
| 8000 | `lexical_only` | 45.2% | 37.6% | 20.0% | 6.7% | 530.0 | 133 |
| 8000 | `graph_hybrid` | 100.0% | 100.0% | 100.0% | 66.7% | 1900.6 | 476 |

Only complete test definitions in the slice are eligible. The graph method
also requires a call path to a seed or a direct local helper. Ranking tests
across depths left all 45 synthetic results unchanged, including graph test recall of
80%, 84% and 100%. This small synthetic run measures retrieval only.
See [cases and scoring](benchmarks/README.md).

## Historical bugs

Run from a local clone containing the pinned Git history. The first command
checks each failure on both revisions. The second evaluates supplied patches.
Both execute repository code, so use trusted inputs only.

```sh
python -m benchmarks.historical --validate --token-budgets 500 1000 2000 --k 5 --output benchmarks/historical_results.json
python -m benchmarks.historical --patches patches.json --output attempts.json
```

The local run covered three dispatch defects from **one** CodeGraphVerifier
commit pair. Each test failed on `8200dab` and passed on `0080a5f`. We used
reconstructed descriptions, no LLM and four characters per estimated token,
including headers and separators. The table shows mean reference-symbol recall at five.

| Estimated token cap | `text_grep` | `lexical_only` | `graph_hybrid` |
| ---: | ---: | ---: | ---: |
| 500 | 0.0% | 22.2% | 22.2% |
| 1000 | 0.0% | 33.3% | 33.3% |
| 2000 | 0.0% | 44.4% | 33.3% |

Graph Recall@5 stayed unchanged after ranking tests across call depths.
At 2000 tokens on `cgv-fields`, two private helpers and a direct caller
follow the two non-test seeds in the first five definitions. Only the start
of the reference method `Resolver.resolve` fits in the graph slice.

All three tests first appeared in the fix, so test selection recall was 0%
for every method. A separate replay of the known analyzer patch passed the
diamond regression and all 34 original tests. Measuring agent repair rates
still requires paired model runs on independent bugs. See the
[historical protocol, timings and misses](benchmarks/README.md#historical-bugs).

## External TinyDB corpus

The [pinned manifest](benchmarks/external_corpus.json) covers two independent
fixes in [TinyDB](https://github.com/msiemens/tinydb). All six existing
regressions for document IDs and one new regression for regex flags failed
on their respective parents and passed on the fixes. The table shows mean
reference-symbol recall at five across the two tasks. The previous run at
`71aa8f1` used the same budgets and issue descriptions.

| Estimated token cap | `text_grep` | `lexical_only` | `graph_hybrid` |
| ---: | ---: | ---: | ---: |
| 500 | 0% | 50% | 50% |
| 1000 | 0% | 50% | **100%** |
| 2000 | 0% | 50% | **100%** |

At both 1000 and 2000 tokens, graph Recall@5 stayed at **100%** and
**existing test recall rose from 1/6 (16.7%) to 2/6 (33.3%)**. All six
failing document ID tests still reach `Table._update_table`. The two
complete failures in each slice were `test_update_ids` and `test_remove_ids`,
both outside the depth-two impact graph. At 2000 tokens `lexical_only`
selected only `test_update_ids`. No method selected a failure at 500 tokens.

In an earlier positive control, both upstream patches passed the original
suites and regression checks with zero new failures. Paired agent repair
rates remain unmeasured.
See [reproduction commands and results](benchmarks/README.md#tinydb-external-corpus).

## Paired agent evaluation

The [agent runner](benchmarks/agent_eval.py) generates and checks one patch
per task, budget, retrieval method and seed. Each command receives the same
model settings and system prompt. The only task inputs are the issue query
and a bounded source slice from the parent revision.

For another external experiment, copy the
[manifest template](benchmarks/external_cases.example.json) to
`benchmarks/external_cases.json`, replace its placeholders with pinned local
repositories and validate the failures first.

```sh
python -m pytest -v tests/test_agent_eval.py tests/test_openai_adapter.py
python -m benchmarks.historical --manifest benchmarks/external_cases.json --validate
```

### OpenAI-compatible endpoints

The [bundled adapter](benchmarks/openai_adapter.py) uses the Python standard
library. Run these PowerShell examples from the repository root with your
environment active. Substitute the endpoint and model IDs you serve.
For a local server such as Ollama, vLLM or LM Studio, forward just the URL.

```powershell
$adapter = 'python -I "{0}" --timeout 90' -f (Resolve-Path .\benchmarks\openai_adapter.py).Path
$env:CGV_OPENAI_BASE_URL = 'http://127.0.0.1:11434/v1'
python -m benchmarks.agent_eval --manifest benchmarks/external_cases.json --agent-cmd $adapter --pass-env CGV_OPENAI_BASE_URL --model local-model-id --token-budgets 500 1000 2000 --seeds 7 8 9 --timeout 120 --output benchmarks/agent_results.json
```

For a remote API, supply `CGV_OPENAI_API_KEY` through your environment and
use a trusted HTTPS endpoint. The provider receives the issue query and
parent source slices. Keep the key out of command arguments and manifests.

```powershell
$adapter = 'python -I "{0}" --timeout 90' -f (Resolve-Path .\benchmarks\openai_adapter.py).Path
$env:CGV_OPENAI_BASE_URL = 'https://api.example.org/v1'
python -m benchmarks.agent_eval --manifest benchmarks/external_cases.json --agent-cmd $adapter --pass-env CGV_OPENAI_BASE_URL CGV_OPENAI_API_KEY --model remote-model-id --token-budgets 500 1000 2000 --seeds 7 8 9 --timeout 120 --output benchmarks/agent_results.json
```

Local checks exercised an offline mock, a scripted CLI and the adapter against
a loopback HTTP server. The external repair rate remains unmeasured. See
[shell examples and adapter details](benchmarks/README.md#openai-compatible-adapter).

## Research plan

Can a graph help an agent repair more bugs within the same context budget?
Compare graph retrieval with text search on historical bugs. Measure retrieval
recall, regressions, tokens consumed and the share of patches that pass the
full suite. The [benchmark protocol](benchmarks/README.md) defines the comparison.

## Roadmap

- [x] Parse Python projects and resolve common cross-file dependencies.
- [x] Trace impact, identify cycles and select related tests.
- [x] Return bounded, ranked source locations from local tool handlers.
- [x] Register MCP tools and exercise them through a stdio client.
- [x] Verify selected tests in a temporary checkout with a subprocess timeout.
- [x] Locate graph entry points from natural-language issues with BM25+ and TF-IDF.
- [x] Benchmark synthetic retrieval under fixed character budgets.
- [x] Benchmark historical retrieval under fixed budgets and verify supplied patches.
- [x] Run paired patch generation and evaluation with offline and command adapters.
- [x] Add incremental indexing and improve dispatch resolution.
- [x] Trace calls through typed `__getattr__` delegation.
- [x] Infer simple `with` and `async with` targets from context manager entry methods.
- [x] Rank reachable tests by issue relevance across call depths.
- [x] Connect the paired runner to an OpenAI-compatible Chat Completions endpoint.
- [-] Measure paired agent repair rates on an external historical bug corpus.
  TinyDB retrieval and patch replay are complete. Live generation is pending.

## Contributing

Run `python -m pytest` from the root after installing the test extra.
For resolution changes, include a small temporary repository in
[the tests](tests/test_analyzer.py) with both a required edge and a plausible
false positive. Keep analysed fixtures free of runtime dependencies.
