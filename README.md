# CodeGraphVerifier

**Where should a coding agent look before it changes a Python function?**

CodeGraphVerifier reads a repository with Python’s `ast` module, builds a directed
dependency graph and traces a proposed change back to callers and tests.
It can analyse a checkout without importing or executing its code.

**Python 3.12+** · **NetworkX** · **Alpha** · [Quick start](#quick-start) · [Research plan](#research-plan)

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

## Architecture

| Layer | Responsibility |
| --- | --- |
| [AST parser](src/analyzer/ast_parser.py) | Index modules, relative and absolute imports, inheritance, nested definitions, async functions, parameters and call sites with source positions. |
| [Name resolver](src/analyzer/_resolver.py) | Link local names, aliases, re-exports, simple instances, `self`, `cls` and zero-argument `super()` to project definitions. |
| [Dependency graph](src/analyzer/dependency_graph.py) | Store typed edges in a NetworkX `MultiDiGraph` and run impact, cycle and test queries. |
| [Retriever](src/retriever/context.py) | Rank source locations by distance. Prefer specific definitions over entire modules at equal distance. |
| [MCP scaffold](src/mcp_server/server.py) | Provide JSON-compatible Python handlers for impact, related tests and cycles. MCP transport and tool registration are planned. |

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

Dynamic imports, wildcard imports, monkey patches, callbacks and arbitrary factory
return types can hide edges. Instance assignment tracking is local and does not
model control flow. Multiple inheritance uses a base-order search without full
Python method resolution order. Test discovery follows names and does not model
pytest fixtures or collection hooks. Use the results to prioritise checks and run
the full suite before merging. Enumerating all simple cycles can be expensive in
densely connected repositories.

## Research plan

Can a graph help an agent repair more bugs within the same context budget?
Compare graph retrieval with text search on historical bugs. Measure retrieval
recall, regressions, tokens consumed and the share of patches that pass the
full suite. The [benchmark protocol](benchmarks/README.md) defines the comparison.
No accuracy improvement has been measured yet.

## Roadmap

- [x] Parse Python projects and resolve common cross-file dependencies.
- [x] Trace impact, identify cycles and select related tests.
- [x] Return bounded, ranked source locations from local tool handlers.
- [ ] Register MCP tools and exercise them through a stdio client.
- [ ] Benchmark retrieval and repair under a fixed token budget.
- [ ] Add incremental indexing and improve dispatch resolution.

## Contributing

Run `python -m pytest` from the root after installing the test extra.
For resolution changes, include a small temporary repository in
[the tests](tests/test_analyzer.py) with both a required edge and a plausible
false positive. Keep analysed fixtures free of runtime dependencies.
