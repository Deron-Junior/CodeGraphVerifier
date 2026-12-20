"""Generate and evaluate paired, single-turn patches on pinned historical tasks."""

import argparse
import difflib
import json
import os
import re
import shlex
import subprocess
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mcp_server.sandbox import _environment, _stop

from .historical import BUDGETS, MANIFEST, GeneratedProposal, run_historical

SYSTEM_PROMPT = (
    "Repair the reported Python bug using only the supplied source. "
    "Return a unified diff with a/ and b/ paths for implementation files only. "
    "Do not modify tests or use tools."
)


@dataclass(frozen=True, slots=True)
class Request:
    """The entire generator input. Only query and code_slice depend on the task."""

    model: str
    seed: int
    system_prompt: str
    query: str
    code_slice: str


class Response(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    patch: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    generation_sec: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class PatchGenerator(Protocol):
    def generate(self, request: Request, *, timeout: float) -> Response: ...


class CommandGenerator:
    """Run a trusted JSON adapter in an empty directory, without a shell."""

    def __init__(self, command: str, *, pass_env: tuple[str, ...] = ()):
        if not command.strip():
            raise ValueError("Provide a non-empty agent command")
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) for name in pass_env):
            raise ValueError("Expected environment variable names without values")
        self.command = command if os.name == "nt" else shlex.split(command)
        self.pass_env = pass_env

    def _agent_environment(self, directory: str) -> dict[str, str]:
        env = _environment(Path(directory))
        env.update({name: os.environ[name] for name in self.pass_env if name in os.environ})
        return env

    def generate(self, request: Request, *, timeout: float) -> Response:
        data = (json.dumps(asdict(request), ensure_ascii=False) + "\n").encode()
        with (
            TemporaryDirectory(prefix="cgv-agent-") as directory,
            subprocess.Popen(
                self.command,
                cwd=directory,
                env=self._agent_environment(directory),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                start_new_session=os.name != "nt",
            ) as process,
        ):
            try:
                output, _ = process.communicate(data, timeout=timeout)
            except subprocess.TimeoutExpired:
                _stop(process)
                raise
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, "agent")
        return Response.model_validate_json(output)


class MockGenerator:
    """Offline smoke test: try rounding an integer division up in a visible source file."""

    def generate(self, request: Request, *, timeout: float) -> Response:
        for chunk in request.code_slice.split("\n\n# "):
            header, _, source = chunk.removeprefix("# ").partition("\n")
            match = re.fullmatch(r"(.+\.py):1  .+", header)
            if not match:
                continue
            before = source.rstrip() + "\n"
            after = re.sub(
                r"return (\w+) // ([1-9]\d*)\b",
                r"return (\1 + \2 - 1) // \2",
                before,
                count=1,
            )
            if after != before:
                name = match[1]
                patch = difflib.unified_diff(
                    before.splitlines(True), after.splitlines(True), f"a/{name}", f"b/{name}"
                )
                return Response(patch="".join(patch))
        return Response(patch="")


def _generate(generator: PatchGenerator, request: Request, timeout: float) -> GeneratedProposal:
    start = perf_counter()
    result = Response(patch="")
    failure = None
    try:
        result = generator.generate(request, timeout=timeout)
    except (subprocess.TimeoutExpired, TimeoutError):
        failure = "timeout"
    except ValidationError:
        failure = "unparseable"
    except subprocess.CalledProcessError:
        failure = "failed"
    return GeneratedProposal(
        patch=result.patch,
        seed=request.seed,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        generation_sec=perf_counter() - start,
        reported_generation_sec=result.generation_sec,
        generation_failure=failure,
    )


def run_agent_eval(
    manifest: Path = MANIFEST,
    *,
    generator: PatchGenerator | None = None,
    model: str = "local",
    token_budgets: tuple[int, ...] = BUDGETS,
    seeds: tuple[int, ...] = (0,),
    timeout: float = 60,
    k: int = 5,
) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct seeds")
    if not isfinite(timeout) or timeout <= 0 or not model.strip():
        raise ValueError("Provide a positive timeout and non-empty model")
    if generator is None:
        generator = MockGenerator()
    if isinstance(generator, MockGenerator):
        model = "offline-mock"

    def generate(query: str, code_slice: str) -> list[GeneratedProposal]:
        return [
            _generate(
                generator, Request(model, seed, SYSTEM_PROMPT, query, code_slice), timeout
            )
            for seed in seeds
        ]

    report = run_historical(manifest, token_budgets, k, generate=generate, validate=True)
    report["experiment"] = {
        "generator": type(generator).__name__,
        "model": model,
        "system_prompt": SYSTEM_PROMPT,
        "tool_calls": 0,
        "seeds": list(seeds),
        "generation_timeout_sec": timeout,
    }
    return report


def _format(value: float | None, spec: str = ".3f") -> str:
    return "-" if value is None else format(value, spec)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--token-budgets", nargs="+", type=int, default=BUDGETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=(0,))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=60, help="Seconds per agent process")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--agent-cmd", help="Trusted command reading one JSON request on stdin")
    mode.add_argument("--mock", action="store_true", help="Use the offline fixture (default)")
    parser.add_argument(
        "--pass-env",
        action="extend",
        nargs="+",
        default=[],
        metavar="NAME",
        help="Forward only these additional environment variables to the agent command",
    )
    parser.add_argument("--model", default="local")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.pass_env and args.agent_cmd is None:
        parser.error("--pass-env requires --agent-cmd")
    generator = None
    if args.agent_cmd is not None:
        generator = CommandGenerator(args.agent_cmd, pass_env=tuple(args.pass_env))
    report = run_agent_eval(
        args.manifest,
        generator=generator,
        model=args.model,
        token_budgets=tuple(args.token_budgets),
        seeds=tuple(args.seeds),
        timeout=args.timeout,
        k=args.k,
    )
    print(report["experiment"]["model"], "seeds", *args.seeds)
    for label, rows in [*report["by_repository"].items(), ("Aggregate", report["summary"])]:
        print(f"\n{label}")
        print(
            "budget method        paired repair pass tests* regressions input cold warm total"
        )
        for r in rows:
            print(
                f"{r['token_budget']:6} {r['method']:13} {r['paired_tasks']:5}",
                _format(r["paired_repair_rate"], ".1%"),
                _format(r["patch_pass_rate"], ".1%"),
                _format(r["test_selection_recall"], ".1%"),
                _format(r["regressions"]),
                _format(r["input_tokens"], ".1f"),
                *(
                    _format(r[m], ".4f")
                    for m in ("cold_index_sec", "warm_query_sec", "total_sec")
                ),
            )
    print("* Test selection recall on existing tests only")
    for miss in report["misses"]:
        print(
            "Miss",
            miss["task_id"],
            miss["method"],
            miss["token_budget"],
            *miss["missing_symbols"],
            *miss["missing_tests"],
        )
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )


if __name__ == "__main__":
    main()
