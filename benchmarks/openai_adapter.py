"""One JSON agent request in, one patch out. Requires only the standard library."""

import argparse
import json
import math
import os
import re
import sys
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

_FENCE = re.compile(r"(?ims)^[ \t]*```(?:diff)?[ \t]*\n(.*?)^[ \t]*```[ \t]*$")


class _NoRedirect(HTTPRedirectHandler):
    """Keep the request body and credentials at the configured endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def extract_patch(content: str) -> str:
    """Remove Markdown framing while preserving whitespace inside diff hunks."""
    text = content.replace("\r\n", "\n")
    block = _FENCE.search(text)
    patch = (block[1] if block else text).strip("\n")
    # Keep telemetry for non-patch replies. The evaluator marks empty diffs unparseable.
    if not patch.startswith(("diff --git ", "--- ")):
        return ""
    return patch + "\n"


def _token_count(usage: dict, key: str) -> int | None:
    value = usage.get(key)
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("Invalid token count")
    return value


def complete(data: dict, base_url: str, timeout: float) -> dict:
    fields = {"model", "system_prompt", "query", "code_slice"}
    if (
        not isinstance(data, dict)
        or data.keys() != fields | {"seed"}
        or any(not isinstance(data[key], str) for key in fields)
        or type(data["seed"]) is not int
        or not data["model"].strip()
    ):
        raise ValueError("Invalid agent request")
    url = urlsplit(base_url)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("Invalid endpoint or timeout")
    payload = {
        "model": data["model"],
        "seed": data["seed"],
        "temperature": 0,
        "messages": [
            {"role": "system", "content": data["system_prompt"]},
            {"role": "user", "content": data["query"] + "\n\n" + data["code_slice"]},
        ],
    }
    request = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    if key := os.getenv("CGV_OPENAI_API_KEY"):
        request.add_unredirected_header("Authorization", f"Bearer {key}")
    client = build_opener(_NoRedirect())
    start = time.perf_counter()
    with client.open(request, timeout=timeout) as response:
        raw = response.read()
    elapsed = time.perf_counter() - start
    result = json.loads(raw.decode("utf-8"))
    content = result["choices"][0]["message"]["content"]
    usage = result.get("usage")
    if usage is None:
        usage = {}
    if not isinstance(content, str) or not isinstance(usage, dict):
        raise ValueError("Invalid completion")
    return {
        "patch": extract_patch(content),
        "input_tokens": _token_count(usage, "prompt_tokens"),
        "output_tokens": _token_count(usage, "completion_tokens"),
        "generation_sec": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=os.getenv("CGV_OPENAI_BASE_URL", ""),
        help="API root including version prefix (defaults to CGV_OPENAI_BASE_URL)",
    )
    parser.add_argument("--timeout", type=float, default=60, help="HTTP timeout in seconds")
    args = parser.parse_args()
    try:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        result = complete(data, args.base_url, args.timeout)
        print(json.dumps(result, allow_nan=False))
    except HTTPError as exc:
        print(f"Chat completion failed (HTTP {exc.code})", file=sys.stderr)
        return 1
    except (OSError, HTTPException, ValueError, TypeError, LookupError, OverflowError):
        # Exception messages and server error bodies may echo sensitive request data.
        print("Invalid request, endpoint failure or invalid completion", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
