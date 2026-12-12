#!/usr/bin/env python3
"""Time small code edits against a running local Chat Completions server."""

import argparse
import ast
import http.client
import json
import os
import platform
import re
import subprocess
import sys
import time

TASKS = {
    "basket": (
        "The checkout currently uses the wholesale cost. Return the total sale "
        "price instead. Change only the attribute in this Python statement:\n"
        "return sum(item.cost for item in items)\nThe new attribute is price.",
        "return sum(item.price for item in items)",
    ),
    "expiry": (
        "A ticket expires at the exact deadline. Fix the comparison in this "
        "Python statement. Change only the comparison operator:\n"
        "return now > deadline",
        "return now >= deadline",
    ),
}
INSTRUCTION = "\nReply with just the corrected return statement. No Markdown."
MAX_BODY = 2**20


def command(*args):
    return subprocess.check_output(
        args, timeout=15, stderr=subprocess.DEVNULL, text=True
    ).strip()


def correct(text, expected):
    """Compare syntax trees, never run the reply."""
    if len(text) > 512:
        return False
    try:
        return ast.dump(ast.parse(text.strip())) == ast.dump(ast.parse(expected))
    except (SyntaxError, ValueError, RecursionError):
        return False


def measure(stream, start, expected):
    first = None
    parts = []
    used = 0
    finish = None
    while used < MAX_BODY:
        line = stream.readline(MAX_BODY - used + 1)
        used += len(line)
        if not line or used > MAX_BODY:
            break
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            if first is None or not finish:
                raise ValueError("incomplete answer")
            end = time.perf_counter()
            return {
                "first_text_ms": round((first - start) * 1000, 1),
                "complete_ms": round((end - start) * 1000, 1),
                "passed": finish == "stop" and correct("".join(parts), expected),
            }
        message = json.loads(data)
        if "error" in message:
            raise ValueError("server error")
        for choice in message.get("choices", []):
            content = choice["delta"].get("content")
            if content:
                if first is None:
                    first = time.perf_counter()
                parts.append(content)
            finish = choice.get("finish_reason") or finish
    raise ValueError("missing end of stream")


def request(port, model, key, task):
    prompt, expected = TASKS[task]
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt + INSTRUCTION}],
            "temperature": 0,
            "max_tokens": 256,
            "stream": True,
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    # Connect directly. Neither system proxies nor redirects receive the key.
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        start = time.perf_counter()
        connection.request("POST", "/v1/chat/completions", payload, headers)
        with connection.getresponse() as reply:
            if reply.status != 200:
                raise ValueError("request failed")
            return measure(reply, start, expected)
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen4", "flash-next"], required=True)
    parser.add_argument(
        "--runtime", choices=["tokspur", "llama.cpp", "mlx"], default="tokspur"
    )
    parser.add_argument("--port", type=int)
    parser.add_argument("--model-id", help="local model name for another runtime")
    opts = parser.parse_args()
    local = opts.runtime == "tokspur"
    if opts.port is not None and not 1024 <= opts.port <= 65535:
        parser.error("choose a port from 1024 to 65535")
    if not local and (not opts.model_id or not opts.port):
        parser.error("set --model-id and --port for other runtimes")
    if local and opts.model_id:
        parser.error("--model-id only applies to other runtimes")
    if platform.system() != "Darwin":
        parser.error("run this test on the Mac serving the model")
    try:
        chip = command("sysctl", "-n", "machdep.cpu.brand_string")
        if not re.fullmatch(r"Apple M\d+(?: Pro| Max| Ultra)?", chip):
            parser.error("expected an Apple silicon Mac")
        report = {
            "suite": "mac-edits-v1",
            "chip": chip,
            "memory_gb": int(command("sysctl", "-n", "hw.memsize")) // (1 << 30),
            "macos": platform.mac_ver()[0],
            "runtime": opts.runtime,
            "model": opts.model,
            "runs": [],
        }
        if local:
            report["client_version"] = command("tokspur", "--version")
            key = command("tokspur", "--model", opts.model, "key")
        else:
            key = os.environ.get("BENCH_API_KEY", "")
    except (OSError, subprocess.SubprocessError, ValueError):
        parser.error("check your Mac, model selection and local API key")
    for task in TASKS:
        for attempt in ("first", "repeat-1", "repeat-2"):
            try:
                result = request(
                    opts.port or 18081, opts.model_id or "tokspur", key, task
                )
            except (
                OSError,
                http.client.HTTPException,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                RecursionError,
            ):
                result = {"passed": False, "error": "request or stream failed"}
            report["runs"].append({"task": task, "attempt": attempt, **result})
    report["passed"] = sum(r["passed"] for r in report["runs"])
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] == len(report["runs"]) else 1


if __name__ == "__main__":
    sys.exit(main())
