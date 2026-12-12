import io
import json
import runpy
from pathlib import Path
from unittest.mock import patch

import pytest

suite = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts" / "community_benchmark.py")
)
expected = suite["TASKS"]["basket"][1]


def frame(delta, finish=None):
    return (
        b"data: "
        + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]}).encode()
        + b"\n\n"
    )


def test_stream_times_only_visible_text_and_waits_for_done():
    chunks = [
        frame({"role": "assistant"}),
        frame({"reasoning_content": "ignore"}),
        frame({"content": "return "}),
        frame({"content": expected[7:]}),
        frame({}, "stop"),
        b'data: {"choices":[]}\n\ndata: [DONE]\n\n',
    ]
    with patch("time.perf_counter", side_effect=[4.02, 4.15]):
        assert suite["measure"](io.BytesIO(b"".join(chunks)), 4, expected) == {
            "first_text_ms": 20,
            "complete_ms": 150,
            "passed": True,
        }


@pytest.mark.parametrize(
    "stream",
    [
        b"",
        b"data: [DONE]\n",
        b"data: {}\n",
        b'data: {"error":"internal"}\n',
        frame({"content": expected}, "stop"),
        b"x" * (2**20 + 2),
    ],
)
def test_incomplete_or_invalid_stream_fails(stream):
    with pytest.raises(ValueError):
        suite["measure"](io.BytesIO(stream), 0, expected)


@pytest.mark.parametrize(
    "answer,finish",
    [
        (expected, "length"),
        (expected.replace("price", "cost"), "stop"),
        (expected + "\nprint('unasked')", "stop"),
        ("x(", "stop"),
    ],
)
def test_does_not_credit_bad_edits_or_truncation(answer, finish):
    msg = frame({"content": answer}, finish) + b"data: [DONE]\n"
    assert not suite["measure"](io.BytesIO(msg), 0, expected)["passed"]


def test_reports_failed_requests_without_output_or_secrets(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["benchmark", "--model", "qwen4"])
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    with patch.dict(
        suite["main"].__globals__,
        {
            "command": lambda *args: {
                "machdep.cpu.brand_string": "Apple M2",
                "hw.memsize": str(32 << 30),
                "key": "test-secret",
                "--version": "0.10.1",
            }[args[-1]]
        },
    ):
        with patch("http.client.HTTPConnection") as http:
            http.return_value.request.side_effect = OSError("private data")
            assert suite["main"]() == 1
            http.assert_called_with("127.0.0.1", 18081, timeout=120)
    out = capsys.readouterr().out
    assert "test-secret" not in out and "private data" not in out
    report = json.loads(out)
    assert report["passed"] == 0 and len(report["runs"]) == 6
