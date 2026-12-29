"""Offline regression tests for tools/serving.py and the result report."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from serving import read_events
from serving_report import duration, load, render
from chat import chat_turn, TooLong

ROOT = Path(__file__).resolve().parents[1]


def stream(**usage):
    frames = [
        {"choices":[{"delta":{"role":"assistant", "content":None}}]},
        {"choices":[{"delta":{"content":"42"}}]},
        {"choices":[{"delta":{}, "finish_reason":"stop"}]},
        {"choices":[], "usage":dict({"prompt_tokens":17, "completion_tokens":3, "total_tokens":20}, **usage)}
    ]
    return [b"data: "+json.dumps(chunk).encode() for chunk in frames]+[b"data: [DONE]"]


class Protocol(unittest.TestCase):
    def test_first_content_and_usage(self):
        with patch("serving.time.monotonic", side_effect=[10.1,10.4]):
            sample = read_events(stream(), 10, 48)
        self.assertEqual((sample["ttft_ms"],sample["e2e_ms"],sample["sampled"]), (100,400,3))

    def test_incomplete_or_invalid(self):
        for events in [stream()[:-1], stream()[:3]+stream()[-1:], stream(total_tokens=21),
                       stream(prompt_tokens_details={"cached_tokens":1}),
                       stream()[:3]+stream()[3:4]+stream()[3:], [b'data: {"error":"timeout"}']]:
            with self.assertRaises(ValueError):
                read_events(events,0,48)

    def test_staggered_duration(self):
        self.assertEqual(duration([{"lag_ms":9,"e2e_ms":20},{"lag_ms":1,"e2e_ms":15}]),23)

    def test_history_trim_and_rollback(self):
        history = [{"role":"user","content":"first"},{"role":"assistant","content":"reply"}]
        with patch("chat.ask", side_effect=[TooLong(), "new answer"]):
            chat_turn(0, history, "new", 20, True)
        self.assertEqual([m["content"] for m in history],["new","new answer"])
        with patch("chat.ask", side_effect=TooLong()), self.assertRaises(TooLong):
            chat_turn(0, history, "too long", 20, True)
        self.assertEqual(len(history),2)


class MatchedTrials(unittest.TestCase):
    def test_archive(self):
        source = ROOT / "results/serving"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            trace = folder / "serving.jsonl"
            original = (source / trace.name).read_bytes()
            trace.write_bytes(original)
            self.assertEqual(len(render(folder)),12)
            self.assertEqual((folder/"summary.csv").read_bytes(),(source/"summary.csv").read_bytes())
            rows = original.splitlines()
            last = json.loads(rows[-1])
            last["samples"][0]["prompt"] += 1
            for bad in (rows[:-1], rows[:-1]+[json.dumps(last).encode()]):
                trace.write_bytes(b"\n".join(bad))
                with self.assertRaises(ValueError):
                    load(trace)


if __name__ == "__main__":
    unittest.main()
