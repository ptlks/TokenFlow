"""From the project root: python3 tests/budget_http.py (requires GPU server build)."""
import sys
from pathlib import Path
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare import instance, metrics
from dialogue import request


def check_budget():
    question = ("probe", "en", "Say hello.")
    with instance("fcfs", 128):
        assert metrics()["kv_budget"] == 128
        sample = request(question, 0, monotonic(), 8)
        assert sample["ok"]
        limit = 128 - sample["prompt"]
        assert request(question, 1, monotonic(), limit + 1)["status"] == 413
        assert request(question, 2, monotonic(), limit)["ok"]
        for _ in range(100):
            state = metrics()
            if not state["outstanding"]:
                break
            sleep(.01)
        assert state["completed"] == 2 and state["rejected"] == 1, state
        assert not (state["reserved"] or state["outstanding"] or state["active"]), state
    print("KV budget: overflow rejected, exact fit served, resources released")


if __name__ == "__main__":
    check_budget()
