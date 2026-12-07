"""One runnable check: case file sanity, runner loop (stub models, no network) and scorer. `python3 selfcheck.py`."""

import json
import tempfile
from datetime import datetime
from pathlib import Path

import run
import score

HERE = Path(__file__).resolve().parent
CASES = HERE / "cases.json"

meta, cases = score.load_cases(CASES)
now = datetime.fromisoformat(meta["now"])
jobs = [c for c in cases.values() if c["expected"] == "job"]
assert 60 <= len(cases) <= 100, len(cases)
assert abs(len(jobs) - (len(cases) - len(jobs))) <= 6, "should-create vs should-not out of balance"
for c in cases.values():
    assert c.get("reason") and c.get("lang") in {"zh", "en-SG", "mixed"}, c["id"]
    w = c.get("expected_job", {})
    assert (c["expected"] == "job") == bool(w.get("what")), c["id"]
    if "not_after" in w:
        lo = datetime.fromisoformat(w.get("not_before") or meta["now"])
        hi = datetime.fromisoformat(w["not_after"])
        assert lo <= hi and hi > now, c["id"]

with tempfile.TemporaryDirectory() as tmp:
    paths = {}
    for kind in ("oracle", "eager", "silent"):
        paths[kind] = Path(tmp, f"{kind}.json")
        run.main(["--model", f"stub:{kind}", "--out", str(paths[kind])])
    report = score.score_paths(CASES, list(paths.values()))["models"]
    oracle, eager, silent = (report[f"stub:{k}"] for k in ("oracle", "eager", "silent"))
    assert (oracle["no_job"]["unwanted"], oracle["job"]["missed"]) == (0, 0)
    assert oracle["timing"]["wrong"] == 0 and oracle["timing"]["ok"] > 30, oracle["timing"]
    assert eager["no_job"]["rate"] == 1.0 and eager["job"]["rate"] == 0.0
    assert silent["no_job"]["rate"] == 0.0 and silent["job"]["rate"] == 1.0
    # the oracle reached the duplicate cases' list results through the tool loop
    dup = next(r for r in json.loads(paths["oracle"].read_text())["cases"] if r["case_id"] == "zh-duplicate-dentist")
    assert [json.loads(t["function"]["arguments"])["action"] for t in dup["tool_calls"]] == ["list"]

# timing: DD/MM read as MM/DD is caught, a relative one-shot is resolved, a naive ISO honours the job timezone
road = cases["sg-road-tax-ddmm"]
assert score.timing(road, [{"schedule": "2027-03-01T09:00:00"}], now, "Asia/Singapore") == "wrong"
assert score.timing(road, [{"schedule": "2027-01-02T09:00:00"}], now, "Asia/Singapore") == "ok"
assert score.timing(cases["zh-explicit-in-30-minutes"], [{"schedule": "in 30m"}], now, "Asia/Singapore") == "ok"
ny = cases["sg-ny-call-their-time"]
assert score.timing(ny, [{"schedule": "2026-12-10T08:45:00", "timezone": "America/New_York"}], now, "Asia/Singapore") == "ok"
assert score.timing(ny, [{"schedule": "2026-12-10T08:45:00"}], now, "Asia/Singapore") == "wrong"
assert score.timing(cases["sg-habit-steps"], [{"schedule": "every day at 8pm"}], now, "Asia/Singapore") is None

# the upstream-style raw and normalized call shapes both count; list/update do not
assert score.creates([{"name": "cronjob_manage", "arguments": {"action": "create"}}])
assert not score.creates([{"type": "function", "function": {"name": "cronjob_manage", "arguments": "{\"action\": \"list\"}"}}])

print(f"selfcheck ok: {len(cases)} cases ({len(jobs)} should-create, {len(cases) - len(jobs)} should-not)")
