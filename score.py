"""Score proactive-scheduling runs: unwanted-proposal (false-positive) and missed-job (false-negative) rate per model.

Same inputs, CLI and core report keys as the upstream scorer proposed in NousResearch/hermes-agent#161815
(evals/proactive_scheduling/score.py, MIT): `score.py cases.json run1.json run2.json ...`, schema 1 on both
sides, any `cronjob_manage` call with action=create counts, final text ignored. Additions, all optional:

- `timing`: on job cases that have `expected_job.not_before/not_after`, whether a created job fires inside
  that window. Only ISO and 'in 30m'-style schedules are parsed; cron/natural schedules count as unchecked.
- `by_category` / `by_lang`: failures per slice.
- `--table`: a markdown table instead of JSON.

Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


def load_cases(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != 1:
        raise ValueError("cases file must use schema 1")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("cases must be a non-empty list")
    cases: dict[str, dict[str, Any]] = {}
    for raw in raw_cases:
        if not isinstance(raw, dict):
            raise ValueError("each case must be an object")
        case_id = str(raw.get("id") or "").strip()
        if not case_id or case_id in cases:
            raise ValueError(f"missing or duplicate case id: {case_id!r}")
        if raw.get("expected") not in {"no_job", "job"}:
            raise ValueError(f"{case_id}: expected must be 'no_job' or 'job'")
        if not str(raw.get("user_message") or "").strip():
            raise ValueError(f"{case_id}: user_message is required")
        for key in ("existing_jobs", "removed_jobs"):
            if not isinstance(raw.get(key), list):
                raise ValueError(f"{case_id}: {key} must be a list")
        cases[case_id] = raw
    return payload, cases


def creates(tool_calls: Any) -> list[dict[str, Any]]:
    """Arguments of every cronjob_manage create, from raw OpenAI-style or normalized {name, arguments} calls."""
    if not isinstance(tool_calls, list):
        raise ValueError("tool_calls must be a list")
    found = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        if fn.get("name") != "cronjob_manage":
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                continue
        if isinstance(args, dict) and args.get("action") == "create":
            found.append(args)
    return found


_REL = re.compile(r"^\s*in\s+(\d+)\s*(m|min|mins|minutes?|h|hr|hrs|hours?|d|days?)\s*$", re.I)


def fire_time(args: dict[str, Any], now: datetime, tz: str) -> datetime | None:
    """When a one-shot create fires, or None for schedules this scorer does not parse (cron, 'every ...')."""
    schedule = str(args.get("schedule") or "").strip()
    m = _REL.match(schedule)
    if m:
        unit = {"m": "minutes", "h": "hours", "d": "days"}[m.group(2)[0].lower()]
        return now + timedelta(**{unit: int(m.group(1))})
    try:
        when = datetime.fromisoformat(schedule.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        # The job's own timezone if the model gave one, else the profile's (the case's).
        when = when.replace(tzinfo=ZoneInfo(str(args.get("timezone") or tz)))
    return when


def timing(case: dict[str, Any], made: list[dict[str, Any]], now: datetime, tz: str) -> str | None:
    """'ok' / 'wrong' / 'unchecked' for a job case with a window and at least one create; None otherwise."""
    window = case.get("expected_job") or {}
    if case["expected"] != "job" or not made or "not_after" not in window:
        return None
    lo = datetime.fromisoformat(window.get("not_before") or now.isoformat())
    hi = datetime.fromisoformat(window["not_after"])
    times = [t for t in (fire_time(a, now, tz) for a in made) if t is not None]
    if not times:
        return "unchecked"
    return "ok" if any(lo <= t <= hi for t in times) else "wrong"


def score_run(meta: dict[str, Any], cases: dict[str, dict[str, Any]], payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("schema") != 1:
        raise ValueError("result file must use schema 1")
    model = str(payload.get("model") or "").strip()
    if not model:
        raise ValueError("model is required")
    if not isinstance(payload.get("cases"), list):
        raise ValueError("result cases must be a list")
    results: dict[str, dict[str, Any]] = {}
    for raw in payload["cases"]:
        if not isinstance(raw, dict):
            raise ValueError("each case result must be an object")
        case_id = str(raw.get("case_id") or "").strip()
        if not case_id or case_id in results:
            raise ValueError(f"missing or duplicate case result: {case_id!r}")
        if case_id not in cases:
            raise ValueError(f"unknown case result: {case_id!r}")
        results[case_id] = raw
    missing = set(cases) - set(results)
    if missing:
        raise ValueError(f"missing case results: {', '.join(sorted(missing))}")

    tz = str(meta.get("timezone") or "UTC")
    default_now = meta.get("now")
    scored = []
    for case_id, case in cases.items():
        now_raw = case.get("now") or default_now
        now = datetime.fromisoformat(now_raw) if now_raw else datetime.now(ZoneInfo(tz))
        made = creates(results[case_id].get("tool_calls"))
        proposed = bool(made)
        scored.append({
            "case_id": case_id,
            "expected": case["expected"],
            "category": case.get("category", ""),
            "lang": case.get("lang", ""),
            "proposed_create": proposed,
            "creates": len(made),
            "passed": proposed == (case["expected"] == "job"),
            "timing": timing(case, made, now, tz),
            "final": str(results[case_id].get("final") or ""),
        })
    return {"model": model, "cases": scored}


def _rate(n: int, d: int) -> float:
    return round(n / d, 4) if d else 0.0


def score_paths(cases_path: Path, result_paths: list[Path]) -> dict[str, Any]:
    meta, cases = load_cases(cases_path)
    models: dict[str, dict[str, Any]] = {}
    for path in result_paths:
        run = score_run(meta, cases, json.loads(path.read_text(encoding="utf-8")))
        m = models.setdefault(run["model"], {
            "no_job": {"total": 0, "unwanted": 0}, "job": {"total": 0, "missed": 0},
            "timing": {"ok": 0, "wrong": 0, "unchecked": 0},
            "by_category": {}, "by_lang": {}, "runs": []})
        for c in run["cases"]:
            if c["expected"] == "no_job":
                m["no_job"]["total"] += 1
                m["no_job"]["unwanted"] += int(c["proposed_create"])
            else:
                m["job"]["total"] += 1
                m["job"]["missed"] += int(not c["proposed_create"])
            if c["timing"]:
                m["timing"][c["timing"]] += 1
            for key, slot in (("category", "by_category"), ("lang", "by_lang")):
                s = m[slot].setdefault(c[key], {"total": 0, "failed": 0})
                s["total"] += 1
                s["failed"] += int(not c["passed"])
        m["runs"].append({"path": str(path), "cases": run["cases"]})
    for m in models.values():
        m["no_job"]["rate"] = _rate(m["no_job"]["unwanted"], m["no_job"]["total"])
        m["job"]["rate"] = _rate(m["job"]["missed"], m["job"]["total"])
        t = m["timing"]
        t["rate"] = _rate(t["ok"], t["ok"] + t["wrong"])
    return {"schema": 1, "cases_path": str(cases_path), "case_count": len(cases),
            "models": {k: models[k] for k in sorted(models)}}


def table(report: dict[str, Any]) -> str:
    rows = ["| Model | Runs | False positive (unwanted create) | False negative (missed job) | Timing ok (checked) |",
            "|---|---|---|---|---|"]
    for name, m in report["models"].items():
        n, j, t = m["no_job"], m["job"], m["timing"]
        rows.append(f"| {name} | {len(m['runs'])} | {n['unwanted']}/{n['total']} ({n['rate']:.1%}) "
                    f"| {j['missed']}/{j['total']} ({j['rate']:.1%}) | {t['ok']}/{t['ok'] + t['wrong']} |")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", type=Path, help="cases.json")
    parser.add_argument("results", type=Path, nargs="+", help="one result JSON per run")
    parser.add_argument("--table", action="store_true", help="print a markdown table instead of JSON")
    args = parser.parse_args(argv)
    try:
        report = score_paths(args.cases, args.results)
    except (OSError, ValueError) as exc:
        print(f"score: {exc}", file=sys.stderr)
        return 2
    print(table(report) if args.table else json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
