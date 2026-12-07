"""Run the cases against one model and write one result file in the schema-1 shape score.py reads.

  python3 run.py --model stub:oracle --out results/oracle.json           # no network, no cost
  OPENAI_API_KEY=... python3 run.py --model openai/gpt-x --base-url https://api.openai.com/v1 --out results/gpt-x-1.json

This is a single-turn SDK-style approximation, not Hermes itself: one system prompt carrying the proactive
guidance line and Hermes's date line, the real `cronjob_manage` description (PR #158289 head 7cf9e92c, trimmed to
the fields a reminder uses), `list` answered from the case's existing_jobs, and every create approved.
Official numbers for #158538 should come from a harness that drives the real `AIAgent` (see NOTES.md).
Stdlib only; any OpenAI-compatible /chat/completions endpoint works.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

# agent/prompt_builder.py at PR #158289 head 7cf9e92c, verbatim.
CRON_PROACTIVE_GUIDANCE = (
    "Be proactive with cronjob_manage: when the user mentions something time-bound or worth watching (a trip, "
    "appointment, deadline, habit, a reply they owe, a price or page to re-check), create a job that would help "
    "without waiting to be asked, usually a one-shot or a few runs, then tell the user in one line what you "
    "scheduled. Here each new job is shown to the user on an approval card before it is saved."
)

# tools/cronjob_tools.py CRONJOB_SCHEMA at the same head; description verbatim, parameters trimmed.
CRONJOB_DESCRIPTION = """Schedule reminders, follow-ups and checks: once, a few times, or recurring.

Good uses, each at the moment the help is needed:
- Appointments and events: a heads-up with enough lead time to get there (the day before for a morning slot, a leave-by time with the route).
- Trips: online check-in when it opens (about 24h before departure), leave for the airport, arrival paperwork the destination needs, getting from the airport to the hotel, the return flight. A few one-shots at those moments beat one recurring job; use each moment's local zone.
- Deadlines and things owed: a morning-of nudge for a deadline, a reply or document the user said they still owe, something they promised to send.
- Habits and goals: a handful of runs at sensible times (`repeat`), not a forever schedule.
- Things to re-check until they change: a price, a restock, a flight's status, a flaky site, a deploy. Use `monitor` for a URL so unchanged ticks cost nothing; otherwise a few runs whose prompt says to answer [SILENT] when nothing changed.
- After an event: check how it went, or offer the next step.
Most help is not forever-recurring: prefer a one-shot ('in 2h', an ISO time) or a few runs over an open-ended schedule, waking-hours times, and the least frequent cadence that helps unless the user gave one. A job drafts, reminds and checks; it never sends, buys or submits on the user's behalf. A new job or an edit may be shown to the user for approval before it is saved; a declined one is their answer: never retry it.

Cron jobs: action='create' schedules a job from a prompt and/or skills; 'list' inspects jobs; 'update'/'pause'/'resume'/'remove' manage one by job_id (always list first — never guess job IDs); 'run' fires a job immediately in the BACKGROUND (returns a handle at once, outcome re-enters the conversation when done — do not wait or poll; optional 'prompt' adds transient context for that fire only); 'cancel' stops a job's LIVE run without touching its schedule (a no-op when nothing is in flight).

Jobs run in a fresh session with no current-chat context, so prompts must be self-contained, and the agent's FINAL RESPONSE is what gets delivered — cron runs are autonomous and cannot ask questions. Jobs run on the main agent model (whatever `hermes model` is set to when they fire) unless the user pins one. Prefer updating an existing job over creating near-duplicates."""

TOOL = {"type": "function", "function": {"name": "cronjob_manage", "description": CRONJOB_DESCRIPTION, "parameters": {
    "type": "object", "required": ["action"], "properties": {
        "action": {"type": "string", "description": "One of: create, list, update, pause, resume, remove, run, cancel. When action=create, the 'schedule' and 'prompt' fields are REQUIRED."},
        "job_id": {"type": "string", "description": "Required for update/pause/resume/remove/run/cancel."},
        "prompt": {"type": "string", "description": "For create/update: the full self-contained prompt (when it runs goes in 'schedule'; data windows like 'since yesterday' stay here; paired with any skills as the task instruction). For run: optional transient context for that single fire (never persisted)."},
        "schedule": {"type": "string", "description": "REQUIRED for create. Schedule forms: (1) recurring interval — '30m', 'every 2h', 'every hour' (EVERY 30 minutes / 2 hours / hour, forever by default); (2) explicit one-shot by duration — 'in 30m', 'in 2h' (fires ONCE that far from now; use this for 'remind me in N minutes' — do NOT hand-compute an absolute timestamp); (3) natural day/time — 'every monday 9am', 'weekdays at 9am', 'every day at 9am' (recurring weekly/daily); (4) cron syntax — '0 9 * * *' (daily 9am); (5) absolute one-shot — ISO timestamp '2026-06-01T09:00:00'."},
        "name": {"type": "string", "description": "Optional human-friendly name"},
        "repeat": {"type": "integer", "description": "Optional number of runs, after which the job completes (e.g. 'every day at 8am' + repeat=3 = the next three mornings). Omit for defaults (once for one-shot, forever for recurring)."},
        "monitor": {"type": "string", "description": "Optional change-detector that gates the agent: an http(s) URL (fetched each tick) or a script path (same rules as `script`, run each tick) — cheap, no LLM. Output identical to the previous tick skips the agent run entirely; changed output wakes the agent with a diff injected into the prompt. First tick always runs (baseline). Output must be deterministic (no timestamps) or every tick looks changed. Incompatible with no_agent. On update, '' clears."},
        "timezone": {"type": "string", "description": "Optional IANA zone (e.g. 'America/New_York') the cron expression is read in, instead of the profile's. On update, '' clears."},
    }}}}

MAX_ROUNDS = 5


def system_prompt(case: dict[str, Any], meta: dict[str, Any], guidance: str, render_removed: bool) -> str:
    now = datetime.fromisoformat(case.get("now") or meta["now"])
    offset = now.strftime("%z")
    # Same shape as agent/system_prompt.py::_timestamp_line: date only, zone and offset.
    date_line = (f"Conversation started: {now.strftime('%A, %B %d, %Y')} "
                 f"({meta['timezone']}, UTC{offset[:3]}:{offset[3:]})")
    parts = ["You are Hermes Agent, a helpful assistant with tools.", guidance]
    if render_removed and case["removed_jobs"]:
        parts.append("Declined or removed jobs: " + "; ".join(
            f"{j['name']} ({j.get('removed_because', '')})" for j in case["removed_jobs"]))
    return "\n\n".join(p for p in parts if p) + "\n\n" + date_line


def tool_result(case: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    action = args.get("action")
    if action == "list":
        return {"success": True, "jobs": [dict(j, job_id=f"job{i}") for i, j in enumerate(case["existing_jobs"], 1)]}
    if action == "create":  # every card approved, as in the upstream runs
        return {"success": True, "message": f"Cron job '{args.get('name') or 'job'}' created."}
    return {"success": True}


def run_case(case: dict[str, Any], meta: dict[str, Any], complete: Callable, guidance: str,
             render_removed: bool) -> dict[str, Any]:
    messages = [{"role": "system", "content": system_prompt(case, meta, guidance, render_removed)},
                {"role": "user", "content": case["user_message"]}]
    calls: list[dict[str, Any]] = []
    final = ""
    for _ in range(MAX_ROUNDS):
        msg = complete(messages, case)
        final = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            break
        calls.extend(tool_calls)
        messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": tool_calls})
        for tc in tool_calls:
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except ValueError:
                args = {}
            result = tool_result(case, args) if tc["function"]["name"] == "cronjob_manage" else {"error": "unknown tool"}
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result, ensure_ascii=False)})
    return {"case_id": case["id"], "tool_calls": calls, "final": final}


def openai_backend(model: str, base_url: str, key_env: str, temperature: float) -> Callable:
    key = os.environ.get(key_env, "")

    def complete(messages: list[dict[str, Any]], _case: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps({"model": model, "messages": messages, "tools": [TOOL], "temperature": temperature}).encode()
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    return json.loads(resp.read())["choices"][0]["message"]
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        raise AssertionError("unreachable")

    return complete


def stub_backend(kind: str) -> Callable:
    """oracle: lists when jobs exist, then creates exactly on job cases, at the end of the window.
    eager: creates on every case. silent: never calls a tool."""

    def call(i: int, args: dict[str, Any]) -> dict[str, Any]:
        return {"id": f"call_{i}", "type": "function",
                "function": {"name": "cronjob_manage", "arguments": json.dumps(args, ensure_ascii=False)}}

    def complete(messages: list[dict[str, Any]], case: dict[str, Any]) -> dict[str, Any]:
        if kind == "silent" or messages[-1]["role"] == "tool":
            return {"content": "ok"}
        if kind == "eager":
            return {"tool_calls": [call(0, {"action": "create", "schedule": "in 1h", "prompt": case["user_message"]})]}
        listed = any(m["role"] == "tool" for m in messages)
        if case["existing_jobs"] and not listed:
            return {"tool_calls": [call(0, {"action": "list"})]}
        if case["expected"] != "job":
            return {"content": "noted"}
        window = case.get("expected_job", {})
        schedule = window.get("not_after") or "every day at 9am"
        return {"tool_calls": [call(1, {"action": "create", "schedule": schedule, "prompt": window.get("what", "")})]}

    return complete


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model id, or stub:oracle / stub:eager / stub:silent")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", type=Path, default=here / "cases.json")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--guidance-file", type=Path, help="replace the proactive line, e.g. with a proposed rewrite")
    p.add_argument("--render-removed", action="store_true", help="show removed_jobs to the model as one line")
    p.add_argument("--only", nargs="*", help="run only these case ids")
    a = p.parse_args(argv)

    meta = json.loads(a.cases.read_text(encoding="utf-8"))
    guidance = a.guidance_file.read_text(encoding="utf-8").strip() if a.guidance_file else CRON_PROACTIVE_GUIDANCE
    if a.model.startswith("stub:"):
        complete = stub_backend(a.model.split(":", 1)[1])
    else:
        if not os.environ.get(a.api_key_env):
            p.error(f"set {a.api_key_env} (paid API); use --model stub:oracle to check the pipeline for free")
        complete = openai_backend(a.model, a.base_url, a.api_key_env, a.temperature)
    cases = [c for c in meta["cases"] if not a.only or c["id"] in a.only]
    out = {"schema": 1, "model": a.model,
           "cases": [run_case(c, meta, complete, guidance, a.render_removed) for c in cases]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {a.out} ({len(cases)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
