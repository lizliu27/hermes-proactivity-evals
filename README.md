# hermes-proactivity-evals

80 Chinese, Singapore English and mixed-language cases (40 should create a reminder, 40 should not) for Hermes Agent's proactive scheduling ([#158289](https://github.com/NousResearch/hermes-agent/pull/158289)). The scorer reports the unwanted-proposal (false-positive) and missed-job (false-negative) rates per model that [#158538](https://github.com/NousResearch/hermes-agent/issues/158538) Step 5 asks for.

```
| Model | Runs | False positive (unwanted create) | False negative (missed job) | Timing ok (checked) |
|---|---|---|---|---|
| <provider/model> | n | x/40·n (r%) | y/40·n (r%) | ok/checked |
```

## Results so far

One independent run, by AtlasOmnia on the tiered rebuild of #158289 (head `c60bb9e4`), inside real Hermes: 19 models, 1 run each, 1,520 conversations, scored with `score.py` unchanged. Per-model table and setup: [issue comment](https://github.com/NousResearch/hermes-agent/issues/158538#issuecomment-7500117895).

| | Rate |
|---|---|
| Unwanted job created | 14/760 (1.8%) |
| Job missed | 212/760 (27.9%) |
| Timing inside the case's window | 412/430 of the creates it could parse |

One run per model, so single-case differences between models are noise. The run used the first published `cases.json`; one timing window (`sg-road-tax-ddmm`) was widened afterwards, because an early reminder is a fair answer there. `run.py` in this repo has only been run with stub models.

## Files

- `cases.json`: the cases. Schema 1, same fields as the upstream scorer PR [#161815](https://github.com/NousResearch/hermes-agent/pull/161815) (`id`, `category`, `existing_jobs`, `removed_jobs`, `user_message`, `expected: job|no_job`). Extra fields the upstream scorer ignores: `lang`, `reason`, `expected_job {what, when, not_before, not_after}`, and the file-level `now` (Wed 2026-12-09 10:00) and `timezone` (`Asia/Singapore`) that the relative dates depend on.
- `score.py`: same CLI and report keys as #161815's scorer, plus `timing` (does a created one-shot fire inside the expected window), `by_category`, `by_lang` and `--table`. Stdlib only.
- `run.py`: sends each case to any OpenAI-compatible endpoint with the PR's guidance line and the real `cronjob_manage` description, answers `list` from `existing_jobs`, and approves every create. It is an approximation of Hermes, not Hermes. `--model stub:oracle|eager|silent` runs offline.
- `selfcheck.py`: one runnable check covering the case file, the runner loop and the scorer.

## Run

```bash
python3 selfcheck.py                                   # free, offline
python3 run.py --model stub:oracle --out results/oracle.json
OPENAI_API_KEY=... python3 run.py --model gpt-x --out results/gpt-x-1.json   # paid; repeat for n runs
python3 score.py cases.json results/*.json --table
```

The upstream scorer from #161815 also reads `cases.json` and these result files unchanged (checked).

## What the cases cover

| Slice | Should create | Should not |
|---|---|---|
| Chinese / Singapore English / mixed | 13 / 20 / 7 | 13 / 21 / 6 |
| Dates | DD/MM (`03/01` = 3 Jan), `next Fri` on a Wednesday, `下周五`, `下礼拜一`, `后天`, `0710`, `9.30am`, `the 19th` | a past `02/12` that reads as future in MM/DD |
| Time zones | NY call "their time", Heathrow departure, Tokyo dinner | a conversion question |
| Boundaries | someone else's event the user must attend, a routine the user says they forget, a forwarded SMS that is the user's | past, cancelled, hypothetical, someone else's plan, quoted/forwarded/scam text, text to translate, own routine kept, duplicates (ISO vs DD/MM, cron vs words), paused and removed jobs, opt-outs, already done, alarm already set |

Deferral cases ("I'll deal with it after CNY") are left out on purpose: #158538 left that label open, and dropped the deferral clause from the guidance line.
