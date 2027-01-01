# The JSON report

`agenttrial run` saves one report per run. It is the same JSON in two places:

- `report.json` in the run directory (`.agenttrial/runs/<run_id>/` by default), always;
- the file given with `--json PATH`. With `--json -` it goes to stdout instead of the table.

`agenttrial report RUN_DIR --json PATH` writes it again from a saved run. A run that ends
with exit code 2 has no report, except when only the `--json` path couldn't be written: then
the report is in the run directory.

The report holds no conversation text: no inputs, replies, tool arguments, tool results or
error messages. It does hold test ids, tool names, version strings and your settings.

The conversations are in the run directory too, one file per run. `results.json` there holds
no conversation text. It lists the runs by test id, with the two versions, the start and end times,
the total cost and why the command stopped early, if it did.

## Keys in what is saved and shown

Redaction is best effort. AgentTrial replaces the keys it knows with `[redacted]` in what it
saves and prints. **Check a run folder and a report before you share them.**

Which variables count:

- the name holds `API_KEY` or `APIKEY`, or ends in `_KEY`, `_TOKEN`, `_SECRET` or `PASSWORD`,
  in upper or lower case;
- the value has at least 6 characters, not counting spaces and line breaks around it. If it
  has some inside, each part of at least 6 characters counts as a key too;
- the variables of the command and those that an agent's own code loads or sets.

Only these forms of a key are found:

- the exact value;
- the value as JSON writes it inside a string, as Python's `json.dumps` does it, with and
  without `ensure_ascii`;
- the value as Python's `repr` writes it, without the quotes around it;
- a number that equals a key made only of the digits 0 to 9.

In text, every occurrence of a key is replaced, also inside a longer word or number. A number
that is a value of its own, say in a tool's arguments, is replaced only if the whole number
equals the key, never a part of a longer one. It then becomes the text `"[redacted]"`. Numbers
under 6 digits always stay, or ordinary amounts like 500 would disappear from saved runs.
Leading zeros don't count: the key `000500` leaves the number 500, and the key `0482913` hides
the number 482913. AgentTrial's own number fields, such as counts, costs, tokens and
settings, are never replaced.

Not covered:

- base64, URL encoding and any other encoding or way of writing a key;
- a key escaped twice, such as JSON inside JSON, if that changes how it looks;
- a key that `repr` escapes differently inside a longer text, say one with `'` in the `repr`
  of a text that holds both kinds of quote;
- a key that is split or cut off, and two keys that overlap in a text, where part of one can
  stay;
- numbers under 6 digits;
- secrets that are in no such variable;
- a key that an agent sets and removes again within one run, or first sets in a later run than
  the one that shows it;
- test ids in saved conversations, `results.json` and folder names: they come from your suite
  and stay readable there;
- what an agent's process writes to stderr, such as the agent's prints, and files that the
  agent writes itself.

Scores and verdicts use the real text, and so does the judge. Redaction comes after, so it
never changes them. AgentTrial's own words, such as field names and verdict labels, stay
readable even if such a variable has one as its value. That includes `exit_reason`, but only if
all of it is a text that AgentTrial writes.

## Version

This is `schema_version` 1. New fields can be added without changing the number, so ignore
fields you don't know. Removing or renaming a field, or changing what it means, bumps it.

`agenttrial report` is stricter than that: it refuses a report with fields it doesn't know
or with another `schema_version`. Read a saved run with the version of AgentTrial that wrote it.

## Example

The [PayEase demo](../examples/payease/README.md), cut to one test (simulated, so the costs
are made up):

```json
{
  "schema_version": 1,
  "agenttrial_version": "0.0.1",
  "run_id": "20261231-113053-zv6x",
  "run_dir": ".agenttrial/runs/20261231-113053-zv6x",
  "started_at": "2026-12-31T11:30:53.912603Z",
  "finished_at": "2026-12-31T11:30:53.927800Z",
  "old_version": "v1",
  "new_version": "v2-shorter-prompt",
  "interrupted": false,
  "stopped_reason": null,
  "settings": {
    "suite": "examples/payease/tests.yaml",
    "old": "examples/payease/agent.py:v1",
    "new": "examples/payease/agent.py:v2",
    "old_dir": "/home/you/agenttrial",
    "new_dir": "/home/you/agenttrial",
    "runs": null,
    "concurrency": 5,
    "max_cost_usd": null,
    "run_timeout_s": 120.0,
    "judge": null,
    "confidence": 0.95,
    "margin": 0.2,
    "correction": "bonferroni",
    "k": 5,
    "fail_on": [
      "REGRESSION",
      "INSUFFICIENT_DATA"
    ],
    "out_dir": ".agenttrial/runs",
    "min_valid_runs": 5
  },
  "counts": {
    "REGRESSION": 1,
    "IMPROVEMENT": 0,
    "NO_CHANGE": 0,
    "RUN_MORE": 0,
    "INSUFFICIENT_DATA": 0
  },
  "tests": [
    {
      "test_id": "refund_failed_payment",
      "verdict": {
        "test_id": "refund_failed_payment",
        "label": "REGRESSION",
        "reason": "new passes 8/20 vs 20/20; drop of 60 points is beyond noise (95% CI -78 to -33)",
        "old": {
          "passes": 20,
          "valid_runs": 20,
          "errors": 0,
          "unjudged": 0,
          "pass_rate": 1.0,
          "pass_at_k": 1.0,
          "error_rate": 0.0,
          "mean_cost_usd": 0.00307,
          "mean_latency_ms": 0.0,
          "mean_tool_calls": 2.0
        },
        "new": {
          "passes": 8,
          "valid_runs": 20,
          "errors": 0,
          "unjudged": 0,
          "pass_rate": 0.4,
          "pass_at_k": 0.003611971104231166,
          "error_rate": 0.0,
          "mean_cost_usd": 0.00172,
          "mean_latency_ms": 0.0,
          "mean_tool_calls": 1.4
        },
        "diff": -0.6,
        "ci_low": -0.7811934676271829,
        "ci_high": -0.33258875795053394,
        "adjusted_ci_low": -0.7811934676271829,
        "adjusted_ci_high": -0.33258875795053394,
        "runs_needed": null,
        "cost_change": -0.43973941368078173,
        "latency_change": null,
        "tool_calls_change": -0.30000000000000004,
        "error_warning": false
      },
      "path": {
        "test_id": "refund_failed_payment",
        "top_old": {
          "path": [
            "check_txn_status",
            "refund"
          ],
          "share": 1.0,
          "count": 20
        },
        "top_new": {
          "path": [
            "refund"
          ],
          "share": 0.6,
          "count": 12
        },
        "ops": [
          {
            "op": "delete",
            "tools": [
              "check_txn_status"
            ],
            "new_tools": null
          },
          {
            "op": "equal",
            "tools": [
              "refund"
            ],
            "new_tools": null
          }
        ],
        "tool_rates": [
          {
            "tool": "check_txn_status",
            "old_rate": 1.0,
            "new_rate": 0.4,
            "change": -0.6
          },
          {
            "tool": "refund",
            "old_rate": 1.0,
            "new_rate": 1.0,
            "change": 0.0
          }
        ],
        "notable": [
          "skipped check_txn_status (100% -> 40% of runs)"
        ],
        "summary": "skipped check_txn_status",
        "old_valid": 20,
        "new_valid": 20,
        "old_errors": 0,
        "new_errors": 0
      },
      "scores": {
        "old": {
          "passes": 20,
          "fails": 0,
          "errors": 0,
          "failed_checks": {}
        },
        "new": {
          "passes": 8,
          "fails": 12,
          "errors": 0,
          "failed_checks": {
            "tools_in_order": 12
          }
        }
      }
    }
  ],
  "identical_behavior": false,
  "cost": {
    "total_usd": 0.0958,
    "simulated": "all"
  },
  "judge": null,
  "exit_code": 1,
  "exit_reason": "REGRESSION found"
}
```

## Fields

"Fraction" means a number where 1 is 100%: a `diff` of `-0.6` is a drop of 60 points.

### Top level

| Field | Meaning | `null` when |
| --- | --- | --- |
| `schema_version` | `1` | never |
| `agenttrial_version` | The AgentTrial that made the run | never |
| `run_id` | Name of the run | never |
| `run_dir` | Its directory, relative if `out_dir` is. `report` puts the one you gave | never |
| `started_at`, `finished_at` | Start and end of the agent runs (UTC, ISO 8601), before judging | never |
| `old_version`, `new_version` | The agents' `version=` strings | never |
| `interrupted` | `true` after Ctrl+C: the results are partial | never |
| `stopped_reason` | `"budget"` (`max_cost_usd` was passed) or `"cancelled"` (Ctrl+C) | every run was made |
| `settings` | What the run used, see below | never |
| `counts` | Number of tests per label, all five labels | never |
| `tests` | One object per test, in the order of the suite | never |
| `identical_behavior` | `true` if old and new gave the same replies and called the same tools with the same arguments, for every test and run number where both runs didn't crash or time out, and there was at least one such pair. Results, cost, tokens and latency are not compared. `true` often means that the versions don't really differ, and `run` and `report` then warn on stderr. It changes no label and no exit code | never |
| `cost` | What the agent runs cost, see below | never |
| `judge` | Judge usage, see below | tests have a rubric but no judge was configured |
| `exit_code` | `0`, `1` (a label in `fail_on` was found) or `130` (interrupted) | never |
| `exit_reason` | The same in words, like `"REGRESSION found"` | never |

### `settings`

After the config file and the flags. A path from a config file starts at that file's directory.

| Field | Meaning | `null` when |
| --- | --- | --- |
| `suite` | Path of the suite file | never |
| `old`, `new` | The agent references | never |
| `old_dir`, `new_dir` | The directory each version started in: the one used, also when no flag or config set it | never |
| `runs` | Runs per version for every test | each test uses its own number |
| `concurrency` | Runs at once | never |
| `max_cost_usd` | Budget in US dollars | there is no budget |
| `run_timeout_s` | Time limit of one run, in seconds | never |
| `judge` | Like `"anthropic:<model>"` | no judge |
| `confidence` | Fraction: `0.95` is 95% | never |
| `margin` | Smallest drop in pass rate that matters, a fraction | never |
| `correction` | `"bonferroni"` or `"none"` | never |
| `k` | The k of `pass_at_k` | never |
| `min_valid_runs` | Fewer valid runs than this give `INSUFFICIENT_DATA` | never |
| `fail_on` | Labels that give exit code 1 | never |
| `out_dir` | Where runs are saved | never |

### `tests[]`

| Field | Meaning |
| --- | --- |
| `test_id` | The `id` from the suite |
| `verdict` | The label and its numbers |
| `path` | What changed in the tools called |
| `scores` | Passes, fails and which checks failed |

### `tests[].verdict`

How the numbers are computed is in [ADR-0002](adr/0002-verdict-statistics.md).

| Field | Meaning | `null` when |
| --- | --- | --- |
| `test_id` | The test | never |
| `label` | `REGRESSION`, `IMPROVEMENT`, `NO_CHANGE`, `RUN_MORE` or `INSUFFICIENT_DATA` | never |
| `reason` | Why, in one line of English. The wording can change | never |
| `old`, `new` | Numbers of each version, see below | never |
| `diff` | New pass rate minus old, a fraction | a version has no valid run |
| `ci_low`, `ci_high` | Confidence interval of `diff` for this test alone, a fraction | like `diff` |
| `adjusted_ci_low`, `adjusted_ci_high` | The wider interval corrected for the number of tests. `REGRESSION` and `IMPROVEMENT` are decided on it, `NO_CHANGE` on `ci_low`. Same as `ci_*` with one test or no correction | like `diff` |
| `runs_needed` | Rough number of runs per version that may settle it, at most 1000 | the label isn't `RUN_MORE`, or judge errors held a label back |
| `cost_change` | New mean cost against old, as a fraction of old: `-0.44` is 44% cheaper | a mean is missing, or the old one is 0 |
| `latency_change` | The same for latency | the same |
| `tool_calls_change` | The same for the number of tool calls | the same |
| `error_warning` | `true` if the new error rate is at least 0.2 above the old one | never |

### `tests[].verdict.old` and `.new`

A run is *valid* if it passed or failed. Errors are in no rate and no mean.

| Field | Meaning | `null` when |
| --- | --- | --- |
| `passes` | Runs that passed | never |
| `valid_runs` | Runs that passed or failed | never |
| `errors` | Runs that crashed, timed out or couldn't be judged | never |
| `unjudged` | Those errors that passed their checks, but the judge errored | never |
| `pass_rate` | `passes / valid_runs`, a fraction | no valid run |
| `pass_at_k` | Chance that `k` runs in a row all pass, a fraction | no valid run |
| `error_rate` | Errors over all runs, a fraction | no run at all |
| `mean_cost_usd` | Mean cost of a valid run, in US dollars | no valid run reported a cost |
| `mean_latency_ms` | Mean latency of a valid run, in milliseconds | no valid run has a latency |
| `mean_tool_calls` | Mean number of tool calls of a valid run | no valid run |

### `tests[].path`

A *path* is the list of tool names a run called, in order. Here every run that didn't crash
or time out counts, also one the judge couldn't grade, so these counts can differ from
`valid_runs` and `errors` above.

| Field | Meaning | `null` when |
| --- | --- | --- |
| `test_id` | The test | never |
| `top_old`, `top_new` | The most common path: `path`, `count` (runs that took it) and `share` (a fraction) | that version has no such run |
| `ops` | Steps from the old top path to the new one. Empty if a side has no runs | never |
| `ops[].op` | `"equal"`, `"delete"`, `"insert"` or `"replace"` | never |
| `ops[].tools` | The tools of the step: the new ones for `insert`, otherwise the old ones | never |
| `ops[].new_tools` | The new tools of a `replace` | any other `op` |
| `tool_rates` | Per tool, largest change first: `tool`, `old_rate`, `new_rate` (fractions of runs that called it) and `change` (new minus old). Empty if a side has no runs | never |
| `notable` | Changes worth reading, in English, most important first | never |
| `summary` | The table's "path" column, like `"skipped check_txn_status"` or `"same path"` | never |
| `old_valid`, `new_valid` | Runs that count for paths | never |
| `old_errors`, `new_errors` | Runs that crashed or timed out | never |

### `tests[].scores.old` and `.new`

| Field | Meaning |
| --- | --- |
| `passes`, `fails`, `errors` | Runs by result |
| `failed_checks` | Runs that failed each check: `tools_in_order`, `tools_not_called`, `max_tool_calls`, `args`, `reply_contains`, and `"judge"` when the judge said no. A run can fail several, so the sum can be above `fails` |

### `cost` and `judge`

| Field | Meaning | `null` when |
| --- | --- | --- |
| `cost.total_usd` | Cost of all agent runs of both versions, as reported with `record_usage`, in US dollars. Judge calls are not in it | no run reported a cost |
| `cost.simulated` | Whether the reported costs are made up: `"all"`, `"partly"` or `"none"` of the runs with a cost. `"none"` also when there is no cost | never |
| `judge.calls` | Calls made to the judge | (`judge` itself, see above) |
| `judge.cache_hits` | Answers taken from the cache instead | (the same) |
