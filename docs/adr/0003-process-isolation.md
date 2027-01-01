# ADR-0003: One process per version

**Status:** Accepted · **Date:** 2027-01-01

## Context
A pull request is naturally compared as two checkouts (`old/agent.py:bot` against
`new/agent.py:bot`). Both have modules with the same names, and a process has one module
per name, one environment and one current directory. Keeping them apart inside one process
gave wrong verdicts ([issue #24](https://github.com/AnshAggr1303/agenttrial/issues/24)).

## Decision
`agenttrial run` starts two child processes, one for old and one for new. They only load
the agent and make runs. The parent never imports agent code and does everything else.
It does this for two agents in one project too, also in one file: one code path, and no
guessing. The parent stays the scheduler: interleaving, the global concurrency and the budget
live there, and a child only executes the runs it is given.

### What each process has
- **Modules and `sys.path`:** its own, so relative `PYTHONPATH` entries also resolve in its
  own start directory. The child runs with `-P`, so the current directory isn't added by
  itself. It then adds the agent's directory, as today.
- **Environment:** a copy of the one the command started with. Changes stay in that child.
- **Current directory:** a file's *project root* is its nearest ancestor with `.git` or
  `pyproject.toml`. With the same root for both, both start in the command's directory, as
  today. With two roots, each starts in its own. If a file has no root and the two files
  are in different folders, exit 2 and ask for `--old-dir` and `--new-dir`, which always
  win. The directories are printed, so that a wrong guess is visible.
- **Still shared:** installed packages, `PYTHONPATH` itself, the file system, network
  services and their caches.
- **Shared project files (two roots):** a file belongs to the innermost root holding it.
  Each child lists the files of its modules after loading. Exit 2 before any call if one
  loaded a file of the other's root, if both loaded the same file that is not installed, not
  standard library and not AgentTrial, or if an installed module also exists in a root
  (`<root>/name` or `<root>/src/name`). Checked again after the runs, for late imports: then
  no verdict is given.
- **Only documented:** data files read by absolute path, code run with `exec`, shared
  databases and temp files, and dependencies that differ between the checkouts.

### Starting and talking
- **A fresh interpreter** (`sys.executable -P -m ...`), not `fork`: fork copies the parent's
  modules, is unsafe with threads and doesn't exist on Windows. `multiprocessing` with
  `spawn` hands the parent's `sys.path` to the child, which is what we want to avoid.
- **Messages are length-prefixed JSON on the child's stdin and stdout.** The parent sends
  `run`, `cancel` and `bye`; the child sends `ready` (version, module files), a `Conversation`
  per run, a heartbeat, an error, and at the end its module files again. It reads on a thread.

  | Option | Judgement |
  | --- | --- |
  | stdin and stdout pipes | **Chosen.** Standard library, all systems, EOF shows a death. |
  | Extra pipe or local socket | More setup, different on Windows. A socket others could reach. |
  | Files in the run directory | Needs polling and locks, and puts messages on disk. |

  No `pickle`: loading it can run code.
- **Agent output:** before loading, the child moves the protocol pipes to private
  descriptors, points descriptor 1 at stderr and descriptor 0 at the null device. So
  `print`, C code and subprocesses write to stderr and can't corrupt the protocol, and
  `input()` gets EOF. Agent prints therefore move from stdout to stderr.

### Scheduling stays in the parent
`_plan` yields, test by test in suite order and for each run number: old, then new (old #0,
new #0, old #1, ...). `run_all` starts the next one whenever fewer than `concurrency` runs
are active. So the *start* order alternates; runs end in any order, and pairs don't wait for
each other. Tests follow one another. The runner stays as it is, except that "make this
run" becomes a call to a child. Hence:
- One `concurrency` limit and one `max_cost_usd` for both, checked before each start. Cost
  arrives in the `Conversation`. Running runs finish, as today.
- Both children are loaded before the first run.
- The child applies `run_timeout_s` and runs sync agents on its own threads, using the
  runner's code. The parent writes every file.

An agent that blocks its event loop now stalls only its own version. The child's loop sends
a heartbeat every second; with runs active and none for `run_timeout_s + 10` seconds, the
parent kills the child.

### Ctrl+C and leftover processes
Each child starts in its own session (`start_new_session=True`), so the terminal's SIGINT
reaches **only the parent**. Children don't ignore SIGINT, because their subprocesses would
inherit that.
- **First press:** the parent stops starting runs, blocks the judge and sends `cancel`.
  Finished runs are already saved. Agents get 4 seconds to clean up, then the parent kills
  each child's process group, so that the command normally ends within 5 seconds.
- **Second press:** the parent kills both groups and exits.
- **Normal end:** `bye`, so that exit hooks (say a trace upload) run; kill after 4 seconds.
- **Crashed or hung child:** the parent kills its group, which holds its subprocesses.
- **Killed parent:** the child's reader thread gets EOF and kills its own group.
- **Can be left over:** a subprocess that starts its own session, or a child of a killed
  parent that is stuck in C code holding the GIL.

### Errors, exit codes and keys
- **Loading fails:** exit 2 with the same message as today, before any call.
- **The agent raises in a run:** an errored `Conversation`, as today.
- **A child dies** (segfault, out of memory, `os._exit`, `SystemExit` in a run, killed as
  hung): this is a runner failure (spec 004, rule 6). Stop both, keep the saved runs, say
  which version and how it ended, exit 2, no verdict. A crash never exits 1.
- **Keys** (changed 2027-01-01): verdicts never depend on redaction. A child sends the real
  conversation and its modules' real paths, with the key values it knows, also those
  `agent.py` loaded or set. The parent can't know them otherwise. They cross only the private
  pipe between the two processes, never arguments, and the parent keeps them in memory only.
  It scores, compares and checks for shared files with the real data, and redacts what it
  saves or prints (best effort, see
  [json-report.md](../json-report.md#keys-in-what-is-saved-and-shown)). Error messages and
  the version string are redacted in the child already. The agent's own stderr passes through
  unfiltered. The judge sees the real conversation and
  uses the key of the command's environment, as before.

  At first a child redacted everything it sent. Then a key whose value is an ordinary word
  (`POSTGRES_PASSWORD=password`) changed tool names, replies and paths before they were scored,
  and a real regression came out as `NO_CHANGE`.
- **Judge cache:** an entry is named by a hash of its input and holds only whether the run
  passed. The judge's reason may quote the conversation or a key, so it is not stored.

### What doesn't change
Judge calls, scoring, verdicts, path diff and reports stay in the parent. The public
`run_suite` keeps its signature and runs in one process: it takes objects that are already
loaded. Two agents in one project keep their references and results, but no longer share
module-level state (a cache, a rate limiter), and a file that holds both is run twice.

### Windows and cost
Windows uses the same pipes, with `CREATE_NEW_PROCESS_GROUP` so that Ctrl+C reaches only
the parent. Killing a child there does not kill its subprocesses; that needs a Job Object
(through `ctypes`, no new dependency). None of this has been tried on Windows.

Each child is a new interpreter: `import agenttrial` took about 0.2 s on a Mac with Python
3.14 (25 ms for an empty one), plus the agent's imports. The two load side by side. Memory
is used twice. Both costs are small next to the model calls.

## Alternatives
- **Isolation inside one process** (unloading modules). Rejected: tried, and two reviews
  found false and missed regressions (issue #24).
- **Subinterpreters.** Rejected: they need Python 3.14 in the standard library (we support
  3.11), the current directory is shared, and `pydantic_core` can't be imported in one.
- **One process per run.** Rejected: it pays the start-up for every run and loses the
  agent's warm caches and clients, which it has in production.
- **Containers.** Rejected: they need Docker on every laptop and CI runner.

## Consequences
The CLI's module unloading and its two-checkout refusal go away, and `docs/ci.md` shows two
checkouts again. We now own a small protocol and process cleanup, and debuggers need to
follow child processes. Verdict rules and stored formats don't change.

## Settled questions
- Two agents in one project, also in one file, run in two children as well. They no longer
  share caches or rate limiters.
- What an agent prints goes to stderr, as stdout carries the protocol.
- After Ctrl+C agents get 4 seconds to clean up in the CLI, so that it ends within 5.
  `run_suite` keeps its 5 seconds (spec 004, rule 8).
- A dead child stops the command; it is not restarted.
- A copy without `.git` or `pyproject.toml` inside the project counts as that project. The
  directories are printed, `--old-dir` and `--new-dir` override them, and `docs/ci.md` says so.
- There is no override for the shared-file refusal until a real case needs it.
- Settled while writing the tests:
  - A file without a project root uses the directory given for its version as its root in the
    shared-file check. Without a root and with only one of the two flags, exit 2 asks for the
    other one.
  - `--old-dir` and `--new-dir` only set where a version starts. Module references are still
    looked up from the command's directory, or from the config's if they are written there.
  - "An installed module also exists in a root" counts only modules that the agent loaded, not
    AgentTrial and what it had loaded itself, and only `name.py` or a folder that holds Python
    files. A `yaml/` folder of settings is no conflict.
  - Ctrl+C wins over a late shared import: exit 130. If the shared file is known by then, the
    message is printed and no verdict is given.
  - Any exception while loading, also `KeyboardInterrupt` raised by the file, is exit 2.
  - Saved conversations are redacted too, with the keys known when they are saved. What
    redaction covers and leaves out is listed in
    [json-report.md](../json-report.md#keys-in-what-is-saved-and-shown).
  - Only text that isn't ours is redacted: not field names, labels or other fixed words of a
    report, or `POSTGRES_PASSWORD=errors` would break the file.
  - Two version strings that differ only in a key value count as equal: exit 2.
  - The start directories are printed once loading has ended, well or not, so that a key that
    `agent.py` loaded is hidden there too.
  - Loading may take 5 minutes per version. After that the command stops both and exits 2, or
    an agent file that never returns would hang a CI job.
  - An import finder installed in the command's own process doesn't reach the children.
- Later: a Windows Job Object, and a separate Python environment per checkout.
