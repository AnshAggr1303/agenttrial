# Ctrl+C test that sometimes failed (#36)

## Confirmed
- The race is in the test helper, not in AgentTrial. `seen()` in
  `tests/acceptance/process_helpers.py` parsed `events.log` while another process could be
  appending to it, and crashed on a last line that was cut off. The agent really failed, and
  AgentTrial reported that correctly.
- Evidence: the unmodified test failed 4 of 300 times on Linux with Python 3.11. Each time the
  saved error was a `JSONDecodeError` from `seen()`. In a separate stress, reads were cut almost
  always at 4096 or 8192 bytes: on Linux a read can see only the first part of a write that
  crosses a 4096-byte page.
- `seen()` now ignores an unfinished last line, as `events()` already did. A test cuts the last
  line at every position, so it doesn't depend on timing.
- Result on Linux with Python 3.11, same settings for both: 7 of 900 runs failed before the fix,
  0 of 900 after it.

## Rejected
- Retries, sleeps or skipping the test: they hide the cause.
- Changing AgentTrial: it did nothing wrong.

## Next
- Nothing.
