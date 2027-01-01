# Security policy

AgentTrial handles your LLM API keys and your agents' conversations, so we take
security reports seriously.

**Please don't open a public issue for a vulnerability.** Use GitHub's
[private vulnerability reporting](https://github.com/AnshAggr1303/agenttrial/security/advisories/new)
instead. We aim to reply within 3 days.

Our defaults: the `agenttrial` command reads its own API key only from the environment;
redaction of keys in what it saves and shows is
[best effort](docs/json-report.md#keys-in-what-is-saved-and-shown); no telemetry is collected.
