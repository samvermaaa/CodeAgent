# Security

Please report vulnerabilities privately through
[GitHub security advisories](https://github.com/samvermaaa/CodeAgent/security/advisories/new), not in a public issue.

What the code is meant to guarantee:

- Files outside the repo, ignored files and secret files (`.env`, keys, credentials) are never indexed or shown to a model.
- A hosted server reads only allow-listed git hosts and never local folders (`ALLOW_LOCAL_PATHS=0`).
- A caller's model key is used for that request only. A caller's OpenAI key goes to api.openai.com only.
- Repository text is untrusted. The tools are read-only, so text in a repo can at worst mislead an answer.

Known limits: a verdict comes from a language model and can be wrong. The rate limiter counts per process.
Code sent to a hosted model leaves your machine; use a local OpenAI-compatible endpoint to avoid that.
