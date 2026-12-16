# CHANGELOG.md

`CHANGELOG.md` lives at the repository root and follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Newest release first.

- Keep the Keep a Changelog header at the top. Add an `## [Unreleased]` section only while there is unreleased work.
- Each release is a `## [X.Y.Z] - YYYY-MM-DD` heading (no date until it is tagged).
- **One line per release.** Under each heading, a single sentence that says what changed for the user. No bullet lists, no Added/Changed/Fixed sub-sections, no multi-line entries.
- Describe the effect, not the commits: "Adds voice replies over Telegram and halves peak RAM", not "refactor serve.py; fix tests; bump deps".
- When tagging, move the `[Unreleased]` line under a new version heading with the date, and bump `version` in `pyproject.toml` and `__version__` in `gravity/__init__.py`.
- English, neutral and professional: no personal names, machines or first-person notes.

Example:

```markdown
## [Unreleased]

## [0.0.2] - 2026-12-20

Conversation data can now be written by Mistral Vibe when other providers are rate-limited.
```
