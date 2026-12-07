# Reviewing test changes under `tools/linter/adapters`

## Requirements for the test linter

- Conditions:
  - `test_linter.py`
  - **Or** `test_linter_allowlist.json`
- Rules:
  - **`refactor_required` in `test_linter_allowlist.json` must only shrink**: only
    PRs whose explicit purpose is updating this section (e.g. regeneration) may
    add entries; adding entries in any other PR is not allowed.
  - **`refactor_exempt` in `test_linter_allowlist.json` must not grow**: entries
    represent files that are not expected to be refactored. Adding a new entry
    requires an explicit, compelling reason documented in the PR explaining why
    the file will never be migrated.
