# Reviewing test changes under `tools/linter/adapters`

## Requirements for the test linter

- Conditions:
  - `test_linter.py`
  - **Or** `test_linter_allowlist.yaml`
- Rules:
  - **`refactor_required` must only shrink**: only PRs whose explicit purpose
    is updating this section (e.g. regeneration) may add entries; adding
    entries in any other PR is not allowed.
  - **`skip_refactoring` must not grow**: its entries are permanent
    exemptions, so adding one needs a stated reason why the file will never
    be migrated.
