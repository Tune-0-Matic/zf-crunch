# QA sweep

`QA_SHEET.csv` holds the findings of the 2026-12-12 QA sweep and their status. The sweep had three parts:

- **Static analysis:** ruff (`F`, `B`, `E9` rules).
- **Malformed-input fuzzing:** `qa/fuzz.py` loads 335 broken files through all five importers
  (glb, gltf, fbx, obj, blend). Each of the 5 source files gets 7 truncations and 60 random byte-flip
  mutations (fixed seed). A case passes if the importer returns or raises `ValueError` within 2 s and 500 MB.
- **CLI boundary probing:** out-of-range and malformed arguments, unmatched globs, output-path collisions.

A finding is marked `Fixed` only when its fix is committed (`Fix_Commit`) and its check in
`Regression_Test` passed on `Verified_Date`. Everything else is `Open`, with the reason in `Test_Result`.

## Re-running it

From the repo root, with the dev requirements installed:

```
.venv/Scripts/python -m pytest -q tests/test_qa_regressions.py   # regression tests for the findings
.venv/Scripts/python -m pytest -q                               # default suite
.venv/Scripts/python qa/fuzz.py                                 # fuzz harness, exit 1 if any case fails
uvx ruff check --select F,B,E9 --ignore B905 .
```

`qa/fuzz.py` writes its cases to a temporary folder and deletes it afterwards. The .blend source comes
from `test_assets/blend/keypad_504/`, which is git-ignored. Without it the harness skips the .blend cases,
says so, and runs **268 cases instead of 335**.

## Summary (from QA_SHEET.csv, verified 2026-12-13)

| Priority | Findings | Fixed | Open |
|----------|---------:|------:|-----:|
| P1       | 2        | 2     | 0    |
| P2       | 5        | 5     | 0    |
| P3       | 13       | 12    | 1    |
| **Total**| **20**   | **19**| **1**|

Open: QA-20 (unsaved-changes prompt, deferred as a new feature).

Re-run on 2026-12-13: default suite 190 passed, 1 skipped; `pytest -m slow` 8 passed, 1 skipped;
27 regression tests passed; `qa/fuzz.py` 335 cases, 0 problems (268 cases, 0 problems without the .blend asset).
