# Fixed-development same-case QA, synthetic only

This branch does **not** schedule or imply a native check on GitHub Actions. The
ordinary Windows contracts workflow is unchanged. The native gate needs the
specifically reviewed pinned Windows Ed25519 runtime, local guarded learner,
and an isolated operator-managed checkout; absent or different prerequisites
fail closed. Do not install a fallback or relax the Node binary or learner guard.

**Review branch only. Do not merge, deploy, or resume existing Studio projects
on this checkout.** Studio hashes all package Python files for its resume
contract, so even inactive additions change the build fingerprint.

Review the exact checkout and its app/fixture SHA-256 fingerprints independently.
Run from a separate Windows QA checkout with its preapproved isolated Python:

```powershell
python -I -B tests/qa/fixed_development_same_case_native.py --run-synthetic-only --new-fixture-dir <unused-absolute-QA-directory> --expected-app-build-sha256 <reviewed-build-sha256> --expected-fixture-sha256 <reviewed-fixture-sha256>
```

The gate accepts no data, model/endpoint, key, or production settings arguments.
It generates its own 45 synthetic rows, stages input, exercises three app-authored
roles with **scripted** replies, then checks separately signed **fixture** authority.
Two actual guarded candidates run once on the same fixed 36/9 development split.
The pass marker requires the real guarded subprocess and the synthetic metric
checks. An unsigned or mis-signed scope, staging-only rights, stale planning
generation, or replay is rejected. No human consent, actual provider call,
real-data run, model/prediction artifact, or official evaluation is implied.

The portable unit suite uses synthetic fixtures and does not attest the Windows
guard. Its signature cases use the optional Python `cryptography` fixture
dependency (and explicitly skip if absent), never the machine-pinned Node
backend, even when pytest runs on Windows:

```bash
python -m pytest -q tests/local/test_studio_predefined_development_plan.py tests/local/test_fixed_development_multiclass.py tests/local/test_fixed_development_synthetic_signed_case.py tests/local/test_fixed_development_signed_same_case.py
```

Keep operational receipts in private workspaces. Do not publish signed materials,
local identifiers, source subsets, model messages, or observed data.
