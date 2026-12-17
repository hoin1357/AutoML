# AutoML grouped preview CI

A push to `feature/llm-owned-decisions` runs GitHub's hosted workflow
`Windows contracts` even when the development PC is off. The focused
**Grouped preview** checks run independently of the existing full Windows
matrix: the Linux job tests source reservations and approval/preview contracts,
and the Windows job runs the real Studio HTTP server and worker with a
scripted synthetic role. A failure in a focused check fails that matrix entry.
A legacy/full-matrix failure still fails the full workflow and must be
investigated separately.

Open **Actions → Windows contracts**, select the run for the branch and
check its commit SHA before interpreting the results. If you have permission,
you can rerun a recorded workflow from that run's menu without another code
commit. The workflow declares `workflow_dispatch`, but GitHub determines
manual-event availability from the default branch. Do not assume the Run
workflow button is available for the feature-only revision; the verified
trigger design is the feature-branch push.

The focused check uses a read-only repository token without persisted checkout
credentials, pinned checkout/Python setup actions, and disposable GitHub runners.
The HTTP probe generates all inputs in its own temporary directory, filters out
inherited provider settings in the child process, and uses a temporary ledger.
No provider key, user data, external scoring, artifact upload, or deployment is
required. A passing run proves the scripted preview path, not a real LLM call,
a Windows installer check, independent scoring, or production readiness.
GitHub runners still need network access to install dependencies.

Local reproduction from a trusted checkout with Python 3.11:

```text
python -m pip install -e ".[dev,api,model-lab,studio]" "httpx>=0.27,<1"
python -m pytest -q tests/local/test_composite_unit_preview.py tests/local/test_grouped_source_ledger.py tests/local/test_studio_composite_contract.py tests/local/test_studio_grouped_preview.py
python tests/qa/studio_composite_probe.py --expect candidate
```
