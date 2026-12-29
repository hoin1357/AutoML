# Serving-process and prediction evidence (source-only)

A completed recovery epoch requires more than a committed Final score.
After the original app returns the retained model's report, a separately
justified new label-free input may be submitted to that exact model. Preserve
the exact digest of the submitted bytes (not only a derived feature table,
a filename, or the report output) in the new prediction record. The original
input is externally pinned; a record self-digest is not proof by itself.
A pre-existing legacy prediction remains readable but cannot be promoted
into this new provenance claim. Do not resubmit a prediction after restart.

The independently trusted host supervisor must own the original serving
process from launch. A later random boot ID, copied process record, helper
process or TestClient does not establish that the original serving process
exited. Check the original live identity and exact current source, build,
dependencies, registry/store identities and final-committed head, then
wait for the owned process to actually exit. Start a distinct serving
process pinned to those same immutable authorities in a strictly
publication-only mode. That mode must not expose admission, upload,
training, evaluation, prediction, configuration, cleanup or mutation routes.
Read only the exact previously saved report/template/prediction and same
frozen model. A failed or unverified restart means no completed transition.

These are technical provenance checks only. They do not choose a model,
objective, dataset, research method, or result on behalf of the app's LLM.
The independent source/input origin, external current head, owner-private
scope and complete archive readback are separate requirements. Never
enable a real epoch based on synthetic process tests. No automatic
reacquisition, rescore, or creation of historical receipts is allowed.
