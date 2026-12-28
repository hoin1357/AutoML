# Recovery score checkpoint evidence (source-only)

A new recovery epoch is distinct from the lost original ledger. It may be
activated only after the owner authorizes that epoch, historical exclusions
are pinned, and independent durable checkpoint scope is verified. This
document is not activation, an authorization or evidence of an actual run.

For a marked recovery app, the existing model-design roles still own the
experiment, selection and freeze decision. The app validates the technical
scope, derives an exact grant from the existing role chain and frozen
artifact, and emits a metadata-only, exclusive score attestation before
requesting the external Confirmation or Final spend. No holdout rows,
labels, model bytes or role response bodies are copied into the attestation.
An independent host reads the app's current evidence and reconstructs the
typed scope and grant from the original records, rather than trusting the
checkpoint request. The score request schema differs from Stage17; older
operators cannot interpret a new score request as their old protocol.

The host must verify its current pinned scope and the independent journal
head before CAS, recheck the app evidence and cancellation state at dispatch,
and compare complete current readback. The original external journal records
the native phase-spend evidence digest, not the entire attestation sidecar.
The child independently validates the exact artifact/grant/phase projection
and durable phase acknowledgement before local reservation or protected
evaluation. Final additionally requires the exact committed Confirmation
receipt and explicit role decision. Publication and successful new-input
prediction/restart remain separate from final score commitment.

An uncertain external checkpoint is spent/unresolved until independently
reconciled; no retry or new source while pending. The generic fixture
checkpoint service is not the actual connector host. Historical data must
not be re-acquired to reconstruct receipts. Unmarked pre-recovery pathways
retain their own prior semantics. Tests use invented data and do not
establish runtime provider identity, current private Library ACL, actual
independent storage or operational readiness.
