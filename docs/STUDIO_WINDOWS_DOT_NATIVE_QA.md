# Windows Dot-only Studio: native smoke

The dedicated development runner now supports a **new, nonexistent path on a
local fixed NTFS volume**. It creates a protected DACL and explicit owner from
the actual process TokenUser. A Windows default token owner can be a group.
That value is never accepted in place of the user. This is not protection from
the same account or a local administrator.

A pinned directory chain cannot be replaced or redirected while in use. Dot
control/claim/reply records use a protected explicit owner and DACL from the
moment the temp file is created, then atomically replace the verified
destination. Regular-file reads use the verified nonfollowing handle. Existing
ACLs, links/junctions, network paths, and mismatched ownership are not repaired
or adopted. A Windows path/permissions failure stops the run.

The in-process Studio page is loopback only and uses per-run launch/session
keys. The Dot-only app does not load ordinary provider credentials/settings and
does not expose provider settings writes, separate projects, deletion, resume,
prediction, or final evaluation. Normal Studio startup and the regular
metered-provider controls are unchanged. Only local trusted relay code sees
the exact app request bytes once, via `claim_envelope`; no shell bootstrap or
launch token is emitted to Windows stdout. A remote relay needs independent
authenticated transport, not a public pathname, raw artifact, or provider key.

If authorized, push the code-only smoke candidate to
`qa/windows-dot-studio-native`, not to main or the feature branch. The smoke
uses hosted x64 Windows Server 2025 and both pinned Python releases. It checks:

- actual NTFS owner/DACL, pinned rename rejection, default-created record
  rejection, and explicit optional record overwrite;
- original Windows guarded worker library inventory;
- real Studio loopback, exact app-generated first request and single claim,
  safe cancellation and rejection of a late reply, no model or final score.

The input is synthetic. Runtime invokes no LLM and sends no reply. There are no
raw logs, request bytes, keys, receipts, user data, or output artifacts. A passing
smoke is not an active Dot relay, model fit, client-desktop result or completed
AutoML dataset. No score is issued.
