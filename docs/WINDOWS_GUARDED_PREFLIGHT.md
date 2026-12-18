# Windows guarded prerequisites, isolated QA

This QA carrier starts from the released feature commit, not a product or transport
candidate. It requires an approved push to the exact `qa/windows-guarded-preflight-verdict`
ref. It does not run on PRs, tags, scheduled wakes, or other pushes. The existing
broad Windows workflow skips only pushes to the dedicated preflight branches. Do not merge the
carrier or treat a green run as a production release gate.

The workflow uses GitHub-hosted Windows Server 2025 x64 (the image is maintained by
GitHub), checkout pinned by action SHA, and Astral's Windows x64 CPython 3.11.14
and 3.12.16 install archives with fixed SHA-256. The minimal versions in the
workflow's QA wheel lock match the desktop constraints. Only the enumerated
Windows x64 and universal wheels can be downloaded, each from its fixed PyPI file
URL and subject to its expected SHA-256. No source builds, editable app install,
package indexes, credential reads, user workspace, model provider, or live data.
The workflow uses read-only repository checkout with credentials not persisted.

| Result | Interpretation |
| --- | --- |
| Exact Python failed | Setup did not give the intended runtime. This is not an ACL, backend, or model result. |
| NTFS check passed | The fresh local temp fixture has the expected file owner and directory DACL on this exact Windows build. An existing mailbox record was replaced with the intended regular file, with unchanged permissions boundary. The Win32 pathname observation is test-only; it is not a production handle or race-safety check. |
| NTFS check failed | The necessary local NTFS/owner/permissions/replacement behavior was not confirmed. Keep any future transport gated rather than substituting POSIX mode or dropping the Windows check. |

The original hosted run reached the file replacement checks but PowerShell never
delivered the ACL observation within its 20-second subprocess limit. v2 replaces
the whole shell path with a fixed Python child that only reads Win32 security
metadata and cleans up its own fixture. The parent enforces a 30-second limit
and reports the last recognized phase (Python startup, synthetic replacement,
native bind, volume, token, each fixed object, ACL verification, cleanup). A
missing phase distinguishes a timeout while observing an object from a verdict
on its ACL. Passing requires a complete ordered record and a zero process
exit; a crash, unknown output, partial result, or timeout is not a pass. The ACL
allowlist and owner check are unchanged.

If the observer reaches the last object but verification rejects it, this carrier
reports only the first failing rule and a fixed synthetic fixture label (run,
mailbox, project, or mailbox record). `owner-default-token` means the observed
owner did not equal the process user but did equal the token's separate Windows
default owner; it is still a failure. The CPython mkdir DACL does not explicitly
set the object owner. No identity, rights masks, paths, or arbitrary child output
are reported. If there is no known verdict, keep the existing failure closed.

| Wheels failed | Exact dependencies were not installed. The guarded inventory step is not run. |
| Guarded imports passed | Unmodified stock code spawned a guarded Windows Job Object child and loaded the three fixed libraries in it. It did not execute a model or exercise the Studio UI or Dot transport. |
| Guarded imports failed | The stock runtime did not establish readiness on that runner (startup/Job Object or one or more imports). This is not evidence that the user's Windows desktop fails, nor a reason to disable guarding. |

Run logs/step summary hold only status, public dependency/interpreter identifiers,
and diagnostic categories. No workflow artifacts or caches; no raw ACLs, SIDs,
private paths, runtime prompts, or reports are printed by the probe. A passing
run does not demonstrate an installed Windows app, user authorization, Dot usage,
a protected fit, or any official evaluation.
