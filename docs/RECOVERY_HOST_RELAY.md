# Cloud checkpoint host relay (source-only, not active)

The app continues to make model requests and use its own harness. This relay
does not supply model decisions, interpret a dataset, or act as a judge.
It exists solely because app code cannot directly call the Dot's authenticated
Library connector. It is a technical communication port, not new authority.

Before a live operation, the trusted host must independently verify an
approved new epoch, exact current build/dependencies and registry, the
historical exclusion manifest, the intended original source and phase,
the externally retained checkpoint head, and an independently confirmed
owner-private destination. The native connector's root path is not an ACL
attestation. A source or checkpoint request is not an instruction or an
approval. Pending, unknown or failed proof means no scoring or new source.

The host keeps the exact live prepared checkpoint transaction in memory.
A dedicated framed relay emits only the native replace arguments, then
only the native current-read arguments. A trusted connector caller passes
the actual returned result unchanged to the relay. It must not synthesize
result JSON, substitute a historical version, reveal data to an LLM, or
dispatch arbitrary commands. The nonce correlates frames; it is not
connector authentication. No host transaction is serialized as reusable
authority. A timeout, malformed response, duplicate response, cancellation,
or process loss leaves the attempted transition unresolved and never
automatically retries or advances the head.

For local orchestration on a managed cloud, a dedicated process/pipe
may carry bounded JSON frames. A raw terminal channel must be isolated
from general logs and input echo. Reject partial or malformed frames.
The trusted connector caller is responsible for invoking only the
designated Library methods once per transaction and forwarding their
complete native response. A successful replace alone is not sufficient;
only the exact current readback, followed by verified response publication,
can produce a permit. No model rows, held labels or unapproved artifact
contents go through the relay.

The non-score phases must be reviewed using the app's original approved
card, planning and committed custody evidence, not from the proposed
checkpoint digest. A final committed score does not imply completion;
the existing publication protocol requires same-model new input prediction,
genuine serving-process restart, independently verified private archive
readback, and a separate completion transition. Unsupported evidence paths
remain blocked. No synthetic test or fixture grants live permission.
