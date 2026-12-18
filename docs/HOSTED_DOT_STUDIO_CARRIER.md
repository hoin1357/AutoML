# Hosted Studio Search: bounded Dot ciphertext relay

This carrier is not an autonomous workflow, a native Codex identity receipt, a provider-usage meter, a sealed Holdout, or an official dataset pass. A trusted operator attests the exact approved run and routes each exact app request to the expressly selected Dot worker. The app owns its original role messages/schema and applies its existing execution policy. The LLM owns experiment choices. Do not substitute fixture responses or an external author for the live role worker.

GitHub objects are public ciphertext. Keys remain in process memory. The Windows Studio worker does not receive GitHub, artifact-runtime or provider credentials in its environment. This protocol does not isolate hostile programs that already run as the same Windows user: use the reviewed checkout and stock execution guards. The first exact repo/ref/workflow attempt only is accepted. The launch nonce, project/run, sequence, exact request digest, encrypted digest, time/byte limits and pinned root signature are checked. No retries or restarts. Runtime usage and actual provider execution identity remain unknown. An app report boolean conveys provisional report existence, not score. No source data, report, model or plaintext goes into artifacts, history, or workflow logs.

## Workflow setup

Use the exact verified Windows setup and scripts/hosted_dot_studio_worker.py entrypoint. Before the local JavaScript action, install its integrity-locked official toolkit with:

    npm ci --prefix .github/actions/hosted-dot-studio --ignore-scripts --no-audit --no-fund

The action's inputs are python, source and work-dir. Set the read-only GitHub job token on that action step only, not as workflow/job/app env. Set the job timeout. The workflow hosted-dot-studio.yml on ci/automl-hosted-dot-studio must listen to push of only .github/dot-relay-studio.public.json; encrypted inbox writes must not start another run. Do not enable a pull_request, alternative source path, provider, or official evaluation.

## Operator

1. On the authorized root computer, create new 0700 private directory. Start polling host on a private bidirectional stdin:

       node scripts/hosted_dot_studio_host.mjs PRIVATE_DIR MAX_CALLS MAX_SECONDS [MAX_OPERATOR_REPLIES]

   Keep its process alive. Save only the inner printed config into .github/dot-relay-studio.public.json on ci/automl-hosted-dot-studio together with the reviewed workflow. Private keys are never printed or written. Do not re-use one expired launch.
2. Independently verify the expected repository, workflow, head commit, push ref, first attempt and exact run through GitHub. For turn N, download only artifact dot-<nonce>-a1-<N> of that run. Use the official artifact ZIP SHA-256:

       python scripts/unpack_hosted_dot_studio.py ARCHIVE OFFICIAL_ZIP_SHA256 PRIVATE_DIR N

   This creates private out-N.cipher once and prints the member SHA-256, distinct from the archive hash.
3. Put one JSON line on the host stdin, substitute independently verified details:

       {"op":"open","receipt":{"repository":"hoin1357/AutoML","workflow":"hosted-dot-studio.yml","branch":"ci/automl-hosted-dot-studio","event":"push","commit":"<exact host-reviewed head>","runId":123,"attempt":1,"name":"<artifact name>","archiveSha256":"<official ZIP SHA>","envelopeSha256":"<member SHA>"}}

   The host creates mode 0600 request-N.raw once, and prints only an allowed role, app-request digest, deadline and private locations. Pass exactly that original approved app packet to the approved Dot role worker through a private file. Do not add study directions or fabricate usage.
4. Save only the live role worker's original reply to private mode 0600 response-N.raw and send {"op":"reply","seq":N} before the deadline. The host prints the signed ciphertext, exact ref and one immutable inbox path. Create just that one file. Do not overwrite it and do not log or post plaintext. Repeat only for the next distinct app-generated request if still valid. Use {"op":"stop"} when finished. An expired, rejected or unverifiable turn ends the run.


## Optional operator decision (not an LLM turn)

The fourth host argument defaults to 0. Set it to **1** only for an explicitly authorized
human or delegated operator in this development run. Approval never comes from a model.
If the private host prints kind=operator-offer, keep the app's private raw offer separate
from LLM work. Inspect the exact current offer, its turn and digest. Confirm it matches
the user's approved goal, public source, spending and evaluation limits. If scope is
different or uncertain, stop or obtain the user's decision; the relay cannot approve it.

Once the human/delegate decides, send this line to the private host; it does not accept a
raw model reply in this lane:

    {"op":"operator-decision","seq":2,"offerSha256":"<exact offer SHA>","choice":"accept"}

Only accept or decline, with approval bound to that precise run, project, turn and original
offer bytes. The caller's normal authenticated Studio reply route must independently
recheck the still-current turn and offer before submitting the single approved choice.
No second hosted operator event can be used. Do not sign new terms from previous turns.

Terminal evidence, when observed, is limited to a report digest and byte count, boolean
selected candidate and holdout_scored=false, and the number of verified completed search fits
and folds (nullable if unverified). Report contents and source or prompt data are never emitted.
