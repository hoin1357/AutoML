# One synthetic ciphertext round trip on GitHub Actions

This is a **communications test only**. The workflow never opens Studio, runs any dataset or model, contacts a model provider, or creates a report. The GitHub repository and artifacts are public; the only uploaded member, and the only returned fixture file, are ciphertext. This is not an official app test or a completed dataset.

## Prepare one reviewed candidate

1. Start one local host process from this exact source and keep its stdin open: `node scripts/hosted_dot_fixture.mjs host`. In a tool PTY, retain that process/session ID. It prints one JSON line with `config`, containing only a nonce, expiry, and the host's two public keys. Never re-run the host while expecting the same job; the private keys and one-use binding only live in that process and are never printed or written.
2. Save **only the `config` object** as `.github/dot-relay-smoke.public.json`. Include it and the reviewed code in **one push** to the exact approved ref `ci/automl-hosted-dot-fixture` on `hoin1357/AutoML`. Do not put tokens, private keys, source data, or actual prompts in that file. The workflow requires this repo, branch, path change, push event, and first run attempt. Do not use rerun, fork, or main.
3. Use the exact pushed head SHA to find the workflow run with GitHub's commit-run connector for `push`. Confirm workflow path/name, head repo/branch/SHA, run ID, and attempt 1. The one expected artifact name is `dot-<public nonce>-a1-1`. The artifact is uploaded before the runner starts its bounded (4-minute) downlink poll. The workflow itself has a 6-minute limit.

## While the expected run is active

1. List artifacts for **that run ID** and download only the exact name. Materialize the ZIP locally; do not open it as a prompt or blindly unpack it. Use GitHub's artifact ZIP digest (from the artifact record, not a digest supplied by the logical packet):
   `python scripts/unpack_hosted_dot_fixture.py /verified/fixture.zip sha256:<GitHub-digest>`
   The helper validates archive bytes and a single bounded encrypted member, then prints that member as Base64. If the run, digest, exact member or active-run connector download cannot be verified, **stop**; the job will time out without a model call.
2. Send a single newline-terminated JSON object to the retained host's stdin. Its values are matched against the GitHub source; the ciphertext member digest below is computed separately from the decoded Base64, not copied from GitHub’s ZIP digest:
   ```json
   {"receipt":{"repository":"hoin1357/AutoML","workflow":"hosted-dot-fixture.yml","branch":"ci/automl-hosted-dot-fixture","event":"push","commit":"<exact pushed SHA>","runId":123,"attempt":1,"name":"dot-<nonce>-a1-1","archiveSha256":"<64 hex from GitHub>","envelopeSha256":"<SHA-256 hex of decoded marker ciphertext>"},"envelopeBase64":"<single encrypted member bytes in Base64>"}
   ```
   The host binds the keys to that run only, opens only the fixed synthetic fixture, and returns `{path, ref, content}` once. `content` is the signed encrypted reply, not plaintext. A healthy host never prints a prompt, model reply, private key or account data.
3. In the **same approved branch** create the new file at the returned path using `content` as the exact UTF-8 contents. Do not update or replay it. That path is under `.github/dot-relay-fixture-inbox/`, not the trigger config path, so it does not start another workflow. The runner uses its read-only job token to read only this fixed GitHub path, then a separate local process verifies the signature and ciphertext using its in-memory ephemeral key. The sole success message is `Verified one synthetic ciphertext round trip; no model was called.`
4. Record the verified run SHA, artifact ZIP digest, outcome, and that it was a fixture. Verify no output except the ciphertext artifact and sanitized status. Any failure is a blocked route, not permission to restart or enable a real model. Actual Studio integration still requires a same-job upload sidecar and separately approved routing/controls.

The bare Node 24 codec and local carrier are offline-testable with `node --test tests/qa/hosted_dot_{envelope,fixture}.test.mjs`. The fixture workflow uses least-privilege contents read and SHA-pinned checkout/setup/upload steps. The path filter, branch/commit/run/attempt/expiry, one envelope per direction, bounded size and signature gates are independent. Secrets never enter workflow YAML or its public fixture config. Background runner private keys remain in memory, and its logs are suppressed. Polling uses ordinary GitHub read permissions and does not require an inbound server.
