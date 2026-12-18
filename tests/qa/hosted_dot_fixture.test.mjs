import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { prepareRoot, sha256hex } from "../../scripts/hosted_dot_envelope.mjs";
import { answerFixture, BRANCH, configFor, FILE, inboxPath, pollInbox, REPO,
  runFixture, scopeForEnv } from "../../scripts/hosted_dot_fixture.mjs";

const env = { GITHUB_REPOSITORY: REPO, GITHUB_EVENT_NAME: "push", GITHUB_REF: `refs/heads/${BRANCH}`,
  GITHUB_RUN_ATTEMPT: "1", GITHUB_RUN_ID: "203", GITHUB_SHA: "c".repeat(40) };
const launchNonce = "d".repeat(32);
const fixture = () => {
  const host = prepareRoot(launchNonce);
  const config = configFor(host.pinned, launchNonce, Date.now() + 30_000);
  return { host, config, scope: scopeForEnv(config, env) };
};

test("reject forks, main, other branches, PR, run attempts and malformed ids", () => {
  const { config } = fixture();
  for (const delta of [{ GITHUB_REPOSITORY: "another/AutoML" }, { GITHUB_EVENT_NAME: "pull_request" },
    { GITHUB_REF: "refs/heads/main" }, { GITHUB_RUN_ATTEMPT: "2" }, { GITHUB_RUN_ID: "1e2" }]) {
    assert.throws(() => scopeForEnv(config, { ...env, ...delta }));
  }
  assert.throws(() => scopeForEnv({ ...config, nonce: "../unexpected" }, env));
  assert.throws(() => scopeForEnv({ ...config, expiresAt: Date.now() - 1 }, env));
});

test("runner, host and read-only inbox complete one synthetic turn; fetch wire is mock only", async t => {
  const { host, config, scope } = fixture();
  const dir = mkdtempSync(join(tmpdir(), "automl-action-fixture-"));
  try {
    const runner = runFixture(dir, scope, config.pinned, 1_500);
    const encrypted = readFileSync(join(dir, FILE));
    const name = readFileSync(join(dir, "artifact-name"), "utf8");
    assert.ok(!encrypted.includes(Buffer.from("Synthetic carrier fixture")));
    const receipt = { repository: REPO, workflow: "hosted-dot-fixture.yml", branch: BRANCH,
      event: "push", attempt: 1, commit: env.GITHUB_SHA, runId: 203, name,
      archiveSha256: "e".repeat(64), envelopeSha256: sha256hex(encrypted) };
    assert.throws(() => answerFixture(host, config, { ...receipt, branch: "main" }, encrypted));
    const returned = answerFixture(host, config, receipt, encrypted);
    assert.equal(returned.path, inboxPath(scope));
    assert.equal(returned.ref, BRANCH);
    assert.ok(!returned.content.includes("synthetic-carrier-fixture-only"));
    assert.throws(() => answerFixture(host, config, receipt, encrypted));
    const api = t.mock.method(globalThis, "fetch", async (url, options) => {
      assert.equal(url.origin, "https://api.github.com");
      assert.equal(url.pathname, `/repos/${REPO}/contents/${returned.path}`);
      assert.equal(url.searchParams.get("ref"), BRANCH);
      assert.equal(options.headers.Authorization, "Bearer test-read-token");
      assert.equal(options.redirect, "error");
      const binary = Buffer.from(returned.content);
      return Response.json({ type: "file", encoding: "base64", size: binary.length, content: binary.toString("base64") });
    });
    await pollInbox(dir, scope, "test-read-token");
    await runner;
    assert.equal(api.mock.calls.length, 1);
    assert.equal(readFileSync(join(dir, "carrier-verdict"), "utf8"), "verified\n");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
