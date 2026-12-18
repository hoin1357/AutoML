import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { Readable } from "node:stream";
import test from "node:test";
import { BRANCH, REPO, WORKFLOW, createCarrier, githubInbox, scopeForEnv, toolkitUploader }
  from "../../scripts/hosted_dot_studio_carrier.mjs";
import { prepareRoot, sha256hex } from "../../scripts/hosted_dot_envelope.mjs";
import { rootHost } from "../../scripts/hosted_dot_studio_host.mjs";
import { frames, workerEnv } from "../../.github/actions/hosted-dot-studio/index.mjs";

function fixture(maxOperatorReplies = 0) {
  const nonce = "a".repeat(32);
  const prepared = prepareRoot(nonce);
  const config = { version: "hosted-dot-studio.v1", nonce, expiresAt: Date.now() + 60000,
    maxCalls: 2, maxOperatorReplies, maxSeconds: 30, pinned: prepared.pinned };
  const env = { GITHUB_REPOSITORY: REPO, GITHUB_EVENT_NAME: "push", GITHUB_REF: `refs/heads/${BRANCH}`,
    GITHUB_WORKFLOW_REF: `${REPO}/.github/workflows/${WORKFLOW}@refs/heads/${BRANCH}`,
    GITHUB_RUN_ID: "241123", GITHUB_RUN_ATTEMPT: "1", GITHUB_SHA: "b".repeat(40) };
  const scope = scopeForEnv(config, env);
  return { config, scope, env, host: rootHost(config, prepared) };
}

function app(i, deadline, changes = {}) {
  const payload = { ticket: String(i).repeat(32), model: "gpt-6.2-astra", effort: "ultra", project_id: "c".repeat(32),
    messages: [["system", "원문 — 앱 역할"], ["user", "Exact request 유니코드 \n spacing"]],
    schema_json: '{ "type":"object" }', expires_at: deadline / 1000, requested_max_output_tokens: null,
    role: i === 1 ? "consultation" : "model_design", schema_name: i === 1 ? "ConsultationStep" : "CandidateDesignTurn",
    ...changes };
  const raw = Buffer.from(JSON.stringify(payload, null, 1) + "\n");
  return { raw, frame: { op: "turn", ticket: payload.ticket, requestSha256: sha256hex(raw), expiresAt: deadline,
    requestBase64: raw.toString("base64") } };
}

function evidence(scope, name, blob, changes = {}) {
  return { repository: REPO, branch: BRANCH, event: "push", attempt: 1, workflow: WORKFLOW,
    commit: scope.commit, runId: scope.runId, name, archiveSha256: "d".repeat(64), envelopeSha256: sha256hex(blob),
    ...changes };
}
const cancel = new AbortController();

test("two exact app-originated turns, sanitized terminal evidence, no more dispatch", async () => {
  const { config, scope, host } = fixture();
  const entries = new Map();
  const captured = [];
  let send;
  const carrier = createCarrier(config, scope, {
    upload: toolkitUploader({ async uploadArtifact(name, paths, folder, flags) {
      assert.deepEqual(flags, { retentionDays: 1, compressionLevel: 0 });
      assert.equal(paths.length, 1);
      const ciphertext = await readFile(paths[0]);
      assert(!ciphertext.includes(Buffer.from("Exact request")));
      captured.push(ciphertext);
      const opened = host.open(evidence(scope, name, ciphertext), ciphertext);
      assert.deepEqual(opened.raw, send.raw);
      const result = host.reply(opened.seq, Buffer.from('{"answer":"model fixture only"}\n'));
      entries.set(opened.seq, Buffer.from(result.content));
      return { id: opened.seq, digest: "e".repeat(64) };
    } }),
    readInbox: async seq => entries.get(seq),
  });
  for (const i of [1, 2]) {
    send = app(i, Date.now() + 15000);
    const reply = await carrier.turn(send.frame, cancel.signal);
    assert.equal(reply.requestSha256, sha256hex(send.raw));
    assert.equal(Buffer.from(reply.responseBase64, "base64").toString(), '{"answer":"model fixture only"}\n');
  }
  assert.equal(captured.length, 2);
  assert.deepEqual(carrier.finish({ op: "finish", calls: 2, operatorReplies: 0, evidence: null, status: "reported", phase: "report",
    reportCreated: true, officialEvaluation: false }), { calls: 2, operatorReplies: 0, evidence: null, status: "reported", phase: "report",
    reportCreated: true, officialEvaluation: false, actualModelVerified: false, usageVerified: false });
  await assert.rejects(carrier.turn(app(3, Date.now() + 15000).frame, cancel.signal));
});

test("stale/foreign messages and duplicate or tampered replies never complete or retry", async () => {
  for (const mode of ["stale", "role", "reportTampered", "otherRun", "replay"]) {
    const { config, scope, host } = fixture();
    let first;
    let count = 0;
    const carrier = createCarrier(config, scope, {
      upload: async (name, ciphertext) => {
        count++;
        if (count > 1 && mode === "replay") return;
        const opened = host.open(evidence(scope, name, ciphertext,
          mode === "otherRun" ? { runId: scope.runId + 1 } : {}), ciphertext);
        const sealed = host.reply(opened.seq, Buffer.from('{"response":true}'));
        first = Buffer.from(sealed.content);
        if (mode === "reportTampered") first[5] ^= 1;
      },
      readInbox: async () => first,
    });
    const expected = app(1, Date.now() + (mode === "stale" ? -1 : 15000),
      mode === "role" ? { role: "pre_holdout_decision" } : {});
    if (mode === "replay") {
      await carrier.turn(expected.frame, cancel.signal);
      await assert.rejects(carrier.turn(app(2, Date.now() + 15000).frame, cancel.signal));
    } else await assert.rejects(carrier.turn(expected.frame, cancel.signal));
    const last = count;
    await assert.rejects(carrier.turn(expected.frame, cancel.signal));
    assert.equal(count, last);
    assert.equal(count, mode === "replay" ? 2 : (["stale", "role"].includes(mode) ? 0 : 1));
  }
});

test("read-only GitHub inbox polls only same branch file, non-404 terminal", async () => {
  const { config, scope, env } = fixture();
  let count = 0;
  const poll = githubInbox(scope, "fake-read-token", async (url, options) => {
    assert.equal(String(url), `https://api.github.com/repos/${REPO}/contents/.github/dot-relay-studio-inbox/${scope.nonce}-${scope.runId}-a1-1.json?ref=ci%2Fautoml-hosted-dot-studio`);
    assert.equal(options.method, "GET");
    assert.equal(options.redirect, "error");
    return ++count === 1 ? new Response("", { status: 404 }) : new Response(
      JSON.stringify({ type: "file", encoding: "base64", size: 1, content: "eA==" }));
  }, 1);
  assert.deepEqual(await poll(1, Date.now() + 10000, cancel.signal), Buffer.from("x"));
  assert.equal(count, 2);
  await assert.rejects(githubInbox(scope, "fake", async () =>
    new Response("", { status: 403 }))(1, Date.now() + 10000, cancel.signal));
  assert.throws(() => scopeForEnv(config, { ...env, GITHUB_RUN_ATTEMPT: "2" }));
  assert.throws(() => scopeForEnv(config, { ...env, GITHUB_WORKFLOW_REF: "unverified" }));
});

test("narrow Worker env and bounded binary private framing", async () => {
  const env = workerEnv({ Path: "system", SystemRoot: "C:\\Windows", GITHUB_TOKEN: "secret",
    ACTIONS_RUNTIME_TOKEN: "secret", ACTIONS_RESULTS_URL: "secret", OPENAI_API_KEY: "secret",
    GITHUB_OUTPUT: "secret", CODEX_HOME: "secret", AWS_SECRET_ACCESS_KEY: "secret", LD_PRELOAD: "secret" },
  { maxCalls: 2, deadline: 3 });
  assert.deepEqual(env, { Path: "system", SystemRoot: "C:\\Windows", AUTOML_HOSTED_MAX_CALLS: "2", AUTOML_HOSTED_MAX_OPERATOR_REPLIES: "0",
    AUTOML_HOSTED_EXPIRES_AT: "3", HARNESS_KITCHEN_BACKEND: "windows_guarded", PYTHONDONTWRITEBYTECODE: "1" });
  const got = [];
  for await (const item of frames(Readable.from([Buffer.from('{"x"'), Buffer.from(':1}\n{"a":2}\n')]), 20)) got.push(item);
  assert.deepEqual(got, [{ x: 1 }, { a: 2 }]);
  await assert.rejects(async () => { for await (const _ of frames(Readable.from([Buffer.alloc(12)]), 10)) {} });
});

test("one separate signed operator decision, no automatic choice, no model count", async () => {
  const { config, scope, host } = fixture(1);
  let accepted;
  const exact = '{"turn":9,"question":"데이터 범위 확정?","offer":{"source":"public"}}';
  const digest = sha256hex(Buffer.from(exact));
  const ticket = "9".repeat(32), deadline = Date.now() + 15000;
  const offer = { kind: "operator-offer", ticket, project_id: "c".repeat(32), turn: 9,
    offer_sha256: digest, offer_text: exact, expires_at: deadline / 1000 };
  const raw = Buffer.from(JSON.stringify(offer));
  const frame = { op: "operator-offer", ticket, requestSha256: sha256hex(raw),
    requestBase64: raw.toString("base64"), expiresAt: deadline };
  const carrier = createCarrier(config, scope, {
    upload: async (name, ciphertext) => {
      const request = host.open(evidence(scope, name, ciphertext), ciphertext);
      assert.equal(request.kind, "operator-offer");
      assert.equal(request.turn, 9);
      assert.deepEqual(request.raw, raw);
      assert.throws(() => host.reply(request.seq, Buffer.from('{"choice":"accept"}')));
      assert.throws(() => host.decision(request.seq, "0".repeat(64), "accept"));
      accepted = host.decision(request.seq, digest, "decline");
      assert.throws(() => host.decision(request.seq, digest, "accept"));
    },
    readInbox: async () => Buffer.from(accepted.content),
  });
  const response = await carrier.turn(frame, cancel.signal);
  assert.equal(response.op, "operator-reply");
  assert.deepEqual(JSON.parse(Buffer.from(response.responseBase64, "base64")),
    { ticket, project_id: "c".repeat(32), turn: 9, offer_sha256: digest, choice: "decline" });
  assert.equal(carrier.calls, 0);
  await assert.rejects(carrier.turn(frame, cancel.signal));
  const summary = carrier.finish({ op: "finish", calls: 0, operatorReplies: 1, status: "stopped",
    phase: "awaiting_user", reportCreated: false, officialEvaluation: false, evidence: null });
  assert.equal(summary.operatorReplies, 1);
  assert.equal(summary.usageVerified, false);
  const disabled = fixture();
  await assert.rejects(createCarrier(disabled.config, disabled.scope,
    { upload: () => assert.fail("No operator upload allowed"), readInbox: () => assert.fail() }).turn(frame, cancel.signal));
});

test("nonpublic evidence, invented score, or type mismatch never reaches summary", () => {
  const { config, scope } = fixture();
  const carrier = createCarrier(config, scope, { upload: () => assert.fail(), readInbox: () => assert.fail() });
  const final = { op: "finish", calls: 0, operatorReplies: 0, status: "stopped", phase: "report",
    reportCreated: true, officialEvaluation: false, evidence: {
      report_sha256: "a".repeat(64), report_bytes: 100, holdout_scored: false, selected_candidate: false,
      completed_search_fits: null, completed_search_folds: 0,
    },
  };
  assert.throws(() => carrier.finish({ ...final, evidence: { ...final.evidence, token: "unexpected" } }));
  assert.throws(() => carrier.finish({ ...final, evidence: { ...final.evidence, holdout_scored: true } }));
  assert.throws(() => carrier.finish({ ...final, evidence: { ...final.evidence, completed_search_fits: "1" } }));
  assert.deepEqual(carrier.finish(final).evidence, final.evidence);
});

test("stopped runs preserve nullable app Search evidence even when the report was never created", () => {
  for (const search of [
    { completed_search_fits: null, completed_search_folds: null, selected_candidate: false, last_search_attempt: "unknown" },
    { completed_search_fits: 1, completed_search_folds: 3, selected_candidate: true, last_search_attempt: "completed" },
  ]) {
    const { config, scope } = fixture();
    const carrier = createCarrier(config, scope, { upload: () => assert.fail(), readInbox: () => assert.fail() });
    const terminal = { op: "finish", calls: 0, operatorReplies: 0, status: "stopped", phase: "report",
      reportCreated: false, officialEvaluation: false, evidence: null, stopReason: "deadline", search };
    const result = carrier.finish(terminal);
    assert.deepEqual(result.search, search);
    assert.equal(result.stopReason, "deadline");
    assert.equal(result.evidence, null);
    assert.equal(result.officialEvaluation, false);
    assert.equal(result.reportCreated, false);
    assert.throws(() => carrier.finish(terminal));
  }
});

test("terminal Search diagnostics reject raw material, coercion, and nonallowlisted reasons", () => {
  const { config, scope } = fixture();
  const carrier = createCarrier(config, scope, { upload: () => assert.fail(), readInbox: () => assert.fail() });
  const search = { completed_search_fits: null, completed_search_folds: 0,
    selected_candidate: false, last_search_attempt: "failed" };
  const terminal = { op: "finish", calls: 0, operatorReplies: 0, status: "failed", phase: "search",
    reportCreated: false, officialEvaluation: false, evidence: null, stopReason: "search_candidate_failed", search };
  for (const changed of [
    { stopReason: "/private/error" }, { stopReason: null },
    { search: { ...search, message: "private" } }, { private: "raw" },
    { search: { ...search, completed_search_fits: true } },
    { search: { ...search, completed_search_folds: 1_000_001 } },
    { search: { ...search, last_search_attempt: "trace" } },
  ]) assert.throws(() => carrier.finish({ ...terminal, ...changed }));
  assert.equal(carrier.finish(terminal).stopReason, "search_candidate_failed");
});
