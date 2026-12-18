import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { Readable } from "node:stream";
import test from "node:test";
import { BRANCH, REPO, WORKFLOW, createCarrier, githubInbox, scopeForEnv, toolkitUploader }
  from "../../scripts/hosted_dot_studio_carrier.mjs";
import { prepareRoot, sha256hex } from "../../scripts/hosted_dot_envelope.mjs";
import { rootHost } from "../../scripts/hosted_dot_studio_host.mjs";
import { approvedStudy, finishDelivery, frames, workerEnv } from "../../.github/actions/hosted-dot-studio/index.mjs";

function fixture(maxOperatorReplies = 0, reportDelivery = false) {
  const nonce = "a".repeat(32);
  const prepared = prepareRoot(nonce);
  const config = { version: "hosted-dot-studio.v1", nonce, expiresAt: Date.now() + 60000,
    maxCalls: 2, maxOperatorReplies, maxSeconds: 30, pinned: prepared.pinned,
    ...(reportDelivery ? { reportDelivery: true } : {}) };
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

function reportFixture() {
  const files = {
    "customer_report.md": Buffer.from("# Marker report 원문\n\n  Exact markdown.\n"),
    "customer_report.json": Buffer.from(' { "marker": "원문" }\n'),
  };
  const archive = { version: "hosted-studio-report.v1", files: Object.fromEntries(Object.entries(files)
    .map(([name, raw]) => [name, { bytes: raw.length, sha256: sha256hex(raw), base64: raw.toString("base64") }])) };
  return { files, archive, terminal: {
    op: "finish", calls: 1, operatorReplies: 0, status: "reported", phase: "report",
    reportCreated: true, officialEvaluation: false, evidence: {
      report_sha256: sha256hex(files["customer_report.json"]), report_bytes: files["customer_report.json"].length,
      holdout_scored: false, selected_candidate: false, completed_search_fits: 0, completed_search_folds: 0,
    },
  } };
}

test("opt-in one encrypted report restores exact app Markdown and JSON, never prints or sends a model turn", async () => {
  const { config, scope, host } = fixture(0, true);
  const { archive, files, terminal } = reportFixture();
  let answer, reportCipher, name, reportUploads = 0;
  const carrier = createCarrier(config, scope, {
    upload: async (artifact, blob) => {
      if (artifact.endsWith("-report")) {
        assert(!blob.includes(Buffer.from("Marker report")));
        assert(!blob.includes(Buffer.from("customer_report.md")));
        reportUploads++;
        reportCipher = blob;
        name = artifact;
        return { id: 7, digest: "d".repeat(64) };
      }
      const opened = host.open(evidence(scope, artifact, blob), blob);
      answer = Buffer.from(host.reply(opened.seq, Buffer.from('{"fixture":true}')).content);
    },
    readInbox: async () => answer,
  });
  await carrier.turn(app(1, Date.now() + 15_000).frame, cancel.signal);
  const summary = carrier.finish({ ...terminal, reportArchiveBase64: Buffer.from(JSON.stringify(archive)).toString("base64") });
  assert.deepEqual(summary.evidence, terminal.evidence);
  assert(!JSON.stringify(summary).includes("Marker report") && !JSON.stringify(summary).includes("reportArchiveBase64"));
  const delivery = await carrier.publishReport();
  assert.equal(delivery.status, "encrypted");
  const expected = { ...summary, reportDelivery: delivery };
  const artifact = evidence(scope, name, reportCipher, { artifactId: delivery.artifactId });
  assert.throws(() => host.openReport({ ...artifact, runId: scope.runId + 1 }, reportCipher, expected));
  assert.deepEqual(host.openReport(artifact, reportCipher, expected), files);
  assert.throws(() => host.openReport(artifact, reportCipher, expected));
  assert.equal((await carrier.publishReport()).status, "not_delivered");
  assert.equal(reportUploads, 1);
  assert.equal(carrier.calls, 1);
});

test("default-off, wrong report digest, unknown entries and oversize never upload an archive", async () => {
  for (const mode of ["disabled", "wrong-digest", "other-file", "oversize"]) {
    const { config, scope, host } = fixture(0, mode !== "disabled");
    const { archive, terminal } = reportFixture();
    let reply;
    const carrier = createCarrier(config, scope, {
      upload: async (name, ciphertext) => {
        assert(!name.endsWith("-report"));
        const opened = host.open(evidence(scope, name, ciphertext), ciphertext);
        reply = Buffer.from(host.reply(opened.seq, Buffer.from('{"fixture":true}')).content);
      },
      readInbox: async () => reply,
    });
    await carrier.turn(app(1, Date.now() + 15_000).frame, cancel.signal);
    if (mode === "wrong-digest") terminal.evidence.report_sha256 = "0".repeat(64);
    if (mode === "other-file") archive.files["private.csv"] = archive.files["customer_report.json"];
    if (mode === "oversize") archive.files["customer_report.md"].bytes = 131_073;
    const done = { ...terminal, reportArchiveBase64: Buffer.from(JSON.stringify(archive)).toString("base64") };
    if (mode === "disabled") {
      assert.throws(() => carrier.finish(done));
      assert.equal(await carrier.publishReport(), null);
    } else {
      assert.equal(carrier.finish(done).status, "reported"); // Delivery failure is not an app report failure.
      assert.equal((await carrier.publishReport()).status, "not_delivered");
    }
  }
});

test("report authentication fails closed even with recomputed external digests", async () => {
  const { config, scope, host } = fixture(0, true);
  const { archive, terminal } = reportFixture();
  let answer, encrypted, name;
  const carrier = createCarrier(config, scope, {
    upload: async (artifact, blob) => {
      if (artifact.endsWith("-report")) {
        encrypted = blob;
        name = artifact;
        return { id: 7, digest: "d".repeat(64) };
      }
      const opened = host.open(evidence(scope, artifact, blob), blob);
      answer = Buffer.from(host.reply(opened.seq, Buffer.from('{"fixture":true}')).content);
    },
    readInbox: async () => answer,
  });
  await carrier.turn(app(1, Date.now() + 15_000).frame, cancel.signal);
  const summary = carrier.finish({ ...terminal, reportArchiveBase64: Buffer.from(JSON.stringify(archive)).toString("base64") });
  const result = await carrier.publishReport();
  const payload = JSON.parse(encrypted);
  payload.ciphertext = (payload.ciphertext[0] === "A" ? "B" : "A") + payload.ciphertext.slice(1);
  const damaged = Buffer.from(JSON.stringify(payload));
  const response = { ...summary, reportDelivery: { ...result, envelopeSha256: sha256hex(damaged) } };
  const fake = evidence(scope, name, damaged, { artifactId: result.artifactId });
  assert.throws(() => host.openReport(fake, damaged, response));
  assert.throws(() => host.openReport(evidence(scope, name, encrypted, { artifactId: result.artifactId }),
    encrypted, { ...summary, reportDelivery: result }));
});

test("measured verdict survives a pending optional archive without claiming delivery", async () => {
  const { config, scope, host } = fixture(0, true);
  const { archive, terminal } = reportFixture();
  const lines = [];
  let release, answer, uploading = false;
  const pending = new Promise(resolve => { release = resolve; });
  const carrier = createCarrier(config, scope, {
    async upload(name, blob) {
      if (name.endsWith("-report")) {
        uploading = true;
        await pending;
        throw new Error("simulated offline artifact rejection");
      }
      const request = host.open(evidence(scope, name, blob), blob);
      answer = Buffer.from(host.reply(request.seq, Buffer.from('{"fixture":true}')).content);
    },
    readInbox: async () => answer,
  });
  await carrier.turn(app(1, Date.now() + 15_000).frame, cancel.signal);
  const final = carrier.finish({ ...terminal, reportArchiveBase64: Buffer.from(JSON.stringify(archive)).toString("base64") });
  const result = finishDelivery(final, carrier, true, line => {
    assert.equal(uploading, false, "public verdict must precede archive I/O");
    lines.push(line);
  });
  assert.equal(uploading, true);
  assert.equal(lines.length, 1);
  assert.deepEqual(lines, [`Studio measured: ${JSON.stringify(final)}\n`]);
  assert.equal(final.status, "reported");
  for (const privateText of ["reportDelivery", "reportArchiveBase64", "Marker report",
    archive.files["customer_report.json"].base64]) assert(!lines[0].includes(privateText));
  release();
  assert.deepEqual(await result, { ...final, reportDelivery: { status: "not_delivered" } });
  const unchanged = await finishDelivery(final, { publishReport: async () => null }, false,
    () => assert.fail("default-off logs must not change"));
  assert.deepEqual(unchanged, final);
});


test("the hosted carrier emits the typed split hold without a report or Search", async () => {
  const { config, scope } = fixture(0, true);
  const carrier = createCarrier(config, scope, { upload: () => assert.fail(), readInbox: () => assert.fail() });
  const terminal = { op: "finish", calls: 0, operatorReplies: 0, status: "stopped", phase: "split",
    reportCreated: false, officialEvaluation: false, evidence: null, stopReason: "static_active_date_inputs" };
  const search = { completed_search_fits: null, completed_search_folds: null,
    selected_candidate: false, last_search_attempt: "unknown" };
  for (const changed of [{ phase: "report" }, { status: "failed" }, { reportCreated: true }, { search },
    { stopReason: "unrecognized_private_reason" }, { reportArchiveBase64: "c2VjcmV0" }]) {
    assert.throws(() => carrier.finish({ ...terminal, ...changed }));
  }
  const { op, ...publicVerdict } = terminal;
  const accepted = carrier.finish(terminal);
  assert.deepEqual(accepted, { ...publicVerdict, actualModelVerified: false, usageVerified: false });
  const lines = [];
  assert.deepEqual(await finishDelivery(accepted, carrier, true, line => lines.push(line)),
    { ...accepted, reportDelivery: { status: "not_delivered" } });
  assert.deepEqual(lines, [`Studio measured: ${JSON.stringify(accepted)}\n`]);
});


test("reviewed Accelerometer selector does not broaden worker credentials or default", () => {
  assert.equal(approvedStudy({}), "uci-dry-bean");
  assert.equal(approvedStudy({ INPUT_STUDY: "eia-hst-retrospective" }), "eia-hst-retrospective");
  assert.equal(approvedStudy({ INPUT_STUDY: "uci-accelerometer-development" }), "uci-accelerometer-development");
  for (const value of ["", "accelerometer (1).csv", "uci-accelerometer", "https://example.invalid/"]) {
    assert.throws(() => approvedStudy({ INPUT_STUDY: value }));
  }
  const result = workerEnv({ INPUT_STUDY: "uci-accelerometer-development", OPENAI_API_KEY: "fixture",
    GITHUB_TOKEN: "fixture", ACTIONS_RUNTIME_TOKEN: "fixture", PATH: "system" }, { maxCalls: 1, deadline: 2 });
  assert.equal(result.PATH, "system");
  for (const name of ["INPUT_STUDY", "OPENAI_API_KEY", "GITHUB_TOKEN", "ACTIONS_RUNTIME_TOKEN"]) {
    assert(!Object.hasOwn(result, name));
  }
});
