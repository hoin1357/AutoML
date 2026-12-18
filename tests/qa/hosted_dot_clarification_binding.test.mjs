import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { prepareRoot, sha256hex } from "../../scripts/hosted_dot_envelope.mjs";
import { canonicalClarification as packet } from "../../scripts/hosted_dot_clarification.mjs";
import { BRANCH, REPO, WORKFLOW, createCarrier, scopeFrom } from "../../scripts/hosted_dot_studio_carrier.mjs";
import { rootHost } from "../../scripts/hosted_dot_studio_host.mjs";

const fixture = JSON.parse(await readFile(new URL("../fixtures/hosted_clarification_v1.json", import.meta.url), "utf8"));
const COMMIT = "d".repeat(40), RUN = 12291, NONCE = "b".repeat(32), PROJECT = fixture.question.project_id;
const SIG = new AbortController().signal;
function configFor(keys, enabled = false) {
  return { version: enabled ? "hosted-dot-studio.clarification.v1" : "hosted-dot-studio.v1",
    nonce: NONCE, expiresAt: Date.now() + 90_000, maxCalls: 2, maxOperatorReplies: 1, maxSeconds: 60,
    pinned: keys.pinned, ...(enabled ? { maxClarifications: 1, clarificationProjectId: PROJECT } : {}) };
}
function frame(op, raw, expiry) {
  return { op, ticket: JSON.parse(raw).ticket, expiresAt: expiry,
    requestSha256: sha256hex(raw), requestBase64: raw.toString("base64") };
}
function role(expiresAt, ticket = "6".repeat(32)) {
  return Buffer.from(JSON.stringify({ ticket, project_id: PROJECT, model: "gpt-6.2-astra", effort: "ultra",
    role: "consultation", expires_at: expiresAt / 1000 + 1, messages: [["user", "Synthetic QA only"]],
    requested_max_output_tokens: 2048, schema_json: "{}", schema_name: "Preview" }));
}
const proof = { author: "owner-fixture", channel: "private-fixture", replyTo: "question-fixture" };

function harness(evidence) {
  const keys = prepareRoot(NONCE), config = configFor(keys, true), scope = scopeFrom(config, COMMIT, RUN, 1);
  assert.throws(() => rootHost(config, keys));
  assert.throws(() => rootHost(config, keys, { verifyDirectOwnerAuthorization: () => true }));
  const expectedRun = { commit: COMMIT, runId: RUN, attempt: 1 };
  const published = [];
  let answers, exactPrompt;
  const root = rootHost(config, keys, {
    expectedRun,
    verifyDirectOwnerAuthorization(question, answer, binding, digest) {
      return evidence.author === proof.author && evidence.channel === proof.channel && evidence.replyTo === proof.replyTo
        && question.equals(exactPrompt) && digest === sha256hex(exactPrompt) && answer.equals(answers)
        && binding.commit === COMMIT && binding.run_id === RUN;
    },
  });
  // Later mutation cannot change the independently pinned root launch.
  expectedRun.runId += 1;
  const carrier = createCarrier(config, scope, {
    upload: async (name, blob) => published.push({ name, blob }),
    readInbox: async (seq) => {
      const { name, blob } = published[seq - 1];
      const receipt = { name, repository: REPO, branch: BRANCH, workflow: WORKFLOW, event: "push",
        attempt: 1, runId: RUN, commit: COMMIT, archiveSha256: "f".repeat(64),
        envelopeSha256: sha256hex(blob) };
      if (seq === 1) {
        // Reject plausible same-repo selectors before key binding. The original
        // allowed receipt must still open with the one-use runner key afterwards.
        for (const changed of [{ commit: "a".repeat(40) }, { runId: RUN + 1 }, { attempt: 2 }]) {
          assert.throws(() => root.open({ ...receipt, ...changed }, blob));
        }
      }
      const r = root.open(receipt, blob);
      if (r.kind === "model-turn") return Buffer.from(root.reply(seq, Buffer.from('{"answer":"synthetic"}')).content);
      if (r.kind === "operator-offer") return Buffer.from(root.decision(seq, r.offerSha256, "decline").content);
      assert.equal(r.kind, "clarification-question");
      assert.equal(r.questionPacketSha256, sha256hex(exactPrompt));
      assert(r.raw.equals(exactPrompt));
      assert.throws(() => root.reply(seq, answers));
      assert.throws(() => root.decision(seq, r.questionSha256, "accept"));
      return Buffer.from(root.clarification(seq, answers).content);
    },
  });
  const init = carrier.clarificationInit;
  assert.equal(init.op, "clarification-init");
  assert.equal(init.projectId, PROJECT);
  assert.deepEqual(Object.keys(init.scope).sort(), Object.keys(fixture.scope).sort());
  assert.equal(init.scope.commit, COMMIT);
  assert.equal(init.scope.run_id, RUN);
  const expiry = carrier.deadline - 1000;
  exactPrompt = packet({ ...fixture.question, scope: init.scope, expires_ms: expiry });
  answers = packet({ ...fixture.answer, scope: init.scope, question_packet_sha256: sha256hex(exactPrompt) });
  return { carrier, expiry, exactPrompt, answers, published, scope };
}

test("versioned exact ciphertext chain uses one clarification without consuming a model or approval call", async () => {
  const h = harness(proof), { carrier, expiry, exactPrompt, answers, published } = h;
  assert.equal(h.scope.maxCalls, 4);
  assert.equal((await carrier.turn(frame("turn", role(expiry), expiry), SIG)).op, "reply");
  const answer = await carrier.turn(frame("clarification-question", exactPrompt, expiry), SIG);
  assert.equal(answer.op, "clarification-reply");
  assert.equal(answer.requestSha256, sha256hex(exactPrompt));
  assert(Buffer.from(answer.responseBase64, "base64").equals(answers));
  assert.equal(carrier.calls, 1);
  assert.equal(JSON.parse(published[1].blob).header.version, "automl-dot-hosted-clarification.v1");
  assert(!published[1].blob.includes(Buffer.from(fixture.question.question_text)));
  const offerText = "synthetic separate scope approval";
  const offer = Buffer.from(JSON.stringify({ kind: "operator-offer", ticket: "7".repeat(32), project_id: PROJECT,
    turn: 4, offer_text: offerText, offer_sha256: sha256hex(offerText), expires_at: expiry / 1000 + 1 }));
  assert.equal((await carrier.turn(frame("operator-offer", offer, expiry), SIG)).op, "operator-reply");
  assert.equal((await carrier.turn(frame("turn", role(expiry, "8".repeat(32)), expiry), SIG)).op, "reply");
  assert.equal(carrier.calls, 2);
  await assert.rejects(carrier.turn(frame("clarification-question", exactPrompt, expiry), SIG));
});
test("wrong owner event burns clarification; a runtime response cannot be replayed as approval or another turn", async () => {
  const h = harness({ ...proof, author: "guest-fixture" });
  await h.carrier.turn(frame("turn", role(h.expiry), h.expiry), SIG);
  const q = frame("clarification-question", h.exactPrompt, h.expiry);
  await assert.rejects(h.carrier.turn(q, SIG));
  await assert.rejects(h.carrier.turn(q, SIG));
  assert.equal(h.published.length, 2);
});
test("legacy config remains strict and versioned candidate rejects missing or widened policy", async () => {
  const keys = prepareRoot(NONCE), legacy = configFor(keys);
  const scope = scopeFrom(legacy, COMMIT, RUN, 1);
  assert.equal(createCarrier(legacy, scope, {}).clarificationInit, undefined);
  const h = harness(proof);
  const legacyRunner = createCarrier(legacy, scope, {});
  await assert.rejects(legacyRunner.turn(frame("clarification-question", h.exactPrompt, h.expiry), SIG));
  for (const candidate of [
    { ...legacy, maxClarifications: 1 }, { ...configFor(keys, true), reportDelivery: true },
    { ...configFor(keys, true), maxClarifications: 2 }, { ...configFor(keys, true), clarificationProjectId: "wrong" },
  ]) assert.throws(() => scopeFrom(candidate, COMMIT, RUN, 1));
});

test("run pin is required only in the explicit clarification version", () => {
  const keys = prepareRoot(NONCE);
  const legacy = configFor(keys);
  assert.doesNotThrow(() => rootHost(legacy, keys));
  assert.throws(() => rootHost(legacy, keys, { expectedRun: { commit: COMMIT, runId: RUN, attempt: 1 } }));
  const config = configFor(keys, true), verifyDirectOwnerAuthorization = () => false;
  for (const expectedRun of [
    {}, { commit: COMMIT, runId: String(RUN), attempt: 1 }, { commit: COMMIT, runId: RUN, attempt: 2 },
    { commit: COMMIT, runId: RUN, attempt: 1, repository: "unapproved" },
  ]) assert.throws(() => rootHost(config, keys, { expectedRun, verifyDirectOwnerAuthorization }));
});
