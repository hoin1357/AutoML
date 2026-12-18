import assert from "node:assert/strict";
import { createHash, generateKeyPairSync, sign, verify } from "node:crypto";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { canonicalClarification as packet, clarificationSlot, parseClarificationAnswer, parseClarificationQuestion }
  from "../../scripts/hosted_dot_clarification.mjs";

const fixture = JSON.parse(await readFile(new URL("../fixtures/hosted_clarification_v1.json", import.meta.url), "utf8"));
const q = packet(fixture.question), a = packet(fixture.answer);
const scope = fixture.scope, now = () => fixture.now_ms;
const sha = raw => createHash("sha256").update(raw).digest("hex");

test("clarification canonical compatibility; offers, declines, stale or foreign inputs rejected", () => {
  assert.equal(sha(q), fixture.question_packet_sha256);
  assert.equal(sha(a), fixture.answer_packet_sha256);
  assert.deepEqual(parseClarificationQuestion(q, scope, now()), fixture.question);
  assert.deepEqual(parseClarificationAnswer(a, q, scope, now()), fixture.answer);
  for (const changed of [{app_action:"propose_scope_adjustment"}, {turn:true},{question_text:"altered"},
    {scope:{...scope,run_id:654321}},{expires_ms:2001}]) {
    assert.throws(()=>parseClarificationQuestion(packet({...fixture.question,...changed}),scope,now()));
  }
  for (const changed of [{status:"accepted"}, {choice:"accept"}, {choice:"decline"}, {turn:true},
    {answer_text:"not signed"}, {ticket:"f".repeat(32)}, {project_id:"f".repeat(32)},
    {question_packet_sha256:"f".repeat(64)},{scope:{...scope,commit:"b".repeat(40)}},
    {human_authorization_sha256:""}]) {
    assert.throws(()=>parseClarificationAnswer(packet({...fixture.answer,...changed}),q,scope,now()));
  }
  for (const malformed of [Buffer.concat([a,Buffer.from("\n")]), Buffer.from(a.toString().replace('"turn":2','"turn":2,"turn":2'))]) {
    assert.throws(()=>parseClarificationAnswer(malformed,q,scope,now()));
  }
  assert.throws(()=>parseClarificationAnswer(a,q,scope,1750));
});

test("standalone clarification slot defaults off; independently authenticated, expiring, and one try", () => {
  const { privateKey, publicKey } = generateKeyPairSync("ed25519");
  // Synthetic proof adapter; the actual signed/encrypted hosted direction is not wired.
  const signedFields = (question, answer, binding) => packet({
    scope:binding, question_sha256:sha(question), answer_sha256:sha(answer),
  });
  const proof = sign(null,signedFields(q,a,scope),privateKey);
  const authenticate = (question, answer, binding) => verify(null,signedFields(question,answer,binding),publicKey,proof);
  assert.throws(()=>clarificationSlot({expectedScope:scope,now}).reserve(q));
  assert.throws(()=>clarificationSlot({maxClarifications:true,expectedScope:scope,now}));
  const slot = clarificationSlot({maxClarifications:1,expectedScope:scope,now});
  slot.reserve(q);
  assert.deepEqual(slot.accept(a,authenticate),fixture.answer);
  assert.throws(()=>slot.accept(a,authenticate));
  assert.throws(()=>slot.reserve(q));

  const edited = "synthetic different answer";
  const tampered = packet({...fixture.answer,answer_text:edited,answer_sha256:sha(edited)});
  const rejected = clarificationSlot({maxClarifications:1,expectedScope:scope,now});
  rejected.reserve(q);
  assert.throws(()=>rejected.accept(tampered,authenticate));
  assert.throws(()=>rejected.accept(a,authenticate));
  let clock = now();
  const expired = clarificationSlot({maxClarifications:1,expectedScope:scope,now:()=>clock});
  expired.reserve(q);
  assert.throws(()=>expired.accept(a, (...args)=> {
    clock = 1750;
    return authenticate(...args);
  }));
});
