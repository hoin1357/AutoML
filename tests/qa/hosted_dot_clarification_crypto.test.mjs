import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { prepareRoot, runnerCodec, sha256hex } from "../../scripts/hosted_dot_envelope.mjs";
import { canonicalClarification as packet } from "../../scripts/hosted_dot_clarification.mjs";
import { BRANCH, REPO, WORKFLOW, scopeFrom } from "../../scripts/hosted_dot_studio_carrier.mjs";
import { rootHost } from "../../scripts/hosted_dot_studio_host.mjs";

const sample = JSON.parse(await readFile(new URL("../fixtures/hosted_clarification_v1.json", import.meta.url), "utf8"));
const commit = "a".repeat(40), runId = 123456, nonce = "b".repeat(32);
const proof = "1a".repeat(32);
const makeArtifact = (scope, outgoing) => ({
  repository: REPO, branch: BRANCH, workflow: WORKFLOW, event: "push", attempt: 1,
  runId: scope.runId, commit: scope.commit, name: outgoing.name,
  archiveSha256: "f".repeat(64), envelopeSha256: sha256hex(outgoing.blob),
});

function setup({ rehearsal = true } = {}) {
  const prepared = prepareRoot(nonce);
  const config = { version: "hosted-dot-studio.v1", nonce, expiresAt: Date.now() + 60_000,
    maxCalls: 4, maxOperatorReplies: 1, maxSeconds: 60, pinned: prepared.pinned };
  const old = scopeFrom(config, commit, runId, 1);
  const scope = rehearsal ? { ...old, clarificationRehearsal: "studio-clarification.v1",
    clarificationProjectId: sample.question.project_id } : old;
  const runner = runnerCodec(scope, prepared.pinned);
  return { prepared, config, scope, runner };
}

function questionFor(runner) {
  const q = { ...sample.question, scope: runner.clarificationScope,
    expires_ms: runner.clarificationScope.expires_ms - 5_000 };
  const qRaw = packet(q);
  const a = { ...sample.answer, scope: q.scope, question_packet_sha256: sha256hex(qRaw),
    human_authorization_sha256: proof };
  const aRaw = packet(a);
  return { q, qRaw, a, aRaw };
}

function openQuestion(pair, inner) {
  const { root, scope, runner } = pair;
  const outgoing = runner.request(inner.q.ticket, inner.qRaw, { clarification: true });
  assert(!outgoing.blob.includes(Buffer.from(inner.q.question_text)));
  const accepted = root.accept(outgoing.blob, makeArtifact(scope,outgoing));
  assert.equal(accepted.clarification,true);
  assert.equal(accepted.operator,undefined);
  assert.equal(accepted.ticket,inner.q.ticket);
  assert.equal(accepted.appRequestSha256,sha256hex(inner.qRaw));
  assert.deepEqual(accepted.raw,inner.qRaw);
  return outgoing;
}

function ownerFixture(inner) {
  return (question, answer, binding) => question.equals(inner.qRaw) && answer.equals(inner.aRaw)
    && packet(binding).equals(packet(inner.q.scope));
}

test("isolated full signed/encrypted clarification round trip, exact affirmative text is not scope approval", () => {
  const p = setup(), root = p.prepared.bind(p.scope), inner = questionFor(p.runner);
  const outgoing = openQuestion({ ...p,root },inner);
  const request = JSON.parse(outgoing.blob).header;
  assert.equal(request.version,"automl-dot-hosted-clarification-rehearsal.v1");
  assert.equal(request.direction,"clarification-question");
  const encrypted = root.reply(inner.aRaw,{verifyHumanAuthorization:ownerFixture(inner)});
  assert(!encrypted.includes(Buffer.from(inner.a.answer_text.trim())));
  assert.equal(JSON.parse(encrypted).header.direction,"clarification-reply");
  assert.equal(JSON.parse(encrypted).header.request,sha256hex(outgoing.blob));
  assert.equal(typeof JSON.parse(encrypted).signature,"string");
  const receipt = p.runner.acceptReply(encrypted);
  assert.deepEqual(receipt.raw,inner.aRaw);
  assert.equal(receipt.appRequestSha256,sha256hex(inner.qRaw));
  assert.throws(()=>p.runner.acceptReply(encrypted));
  assert.throws(()=>root.reply(inner.aRaw,{verifyHumanAuthorization:ownerFixture(inner)}));
  assert.throws(()=>root.accept(outgoing.blob,makeArtifact(p.scope,outgoing)));

  const second = { ...inner.q, ticket:"8".repeat(32),turn:inner.q.turn+1 };
  assert.throws(()=>p.runner.request(second.ticket,packet(second),{clarification:true}));
  assert.throws(()=>p.runner.sealReport(Buffer.from("not an app report"),"9".repeat(64)));
});

test("production scope remains closed to rehearsal; existing signed approval and denial unchanged", () => {
  const temp = setup();
  const q = questionFor(temp.runner);
  const regular = setup({rehearsal:false});
  assert.throws(()=>scopeFrom({...regular.config,clarificationRehearsal:"studio-clarification.v1"},commit,runId,1));
  assert.throws(()=>regular.runner.request(q.q.ticket,q.qRaw,{clarification:true}));
  assert.throws(()=>regular.runner.request(q.q.ticket,q.qRaw,{operator:true}));

  for (const choice of ["accept","decline"]) {
    const p = setup({rehearsal:false});
    const host = rootHost(p.config,p.prepared);
    const text = "synthetic scope offer";
    const raw = Buffer.from(JSON.stringify({kind:"operator-offer",ticket:"8".repeat(32),project_id:"a".repeat(32),turn:1,
      offer_text:text,offer_sha256:sha256hex(text),expires_at:(Date.now()+30_000)/1000}));
    const sent = p.runner.request("8".repeat(32),raw,{operator:true});
    assert.equal(JSON.parse(sent.blob).header.version,"automl-dot-hosted.v1");
    assert.equal(JSON.parse(sent.blob).header.direction,"operator-offer");
    const opened = host.open(makeArtifact(p.scope,sent),sent.blob);
    assert.equal(opened.kind,"operator-offer");
    const signed = host.decision(opened.seq,sha256hex(text),choice);
    assert.equal(JSON.parse(p.runner.acceptReply(Buffer.from(signed.content)).raw).choice,choice);
  }
});

test("committed scope, runner key, project, role and receipt/word digests cannot be replaced", () => {
  const p = setup(), root = p.prepared.bind(p.scope), inner = questionFor(p.runner);
  const fromOtherRunner = questionFor(setup().runner);
  assert.throws(()=>p.runner.request(fromOtherRunner.q.ticket,fromOtherRunner.qRaw,{clarification:true}));
  assert.throws(()=>p.runner.request(inner.q.ticket,inner.qRaw,{clarification:true,operator:true}));
  for (const change of [{app_action:"propose_scope_adjustment"}, {project_id:"e".repeat(32)},
    {question_text:"different words, same digest"}]) {
    assert.throws(()=>p.runner.request(inner.q.ticket,packet({...inner.q,...change}),{clarification:true}));
  }
  const sent = p.runner.request(inner.q.ticket,inner.qRaw,{clarification:true});
  const receipt = makeArtifact(p.scope,sent);
  for (const wrong of [{commit:"b".repeat(40)},{runId:runId+1},{attempt:2},{envelopeSha256:"a".repeat(64)}]) {
    assert.throws(()=>root.accept(sent.blob,{...receipt,...wrong}));
  }
  const otherRoot = setup();
  assert.throws(()=>otherRoot.prepared.bind(otherRoot.scope).accept(sent.blob,receipt));
  root.accept(sent.blob,receipt);
  let lookedAtProof = false;
  const wrongQuestion = packet({...inner.a,question_packet_sha256:"c".repeat(64)});
  assert.throws(()=>root.reply(wrongQuestion,{verifyHumanAuthorization:()=>{
    lookedAtProof=true; return true;
  }}));
  assert.equal(lookedAtProof,false);
  assert.throws(()=>root.reply(inner.aRaw,{verifyHumanAuthorization:ownerFixture(inner)}));
});

test("tampered encrypted replies spend this clarification attempt; never post a reply", () => {
  for (const damage of ["ciphertext","signature","direction","run"]) {
    const p = setup(), root = p.prepared.bind(p.scope), inner = questionFor(p.runner);
    openQuestion({...p,root},inner);
    const encrypted = root.reply(inner.aRaw,{verifyHumanAuthorization:ownerFixture(inner)});
    const corrupt = JSON.parse(encrypted);
    const flip = s => (s[0]==="A"?"B":"A")+s.slice(1);
    if (damage==="ciphertext" || damage==="signature") corrupt[damage] = flip(corrupt[damage]);
    if (damage==="direction") corrupt.header.direction="operator-reply";
    if (damage==="run") corrupt.header.scope.runId++;
    assert.throws(()=>p.runner.acceptReply(Buffer.from(JSON.stringify(corrupt))));
    assert.throws(()=>p.runner.acceptReply(encrypted));
    const syntheticModel = Buffer.from(JSON.stringify({
      ticket:"8".repeat(32),project_id:inner.q.project_id,model:"gpt-6.2-astra",effort:"ultra",
      schema_json:"{}",messages:[["user","synthetic fixture only"]],
    }));
    assert.throws(()=>p.runner.request("8".repeat(32),syntheticModel));
  }
});

test("separate human authorization and question expiry; approval/decline never answer as text", t => {
  const now=t.mock.method(Date,"now",()=>1000);
  for (const bad of [undefined,()=>false]) {
    const p=setup(), root=p.prepared.bind(p.scope), inner=questionFor(p.runner);
    openQuestion({...p,root},inner);
    assert.throws(()=>root.reply(inner.aRaw,{verifyHumanAuthorization:bad}));
    assert.throws(()=>root.reply(inner.aRaw,{verifyHumanAuthorization:ownerFixture(inner)}));
  }
  for (const choice of ["accept","decline"]) {
    const p=setup(), root=p.prepared.bind(p.scope), inner=questionFor(p.runner);
    openQuestion({...p,root},inner);
    assert.throws(()=>root.reply(packet({ticket:inner.q.ticket,choice}),{verifyHumanAuthorization:()=>true}));
  }
  const p=setup(), root=p.prepared.bind(p.scope), inner=questionFor(p.runner);
  openQuestion({...p,root},inner);
  assert.throws(()=>root.reply(inner.aRaw,{verifyHumanAuthorization:()=>{
    now.mock.mockImplementation(()=>inner.q.expires_ms);
    return true;
  }}));
  assert.throws(()=>root.reply(inner.aRaw,{verifyHumanAuthorization:ownerFixture(inner)}));
});
