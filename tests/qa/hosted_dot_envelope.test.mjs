import assert from "node:assert/strict";
import test from "node:test";
import { artifactName, prepareRoot, runnerCodec, sha256hex } from "../../scripts/hosted_dot_envelope.mjs";

const ticket = "b".repeat(32);
const scope = () => ({ repository: "hoin1357/AutoML", commit: "1".repeat(40), runId: 42, attempt: 1,
  nonce: "a".repeat(32), expiresAt: Date.now() + 60_000, maxCalls: 2 });
const appRequest = (id = ticket, model = "gpt-6.2-astra") => Buffer.from(JSON.stringify({
  ticket: id, model, effort: "ultra", schema_json: '{ "type": "object" }',
  messages: [["system", "앱 프롬프트"], ["user", "private body sentinel"]],
}) + "\n", "utf8");
const result = Buffer.from(' { "answer": "실제 파일은 사용하지 않습니다", "safety": null }\n');
const evidence = (ctx, envelope, seq = 1) => ({ ...ctx, name: artifactName(ctx, seq),
  envelopeSha256: sha256hex(envelope) });
const setup = () => {
  const ctx = scope();
  const pending = prepareRoot(ctx.nonce);
  const runner = runnerCodec(ctx, pending.pinned);
  const root = pending.bind(ctx);
  return { ctx, root, runner, pending };
};

test("public key can be pinned before action and bound once after exact run ID", () => {
  const ctx = scope();
  const configured = prepareRoot(ctx.nonce);
  assert.deepEqual(Object.keys(configured.pinned), ["encryption", "signature"]);
  assert.throws(() => configured.bind({ ...ctx, nonce: "e".repeat(32) }));
  configured.bind(ctx);
  assert.throws(() => configured.bind({ ...ctx, runId: 99 }));
  assert.throws(() => runnerCodec({ ...ctx, attempt: 2 }, configured.pinned));
});

test("encrypted exact app bytes then signed/encrypted exact raw answer, once per ticket", () => {
  const { ctx, root, runner } = setup();
  const request = appRequest();
  const outbound = runner.request(ticket, request);
  assert.equal(outbound.name, artifactName(ctx, 1));
  for (const privateValue of ["private body sentinel", "schema_json", "앱 프롬프트", "gpt-6.2-astra"]) {
    assert.ok(!outbound.blob.includes(Buffer.from(privateValue)));
  }
  const opened = root.accept(outbound.blob, evidence(ctx, outbound.blob));
  assert.deepEqual(opened, { ticket, appRequestSha256: sha256hex(request), raw: request });
  assert.throws(() => root.accept(outbound.blob, evidence(ctx, outbound.blob)));
  const reply = root.reply(result);
  assert.ok(!reply.includes(result));
  assert.deepEqual(runner.acceptReply(reply), { ...opened, raw: result });
  assert.throws(() => runner.acceptReply(reply));
  assert.throws(() => root.reply(result));
  assert.throws(() => runner.request(ticket, request));
});

test("wrong run, branch commit, archive payload digest, and tampering never expose plaintext", () => {
  const { ctx, root, runner } = setup();
  const { blob } = runner.request(ticket, appRequest());
  const trusted = evidence(ctx, blob);
  for (const mismatch of [{ runId: 43 }, { commit: "2".repeat(40) }, { repository: "another/repo" },
    { attempt: 2 }, { name: artifactName(ctx, 2) }, { envelopeSha256: "0".repeat(64) }]) {
    assert.throws(() => root.accept(blob, { ...trusted, ...mismatch }));
  }
  const forged = JSON.parse(blob);
  forged.ciphertext = (forged.ciphertext.startsWith("A") ? "B" : "A") + forged.ciphertext.slice(1);
  const corrupt = Buffer.from(JSON.stringify(forged));
  assert.throws(() => root.accept(corrupt, evidence(ctx, corrupt)));
  root.accept(blob, trusted);
});

test("missing root signature, unauthenticated edit, second runner, and crossed ticket are rejected", () => {
  const { ctx, root, runner, pending } = setup();
  const second = runnerCodec(ctx, pending.pinned);
  const first = runner.request(ticket, appRequest());
  second.request("c".repeat(32), appRequest("c".repeat(32)));
  root.accept(first.blob, evidence(ctx, first.blob));
  const genuine = root.reply(result);
  for (const modify of [
    body => ({ ...body, signature: null }),
    body => ({ ...body, header: { ...body.header, ticket: "c".repeat(32) } }),
    body => ({ ...body, ciphertext: (body.ciphertext.startsWith("A") ? "B" : "A") + body.ciphertext.slice(1) }),
  ]) {
    assert.throws(() => runner.acceptReply(Buffer.from(JSON.stringify(modify(JSON.parse(genuine))))));
  }
  assert.throws(() => second.acceptReply(genuine));
  assert.deepEqual(runner.acceptReply(genuine).raw, result);
});

test("no fallback model and no higher-than-authorized turn count", () => {
  const { ctx, root, runner } = setup();
  assert.throws(() => runner.request(ticket, appRequest(ticket, "another-model")));
  for (const [id, seq] of [[ticket, 1], ["c".repeat(32), 2]]) {
    const { blob } = runner.request(id, appRequest(id));
    root.accept(blob, evidence(ctx, blob, seq));
    runner.acceptReply(root.reply(result));
  }
  assert.throws(() => runner.request("d".repeat(32), appRequest("d".repeat(32))));
});
