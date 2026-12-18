// QA only: local synthetic artifacts and explicit synthetic owner proof; never a provider or Github call.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFile } from "node:fs/promises";
import { once } from "node:events";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { frames, workerEnv } from "../../.github/actions/hosted-dot-studio/index.mjs";
import { canonicalClarification as packet } from "../../scripts/hosted_dot_clarification.mjs";
import { prepareRoot, sha256hex } from "../../scripts/hosted_dot_envelope.mjs";
import { BRANCH, REPO, WORKFLOW, createCarrier, scopeFrom } from "../../scripts/hosted_dot_studio_carrier.mjs";
import { rootHost } from "../../scripts/hosted_dot_studio_host.mjs";

async function main() {
  assert(process.platform === "win32" && process.env.RUNNER_ENVIRONMENT === "github-hosted");
  assert.equal(process.env.GITHUB_REF, "refs/heads/qa/windows-studio-clarification");
  const fixture = JSON.parse(await readFile(new URL("../fixtures/hosted_clarification_v1.json", import.meta.url)));
  const project = fixture.question.project_id;
  const nonce = "e".repeat(32), commit = "c".repeat(40), runId = 5029;
  const keys = prepareRoot(nonce);
  const config = { version: "hosted-dot-studio.clarification.v1", nonce, expiresAt: Date.now() + 95_000,
    maxCalls: 2, maxClarifications: 1, maxOperatorReplies: 0, maxSeconds: 80,
    pinned: keys.pinned, clarificationProjectId: project };
  const scope = scopeFrom(config, commit, runId, 1);
  const artifacts = [];
  let qRaw, aRaw, exactOwnerProofUsed = false;
  const root = rootHost(config, keys, {
    expectedRun: { commit, runId, attempt: 1 },
    verifyDirectOwnerAuthorization(question, answer, binding, questionDigest) {
      const authorizedFixture = qRaw?.equals(question) && aRaw?.equals(answer)
        && binding.commit === commit && binding.run_id === runId && questionDigest === sha256hex(qRaw);
      if (!authorizedFixture || exactOwnerProofUsed) return false;
      exactOwnerProofUsed = true;
      return true;
    },
  });
  const carrier = createCarrier(config, scope, {
    upload: async (name, blob) => artifacts.push({ name, blob }),
    readInbox: async seq => {
      const { name, blob } = artifacts[seq - 1];
      const open = root.open({ repository: REPO, branch: BRANCH, workflow: WORKFLOW, event: "push", attempt: 1,
        commit, runId, archiveSha256: "a".repeat(64), envelopeSha256: sha256hex(blob), name }, blob);
      if (seq === 1) {
        assert.equal(open.kind, "model-turn");
        return Buffer.from(root.reply(seq, Buffer.from('{"fixture":true}')).content);
      }
      assert.equal(open.kind, "clarification-question");
      qRaw = Buffer.from(open.raw);
      const question = JSON.parse(qRaw);
      assert.equal(question.question_text, fixture.question.question_text);
      assert.equal(question.project_id, project);
      assert.equal(question.turn, 2);
      aRaw = packet({ ...fixture.answer, scope: question.scope, ticket: question.ticket,
        question_packet_sha256: sha256hex(qRaw) });
      const encrypted = Buffer.from(root.clarification(seq, aRaw).content);
      assert(!encrypted.includes(Buffer.from(fixture.answer.answer_text.trim())));
      return encrypted;
    },
  });
  const child = spawn(resolve(process.argv[2]), ["-I", "-B",
    fileURLToPath(new URL("./studio_clarification_binding_windows.py", import.meta.url))], {
    stdio: ["pipe", "pipe", "ignore"], shell: false, windowsHide: true,
    env: workerEnv(process.env, { maxCalls: config.maxCalls, deadline: carrier.deadline, clarification: true }),
  });
  const controller = new AbortController();
  child.stdin.on("error", () => controller.abort());
  const timer = setTimeout(() => { controller.abort(); child.kill(); }, 80_000);
  const exited = once(child, "close");
  const write = value => new Promise((done, reject) => {
    child.stdin.write(JSON.stringify(value) + "\n", error => error ? reject(error) : done());
  });
  let final = null;
  try {
    await write(carrier.clarificationInit);
    for await (const frame of frames(child.stdout)) {
      assert.equal(final, null);
      if (frame.op === "fixture-complete") {
        final = frame;
        child.stdin.end();
      } else await write(await carrier.turn(frame, controller.signal));
    }
    assert.equal((await exited)[0], 0);
    assert.deepEqual(final, { op: "fixture-complete", aclVerified: true, stockWorkerReturned: true });
    assert(exactOwnerProofUsed && artifacts.length === 2 && carrier.calls === 1);
    console.log("PASS: native private pipe, signed encrypted synthetic clarification, verified ACL and stock Studio loopback.");
  } finally {
    clearTimeout(timer);
    controller.abort();
    if (child.exitCode === null && child.signalCode === null) child.kill();
  }
}

main().catch(() => { console.error("FAIL: native synthetic clarification binding."); process.exitCode = 1; });
