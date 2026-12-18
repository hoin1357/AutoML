// Synthetic GitHub artifact/inbox carrier. No Studio, provider credentials, or model calls.
import { randomBytes } from "node:crypto";
import { existsSync, lstatSync, readFileSync, realpathSync, renameSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { setTimeout as sleep } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { artifactName, prepareRoot, runnerCodec, sha256hex } from "./hosted_dot_envelope.mjs";

export const REPO = "hoin1357/AutoML";
export const BRANCH = "ci/automl-hosted-dot-fixture";
export const CONFIG = ".github/dot-relay-smoke.public.json";
export const FILE = "request.ciphertext.json";
const LIMIT = 12_288;
const WAIT_MS = 240_000;
const assert = ok => { if (!ok) throw new Error("Hosted ciphertext fixture rejected"); };
const nonce = () => randomBytes(16).toString("hex");
const reply = Buffer.from('{"verified":"synthetic-carrier-fixture-only"}\n');

export function configFor(keyMaterial, launchNonce, expiresAt) {
  return { version: "hosted-dot-fixture.v1", nonce: launchNonce, expiresAt, pinned: keyMaterial };
}

function scopeFrom(config, commit, runId, attempt) {
  assert(config?.version === "hosted-dot-fixture.v1"
    && Object.keys(config).sort().join(",") === "expiresAt,nonce,pinned,version"
    && /^[a-f0-9]{32}$/.test(config.nonce) && Number.isSafeInteger(config.expiresAt)
    && config.expiresAt > Date.now() && config.expiresAt <= Date.now() + 7_200_000
    && /^[a-f0-9]{40}$/.test(commit) && Number.isSafeInteger(runId) && runId > 0 && attempt === 1
    && config.pinned && Object.keys(config.pinned).sort().join(",") === "encryption,signature");
  return { repository: REPO, commit, runId, attempt, nonce: config.nonce, expiresAt: config.expiresAt, maxCalls: 1 };
}

export function scopeForEnv(config, env) {
  assert(env.GITHUB_REPOSITORY === REPO && env.GITHUB_EVENT_NAME === "push"
    && env.GITHUB_REF === `refs/heads/${BRANCH}` && env.GITHUB_RUN_ATTEMPT === "1"
    && /^[1-9][0-9]{0,14}$/.test(env.GITHUB_RUN_ID ?? ""));
  return scopeFrom(config, env.GITHUB_SHA, Number(env.GITHUB_RUN_ID), 1);
}

export function inboxPath(scope) {
  return `.github/dot-relay-fixture-inbox/${scope.nonce}-${scope.runId}-a1.json`;
}

export function fixtureBody(ticket) {
  return Buffer.from(JSON.stringify({ ticket, model: "gpt-6.2-astra", effort: "ultra",
    schema_json: '{"type":"object"}', messages: [["user", "Synthetic carrier fixture; no model call."]] }) + "\n");
}

export function answerFixture(prepared, config, receipt, encrypted) {
  assert(Buffer.isBuffer(encrypted) && encrypted.length > 0 && encrypted.length <= LIMIT);
  assert(receipt.repository === REPO && receipt.workflow === "hosted-dot-fixture.yml" && receipt.branch === BRANCH
    && receipt.event === "push" && receipt.attempt === 1 && /^[a-f0-9]{64}$/.test(receipt.archiveSha256));
  const scope = scopeFrom(config, receipt.commit, receipt.runId, receipt.attempt);
  const root = prepared.bind(scope);
  const opened = root.accept(encrypted, receipt);
  assert(opened.raw.equals(fixtureBody(opened.ticket)));
  return { path: inboxPath(scope), ref: BRANCH, content: root.reply(reply).toString("utf8") };
}

function checkDirectory(dir) {
  const direct = resolve(dir);
  const st = lstatSync(direct);
  assert(realpathSync(direct) === direct && st.isDirectory() && (st.mode & 0o077) === 0);
  return direct;
}

function limitedFile(path) {
  const st = lstatSync(path);
  assert(st.isFile() && st.size > 0 && st.size <= LIMIT);
  return readFileSync(path);
}

function atomicSingle(dir, name, bytes) {
  const to = join(dir, name);
  assert(!existsSync(to));
  const stage = join(dir, `.${name}.${nonce()}.part`);
  writeFileSync(stage, bytes, { mode: 0o600, flag: "wx" });
  renameSync(stage, to);
}

export async function runFixture(dir, scope, pinned, waitMs = WAIT_MS) {
  const runner = runnerCodec(scope, pinned);
  const ticket = nonce();
  const out = runner.request(ticket, fixtureBody(ticket));
  assert(out.blob.length <= LIMIT);
  atomicSingle(dir, FILE, out.blob);
  atomicSingle(dir, "artifact-name", out.name);
  const deadline = Math.min(scope.expiresAt, Date.now() + waitMs);
  while (Date.now() < deadline) {
    const submitted = join(dir, "reply.ciphertext.json");
    if (existsSync(submitted)) {
      const accepted = runner.acceptReply(limitedFile(submitted));
      assert(accepted.ticket === ticket && accepted.appRequestSha256 === sha256hex(fixtureBody(ticket))
        && accepted.raw.equals(reply));
      atomicSingle(dir, "carrier-verdict", "verified\n");
      return;
    }
    await sleep(100);
  }
  throw new Error("Timed out");
}

async function checkedReply(res) {
  const reader = res.body.getReader();
  let len = 0;
  const pieces = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    len += value.length;
    if (len > LIMIT * 3) {
      await reader.cancel();
      throw new Error("Unexpected content size");
    }
    pieces.push(Buffer.from(value));
  }
  const value = JSON.parse(Buffer.concat(pieces).toString("utf8"));
  assert(value.type === "file" && value.encoding === "base64"
    && Number.isSafeInteger(value.size) && value.size > 0 && value.size <= LIMIT && typeof value.content === "string");
  const encoded = value.content.replace(/[\r\n]/g, "");
  const bytes = Buffer.from(encoded, "base64");
  assert(bytes.length === value.size && bytes.toString("base64") === encoded);
  return bytes;
}

export async function pollInbox(dir, scope, token) {
  assert(token);
  const url = new URL(`https://api.github.com/repos/${REPO}/contents/${inboxPath(scope)}`);
  url.searchParams.set("ref", BRANCH);
  const deadline = Math.min(scope.expiresAt, Date.now() + WAIT_MS);
  let received = false;
  while (Date.now() < deadline) {
    if (!received) {
      const result = await fetch(url, { redirect: "error", signal: AbortSignal.timeout(5_000),
        headers: { Authorization: `Bearer ${token}`, Accept: "application/vnd.github+json" } });
      if (result.status === 200) {
        atomicSingle(dir, "reply.ciphertext.json", await checkedReply(result));
        received = true;
      } else {
        await result.body?.cancel();
        assert(result.status === 404);
      }
    }
    if (existsSync(join(dir, "carrier-verdict"))) {
      assert(limitedFile(join(dir, "carrier-verdict")).toString() === "verified\n");
      console.log("Verified one synthetic ciphertext round trip; no model was called.");
      return;
    }
    await sleep(received ? 100 : 5000);
  }
  throw new Error("Timed out");
}

async function host() {
  const launchNonce = nonce();
  const prepared = prepareRoot(launchNonce);
  const config = configFor(prepared.pinned, launchNonce, Date.now() + 30 * 60_000);
  console.log(JSON.stringify({ config })); // Public keys only.
  const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
  const deadline = setTimeout(() => lines.close(), config.expiresAt - Date.now());
  try {
    for await (const line of lines) {
      assert(line.length <= LIMIT * 3);
      const { receipt, envelopeBase64 } = JSON.parse(line);
      const encrypted = Buffer.from(envelopeBase64, "base64");
      assert(encrypted.toString("base64") === envelopeBase64);
      console.log(JSON.stringify(answerFixture(prepared, config, receipt, encrypted)));
      return;
    }
    throw new Error("Host expired");
  } finally {
    clearTimeout(deadline);
    lines.close();
  }
}

async function main() {
  if (process.argv[2] === "host") return host();
  const dir = checkDirectory(process.argv[3]);
  const config = JSON.parse(limitedFile(CONFIG).toString("utf8"));
  const scope = scopeForEnv(config, process.env);
  if (process.argv[2] === "runner") return runFixture(dir, scope, config.pinned);
  assert(process.argv[2] === "poll");
  return pollInbox(dir, scope, process.env.GITHUB_TOKEN);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(() => {
    console.error("Synthetic ciphertext fixture did not verify.");
    process.exitCode = 1;
  });
}
