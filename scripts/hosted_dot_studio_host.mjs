// Trusted root only: the GitHub operator verifies exact independent run/artifact receipts before opening.
// Plain app requests and raw model replies are never printed; keep them in the private host directory.
import { constants as C } from "node:fs";
import { lstat, mkdir, open, realpath, writeFile } from "node:fs/promises";
import { randomBytes } from "node:crypto";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { frames } from "../.github/actions/hosted-dot-studio/index.mjs";
import { artifactName, prepareRoot, reportArtifactName, sha256hex, CLARIFICATION_BINDING } from "./hosted_dot_envelope.mjs";
import { parseClarificationQuestion } from "./hosted_dot_clarification.mjs";
import { BRANCH, REPO, WORKFLOW, INBOUND_BYTES, OUTBOUND_BYTES, MAX_RESPONSE, appPacket, check,
  inboxPath, operatorPacket, operatorDecision, reportPacket, scopeFrom } from "./hosted_dot_studio_carrier.mjs";

async function rawFile(path, cap) {
  const file = await open(path, C.O_RDONLY | C.O_NOFOLLOW | C.O_NONBLOCK);
  try {
    const st = await file.stat();
    check(st.isFile() && st.nlink === 1 && st.uid === process.getuid() && !(st.mode & 0o077)
      && st.size > 0 && st.size <= cap);
    const bytes = Buffer.alloc(cap + 1);
    const { bytesRead } = await file.read(bytes, 0, cap + 1);
    check(bytesRead === st.size);
    return bytes.subarray(0, bytesRead);
  } finally {
    await file.close();
  }
}

export function rootHost(config, prepared, { expectedRun, verifyDirectOwnerAuthorization } = {}) {
  // The root must supply the independently verified authorized launch, not
  // select a run by whichever same-repo artifact is opened first.
  const liveClarification = config?.version === "hosted-dot-studio.clarification.v1";
  let approvedRun;
  if (liveClarification) {
    check(expectedRun && typeof expectedRun === "object" && !Array.isArray(expectedRun)
      && Object.keys(expectedRun).sort().join(",") === "attempt,commit,runId"
      && typeof expectedRun.commit === "string" && /^[a-f0-9]{40}$/.test(expectedRun.commit)
      && Number.isSafeInteger(expectedRun.runId) && expectedRun.runId > 0 && expectedRun.attempt === 1
      && typeof verifyDirectOwnerAuthorization === "function");
    approvedRun = Object.freeze({ commit: expectedRun.commit, runId: expectedRun.runId, attempt: 1 });
  } else check(expectedRun === undefined && verifyDirectOwnerAuthorization === undefined);
  let scope, codec, current, count = 0, llmTurns = 0, operatorReplies = 0, project, reportOpened = false;
  let clarified = false;
  const operatorTurns = new Set();
  return {
    open(receipt, blob) {
      if (approvedRun) check(receipt && receipt.commit === approvedRun.commit
        && receipt.runId === approvedRun.runId && receipt.attempt === approvedRun.attempt);
      const nextScope = scopeFrom(config, receipt.commit, receipt.runId, receipt.attempt);
      check(!current && !reportOpened && receipt.repository === REPO && receipt.branch === BRANCH
        && receipt.workflow === WORKFLOW && receipt.event === "push" && receipt.attempt === 1
        && /^[a-f0-9]{64}$/.test(receipt.archiveSha256) && /^[a-f0-9]{64}$/.test(receipt.envelopeSha256)
        && Buffer.isBuffer(blob) && blob.length <= OUTBOUND_BYTES && receipt.envelopeSha256 === sha256hex(blob)
        && count < nextScope.maxCalls && receipt.name === artifactName(nextScope, count + 1));
      if (!scope) {
        scope = nextScope;
        codec = prepared.bind(scope);
      } else {
        check(nextScope.runId === scope.runId && nextScope.commit === scope.commit);
      }
      const opened = codec.accept(blob, receipt);
      const app = opened.clarification ? parseClarificationQuestion(opened.raw, opened.clarificationScope, Date.now())
        : opened.operator ? operatorPacket(opened.raw, opened.ticket) : appPacket(opened.raw, opened.ticket);
      const expiresAt = opened.clarification ? app.expires_ms : Math.floor(app.expires_at * 1000);
      check(Date.now() < expiresAt && (!project || project === app.project_id));
      project ??= app.project_id;
      if (opened.operator) {
        check(operatorReplies < config.maxOperatorReplies && !operatorTurns.has(app.turn));
        operatorTurns.add(app.turn);
        operatorReplies++;
      } else if (opened.clarification) {
        check(scope.clarificationVersion === CLARIFICATION_BINDING && !clarified && llmTurns > 0);
        clarified = true;
      } else check(llmTurns++ < config.maxCalls);
      current = { seq: ++count, expiresAt: Math.min(expiresAt, scope.expiresAt),
        ...(opened.operator ? { offer: app } : {}),
        ...(opened.clarification ? { clarification: app, questionPacketSha256: opened.appRequestSha256 } : {}) };
      return { seq: current.seq, expiresAt: current.expiresAt, raw: opened.raw,
        appRequestSha256: opened.appRequestSha256, ticket: opened.ticket,
        ...(opened.operator ? { kind: "operator-offer", turn: app.turn, offerSha256: app.offer_sha256 }
          : opened.clarification ? { kind: "clarification-question", turn: app.turn,
            questionPacketSha256: opened.appRequestSha256, questionSha256: app.question_sha256 }
          : { kind: "model-turn", role: app.role, schemaName: app.schema_name }) };
    },
    openReport(receipt, blob, expected) {
      check(scope?.reportDelivery && !reportOpened && !current && llmTurns > 0
        && expected?.status === "reported" && expected.reportCreated === true && expected.officialEvaluation === false
        && expected.reportDelivery?.status === "encrypted" && expected.evidence?.holdout_scored === false
        && receipt.repository === REPO && receipt.branch === BRANCH && receipt.workflow === WORKFLOW
        && receipt.event === "push" && receipt.attempt === 1 && receipt.runId === scope.runId && receipt.commit === scope.commit
        && receipt.name === reportArtifactName(scope) && expected.reportDelivery.name === receipt.name
        && Number.isSafeInteger(receipt.artifactId) && receipt.artifactId > 0
        && receipt.artifactId === expected.reportDelivery.artifactId
        && /^[a-f0-9]{64}$/.test(receipt.archiveSha256) && receipt.archiveSha256 === expected.reportDelivery.archiveSha256
        && /^[a-f0-9]{64}$/.test(receipt.envelopeSha256) && receipt.envelopeSha256 === expected.reportDelivery.envelopeSha256
        && Buffer.isBuffer(blob) && blob.length <= OUTBOUND_BYTES && receipt.envelopeSha256 === sha256hex(blob));
      reportOpened = true;
      const { report_sha256, report_bytes } = expected.evidence;
      const raw = codec.acceptReport(blob, receipt, report_sha256);
      return reportPacket(raw, report_sha256, report_bytes);
    },
    reply(seq, raw) {
      check(current && !current.offer && !current.clarification);
      return send(seq, raw);
    },
    clarification(seq, raw) {
      check(current?.clarification && seq === current.seq && Date.now() < current.expiresAt);
      const questionPacketSha256 = current.questionPacketSha256;
      return send(seq, raw, { verifyHumanAuthorization: (question, answer, binding) =>
        verifyDirectOwnerAuthorization(question, answer, binding, questionPacketSha256) === true });
    },
    decision(seq, offerSha256, choice) {
      check(current?.offer && seq === current.seq && offerSha256 === current.offer.offer_sha256
        && ["accept", "decline"].includes(choice));
      const { ticket, project_id, turn, offer_sha256 } = current.offer;
      const raw = Buffer.from(JSON.stringify({ ticket, project_id, turn, offer_sha256, choice }));
      operatorDecision(current.offer, raw);
      return send(seq, raw);
    },
  };

  function send(seq, raw, authority) {
      check(current && seq === current.seq && Date.now() < current.expiresAt
        && Buffer.isBuffer(raw) && raw.length > 0 && raw.length <= MAX_RESPONSE
        && new TextDecoder("utf-8", { fatal: true }).decode(raw).trim().length > 0);
      current = null;
      const encrypted = codec.reply(raw, authority);
      check(encrypted.length <= INBOUND_BYTES);
      return { path: inboxPath(scope, seq), ref: BRANCH, content: encrypted.toString("utf8") };
  }
}

async function main() {
  check(process.platform === "linux" && [5, 6, 7].includes(process.argv.length)
    && (process.argv.length < 7 || process.argv[6] === "report"));
  const dir = resolve(process.argv[2]);
  const st = await lstat(dir);
  check(st.isDirectory() && st.uid === process.getuid() && !(st.mode & 0o077) && dir === await realpath(dir));
  const nonce = randomBytes(16).toString("hex");
  const prepared = prepareRoot(nonce);
  const config = { version: "hosted-dot-studio.v1", nonce, expiresAt: Date.now() + 30 * 60_000,
    maxCalls: Number(process.argv[3]), maxSeconds: Number(process.argv[4]),
    maxOperatorReplies: Number(process.argv[5] ?? "0"), pinned: prepared.pinned,
    ...(process.argv[6] === "report" ? { reportDelivery: true } : {}) };
  // Validate run-level config before printing the only pushable object. No private keys on disk.
  scopeFrom(config, "a".repeat(40), 1, 1);
  const host = rootHost(config, prepared);
  const expiry = setTimeout(() => process.exit(1), config.expiresAt - Date.now()).unref();
  console.log(JSON.stringify({ config }));
  let seq = 1;
  try {
    for await (const frame of frames(process.stdin, 4096)) {
      if (frame.op === "stop") return;
      if (frame.op === "open") {
        const blob = await rawFile(join(dir, `out-${seq}.cipher`), OUTBOUND_BYTES);
        const { raw, ...summary } = host.open(frame.receipt, blob);
        const request = join(dir, `request-${seq}.raw`);
        const response = summary.kind === "model-turn" ? join(dir, `response-${seq}.raw`) : undefined;
        await writeFile(request, raw, { flag: "wx", mode: 0o600 });
        console.log(JSON.stringify({ ...summary, request, response }));
      } else if (frame.op === "open-report") {
        const blob = await rawFile(join(dir, "out-report.cipher"), OUTBOUND_BYTES);
        const files = host.openReport(frame.receipt, blob, frame.expected);
        const output = join(dir, "verified-app-report");
        await mkdir(output, { mode: 0o700 });
        for (const [name, bytes] of Object.entries(files))
          await writeFile(join(output, name), bytes, { flag: "wx", mode: 0o600 });
        console.log(JSON.stringify({ kind: "verified-app-report", directory: output }));
      } else if (frame.op === "operator-decision") {
        check(frame.seq === seq);
        console.log(JSON.stringify(host.decision(seq++, frame.offerSha256, frame.choice)));
      } else {
        check(frame.op === "reply" && frame.seq === seq);
        const raw = await rawFile(join(dir, `response-${seq}.raw`), MAX_RESPONSE);
        console.log(JSON.stringify(host.reply(seq++, raw)));
      }
    }
  } finally {
    clearTimeout(expiry);
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(() => { console.error("Hosted Studio relay stopped without retry."); process.exitCode = 1; });
}
