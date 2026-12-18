// Run-scoped ciphertext only. No alternate provider or synthetic answer on the real runner.
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { setTimeout as sleep } from "node:timers/promises";
import { runnerCodec, artifactName, sha256hex, CLARIFICATION_BINDING } from "./hosted_dot_envelope.mjs";
import { parseClarificationQuestion, parseClarificationAnswer } from "./hosted_dot_clarification.mjs";

export const REPO = "hoin1357/AutoML";
export const BRANCH = "ci/automl-hosted-dot-studio";
export const CONFIG = ".github/dot-relay-studio.public.json";
export const WORKFLOW = "hosted-dot-studio.yml";
export const FILE = "request.ciphertext.json";
export const MAX_REQUEST = 524_288;
export const MAX_RESPONSE = 262_144;
export const OUTBOUND_BYTES = 705_024;
export const INBOUND_BYTES = 354_304;
export const MAX_FRAME = OUTBOUND_BYTES + 4096;
const MAX_REPORT_FILE = 131_072;
const MAX_REPORT_ARCHIVE = 352_000;
const allowedRoles = new Set(["consultation", "ontology", "ontology_preview", "split_designer",
  "ontology_search_eda", "model_design", "model_lab_advisor", "customer_report"]);
const stopReasons = new Set(["startup_failed", "await_operator", "operator_declined", "deadline",
  "search_runtime_exhausted", "search_transport_failed", "search_candidate_failed", "search_complete_no_report",
  "report_failed", "static_active_date_inputs", "unknown"]);
const searchAttempts = new Set(["reserved", "completed", "failed", "runtime_exhausted", "unknown"]);
const hex64 = /^[a-f0-9]{64}$/;
const ticketPattern = /^[a-f0-9]{32}$/;
export const check = ok => { if (!ok) throw new Error("Hosted Studio carrier stopped."); };
const keys = (obj, names) => obj && typeof obj === "object"
  && Object.keys(obj).sort().join(",") === names;
const utf8 = raw => new TextDecoder("utf-8", { fatal: true }).decode(raw);

export function base64(value, maxBytes) {
  check(typeof value === "string" && value.length <= Math.ceil(maxBytes / 3) * 4);
  const raw = Buffer.from(value, "base64");
  check(raw.length > 0 && raw.length <= maxBytes && raw.toString("base64") === value);
  return raw;
}

export function scopeFrom(config, commit, runId, attempt) {
  const optIn = Object.hasOwn(config ?? {}, "reportDelivery");
  const clarification = config?.version === "hosted-dot-studio.clarification.v1";
  check((clarification
    ? keys(config, "clarificationProjectId,expiresAt,maxCalls,maxClarifications,maxOperatorReplies,maxSeconds,nonce,pinned,version")
      && config.maxClarifications === 1 && typeof config.clarificationProjectId === "string"
      && ticketPattern.test(config.clarificationProjectId)
    : keys(config, `expiresAt,maxCalls,maxOperatorReplies,maxSeconds,nonce,pinned${optIn ? ",reportDelivery" : ""},version`)
      && config.version === "hosted-dot-studio.v1" && (!optIn || typeof config.reportDelivery === "boolean"))
    && Number.isSafeInteger(config.maxOperatorReplies) && config.maxOperatorReplies >= 0 && config.maxOperatorReplies <= 1
    && ticketPattern.test(config.nonce)
    && Number.isSafeInteger(config.expiresAt) && config.expiresAt > Date.now()
    && config.expiresAt <= Date.now() + 60 * 60_000
    && Number.isSafeInteger(config.maxCalls) && config.maxCalls >= 1 && config.maxCalls <= 18
    && Number.isSafeInteger(config.maxSeconds) && config.maxSeconds >= 30 && config.maxSeconds <= 900
    && keys(config.pinned, "encryption,signature") && /^[a-f0-9]{40}$/.test(commit)
    && Number.isSafeInteger(runId) && runId > 0 && attempt === 1);
  return { repository: REPO, commit, runId, attempt, nonce: config.nonce,
    maxCalls: config.maxCalls + config.maxOperatorReplies + (clarification ? 1 : 0), expiresAt: config.expiresAt,
    ...(config.reportDelivery === true ? { reportDelivery: true } : {}),
    ...(clarification ? { clarificationVersion: CLARIFICATION_BINDING, clarificationProjectId: config.clarificationProjectId } : {}) };
}

export function scopeForEnv(config, env) {
  check(env.GITHUB_REPOSITORY === REPO && env.GITHUB_EVENT_NAME === "push"
    && env.GITHUB_REF === `refs/heads/${BRANCH}` && env.GITHUB_RUN_ATTEMPT === "1"
    && env.GITHUB_WORKFLOW_REF === `${REPO}/.github/workflows/${WORKFLOW}@refs/heads/${BRANCH}`
    && /^[1-9][0-9]{0,14}$/.test(env.GITHUB_RUN_ID ?? ""));
  return scopeFrom(config, env.GITHUB_SHA, Number(env.GITHUB_RUN_ID), 1);
}

export function inboxPath(scope, seq) {
  check(Number.isSafeInteger(seq) && seq >= 1 && seq <= scope.maxCalls);
  return `.github/dot-relay-studio-inbox/${scope.nonce}-${scope.runId}-a1-${seq}.json`;
}

export function appPacket(raw, ticket) {
  check(Buffer.isBuffer(raw) && raw.length > 0 && raw.length <= MAX_REQUEST);
  const value = JSON.parse(utf8(raw));
  check(keys(value, "effort,expires_at,messages,model,project_id,requested_max_output_tokens,role,schema_json,schema_name,ticket")
    && value.ticket === ticket && ticketPattern.test(ticket) && ticketPattern.test(value.project_id)
    && value.model === "gpt-6.2-astra" && value.effort === "ultra" && allowedRoles.has(value.role)
    && Number.isFinite(value.expires_at)
    && /^[A-Za-z][A-Za-z0-9_]{0,100}$/.test(value.schema_name)
    && typeof value.schema_json === "string" && value.schema_json.length > 1
    && Array.isArray(value.messages) && value.messages.length && value.messages.length <= 16
    && value.messages.every(message => Array.isArray(message) && message.length === 2
      && ["system", "user", "assistant"].includes(message[0]) && typeof message[1] === "string")
    && (value.requested_max_output_tokens === null || (
      Number.isSafeInteger(value.requested_max_output_tokens) && value.requested_max_output_tokens >= 1)));
  return value;
}

export function operatorPacket(raw, ticket) {
  check(Buffer.isBuffer(raw) && raw.length <= 196_608);
  const offer = JSON.parse(utf8(raw));
  check(keys(offer, "expires_at,kind,offer_sha256,offer_text,project_id,ticket,turn")
    && offer.kind === "operator-offer" && offer.ticket === ticket && ticketPattern.test(ticket)
    && ticketPattern.test(offer.project_id) && Number.isSafeInteger(offer.turn) && offer.turn > 0
    && Number.isFinite(offer.expires_at) && typeof offer.offer_text === "string"
    && Buffer.byteLength(offer.offer_text) > 0 && Buffer.byteLength(offer.offer_text) <= 32_768
    && hex64.test(offer.offer_sha256) && offer.offer_sha256 === sha256hex(Buffer.from(offer.offer_text)));
  return offer;
}

export function operatorDecision(offer, raw) {
  check(Buffer.isBuffer(raw) && raw.length <= 1024);
  const answer = JSON.parse(utf8(raw));
  check(keys(answer, "choice,offer_sha256,project_id,ticket,turn") && ["accept", "decline"].includes(answer.choice)
    && ["offer_sha256", "project_id", "ticket", "turn"].every(key => answer[key] === offer[key]));
  return answer;
}

function reportFacts(evidence) {
  return keys(evidence, "completed_search_fits,completed_search_folds,holdout_scored,report_bytes,report_sha256,selected_candidate")
    && typeof evidence.report_sha256 === "string" && hex64.test(evidence.report_sha256)
    && Number.isSafeInteger(evidence.report_bytes) && evidence.report_bytes > 0 && evidence.report_bytes <= 33_554_432
    && evidence.holdout_scored === false && typeof evidence.selected_candidate === "boolean"
    && [evidence.completed_search_fits, evidence.completed_search_folds].every(value =>
      value === null || (Number.isSafeInteger(value) && value >= 0 && value <= 1_000_000));
}

// Reusable at both ends. Returns exact bytes, never rendered/reserialized reports.
export function reportPacket(raw, reportSha256, reportBytes) {
  check(Buffer.isBuffer(raw) && raw.length > 0 && raw.length <= MAX_REPORT_ARCHIVE);
  const packet = JSON.parse(utf8(raw));
  check(Buffer.from(JSON.stringify(packet)).equals(raw)
    && keys(packet, "files,version") && packet.version === "hosted-studio-report.v1"
    && keys(packet.files, "customer_report.json,customer_report.md"));
  const decoded = {};
  for (const name of ["customer_report.json", "customer_report.md"]) {
    const file = packet.files[name];
    check(keys(file, "base64,bytes,sha256") && Number.isSafeInteger(file.bytes)
      && file.bytes > 0 && file.bytes <= MAX_REPORT_FILE && hex64.test(file.sha256));
    const payload = base64(file.base64, MAX_REPORT_FILE);
    check(payload.length === file.bytes && sha256hex(payload) === file.sha256);
    utf8(payload); // Exact byte preservation with a text-only delivery boundary.
    if (name === "customer_report.json") {
      check(file.sha256 === reportSha256 && file.bytes === reportBytes);
      const original = JSON.parse(utf8(payload));
      check(original && typeof original === "object" && !Array.isArray(original));
    }
    decoded[name] = payload;
  }
  return decoded;
}

function searchFacts(search) {
  return keys(search, "completed_search_fits,completed_search_folds,last_search_attempt,selected_candidate")
    && typeof search.selected_candidate === "boolean" && searchAttempts.has(search.last_search_attempt)
    && [search.completed_search_fits, search.completed_search_folds].every(value =>
      value === null || (Number.isSafeInteger(value) && value >= 0 && value <= 1_000_000));
}

async function readReply(response) {
  const reader = response.body?.getReader();
  check(reader);
  let size = 0;
  const parts = [];
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      size += value.length;
      check(size <= INBOUND_BYTES * 2 + 16_384);
      parts.push(Buffer.from(value));
    }
  } finally {
    try { await reader.cancel(); } catch { /* already closed */ }
  }
  const result = JSON.parse(utf8(Buffer.concat(parts)));
  check(result.type === "file" && result.encoding === "base64" && typeof result.content === "string"
    && Number.isSafeInteger(result.size) && result.size > 0 && result.size <= INBOUND_BYTES);
  const raw = base64(result.content.replace(/[\r\n]/g, ""), INBOUND_BYTES);
  check(raw.length === result.size);
  return raw;
}

export function githubInbox(scope, token, fetcher = fetch, pauseMs = 2500) {
  check(typeof token === "string" && token.length > 0);
  return async (seq, deadline, signal) => {
    const path = inboxPath(scope, seq);
    const url = new URL(`https://api.github.com/repos/${REPO}/contents/${path}`);
    url.searchParams.set("ref", BRANCH);
    while (Date.now() < deadline && !signal.aborted) {
      const response = await fetcher(url, {
        method: "GET", redirect: "error",
        signal: AbortSignal.any([signal, AbortSignal.timeout(Math.max(1, Math.min(5000, deadline - Date.now())))]),
        headers: { Authorization: `Bearer ${token}`, Accept: "application/vnd.github+json" },
      });
      if (response.status === 200) return await readReply(response);
      await response.body?.cancel();
      check(response.status === 404); // Treat all other errors as final; no retries or alternate refs.
      await sleep(Math.max(1, Math.min(pauseMs, deadline - Date.now())), undefined, { signal });
    }
    check(false);
  };
}

export function toolkitUploader(client, root = tmpdir()) {
  return async (name, cipher) => {
    check(/^dot-[a-f0-9]{32}-a1-(?:[1-9][0-9]*|report)$/.test(name) && Buffer.isBuffer(cipher)
      && cipher.length > 0 && cipher.length <= OUTBOUND_BYTES);
    const dir = await mkdtemp(join(root, "dot-cipher-"));
    try {
      const fullPath = join(dir, FILE);
      await writeFile(fullPath, cipher, { flag: "wx", mode: 0o600 });
      const receipt = await client.uploadArtifact(name, [fullPath], dir, { retentionDays: 1, compressionLevel: 0 });
      check(Number.isSafeInteger(receipt.id) && receipt.id > 0 && hex64.test(receipt.digest ?? ""));
      return { id: receipt.id, digest: receipt.digest };
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  };
}

export function createCarrier(config, scope, { upload, readInbox }) {
  const codec = runnerCodec(scope, config.pinned);
  const deadline = Math.min(scope.expiresAt, Date.now() + config.maxSeconds * 1000);
  const clarificationEnabled = scope.clarificationVersion === CLARIFICATION_BINDING && config.maxClarifications === 1;
  const init = clarificationEnabled ? Object.freeze({
    op: "clarification-init", projectId: scope.clarificationProjectId, scope: codec.clarificationScope,
  }) : undefined;
  let count = 0, turns = 0, operatorReplies = 0, clarified = false, active = false, failed = false;
  let project = init?.projectId, reportExport;
  const approvedTurns = new Set();
  return {
    get deadline() { return deadline; },
    get calls() { return turns; },
    get clarificationInit() { return init; },
    async turn(frame, signal) {
      const operator = frame?.op === "operator-offer";
      const clarification = frame?.op === "clarification-question";
      check(!active && !failed && !signal.aborted && count < scope.maxCalls
        && keys(frame, "expiresAt,op,requestBase64,requestSha256,ticket")
        && (operator ? operatorReplies < config.maxOperatorReplies : clarification
          ? clarificationEnabled && !clarified && turns > 0
          : frame.op === "turn" && turns < config.maxCalls)
        && ticketPattern.test(frame.ticket) && hex64.test(frame.requestSha256)
        && Number.isSafeInteger(frame.expiresAt) && frame.expiresAt > Date.now() && frame.expiresAt <= deadline);
      active = true;
      try {
        const raw = base64(frame.requestBase64, MAX_REQUEST);
        check(sha256hex(raw) === frame.requestSha256);
        const request = clarification ? parseClarificationQuestion(raw, init.scope, Date.now())
          : operator ? operatorPacket(raw, frame.ticket) : appPacket(raw, frame.ticket);
        check(frame.expiresAt <= (clarification ? request.expires_ms : Math.floor(request.expires_at * 1000))
          && request.ticket === frame.ticket && (!project || project === request.project_id));
        project ??= request.project_id;
        if (operator) {
          check(!approvedTurns.has(request.turn));
          approvedTurns.add(request.turn);
          operatorReplies++;
        } else if (clarification) clarified = true; // reserve before any outbound ciphertext
        else turns++;
        const out = codec.request(frame.ticket, raw, { operator, clarification });
        const seq = ++count;
        check(out.name === artifactName(scope, seq) && out.blob.length <= OUTBOUND_BYTES
          && Date.now() < frame.expiresAt && !signal.aborted);
        await upload(out.name, out.blob);
        check(Date.now() < frame.expiresAt && !signal.aborted);
        const encrypted = await readInbox(seq, frame.expiresAt, signal);
        check(Buffer.isBuffer(encrypted) && encrypted.length <= INBOUND_BYTES
          && Date.now() < frame.expiresAt && !signal.aborted);
        const response = codec.acceptReply(encrypted);
        check(response.ticket === frame.ticket && response.appRequestSha256 === frame.requestSha256
          && response.raw.length <= MAX_RESPONSE && utf8(response.raw).trim().length > 0);
        if (operator) operatorDecision(request, response.raw);
        if (clarification) parseClarificationAnswer(response.raw, raw, init.scope, Date.now());
        return { op: clarification ? "clarification-reply" : operator ? "operator-reply" : "reply",
          ticket: frame.ticket, requestSha256: frame.requestSha256,
          responseBase64: response.raw.toString("base64") };
      } catch {
        failed = true;
        throw new Error("Hosted Studio carrier stopped; no retry.");
      } finally {
        active = false;
      }
    },
    finish(frame) {
      const reason = Object.hasOwn(frame ?? {}, "stopReason");
      const search = Object.hasOwn(frame ?? {}, "search");
      const report = Object.hasOwn(frame ?? {}, "reportArchiveBase64");
      const fields = `calls,evidence,officialEvaluation,op,operatorReplies,phase${report ? ",reportArchiveBase64" : ""},reportCreated${search ? ",search" : ""},status${reason ? ",stopReason" : ""}`;
      check(!active && !failed && keys(frame, fields)
        && (!reason || (frame.status !== "reported" && stopReasons.has(frame.stopReason)))
        && (frame.stopReason !== "static_active_date_inputs" || (frame.status === "stopped"
          && frame.phase === "split" && frame.reportCreated === false && frame.evidence === null && !search))
        && (!search || searchFacts(frame.search))
        && frame.op === "finish" && frame.calls === turns && frame.operatorReplies === operatorReplies
        && frame.officialEvaluation === false && (frame.evidence === null || (frame.reportCreated && reportFacts(frame.evidence)))
        && typeof frame.reportCreated === "boolean" && ["reported", "stopped", "failed"].includes(frame.status)
        && ["startup", "intake", "consultation", "awaiting_user", "ontology", "split", "search", "report", "unknown"].includes(frame.phase)
        && (frame.status !== "reported" || (turns > 0 && frame.reportCreated))
        && (!report || (scope.reportDelivery && frame.status === "reported" && frame.evidence !== null)));
      failed = true; // Terminal; never reopen.
      if (report) {
        try {
          const raw = base64(frame.reportArchiveBase64, MAX_REPORT_ARCHIVE);
          const { report_sha256, report_bytes } = frame.evidence;
          reportPacket(raw, report_sha256, report_bytes);
          reportExport = codec.sealReport(raw, report_sha256);
        } catch {
          // Malformed delivery cannot change the valid app terminal verdict or escape by stdout.
          reportExport = undefined;
        }
      }
      return { calls: turns, operatorReplies, status: frame.status, phase: frame.phase,
        reportCreated: frame.reportCreated, evidence: frame.evidence, officialEvaluation: false,
        actualModelVerified: false, usageVerified: false,
        ...(reason ? { stopReason: frame.stopReason } : {}), ...(search ? { search: frame.search } : {}) };
    },
    async publishReport() {
      if (!scope.reportDelivery) return null;
      const packet = reportExport;
      reportExport = null; // Any outcome consumes the one upload opportunity.
      if (!packet || Date.now() + 5000 >= deadline) return { status: "not_delivered" };
      try {
        const result = await upload(packet.name, packet.blob);
        check(Date.now() < deadline && Number.isSafeInteger(result?.id) && result.id > 0 && hex64.test(result.digest));
        return { status: "encrypted", name: packet.name, artifactId: result.id,
          archiveSha256: result.digest, envelopeSha256: sha256hex(packet.blob) };
      } catch {
        return { status: "not_delivered" };
      }
    },
  };
}
