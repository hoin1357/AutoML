// Offline codec for a future GitHub-hosted Dot relay. No network, logging, or key-file I/O.
import {
  createCipheriv, createDecipheriv, createHash, createPublicKey, diffieHellman,
  generateKeyPairSync, hkdfSync, randomBytes, sign, verify,
} from "node:crypto";

import { parseClarificationAnswer, parseClarificationQuestion } from "./hosted_dot_clarification.mjs";

const REHEARSAL = "studio-clarification.v1";
export const CLARIFICATION_BINDING = "studio-clarification.live-binding.v1";
const clarificationEnabled = scope => scope.clarificationRehearsal === REHEARSAL
  || scope.clarificationVersion === CLARIFICATION_BINDING;
const json = value => Buffer.from(JSON.stringify(value), "utf8");
const b64 = value => value.toString("base64url");
const hash = value => createHash("sha256").update(value).digest();
export const sha256hex = value => hash(value).toString("hex");
const MAX_RAW = 1_048_576;
const MAX_ENVELOPE = 1_500_000;
const ticketPattern = /^[a-f0-9]{32}$/;
const hex64 = /^[a-f0-9]{64}$/;
const check = condition => {
  if (!condition) throw new Error("Hosted relay envelope or scope rejected");
};
const keyBytes = key => key.export({ format: "der", type: "spki" }).toString("base64url");

function decode(value, max) {
  check(typeof value === "string" && value.length <= max * 2 && /^[A-Za-z0-9_-]+$/.test(value));
  const decoded = Buffer.from(value, "base64url");
  check(decoded.length <= max && b64(decoded) === value);
  return decoded;
}

function publicKey(value, type) {
  const key = createPublicKey({ key: decode(value, 64), format: "der", type: "spki" });
  check(key.asymmetricKeyType === type && keyBytes(key) === value);
  return key;
}

function scopeOf(scope) {
  const { repository, commit, runId, attempt, nonce, expiresAt, maxCalls } = scope;
  check(repository === "hoin1357/AutoML" && /^[a-f0-9]{40}$/.test(commit)
    && Number.isSafeInteger(runId) && runId > 0 && attempt === 1 && ticketPattern.test(nonce)
    && Number.isSafeInteger(expiresAt) && expiresAt > Date.now() && expiresAt <= Date.now() + 7_200_000
    && Number.isSafeInteger(maxCalls) && maxCalls > 0 && maxCalls <= 80
    // The production scope parser does not admit this rehearsal-only opt-in.
    && ((!Object.hasOwn(scope, "clarificationRehearsal") && !Object.hasOwn(scope, "clarificationVersion")
          && !Object.hasOwn(scope, "clarificationProjectId"))
      || (clarificationEnabled(scope) && scope.reportDelivery !== true
        && Object.hasOwn(scope, "clarificationRehearsal") !== Object.hasOwn(scope, "clarificationVersion")
        && typeof scope.clarificationProjectId === "string" && ticketPattern.test(scope.clarificationProjectId))));
  return Object.freeze({ repository, commit, runId, attempt, nonce, expiresAt, maxCalls,
    ...(scope.reportDelivery === true ? { reportDelivery: true } : {}),
    ...(scope.clarificationRehearsal === REHEARSAL ? { clarificationRehearsal: REHEARSAL, clarificationProjectId: scope.clarificationProjectId } : {}),
    ...(scope.clarificationVersion === CLARIFICATION_BINDING
      ? { clarificationVersion: CLARIFICATION_BINDING, clarificationProjectId: scope.clarificationProjectId } : {}) });
}

function header(scope, direction, ticket, seq, runner, request = null) {
  check(ticketPattern.test(ticket) && Number.isSafeInteger(seq) && (direction === "report"
    ? scope.reportDelivery === true && seq === 0 : seq > 0 && seq <= scope.maxCalls));
  if (["reply", "operator-reply", "clarification-reply", "report"].includes(direction)) check(hex64.test(request));
  const version = scope.clarificationVersion === CLARIFICATION_BINDING ? "automl-dot-hosted-clarification.v1"
    : scope.clarificationRehearsal === REHEARSAL ? "automl-dot-hosted-clarification-rehearsal.v1" : "automl-dot-hosted.v1";
  return { version, scope, direction, ticket, seq, runner, request };
}

function clarificationScope(scope, runner) {
  check(clarificationEnabled(scope));
  return Object.freeze({
    repository: scope.repository, branch: "ci/automl-hosted-dot-studio", workflow: "hosted-dot-studio.yml",
    commit: scope.commit, run_id: scope.runId, attempt: scope.attempt, nonce: scope.nonce,
    runner_sha256: sha256hex(decode(runner, 64)), expires_ms: scope.expiresAt,
  });
}

function checkClarificationQuestion(raw, ticket, scope, runner) {
  const question = parseClarificationQuestion(raw, clarificationScope(scope, runner), Date.now());
  check(question.ticket === ticket && question.project_id === scope.clarificationProjectId);
}

const replyDirection = current => current.clarificationRaw ? "clarification-reply"
  : current.operator ? "operator-reply" : "reply";

function symmetric(privateKey, peer, header) {
  const shared = diffieHellman({ privateKey, publicKey: peer });
  return Buffer.from(hkdfSync("sha256", shared, hash(json(header.scope)), json(header), 32));
}

function seal(raw, header, privateKey, peer, signer = null) {
  check(Buffer.isBuffer(raw) && raw.length > 0 && raw.length <= MAX_RAW);
  const iv = randomBytes(12);
  const cipher = createCipheriv("aes-256-gcm", symmetric(privateKey, peer, header), iv);
  cipher.setAAD(json(header));
  const encrypted = Buffer.concat([cipher.update(raw), cipher.final()]);
  const payload = { header, iv: b64(iv), ciphertext: b64(encrypted), tag: b64(cipher.getAuthTag()) };
  return json({ ...payload, signature: signer ? b64(sign(null, json(payload), signer)) : null });
}

function parse(blob) {
  check(Buffer.isBuffer(blob) && blob.length <= MAX_ENVELOPE);
  const body = JSON.parse(blob.toString("utf8"));
  check(body !== null && json(body).equals(blob)); // Reject duplicate keys and alternate encodings.
  check(Object.keys(body).join(",") === "header,iv,ciphertext,tag,signature");
  return body;
}

function open(body, expected, privateKey, peer, signer = null) {
  check(json(body.header).equals(json(expected)));
  const { signature, ...payload } = body;
  if (signer) check(verify(null, json(payload), signer, decode(signature, 64)));
  else check(signature === null);
  const iv = decode(body.iv, 12);
  const tag = decode(body.tag, 16);
  check(iv.length === 12 && tag.length === 16);
  const decipher = createDecipheriv("aes-256-gcm", symmetric(privateKey, peer, expected), iv);
  decipher.setAAD(json(expected));
  decipher.setAuthTag(tag);
  return Buffer.concat([decipher.update(decode(body.ciphertext, MAX_RAW)), decipher.final()]);
}

function checkAppRequest(raw, ticket, operator = false) {
  const request = JSON.parse(raw.toString("utf8"));
  check(request?.kind !== "clarification-question" && request?.kind !== "clarification-answer");
  if (operator) {
    check(request?.ticket === ticket && request.kind === "operator-offer");
    return;
  }
  check(request?.ticket === ticket && request.model === "gpt-6.2-astra" && request.effort === "ultra"
    && typeof request.schema_json === "string" && Array.isArray(request.messages));
}

export function artifactName(scope, seq) {
  return `dot-${scope.nonce}-a${scope.attempt}-${seq}`;
}
export const reportArtifactName = scope => artifactName(scope, "report");
const reportAnchor = (last, reportSha256) => {
  check(hex64.test(reportSha256));
  return sha256hex(json({ request: last.request, report: reportSha256 }));
};

/** Create keys before the push, then bind them once to the trusted run returned by GitHub. */
export function prepareRoot(nonce) {
  check(ticketPattern.test(nonce));
  const x = generateKeyPairSync("x25519");
  const signature = generateKeyPairSync("ed25519");
  const pinned = Object.freeze({ encryption: keyBytes(x.publicKey), signature: keyBytes(signature.publicKey) });
  let bound = false;
  return {
    pinned,
    bind(unverifiedScope) {
      const scope = scopeOf(unverifiedScope);
      check(!bound && scope.nonce === nonce);
      bound = true; // Private keys cannot be reused in a restarted or different run.
      return rootCodec(scope, x, signature);
    },
  };
}

function rootCodec(scope, x, signature) {
  const seen = new Set();
  let next = 1, active = null, answered = null, boundRunner = null, reportOpened = false, clarificationUsed = false;
  let clarificationFailed = false;
  return {
    // The caller must construct artifact evidence from an independently verified GitHub
    // run/artifact and extracted ciphertext. No metadata from the application is authoritative.
    accept(blob, artifact) {
      check(!active && Date.now() < scope.expiresAt
        && artifact.repository === scope.repository && artifact.commit === scope.commit
        && artifact.runId === scope.runId && artifact.attempt === scope.attempt
        && artifact.name === artifactName(scope, next) && artifact.envelopeSha256 === sha256hex(blob));
      const body = parse(blob);
      const { ticket, runner, direction } = body.header;
      const clarification = direction === "clarification-question";
      check(!clarificationFailed && !reportOpened && (direction === "request" || direction === "operator-offer"
        || (clarification && clarificationEnabled(scope) && !clarificationUsed)));
      const pinRunner = scope.reportDelivery || clarificationEnabled(scope);
      if (pinRunner && boundRunner) check(runner === boundRunner);
      const operator = direction === "operator-offer";
      check(!seen.has(ticket));
      const expected = header(scope, direction, ticket, next, runner);
      const peer = publicKey(runner, "x25519");
      const raw = open(body, expected, x.privateKey, peer);
      if (clarification) {
        checkClarificationQuestion(raw, ticket, scope, runner);
        clarificationUsed = true;
      } else {
        checkAppRequest(raw, ticket, operator);
        if (clarificationEnabled(scope)) {
          check(JSON.parse(raw.toString("utf8")).project_id === scope.clarificationProjectId);
        }
      }
      if (pinRunner) boundRunner ??= runner;
      seen.add(ticket); // Reserve before exposing plaintext to the caller; do not reopen.
      active = { ticket, runner, peer, seq: next++, request: sha256hex(blob), operator,
        ...(clarification ? { clarificationRaw: Buffer.from(raw) } : {}) };
      return { ticket, appRequestSha256: sha256hex(raw), raw, ...(operator ? { operator: true } : {}),
        ...(clarification ? { clarification: true, clarificationScope: clarificationScope(scope, runner) } : {}) };
    },
    reply(raw, { verifyHumanAuthorization } = {}) {
      check(active && (active.clarificationRaw || Date.now() < scope.expiresAt));
      const current = active;
      active = null; // Even a failure of the caller's single reply does not authorize a repeat.
      if (current.clarificationRaw) {
        clarificationFailed = true;
        check(Date.now() < scope.expiresAt);
      }
      if (current.clarificationRaw) {
        check(Buffer.isBuffer(raw) && raw.length <= MAX_RAW);
        raw = Buffer.from(raw);
        const innerScope = clarificationScope(scope, current.runner);
        parseClarificationAnswer(raw, current.clarificationRaw, innerScope, Date.now());
        check(typeof verifyHumanAuthorization === "function"
          && verifyHumanAuthorization(Buffer.from(current.clarificationRaw), Buffer.from(raw), innerScope) === true);
        // Authentication must not extend the exact question's deadline.
        parseClarificationQuestion(current.clarificationRaw, innerScope, Date.now());
      } else {
        check(verifyHumanAuthorization === undefined);
        if (clarificationEnabled(scope)) {
          check(Buffer.isBuffer(raw) && raw.length <= MAX_RAW
            && JSON.parse(raw.toString("utf8"))?.kind !== "clarification-answer");
        }
      }
      const h = header(scope, replyDirection(current),
        current.ticket, current.seq, current.runner, current.request);
      const blob = seal(raw, h, x.privateKey, current.peer, signature.privateKey);
      if (current.clarificationRaw) clarificationFailed = false;
      answered = current;
      return blob;
    },
    acceptReport(blob, artifact, reportSha256) {
      check(scope.reportDelivery && !active && answered && !reportOpened && Date.now() < scope.expiresAt
        && artifact.repository === scope.repository && artifact.commit === scope.commit
        && artifact.runId === scope.runId && artifact.attempt === scope.attempt
        && artifact.name === reportArtifactName(scope) && artifact.envelopeSha256 === sha256hex(blob));
      reportOpened = true;
      const expected = header(scope, "report", answered.ticket, 0, boundRunner, reportAnchor(answered, reportSha256));
      return open(parse(blob), expected, x.privateKey, answered.peer);
    },
  };
}

export function runnerCodec(unverifiedScope, pinnedRoot) {
  const scope = scopeOf(unverifiedScope);
  const rootEncryption = publicKey(pinnedRoot.encryption, "x25519");
  const rootSignature = publicKey(pinnedRoot.signature, "ed25519");
  const x = generateKeyPairSync("x25519");
  const runner = keyBytes(x.publicKey);
  const seen = new Set();
  let next = 1, active = null, answered = null, reportSealed = false, clarificationUsed = false;
  let clarificationFailed = false;
  return {
    // Bind the inner packet and private child init to this actual fresh runner key.
    ...(clarificationEnabled(scope) ? { clarificationScope: clarificationScope(scope, runner) } : {}),
    request(ticket, raw, { operator = false, clarification = false } = {}) {
      check(!clarificationFailed && !active && !reportSealed && Date.now() < scope.expiresAt && !seen.has(ticket)
        && typeof operator === "boolean" && typeof clarification === "boolean" && !(operator && clarification));
      if (clarification) {
        check(!clarificationUsed);
        checkClarificationQuestion(raw, ticket, scope, runner);
      } else {
        checkAppRequest(raw, ticket, operator);
        if (clarificationEnabled(scope)) {
          check(JSON.parse(raw.toString("utf8")).project_id === scope.clarificationProjectId);
        }
      }
      const seq = next;
      const direction = clarification ? "clarification-question" : operator ? "operator-offer" : "request";
      const h = header(scope, direction, ticket, seq, runner);
      const blob = seal(raw, h, x.privateKey, rootEncryption);
      if (clarification) clarificationUsed = true;
      seen.add(ticket);
      active = { ticket, seq, request: sha256hex(blob), appRequestSha256: sha256hex(raw), operator,
        ...(clarification ? { clarificationRaw: Buffer.from(raw) } : {}) };
      next++;
      return { name: artifactName(scope, seq), blob };
    },
    acceptReply(blob) {
      check(active && (active.clarificationRaw || Date.now() < scope.expiresAt));
      const current = active;
      // An invalid/uncertain clarification delivery cannot be tried again.
      if (current.clarificationRaw) {
        active = null;
        clarificationFailed = true;
        check(Date.now() < scope.expiresAt);
      }
      const h = header(scope, replyDirection(current), current.ticket, current.seq, runner, current.request);
      const raw = open(parse(blob), h, x.privateKey, rootEncryption, rootSignature);
      if (current.clarificationRaw) {
        parseClarificationAnswer(raw, current.clarificationRaw, clarificationScope(scope, runner), Date.now());
        clarificationFailed = false;
      }
      const { ticket, appRequestSha256 } = current;
      answered = current;
      active = null; // A valid reply can be consumed exactly once.
      return { ticket, appRequestSha256, raw };
    },
    sealReport(raw, reportSha256) {
      check(scope.reportDelivery && !active && answered && !reportSealed && Date.now() < scope.expiresAt);
      reportSealed = true;
      const h = header(scope, "report", answered.ticket, 0, runner, reportAnchor(answered, reportSha256));
      return { name: reportArtifactName(scope), blob: seal(raw, h, x.privateKey, rootEncryption) };
    },
  };
}
