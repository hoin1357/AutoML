// Inactive inner packet validation. Only the existing authenticated/encrypted
// transport (once extended) and verified human workflow can supply authority.
import { createHash } from "node:crypto";

const sha = raw => createHash("sha256").update(raw).digest("hex");
const utf8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
const VERSION = "studio-clarification.v1";
const SCOPE = "attempt,branch,commit,expires_ms,nonce,repository,run_id,runner_sha256,workflow";
const Q = "app_action,expires_ms,kind,project_id,question_sha256,question_text,receipt_sha256,scope,ticket,turn,version";
const A = "answer_sha256,answer_text,human_authorization_sha256,kind,project_id,question_packet_sha256,question_sha256,scope,ticket,turn,version";
const blank = /^[\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*$/u;
const check = ok => { if (!ok) throw new Error("Hosted consultation clarification not accepted."); };
const hex = (x, n = 64) => typeof x === "string" && x.length === n && /^[0-9a-f]+$/.test(x);
const positive = x => Number.isSafeInteger(x) && x >= 1;
const keys = (x, names) => x !== null && typeof x === "object" && !Array.isArray(x)
  && Object.keys(x).sort().join(",") === names;
function text(value, bound) {
  if (typeof value !== "string" || value.includes("\0") || blank.test(value)) return false;
  const raw = Buffer.from(value);
  return raw.length > 0 && raw.length <= bound && utf8.decode(raw) === value;
}
function sort(value) {
  if (Array.isArray(value)) return value.map(sort);
  if (value === null || typeof value !== "object") return value;
  return Object.fromEntries(Object.keys(value).sort().map(key => [key, sort(value[key])]));
}
export function canonicalClarification(value) {
  return Buffer.from(JSON.stringify(sort(value)));
}
function packet(raw) {
  check(Buffer.isBuffer(raw) && raw.length > 0 && raw.length <= 196_608);
  try {
    const obj = JSON.parse(utf8.decode(raw));
    check(obj !== null && typeof obj === "object" && !Array.isArray(obj)
      && canonicalClarification(obj).equals(raw));
    return obj;
  } catch {
    throw new Error("Hosted consultation clarification not accepted.");
  }
}
function scope(s) {
  return keys(s, SCOPE) && s.repository === "hoin1357/AutoML" && s.branch === "ci/automl-hosted-dot-studio"
    && s.workflow === "hosted-dot-studio.yml" && hex(s.commit, 40) && hex(s.nonce, 32)
    && hex(s.runner_sha256) && positive(s.run_id) && s.attempt === 1 && positive(s.expires_ms);
}
const equal = (x, y) => canonicalClarification(x).equals(canonicalClarification(y));
export function parseClarificationQuestion(raw, expectedScope, nowMs) {
  const q = packet(raw);
  check(keys(q, Q) && scope(expectedScope) && scope(q.scope) && equal(q.scope, expectedScope)
    && q.version === VERSION && q.kind === "clarification-question" && q.app_action === "ask_questions"
    && hex(q.project_id, 32) && hex(q.ticket, 32) && positive(q.turn) && positive(q.expires_ms)
    && Number.isSafeInteger(nowMs) && nowMs >= 0 && nowMs < q.expires_ms && q.expires_ms <= q.scope.expires_ms
    && hex(q.receipt_sha256) && text(q.question_text, 32_768) && q.question_sha256 === sha(q.question_text));
  return q;
}
export function parseClarificationAnswer(raw, questionRaw, expectedScope, nowMs) {
  const q = parseClarificationQuestion(questionRaw, expectedScope, nowMs);
  const a = packet(raw);
  check(keys(a, A) && a.version === VERSION && a.kind === "clarification-answer" && scope(a.scope)
    && equal(a.scope, q.scope) && positive(a.turn)
    && ["project_id", "turn", "ticket", "question_sha256"].every(key => a[key] === q[key])
    && a.question_packet_sha256 === sha(questionRaw) && hex(a.human_authorization_sha256)
    && text(a.answer_text, 4_096) && a.answer_sha256 === sha(a.answer_text));
  return a;
}

export function clarificationSlot({ maxClarifications = 0, expectedScope, now = Date.now } = {}) {
  check(maxClarifications === 0 || maxClarifications === 1);
  check(scope(expectedScope));
  // Bind a private copy; application/user-mutated data cannot change the authenticated scope.
  expectedScope = Object.freeze({ ...expectedScope });
  let question, reserved = false;
  return Object.freeze({
    reserve(raw) {
      check(maxClarifications === 1 && !reserved);
      const candidate = parseClarificationQuestion(raw, expectedScope, now());
      reserved = true;
      question = Buffer.from(raw);
      return candidate;
    },
    accept(raw, verifyAuthenticatedAnswer) {
      check(question && typeof verifyAuthenticatedAnswer === "function");
      const expected = question;
      question = null; // Any outcome spends this single relay reply attempt; no replay.
      const answer = parseClarificationAnswer(raw, expected, expectedScope, now());
      check(verifyAuthenticatedAnswer(Buffer.from(expected), Buffer.from(raw), expectedScope) === true);
      parseClarificationQuestion(expected, expectedScope, now());
      return answer;
    },
  });
}
