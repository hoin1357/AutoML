import { spawn } from "node:child_process";
import { lstat, readFile, realpath } from "node:fs/promises";
import { basename, dirname, isAbsolute, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { CONFIG, MAX_FRAME, check, createCarrier, githubInbox, scopeForEnv, toolkitUploader }
  from "../../../scripts/hosted_dot_studio_carrier.mjs";

const safeOut = process.stdout.write.bind(process.stdout);
const safeErr = process.stderr.write.bind(process.stderr);
const trustedEnv = new Set(["COMSPEC", "HOMEDRIVE", "LOCALAPPDATA", "NUMBER_OF_PROCESSORS",
  "OS", "PATH", "PATHEXT", "PROCESSOR_ARCHITECTURE", "PROGRAMDATA", "PROGRAMFILES",
  "PROGRAMFILES(X86)", "SYSTEMDRIVE", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "WINDIR"]);
const equivalent = (a, b) => a.toLowerCase() === b.toLowerCase();
const contained = (root, path) => isAbsolute(path) && !!relative(root, path)
  && !relative(root, path).split(sep).includes("..") && !isAbsolute(relative(root, path));

export function workerEnv(env, { maxCalls, maxOperatorReplies = 0, deadline, reportDelivery = false, clarification = false }) {
  const out = Object.fromEntries(Object.entries(env).filter(([key]) => trustedEnv.has(key.toUpperCase())));
  out.AUTOML_HOSTED_MAX_CALLS = String(maxCalls);
  out.AUTOML_HOSTED_MAX_OPERATOR_REPLIES = String(maxOperatorReplies);
  out.AUTOML_HOSTED_EXPIRES_AT = String(deadline);
  if (reportDelivery === true) out.AUTOML_HOSTED_REPORT_DELIVERY = "1";
  if (clarification === true) out.AUTOML_HOSTED_MAX_CLARIFICATIONS = "1";
  out.HARNESS_KITCHEN_BACKEND = "windows_guarded";
  out.PYTHONDONTWRITEBYTECODE = "1";
  return out;
}

async function approvedPath(root, requested, { missing = false, suffix }) {
  check(typeof requested === "string" && contained(root, requested)
    && equivalent(requested, resolve(requested)) && requested.toLowerCase().endsWith(suffix));
  if (missing) {
    check(equivalent(await realpath(dirname(requested)), dirname(requested)));
    try {
      await lstat(requested);
    } catch (error) {
      check(error.code === "ENOENT");
      return requested;
    }
    check(false);
  }
  check((await lstat(requested)).isFile() && equivalent(await realpath(requested), requested));
  return requested;
}

export async function* frames(stream, limit = MAX_FRAME) {
  let rest = Buffer.alloc(0);
  for await (const chunk of stream) {
    let from = 0;
    for (let at; (at = chunk.indexOf(10, from)) !== -1; from = at + 1) {
      check(rest.length + at - from <= limit && rest.length + at - from > 0);
      yield JSON.parse(new TextDecoder("utf-8", { fatal: true })
        .decode(Buffer.concat([rest, chunk.subarray(from, at)])));
      rest = Buffer.alloc(0);
    }
    check(rest.length + chunk.length - from <= limit);
    rest = Buffer.concat([rest, chunk.subarray(from)]);
  }
  check(rest.length === 0);
}

// final is the allowlisted carrier.finish() result, never the private worker frame.
// The caller has already verified a clean worker exit and an unexpired session.
export async function finishDelivery(final, carrier, enabled, write = safeOut) {
  if (enabled === true) write(`Studio measured: ${JSON.stringify(final)}\n`);
  const delivery = await carrier.publishReport();
  return delivery ? { ...final, reportDelivery: delivery } : final;
}

async function runWorker(python, source, directory, workspace, carrier, config, study) {
  const controller = new AbortController();
  const init = carrier.clarificationInit;
  const worker = spawn(python, ["-I", "-B", resolve(workspace, "scripts/hosted_dot_studio_worker.py"),
    "--study", study, "--source", source, "--work-dir", directory], {
    cwd: workspace, env: workerEnv(process.env, { maxCalls: config.maxCalls,
      maxOperatorReplies: config.maxOperatorReplies, deadline: carrier.deadline, reportDelivery: config.reportDelivery,
      clarification: init !== undefined }),
    shell: false, windowsHide: true, stdio: ["pipe", "pipe", "ignore"],
  });
  worker.stdin.on("error", () => controller.abort());
  const exit = new Promise(resolveExit => {
    worker.once("error", () => { controller.abort(); resolveExit(null); });
    worker.once("exit", code => { controller.abort(); resolveExit(code); });
  });
  const timer = setTimeout(() => {
    controller.abort();
    worker.kill();
    // A library upload may have its own in-flight network timeout. No retry or late reply.
    setTimeout(() => { safeErr("Hosted Studio bridge expired.\n"); process.exit(1); }, 2500).unref();
  }, Math.max(1, carrier.deadline - Date.now()));
  let final = null;
  try {
    // Parent-owned child pipe only; never a credential, app-supplied header, log or artifact.
    if (init !== undefined) await new Promise((done, reject) => {
      worker.stdin.write(JSON.stringify(init) + "\n", err => err ? reject(err) : done());
    });
    for await (const frame of frames(worker.stdout)) {
      check(!final);
      if (frame.op === "finish") {
        final = carrier.finish(frame);
        worker.stdin.end();
      } else {
        const answer = await carrier.turn(frame, controller.signal);
        check(!controller.signal.aborted);
        await new Promise((done, reject) => {
          worker.stdin.write(JSON.stringify(answer) + "\n", err => err ? reject(err) : done());
        });
      }
    }
    check((await exit) === 0 && final && Date.now() < carrier.deadline);
    return await finishDelivery(final, carrier, config.reportDelivery);
  } finally {
    clearTimeout(timer);
    controller.abort();
    if (worker.exitCode === null && worker.signalCode === null) {
      worker.stdin.end('{"op":"abort"}\n');
      setTimeout(() => worker.kill(), 2000).unref();
    }
  }
}

export function approvedStudy(env) {
  const study = env.INPUT_STUDY ?? "uci-dry-bean";
  check(["uci-dry-bean", "eia-hst-retrospective", "uci-accelerometer-development"].includes(study));
  return study;
}

async function main() {
  const workspace = await realpath(process.env.GITHUB_WORKSPACE);
  check(process.platform === "win32" && process.env.RUNNER_ENVIRONMENT === "github-hosted");
  const temp = await realpath(process.env.RUNNER_TEMP);
  const configFile = resolve(workspace, CONFIG);
  const stat = await lstat(configFile);
  check(stat.isFile() && stat.size > 0 && stat.size <= 4096
    && equivalent(await realpath(configFile), configFile));
  const config = JSON.parse(await readFile(configFile, "utf8"));
  const scope = scopeForEnv(config, process.env);
  const python = await approvedPath(temp, process.env.INPUT_PYTHON, { suffix: "\\python.exe" });
  const study = approvedStudy(process.env);
  const sourceInput = process.env.INPUT_SOURCE;
  const suffix = sourceInput?.toLowerCase().endsWith(".xlsx") ? ".xlsx" : ".csv";
  const source = await approvedPath(temp, sourceInput, { suffix });
  const directory = await approvedPath(temp, process.env["INPUT_WORK-DIR"], { suffix: "", missing: true });
  check(/^[a-z0-9-]{5,64}$/.test(basename(directory)) && process.env.ACTIONS_RESULTS_URL
    && process.env.ACTIONS_RUNTIME_TOKEN && process.env.GITHUB_TOKEN);
  // Only sanitized messages below use original GitHub stdout/stderr. Toolkit diagnostics may
  // hold storage endpoint details; the pipe and worker's stderr are never rendered as CI logs.
  process.stdout.write = () => true;
  process.stderr.write = () => true;
  const { DefaultArtifactClient } = await import("@actions/artifact");
  const carrier = createCarrier(config, scope, {
    upload: toolkitUploader(new DefaultArtifactClient(), temp),
    readInbox: githubInbox(scope, process.env.GITHUB_TOKEN),
  });
  const final = await runWorker(python, source, directory, workspace, carrier, config, study);
  safeOut(`Studio provisional: ${JSON.stringify(final)}\n`);
  if (final.status !== "reported") process.exitCode = 1;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(() => {
    safeErr("Hosted Studio carrier stopped. No retry or official evaluation.\n");
    process.exitCode = 1;
  });
}
