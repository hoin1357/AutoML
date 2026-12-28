"""App-controlled evaluator child, with a memory-only key and sealed source.

The trusted application owns this private one-source process and its JSON-only
pipe; research agents receive only app-authored role text/schema, not this
handle, source path, key, storage or protected bytes. No key is supplied to the
child in argv/env or stored on disk. Linux non-dumpable and no-core settings
are verified before key creation. Same-UID deployment is app protocol isolation,
not an adversarial OS/account boundary or external independent custodian.

A lost child loses its key; existing source/final reservations remain spent.
Only already ledger-committed aggregate publication can be recovered without
the key. Existing stores must be provisioned/pinned before launch.
"""
from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import asdict
import ctypes
import math
import multiprocessing
import os
from pathlib import Path
import secrets
import stat
import sys
from threading import Lock, Thread

from harness import _llm_json
from harness._artifact_io import json_bytes, require_plain, sha256
from harness.assessment_host import AssessmentHostRegistry, ClaimedAssessmentHost
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger, LedgerState
from harness.evaluator_failure import EvaluatorProcessFailure, FinalEvaluationFailure, EVALUATOR_STAGES
from harness.source_intake_reservation import (
    ApprovedSource, CombinedDerivation, CombinedSourceIntakeReceipt, SourceIntakeLedger, SourceIntakeReceipt,
)
from . import declarative_judge as judge, declarative_sealed_receiver as receiver
from .declarative_combined_plan import CombinedPublisherDescriptor, CombinedSourceAdmissionProposal
from .declarative_frozen import FrozenTrainingBinding
from .declarative_partition import materialize_static_dev_partitions
from .declarative_source_intake import (
    CombinedFixtureIntake, NormalizationPlan, acquire_approved_source, acquire_combined_fixture,
    acquire_synthetic_source_fixture,
    validate_development_csv_against_source_plan,
)
from .declarative_dev import MAX_DATA_BYTES, MAX_ROWS
from .declarative_frozen import MAX_RECIPE_BYTES
from ._referee_data import parse_recipe
from ._referee_metrics import lower_is_better, objective_for

_MAX_RPC = 72 * 1024 * 1024
_MAX_MODEL = 16 * 1024 * 1024
_MAX_BASELINE = 1024 * 1024
_MAX_META = 128 * 1024


def _encode(raw):
    if type(raw) is not bytes:
        raise ValueError("Require immutable admitted bytes.")
    return b64encode(raw).decode("ascii")


def _decode(value, limit):
    if type(value) is not str or not 0 < len(value) <= 4 * ((limit + 2) // 3):
        raise ValueError("Invalid bounded evaluator request bytes.")
    raw = b64decode(value, validate=True)
    if not 0 < len(raw) <= limit:
        raise ValueError("Invalid bounded evaluator request bytes.")
    return raw


def _receipt(doc):
    value = dict(doc)
    source = dict(value.pop("source"))
    source["aliases"] = tuple(source["aliases"])
    return SourceIntakeReceipt(ApprovedSource(**source), **value)


def _combined_receipt(doc):
    value = dict(doc)
    source = dict(value.pop("source"))
    source["aliases"] = tuple(source["aliases"])
    value["derivation"] = CombinedDerivation(**value["derivation"])
    return CombinedSourceIntakeReceipt(ApprovedSource(**source), **value)


def _manifest(doc):
    value = dict(doc)
    value["aliases"] = tuple(value["aliases"])
    value["holdout_alias_digests"] = tuple(value["holdout_alias_digests"])
    value["binding"] = FrozenTrainingBinding(**value["binding"])
    return receiver.AppOwnedJudgeManifest(**value)


def _private_dir(path):
    details = require_plain(path)
    if not stat.S_ISDIR(details.st_mode) or details.st_mode & 0o077:
        raise ValueError("Require existing private evaluator state directory.")


def _write_once(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if judge._read_body(path, len(raw)) != raw:
        raise ValueError("Evaluator artifact readback failed.")


def _harden_child():
    # No OS reconfiguration or escalation. If Linux cannot enforce these
    # settings, no key is created and no source reservation is attempted.
    if sys.platform != "linux":
        raise RuntimeError("Evaluator requires Linux process hardening.")
    import resource
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0 or libc.prctl(3, 0, 0, 0, 0) != 0:
        raise RuntimeError("Could not establish non-dumpable evaluator process.")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if resource.getrlimit(resource.RLIMIT_CORE) != (0, 0):
        raise RuntimeError("Could not disable evaluator core dumps.")


def _registry_config(registry):
    if type(registry) is not AssessmentHostRegistry:
        raise ValueError("Require trusted existing host registry.")
    registry._verify_store_identities()
    return {"registry_path": str(registry.path), "registry_id": registry.store_id,
        "ledgers": [{"path": str(ledger.path), "store_id": ledger.store_id} for ledger in registry._ledgers()]}


def _open_registry(config):
    intake = SourceIntakeLedger(**config["ledgers"][0])
    confirmation = CustodyLedger(**config["ledgers"][1])
    final = CustodyLedger(**config["ledgers"][2])
    registry = AssessmentHostRegistry(config["registry_path"], config["registry_id"],
        intake_ledger=intake, confirmation_ledger=confirmation, final_ledger=final)
    registry._verify_store_identities()
    return registry, intake, confirmation, final


def _claim_ref(claim):
    if type(claim) is not ClaimedAssessmentHost:
        raise ValueError("Require trusted app host launch claim.")
    return {"handle": claim.handle, "claim_id": claim.claim_id, "authority_sha256": claim.authority_sha256}


def _send(pipe, value):
    encoded = json_bytes(value)
    if len(encoded) > _MAX_RPC:
        raise ValueError("Evaluator request exceeds its admitted size.")
    pipe.send_bytes(encoded)


def _receive(pipe):
    return _llm_json.loads(pipe.recv_bytes(maxlength=_MAX_RPC))


def _exchange(pipe, command, timeout):
    phase = command.get("command", "unknown")
    if phase == "acquire_combined_fixture":
        phase = "acquire"  # same bounded failure vocabulary, no new score path
    try:
        _send(pipe, command)
        if not pipe.poll(timeout):
            raise EvaluatorProcessFailure(phase, "evaluator_response_timeout")
        result = _receive(pipe)
    except EvaluatorProcessFailure:
        raise
    except (EOFError, OSError, BrokenPipeError):
        # May be post-commit response loss. Never claim no score, and never
        # open a source or retry; durable aggregate recovery is separate.
        raise EvaluatorProcessFailure(phase, "evaluator_response_lost") from None
    except Exception:
        raise EvaluatorProcessFailure(phase, "evaluator_protocol_failed") from None
    if type(result) is not dict:
        raise EvaluatorProcessFailure(phase, "evaluator_protocol_failed")
    if result.get("status") != "ok":
        raise EvaluatorProcessFailure.from_envelope(result, phase)
    return result


def _child(pipe, config, state_dir, fixture_only):
    phase = "startup"
    try:
        root = Path(state_dir)
        _private_dir(root)
        _harden_child()
        registry, intake, confirmation_ledger, final_ledger = _open_registry(config)
        os.environ["HARNESS_ISOLATED_EVALUATOR_STORE_ID"] = final_ledger.store_id
        key = secrets.token_bytes(32)  # created ONLY inside hardened process
        receipt = None
        source_plan = None
        confirmed = None
        _send(pipe, {"status": "ready", "non_dumpable": True, "core_dumps_disabled": True,
                     "fixture_only": fixture_only, "custody_mode": "app_owned_process"})
        while True:
            command = _receive(pipe)
            phase = command["command"]
            if phase == "close":
                _send(pipe, {"status": "closed"})
                return
            if phase == "acquire":
                if receipt is not None:
                    raise ValueError("Evaluator source is already admitted.")
                doc = dict(command["source"]); doc["aliases"] = tuple(doc["aliases"])
                source = ApprovedSource(**doc)
                synthetic = [v.startswith("synthetic:") for v in (source.family, source.edition, *source.aliases)]
                if (fixture_only and not all(synthetic)) or (not fixture_only and any(synthetic)):
                    raise ValueError("Fixture and actual source identities cannot be mixed.")
                plan = dict(command["normalization"]); plan["columns"] = tuple(plan["columns"])
                source_plan = NormalizationPlan(**plan)
                kwargs = dict(source=source, normalization=source_plan, intake_ledger=intake,
                    pinned_source_binding_sha256=command["source_binding_sha256"], pinned_store_id=intake.store_id,
                    approved_publisher_host=command["approved_publisher_host"], evaluator_key=key,
                    sealed_destination=root / "source.sealed")
                if fixture_only:
                    receipt = acquire_synthetic_source_fixture(**kwargs, fixture_bytes=_decode(command["fixture"], MAX_DATA_BYTES))
                else:
                    if command["fixture"] is not None:
                        raise ValueError("Actual acquisition cannot use fixture bytes.")
                    receipt = acquire_approved_source(**kwargs)
                _write_once(root / "source_receipt.json", json_bytes(asdict(receipt)))
                _send(pipe, {"status": "ok", "receipt": asdict(receipt)})
            elif phase == "acquire_combined_fixture":
                phase = "acquire"
                if not fixture_only or receipt is not None:
                    raise ValueError("Combined source intake is available to a fresh synthetic fixture only.")
                if set(command) != {"command", "source", "source_binding_sha256", "normalization",
                                    "descriptor", "proposal", "plan_sha256", "role_evidence_sha256",
                                    "approved_publisher_host", "fixture"}:
                    raise ValueError("Invalid combined fixture acquisition command.")
                doc = dict(command["source"]); doc["aliases"] = tuple(doc["aliases"])
                source = ApprovedSource(**doc)
                if not all(value.startswith("synthetic:") for value in (source.family, source.edition, *source.aliases)):
                    raise ValueError("Require synthetic combined fixture identities.")
                normalization = dict(command["normalization"]); normalization["columns"] = tuple(normalization["columns"])
                admitted = acquire_combined_fixture(source=source,
                    normalization=NormalizationPlan(**normalization),
                    descriptor=CombinedPublisherDescriptor.model_validate(command["descriptor"]),
                    proposal=CombinedSourceAdmissionProposal.model_validate(command["proposal"]),
                    pinned_plan_sha256=command["plan_sha256"], role_evidence_sha256=command["role_evidence_sha256"],
                    pinned_source_binding_sha256=command["source_binding_sha256"],
                    approved_publisher_host=command["approved_publisher_host"],
                    fixture_bytes=_decode(command["fixture"], MAX_DATA_BYTES),
                    intake_ledger=intake, pinned_store_id=intake.store_id, evaluator_key=key,
                    sealed_destination=root / "source.sealed")
                receipt = admitted.receipt
                _write_once(root / "source_receipt.json", json_bytes(asdict(receipt)))
                _send(pipe, {"status": "ok", "receipt": asdict(receipt),
                             "development": _encode(admitted.development_csv)})
                # This stage does not enable a combined Confirmation or Final.
                # No raw/held plaintext or derived snapshots persist here.
                del admitted, command
            elif phase == "confirm":
                if type(receipt) is not SourceIntakeReceipt or confirmed is not None:
                    raise ValueError("A fresh admitted evaluator source is required.")
                ref = command["claim"]
                authority = registry.verify_claim(**ref)
                if authority.receipt != receipt or not authority.final_capable:
                    raise ValueError("App claim does not bind this evaluator source.")
                development = _decode(command["development"], MAX_DATA_BYTES)
                # For an explicitly registered numeric padding convention,
                # fail closed on differently formatted DEV instead of missing
                # a lexical duplicate at Final. Never rewrite admitted bytes.
                validate_development_csv_against_source_plan(development, source_plan)
                recipe = _decode(command["recipe"], MAX_RECIPE_BYTES)
                model = _decode(command["model"], _MAX_MODEL)
                baseline = None if command["baseline"] is None else _decode(command["baseline"], _MAX_BASELINE)
                training = FrozenTrainingBinding(**command["training_binding"])
                parts = materialize_static_dev_partitions(development, recipe,
                    expected_development_sha256=authority.development_sha256,
                    expected_recipe_sha256=training.recipe_sha256)
                part = parts.receipt
                if canonical_sha256(part) != command["partition_receipt_sha256"]:
                    raise ValueError("App model training partition differs from evaluator's registered membership.")
                custody = CustodyContext(final_ledger, receipt.source.family, receipt.source.edition,
                    receipt.source.aliases, authority.holdout_alias_digests)
                manifest = receiver.AppOwnedJudgeManifest(custody.family, custody.edition, custody.aliases,
                    part["confirmation_sha256"], receipt.normalized_sha256, custody.holdout_alias_digests,
                    sha256(recipe), sha256(model), training, confirmation_ledger.store_id, final_ledger.store_id,
                    baseline_rule_id=command["baseline_rule_id"], baseline_sha256=sha256(baseline) if baseline else None,
                    baseline_decision_sha256=command["baseline_decision_sha256"],
                    authority_sha256=authority.authority_sha256, source_intake_receipt_sha256=receipt.receipt_sha256,
                    candidate_id=command["candidate_id"], baseline_id=command["baseline_id"], fixture_only=fixture_only)
                # Verify exact recipe/model and source before persisting inert artifacts.
                receiver._verify_app_authority(manifest, authority, receipt)
                judge._validate_frozen_host(manifest, manifest.digest(), custody, confirmation_ledger, recipe,
                    model, baseline, manifest_type=receiver.AppOwnedJudgeManifest)
                for name, value in (("admission.json", json_bytes({**ref, "project_id": authority.project_id})),
                    ("manifest.json", json_bytes(asdict(manifest))), ("partition.json", json_bytes(part)),
                    ("recipe.json", recipe), ("model.json", model)):
                    _write_once(root / name, value)
                if baseline is not None:
                    _write_once(root / "baseline.json", baseline)
                result = receiver._evaluate_app_owned_confirmation(manifest=manifest,
                    approved_manifest_sha256=manifest.digest(), authority=authority, intake_receipt=receipt,
                    custody=custody, confirmation_ledger=confirmation_ledger, development_csv=development,
                    recipe_bytes=recipe, model_bytes=model, baseline_bytes=baseline,
                    partition_receipt_sha256=command["partition_receipt_sha256"], result_path=root / "confirmation.json")
                # Confirmation bytes never written or returned; only aggregate.
                confirmed = (ref, manifest, custody, development, recipe, model, baseline)
                del parts
                _send(pipe, {"status": "ok", "manifest": asdict(manifest), "confirmation": result})
            elif phase == "final":
                if confirmed is None or command["claim"] != confirmed[0]:
                    raise ValueError("Exact previously confirmed app claim required.")
                ref, manifest, custody, development, recipe, model, baseline = confirmed
                authority = registry.verify_claim(**ref)
                binding = receiver.AppOwnedFinalBinding(**command["binding"])
                relay = receiver.PrefinalRelayEvidence(
                    *(_decode(command["relay"][name], limit) for name, limit in
                      (("request_json", 2_000_000), ("response_json", 32768), ("diagnostic_json", 16384))))
                if binding.digest() != command["approved_binding_sha256"]:
                    raise ValueError("App final binding pin differs.")
                _write_once(root / "final_binding.json", json_bytes(asdict(binding)))
                # Private exact relay evidence permits publication/diagnosis;
                # it contains only app-authored aggregate context, no raw held data.
                for name in ("request_json", "response_json", "diagnostic_json"):
                    _write_once(root / ("prefinal_" + name), getattr(relay, name))
                result = receiver._evaluate_app_owned_sealed_final(authority=authority, manifest=manifest, binding=binding,
                    approved_final_binding_sha256=binding.digest(), custody=custody, confirmation_ledger=confirmation_ledger,
                    intake_ledger=intake, intake_receipt=receipt, sealed_path=root / "source.sealed", evaluator_key=key,
                    development_csv=development, recipe_bytes=recipe, model_bytes=model, baseline_bytes=baseline,
                    confirmation_receipt_path=root / "confirmation.json", prefinal_relay=relay, result_path=root / "final.json")
                _send(pipe, {"status": "ok", "final": result})
                # Terminate after final: key cannot be used for another evaluation.
                return
            else:
                raise ValueError("Unknown evaluator command.")
    except Exception as error:
        # No raw error text, payload, paths, keys or protected rows. A typed
        # post-reservation failure has its own one-shot diagnostic; otherwise
        # do not guess the ledger state or the original cause.
        if type(error) is FinalEvaluationFailure and phase == "final":
            failure = EvaluatorProcessFailure("final", error.error_code, error.ledger_status,
                                              error.failure_receipt_recorded)
        else:
            code = {"startup":"evaluator_startup_failed", "acquire":"evaluator_acquire_failed",
                    "confirm":"evaluator_confirm_failed", "final":"evaluator_final_pre_reservation_failed"}
            failure = EvaluatorProcessFailure(phase, code.get(phase, "evaluator_protocol_failed"))
        try:
            _send(pipe, failure.envelope())
        except Exception:
            pass
    finally:
        pipe.close()


def _confirm_command(claim, *, development_csv, recipe_bytes, model_bytes, training_binding,
                     partition_receipt_sha256, candidate_id, baseline_id=None, baseline_rule_id=None,
                     baseline_decision_sha256=None, baseline_bytes=None):
    if type(training_binding) is not FrozenTrainingBinding:
        raise ValueError("Require exact frozen candidate training binding.")
    return {"command": "confirm", "claim": _claim_ref(claim),
        "development": _encode(development_csv), "recipe": _encode(recipe_bytes), "model": _encode(model_bytes),
        "training_binding": asdict(training_binding), "partition_receipt_sha256": partition_receipt_sha256,
        "candidate_id": candidate_id, "baseline_id": baseline_id, "baseline_rule_id": baseline_rule_id,
        "baseline_decision_sha256": baseline_decision_sha256,
        "baseline": _encode(baseline_bytes) if baseline_bytes is not None else None}


def _final_command(claim, *, binding, prefinal_relay):
    if type(binding) is not receiver.AppOwnedFinalBinding or type(prefinal_relay) is not receiver.PrefinalRelayEvidence:
        raise ValueError("Require exact app-owned prefinal decision evidence.")
    return {"command": "final", "claim": _claim_ref(claim), "binding": asdict(binding),
        "approved_binding_sha256": binding.digest(), "relay": {name: _encode(getattr(prefinal_relay, name))
            for name in ("request_json", "response_json", "diagnostic_json")}}


class AppEvaluatorWorkerClient:
    """Spawn-safe private app-worker endpoint, one bound host claim.

    No acquisition, key, evaluator path, registry, arbitrary command or tool
    is exposed to a research role. Only the trusted worker receives this pipe.
    """
    def __init__(self, pipe, ref):
        self._pipe = pipe
        self._ref = ref

    def _call(self, command):
        if command["claim"] != self._ref or command["command"] not in {"confirm", "final"}:
            raise ValueError("Evaluator endpoint is bound to a different app claim.")
        try:
            return _exchange(self._pipe, command, 200)
        except BaseException:
            self.close()
            raise

    def confirm(self, claim, **kwargs):
        result = self._call(_confirm_command(claim, **kwargs))
        return _manifest(result["manifest"]), result["confirmation"]

    def final(self, claim, **kwargs):
        return self._call(_final_command(claim, **kwargs))["final"]

    def close(self):
        self._pipe.close()


class AppEvaluatorProcess:
    """One trusted app-owned child; never exposed as a research tool or API."""

    def __init__(self, state_dir, registry: AssessmentHostRegistry, *, fixture_only: bool):
        if type(fixture_only) is not bool:
            raise ValueError("Explicit evaluator fixture/actual mode required.")
        root = Path(state_dir).absolute()
        _private_dir(root.parent)
        config = _registry_config(registry)
        root.mkdir(mode=0o700, exist_ok=False)
        self.state_dir = root
        self.fixture_only = fixture_only
        self._registry = registry
        self._lock = Lock()
        self._worker_bound = False
        self._combined_fixture_admitted = False
        ctx = multiprocessing.get_context("spawn")
        self._pipe, child_pipe = ctx.Pipe(duplex=True)
        self._process = ctx.Process(target=_child, args=(child_pipe, config, str(root), fixture_only))
        self._process.start()
        child_pipe.close()
        try:
            ready = self._await(30)
            if ready != {"status": "ready", "non_dumpable": True, "core_dumps_disabled": True,
                         "fixture_only": fixture_only, "custody_mode": "app_owned_process"}:
                raise RuntimeError("Evaluator process hardening could not be verified.")
            self.boundary = ready
        except BaseException:
            self.close()
            raise

    def _await(self, timeout):
        if not self._pipe.poll(timeout):
            raise RuntimeError("Evaluator process response unavailable; do not reuse source reservation.")
        return _receive(self._pipe)

    def _call(self, command):
        with self._lock:
            phase = command.get("command")
            combined = phase == "acquire_combined_fixture"
            if combined and self._worker_bound:
                raise ValueError("Combined fixture acquisition is not a worker operation.")
            if not self._process.is_alive():
                raise EvaluatorProcessFailure("acquire" if combined else phase, "evaluator_unavailable")
            try:
                result = _exchange(self._pipe, command, 180)
                if combined:
                    self._combined_fixture_admitted = True
                return result
            except BaseException:
                # Stop ONLY the key-owning child here. The bridge must still
                # have its open host→worker endpoint to deliver typed failure.
                self._stop_child()
                raise

    def acquire(self, source, normalization, *, pinned_source_binding_sha256, approved_publisher_host, fixture_bytes=None):
        if type(source) is not ApprovedSource or type(normalization) is not NormalizationPlan:
            raise ValueError("Require exact approved publisher source metadata.")
        if self.fixture_only != (fixture_bytes is not None):
            raise ValueError("Synthetic and actual source acquisition cannot be mixed.")
        result = self._call({"command": "acquire", "source": asdict(source), "normalization": asdict(normalization),
            "source_binding_sha256": pinned_source_binding_sha256, "approved_publisher_host": approved_publisher_host,
            "fixture": _encode(fixture_bytes) if fixture_bytes is not None else None})
        return _receipt(result["receipt"])

    def acquire_combined_fixture(self, source, normalization, descriptor, proposal, *,
                                 pinned_source_binding_sha256, pinned_plan_sha256, role_evidence_sha256,
                                 approved_publisher_host, fixture_bytes):
        """Synthetic-only custody foundation, never a real app acquisition route."""
        if (not self.fixture_only or type(source) is not ApprovedSource
                or not all(value.startswith("synthetic:") for value in (source.family, source.edition, *source.aliases))
                or type(normalization) is not NormalizationPlan or type(descriptor) is not CombinedPublisherDescriptor
                or type(proposal) is not CombinedSourceAdmissionProposal or type(fixture_bytes) is not bytes
                or not 0 < len(fixture_bytes) <= MAX_DATA_BYTES):
            raise ValueError("Require an explicitly synthetic combined fixture and exact planning metadata.")
        result = self._call({"command": "acquire_combined_fixture", "source": asdict(source),
            "source_binding_sha256": pinned_source_binding_sha256, "normalization": asdict(normalization),
            "descriptor": descriptor.model_dump(mode="json"), "proposal": proposal.model_dump(mode="json"),
            "plan_sha256": pinned_plan_sha256, "role_evidence_sha256": role_evidence_sha256,
            "approved_publisher_host": approved_publisher_host, "fixture": _encode(fixture_bytes)})
        if set(result) != {"status", "receipt", "development"}:
            self._stop_child()
            raise ValueError("Combined fixture reply differs from the allowed DEV-only envelope.")
        try:
            receipt = _combined_receipt(result["receipt"])
            if (receipt.source != source or receipt.derivation.plan_sha256 != pinned_plan_sha256
                    or receipt.derivation.role_evidence_sha256 != role_evidence_sha256):
                raise ValueError("Combined fixture reply differs from the exact pinned request.")
            if self._registry._ledgers()[0].verify_combined_receipt(receipt) != receipt.receipt_sha256:
                raise ValueError("Combined fixture reply lacks an exact committed ledger receipt.")
            return CombinedFixtureIntake(receipt, _decode(result["development"], MAX_DATA_BYTES))
        except Exception:
            self._stop_child()
            raise ValueError("Combined fixture reply failed validation; no retry.") from None

    def confirm(self, claim, **kwargs):
        result = self._call(_confirm_command(claim, **kwargs))
        return _manifest(result["manifest"]), result["confirmation"]

    def final(self, claim, **kwargs):
        result = self._call(_final_command(claim, **kwargs))
        self._process.join(10)
        return result["final"]

    def bind_worker(self, claim):
        """Hand the trusted app worker a one-claim spawn-safe endpoint.

        Parent retains the service; after spawn it should close its local copy
        of the client endpoint. On worker EOF, memory-only evaluator key dies.
        """
        ref = _claim_ref(claim)
        self._registry.verify_claim(**ref)
        with self._lock:
            if self._combined_fixture_admitted:
                raise ValueError("Combined fixture scoring/worker binding is unavailable in this stage.")
            if self._worker_bound or not self._process.is_alive():
                raise ValueError("Evaluator already bound or unavailable.")
            self._worker_bound = True
            host, worker = multiprocessing.get_context("spawn").Pipe(duplex=True)
            self._bridge_pipe = host
            self._bridge_thread = Thread(target=self._bridge, args=(host, ref), daemon=True)
            self._bridge_thread.start()
        return AppEvaluatorWorkerClient(worker, ref)

    def _bridge(self, host, ref):
        phase = "unknown"
        try:
            while True:
                command = _receive(host)
                if type(command) is dict and type(command.get("command")) is str and command["command"] in EVALUATOR_STAGES:
                    phase = command["command"]
                if (type(command) is not dict or command.get("command") not in {"confirm", "final"}
                        or command.get("claim") != ref):
                    raise EvaluatorProcessFailure(phase, "evaluator_protocol_failed")
                _send(host, self._call(command))
                if phase == "final":
                    return
        except EvaluatorProcessFailure as error:
            try:
                _send(host, error.envelope())
            except Exception:
                pass
        except (EOFError, OSError):
            # Worker disconnected. Key is lost on shutdown; no retry.
            pass
        except Exception:
            try:
                _send(host, EvaluatorProcessFailure(phase, "evaluator_protocol_failed").envelope())
            except Exception:
                pass
        finally:
            host.close()
            self.close()

    def close(self):
        if hasattr(self, "_bridge_pipe"):
            self._bridge_pipe.close()
        self._stop_child()

    def _stop_child(self):
        if hasattr(self, "_pipe"):
            self._pipe.close()
        if hasattr(self, "_process") and self._process.pid is not None:
            self._process.join(1)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(5)

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()


def load_committed_app_evaluation(state_dir, registry, project_id):
    """Host-only publication recovery; no memory key or sealed-source access."""
    root = Path(state_dir).absolute()
    _private_dir(root)
    registry._verify_store_identities()
    intake, conf, final = registry._ledgers()

    def read(name, limit=_MAX_META):
        return judge._read_body(root / name, limit)

    admission = _llm_json.loads(read("admission.json"))
    if admission.get("project_id") != project_id:
        raise ValueError("App evaluation project identity differs.")
    authority = registry.verify_claim(handle=admission["handle"], claim_id=admission["claim_id"],
                                     authority_sha256=admission["authority_sha256"])
    receipt = _receipt(_llm_json.loads(read("source_receipt.json")))
    manifest = _manifest(_llm_json.loads(read("manifest.json")))
    binding = receiver.AppOwnedFinalBinding(**_llm_json.loads(read("final_binding.json")))
    receiver._verify_app_authority(manifest, authority, receipt, binding=binding)
    custody = CustodyContext(final, manifest.family, manifest.edition, manifest.aliases, manifest.holdout_alias_digests)
    receiver._verify_intake(manifest, binding, custody, conf, intake, receipt)
    frozen = binding.frozen(manifest)
    state = final.state(frozen)
    if state.status != "committed" or not state.result_sha256:
        raise ValueError("No ledger-committed official/fixture final aggregate.")
    result_bytes = read("final.json")
    confirmation_bytes = read("confirmation.json")
    if (sha256(result_bytes) != state.result_sha256 or sha256(confirmation_bytes) != binding.confirmation_receipt_sha256
            or conf.state(manifest._frozen("confirmation", manifest.digest())) != LedgerState("committed", sha256(confirmation_bytes))):
        raise ValueError("Committed aggregate receipt digest differs.")
    result, confirmation = _llm_json.loads(result_bytes), _llm_json.loads(confirmation_bytes)
    fixed = {"schema_version": "app-owned-sealed-final-receipt.v1", "phase": "holdout", "fixture_only": manifest.fixture_only,
        "synthetic": manifest.fixture_only, "official_evaluation": not manifest.fixture_only, "provider_verified": False,
        "authority_sha256": authority.authority_sha256, "final_binding_sha256": binding.digest(),
        "frozen_manifest_sha256": manifest.digest(), "model_sha256": manifest.model_sha256,
        "confirmation_receipt_sha256": binding.confirmation_receipt_sha256,
        "source_intake_receipt_sha256": receipt.receipt_sha256, "prefinal_choice_sha256": binding.prefinal_choice_sha256,
        "custody_mode": "app_owned_process", "custody_binding_sha256": custody.binding_sha256(frozen)}
    if any(result.get(k) != v or type(result.get(k)) is not type(v) for k, v in fixed.items()):
        raise ValueError("Committed app aggregate differs from exact authority.")
    recipe, model = read("recipe.json", MAX_RECIPE_BYTES), read("model.json", _MAX_MODEL)
    part = _llm_json.loads(read("partition.json"))
    baseline = read("baseline.json", _MAX_BASELINE) if manifest.baseline_sha256 else None
    if (sha256(recipe) != manifest.recipe_file_sha256 or sha256(model) != manifest.model_sha256
            or canonical_sha256(part) != binding.partition_receipt_sha256
            or (sha256(baseline) if baseline else None) != manifest.baseline_sha256):
        raise ValueError("Saved app model or partition artifact changed.")
    relay = receiver.PrefinalRelayEvidence(*(read("prefinal_" + name, limit) for name, limit in
        (("request_json", 2_000_000), ("response_json", 32768), ("diagnostic_json", 16384))))
    if relay.digest() != binding.prefinal_relay_evidence_sha256:
        raise ValueError("Saved prefinal relay evidence changed.")
    recipe_spec = parse_recipe(_llm_json.loads(recipe))
    objective = objective_for(recipe_spec)
    minimize = lower_is_better(objective)
    proof = judge._valid_confirmation_record(root / "confirmation.json", manifest, recipe_spec, objective, minimize,
        conf, base_receipt=receiver._app_confirmation_base)
    if proof != binding.confirmation_receipt_sha256 or confirmation["rows"] != part["confirmation_rows"]:
        raise ValueError("Committed Confirmation population or proof changed.")
    packet = receiver.build_sealed_fixture_final_packet(manifest=manifest, confirmation=confirmation,
        confirmation_receipt_sha256=proof, authority_sha256=authority.authority_sha256,
        candidate_id=manifest.candidate_id, baseline_id=manifest.baseline_id)
    receiver._verified_prefinal(binding, relay, packet)
    extras = {"metric_id", "rows", "score", "absolute_gate_passed", "final_gate_passed"}
    if manifest.baseline_rule_id is not None:
        extras.update({"baseline_rule_id","baseline_sha256","baseline_decision_sha256","baseline_score",
            "baseline_gain","baseline_gain_passed","strict_baseline_improvement","comparative_passed"})
    if (set(result) != set(fixed) | extras or result["metric_id"] != objective.metric_id
            or type(result["rows"]) is not int or not 1 <= result["rows"] <= MAX_ROWS
            or type(result["score"]) not in (int, float) or not math.isfinite(result["score"])):
        raise ValueError("Committed final aggregate has an invalid metric/population schema.")
    abs_pass = judge._passes(recipe_spec, result["score"], minimize)
    gates = {"absolute_gate_passed": abs_pass, "final_gate_passed": abs_pass}
    if manifest.baseline_rule_id is not None:
        if (result["baseline_rule_id"] != manifest.baseline_rule_id or result["baseline_sha256"] != manifest.baseline_sha256
                or result["baseline_decision_sha256"] != manifest.baseline_decision_sha256
                or type(result["baseline_score"]) not in (int,float) or not math.isfinite(result["baseline_score"])):
            raise ValueError("Committed baseline differs from the selected frozen baseline.")
        gain, gain_pass = judge._gain_and_gate(recipe_spec, objective, result["score"], result["baseline_score"])
        if result["baseline_gain"] != gain:
            raise ValueError("Committed comparative gain differs from the registered metric.")
        gates.update(baseline_gain_passed=gain_pass, strict_baseline_improvement=gain > 0,
            comparative_passed=gain_pass and gain > 0, final_gate_passed=abs_pass and gain_pass and gain > 0)
    if any(result[k] is not v for k,v in gates.items()):
        raise ValueError("Committed final gate differs from the registered criteria.")
    return {"manifest": manifest, "binding": binding, "partition": part, "recipe_bytes": recipe,
        "model_bytes": model, "baseline_bytes": baseline, "confirmation": confirmation, "final": result,
        "confirmation_receipt_sha256": sha256(confirmation_bytes), "receipt_sha256": state.result_sha256}
