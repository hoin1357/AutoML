"""Prospective fixture-only assessment coordinator.

Connect the explicit app plan, measured Search choices, trusted numeric fit,
one-use synthetic judge and label-free predictor. This is NOT a Studio
runtime, old-DEV upgrade, provider verification or production authority.
Trusted fixture host must independently pin the actual pre-search plan receipt
and completed Search journal digest. Hash consistency cannot authenticate
an untrusted caller or establish custody. No resume/replay API is offered.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import re
import stat

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256, require_plain
from harness.broker.codex_transport import CODEX_EFFORTS
from harness.broker.injection_guard import validate_output
from harness.broker.release import canonical_json
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger
from . import declarative_judge as judge, referee
from ._referee_metrics import lower_is_better, objective_for
from .declarative_baseline import freeze_target_baseline
from .declarative_dev import resolve_declarative_search_layout
from .declarative_dev_evidence import measured_dev_rows
from .declarative_final_choice import build_final_choice, build_freeze_choice, decode_assessment_choice
from .declarative_final_plan import FinalPlanCompilation, decode_final_split_plan
from .declarative_finish_evidence import verify_prospective_search_finish
from .declarative_frozen import FrozenTrainingBinding, fit_frozen, predict_frozen, read_frozen_manifest
from .declarative_partition import materialize_static_dev_partitions
from .design_package import ExecutionContract, execution_contract_to_referee_recipe
from .orchestration.declarative_controller import _engine_digest as search_engine_digest

_POLICY = "trusted_declarative_assessment"
_FIXTURE_CAPABILITY = "synthetic_named_baseline_v1"
_APP_CAPABILITY = "app_owned_named_baseline_v1"


def _digest(value):
    if type(value) is not str or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Require an exact pinned SHA-256 binding.")
    return value


def _write_once(path, payload):
    # Every artifact below lives under a newly made private fixture directory.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _verified_compilation(value, *, app_owned=False):
    if (type(value) is not FinalPlanCompilation or value.prototype_compatible is not True
            or value.blocking_reasons or value.contract is None or value.recipe is None
            or (app_owned and (value.app_evaluator_capability != _APP_CAPABILITY or value.fixture_evaluator_capability is not None))
            or (not app_owned and (value.app_evaluator_capability is not None or value.fixture_evaluator_capability not in (None, _FIXTURE_CAPABILITY)))
            or canonical_sha256(value.plan) != _digest(value.plan_sha256)):
        raise ValueError("Require an explicit compatible prospective final plan.")
    plan = decode_final_split_plan(value.plan)
    contract = ExecutionContract.model_validate(value.contract.model_dump(mode="json"))
    recipe_doc = execution_contract_to_referee_recipe(contract)
    if (recipe_doc != value.recipe or recipe_doc["final_fit_scope"] != "development_excluding_confirmation"
            or plan.final_fit_scope != recipe_doc["final_fit_scope"]
            or plan.split_mode != recipe_doc["split_mode"] or plan.n_splits != recipe_doc["n_splits"]
            or plan.confirmation_fraction != recipe_doc["confirmation_fraction"]
            or plan.screen_fold_ids != contract.screen_fold_ids
            or objective_for(recipe_doc).metric_id != plan.assessment_criterion.metric_id):
        raise ValueError("Prospective plan and registered recipe differ.")
    recipe, criterion = referee.parse_recipe(recipe_doc), plan.assessment_criterion
    if (recipe.chronological or recipe.feature_available_on or recipe.history_policy or recipe.slice_specs
            or recipe.secondary_gates or recipe.min_promotion_gain is not None
            or recipe.release_error_examples or recipe.release_regression_holdout_rows):
        raise ValueError("Unsupported fixture evaluation constraint.")
    authority = _digest(value.authority_sha256)
    contract_digest = canonical_sha256(contract.model_dump(mode="json"))
    recipe_digest = canonical_sha256(recipe_doc)
    baseline = None
    if criterion.mode == "named_baseline_gain":
        if ((not app_owned and value.fixture_evaluator_capability != _FIXTURE_CAPABILITY)
                or recipe.gate != {"min_gain": criterion.min_gain}):
            raise ValueError("Named comparison requires the explicit evaluator capability and margin.")
        baseline = {"schema_version": "trusted-static-app-baseline-plan.v1" if app_owned else "trusted-static-fixture-baseline-plan.v1",
                    **({"app_evaluator_capability": _APP_CAPABILITY} if app_owned
                       else {"fixture_evaluator_capability": _FIXTURE_CAPABILITY}),
                    "plan_sha256": value.plan_sha256, "authority_sha256": authority,
                    "agreement_sha256": contract.agreement_sha256,
                    "execution_contract_sha256": contract_digest, "recipe_sha256": recipe_digest,
                    "rule_id": criterion.comparison_rule_id, "metric_id": criterion.metric_id,
                    "operator": criterion.operator, "min_gain": criterion.min_gain}
        if baseline != value.baseline_decision or canonical_sha256(baseline) != value.baseline_decision_sha256:
            raise ValueError("Exact pre-search comparison decision differs from compiled plan.")
    else:
        direction = "max" if criterion.operator == "at_most" else "min"
        if (recipe.gate not in ({f"mean_{direction}": criterion.threshold}, {f"worst_{direction}": criterion.threshold})
                or value.baseline_decision is not None or value.baseline_decision_sha256 is not None):
            raise ValueError("Absolute criterion must be exact; no automatic comparator.")
    return plan, contract, recipe_doc, recipe, baseline


def _verified_search(state, state_sha256, *, compilation, contract, recipe, development_csv, plan_receipt_sha256,
                     app_owned=False, expected_host_authority_sha256=None, feature_transform_version=None):
    # The pin is a trusted host assertion of the actual durable Search journal,
    # not an authentication token that a research role may supply.
    if type(state) is not dict or canonical_sha256(state) != _digest(state_sha256):
        raise ValueError("Prospective Search state differs from its admitted journal digest.")
    state = json.loads(json_bytes(state))  # immutable caller-independent snapshot
    binding = state.get("binding") or {}
    from .static_feature_profile import checked_version
    if binding.get("feature_transform_version") != checked_version(feature_transform_version):
        raise ValueError("Research preprocessing authority differs from the pinned host.")
    expected = {"assessment_authority": _digest(compilation.authority_sha256),
                "assessment_plan": _digest(compilation.plan_sha256),
                "assessment_plan_receipt": _digest(plan_receipt_sha256),
                "decision_policy": _POLICY, "recipe": canonical_sha256(compilation.recipe),
                "contract": canonical_sha256(contract.model_dump(mode="json")),
                "package": contract.package_sha256, "engine": search_engine_digest(),
                "development": sha256(development_csv)}
    if app_owned:
        expected["assessment_host_authority"] = _digest(expected_host_authority_sha256)
        if (state.get("prospective_assessment_search") is not True or binding.get("assessment_source_kind") != "app_owned"
                or not binding.get("source_intake_receipt_sha256") or not binding.get("approved_scope_sha256")):
            raise ValueError("Require actual prospective app source and scope bindings.")
        _digest(binding["source_intake_receipt_sha256"])
        _digest(binding["approved_scope_sha256"])
    if (state.get("fixture_only") is not (not app_owned) or state.get("official_evaluation") is not False
            or state.get("status") != "search_completed_for_assessment"
            or state.get("execution_kind") != "trusted_declarative_dev"
            or state.get("confirmation") is not None or state.get("selected_bundle_id") is not None
            or any(binding.get(key) != value for key, value in expected.items())):
        raise ValueError("Require the exact prospective fixture Search binding; old DEV cannot be upgraded.")
    layout = resolve_declarative_search_layout(development_csv, recipe)
    classes = layout["class_resolution"]
    if (layout["search_folds_sha256"] != binding.get("search_folds")
            or state.get("class_resolution") != classes
            or binding.get("class_resolution") != (canonical_sha256(classes) if classes is not None else None)):
        raise ValueError("App Search fold or class-order binding differs from the registered population.")
    # Reuse the display/receipt verifier, including spec/measurement/fold hashes.
    measured = measured_dev_rows(state)
    objective = objective_for(recipe)
    if any(row["metric_id"] != objective.metric_id or row["minimize"] != lower_is_better(objective)
           or row["fold_count"] != recipe.n_splits for row in measured):
        raise ValueError("Measurement metric differs from the prospective assessment.")
    return state, measured, layout


def _selected_entry(state, ident, *, is_baseline):
    entries = [entry for entry in state["declarative_measurements"] if entry.get("experiment_id") == ident]
    if len(entries) != 1 or entries[0]["evaluation_status"] != "completed":
        raise ValueError("Exact selected measurement is absent or ambiguous.")
    entry = entries[0]
    value = entry["measurement"]
    if ((value.get("measurement_kind") == "baseline") != is_baseline
            or (entry["action"] == "measure_baseline") != is_baseline):
        raise ValueError("Selected experiment kind differs from the app-role choice.")
    if not is_baseline and (entry["action"] not in {"screen_candidate", "submit_candidate"}
                            or value.get("training_objective") != entry["experiment"].get("objective")):
        raise ValueError("Selected model experiment and measured training objective differ.")
    return entry


def _verified_finish(state, *, request_json, response_json, diagnostic_json,
                     expected_host_authority_sha256, expected_model, expected_effort, feature_transform_version=None):
    """Actual prospective mailbox runs must carry their exact finish evidence.

    Hand-built unit fixtures have no prospective mailbox markers and must not
    claim relay evidence; this separation is not production authorization.
    """
    evidence = (request_json, response_json, diagnostic_json, expected_host_authority_sha256,
                expected_model, expected_effort)
    if state.get("prospective_assessment_search") is not True:
        if ("prospective_assessment_search" in state or "search_finish_receipt" in state
                or "assessment_host_authority" in state["binding"]
                or state.get("stop_reason") == "finish_search_for_assessment"
                or any(value is not None for value in evidence)):
            raise ValueError("Prospective relay evidence cannot be downgraded to a scripted fixture.")
        return None
    if (any(value is None for value in evidence) or type(expected_model) is not str
            or expected_model.lower().startswith("sk-") or expected_model == "codex-default"
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", expected_model)
            or type(expected_effort) is not str or expected_effort not in CODEX_EFFORTS):
        raise ValueError("Require exact prospective Search finish relay records and trusted host/model/effort pin.")
    _digest(expected_host_authority_sha256)
    return verify_prospective_search_finish(state=state, request_json=request_json,
        response_json=response_json, diagnostic_json=diagnostic_json,
        expected_host_authority_sha256=expected_host_authority_sha256,
        expected_model=expected_model, expected_effort=expected_effort,
        **({"feature_transform_version": feature_transform_version} if feature_transform_version is not None else {}))


def _verified_custody(custody, confirmation_ledger, holdout_path):
    if (type(custody) is not CustodyContext or type(custody.ledger) is not CustodyLedger
            or type(confirmation_ledger) is not CustodyLedger or os.name != "posix"
            or type(custody.aliases) is not tuple
            or any(type(value) is not str or not value.startswith("synthetic:") or len(value) <= 10
                   for value in (custody.family, custody.edition, *custody.aliases))
            or os.environ.get("HARNESS_ISOLATED_EVALUATOR_STORE_ID") != custody.ledger.store_id
            or custody.ledger.store_id == confirmation_ledger.store_id):
        raise ValueError("Require existing pinned, distinct synthetic fixture judge stores.")
    for ledger in (custody.ledger, confirmation_ledger):
        if not stat.S_ISREG(require_plain(ledger.path).st_mode):
            raise ValueError("Fixture judge store must be an existing plain file.")
    if custody.ledger.path.samefile(confirmation_ledger.path):
        raise ValueError("Fixture judge stores cannot alias.")
    # Metadata only. No digest, parse or read of this file before the judge
    # consumes its durable reservation.
    holdout = Path(holdout_path).absolute()
    if not stat.S_ISREG(require_plain(holdout).st_mode):
        raise ValueError("Require a plain sealed synthetic fixture path.")
    if any(holdout.samefile(ledger.path) for ledger in (custody.ledger, confirmation_ledger)):
        raise ValueError("Sealed fixture cannot alias a judge store.")
    return holdout


class FixtureAssessmentCoordinator:
    """One prospective fixture lifecycle; ordinary DEV and production excluded."""

    def __init__(self, *, compilation: FinalPlanCompilation, plan_receipt_sha256: str,
                 search_state: dict, search_state_sha256: str, development_csv: bytes,
                 custody: CustodyContext, confirmation_ledger: CustodyLedger, holdout_path, output_dir,
                 finish_request_json: bytes | None = None, finish_response_json: bytes | None = None,
                 finish_diagnostic_json: bytes | None = None, expected_host_authority_sha256: str | None = None,
                 expected_model: str | None = None, expected_effort: str | None = None):
        if type(development_csv) is not bytes:
            raise ValueError("Require admitted immutable synthetic development CSV bytes.")
        # Reject non-fixture or wrong-store requests before interpreting even
        # the development CSV. This check never opens the sealed body.
        holdout = _verified_custody(custody, confirmation_ledger, holdout_path)
        plan, contract, recipe_doc, recipe, baseline = _verified_compilation(compilation)
        state, measured, layout = _verified_search(search_state, search_state_sha256,
            compilation=compilation, contract=contract, recipe=recipe, development_csv=development_csv,
            plan_receipt_sha256=plan_receipt_sha256)
        finish_digest = _verified_finish(state, request_json=finish_request_json,
            response_json=finish_response_json, diagnostic_json=finish_diagnostic_json,
            expected_host_authority_sha256=expected_host_authority_sha256,
            expected_model=expected_model, expected_effort=expected_effort)
        output = Path(output_dir).absolute()
        if not stat.S_ISDIR(require_plain(output.parent).st_mode):
            raise ValueError("Require an existing plain private fixture parent directory.")
        output.mkdir(mode=0o700, exist_ok=False)
        self._phase = "search_completed_for_assessment"
        self._plan_digest, self._authority = compilation.plan_sha256, compilation.authority_sha256
        self._plan_receipt, self._search_pin = plan_receipt_sha256, search_state_sha256
        self._finish_digest = finish_digest
        self._state, self._measured, self._layout = state, measured, layout
        self._recipe_doc, self._recipe = recipe_doc, recipe
        self._recipe_bytes, self._development = json_bytes(recipe_doc), development_csv
        self._baseline_plan = baseline
        self._baseline_plan_digest = canonical_sha256(baseline) if baseline else None
        self._custody, self._confirmation_ledger, self._holdout = custody, confirmation_ledger, holdout
        sealed_stat = holdout.stat()
        self._holdout_identity = (sealed_stat.st_dev, sealed_stat.st_ino)
        self._output = output
        self._manifest = self._manifest_pin = self._model = self._baseline = None
        self._candidate_id = self._baseline_id = None
        self._confirmation_result = self._final_result = None
        _write_once(output / "admission.json", json_bytes({
            "fixture_only": True, "official_evaluation": False, "plan_sha256": self._plan_digest,
            "plan_receipt_sha256": self._plan_receipt, "assessment_authority_sha256": self._authority,
            "search_state_sha256": self._search_pin, "recipe_sha256": canonical_sha256(recipe_doc),
            "contract_sha256": state["binding"]["contract"], "engine_sha256": state["binding"]["engine"],
            "baseline_plan_sha256": self._baseline_plan_digest,
            **({"prospective_search_finish_sha256": finish_digest,
                "assessment_host_authority_sha256": expected_host_authority_sha256,
                "requested_model": expected_model, "requested_effort": expected_effort}
               if finish_digest is not None else {}),
        }))
        _write_once(output / "plan.json", json_bytes(plan.model_dump(mode="json")))
        if baseline is not None:
            _write_once(output / "baseline_plan.json", json_bytes(baseline))

    @property
    def phase(self):
        return self._phase

    def _require_phase(self, expected):
        if self._phase != expected:
            raise ValueError("Fixture assessment is not in the requested phase.")
        if self._state["binding"]["engine"] != search_engine_digest():
            raise ValueError("Prospective assessment engine changed.")

    def freeze_packet(self):
        self._require_phase("search_completed_for_assessment")
        packet = build_freeze_choice(self._state, authority_sha256=self._authority,
            recipe_sha256=canonical_sha256(self._recipe_doc),
            comparison_rule_id=self._baseline_plan["rule_id"] if self._baseline_plan else None)
        # The app decision packet itself now commits to the admitted relay
        # finish, not just the measured Search state. No relay logs enter the role.
        if self._finish_digest is not None:
            packet = replace(packet, choice_binding_sha256=canonical_sha256({
                "search_choice_binding_sha256": packet.choice_binding_sha256,
                "prospective_search_finish_sha256": self._finish_digest}))
        return packet

    def _accept(self, packet, raw_response, request_sha256, name):
        if packet.digest() != _digest(request_sha256):
            raise ValueError("Role answer does not bind the exact app-authored choice packet.")
        receipt = decode_assessment_choice(packet, raw_response)
        # Commit the selected action before any model fit or protected stage.
        self._phase = "choice_consumed"
        _write_once(self._output / name, json_bytes(receipt))
        return receipt

    def freeze(self, raw_response: str, *, request_sha256: str):
        """Select exactly one measured model; never auto-rank, substitute or refit."""
        receipt = self._accept(self.freeze_packet(), raw_response, request_sha256, "freeze_choice.json")
        selected = receipt["decision"]
        if selected["action"] != "freeze_for_confirmation":
            self._phase = "stopped"
            return {"status": selected["action"], "official_evaluation": False, "fixture_only": True}
        self._candidate_id, self._baseline_id = selected["candidate_id"], selected["baseline_id"]
        model_entry = _selected_entry(self._state, self._candidate_id, is_baseline=False)
        baseline_entry = (_selected_entry(self._state, self._baseline_id, is_baseline=True)
                          if self._baseline_id is not None else None)
        if ((baseline_entry is None) != (self._baseline_plan is None)
                or (baseline_entry is not None and baseline_entry["experiment"] != {"rule_id": self._baseline_plan["rule_id"]})):
            raise ValueError("Selected measured comparator differs from the pre-search plan.")
        partitions = materialize_static_dev_partitions(self._development, self._recipe_bytes,
            expected_development_sha256=self._state["binding"]["development"],
            expected_recipe_sha256=canonical_sha256(self._recipe_doc))
        part = partitions.receipt
        for entry in (model_entry, baseline_entry):
            if entry is not None and entry["measurement"]["search_rows"] != part["training_rows"]:
                raise ValueError("Selected Search measurement population differs from frozen training.")
        classes = self._layout["class_resolution"]
        if part["class_order_sha256"] != canonical_sha256(classes["classes"] if classes else []):
            raise ValueError("Frozen training class-order binding differs from Search.")
        model_decision = {"plan_receipt_sha256": self._plan_receipt,
            "plan_sha256": self._plan_digest, "search_state_sha256": self._search_pin,
            "choice_receipt_sha256": canonical_sha256(receipt),
            "selected_measurement_sha256": model_entry["measurement_sha256"],
            **({"prospective_search_finish_sha256": self._finish_digest} if self._finish_digest is not None else {})}
        freeze_digest = canonical_sha256(model_decision)
        binding = FrozenTrainingBinding(part["source_sha256"], part["training_sha256"], part["recipe_sha256"],
            referee._engine_digest(), model_entry["binding"]["spec_sha256"], freeze_digest, part["class_order_sha256"])
        self._model = fit_frozen(json_bytes({"action": model_entry["action"], "experiment": model_entry["experiment"]}),
                                 partitions.training_csv, self._recipe_bytes, binding)
        baseline_digest = baseline_selection = None
        if baseline_entry is not None:
            baseline_selection = {"presearch_baseline_plan_sha256": self._baseline_plan_digest,
                "plan_receipt_sha256": self._plan_receipt, "search_state_sha256": self._search_pin,
                "freeze_choice_receipt_sha256": canonical_sha256(receipt),
                "selected_baseline_id": self._baseline_id,
                "selected_baseline_measurement_sha256": baseline_entry["measurement_sha256"],
                **({"prospective_search_finish_sha256": self._finish_digest} if self._finish_digest is not None else {})}
            baseline_digest = canonical_sha256(baseline_selection)
            self._baseline = freeze_target_baseline(self._baseline_plan["rule_id"], baseline_digest,
                partitions.training_csv, self._recipe_bytes, binding)
        # Do not persist Search inputs unnecessarily; keep exact frozen model,
        # plan and the materialized synthetic Confirmation inside judge storage.
        self._manifest = judge.SyntheticJudgeManifest(self._custody.family, self._custody.edition,
            self._custody.aliases, part["confirmation_sha256"], self._recipe.holdout_sha256,
            self._custody.holdout_alias_digests, sha256(self._recipe_bytes), sha256(self._model),
            binding, self._confirmation_ledger.store_id, self._custody.ledger.store_id,
            baseline_rule_id=self._baseline_plan["rule_id"] if self._baseline_plan else None,
            baseline_sha256=sha256(self._baseline) if self._baseline else None,
            baseline_decision_sha256=baseline_digest)
        self._manifest_pin = self._manifest.digest()
        self._freeze_binding_bytes = json_bytes({"model_decision": model_decision,
            "model_decision_sha256": freeze_digest, "baseline_selection": baseline_selection,
            "baseline_selection_sha256": baseline_digest})
        # Check before publication that these fixture-family reservations are
        # available; the actual judge will acquire the durable claim.
        for ledger, phase in ((self._custody.ledger, "holdout"), (self._confirmation_ledger, "confirmation")):
            if ledger.state(self._manifest._frozen(phase, self._manifest_pin)).status != "unattempted":
                raise ValueError("Fixture evaluation attempt is not fresh.")
        for name, payload in (("recipe.json", self._recipe_bytes), ("partition.json", json_bytes(part)),
                              ("model.json", self._model), ("confirmation.csv", partitions.confirmation_csv),
                              ("manifest.json", json_bytes(asdict(self._manifest))),
                              ("freeze_binding.json", self._freeze_binding_bytes)):
            _write_once(self._output / name, payload)
        if self._baseline is not None:
            _write_once(self._output / "baseline.json", self._baseline)
        self._development = None
        self._phase = "frozen"
        return {"status": "frozen", "fixture_only": True, "official_evaluation": False,
                "manifest_sha256": self._manifest_pin, "candidate_id": self._candidate_id,
                "baseline_id": self._baseline_id}

    def _judge_inputs(self):
        if self._manifest.digest() != self._manifest_pin:
            raise ValueError("Frozen fixture manifest changed.")
        if (self._manifest.model_sha256 != sha256(self._model)
                or self._manifest.recipe_file_sha256 != sha256(self._recipe_bytes)
                or self._manifest.baseline_sha256 != (sha256(self._baseline) if self._baseline is not None else None)):
            raise ValueError("Frozen model or baseline bytes changed.")
        # Operationally, the immutable artifacts are the authority; verify
        # each saved artifact independently, not merely the in-memory object.
        for name, payload in (("recipe.json", self._recipe_bytes), ("model.json", self._model),
                              ("manifest.json", json_bytes(asdict(self._manifest))),
                              ("freeze_binding.json", self._freeze_binding_bytes)):
            if self._read_private_artifact(self._output / name, len(payload)) != payload:
                raise ValueError("Saved frozen fixture artifact changed.")
        if self._baseline is not None and self._read_private_artifact(self._output / "baseline.json", len(self._baseline)) != self._baseline:
            raise ValueError("Saved frozen fixture baseline changed.")
        return dict(manifest=self._manifest, approved_manifest_sha256=self._manifest_pin,
            custody=self._custody, confirmation_ledger=self._confirmation_ledger,
            recipe_bytes=self._recipe_bytes, model_bytes=self._model, baseline_bytes=self._baseline)

    def _require_not_holdout(self, path):
        # Never allow even a substituted hard link to be consumed as a model,
        # receipt or Confirmation file before the final reservation.
        candidate = Path(path).stat()
        identity = (candidate.st_dev, candidate.st_ino)
        try:
            current = self._holdout.stat()
            current_identity = (current.st_dev, current.st_ino)
        except FileNotFoundError:
            # Once scored, label-free prediction need not have the sealed
            # fixture mounted at all. The original inode remains prohibited.
            current_identity = None
        if identity in (self._holdout_identity, current_identity):
            raise ValueError("Private fixture artifact aliases the sealed final fixture.")

    def _read_private_artifact(self, path, limit):
        self._require_not_holdout(path)
        return judge._read_body(path, limit)

    def _committed(self, phase, expected):
        ledger = self._confirmation_ledger if phase == "confirmation" else self._custody.ledger
        frozen = self._manifest._frozen(phase, self._manifest_pin)
        state = ledger.state(frozen)
        if state.status != "committed" or not state.result_sha256:
            raise ValueError("Require an existing ledger-committed synthetic aggregate.")
        path = self._output / ("confirmation_result.json" if phase == "confirmation" else "holdout_result.json")
        raw = self._read_private_artifact(path, judge._MAX_RECEIPT)
        receipt = _llm_json.loads(raw)
        if sha256(raw) != state.result_sha256 or receipt != expected:
            raise ValueError("Synthetic receipt differs from its recorded committed aggregate.")
        return receipt, state.result_sha256

    def confirm(self):
        """One stock synthetic Confirmation judge call, using exact frozen bytes."""
        self._require_phase("frozen")
        inputs = self._judge_inputs()
        self._require_not_holdout(self._output / "confirmation.csv")
        self._phase = "confirmation_attempted"
        result = judge.evaluate_synthetic_confirmation(**inputs, confirmation_path=self._output / "confirmation.csv",
            result_path=self._output / "confirmation_result.json")
        self._confirmation_result = result
        checked, _ = self._committed("confirmation", result)
        self._phase = "confirmation_committed"
        return dict(checked)

    def final_packet(self):
        """Bind only the committed Confirmation aggregate to the next app-role packet."""
        self._require_phase("confirmation_committed")
        self._judge_inputs()
        receipt, digest = self._committed("confirmation", self._confirmation_result)
        packet = build_final_choice(authority_sha256=self._authority, frozen_manifest_sha256=self._manifest_pin,
            confirmation_receipt_sha256=digest, candidate_id=self._candidate_id,
            confirmation_passed=receipt["confirmation_passed"], baseline_id=self._baseline_id)
        # The existing choice validator remains authoritative. Include only
        # the ledger-verified aggregate facts BEFORE the request digest is sent.
        payload = json.loads(packet.role_context.messages[1][1])
        payload["confirmation_measurement"] = {key: receipt[key] for key in
            ("metric_id", "rows", "score", "baseline_rule_id", "baseline_score", "baseline_gain",
             "baseline_gain_passed") if key in receipt}
        validate_output(payload, packet.role_context.messages[0][1])
        context = replace(packet.role_context, messages=(packet.role_context.messages[0], ("user", canonical_json(payload))))
        return replace(packet, role_context=context)

    def final(self, raw_response: str, *, request_sha256: str):
        """Hold/report without access, or exactly one judge evaluation of frozen model."""
        receipt = self._accept(self.final_packet(), raw_response, request_sha256, "final_choice.json")
        action = receipt["decision"]["action"]
        if action != "evaluate_frozen":
            self._phase = "stopped"
            return {"status": action, "fixture_only": True, "official_evaluation": False}
        inputs = self._judge_inputs()
        self._phase = "final_attempted"
        result = judge.evaluate_synthetic_holdout(**inputs,
            confirmation_receipt_path=self._output / "confirmation_result.json", holdout_path=self._holdout,
            result_path=self._output / "holdout_result.json")
        self._final_result = result
        checked, _ = self._committed("holdout", result)
        self._phase = "final_committed"
        return dict(checked)

    def predict(self, feature_csv: bytes):
        """Only after a bound, passing fixture final result; never fit again."""
        self._require_phase("final_committed")
        self._judge_inputs()
        final, _ = self._committed("holdout", self._final_result)
        _, confirmation_digest = self._committed("confirmation", self._confirmation_result)
        objective = objective_for(self._recipe)
        if (final["confirmation_receipt_sha256"] != confirmation_digest
                or not judge._passes(self._recipe, final["score"], lower_is_better(objective))
                or (self._baseline is not None and final.get("final_gate_passed") is not True)):
            raise ValueError("Final fixture gate did not pass for this exact frozen model.")
        # No candidate code, label input, model replacement or re-training.
        return predict_frozen(self._model, self._manifest.model_sha256, self._manifest.binding, feature_csv)
