"""Run the ontology agent against the locked Search workspace and bind its evidence."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import sleep
from typing import Literal, Self

from pydantic import Field, ValidationError, model_validator

from harness import _llm_json
from harness._artifact_io import (
    ArtifactIntegrityError, publish_staged_directory, read_artifact_bytes, require_plain, write_atomic_bytes,
)
from harness.broker import APITransport, RoleContext
from harness.broker.injection_guard import InjectionBlocked, validate_output
from harness.broker.release import canonical_json, ontology_search_eda_instruction
from harness.broker.transport import TransportFailure, send_attempt, transport_retry_delay
from harness.contracts.common import Contract, canonical_sha256
from harness.model_lab.design_package import (
    ExecutionContract, ValidatedDesignPackage, build_execution_contract,
)
from harness.model_lab.orchestration.context import project_decision_summary
from harness.model_lab.orchestration.journal import DesignJournal, atomic_json
from harness.model_lab.orchestration.workspace import SearchWorkspace, SummaryTooLarge, _aggregate_stdout
from harness.paths import project_root

from .catalog import OntologyObservation, ServiceOntology


# Bound the serialized evidence, independently of a customer’s exploration budget.
_RECEIPT_TOOL_LIMIT = 24
_LOG = logging.getLogger(__name__)
_DIRECTORY = "search_eda"
_RECEIPT = "search_eda.json"
_ONTOLOGY = "ontology.json"
_SCHEMA_VERSION = "ontology-search-eda.v3"
_PRIOR_SCHEMA = "ontology-search-eda.v2"
_MAX_RECEIPT_BYTES = 3_999_999
# Leave room for 24 tool records or 23 tools and a finish response of up to 256 KiB.
_TOOL_TEXT_BYTES = 30_000
_TOOL_CODE_BYTES = 40_000
_FILE_READ_BYTES = 16_000
_SCHEMA_FEEDBACK = (
    "Return a valid SearchEDATurn. read_file requires a relative path and an ordered line range. "
    "run_python requires code. Set unused path, start_line, end_line, and code to null. "
    "Use observations=[] for every action except finish."
)
_MERGE_FEEDBACK = {
    "duplicate_observation_id": "Use unique observation_id values that are absent from existing_observation_ids.",
    "invalid_hypothesis": (
        "Use an observation_id from domain_hypotheses as hypothesis_id and provide its finding, "
        "or set both fields to null for an independent observation."
    ),
    "unknown_related_properties": "Choose related_properties only from known_ontology_properties.",
    "invalid_evidence_tool_ids": (
        "Cite only eligible_evidence_tool_ids in evidence_tool_ids. list_files cannot be cited. "
        "Eligible tools must show results from reading Search rows."
    ),
    "calculation_required": (
        "A file preview cannot establish a pattern. Cite a successful run_python aggregation "
        "with positive n and a numeric metric beyond n, "
        "or mark an untested idea as hypothesis or caveat."
    ),
    "unknown_metric": (
        "Cite exact tool-NN.metric_name keys from numeric run_python results listed in evidence_tool_ids. "
        "Include the sample size and only the few metrics needed for this observation."
    ),
}
_TOOL_REJECTION_REASONS = {
    "list_files": "Could not list files in the Search workspace.",
    "read_file": "Could not read the file. Use a relative file path from list_files and an ordered line range.",
    "run_python": "Could not run Python in the Search workspace. Check the code and its workspace file access.",
}


class _MergeRejected(ValueError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(_MERGE_FEEDBACK[reason])


class SearchObservation(OntologyObservation):
    observation_id: str = Field(
        min_length=1, max_length=200,
        description="existing_observation_ids에 없는 새 고유 관찰 ID입니다.",
    )
    topic: str = Field(min_length=1, max_length=200)
    summary: str = Field(min_length=1, max_length=2_000)
    evidence: str = Field(min_length=1, max_length=2_000)
    kind: Literal["observed", "hypothesis", "quirk", "caveat"]
    hypothesis_id: str | None = Field(default=None, min_length=1, max_length=200)
    finding: Literal["consistent", "contradicted", "inconclusive"] | None = None
    related_properties: list[str] = Field(
        max_length=32, description="known_ontology_properties에 있는 속성 이름만 적습니다.",
    )
    evidence_tool_ids: list[str] = Field(
        min_length=1, max_length=_RECEIPT_TOOL_LIMIT,
        description="eligible_evidence_tool_ids에 포함된 완료된 read_file/run_python 도구 ID만 적습니다(list_files 제외).",
    )


class SearchEDATurn(Contract):
    action: Literal["list_files", "read_file", "run_python", "finish"]
    path: str | None = Field(max_length=512)
    start_line: int | None = Field(ge=1)
    end_line: int | None = Field(ge=1)
    code: str | None = Field(max_length=65_536)
    observations: list[SearchObservation] = Field(max_length=24)

    @model_validator(mode="after")
    def check_action(self) -> Self:
        if self.action == "read_file":
            if not self.path or (self.end_line is not None and self.end_line < (self.start_line or 1)):
                raise ValueError("read_file requires a relative path and an ordered line range.")
        elif any(value is not None for value in (self.path, self.start_line, self.end_line)):
            raise ValueError("Only read_file takes a path or line range.")
        if self.action == "run_python":
            if self.code is None or not self.code.strip():
                raise ValueError("run_python requires code.")
        elif self.code is not None:
            raise ValueError("Only run_python takes code.")
        if self.action != "finish" and self.observations:
            raise ValueError("Only finish takes observations.")
        return self


def _binding(package, contract, development_sha256):
    return {"package_sha256": canonical_sha256(package.model_dump(mode="json")),
            "execution_contract_sha256": canonical_sha256(contract.model_dump(mode="json")),
            "development_sha256": development_sha256}


def _known_ontology_properties(ontology: ServiceOntology) -> set[str]:
    properties = set()
    for entity in ontology.entities:
        for prop in entity.properties:
            properties.update((prop.name, f"{entity.entity_id}.{prop.name}"))
            properties.update(f"{source.table_id}.{source.column}" for source in prop.sources
                              if source.table_id and source.column)
    return properties


def _eligible_evidence_tool_ids(evidence) -> set[str]:
    return {tool["tool_id"] for tool in evidence if _inspected_search(tool)}


def _numeric_evidence(item, refs, eligible):
    """Keep exact numeric references, even when a whole tool output exceeds the evidence budget."""
    directional = item.finding in {"consistent", "contradicted"}
    outputs = {}
    for ref in refs:
        tool = eligible[ref]
        result = tool["result"]
        # Scripted runs also need a strict aggregate to make a directional claim.
        if not result.get("aggregate_only") and not (directional and tool["action"] == "run_python"):
            continue
        if tool["action"] == "read_file":
            rows = json.loads(result["content"])["rows"]
            if type(rows) is int and rows > 0:
                outputs[ref] = {"n": rows}
        else:
            text, _ = _aggregate_stdout(result["stdout"])
            if not text:
                raise _MergeRejected("calculation_required")
            outputs[ref] = json.loads(text)
    cited = re.findall(r"(tool-[0-9]{2})\.([A-Za-z][A-Za-z0-9_]*)", item.evidence)
    selected = {ref: {"n": metrics["n"]} for ref, metrics in outputs.items()}
    for ref, key in cited:
        if ref not in outputs or key not in outputs[ref]:
            raise _MergeRejected("unknown_metric")
        selected[ref][key] = outputs[ref][key]
    if directional and not cited:
        raise _MergeRejected("unknown_metric")
    if directional or (item.kind in {"observed", "quirk"} and outputs):
        values = selected if cited else outputs
        if not any(eligible[ref]["action"] == "run_python" and metrics["n"] > 0
                   and any(key != "n" and value is not None for key, value in metrics.items())
                   for ref, metrics in values.items()):
            raise _MergeRejected("calculation_required")
    if len(canonical_json(selected)) > 2_000:
        raise _MergeRejected("unknown_metric")
    if not cited:
        # Preserve complete key/value pairs and all sample sizes for free-text citations.
        remaining = 2_000 - len(canonical_json(selected))
        for ref, values in outputs.items():
            budget = remaining // len(outputs)
            for key, value in values.items():
                if key != "n":
                    budget -= len(canonical_json({key: value})) - 1
                    if budget < 0:
                        break
                    selected[ref][key] = value
    return canonical_json(selected) if selected else ""


def _merge(ontology, observations, evidence, *, legacy=False):
    additions = []
    observation_ids = {item.observation_id for item in ontology.observations}
    hypotheses = {item.observation_id for item in ontology.observations if item.kind == "hypothesis"}
    properties = _known_ontology_properties(ontology)
    eligible = {tool["tool_id"]: tool for tool in evidence if _inspected_search(tool)}
    for item in observations:
        if item.observation_id in observation_ids:
            raise _MergeRejected("duplicate_observation_id")
        if ((item.hypothesis_id is None) != (item.finding is None)
                or (item.hypothesis_id is not None and (legacy or item.hypothesis_id not in hypotheses))):
            raise _MergeRejected("invalid_hypothesis")
        if not set(item.related_properties) <= properties:
            raise _MergeRejected("unknown_related_properties")
        refs = list(dict.fromkeys(item.evidence_tool_ids))
        if not set(refs) <= eligible.keys():
            raise _MergeRejected("invalid_evidence_tool_ids")
        calculations = [eligible[ref]["result"] for ref in refs if eligible[ref]["action"] == "run_python"]
        if item.kind in {"observed", "quirk"} and not calculations:
            raise _MergeRejected("calculation_required")
        observation_ids.add(item.observation_id)
        draft = item.model_dump(exclude={"evidence_tool_ids", "hypothesis_id", "finding"})
        # A successful read proves access, not the truth of free-form model claims.
        # Keep the submitted evidence in the receipt. Forward only numeric tool output.
        draft["kind"] = "caveat" if item.kind in {"caveat", "quirk"} else "hypothesis"
        draft["evidence"] = f"Search EDA ({', '.join(refs)}). LLM 해석은 미검증입니다."
        if legacy:
            # Replay existing v2 receipts exactly against their published ontology digest.
            outputs = " ".join(_json_prefix(
                [result["stdout"] for result in calculations if result.get("aggregate_only")], 2_000))
        else:
            outputs = _numeric_evidence(item, refs, eligible)
            draft["evidence"] += f" 제출 유형 {item.kind}."
            if item.hypothesis_id:
                draft["evidence"] += f" hypothesis_id={item.hypothesis_id} finding={item.finding}."
        if outputs:
            draft["evidence"] += " 집계 코드 출력 " + outputs
        additions.append(OntologyObservation.model_validate(draft).model_dump(mode="json"))
    document = ontology.model_dump(mode="json")
    if additions:
        document["observations"] = [*document.get("observations", []), *additions]
    return ServiceOntology.model_validate(document)


def _run_tool(workspace, turn):
    if turn.action == "list_files":
        return workspace.list_files()
    if turn.action == "read_file":
        return workspace.read_file(turn.path, turn.start_line, turn.end_line,
                                   max_bytes=_FILE_READ_BYTES, track_search_reads=True)
    return workspace.run_python(turn.code, track_search_reads=True)


def _tool_repair(action, error):
    """Do not return paths, data values or the host exception text to a model."""
    if isinstance(error, (MemoryError, TimeoutError)):
        return ("The tool ran out of memory or time. Use run_python with fewer columns and "
                "read_csv(chunksize=10000). Emit only the final aggregate metrics.")
    if isinstance(error, SummaryTooLarge):
        return ("The CSV summary is too large. Changing the line range will not help. "
                "Use run_python on search_data.csv and emit a small number of aggregate metrics.")
    return _TOOL_REJECTION_REASONS[action]


def _inspected_search(tool):
    if tool["status"] != "completed" or tool["action"] not in {"read_file", "run_python"}:
        return False
    result = tool["result"]
    if result.get("search_rows_consumed") is not True:
        return False
    if tool["action"] == "read_file":
        return result["path"] == "search_data.csv" and bool(result["content"].strip())
    return result["exit_code"] == 0 and bool(result["stdout"].strip())


def _inspection_tail(tools, attempts):
    """Bind a discarded final response to the last actual tool, without fabricating a tool call."""
    last = tools[-1]
    if type(attempts) is not int or not 2 <= attempts <= _RECEIPT_TOOL_LIMIT or last["tool_id"] > f"tool-{attempts:02}":
        raise ValueError("Invalid final Search EDA attempt.")
    if last["tool_id"] != f"tool-{attempts:02}":
        reason = "invalid_response"
    elif last["status"] == "completed":
        return None
    elif last.get("recoverable") is True and last["status"] in {"failed", "rejected"}:
        reason = "tool_error"
    else:
        raise ValueError("Unrecoverable final Search EDA tool.")
    return {"attempt": attempts, "last_tool_id": last["tool_id"], "reason": reason}


def _json_prefix(value, limit):
    """Keep the largest prefix of text or a list within an encoded byte limit."""
    if len(canonical_json(value).encode("utf-8")) <= limit:
        return value
    lower, upper = 0, len(value)
    while lower < upper:
        middle = (lower + upper + 1) // 2
        if len(canonical_json(value[:middle]).encode("utf-8")) <= limit:
            lower = middle
        else:
            upper = middle - 1
    return value[:lower]


def _record_tool(entry, turn, result):
    # Measure the encoded JSON, including escaping. Raw character limits alone
    # cannot bound transcripts from repeated tools with multibyte or control text.
    request = turn.model_dump(exclude={"action", "observations"}, exclude_none=True)
    if turn.code is not None:
        preview = _json_prefix(turn.code, _TOOL_CODE_BYTES)
        if preview != turn.code:
            request.update(code=preview, code_truncated=True,
                           code_sha256=hashlib.sha256(turn.code.encode("utf-8")).hexdigest())
    for field in ("files", "notes_files", "stdout", "stderr"):
        if field in result:
            preview = _json_prefix(result[field], _TOOL_TEXT_BYTES)
            if preview != result[field]:
                result[field] = preview
                result["truncated"] = True
    status = "failed" if result.get("exit_code", 0) != 0 else "completed"
    return {**entry, "status": status, "result": result, "request": request}


def _run_agent(transport, instruction, workspace, ontology, decision_summary, contract_id, max_turns, inventory):
    # Existing receipts may omit links. Strict providers return explicit nulls.
    schema = SearchEDATurn.model_json_schema()
    definition = schema["$defs"]["SearchObservation"]
    for field in ("hypothesis_id", "finding"):
        definition["properties"][field].pop("default")
        definition["required"].append(field)
    schema = canonical_json(schema)
    known_properties = sorted(_known_ontology_properties(ontology))
    existing_ids = sorted(item.observation_id for item in ontology.observations)
    hypotheses = _json_prefix([
        {"observation_id": item.observation_id, "summary": item.summary[:400], "evidence": item.evidence[:240],
         "related_properties": [name[:64] for name in item.related_properties[:6]]}
        for item in ontology.observations if item.kind == "hypothesis" and len(item.observation_id) <= 200
    ], 4096)
    validate_output({"domain_hypotheses": hypotheses}, instruction)
    tools = []
    feedback = None
    transport_status = None
    transport_failures = 0
    limit_turns = getattr(transport, "eda_turns_left", None)
    attempt = 0
    while attempt < max_turns:
        attempt += 1
        remaining_turns = max_turns - attempt + 1
        if limit_turns is not None:
            # A rejected tool is not evidence. Request a repair before asking
            # for a final response, even when the soft exploration budget is low.
            minimum = 1 if any(_inspected_search(tool) for tool in tools) else 2
            remaining_turns = min(remaining_turns, max(minimum, limit_turns(remaining_turns)))
            if remaining_turns == 1:
                max_turns = attempt
        context = {
            "consultation_agreement": decision_summary,
            "execution_contract_id": contract_id,
            "available_tools": ["list_files", "read_file", "run_python"],
            "remaining_turns": remaining_turns,
            "known_ontology_properties": known_properties,
            "existing_observation_ids": existing_ids,
            "domain_hypotheses": hypotheses,
            "eligible_evidence_tool_ids": sorted(_eligible_evidence_tool_ids(tools)),
            "finish_soon": remaining_turns <= 2,
            "must_finish_now": remaining_turns <= 1,
            "tool_history": [{key: value for key, value in item.items() if key not in {"request", "result"}}
                             for item in tools],
            # Retain the last request for follow-up edits. Older code stays in the receipt.
            "recent_tool_results": [
                {key: value for key, value in tool.items() if key != "request"} for tool in tools[-4:-1]
            ] + tools[-1:],
            "feedback": feedback,
        }
        if not tools:
            context.update(inventory)
        if transport_status is not None:
            context["transport_status"] = transport_status
        validate_output({"feedback": feedback, "transport_status": transport_status}, instruction)
        request = RoleContext(
            messages=(("system", instruction), ("user", canonical_json(context))),
            role="ontology_search_eda", schema_name="SearchEDATurn", schema_json=schema,
            is_recovery=feedback is not None or transport_status is not None,
        )
        result = send_attempt(transport, request)
        if result.status != "completed":
            transport_status = result.status
            transport_failures += 1
            _LOG.warning("Search EDA transport failed (%s).", transport_status)
            delay = transport_retry_delay(transport_status, transport_failures)
            if delay is None or attempt == max_turns:
                raise TransportFailure("Search EDA", transport_status)
            if delay:
                getattr(transport, "wait_before_retry", sleep)(delay)
            continue
        transport_status = None
        transport_failures = 0
        feedback = None
        studio_final = limit_turns is not None and attempt == max_turns
        invalid_response = False
        try:
            if len(result.output.encode("utf-8")) > 256 * 1024:
                feedback = "Response exceeds the 256 KiB limit. Shorten the response."
                continue
            turn = SearchEDATurn.model_validate(_llm_json.loads(result.output))
            validate_output(turn.model_dump(mode="json"), instruction)
            if turn.action == "finish":
                if not any(_inspected_search(item) for item in tools):
                    feedback = "Inspect search_data.csv or analyze Search data with run_python before finishing."
                    continue
                return _merge(ontology, turn.observations, tools), tools, turn.observations, attempt
        except _MergeRejected as error:
            feedback = _MERGE_FEEDBACK[error.reason]
            invalid_response = True
            continue
        except _llm_json.InvalidResponseJSON:
            feedback = "Return one valid JSON object matching SearchEDATurn."
            invalid_response = True
            continue
        except ValidationError as error:
            errors = error.errors(include_context=False, include_input=False, include_url=False)
            if any(item["type"] in {"string_too_long", "too_long"} for item in errors):
                feedback = "A field exceeds its schema size limit. Shorten text or use fewer list items."
            else:
                feedback = _SCHEMA_FEEDBACK
            invalid_response = True
            continue
        except InjectionBlocked:
            feedback = "Response rejected by the Search safety checks. Use only Search workspace data and paths."
            continue
        except ValueError:
            feedback = _SCHEMA_FEEDBACK
            continue

        entry = {"tool_id": f"tool-{attempt:02}", "action": turn.action}
        try:
            tool_result = _run_tool(workspace, turn)
            validate_output(tool_result, instruction)
        except InjectionBlocked:
            tools.append({**entry, "status": "rejected", "reason": "Tool output rejected by the Search safety checks."})
        except (OSError, ValueError, MemoryError, LookupError, ArithmeticError, TypeError) as error:
            tools.append({**entry, "status": "rejected", "reason": _tool_repair(turn.action, error)})
            if studio_final and isinstance(error, (MemoryError, TimeoutError, SummaryTooLarge)):
                tools[-1]["recoverable"] = True
        else:
            tools.append(_record_tool(entry, turn, tool_result))
            if (studio_final and tool_result.get("exit_code") in {1, 124}
                    and tool_result.get("reason_code") != "PermissionError"):
                tools[-1]["recoverable"] = True
        if tools[-1]["status"] != "completed":
            feedback = tools[-1].get("reason") or (
                "The last tool failed. Correct its code using the diagnostic in recent_tool_results. "
                "If it fails again, try a simpler calculation. Do not cite failed tools."
            )
    if limit_turns is not None and any(_inspected_search(t) for t in tools):
        # Only a real inspection allows Studio to discard an invalid final draft.
        # A transport failure, safety rejection or unapproved path is not a draft.
        if invalid_response or (tools[-1]["tool_id"] == f"tool-{max_turns:02}" and
                                (tools[-1]["status"] == "completed" or tools[-1].get("recoverable"))):
            return ontology, tools, None, max_turns
    raise ValueError("Search EDA exhausted its turns without an accepted finish action.")


def explore_search(
    transport: APITransport, *, design_package, execution_contract, development_path,
    output_dir, prompts_dir: Path, max_turns: int | None = None,
) -> dict:
    """Publish an observation-only overlay without modifying the package or split contract."""
    if max_turns is None:
        max_turns = _RECEIPT_TOOL_LIMIT
    if type(max_turns) is not int or not 2 <= max_turns <= _RECEIPT_TOOL_LIMIT:
        raise ValueError(f"Search EDA requires 2 to {_RECEIPT_TOOL_LIMIT} turns.")
    if isinstance(design_package, ValidatedDesignPackage):
        design_package = design_package.model_dump(mode="json")
    if isinstance(execution_contract, ExecutionContract):
        execution_contract = execution_contract.model_dump(mode="json")
    package = ValidatedDesignPackage.model_validate(design_package)
    contract = ExecutionContract.model_validate(execution_contract)
    if build_execution_contract(package, contract.model_dump(mode="json")) != contract:
        raise ValueError("ExecutionContract differs from the validated design package.")
    if not (contract.confirmation_folds or contract.confirmation_fraction is not None):
        raise ValueError("Search EDA requires a locked Confirmation partition.")
    source = Path(development_path).read_bytes()
    source_sha256 = hashlib.sha256(source).hexdigest()
    if source_sha256 in (contract.holdout_sha256, contract.holdout_identity_sha256):
        raise ValueError("Sealed input cannot enter the Search workspace.")
    instruction = ontology_search_eda_instruction(prompts_dir)
    output = Path(output_dir).resolve()
    destination = output / _DIRECTORY
    ontology = ServiceOntology.model_validate(package.ontology)
    decision_summary = project_decision_summary(package)
    validate_output({"consultation_agreement": decision_summary, "execution_contract_id": contract.contract_id},
                    instruction)
    journal = DesignJournal(output)
    with journal.exclusive():
        if destination.exists() or destination.is_symlink() or journal.state_path.exists() or journal.journal_path.exists():
            raise ValueError("Search EDA requires a run directory without prior EDA or model design.")
        with TemporaryDirectory(dir=output, prefix=".search-eda-", ignore_cleanup_errors=True) as temporary:
            staging = Path(temporary) / _DIRECTORY
            workspace = SearchWorkspace(staging / "search_workspace", source, package, contract,
                                        aggregate_only=transport.live)
            with (workspace.workspace_dir / "search_data.csv").open(encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream)
                columns = next(reader, [])
                search_rows = sum(1 for row in reader if row)
            if search_rows <= 0:
                raise ValueError("The locked Search workspace contains no usable rows.")
            inventory = {"workspace_files": workspace.list_files()["files"], "search_rows": search_rows,
                         "search_columns": _json_prefix(columns, _FILE_READ_BYTES), "column_count": len(columns)}
            validate_output(inventory, instruction)
            merged, tools, observations, attempts = _run_agent(
                transport, instruction, workspace, ontology, decision_summary, contract.contract_id, max_turns, inventory,
            )
            completion = {}
            if observations is None:
                completion["completion_reason"] = "studio_inspection_only"
                if tail := _inspection_tail(tools, attempts):
                    completion["discarded_attempt"] = tail
                observations = []
            workspace.write_ontology(merged)
            atomic_json(staging / _ONTOLOGY, merged.model_dump(mode="json"))
            receipt = {
                "schema_version": _SCHEMA_VERSION, "status": "completed", **completion,
                "binding": _binding(package, contract, source_sha256),
                "prompt_sha256": hashlib.sha256(instruction.encode("utf-8")).hexdigest(),
                "ontology_sha256": merged.digest(), "search_rows": search_rows,
                "confirmation_rows_exposed": 0, "holdout_rows_exposed": 0,
                "attempts": attempts, "tools": tools, "tools_sha256": canonical_sha256(tools),
                "observations": [item.model_dump(mode="json") for item in observations],
            }
            encoded = canonical_json(receipt).encode("utf-8") + b"\n"
            if len(encoded) > _MAX_RECEIPT_BYTES:
                raise ValueError("Search EDA receipt exceeds its byte limit.")
            write_atomic_bytes(staging / _RECEIPT, encoded)
            publish_staged_directory(staging, destination)
    return {"status": "completed", **completion, "attempts": attempts, "search_rows": search_rows,
            "observations_added": len(observations), "confirmation_rows_exposed": 0, "holdout_rows_exposed": 0,
            "receipt": str(destination / _RECEIPT), "ontology": str(destination / _ONTOLOGY),
            "workspace": str(destination / "search_workspace")}


def load_search_eda(output_dir, package, contract, development_sha256, *, search_eda_dir=None, prompts_dir=None):
    """Load only a verified observation delta for this run's exact locked inputs."""
    directory = Path(search_eda_dir) if search_eda_dir is not None else Path(output_dir) / _DIRECTORY
    if search_eda_dir is None and not (directory.exists() or directory.is_symlink()):
        return None
    try:
        require_plain(directory)
        receipt = _llm_json.loads(read_artifact_bytes(directory / _RECEIPT, limit=_MAX_RECEIPT_BYTES))
        instruction = ontology_search_eda_instruction(prompts_dir if prompts_dir is not None else project_root() / "prompts")
        if receipt.get("prompt_sha256") != hashlib.sha256(instruction.encode("utf-8")).hexdigest():
            raise ValueError("Search EDA instructions differ from the current release.")
        if (receipt.get("schema_version") not in (_SCHEMA_VERSION, _PRIOR_SCHEMA) or receipt.get("status") != "completed"
                or receipt.get("binding") != _binding(package, contract, development_sha256)
                or receipt.get("confirmation_rows_exposed") != 0 or receipt.get("holdout_rows_exposed") != 0):
            raise ValueError("Invalid or mismatched Search EDA binding.")
        drafts = [SearchObservation.model_validate(item) for item in receipt["observations"]]
        tools = receipt["tools"]
        if canonical_sha256(tools) != receipt.get("tools_sha256") or not any(_inspected_search(tool) for tool in tools):
            raise ValueError("No audited Search inspection in the EDA evidence.")
        if receipt.get("completion_reason") == "studio_inspection_only" and (
                drafts or receipt.get("discarded_attempt") != _inspection_tail(tools, receipt["attempts"])):
            raise ValueError("Invalid inspection-only Search EDA receipt.")
        merged = _merge(ServiceOntology.model_validate(package.ontology), drafts, tools,
                        legacy=receipt["schema_version"] == _PRIOR_SCHEMA)
        document = read_artifact_bytes(directory / _ONTOLOGY)
        if merged != ServiceOntology.model_validate(_llm_json.loads(document)) or merged.digest() != receipt["ontology_sha256"]:
            raise ValueError("Invalid Search EDA ontology digest.")
        return merged
    except (ArtifactIntegrityError, OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError("Search EDA artifacts do not match the locked run inputs or are invalid.") from error
