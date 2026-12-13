"""Compose already admitted bundles as one portable, statically checked candidate."""

import ast
from textwrap import indent

from harness.contracts.common import canonical_sha256

from ..components import CandidateEnsemble
from .assembler import _boundary
from .bundle import CandidateBundle
from .contracts import CandidateDesignTurn


def _factory(member, index, contract):
    # Each member has its own imports, helpers and local state. Strip exactly
    # the common host wrapper; assemble_candidate adds it once to the result.
    custom = member.implementation_kind == "custom"
    boundary = _boundary(contract, custom=custom)
    if not member.source_code.endswith(boundary):
        raise ValueError("Candidate member has a different execution boundary.")
    tree = ast.parse(member.source_code.removesuffix(boundary))
    if any(isinstance(node, ast.Global) for node in ast.walk(tree)):
        raise ValueError("Candidate factories cannot share writable global names.")
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and node.module == "__future__"
    )]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("_candidate_fit", "_candidate_predict"):
            node.name = node.name.removeprefix("_candidate_")
            if node.name == "fit" and not custom and contract.auxiliary_target_cols:
                # The shared outer fit is custom. Standard feature hooks must
                # retain their original projection even alongside custom fits.
                node.body.insert(0, ast.parse(
                    f"train_df = train_df.drop(columns={contract.auxiliary_target_cols!r}, errors='ignore')"
                ).body[0])
    body = indent(ast.unparse(tree), "    ")
    return f"def _member_{index}():\n{body}\n    return fit, predict\n"


def composite_turn(members, contract, *, calibration="none", weighting="equal", action="submit_candidate"):
    """Build a regular candidate turn without executing source or using Search predictions.

    The controller resolves the members from its own qualified Search entries.
    The assembled result undergoes the same host import checks and judge as any
    other custom submission, without loading member files in the worker.
    """
    if action not in ("submit_candidate", "screen_candidate"):
        raise ValueError("Composite proposals must be candidate submissions.")
    members = list(members)
    if contract.cohort_on_col and (calibration != "none" or weighting != "equal"):
        raise ValueError("An additional cohort clock permits only fixed weights without calibration.")
    CandidateEnsemble(contract.task, members, calibration=calibration, weighting=weighting)
    digest = canonical_sha256(contract.model_dump(mode="json"))
    factories, libraries, sources = [], {"numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl"}, set()
    for index, saved in enumerate(members):
        member = CandidateBundle.model_validate(saved.model_dump(mode="json"))
        if (member.execution_contract_id != contract.contract_id
                or member.design.get("contract_sha256") != digest
                or member.bundle_id != "candidate-" + canonical_sha256(
                    member.model_dump(mode="json", exclude={"bundle_id"}))[:24]):
            raise ValueError("Candidate member identity or contract mismatch.")
        if member.source_sha256 in sources or "CandidateEnsemble" in member.component_ids:
            raise ValueError("Duplicate or nested candidate members are not supported.")
        sources.add(member.source_sha256)
        factories.append(_factory(member, index, contract))
        libraries.update(member.required_libraries)

    names = ", ".join(f"_member_{index}" for index in range(len(members)))
    source = "from __future__ import annotations\nfrom mlkit import CandidateEnsemble\n\n"
    source += "\n".join(factories)
    source += f'''
def _ensemble():
    return CandidateEnsemble({contract.task!r}, [{names}], calibration={calibration!r}, weighting={weighting!r})

def fit(train_df, target_col, context):
    return _ensemble().fit(train_df, target_col, context)

def predict(eval_df, model_state, context):
    return _ensemble().predict(eval_df, model_state, context)
'''
    family = "oof_calibrated" if len(members) == 1 else (
        "oof_blend" if calibration == "none" else "oof_calibrated_blend")
    return CandidateDesignTurn(
        action=action, execution_contract_id=contract.contract_id, family_id=family,
        source_code=source, required_libraries=sorted(libraries),
        hypothesis=f"{weighting} weights, {calibration} calibration for " + ", ".join(
            member.bundle_id for member in members),
        target_weakness="Complementary prediction errors and systematic bias",
        expected_gain_note="Compare against the single model on identical outer folds.",
    )
