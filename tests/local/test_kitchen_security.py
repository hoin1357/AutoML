import json

import pytest

from harness.model_lab import kitchen
from harness.model_lab.orchestration import DesignBudget
from harness.model_lab.orchestration.context import safe_error, safe_error_fields
from test_design_controller import inputs, run, turn


pytestmark = pytest.mark.local_contract

ENTRYPOINTS = """
def fit(train_df, target_col, context):
    return {}

def predict(eval_df, state, context):
    return []
"""


def test_kitchen_accepts_ordinary_local_names():
    kitchen.validate_candidate("""
def fit(train_df, target_col, context):
    requests = train_df.columns
    group, _ = requests
    return query(group)

def query(group):
    return {"group": group}

def predict(eval_df, state, context):
    return eval_df[state["group"]]
""")


@pytest.mark.parametrize(("statement", "fields"), [
    ("import os", {"reason_code": "disallowed_import", "blocked_module": "os"}),
    ("import requests", {"reason_code": "disallowed_import", "blocked_module": "requests"}),
    ("from numpy import ctypeslib as renamed", {"reason_code": "disallowed_import",
                                                "blocked_module": "numpy", "blocked_symbol": "ctypeslib"}),
    ("from . import local", {"reason_code": "disallowed_import"}),
    ("from pandas import *", {"reason_code": "disallowed_import", "blocked_module": "pandas"}),
    ("value = open", {"reason_code": "unsafe_name", "blocked_symbol": "open"}),
    ("value = memoryview", {"reason_code": "unsafe_name", "blocked_symbol": "memoryview"}),
    ("value = object.__dict__", {"reason_code": "unsafe_attribute_access", "blocked_attribute": "__dict__"}),
    ("value = frame.query", {"reason_code": "unsafe_attribute_access", "blocked_attribute": "query"}),
    ("def __forbidden__(): pass", {"reason_code": "unsafe_definition", "blocked_symbol": "__forbidden__"}),
])
def test_kitchen_static_denial_has_structured_feedback(statement, fields):
    with pytest.raises(kitchen.KitchenSecurityError) as caught:
        kitchen.validate_candidate("\n" + statement + "  # omitted comment\n" + ENTRYPOINTS,
                                   extra_allowed_modules=("approved_library",))

    diagnostics = {"error_type": "KitchenSecurityError", "line": 2, **fields}
    if fields["reason_code"] == "disallowed_import":
        diagnostics["allowed_modules"] = sorted(kitchen._ALLOWED_MODULES | {"approved_library"})
    assert safe_error(caught.value) == "security_policy_denied"
    assert safe_error_fields(caught.value) == diagnostics


@pytest.mark.parametrize(("source", "fields"), [
    ("import " + "a" * 65, {"reason_code": "disallowed_import", "line": 1}),
    ("import caf\u00e9", {"reason_code": "disallowed_import", "line": 1}),
    ("value = open('C:/private/row_secret')\n    invalid ", {"reason_code": "invalid_python_syntax", "line": 2}),
    ("\ud800", {"reason_code": "invalid_source"}),
    ("value = 0", {"reason_code": "missing_entrypoints"}),
])
def test_kitchen_feedback_omits_raw_or_unbounded_fields(source, fields):
    with pytest.raises(kitchen.KitchenSecurityError) as caught:
        kitchen.validate_candidate(source)

    diagnostics = {"error_type": "KitchenSecurityError", **fields}
    if fields["reason_code"] == "disallowed_import":
        diagnostics["allowed_modules"] = sorted(kitchen._ALLOWED_MODULES)
    assert safe_error_fields(caught.value) == diagnostics
    assert "row_secret" not in str(caught.value)


def test_kitchen_feedback_never_copies_invalid_host_approval():
    with pytest.raises(kitchen.KitchenSecurityError) as caught:
        kitchen.validate_candidate(ENTRYPOINTS, extra_allowed_modules=("C:/private/row_secret",))

    assert safe_error_fields(caught.value) == {
        "error_type": "KitchenSecurityError", "reason_code": "invalid_extra_allowed_modules",
        "allowed_modules": sorted(kitchen._ALLOWED_MODULES),
    }
    assert "row_secret" not in str(caught.value)


def test_candidate_security_diagnostics_reach_next_turn(inputs):
    contract = inputs[1]
    source = "\nfrom numpy import ctypeslib  # source_comment\n" + ENTRYPOINTS
    request = turn(contract, implementation_kind="custom", custom={"reason": "test", "source_code": source})
    result, transport, evaluator = run(inputs, [request, turn(contract, "stop_and_promote")],
                                       budget=DesignBudget(max_turns=2))

    feedback = transport.contexts[-1]["feedback"][-1]
    assert feedback == {
        "action": "submit_candidate", "status": "rejected", "code": "security_policy_denied",
        "error_type": "KitchenSecurityError", "reason_code": "disallowed_import", "line": 2,
        "blocked_module": "numpy", "blocked_symbol": "ctypeslib", "allowed_modules": sorted(kitchen._ALLOWED_MODULES),
    }
    assert "source_comment" not in json.dumps(transport.contexts[-1])
    assert not evaluator.calls and result["failed_attempts"] == 1
