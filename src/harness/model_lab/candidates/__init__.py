"""Public candidate design, assembly and portable bundle API."""

from .contracts import CandidateDesignTurn, CustomSubmission, DesignAction, PatchSubmission, PipelineSpec, SlotPatch, WorkspaceAction

__all__ = [
    "CandidateBundle", "CandidateDesignTurn", "CustomSubmission", "DesignAction", "PatchSubmission",
    "PipelineSpec", "SlotPatch", "WorkspaceAction", "assemble_candidate", "load_bundle", "save_bundle",
    "validate_entrypoints", "validate_library_request", "validate_pipeline_spec", "validate_slot_signature",
]


def __getattr__(name):
    # Broker DTO imports must not require optional ML libraries. Load executable
    # host APIs only when requested; candidate source imports components instead.
    from importlib import import_module

    modules = {
        "assemble_candidate": "assembler",
        "CandidateBundle": "bundle", "load_bundle": "bundle", "save_bundle": "bundle",
        "validate_entrypoints": "validation", "validate_library_request": "validation",
        "validate_pipeline_spec": "validation", "validate_slot_signature": "validation",
    }
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(f".{modules[name]}", __name__), name)
    globals()[name] = value
    return value
