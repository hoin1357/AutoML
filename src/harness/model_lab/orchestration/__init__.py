"""Autonomous iterative model design, isolated from the production orchestrator."""

from .context import build_model_design_context
from .controller import IterativeDesignController
from .journal import DesignJournal
from .policy import DesignBudget, preserves_secondary_gates, search_gate_results, select_final_candidate
from .workspace import SearchWorkspace

__all__ = ["DesignBudget", "DesignJournal", "IterativeDesignController", "build_model_design_context",
           "preserves_secondary_gates", "search_gate_results", "select_final_candidate", "SearchWorkspace"]
