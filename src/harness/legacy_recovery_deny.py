"""Fail-closed bridge for ledger-only legacy entry points.

Legacy acquisition and scoring APIs predate the registry recovery marker and
may receive just one ledger. Any recovery-specific schema object on that
existing ledger disqualifies the legacy path. Only the separate native v2
evaluator with its verified epoch checkpoint permit may use marked stores.

This is not a security boundary against a privileged process editing SQLite
or bypassing the application. No stores are created or migrated here.
"""
from .source_intake_reservation import SourceIntakeLedger
from .evaluator_reservation import CustodyLedger


def require_legacy_unmarked_ledgers(*ledgers):
    for ledger in ledgers:
        if type(ledger) not in (SourceIntakeLedger, CustodyLedger):
            raise ValueError("Require existing typed legacy custody ledgers.")
        with ledger._transaction(False) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name GLOB 'recovery_*' LIMIT 1").fetchone():
                raise ValueError("Recovery-marked ledger requires native checkpoint admission.")
