"""Synthetic approval contract tests; this module is intentionally not routed."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from harness._artifact_io import read_json, sha256
from harness import studio_observed_approval as admission
from harness.observed_association import AggregateObserved


PROJECT = "ab" * 16
PRINCIPAL = "12" * 32
BUILD = "23" * 32
VIEW = b"seen,reading\n" + b"2021-01-04,2\n" * 5


class LocalIssuer:
    """Test double for a future independently verified durable issuer, never production."""
    def __init__(self):
        self.allowed = True
        self.claim = "34" * 32
        self.anchor = {"project_id": PROJECT, "build_sha256": BUILD, "view_sha256": sha256(VIEW)}

    def verify_description_view(self, **anchor):
        if self.allowed and anchor == self.anchor:
            return admission.DescriptionSourceProof(scope="description_only", claim_sha256=self.claim, **anchor)
        return None


def _selection(**overrides):
    plan = AggregateObserved.model_validate({"action": "aggregate", "clock": "seen", "measure": "reading",
        "start": "2021-01-01", "end": "2021-02-01", "basis": "date", "group_by": "month",
        "statistic": "mean", **overrides})
    return admission.ObservedRoleSelection(request_sha256="45" * 32, response_sha256="56" * 32, plan=plan)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    root = tmp_path.resolve() / PROJECT
    root.mkdir(mode=0o700)
    monkeypatch.setattr(admission.studio_lifecycle, "resume_contract", lambda: BUILD)
    permission = LocalIssuer()
    return admission.ObservedApproval(root, principal_sha256=PRINCIPAL, permission=permission), permission


def _issue(host, turn=1, selection=None):
    return host.issue(turn=turn, selection=selection or _selection(), view=VIEW)


def _decide(host, offer, choice="accept", **overrides):
    return host.decide(**({"turn": offer.turn, "offer_sha256": offer.offer_sha256,
                            "token": offer.token, "choice": choice} | overrides))


def _execute(host, offer, **overrides):
    return host.execute(**({"turn": offer.turn, "offer_sha256": offer.offer_sha256, "plan": offer.plan,
                            "view": VIEW, "check_limits": lambda: None} | overrides))


def test_approval_binding_survives_fresh_object_and_consumes_once(setup):
    host, permission = setup
    offer = _issue(host)
    with pytest.raises(PermissionError, match="approval_stale"):
        _execute(host, offer)
    other = admission.ObservedApproval(host.project, principal_sha256=PRINCIPAL, permission=permission)
    _decide(other, offer)
    with pytest.raises(PermissionError, match="approval_stale"):
        _decide(host, offer)
    result = _execute(host, offer)
    assert result["descriptive_only"] and not result["official_evaluation"] and not result["prediction"]
    assert result["buckets"] == [{"bucket": 1, "n": 5, "value": 2.0}]
    assert read_json(host.path)["status"] == "consumed"
    assert offer.token not in host.path.read_text(encoding="utf-8")
    with pytest.raises(PermissionError, match="approval_stale"):
        _execute(other, offer)
    with pytest.raises(PermissionError, match="approval_stale"):
        _issue(other, 2)


def test_missing_unverified_or_lost_source_authority_never_grants(setup):
    host, permission = setup
    no_authority = admission.ObservedApproval(host.project, principal_sha256=PRINCIPAL, permission=None)
    with pytest.raises(PermissionError, match="source_claim_unverified"):
        _issue(no_authority)
    with pytest.raises(PermissionError, match="source_claim_unverified"):
        host.issue(turn=1, selection=_selection(), view=VIEW + b"2021-01-04,1\n")
    assert not host.path.exists()
    offer = _issue(host)
    permission.allowed = False
    with pytest.raises(PermissionError, match="source_claim_unverified"):
        _decide(host, offer)
    permission.allowed = True
    _decide(host, offer)
    permission.claim = "ff" * 32
    with pytest.raises(PermissionError, match="source_claim_unverified"):
        _execute(host, offer)
    assert read_json(host.path)["status"] == "approved"


def test_rejects_wrong_scope_build_principal_token_turn_and_supersession(setup, monkeypatch):
    host, permission = setup
    with pytest.raises(ValueError, match="role_selection_required"):
        host.issue(turn=1, selection=_selection().model_dump(), view=VIEW)
    offer = _issue(host)
    for change in ({"turn":True}, {"turn":2}, {"offer_sha256":"aa" * 32}, {"token":"aa" * 32},
                   {"choice":"approve"}, {"choice":["accept"]}):
        with pytest.raises(PermissionError):
            _decide(host, offer, **change)
    stranger = admission.ObservedApproval(host.project, principal_sha256="aa" * 32, permission=permission)
    with pytest.raises(PermissionError, match="context_mismatch"):
        _decide(stranger, offer)
    with monkeypatch.context() as ctx:
        ctx.setattr(admission.studio_lifecycle, "resume_contract", lambda: "aa" * 32)
        with pytest.raises(PermissionError, match="context_mismatch"):
            _decide(host, offer)
    second = _issue(host, 2, _selection(statistic="count"))
    with pytest.raises(PermissionError, match="approval_stale"):
        _issue(host, 2)
    with pytest.raises(PermissionError, match="approval_stale"):
        _decide(host, offer)
    _decide(host, second)
    for altered in (_selection().plan, _selection(group_by="iso_weekday",statistic="count").plan,
                    _selection(end="2021-03-01",statistic="count").plan):
        with pytest.raises(PermissionError, match="scope_mismatch"):
            _execute(host, second, plan=altered)
    with pytest.raises(PermissionError, match="scope_mismatch"):
        _execute(host, second, view=VIEW.replace(b",2", b",3"))
    assert _execute(host, second)["buckets"][0]["value"] == 5


def test_decline_expiration_and_corruption_are_not_consent(setup, monkeypatch):
    host, _ = setup
    monkeypatch.setattr(admission, "time", lambda: 100)
    offer = _issue(host)
    _decide(host, offer, "decline")
    assert read_json(host.path)["status"] == "declined"
    with pytest.raises(PermissionError, match="approval_stale"):
        _execute(host, offer)
    later = _issue(host, 2)
    monkeypatch.setattr(admission, "time", lambda: later.expires_at)
    with pytest.raises(PermissionError, match="approval_stale"):
        _decide(host, later)
    damaged = b'{"schema_version":"studio-observed-approval.v1"}'
    host.path.write_bytes(damaged)
    with pytest.raises(ValueError):
        _issue(host, 3)
    assert host.path.read_bytes() == damaged


def test_concurrent_consumption_only_one_computation(setup, monkeypatch):
    host, permission = setup
    offer = _issue(host)
    _decide(host, offer)
    contexts = [admission.ObservedApproval(host.project, principal_sha256=PRINCIPAL, permission=permission)
                for _ in range(8)]
    calls = []
    ordinary_tool = admission.aggregate_observed

    def counted(*a, **kw):
        calls.append(True)
        return ordinary_tool(*a, **kw)

    def attempt(context):
        try:
            return _execute(context, offer)
        except PermissionError:
            return None

    monkeypatch.setattr(admission, "aggregate_observed", counted)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(attempt, contexts))
    assert len([r for r in results if r is not None]) == 1 and calls == [True]


def test_error_after_consumption_cannot_reopen_approved_work(setup, monkeypatch):
    host, _ = setup
    offer = _issue(host)
    _decide(host, offer)

    def fail(*_a, **_kw):
        assert read_json(host.path)["status"] == "consumed"
        raise RuntimeError("synthetic tool stop after consumption")

    monkeypatch.setattr(admission, "aggregate_observed", fail)
    with pytest.raises(RuntimeError, match="synthetic tool stop"):
        _execute(host, offer)
    with pytest.raises(PermissionError, match="approval_stale"):
        _execute(host, offer)


def test_mismatched_or_user_shaped_source_proofs_are_not_authority(setup, monkeypatch):
    host, permission = setup
    source = permission.verify_description_view(**permission.anchor)
    with monkeypatch.context() as ctx:
        ctx.setattr(permission, "verify_description_view", lambda **_: source.model_dump())
        with pytest.raises(PermissionError, match="source_claim_unverified"):
            _issue(host)
    for field, value in (("scope", "predictive"), ("project_id", "aa" * 16),
                         ("build_sha256", "aa" * 32), ("view_sha256", "aa" * 32)):
        with monkeypatch.context() as ctx:
            ctx.setattr(permission, "verify_description_view", lambda **_: source.model_copy(update={field: value}))
            with pytest.raises(PermissionError, match="source_claim_unverified"):
                _issue(host)
    assert not host.path.exists()
