"""In-memory synthetic role doubles only. No provider, file, source or claim."""
import copy
from dataclasses import replace
import pickle
from threading import Event, Thread
from unittest.mock import patch
import unittest

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.broker import bundle_fixture_planning_transport as transport
from harness.model_lab.declarative_bundle_bridge import verify_bundle_outer_binding
from test_declarative_bundle_bridge import fixture_docs, first


def arrange():
    descriptor, join, outer = fixture_docs()
    args = first(descriptor, join)
    del args["join_wire"]  # create fresh exchanges; never adopt precomputed role wires
    return args, join, outer


class RoleDriver:
    def __init__(self, join, outer):
        self.proposals = {"BundleAdmissionProposal": join, "CombinedSourceAdmissionProposal": outer}
        self.requests = []
        self.timeouts = []

    def __call__(self, req_json, *, timeout, max_response_bytes, cancelled):
        assert not cancelled() and timeout > 0 and max_response_bytes > 0
        req = _llm_json.loads(req_json)
        self.requests.append(req)
        self.timeouts.append(timeout)
        proposal = self.proposals[req["schema_name"]]
        return json_bytes(dict(request_id=req["request_id"], request_sha256=req["request_sha256"],
                               raw_response=json_bytes(proposal).decode()))


class BundleFixturePlanningTests(unittest.TestCase):
    def test_distinct_role_exchanges_derive_new_outer_dictionary_and_replay_exact_wires(self):
        args, join, outer = arrange()
        # Authored reply drives the second planner, not an app-selected alias or fraction.
        join["plan"]["joins"][0]["outputs"][0]["alias"] = "role_selected"
        outer["plan"]["seed"] = 131
        session = transport.BundleFixturePlanningSession(**args)
        session.bind_fixture_host_once()
        driver = RoleDriver(join, outer)
        lock = session.run(driver)
        r1, r2 = driver.requests
        self.assertEqual([(r["role"],r["schema_name"]) for r in driver.requests],
            [("bundle_join_planner","BundleAdmissionProposal"), ("split_designer","CombinedSourceAdmissionProposal")])
        self.assertNotEqual(r1["request_id"],r2["request_id"])
        self.assertEqual(r1["bundle_planning_authority_sha256"], args["expected_planning_sha256"])
        self.assertEqual(r2["combined_planning_authority_sha256"], lock.request.planning_sha256)
        self.assertNotEqual(r1["bundle_planning_authority_sha256"], r2["combined_planning_authority_sha256"])
        self.assertNotIn("role_selected",r1["agent_message"])
        self.assertIn("role_selected",r2["agent_message"])
        for r in driver.requests:
            self.assertNotIn(args["source"].locator, json_bytes(r).decode())
            self.assertNotIn("fixture.zip",r["agent_message"])
            self.assertNotIn(args["expected_planning_sha256"],r["agent_message"])
            self.assertEqual(sha256(json_bytes({k:v for k,v in r.items() if k!="request_sha256"})), r["request_sha256"])
        self.assertEqual(lock.outer_plan.seed,131)
        self.assertEqual(verify_bundle_outer_binding(lock,expected_binding_sha256=lock.binding_sha256,
                                                    source=args["source"]),lock)
        self.assertEqual(session.calls_consumed,session.planning_calls_consumed)
        self.assertEqual(session.calls_consumed,2)
        for w in (lock.join_wire, lock.outer_wire):
            diag = _llm_json.loads(w.diagnostic_json)
            self.assertFalse(diag["provider_verified"] or diag["official_action_authorized"] or diag["source_access_authorized"])
            self.assertIsNone(diag["input_tokens"]); self.assertIsNone(diag["cost"])
        self.assertEqual(session.require_verified_binding(lock.binding_sha256),lock)
        with self.assertRaisesRegex(transport.BundleFixturePlanningError, "binding_mismatch"):
            session.charge_worker_call("f"*64)
        self.assertEqual(session.calls_consumed,2)
        self.assertGreater(session.charge_worker_call(lock.binding_sha256),0)
        self.assertEqual((session.planning_calls_consumed, session.calls_consumed,session.remaining_calls),(2,3,5))
        with self.assertRaisesRegex(transport.BundleFixturePlanningError, "worker_call_spent"):
            session.charge_worker_call(lock.binding_sha256)
        with self.assertRaisesRegex(transport.BundleFixturePlanningError, "session_spent"):
            session.run(driver)
        with self.assertRaisesRegex(transport.BundleFixturePlanningError, "host_spent"):
            session.bind_fixture_host_once()

    def test_cross_role_replay_and_role_supplied_authority_never_validate(self):
        for mutation in ("replay","wrong_hash","wrong_id","extra","oversize","raw","duplicate_key","non_json"):
            with self.subTest(mutation=mutation):
                args, j, o = arrange()
                s = transport.BundleFixturePlanningSession(**args)
                driver = RoleDriver(j, o); seen = []
                def corrupt(req_json,**settings):
                    normal = driver(req_json,**settings)
                    seen.append(normal)
                    if len(seen) == 1:
                        return normal
                    item = _llm_json.loads(normal)
                    if mutation=="replay": return seen[0]
                    if mutation=="wrong_hash": item["request_sha256"] = "a"*64
                    if mutation=="wrong_id": item["request_id"] = "0"*32
                    if mutation=="extra": item["provider_verified"] = True
                    if mutation=="oversize": item["raw_response"] = "x"*(65536+1)
                    if mutation=="raw": return json_bytes(o)
                    if mutation=="duplicate_key": return normal[:-1]+b',"request_id":""}'
                    if mutation=="non_json": return b"PRIVATE_SENTINEL"
                    return json_bytes(item)
                with self.assertRaisesRegex(transport.BundleFixturePlanningError, "^bundle_fixture_invalid_response$"):
                    s.run(corrupt)
                self.assertEqual(s.calls_consumed,2)
                with self.assertRaisesRegex(transport.BundleFixturePlanningError,"binding_mismatch"):
                    s.require_verified_binding("f"*64)

    def test_held_or_invalid_plan_never_silently_replaced(self):
        for which in ("join","outer","mismatch","directive","leak"):
            with self.subTest(which=which):
                args,j,o = arrange(); s=transport.BundleFixturePlanningSession(**args)
                defer=dict(action="defer",plan=None,reason="No documented basis.")
                if which=="join": j=defer
                if which=="outer": o=defer
                if which=="mismatch": o["plan"]["target_col"]="alt"
                if which=="directive": j["plan"]["joins"][0]["unmatched"]="drop"
                if which=="leak": j["reason"]="Read file:///PRIVATE_SENTINEL"
                with self.assertRaises(transport.BundleFixturePlanningError) as exc:
                    s.run(RoleDriver(j,o))
                self.assertEqual(exc.exception.code,"bundle_fixture_deferred" if which in {"join","outer"}
                                 else "bundle_fixture_plan_rejected")
                self.assertEqual(s.calls_consumed,1 if which in {"join","directive","leak"} else 2)
                self.assertIsNone(exc.exception.__context__)

    def test_identity_preflight_rejects_live_source_or_changed_goal_pin_before_any_role(self):
        args,_,_ = arrange()
        for variant in ({"source":replace(args["source"],family="published:source")},
                        {"source":replace(args["source"],locator="https://example.com/fixture.zip")},
                        {"expected_planning_sha256":"a"*64},{"accepted_goal":"Changed."},
                        {"research_mode":"guided"}):
            with self.assertRaises(transport.BundleFixturePlanningError):
                transport.BundleFixturePlanningSession(**(args|variant))
        args["descriptor"].lookups[0].static_evidence_description="Changed by caller."
        with self.assertRaises(transport.BundleFixturePlanningError):
            transport.BundleFixturePlanningSession(**args)

    def test_descriptor_is_snapshotted_and_single_deadline_stays_live_through_handoff(self):
        args,j,o = arrange(); clock = [100.]
        with patch.object(transport,"monotonic",side_effect=lambda:clock[0]):
            s=transport.BundleFixturePlanningSession(**args); deadline=s.deadline_monotonic
            args["descriptor"].lookups.clear()
            driver=RoleDriver(j,o)
            def delayed(req,**kw):
                raw = driver(req,**kw)
                clock[0] += 50
                return raw
            binding=s.run(delayed)
            self.assertEqual(driver.timeouts,[600.,550.])
            self.assertEqual(s.remaining_seconds,500.)
            self.assertEqual(s.charge_worker_call(binding.binding_sha256),500.)
            self.assertEqual(s.deadline_monotonic,deadline)
            clock[0]=deadline
            with self.assertRaisesRegex(transport.BundleFixturePlanningError,"deadline"):
                s.require_verified_binding(binding.binding_sha256)

    def test_cancellation_before_between_and_while_dispatch_is_terminal(self):
        for where in ("before","between","during"):
            with self.subTest(where=where):
                args,j,o=arrange(); stop,entered,release = Event(), Event(), Event()
                s=transport.BundleFixturePlanningSession(**args,cancelled=stop.is_set); driver=RoleDriver(j,o)
                if where=="before": stop.set()
                def respond(req,**kw):
                    raw=driver(req,**kw)
                    if where=="between": stop.set()
                    if where=="during": entered.set(); release.wait(3)
                    return raw
                errors=[]
                def run():
                    try: s.run(respond)
                    except transport.BundleFixturePlanningError as error: errors.append(error.code)
                t=Thread(target=run,daemon=True); t.start()
                try:
                    if where=="during":
                        self.assertTrue(entered.wait(3)); stop.set()
                    t.join(2)
                    self.assertFalse(t.is_alive())
                    self.assertEqual(errors,["bundle_fixture_cancelled"])
                    self.assertEqual(s.calls_consumed,0 if where=="before" else 1)
                    stop.clear()
                    with self.assertRaisesRegex(transport.BundleFixturePlanningError,"cancelled"): s.check_live()
                finally: release.set()

    def test_expired_or_failed_driver_does_not_replace_budget_or_reveal_errors(self):
        args,j,o=arrange(); clock=[10.]
        with patch.object(transport,"monotonic",side_effect=lambda:clock[0]):
            s=transport.BundleFixturePlanningSession(**args); driver=RoleDriver(j,o)
            def late(req,**kw):
                out=driver(req,**kw); clock[0]=s.deadline_monotonic; return out
            with self.assertRaisesRegex(transport.BundleFixturePlanningError,"deadline"):
                s.run(late)
            self.assertEqual(s.calls_consumed,1)
        s=transport.BundleFixturePlanningSession(**args); s.bind_fixture_host_once()
        with self.assertRaisesRegex(transport.BundleFixturePlanningError,"host_spent"): s.bind_fixture_host_once()
        def broken(*args,**kw): raise ValueError("PRIVATE_SENTINEL")
        with self.assertRaisesRegex(transport.BundleFixturePlanningError,"^bundle_fixture_transport_failed$") as exc:
            s.run(broken)
        self.assertIsNone(exc.exception.__context__)
        self.assertEqual(s.calls_consumed,1)


    def test_live_planning_ledger_cannot_be_copied_restored_reinitialized_or_forked(self):
        args,j,o=arrange()
        s=transport.BundleFixturePlanningSession(**args)
        error=transport.BundleFixturePlanningError
        for copy_or_pickle in (copy.copy, copy.deepcopy, pickle.dumps):
            with self.assertRaisesRegex(error,"session_owner"): copy_or_pickle(s)
        with self.assertRaisesRegex(error,"session_owner"): s.__init__(**args)
        with self.assertRaisesRegex(error,"session_owner"): s.__setstate__({})
        # Even an object with the original instance dictionary is not the owner.
        clone=object.__new__(type(s)); clone.__dict__.update(s.__dict__)
        def deny_all(session):
            for operation in (
                lambda:session.run(lambda *args,**kw:self.fail("dispatched")),
                session.bind_fixture_host_once,session.check_live,
                lambda:session.require_verified_binding("f"*64),
                lambda:session.charge_worker_call("f"*64),
                lambda:session.calls_consumed,lambda:session.planning_calls_consumed,
                lambda:session.started,lambda:session.remaining_calls,lambda:session.remaining_seconds,
            ):
                with self.assertRaisesRegex(error,"session_owner"): operation()
        deny_all(clone)
        # Simulate a different process while the parent's lock is held. If ownership
        # were checked after that lock, this child-side attempt could deadlock.
        class UnexpectedLock:
            def __enter__(self): raise AssertionError("attempted inherited lock")
            def __exit__(self,*args): pass
        with patch.object(s,"_lock",UnexpectedLock()), patch.object(transport,"getpid",return_value=s._owner_pid+1):
            deny_all(s)
        self.assertEqual(s.calls_consumed,0)
        self.assertFalse(s.started)
        s.bind_fixture_host_once()
        binding=s.run(RoleDriver(j,o))
        self.assertEqual(s.calls_consumed,2)
        self.assertEqual(s.require_verified_binding(binding.binding_sha256),binding)
        clone.__dict__.update(s.__dict__)
        deny_all(clone)
        self.assertGreater(s.charge_worker_call(binding.binding_sha256),0)
