"""Invented metadata and two synthetic role wires only; no data bodies, stores, or host."""
from dataclasses import replace
import json

import unittest

from harness._artifact_io import json_bytes, sha256
from harness.broker.codex_transport import _prompt_message
from harness.broker.dot_transport import _schema_status
from harness.broker.transport import wire_schema_json
from harness.combined_assessment_authority import CombinedPlanningAuthority, combined_authority_json
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_bundle_bridge import (
    BundlePlanningScope, RelayWire, bind_bundle_outer_plan, prepare_bundle_outer_request, verify_bundle_outer_binding,
)
from harness.model_lab.declarative_bundle_plan import BundlePublisherDescriptor, build_bundle_admission_role_context
from harness.model_lab.declarative_combined_plan import build_combined_admission_role_context
from harness.source_intake_reservation import ApprovedSource
from harness.studio import assessment_scope_sha256

GOAL = "Compare one static measurement at the same observation."


def column(name, role):
    return dict(name=name, role=role, data_type="number", unit=None)


def fixture_docs():
    descriptor = dict(schema_version="bundle-publisher-descriptor.v1", source_edition_sha256="7"*64,
        fact=dict(member="fact.csv", descriptor=dict(schema_version="combined-publisher-descriptor.v2",
            table_id="input", columns=[column(c, r) for c,r in [
                ("obs","key"),("batch","group"),("measure","input"),("result","outcome"),("alt","outcome")]],
            documented_grain_keys=[["obs"],["batch"]], documented_group_keys=[["batch"]],
            observation_description="One invented observation.",
            documented_independence_basis=dict(kind="separate_observations_documented",
                                               description="Independently sampled synthetic observations."))),
        lookups=[dict(kind="static_exogenous_immutable",member="ref.csv",static_evidence_sha256="8"*64,
            static_evidence_description="Fixed synthetic reference independent of results.",
            columns=[column("code","key"),column("nominal","input")],
            permitted_pairs=[dict(fact_key="batch",lookup_key="code")],eligible_attributes=["nominal"])])
    join = dict(action="propose", reason="Append the documented reference.",
        plan=dict(schema_version="bundle-join-plan.v1", fact_member="fact.csv",target_col="result",
                  joins=[dict(lookup_member="ref.csv",fact_key="batch",lookup_key="code",
                              cardinality="N:1",unmatched="reject",
                              outputs=[dict(column="nominal",alias="nominal_ref",role="input")])]))
    outer = dict(action="propose",reason="Use the registered physical grouping.",
        plan=dict(schema_version="combined-outer-split-plan.v1",task="regression",target_col="result",
                  grain_columns=["obs"],row_grain_table=None,strategy="group_hash",group_cols=["batch"],
                  fraction_numerator=1,fraction_denominator=5,seed=23,
                  decision_time="At observation.", prediction_horizon="Same observation.",
                  rationale="Separate documented groups."))
    return BundlePublisherDescriptor.model_validate(descriptor),join,outer


def fixture_wire(context, *, proposal, authority, kind, model="gpt-6.2-astra", effort="ultra", request_id=None):
    scope, pin = (("bundle_join_planning_only","bundle_planning_authority_sha256") if kind=="join"
                  else ("combined_source_planning_only","combined_planning_authority_sha256"))
    req_id = request_id or ("1" if kind=="join" else "2")*32
    prompt = "\n\n".join(_prompt_message(role,text,context.schema_name) for role,text in context.messages)
    schema = wire_schema_json(context,prompt)
    body = dict(request_id=req_id,role=context.role,schema_name=context.schema_name,requested_model=model,
                requested_effort=effort,messages=[list(m) for m in context.messages],schema_json=schema,
                agent_message=prompt + "\n\n<output_schema>\n" + schema + "\n</output_schema>",
                relay_scope=scope,**{pin:authority})
    digest = sha256(json_bytes(body))
    raw = json.dumps(proposal,ensure_ascii=False)
    status = _schema_status(raw,schema)
    diag = dict(request_sha256=digest,response_sha256=sha256(raw.encode()),relay_status="raw_response_received",
                relay_scope=scope,schema_status=status,research_response_eligible=status=="schema_valid",
                provider_verified=False,provider_request_id=None,actual_model=None,input_tokens=None,
                output_tokens=None,cost=None,official_action_authorized=False,source_access_authorized=False,
                provider_authenticated_authority=False,research_action_authorized=False,**{pin:authority})
    return RelayWire(json_bytes({**body,"request_sha256":digest}),
        json_bytes(dict(request_id=req_id,request_sha256=digest,raw_response=raw)),json_bytes(diag))


def first(descriptor, join, *, model="gpt-6.2-astra", request_id=None, source=None, goal=GOAL, cap=65536):
    if source is None:
        source=ApprovedSource("synthetic:bundle","synthetic:edition",("synthetic:fact","synthetic:ref"),
            "https://example.invalid/fixture.zip",descriptor.descriptor_sha256,"b"*64)
    scope=BundlePlanningScope(source.binding_sha256,descriptor.descriptor_sha256,canonical_sha256(goal),
        assessment_scope_sha256(goal,"team"),model,"ultra",8,600,cap)
    ctx=build_bundle_admission_role_context(descriptor=descriptor,accepted_goal=goal)
    wire=fixture_wire(ctx,proposal=join,authority=scope.planning_sha256,kind="join",model=model,request_id=request_id)
    return dict(scope=scope,expected_planning_sha256=scope.planning_sha256,source=source,descriptor=descriptor,
                accepted_goal=goal,research_mode="team",join_wire=wire)


def second(args,outer, *, authority=None, context_descriptor=None, request_id=None):
    request=prepare_bundle_outer_request(**args)
    ctx=build_combined_admission_role_context(descriptor=context_descriptor or request.derived_descriptor,
                                             accepted_goal=args["accepted_goal"])
    return fixture_wire(ctx,proposal=outer,authority=authority or request.planning_sha256,kind="outer",
                        model=args["scope"].model,effort=args["scope"].effort,request_id=request_id)



class BundleBridgeTests(unittest.TestCase):

    def test_two_app_wires_bind_source_semantics_flat_schema_target_split_and_role_receipts(self):
        d,join,outer=fixture_docs(); args=first(d,join)
        lock=bind_bundle_outer_plan(**args,outer_wire=second(args,outer))
        assert verify_bundle_outer_binding(lock,source=args["source"],expected_binding_sha256=lock.binding_sha256)==lock
        assert lock.descriptor.descriptor_sha256 == d.descriptor_sha256 and lock.join_plan.target_col=="result"
        assert lock.outer_plan.group_cols==["batch"]
        assert [c.name for c in lock.derived_descriptor.columns]==["obs","batch","measure","result","alt","nominal_ref"]
        pins=[lock.request.parent_sha256,lock.request.planning_sha256,lock.join_role_evidence_sha256,
              lock.outer_role_evidence_sha256,lock.role_evidence_sha256,lock.binding_sha256]
        assert len(set(pins))==len(pins)
        assert type(lock.scope) is not CombinedPlanningAuthority
        with self.assertRaises(ValueError): combined_authority_json(lock)
        lock.join_plan.joins.clear(); lock.derived_descriptor.columns.clear()
        assert lock.join_plan.joins and lock.derived_descriptor.columns


    def test_cross_scope_second_wires(self):
        for change in ["join_request_id","source_documentation","native_pin","old_flat","goal","mode","role_order"]:
            with self.subTest(change=change):
                d,join,outer=fixture_docs(); args=first(d,join); wire=second(args,outer)
                if change=="join_request_id": args=first(d,join,request_id="3"*32)
                elif change=="source_documentation":
                    d.lookups[0].static_evidence_sha256="c"*64
                    args=first(d,join)
                elif change=="native_pin":
                    native=CombinedPlanningAuthority(args["source"].binding_sha256,d.descriptor_sha256,canonical_sha256(GOAL),
                                       args["scope"].approved_scope_sha256,args["scope"].model,"ultra",8,600,65536)
                    wire=second(args,outer,authority=native.planning_authority_sha256)
                elif change=="old_flat": wire=second(args,outer,context_descriptor=d.fact.descriptor)
                elif change=="goal": args["accepted_goal"]="A different goal."
                elif change=="mode": args["research_mode"]="guided"
                else: args["join_wire"],wire=wire,args["join_wire"]
                with self.assertRaises(ValueError): bind_bundle_outer_plan(**args,outer_wire=wire)


    def test_nonexecution(self):
        for change,reason in [("target","bundle_bridge_changed_target"),("conflict","combined_scope_group_identity_conflict"),("outer_defer","bundle_bridge_outer_not_proposed"),("join_defer","bundle_bridge_join_not_proposed")]:
            with self.subTest(change=change):
                d,j,o=fixture_docs(); defer=dict(action="defer",plan=None,reason="No supported scope.")
                if change=="target": o["plan"]["target_col"]="alt"
                elif change=="conflict": o["plan"]["grain_columns"]=["batch"]
                elif change=="outer_defer": o=defer
                else: j=defer
                args=first(d,j)
                with self.assertRaisesRegex(ValueError, reason): bind_bundle_outer_plan(**args,outer_wire=second(args,o))


    def test_receipt_replay_rejects_mutated_document_wire_explicit_pin_and_real_source(self):
        d,j,o=fixture_docs(); args=first(d,j); wire=second(args,o); lock=bind_bundle_outer_plan(**args,outer_wire=wire)
        new_outer=lock.outer_plan; new_outer.seed+=1
        variants=[
            replace(lock,outer_wire=replace(wire,diagnostic_json=wire.diagnostic_json+b" ")),
            replace(lock,outer_plan_json=json_bytes(new_outer.model_dump(mode="json"))),
            replace(lock,outer_role_evidence_sha256="c"*64),
            replace(lock,request=replace(lock.request,join_plan_json=b"{}")),
        ]
        for other in variants:
            with self.assertRaises(ValueError): verify_bundle_outer_binding(other,source=args["source"],expected_binding_sha256=lock.binding_sha256)
        with self.assertRaises(ValueError):
            verify_bundle_outer_binding(lock,source=args["source"],expected_binding_sha256="c"*64)
        with self.assertRaisesRegex(ValueError, "synthetic_only"):
            prepare_bundle_outer_request(**(args|{"source":replace(args["source"],family="actual:bundle")}))


    def test_unverified_dto_errors_do_not_quote_private_fields(self):
        d,j,o=fixture_docs(); args=first(d,j); lock=bind_bundle_outer_plan(**args,outer_wire=second(args,o))
        corrupt=replace(lock,request=replace(lock.request,descriptor_json=b'{"private_sentinel": true}'))
        with self.assertRaisesRegex(ValueError, "^bundle_bridge_metadata$") as exc:
            verify_bundle_outer_binding(corrupt,source=args["source"],expected_binding_sha256=lock.binding_sha256)
        self.assertIsNone(exc.exception.__context__)


    def test_real_host_with_synthetic_ids_is_rejected(self):
        d,j,o=fixture_docs(); args=first(d,j)
        source=replace(args["source"],locator="https://example.org/fixture.zip")
        with self.assertRaisesRegex(ValueError, "synthetic_only"):
            prepare_bundle_outer_request(**first(d,j,source=source))


    def test_separate_calls_require_distinct_verified_request_ids(self):
        d,j,o=fixture_docs(); args=first(d,j,request_id="a"*32)
        with self.assertRaisesRegex(ValueError, "bundle_bridge_reused_request_id"):
            bind_bundle_outer_plan(**args,outer_wire=second(args,o,request_id="a"*32))


    def test_actual_inner_scope_package_contract_and_compiled_recipe_keep_joined_roles(self):
        from test_declarative_combined_scope import _descriptor, _plan, _package, _inner
        from harness.model_lab.declarative_bundle_bridge import validate_bundle_inner_recipe
        from harness.model_lab.design_package import execution_contract_to_referee_recipe

        for output_role in ("input","metadata"):
            with self.subTest(output_role=output_role):
                d,j,o=fixture_docs(); flat=_descriptor()
                d.fact.descriptor=flat.model_copy(update={"columns":[c for c in flat.columns if c.name!="measure"]})
                d.lookups[0].permitted_pairs[0].fact_key="site_code"
                step=j["plan"]["joins"][0]
                step["fact_key"]="site_code"; step["outputs"][0].update(alias="measure",role=output_role)
                o["plan"]=_plan(strategy="group_hash",group_cols=["site_code"]).model_dump(mode="json")
                args=first(d,j); lock=bind_bundle_outer_plan(**args,outer_wire=second(args,o))
                package=_package(lock.outer_plan); contract=_inner(package,lock.outer_plan)
                kwargs=dict(expected_binding_sha256=lock.binding_sha256,source=args["source"],package=package,
                            contract=contract,recipe_document=execution_contract_to_referee_recipe(contract))
                if output_role=="input": validate_bundle_inner_recipe(lock,**kwargs)
                else:
                    with self.assertRaisesRegex(ValueError, "bundle_ineligible_feature"):
                        validate_bundle_inner_recipe(lock,**kwargs)


    def test_short_original_budget_no_clock_restart_and_capped_actual_raw_response(self):
        d,j,o=fixture_docs(); args=first(d,j)
        with self.assertRaises(ValueError): replace(args["scope"],max_calls=7)
        with self.assertRaises(ValueError): replace(args["scope"],max_seconds=True)
        args=first(d,j,cap=1024); o["plan"]["rationale"]="A"*1000
        with self.assertRaisesRegex(ValueError, "wire_bounds"): bind_bundle_outer_plan(**args,outer_wire=second(args,o))


def test_readback_binds_only_exact_dev_and_never_parses_a_substitute(tmp_path, monkeypatch):
    """A fresh synthetic-only test ledger; no existing store or source is accessed."""
    import pytest
    from harness.model_lab import declarative_bundle_custody as custody_tools
    from harness.model_lab import declarative_bundle_bridge as bridge
    from test_declarative_bundle_custody import source_contract, setup, zip_bytes

    custody=custody_tools.prepare_bundle_custody(**source_contract())
    config=setup(tmp_path,custody)
    release=custody_tools.acquire_synthetic_bundle(**config,read_fixture=zip_bytes)
    pins={k:config[k] for k in ("custody","intake_ledger","pinned_store_id","expected_custody_sha256")}
    pins.update(expected_receipt_sha256=release.receipt.receipt_sha256,
                expected_binding_sha256=custody.expected_binding_sha256)
    view=bridge.verify_bundle_development_release(release,**pins)
    assert view.development_sha256 == release.receipt.materialization.derivation.development_sha256
    assert view.derived_descriptor_sha256 == custody.binding.derived_descriptor.descriptor_sha256
    assert all(type(v) is str and len(v)==64 for v in vars(view).values())
    assert type(view) is not CombinedPlanningAuthority
    with pytest.raises(ValueError): combined_authority_json(view)
    with pytest.raises(ValueError):
        bridge.verify_bundle_development_release(release,**(pins | {"expected_receipt_sha256":"c"*64}))
    def forbidden(*args, **kwargs):
        pytest.fail("A substituted body reached the CSV parser.")
    monkeypatch.setattr(bridge.csv, "reader", forbidden)
    with pytest.raises(ValueError, match="^bundle_bridge_release$"):
        bridge.verify_bundle_development_release(replace(release,development_csv=release.development_csv+b" "),**pins)
