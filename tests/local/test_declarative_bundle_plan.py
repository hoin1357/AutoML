"""Invented metadata and in-memory synthetic relay wires only. No source authority."""
from copy import deepcopy
import json

import unittest

from harness._artifact_io import json_bytes, sha256
from harness.model_lab import declarative_bundle_plan as b
from harness.model_lab.declarative_bundle_join import apply_bundle_join


def col(name, role, kind="number"):
    return {"name": name, "role": role, "data_type": kind, "unit": None}


def fixture():
    d = {"schema_version": "bundle-publisher-descriptor.v1", "source_edition_sha256": "c"*64,
         "fact": {"member": "facts.csv", "publisher_sha256": None, "descriptor": {
             "schema_version": "combined-publisher-descriptor.v2", "table_id": "input",
             "columns": [col("unit", "key", "text"), col("area_code", "group", "text"), col("weather", "input"),
                         col("yield_value", "outcome")],
             "documented_grain_keys": [["unit"]], "documented_group_keys": [["area_code"]],
             "observation_description": "Independent plant specimens sampled once in a controlled setting.",
             "documented_independence_basis": {"kind": "separate_observations_documented",
                 "description": "A separate specimen was sampled in each observation."}}},
         "lookups": [{"kind": "static_exogenous_immutable", "member": "reference/areas.csv",
             "publisher_sha256": None, "static_evidence_sha256": "b"*64,
             "static_evidence_description": "A fixed published reference independent of the specimen results.",
             "columns": [col("code", "key", "text"), col("height", "input"), col("note", "metadata", "text")],
             "permitted_pairs": [{"fact_key": "area_code", "lookup_key": "code"}],
             "eligible_attributes": ["height", "note"]}]}
    p = {"schema_version": "bundle-join-plan.v1", "fact_member": "facts.csv", "target_col":"yield_value",
         "joins": [{"lookup_member": "reference/areas.csv", "fact_key":"area_code", "lookup_key":"code",
                   "cardinality":"N:1", "unmatched":"reject",
                   "outputs":[{"column":"height", "alias":"area_height", "role":"input"},
                              {"column":"note", "alias":"area_note", "role":"metadata"}]}]}
    return d,p


def wire(d, p, *, raw=None, attempt=1, error=None):
    goal = "Compare same-observation yield across the fixed reference categories."
    kw = dict(descriptor=d,accepted_goal=goal,attempt_ordinal=attempt,previous_validation_error=error)
    ctx = b.build_bundle_admission_role_context(**kw)
    raw = raw if raw is not None else json.dumps({"action":"propose","plan":p,"reason":"Use fixed reference."})
    req = b.build_bundle_relay_request(ctx, request_id="a"*32, planning_authority_sha256="e"*64,
                                       model="synthetic-6.2",effort="high")
    resp = {"request_id":req["request_id"],"request_sha256":req["request_sha256"],"raw_response":raw}
    diag = b.build_bundle_relay_diagnostic(req,raw)
    return {**kw,"expected_planning_authority_sha256":"e"*64, "expected_model":"synthetic-6.2",
            "expected_effort":"high","request_json":json_bytes(req),"response_json":json_bytes(resp),
            "diagnostic_json":json_bytes(diag)}


class BundlePlanTests(unittest.TestCase):
    def setUp(self):
        self.d, self.p = fixture()

    def reject(self, code, fn, *args, **kwargs):
        with self.assertRaises(b.BundlePlanRejected) as error:
            fn(*args, **kwargs)
        self.assertEqual(error.exception.code, code)
        self.assertEqual(str(error.exception), code)

    def test_stage1_has_no_body_dependency_and_derives_roles_without_promotion(self):
        lock = b.prepare_bundle_join(self.d, self.p)
        self.assertEqual(lock.member_names,("facts.csv","reference/areas.csv"))
        self.assertEqual(lock.derived_descriptor_sha256, lock.derived_descriptor.descriptor_sha256)
        derived = lock.derived_descriptor.model_dump(mode="json")
        self.assertEqual(derived["columns"][:-2],self.d["fact"]["descriptor"]["columns"])
        self.assertEqual(derived["columns"][-2:], [col("area_height","input"),col("area_note","metadata","text")])
        for name in ("documented_grain_keys","documented_group_keys","documented_independence_basis",
                     "observation_description"):
            self.assertEqual(derived[name],self.d["fact"]["descriptor"][name])
        # Returned objects are copies; caller mutation is not a changed lock.
        lock.derived_descriptor.columns.clear()
        self.assertEqual(len(lock.derived_descriptor.columns),6)
        del self.d["fact"]["publisher_sha256"], self.d["lookups"][0]["publisher_sha256"]
        self.assertEqual(b.prepare_bundle_join(self.d,self.p),lock)

    def test_stage2_binds_content_independently_of_prebody_and_accepts_only_actual_members(self):
        lock=b.prepare_bundle_join(self.d,self.p)
        blobs={"facts.csv":b"unit,area_code,weather,yield_value\nx,01,2,7\ny,1,3,8\n",
               "reference/areas.csv":b"code,height,note\n1,4,other\n01,9,first\n"}
        hashes={key:sha256(raw) for key,raw in blobs.items()}
        def bind(h, expected=lock.prebody_sha256):
            return b.bind_bundle_members(self.d,self.p,h,expected_prebody_sha256=expected)
        a,p,pin = bind(hashes)
        out = apply_bundle_join(a,p,blobs,expected_join_sha256=pin)
        self.assertTrue(out.csv_bytes.endswith(b"x,01,2,7,9,first\r\ny,1,3,8,4,other\r\n"))
        self.assertNotEqual(pin,lock.prebody_sha256)
        self.assertEqual(out.receipt.members[0].sha256,hashes["facts.csv"])
        self.reject("bundle_prebody_binding", bind,hashes,"e"*64)
        self.reject("bundle_member_mismatch",bind,{"facts.csv":hashes["facts.csv"]})
        self.reject("bundle_member_mismatch",bind,dict(hashes,unknown="c"*64))
        self.reject("bundle_member_digest",bind,{**hashes,"facts.csv":blobs["facts.csv"]})
        self.reject("bundle_raw_binding_invalid",bind,{k:"c"*64 for k in hashes})
        self.d["fact"]["publisher_sha256"]=hashes["facts.csv"]
        lock2 = b.prepare_bundle_join(self.d,self.p)
        self.assertNotEqual(lock2.prebody_sha256,lock.prebody_sha256)
        self.reject("bundle_member_digest",bind,{**hashes,"facts.csv":"a"*64},lock2.prebody_sha256)
        self.assertEqual(bind(hashes,lock2.prebody_sha256)[2],pin)

    def test_static_documentary_evidence_not_substituted_by_likely_column_names(self):
        turn=self.d["lookups"][0]
        for field,bad in (("kind","as_of"),("static_evidence_description","   "),("static_evidence_sha256",None),
                          ("member","../areas.csv"),("member","/home/me/areas.csv"),("member","FACTS.csv"),
                          ("columns",turn["columns"]+[col("yield_value","metadata")]),
                          ("columns",turn["columns"]+[col("other_result","outcome")]),
                          ("columns",turn["columns"]+[col("HeIgHt","input")]),
                          ("eligible_attributes",["code"]),("eligible_attributes",["height","Height"]),
                          ("permitted_pairs",[{"fact_key":"weather","lookup_key":"code"}]),
                          ("permitted_pairs",[{"fact_key":"area_code","lookup_key":"height"}]),
                          ("static_evidence_description","https://example.test/metadata")):
            with self.subTest(field=field,bad=bad):
                d = deepcopy(self.d)
                d["lookups"][0][field]=bad
                self.reject("invalid_bundle_descriptor",b.prepare_bundle_join,d,self.p)
        d=deepcopy(self.d)
        d["lookups"][0]["rows"]=[["REJECT-ME"]]
        self.reject("invalid_bundle_descriptor",b.prepare_bundle_join,d,self.p)
        d=deepcopy(self.d)
        d["fact"]["publisher_sha256"]=d["lookups"][0]["publisher_sha256"]="b"*64
        self.reject("invalid_bundle_descriptor",b.prepare_bundle_join,d,self.p)

    def test_plan_requires_literal_choices_no_fallback_or_alias_chaining(self):
        p=deepcopy(self.p)
        for key,bad,code in (
            ("fact_key","weather","bundle_undocumented_pair"),("lookup_key","Code","bundle_undocumented_pair"),
            ("cardinality","N:N","invalid_bundle_plan_schema"),("unmatched","drop","invalid_bundle_plan_schema"),
            ("lookup_member","areas.csv","bundle_member_mismatch"),
            ("outputs",[{"column":"height","alias":"WeAtHeR","role":"input"}],"bundle_ineligible_output"),
            ("outputs",[{"column":"note","alias":"my_note","role":"input"}],"bundle_ineligible_output"),
            ("outputs",[{"column":"height","alias":"x","role":"outcome"}],"invalid_bundle_plan_schema"),
            ("outputs",[{"column":"height","alias":"x"}],"invalid_bundle_plan_schema"),
            ("outputs",[{"column":"code","alias":"x","role":"input"}],"bundle_ineligible_output"),
            ("outputs",[{"column":"height","alias":"x","role":"input"},
                        {"column":"height","alias":"y","role":"input"}],"bundle_ineligible_output")):
            with self.subTest(key=key,bad=bad):
                p=deepcopy(self.p)
                p["joins"][0][key]=bad
                self.reject(code,b.prepare_bundle_join,self.d,p)
        p=deepcopy(self.p)
        p["target_col"]="area_height"
        self.reject("bundle_undocumented_target",b.prepare_bundle_join,self.d,p)
        p=deepcopy(self.p)
        p["fact_member"]="wrong.csv"
        self.reject("bundle_member_mismatch",b.prepare_bundle_join,self.d,p)
        ref=deepcopy(self.d["lookups"][0])
        ref["member"]="another.csv"
        self.d["lookups"].append(ref)
        self.reject("bundle_member_mismatch",b.prepare_bundle_join,self.d,self.p)
        step=deepcopy(self.p["joins"][0])
        step["lookup_member"]="another.csv"
        step["outputs"]=[{"column":"height","alias":"height_2","role":"input"}]
        self.p["joins"].insert(0,step)
        lock=b.prepare_bundle_join(self.d,self.p)
        self.assertEqual(lock.member_names,("facts.csv","reference/areas.csv","another.csv"))
        self.assertEqual([c.name for c in lock.derived_descriptor.columns][-3:],["height_2","area_height","area_note"])
        self.p["joins"][1]["fact_key"]="height_2"
        self.reject("bundle_undocumented_pair",b.prepare_bundle_join,self.d,self.p)

    def test_each_semantic_decision_changes_prebody_even_if_output_bytes_would_match(self):
        original=b.prepare_bundle_join(self.d,self.p)
        for key,value in (("unmatched","keep"),("cardinality","1:1")):
            p=deepcopy(self.p)
            p["joins"][0][key]=value
            self.assertNotEqual(original.prebody_sha256,b.prepare_bundle_join(self.d,p).prebody_sha256)
        p=deepcopy(self.p)
        p["joins"][0]["outputs"][0]["role"]="metadata"
        other=b.prepare_bundle_join(self.d,p)
        self.assertNotEqual(original.derived_descriptor_sha256,other.derived_descriptor_sha256)
        self.assertNotEqual(original.prebody_sha256,other.prebody_sha256)
        self.d["lookups"][0]["static_evidence_description"]="Another reviewed fixed edition."
        self.assertNotEqual(original.descriptor_sha256,b.prepare_bundle_join(self.d,self.p).descriptor_sha256)

    def test_too_many_output_attributes_are_rejected_before_acquisition(self):
        lookup = self.d["lookups"][0]
        more = deepcopy(lookup)
        more["columns"] += [col(f"attr{i}", "input") for i in range(64)]
        more["eligible_attributes"] += [f"attr{i}" for i in range(64)]
        more["member"]="more.csv"
        self.d["lookups"].append(more)
        self.p["joins"].append({**deepcopy(self.p["joins"][0]), "lookup_member":"more.csv",
            "outputs":[{"column":f"attr{i}","alias":f"out{i}","role":"input"} for i in range(64)]})
        self.reject("bundle_output_bounds",b.prepare_bundle_join,self.d,self.p)

    def test_post_role_features_must_come_from_explicit_documentary_and_output_roles(self):
        self.d["fact"]["descriptor"]["columns"].append(col("opaque","unknown"))
        self.d["fact"]["descriptor"]["documented_grain_keys"].append(["weather"])
        lock=b.prepare_bundle_join(self.d,self.p)
        def check(features):
            b.validate_bundle_feature_selection(self.d,self.p,features,expected_prebody_sha256=lock.prebody_sha256)
        self.assertIsNone(check(["area_height"]))
        for feature in ["unit","opaque","area_code","yield_value","weather","area_note","height","area_height "]:
            with self.subTest(feature=feature):
                self.reject("bundle_ineligible_feature",check,[feature])
        self.reject("bundle_ineligible_feature",check,["area_height","area_height"])
        self.reject("bundle_ineligible_feature",check,[])
        self.reject("bundle_prebody_binding",b.validate_bundle_feature_selection,self.d,self.p,
                    ["area_height"],expected_prebody_sha256="4"*64)

    def test_wire_is_distinct_metadata_only_and_mutations_are_detected(self):
        self.d["fact"]["publisher_sha256"]="d"*64
        args=wire(self.d,self.p)
        req=json.loads(args["request_json"])
        self.assertEqual((req["role"],req["schema_name"]),("bundle_join_planner","BundleAdmissionProposal"))
        msg=req["agent_message"]
        for pin in ("b"*64,"c"*64,"d"*64):
            self.assertNotIn(pin,msg)
        self.assertNotIn("source_access_authorized\":true",msg)
        evidence=b.verify_bundle_admission_evidence(**args)
        self.assertEqual(evidence.proposal.plan.model_dump(mode="json"),self.p)
        self.assertFalse(evidence.receipt["provider_verified"])
        self.assertIsNone(evidence.receipt["input_tokens"])
        d2=deepcopy(self.d)
        d2["source_edition_sha256"]="f"*64
        for replacement in ({"descriptor":d2},{"accepted_goal":"Different scope."},
                            {"expected_planning_authority_sha256":"a"*64},{"expected_effort":"low"}):
            self.reject("bundle_relay_evidence_invalid",b.verify_bundle_admission_evidence,**{**args,**replacement})
        for field,key,bad in (("diagnostic_json","source_access_authorized",0),
                              ("request_json","relay_scope","combined_source_planning_only"),
                              ("request_json","agent_message","Different instructions"),
                              ("response_json","request_id","f"*32)):
            doc=json.loads(args[field]);doc[key]=bad
            self.reject("bundle_relay_evidence_invalid",b.verify_bundle_admission_evidence,
                        **{**args,field:json_bytes(doc)})

    def test_bounded_host_dicts_duplicate_keys_nonweb_locations_and_recovery_bound(self):
        d=deepcopy(self.d)
        d["fact"]["descriptor"]["documented_grain_keys"]=[["unit"]]*10000
        self.reject("invalid_bundle_descriptor",b.prepare_bundle_join,d,self.p)
        d=deepcopy(self.d)
        d["fact"]["descriptor"]["observation_description"]="read /somewhere/private/body.csv"
        self.reject("invalid_bundle_descriptor",b.prepare_bundle_join,d,self.p)
        self.reject("invalid_bundle_goal",b.build_bundle_admission_role_context,
                    descriptor=self.d,accepted_goal="use s3://invented/key")
        d=deepcopy(self.d)
        d["loop"]=d
        self.reject("invalid_bundle_descriptor",b.prepare_bundle_join,d,self.p)
        self.reject("invalid_bundle_descriptor",b.prepare_bundle_join,
                    b'{"schema_version":"bundle-publisher-descriptor.v1","schema_version":"changed"}',self.p)
        self.reject("invalid_bundle_recovery",b.build_bundle_admission_role_context,descriptor=self.d,
                    accepted_goal="Compare yield.",attempt_ordinal=4,previous_validation_error="bundle_output_bounds")
        self.reject("invalid_bundle_recovery",b.build_bundle_admission_role_context,descriptor=self.d,
                    accepted_goal="Compare yield.",attempt_ordinal=True)
        self.reject("invalid_bundle_plan_schema",b.decode_bundle_admission_proposal,
                    {"action":"defer","plan":None,"reason":"x"*100000},self.d)

    def test_recovery_defer_and_bad_wire_shape(self):
        defer = '{"action":"defer","reason":"Not enough provenance.","plan":null}'
        args=wire(self.d,self.p,raw=defer,attempt=2,error="bundle_undocumented_pair")
        evidence=b.verify_bundle_admission_evidence(**args)
        self.assertIsNone(evidence.proposal.plan)
        self.assertIsNone(evidence.receipt["prebody_sha256"])
        self.reject("invalid_bundle_recovery",wire,self.d,self.p,attempt=2,error="use this new key")
        for raw in ('{"action":"defer","action":"propose"}','{}'):
            args=wire(self.d,self.p,raw=raw)
            self.reject("invalid_bundle_plan_schema",b.verify_bundle_admission_evidence,**args)
            status=b.verify_bundle_admission_relay(**args,allow_schema_rejection=True)
            self.assertIn(status,{"invalid_json","schema_invalid"})
        self.reject("bundle_plan_boundary_violation", b.verify_bundle_admission_relay,
                    **wire(self.d,self.p,raw='{"extra":"https://outside.test"}'),allow_schema_rejection=True)
        self.reject("invalid_bundle_plan_schema", b.decode_bundle_admission_proposal,
                    {"action":"defer","plan":self.p,"reason":"Mismatch."},self.d)


if __name__ == "__main__":
    unittest.main()
