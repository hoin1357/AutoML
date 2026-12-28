"""Verify exact prospective Search-completion relay evidence, no provider auth.

The caller independently authenticates the host commitment and actual relay;
this helper checks the app response against its exact recorded request/state.
It never grants evaluation access or reads protected data.
"""
import hashlib
from harness._llm_json import loads
from harness._artifact_io import json_bytes,sha256
from harness.broker.context import RoleContext
from harness.broker.codex_transport import _prompt_message
from harness.broker.release import canonical_json
from harness.broker.transport import wire_schema_json
from harness.contracts.common import canonical_sha256
from .orchestration.schema import (assessment_search_schema_name, declarative_assessment_search_schema,
                                   decode_declarative_assessment_search_turn)


def verify_prospective_search_finish(*, state, request_json: bytes, response_json: bytes, diagnostic_json: bytes,
                                     expected_host_authority_sha256: str, expected_model: str, expected_effort: str,
                                     feature_transform_version=None):
    schema_name = assessment_search_schema_name(feature_transform_version)
    if (any(type(raw) is not bytes or not 0 < len(raw) <= size for raw,size in ((request_json,2_000_000),(response_json,32768),(diagnostic_json,16384)))
            or type(state) is not dict or state.get("prospective_assessment_search") is not True
            or state.get("status") != "search_completed_for_assessment"
            or state.get("stop_reason") != "finish_search_for_assessment"
            or (state.get("research") or {}).get("decision") != {"action":"finish_search_for_assessment","source":"researcher"}
            or state.get("official_evaluation") is not False
            or (state.get("binding") or {}).get("feature_transform_version") != feature_transform_version
            or (state.get("binding") or {}).get("assessment_host_authority") != expected_host_authority_sha256):
        raise ValueError("Require the exact host-bound prospective Search completion.")
    request,reply,diagnostic=map(loads,(request_json,response_json,diagnostic_json))
    if any(type(x) is not dict for x in (request,reply,diagnostic)):
        raise ValueError("Malformed assessment relay envelopes.")
    request_hash=request.get("request_sha256")
    body={key:value for key,value in request.items() if key!="request_sha256"}
    if (set(body)!={"request_id","role","schema_name","requested_model","requested_effort","messages","schema_json","agent_message","relay_scope","assessment_authority_sha256"}
            or request_hash!=sha256(json_bytes(body)) or body["role"]!="model_design" or body["schema_name"]!=schema_name
            or body["relay_scope"]!="assessment_research_only" or body["assessment_authority_sha256"]!=expected_host_authority_sha256
            or body["requested_model"]!=expected_model or body["requested_effort"]!=expected_effort
            or set(reply)!={"request_id","request_sha256","raw_response"}
            or reply["request_id"]!=body["request_id"] or reply["request_sha256"]!=request_hash or type(reply["raw_response"]) is not str):
        raise ValueError("Assessment completion relay binding differs.")
    raw=reply["raw_response"].encode()
    if len(raw)>4096 or diagnostic.get("request_sha256")!=request_hash or diagnostic.get("response_sha256")!=sha256(raw):
        raise ValueError("Response digest mismatch.")
    if (diagnostic.get("assessment_authority_sha256")!=expected_host_authority_sha256 or diagnostic.get("relay_scope")!="assessment_research_only"
            or diagnostic.get("relay_status")!="raw_response_received" or diagnostic.get("schema_status")!="schema_valid"
            or diagnostic.get("research_response_eligible") is not True
            or any(diagnostic.get(x) is not False for x in ("provider_verified","official_action_authorized","source_access_authorized","provider_authenticated_authority","research_action_authorized"))
            or any(diagnostic.get(x) is not None for x in ("input_tokens","output_tokens","cost","actual_model","provider_request_id"))):
        raise ValueError("Unverified or inconsistent assessment relay evidence.")
    if (type(body["messages"]) is not list or len(body["messages"])!=2 or any(type(m) is not list or len(m)!=2 or type(m[1]) is not str for m in body["messages"])
            or [m[0] for m in body["messages"]]!=["system","user"]):
        raise ValueError("Unexpected app request layout.")
    messages=tuple(tuple(m) for m in body["messages"])
    if feature_transform_version is not None:
        from .orchestration.context import trusted_declarative_dev_instruction
        if (type(state.get("fixture_only")) is not bool or messages[0][1] != trusted_declarative_dev_instruction(
                assessment_mode="fixture" if state["fixture_only"] else "app-owned",
                feature_transform_version=feature_transform_version)):
            raise ValueError("Search instruction differs from the pinned transformation capability.")
    schema=canonical_json(declarative_assessment_search_schema(feature_transform_version=feature_transform_version))
    context=RoleContext(messages,"model_design",schema_name,schema)
    prompt="\n\n".join(_prompt_message(role,text,context.schema_name) for role,text in messages)
    wire=wire_schema_json(context,prompt)
    pin={"schema_version":"prospective-search-finish.v1", "request_context_sha256":canonical_sha256({"messages":messages,"schema":schema}),
         "raw_response_sha256":sha256(raw),"official_access_authorized":False,"provider_verified":False}
    if (body["schema_json"]!=wire or body["agent_message"]!=prompt+"\n\n<output_schema>\n"+wire+"\n</output_schema>"
            or state.get("search_finish_receipt")!=pin or state["binding"].get("instruction")!=sha256(messages[0][1].encode())
            or state["binding"].get("schema")!=sha256(schema.encode())):
        raise ValueError("App prompt/schema/state completion receipt differs.")
    choice=decode_declarative_assessment_search_turn(loads(raw), feature_transform_version=feature_transform_version)
    if choice["action"]!="finish_search_for_assessment" or choice["reason"]!=state.get("stop_rationale"):
        raise ValueError("Actual role did not finish the prospective Search.")
    return canonical_sha256({"request_file_sha256":sha256(request_json),"response_file_sha256":sha256(response_json),
        "diagnostic_file_sha256":sha256(diagnostic_json),"state_sha256":canonical_sha256(state),"official_access_authorized":False})
