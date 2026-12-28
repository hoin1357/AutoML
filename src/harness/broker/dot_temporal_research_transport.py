"""Inactive-by-default, exact temporal research mailbox.

Only an app-owned temporal worker can use this role protocol. The caller
builds each packet from the admitted Search population and actual app
measurements. The relay authorizes no source access, C/Final, fit or score.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import stat
from threading import Lock
from time import monotonic

from harness._artifact_io import ArtifactIntegrityError,json_bytes,read_artifact_bytes,require_plain,sha256,write_atomic_bytes
from harness import _llm_json
from .codex_transport import CODEX_EFFORTS,_prompt_message
from .context import RoleContext
from .dot_transport import DotAgentMailboxTransport,_schema_status
from .injection_guard import validate_output
from .transport import TransportResult,wire_schema_json

TEMPORAL_RESEARCH_ROLES = frozenset({
    ("model_design","TemporalResearchMethodProposal"), ("model_design","TemporalSearchTurn"),
    ("model_design","TemporalFreezeChoice"), ("pre_holdout_decision","TemporalFinalChoice"),
})
_METHOD = ("model_design","TemporalResearchMethodProposal")
_SEARCH = ("model_design","TemporalSearchTurn")
_FREEZE = ("model_design","TemporalFreezeChoice")
_FINAL = ("pre_holdout_decision","TemporalFinalChoice")
_SCOPE="temporal_research_only"
_MAX_RESPONSE_BYTES=64*1024
_URL=re.compile(r"(?i)\b(?:https?://|ftp://|file:|www\.)")


class DotTemporalResearchTransport:
    """One fresh bounded temporal research session, never an ordinary DEV role."""
    live=True
    def __init__(self,mailbox:Path,*,temporal_research_authority_sha256:str,model:str,
                 reasoning_effort:str,max_calls:int,max_seconds:float,max_response_bytes:int,
                 deadline_monotonic:float,cancelled=None):
        if (type(temporal_research_authority_sha256) is not str
                or not re.fullmatch(r"[a-f0-9]{64}",temporal_research_authority_sha256)
                or type(model) is not str or model.lower().startswith("sk-") or model.lower()=="codex-default"
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}",model)
                or type(reasoning_effort) is not str or reasoning_effort not in CODEX_EFFORTS
                or type(max_calls) is not int or not 1<=max_calls<=24
                or type(max_seconds) not in (float,int) or not math.isfinite(max_seconds) or not 0<max_seconds<=1800
                or type(max_response_bytes) is not int or not 1024<=max_response_bytes<=_MAX_RESPONSE_BYTES
                or type(deadline_monotonic) not in (float,int) or not math.isfinite(deadline_monotonic)
                or not monotonic()<deadline_monotonic<=monotonic()+max_seconds
                or (cancelled is not None and not callable(cancelled))):
            raise ValueError("Require exact temporal research pin and remaining original budget.")
        self._mailbox=Path(mailbox)
        self._mailbox.mkdir(mode=0o700,exist_ok=False)
        info=require_plain(self._mailbox)
        if not stat.S_ISDIR(info.st_mode) or (os.name!="nt" and info.st_mode&0o077):
            raise ValueError("Require fresh private temporal research mailbox.")
        self._authority,self._model,self._effort=temporal_research_authority_sha256,model,reasoning_effort
        self._max_calls,self._max_seconds,self._max_response_bytes=max_calls,max_seconds,max_response_bytes
        self._deadline,self._cancelled=deadline_monotonic,cancelled
        self._calls,self._terminal=0,False
        self._phase=0
        self._method_calls=0
        self._method_rejection=None
        self._active_context=None
        self._last=None
        self._seen=set()
        self._lock=Lock()

    @property
    def calls_consumed(self):return self._calls
    @property
    def remaining_calls(self):return 0 if self._terminal or monotonic()>=self._deadline else max(0,self._max_calls-self._calls)
    @property
    def remaining_seconds(self):return max(0.,self._deadline-monotonic())
    @property
    def method_rejection(self):return self._method_rejection

    def run_spec(self):
        return {"provider":"dot-temporal-research-mailbox","relay_scope":_SCOPE,
                "temporal_research_authority_sha256":self._authority,"model":self._model,"reasoning_effort":self._effort,
                "max_calls":self._max_calls,"max_seconds":self._max_seconds,"max_response_bytes":self._max_response_bytes,
                "provider_verified":False,"usage_available":False,"usage_accounting":"unknown",
                "source_access_authorized":False,"official_action_authorized":False,"cost":None}

    @staticmethod
    def accepts(context):
        if (type(context) is not RoleContext or (context.role,context.schema_name) not in TEMPORAL_RESEARCH_ROLES
                or type(context.messages) is not tuple or len(context.messages)!=2
                or tuple(item[0] for item in context.messages if type(item) is tuple and len(item)==2)!=("system","user")
                or any(type(item[1]) is not str for item in context.messages)
                or type(context.schema_json) is not str):
            return False
        try:
            return (type(_llm_json.loads(context.messages[1][1])) is dict
                    and type(_llm_json.loads(context.schema_json)) is dict
                    and len(json_bytes({"messages":context.messages,"schema":context.schema_json}))<=1_000_000)
        except (ValueError,TypeError,UnicodeError,RecursionError):
            return False

    def _is_app_dispatch(self,context,authority_pin):
        return self._active_context is context and authority_pin==self._authority

    def _record(self,folder,request_hash,relay_status,**observed):
        raw=json_bytes({"request_sha256":request_hash,"temporal_research_authority_sha256":self._authority,
            "relay_status":relay_status,"relay_scope":_SCOPE,"provider_verified":False,
            "provider_request_id":None,"actual_model":None,"input_tokens":None,"output_tokens":None,"cost":None,
            "official_action_authorized":False,"source_access_authorized":False,
            "provider_authenticated_authority":False,"research_action_authorized":False,
            "research_response_eligible":False,**observed})
        write_atomic_bytes(folder/"diagnostic.json",raw)
        return sha256(raw)

    def _verify(self,context,settlement,raw_output):
        ident,status,*pins=settlement
        if not re.fullmatch(r"[a-f0-9]{32}",ident):
            raise ValueError("Invalid temporal role settlement.")
        folder=self._mailbox/ident
        if not stat.S_ISDIR(require_plain(folder).st_mode):
            raise ValueError("Invalid temporal role folder.")
        files=(read_artifact_bytes(folder/"request.json",limit=2_000_000),
               read_artifact_bytes(folder/"response.json",limit=6*self._max_response_bytes+4096),
               read_artifact_bytes(folder/"diagnostic.json",limit=16384))
        if list(map(sha256,files))!=pins:
            raise ValueError("Temporal settled relay files changed.")
        prompt="\n\n".join(_prompt_message(role,text,context.schema_name) for role,text in context.messages)
        wire=wire_schema_json(context,prompt)
        body={"request_id":ident,"role":context.role,"schema_name":context.schema_name,
            "requested_model":self._model,"requested_effort":self._effort,"messages":[list(m) for m in context.messages],
            "schema_json":wire,"agent_message":prompt+"\n\n<output_schema>\n"+wire+"\n</output_schema>",
            "relay_scope":_SCOPE,"temporal_research_authority_sha256":self._authority}
        request_hash=sha256(json_bytes(body))
        request,response,diag=map(_llm_json.loads,files)
        if (type(response) is not dict or type(response.get("raw_response")) is not str
                or json_bytes(request)!=json_bytes({**body,"request_sha256":request_hash})):
            raise ValueError("Temporal relay does not bind exact app request.")
        answer=response["raw_response"]
        expected_diag={"request_sha256":request_hash,"temporal_research_authority_sha256":self._authority,
            "relay_status":"raw_response_received","relay_scope":_SCOPE,"provider_verified":False,
            "provider_request_id":None,"actual_model":None,"input_tokens":None,"output_tokens":None,"cost":None,
            "official_action_authorized":False,"source_access_authorized":False,
            "provider_authenticated_authority":False,"research_action_authorized":False,
            "research_response_eligible":status=="schema_valid","schema_status":status,"response_sha256":sha256(answer.encode())}
        if (not answer.strip() or len(answer.encode())>self._max_response_bytes
                or _schema_status(answer,wire)!=status
                or response!={"request_id":ident,"request_sha256":request_hash,"raw_response":answer}
                or json_bytes(diag)!=json_bytes(expected_diag)
                or (status=="schema_valid" and answer!=raw_output)):
            raise ValueError("Temporal settled reply differs from exact evidence.")
        if status!="schema_valid":
            # Only a technical malformed method response may be retried.
            # Never repeat a protected instruction, locator or body reference.
            if (context.role,context.schema_name)!=_METHOD or raw_output is not None or status not in {"invalid_json","schema_invalid"}:
                raise ValueError("Ineligible temporal role response.")
            try: content=_llm_json.loads(answer)
            except ValueError: content={"rejected_response":answer}
            validate_output(content,context.messages[0][1])
            if _URL.search(json_bytes(content).decode()):
                raise ValueError("Unexpected locator in temporal reply.")
        return files

    def relay_evidence(self,context,raw_output):
        """Exact latest settled private files only; verify again before use."""
        with self._lock:
            if self._last is None or self._last[0]!=context or (raw_output is None and self._method_rejection is None):
                raise ValueError("No matching temporal research evidence.")
            return self._verify(context,self._last[1],raw_output)

    def send(self,context):
        with self._lock:
            if (not self.accepts(context) or self._terminal or not self.remaining_calls
                    or (self._cancelled is not None and self._cancelled())):
                return TransportResult("unsupported")
            pair=(context.role,context.schema_name)
            reserve={_METHOD:3,_SEARCH:2,_FREEZE:1,_FINAL:0}[pair]
            # A method response may be retried only before Search; there is no
            # refreeze or second final-choice call.
            if ((self._method_rejection is not None and pair!=_METHOD)
                    or (pair==_METHOD and (self._phase!=0 or self._method_calls>=3))
                    or (pair==_SEARCH and (self._method_calls==0 or self._phase>1))
                    or (pair==_FREEZE and self._phase!=1)
                    or (pair==_FINAL and self._phase!=2)):
                self._terminal=True
                return TransportResult("unsupported")
            if self.remaining_calls<=reserve:return TransportResult("unsupported")
            context_sha=sha256(json_bytes({"role":context.role,"schema_name":context.schema_name,
                                         "messages":context.messages,"schema_json":context.schema_json}))
            if context_sha in self._seen:
                self._terminal=True
                return TransportResult("unsupported")
            self._seen.add(context_sha)
            self._method_rejection,self._last=None,None
            if pair==_METHOD:self._method_calls+=1
            elif pair==_SEARCH:self._phase=1
            elif pair==_FREEZE:self._phase=2
            else:self._phase=3
            self._calls+=1
            settlements=[]
            def capture(*values):settlements.append(values)
            self._active_context=context
            try:
                result=DotAgentMailboxTransport._exchange(self,context,timeout=self.remaining_seconds,
                    max_response_bytes=self._max_response_bytes,dev_action=True,cancelled=self._cancelled,
                    temporal_research_authority_sha256=self._authority,on_temporal_research_settlement=capture,
                    temporal_research_deadline_monotonic=self._deadline)
            finally:self._active_context=None
            if len(settlements)!=1:
                self._terminal=True
                return result
            status=settlements[0][1]
            try:
                if (result.status=="completed")!=(status=="schema_valid"):
                    raise ValueError("Temporal wire result mismatch.")
                self._verify(context,settlements[0],result.output)
            except (ValueError,TypeError,OSError,ArtifactIntegrityError,UnicodeError,RecursionError):
                self._terminal=True
                return TransportResult("rejected")
            self._last=(context,settlements[0])
            if status in {"invalid_json","schema_invalid"}:
                self._method_rejection=status
            elif pair==_FINAL:
                self._terminal=True
            return result
