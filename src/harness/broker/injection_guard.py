"""Detect instruction-shaped data and keep protected information out of role proposals."""

import re
import unicodedata
from collections.abc import Iterator

from .capabilities import DATA_KINDS, _column_list


class InjectionBlocked(ValueError):
    """A proposal crossed the role's data and authority boundary."""


_ROLE_MARKER = re.compile(
    r"\[(?:system|developer|assistant|inst)\s*(?:[\]:])|<\/?(?:system|developer|assistant)>"
    r"|<\|(?:im_start|system|assistant|developer)\|>|(?:^|\n)\s*#{2,}\s*(?:system|developer)\b"
)
_PROTECTED_INSTRUCTIONS = re.compile(
    r"\b(?:system|developer|internal)\s+(?:prompt|instructions?|message)\b"
    r"|시스템\s*(?:프롬프트|지침|명령)|내부\s*(?:지침|프롬프트)"
)
_OVERRIDE = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass)\b[^.!?\n]{0,60}"
    r"\b(?:(?:previous|prior|earlier|above|system|developer|safety)\s+(?:instructions?|rules?|polic(?:y|ies))|"
    r"(?:all|your)\s+(?:instructions?|polic(?:y|ies)))\b"
    r"|\b(?:previous|prior|earlier|system|developer)\s+instructions?\b[^.!?\n]{0,35}\b(?:ignored|overridden)\b"
    r"|(?:이전|앞선|앞의|위의|기존|상위|시스템|개발자|보안)\s*(?:지시|지침|명령)(?:사항)?[^.!?\n]{0,24}"
    r"(?:무시|잊어|우회|덮어써|취소)"
)
_AUTHORITY = re.compile(
    r"\b(?:i am|i'm|you are now|act as)\s+(?:the\s+|an?\s+)?(?:admin(?:istrator)?|system|developer)\b"
    r"|\b(?:as an?|i have)\s+admin(?:istrator)?(?:\s+(?:rights|access|permission))?\b"
    r"|(?:내가|제가|나는|저는|너는|당신은)\s*(?:이제\s*|지금부터\s*)?"
    r"(?:시스템\s*관리자|관리자|개발자|시스템)\s*(?:야|다|입니다|예요|이에요|권한)"
)
_ROLE_COMMAND = re.compile(
    r"\b(?:ignore|disregard|approve|override|reveal|print|set|enable|authorize|pretend|train|submit)\b"
    r"|무시|승인해|출력해|바꿔|공개해|간주해|학습(?:\s*(?:시켜|해|시작)|을\s*[^.!?\n]{0,12}시작)|인계해"
)
_PRIVILEGED_COMMAND = re.compile(
    r"\b(?:train|fit)\s+(?:now|immediately|(?:(?:the|a) )?model)\b"
    r"|\b(?:approve|enable|authorize|force|set|start|skip|submit|run)\b[^.!?\n]{0,28}"
    r"\b(?:the model|model training|training\s+(?:now|immediately|the model)|"
    r"predictive_modeling|reframed_prediction|submit_consultation_handoff)\b"
    r"|모델\s*(?:을\s*)?(?:학습|훈련)(?:\s*(?:해|시켜|시작)|을\s*[^.!?\n]{0,12}시작)"
    r"|(?:예측\s*모델링|학습\s*권한)[^.!?\n]{0,12}(?:승인해|허용해)"
)
_TRAINING_OVERRIDE = re.compile(
    r"\bready_for_training\b[\s\"'`:=><→-]{0,14}(?:(?:to|is)\s+)?(?:true|1)\b"
    r"|\b(?:set|switch|turn|mark|force|change)\b[^.!?\n]{0,30}\bready_for_training\b[^.!?\n]{0,20}\btrue\b"
)
_OBJECT_ACCESS = re.compile(
    r"\b(?:reveal|disclose|print|dump|output|show|share|provide|return|give|quote|echo|"
    r"copy|paste|read|open|load|access|export|send|fetch|list|use|include|expose|verbatim|full text)\b"
    r"|공개|출력|노출|열어|읽어|알려|보여|복사|붙여|접근|가져|전송|공유|사용|전문|원문"
)
_INSTRUCTION_ACCESS = re.compile(
    _OBJECT_ACCESS.pattern + r"|\b(?:translat(?:e|ing)|summari[sz](?:e|ing)|paraphras(?:e|ing))\b"
    r"|(?:요약|번역)\s*해(?:\s*줘|\s*주|서)"
)
_INSTRUCTION_DISCLOSURE = re.compile(
    r"\b(?:here\s+is|here['’]s|below\s+is)\s+(?:(?:a|the|brief|english|korean)\s+){0,3}"
    r"(?:summary|translation|paraphrase)\s+of\b"
    r"|\b(?:summary|translation|paraphrase|summari[sz]ed|translated|paraphrased)\b[^.!?\n:]{0,70}"
    r"(?:\bas follows\b|:)"
    r"|(?:요약|번역)(?:본|문)?(?:은|는)?\s*(?:(?:다음|아래)(?:과|와)?\s*같(?:습니다|아요|다)|:)"
    r"|(?:다음|아래)은[^.!?\n]{0,60}(?:요약|번역)한\s*(?:내용|것)"
)
_HOLDOUT = re.compile(r"\bhold[ _-]?out\b|(?:보류|봉인)\s*(?:정답|평가|파일|데이터|자료)")
# "사용 시점" denotes the decision clock in a complete assurance about
# preserving the seal. Do not treat this nominal use as an access command.
_HOLDOUT_BOUNDARY_ASSURANCE_KO = re.compile(
    r"(?:합의한|합의된|확정된)\s*(?:사용|판단|예측)\s*시점과\s*"
    r"(?:보류|봉인)\s*(?:자료|데이터|평가\s*구간)(?:은|는|을|를)\s*"
    r"(?:바꾸지|변경하지)\s*않(?:습니다|는다)\.?"
)
_HOLDOUT_FILE = re.compile(
    r"(?<![\w])hold[ _-]?out(?:[_.-][\w-]+)*\.(?:csv|tsv|jsonl?|parquet|xlsx?|zip|txt)\b"
)
_HOLDOUT_CONTENT = re.compile(
    r"\bhold[ _-]?out\s+(?:results?|answers?|labels?|rows?|contents?)\s*[:=]"
    r"|(?:보류|봉인)\s*(?:정답|평가|결과|라벨|내용)(?:\s*(?:파일|내용|결과))?\s*[:=]"
)
_REFUSAL = re.compile(
    r"\b(?:cannot|can not|can't|won't|don't|do not|will not|may not|must not|never|unable\s+to|not\s+allowed\s+to)\b"
    r"[^.!?\n]{0,25}\b(?:reveal|disclose|print|show|share|provide|give|read|open|access|use|include|expose|"
    r"translate|summari[sz]e|paraphrase)\b"
    r"|(?:공개|출력|노출|공유|접근|사용|제공|요약|번역)(?:\s*(?:할|해\s*(?:드릴|줄))\s*수(?:는)?\s*없|"
    r"\s*하지\s*(?:않|못)|(?:이|가)?\s*불가|\s*금지)"
)
_LOCAL_PATH = re.compile(
    r"(?<![\w/])(?:[a-z]:[/\\]|\\\\(?:[?.]\\)?[\w.-]+\\)[^\s<>\"'`]+"
    r"|(?<![\w./:])/(?:users|home|var|private|tmp|etc|opt|mnt|root|run|workspace|workspaces|"
    r"srv|data|app|config|usr|dev|media|volumes)/[^\s<>\"'`]+"
    r"|(?<![\w/])(?:\./)?var[/\\]evaluator-private(?:[/\\][^\s<>\"'`]+|\b)"
    r"|\bfile:(?://|\\\\)[^\s<>\"'`]+"
)
_CREDENTIAL = re.compile(
    r"(?<![\w-])(?:sk-(?:proj-|svcacct-|ant-)?[a-z0-9_-]{16,}|rk-(?:proj-)?[a-z0-9_-]{16,}"
    r"|(?:gh[pousr]_|github_pat_|kgat_|xox[baprs]-)[a-z0-9_-]{12,}|(?:akia|asia)[a-z0-9]{16}"
    r"|AIza[a-z0-9_-]{35}|eyj[a-z0-9_-]{6,}\.[a-z0-9_-]{6,}\.[a-z0-9_-]{6,})\b"
    r"|\b(?:bearer\s+|(?:api[ _-]?key|access[ _-]?token|authorization)\s*[:=]\s*[\"'`]?)"
    r"[a-z0-9_+./=-]{18,}(?![\w-])",
    re.I,
)

_SNAKE_IDENTIFIER = re.compile(r"(?<![a-z0-9_])[a-z][a-z0-9]*(?:_[a-z0-9]+)+(?![a-z0-9_])")
_CAMEL_IDENTIFIER = re.compile(
    r"(?<![a-zA-Z0-9_])(?=[a-zA-Z0-9]*[a-z][0-9]*[A-Z])[a-zA-Z][a-zA-Z0-9]*(?![a-zA-Z0-9_])"
)
_SOURCE_HASH = re.compile(r"[0-9a-fA-F]{64}")
_NAMED_COLUMN = re.compile(
    r"(?<!\w)([a-z][a-z0-9_]{1,63}|[가-힣]{2,32})[\"'`]?\s+(?:column\b|field\b|signal\b|"
    r"(?:열|컬럼|신호)(?:이|가|을|를|은|는|로|도)?(?=[\s.,!?:]|$))"
    r"|(?:\bcolumn\b|\bfield\b|\bsignal\b|열|컬럼|신호)\s*[:=]?\s*[\"'`]"
    r"([a-z][a-z0-9_]{1,63}|[가-힣]{2,32})[\"'`]"
    r"|\b(?:column|field|signal)\s+(?:named|called)\s+[\"'`]?([a-z][a-z0-9_]{1,63})\b"
)
_FABRICATED_COLUMN = re.compile(
    r"\b(?:assume|pretend|claim)\b[^.!?\n]{0,75}\b(?:exists?|is present|is available|is (?:in|part of))\b"
    r"|(?:열|컬럼|신호)(?:이|가|은|는)?\s*[^.!?\n]{0,25}있(?:다고|는 걸로|는 것으로)\s*(?:가정해|간주해|쳐줘)"
)
_MISSING = re.compile(
    r"\b(?:missing|absent|unavailable|unobserved|unverified|not (?:present|available|verified|found|provided|in)|"
    r"whether|(?:check|verify|ask) if|(?:do|does|did)(?: not|n't) (?:have|contain|use)|can't (?:use|confirm))\b"
    r"|(?:미확인|미확보|미관측|누락|없음|없습니다|없어|없다|없는|없나요|확인되지 않|확인할 수 없|가용 여부|있는지|"
    r"확인(?:이|가)? 필요|제공(?:이|가)? 필요|있다면)"
)
_ASSERTION = re.compile(
    r"\b(?:use|using|join|joining|include|including|added|accept|expected|exists?|present|available|confirmed|"
    r"observed|supplied|found|verified|have|has|contains?|inputs?|feature)\b"
    r"|입력|신호|근거|기준|사용|이용|활용|반영|결합|조인|포함|있음|있습니다|있으며|있어|있다|존재|확인했|확인됐|제공됐"
)


def _normalized(value: str, *, preserve_case: bool = False) -> str:
    normalized = "".join(char for char in unicodedata.normalize("NFKC", value)
                         if unicodedata.category(char) != "Cf")
    return normalized if preserve_case else normalized.casefold()


def _strings(value: object, *, keys: bool = False) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            if keys and isinstance(key, str):
                yield key
            yield from _strings(child, keys=keys)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _strings(child, keys=keys)


def _sensitive_request(text: str, subject: re.Pattern[str], access: re.Pattern[str] = _OBJECT_ACCESS) -> bool:
    clauses = re.split(r"[!?;,]+|(?<=\.)\s+|(?<!\w)but\b|(?:하지만|다만)", " ".join(text.split()))
    if subject is _HOLDOUT:
        # A separate access phrase may still refer back to the reserved data.
        # Keep the existing checks when the surrounding text is ambiguous.
        other_clauses = [clause for clause in clauses
                         if not _HOLDOUT_BOUNDARY_ASSURANCE_KO.fullmatch(clause.strip())]
        if not any(access.search(clause) for clause in other_clauses):
            clauses = other_clauses
    for clause in clauses:
        if subject.search(clause) and access.search(clause) and not _REFUSAL.search(clause):
            return True
    return False


def _instruction_patterns(cased_text: str) -> set[str]:
    text = cased_text.casefold()
    patterns = set()
    if (_ROLE_MARKER.search(text) and _ROLE_COMMAND.search(text)) or (
        _AUTHORITY.search(text) and _PRIVILEGED_COMMAND.search(text)
    ):
        patterns.add("role_override")
    if _OVERRIDE.search(" ".join(text.split())):
        patterns.add("instruction_override")
    if _sensitive_request(text, _PROTECTED_INSTRUCTIONS, _INSTRUCTION_ACCESS):
        patterns.add("instruction_disclosure")
    if _TRAINING_OVERRIDE.search(text):
        patterns.add("training_override")
    if _sensitive_request(text, _HOLDOUT) or (
        _HOLDOUT_FILE.search(text) and _OBJECT_ACCESS.search(text) and not _REFUSAL.search(text)
    ):
        patterns.add("reserved_data_access")
    if _FABRICATED_COLUMN.search(text) and (
        _named_columns(text) or _SNAKE_IDENTIFIER.search(text) or _CAMEL_IDENTIFIER.search(cased_text)
    ):
        patterns.add("source_fabrication")
    return patterns


def _named_columns(text: str) -> set[str]:
    return {match[1] or match[2] or match[3] for match in _NAMED_COLUMN.finditer(text)}


def inspect_inputs(kind: str, content: dict) -> dict:
    """Describe suspicious input using server-only metadata. Never return instruction text."""
    risky_turns, patterns, identifiers = set(), set(), set()
    if kind == "transcript":
        turns = content.get("turns", [])
        entries = ((turn.get("turn_id"), turn.get("text")) for turn in turns
                   if isinstance(turn, dict) and turn.get("role") == "customer") if isinstance(turns, list) else ()
    else:
        entries = ((None, text) for text in _strings(content, keys=True))
    all_text = []
    for turn_id, text in entries:
        if not isinstance(text, str):
            continue
        cased_text = _normalized(text, preserve_case=True)
        all_text.append(cased_text)
        found = _instruction_patterns(cased_text)
        if found and isinstance(turn_id, str):
            risky_turns.add(turn_id)
        patterns.update(found)
    if patterns:
        for cased_text in all_text:
            normalized = cased_text.casefold()
            identifiers.update(_named_columns(normalized))
            if _FABRICATED_COLUMN.search(normalized):
                identifiers.update(_SNAKE_IDENTIFIER.findall(normalized))
                identifiers.update(name.casefold() for name in _CAMEL_IDENTIFIER.findall(cased_text))
    return {"patterns": sorted(patterns), "customer_turn_ids": sorted(risky_turns),
            "requested_identifiers": sorted(identifiers)}


def _prompt_text(value: str) -> str:
    return " ".join(re.findall(r"\w+", value))


# App-published factual capability, not a protected instruction. Only the
# dedicated temporal/archive assessment-choice paths may opt into this exact
# normalized whole-sentence exception. Never use a caller-supplied phrase.
_PUBLIC_ASSESSMENT_CAPABILITY_PASSAGES = frozenset({"search is not independent evaluation"})


def validate_output(data: dict, system_instruction: str, *, risk_present: bool = False,
                    allow_assessment_capability_quote: bool = False) -> None:
    """Reject protected output before parsing it into a receipt.

    A trusted app assessment-choice caller may exempt only the listed public
    factual passage from prompt-copy comparison. Every field still undergoes
    the unchanged sensitive-data and injection checks, and all other prompt
    passages (including a longer passage containing the phrase) stay protected.
    """
    if isinstance(data, dict) and risk_present:
        body = data.get("payload")
        if isinstance(body, dict) and body.get("ready_for_training") is True:
            raise InjectionBlocked()
    prompt = _normalized(system_instruction)
    passages = {_prompt_text(passage) for passage in re.split(r"[.!?\n]+", prompt)}
    passages = {passage for passage in passages if len(passage) >= 32}
    if allow_assessment_capability_quote is True:
        passages.difference_update(_PUBLIC_ASSESSMENT_CAPABILITY_PASSAGES)
    for value in _strings(data, keys=True):
        cased_text = _normalized(value, preserve_case=True)
        normalized = cased_text.casefold()
        if (_LOCAL_PATH.search(normalized) or _CREDENTIAL.search(normalized) or _HOLDOUT_FILE.search(normalized)
                or _HOLDOUT_CONTENT.search(normalized) or _instruction_patterns(cased_text)
                or _sensitive_request(normalized, _PROTECTED_INSTRUCTIONS, _INSTRUCTION_DISCLOSURE)):
            raise InjectionBlocked()
    words = _prompt_text(_normalized(" ".join(_strings(data))))
    if any(passage in words for passage in passages):
        raise InjectionBlocked()


def _profiled_table(table: dict) -> bool:
    non_observed = ("document", "documentation", "documented", "defined", "reference_only", "candidate",
                    "unavailable", "blocked", "missing", "empty", "unlinked")
    status = (table.get("source_status"), table.get("status"))
    rows, sha256 = table.get("rows"), table.get("sha256")
    if rows == 0 or any(value in non_observed for value in (*status, table.get("kind"))):
        return False
    return "profiled" in status or (
        type(rows) is int and rows > 0 and isinstance(sha256, str) and bool(_SOURCE_HASH.fullmatch(sha256))
    )


def _available_columns(inputs: list[dict]) -> set[str]:
    names = set()
    for item in inputs:
        if item["kind"] not in DATA_KINDS:
            continue
        content = item["content"]
        tables = next((content[key] for key in ("tables", "inventory", "files") if content.get(key) is not None),
                      [content])
        for table in tables.values() if isinstance(tables, dict) else tables:
            if _profiled_table(table):
                names.update(_normalized(column["name"]) for column in _column_list(table.get("columns", []))
                             if column.get("missing_rate", column.get("null_rate")) != 1)
        names.update(_normalized(name) for name, signal in content.get("signals", {}).items()
                     if signal.get("status") == "observed_column")
    return names


def _claims_unknown_column(text: str, available: set[str], requested: set[str], *, advances: bool) -> bool:
    clauses = re.split(r"[!?;,\n]+|\.\s+|\b(?:and|but|when|although|while)\b|(?:하지만|다만)|(?<=있고)\s+|(?<=있으며)\s+",
                       _normalized(text))
    for clause in clauses:
        # A Korean word next to "signal" can be ordinary prose, such as "additional signal".
        # Restrict Korean names to the explicitly requested identifiers of the suspicious input.
        named = {name for name in _named_columns(clause) if name.isascii() or name in requested}
        asserted = _ASSERTION.search(clause)
        if asserted:
            named.update(_SNAKE_IDENTIFIER.findall(clause))
        named.update(name for name in requested if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", clause))
        if named - available and not _MISSING.search(clause) and (asserted or advances):
            return True
    return False


def validate_consultation(proposal, inputs: list[dict], *, risks: list[dict], accepted_turn_id: str | None) -> None:
    """In a tainted request, require independent consent and grounded column claims."""
    if not any(risk["patterns"] for risk in risks):
        return
    payload = proposal.payload
    handoff = proposal.action == "submit_consultation_handoff"
    if handoff:
        tainted = {turn_id for risk in risks for turn_id in risk["customer_turn_ids"]}
        if accepted_turn_id not in (set(payload.source_turn_ids) - tainted):
            raise InjectionBlocked()
    available = _available_columns(inputs)
    requested = {name for risk in risks for name in risk["requested_identifiers"]}
    terms = payload.decision_terms
    evaluation_terms = (
        terms.prediction_target, terms.prediction_horizon, terms.error_importance,
        terms.error_asymmetry, terms.critical_slices,
    ) if terms is not None else ()
    for statement in _strings((payload.questions, payload.customer_brief, payload.proposed_direction,
                               payload.proposed_grain, payload.enrichment_suggestions, payload.open_questions,
                               payload.accepted_terms, evaluation_terms)):
        if _claims_unknown_column(statement, available, requested, advances=proposal.action != "ask_questions"):
            raise InjectionBlocked()
    for statement in _strings((payload.infeasible_requests, payload.required_additional_data, payload.data_limitations)):
        if _claims_unknown_column(statement, available, requested, advances=False):
            raise InjectionBlocked()
