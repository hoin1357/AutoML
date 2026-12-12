"""Classify source columns that cannot be used as decision inputs."""

import re


LABEL_COLUMN = re.compile(r"(?:^|[\W_])(?:target|label)(?:$|[\W_])", re.I)
_METADATA_ROLES = {"key", "identity", "identifier", "clock", "timestamp"}
_IDENTIFIER_TYPES = {"identifier", "uuid", "uniqueidentifier"}
_TIME_TYPE = re.compile(r"(?:timestamp|datetime)(?:tz|offset|64)?(?:$|[\s(\[])")
_NAME_PARTS = re.compile(r"(?<=[a-z\d])(?=[A-Z])|[\W_]+")
_CLOCK_NAME_ENDS = {
    ("created", "at"), ("updated", "at"), ("recorded", "at"), ("published", "at"),
    ("available", "at"), ("received", "at"), ("issued", "at"), ("loaded", "at"),
}
_EXCLUSIONS = {"key_or_clock", "after_outcome", "post_decision", "late_basis"}

_DECISION = r"(?:결정|판정|이탈|발신)"
_SNAPSHOT = r"(?:명단\s*확정\s*(?:시점|당시)|기준\s*시점|기준일\s*당시|스냅샷\s*기준)"
_CLOCK_DETAIL = r"(?:시각|이력|판본)"
_CLOCK_DETAIL_PARTICLE = r"[은는이가을를도]"
_CANNOT_CONFIRM = r"(?:(?:알|확인할)\s*수\s*없|확인\s*불가)"
PREDECISION_BASIS = re.compile(
    r"<=|≤|\b(?:as[- ]of|before|prior|previous|lagged|historical|no later than)\b|"
    r"이전|이하|이내|보다 먼저|전일|전날|마감 전|과거|"
    # A caveat about clock metadata does not by itself establish pre-decision availability.
    rf"(?:{_DECISION}\s*전(?=(?:에는?|엔|까지|부터|의)?(?![가-힣]))|{_SNAPSHOT})"
    rf"(?!\s*(?:에는?\s*|의\s*|으로\s*)?(?:조회\s*)?{_CLOCK_DETAIL}(?:\s*{_CLOCK_DETAIL})?"
    rf"{_CLOCK_DETAIL_PARTICLE}?\s*{_CANNOT_CONFIRM})|사전\s*(?:조회|확보|확인|속성)",
    re.IGNORECASE,
)
LATE_BASIS = re.compile(
    r"\b(?:not|never)\s+(?:available|known|released|published)\s+(?:[\w-]+\s+){0,3}(?:before|by)\b|"
    r"\b(?:available|known|released|published)\s+(?:only\s+)?after\s+(?:the\s+)?(?:decision|cutoff)\b|"
    rf"(?:{_DECISION}\s*전(?:에는?)?|{_SNAPSHOT}|사전)[^.!?\n]{{0,16}}"
    r"(?:(?:조회|확보)\s*불가|(?:조회|확보|사용)할\s*수\s*없|"
    # A missing timestamp, history, or edition does not make the value unavailable.
    rf"(?<!\s)(?<!{_CLOCK_DETAIL})(?<!{_CLOCK_DETAIL}{_CLOCK_DETAIL_PARTICLE})[ \t]*{_CANNOT_CONFIRM})|"
    rf"{_DECISION}\s*후\s*(?:에\s*)?만",
    re.IGNORECASE,
)


def source_metadata_columns(table):
    """Find key and clock names explicitly registered on a source table."""
    keys = table.get("key_columns")
    keys = keys if isinstance(keys, list) else ()
    return {
        *(name for name in keys if isinstance(name, str)),
        *(table[field] for field in ("available_at_column", "availability_column", "published_at_column")
          if isinstance(table.get(field), str)),
    }


def column_input_exclusion(name, record, *, metadata_columns=()):
    """Return a hard exclusion, leaving clock proof for the relevant workflow."""
    parts = tuple(part.casefold() for part in _NAME_PARTS.split(name) if part)
    data_type = str(record.get("data_type") or record.get("type") or record.get("dtype") or "")
    data_type = data_type.strip().casefold().removeprefix("nullable ")
    role = record.get("role")
    role = role.strip().casefold() if isinstance(role, str) else None
    profile = record.get("column_profile", record)
    if (name in metadata_columns or role in _METADATA_ROLES or data_type in _IDENTIFIER_TYPES
            or _TIME_TYPE.match(data_type) or parts[-1:] in {("id",), ("identifier",), ("uuid",), ("key",)}
            or "timestamp" in parts or parts[-2:] in _CLOCK_NAME_ENDS
            or isinstance(profile, dict) and profile.get("identifier_like") is True):
        return "key_or_clock"
    if record.get("available_before_decision") is False:
        return "post_decision"
    basis = record.get("availability_basis")
    if isinstance(basis, str) and LATE_BASIS.search(basis):
        return "late_basis"
    projected = record.get("input_exclusion")
    if isinstance(projected, str) and projected in _EXCLUSIONS:
        return projected
    if role == "outcome" or record.get("availability") == "after_outcome" or LABEL_COLUMN.search(name):
        return "after_outcome"
    return None
