"""Facts about the registered split; never choose a split or infer maturity."""

from .broker.capabilities import _column_name, reserved_identifier

DATED_INPUT_CONFLICT = "static_active_date_inputs"
DATE_SCOPE_UNRESOLVED = (
    "이미 일반 또는 그룹 나누기로 예약한 연구에서 승인한 입력에 실제 날짜가 들어 있어요. "
    "정식 평가나 학습은 시작하지 않았어요. 다음 연구에서 실제 결과 확정 시점과 시간순 검증 범위를 확인하거나, "
    "날짜 원본을 입력으로 쓰지 않는 다른 연구 범위를 명시적으로 합의하세요."
)
_STATIC = frozenset({"kfold", "group_kfold", "stratified_kfold"})


def dated_input_constraints(names, *, registered_mode=None):
    """Return only safe physical label hints and existing engine requirements."""
    visible = []
    for name in names:
        if not isinstance(name, str) or reserved_identifier(name):
            continue
        try:
            name = _column_name(name)
        except ValueError:
            continue
        if name not in visible:
            visible.append(name)
    if not visible:
        return {}
    limits = {
        "date_shaped_columns": visible,
        "active_date_values_require_split_mode": "chronological",
        "chronological_requires_known_outcome_timing": True,
    }
    if registered_mode is not None:
        limits["registered_split_mode"] = registered_mode
        limits["registered_split_cannot_change_in_current_study"] = True
    return limits


def has_fixed_dated_input_conflict(path, base, date_candidates):
    """Confirm an approved date-like value without opening any protected data."""
    if base.get("split_mode") not in _STATIC:
        return False
    fields = set(base.get("feature_cols") or ()).intersection(date_candidates)
    if not fields:
        return False
    import pandas as pd

    from .model_lab._referee_data import _contains_dates

    # Check only known candidate predictors, not outcomes or unapproved data.
    # The existing engine stays authoritative for date encodings not detected here.
    with pd.read_csv(path, usecols=sorted(fields), dtype="string", chunksize=32_768) as batches:
        return any(_contains_dates(batch, base["target_col"], active_columns=fields) for batch in batches)
