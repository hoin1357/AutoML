"""Per-row input projection shared by official and inner predictions."""

import operator

import pandas as pd


_COMPARISONS = {
    "eq": operator.eq, "ne": operator.ne, "lt": operator.lt,
    "le": operator.le, "gt": operator.gt, "ge": operator.ge,
}


def slice_mask(values, *, op, value, slice_id):
    if op == "is_missing":
        return values.isna().to_numpy()
    try:
        matches = values.isin(value) if op == "in" else _COMPARISONS[op](values, value)
    except TypeError as exc:
        raise ValueError(f"Incompatible Search slice operands for {slice_id!r}.") from exc
    return (values.notna() & matches).fillna(False).to_numpy(dtype=bool)


def primary_slice_mask(frame, spec):
    """The supplied data frame must already have prediction-time visibility masks."""
    if spec["column"] not in frame:
        raise ValueError("Primary slice requires a visible predictor.")
    return slice_mask(frame[spec["column"]], op=spec["op"], value=spec.get("value"), slice_id=spec["slice_id"])


def prediction_columns(*, feature_cols=None, frame_columns=(), target_col=None, origin_col=None, group_col=None,
                       target_on_col=None, available_on_col=None, feature_available_on=None, hidden_cols=()):
    """Return the ordered columns exposed to prediction."""
    structural = tuple(col for col in (origin_col, group_col) if col is not None)
    publications = (feature_available_on or {}).values()
    hidden = {target_col, target_on_col, available_on_col, *publications, *hidden_cols} - {None, *structural}
    columns = frame_columns if feature_cols is None else dict.fromkeys((*feature_cols, *structural))
    return [col for col in columns if col not in hidden]


def prediction_views(
    frame, *, batches=(None,), feature_cols=None, target_col=None, origin_col=None, group_col=None,
    target_on_col=None, available_on_col=None, feature_available_on=None, hidden_cols=(),
):
    """Yield model inputs with per-origin publication masks and hidden clocks removed."""
    publication = feature_available_on or {}
    columns = prediction_columns(
        feature_cols=feature_cols, frame_columns=frame.columns, target_col=target_col, origin_col=origin_col,
        group_col=group_col, target_on_col=target_on_col, available_on_col=available_on_col,
        feature_available_on=publication, hidden_cols=hidden_cols,
    )
    projected = frame.loc[:, columns]
    clocks = {col: publication[col] for col in projected if col in publication and publication[col] in frame}
    masks = {}
    row_clock = available_on_col is not None and available_on_col in frame
    if origin_col is not None and origin_col in frame and (row_clock or clocks):
        origin = pd.to_datetime(frame[origin_col], utc=True, errors='raise', format='mixed')
        if origin.isna().any():
            raise ValueError('Prediction clocks must not be missing.')
        by_clock = {
            col: pd.to_datetime(frame[col], utc=True, errors='raise', format='mixed').le(origin)
            for col in {available_on_col, *clocks.values()} if col is not None and col in frame
        }
        row_ready = by_clock.get(available_on_col)
        for col in projected:
            if col in (origin_col, group_col):
                continue
            ready = by_clock.get(clocks.get(col))
            if row_ready is not None:
                ready = row_ready if ready is None else row_ready & ready
            if ready is not None and not ready.all():
                masks[col] = ready.to_numpy(dtype=bool, na_value=False)
    for positions in batches:
        visible = projected.copy() if positions is None else projected.iloc[positions].copy()
        for col, mask in masks.items():
            known = mask if positions is None else mask[positions]
            if not known.all():
                visible[col] = visible[col].where(known)
        yield visible
