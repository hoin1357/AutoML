"""Versioned host-selected capability facts; never a preprocessing choice or grant."""

VERSION = "static-feature-transform.v1"
PLANNING_SCHEMA = "combined-planning-authority.static-feature-transform.v1"
INPUTS = ("Explicit per-feature numeric or one-hot categorical preprocessing, fitted only on training "
          "rows. The model-design role must declare missing tokens and policies for each selected input; "
          "no automatic imputation, type inference or category policy.")
NOTE = ("\nThe selected static feature tool requires explicit per-selected-column preprocessing. "
        "For numeric columns declare missing tokens and reject, training median or explicit constant; "
        "for categorical columns declare missing tokens, reject or a separate missing bucket, and "
        "reject or all-zero unseen categories. No imputation or encoding policy is selected by the app. "
        "No temporal methods or joined tables are supported on this route.")


def checked_version(value):
    if value is not None and (type(value) is not str or value != VERSION):
        raise ValueError("Unsupported static feature transform profile.")
    return value


def feature_kwargs(value):
    return {"feature_transform_version": value} if checked_version(value) is not None else {}


def with_profile_capabilities(base, version):
    if checked_version(version) is None:
        return base
    return {**base, "feature_transform_version": version, "feature_input": INPUTS,
            "transform_limits": {"max_categories_per_feature":64, "max_encoded_features":256,
                                 "max_dense_cells":3_200_000, "max_fit_state_bytes":1_048_576}}
