"""Documentary prebody approval and mechanical alias resolution. No data access.

An origin names a literal field on a literal original member, not a joined
alias. A role may name the output differently without changing its provenance.
The host's explicit allowlist never broadens by inspecting data or guessing a
numeric field from its name. Every approved origin must resolve exactly once.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import Field, model_validator

from harness.contracts.common import Contract, canonical_sha256
from .declarative_bundle_plan import (
    BundlePublisherDescriptor, Name, Selector, _descriptor, prepare_bundle_join, validate_bundle_feature_selection,
)
from .declarative_equivalence_plan import EquivalenceDescriptor, validate_equivalence_descriptor
from .declarative_limits import MAX_FEATURES


class BundleNumericOrigin(Contract):
    member: Selector
    column: Name


class BundleNativeMetadata(Contract):
    schema_version: Literal["bundle-native-metadata.v1"]
    publisher: BundlePublisherDescriptor
    numeric_origins: list[BundleNumericOrigin] = Field(min_length=1,max_length=MAX_FEATURES)

    @model_validator(mode="after")
    def original_numeric_fields(self):
        d = _descriptor(self.publisher)
        fact = d.fact.descriptor
        keys = {name for group in (*fact.documented_group_keys,*fact.documented_grain_keys) for name in group}
        def numeric(c):
            return c.role=="input" and c.data_type in ("integer","number") and "*" not in c.name and "?" not in c.name
        allowed = {(d.fact.member,c.name) for c in fact.columns if numeric(c) and c.name not in keys}
        for ref in d.lookups:
            allowed.update((ref.member,c.name) for c in ref.columns if numeric(c) and c.name in ref.eligible_attributes)
        origins = {(o.member,o.column) for o in self.numeric_origins}
        if len(origins)!=len(self.numeric_origins) or not origins <= allowed:
            raise ValueError("bundle_native_invalid_numeric_origin")
        # This route actually uses a lookup as an approved predictor source.
        if not any(member!=d.fact.member for member,column in origins):
            raise ValueError("bundle_native_no_lookup_origin")
        return self

    @property
    def descriptor_sha256(self):
        return canonical_sha256(self.model_dump(mode="json"))


@dataclass(frozen=True,slots=True)
class BundleFeatureOrigin:
    alias: str
    member: str
    column: str


def project_bundle_origins(metadata, plan, source_binding_sha256):
    """Return a prepared join, exact ordered origin mapping, and flat split metadata.

    Each lookup input must have been explicitly eligible under the original
    metadata. Join keys, other outcomes, and metadata cannot become model
    inputs through an alias. Unapproved fact fields retain their documentary
    role in the derived dictionary but are not admitted by its predictor scope.
    """
    if type(metadata) is not BundleNativeMetadata:
        raise ValueError("bundle_native_metadata_required")
    m = BundleNativeMetadata.model_validate(metadata.model_dump(mode="json"))
    join = prepare_bundle_join(m.publisher,plan)
    origins = [(o.member,o.column) for o in m.numeric_origins]
    fact = m.publisher.fact.member
    aliases = {(member,col):col for member,col in origins if member==fact}
    for step in plan.joins:
        for out in step.outputs:
            if "*" in out.alias or "?" in out.alias:
                raise ValueError("bundle_native_literal_alias")
            if out.role!="input":
                continue
            key = (step.lookup_member,out.column)
            if key not in origins or key in aliases:
                raise ValueError("bundle_native_ineligible_origin")
            aliases[key] = out.alias
    if set(aliases)!=set(origins):
        raise ValueError("bundle_native_unresolved_origin")
    lineage = tuple(BundleFeatureOrigin(aliases[(m,c)],m,c) for m,c in origins)
    fields = tuple(origin.alias for origin in lineage)
    flat = join.derived_descriptor
    validate_bundle_feature_selection(m.publisher,plan,fields,expected_prebody_sha256=join.prebody_sha256)
    d = EquivalenceDescriptor(schema_version="equivalence-descriptor.v1",publisher_descriptor_sha256=flat.descriptor_sha256,
            source_binding_sha256=source_binding_sha256,approved_predictor_cols=fields,
            comparison="exact_csv_lexical",scope="unseen_full_predictor_tuples_only")
    validate_equivalence_descriptor(publisher_descriptor=flat,descriptor=d,source_binding_sha256=source_binding_sha256,
                                    expected_descriptor_sha256=d.descriptor_sha256)
    return join,lineage,d
