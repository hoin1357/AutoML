import pandas as pd
import pytest

from harness.service_ontology.enrichment import build_enriched_asof_frame, enrich_ontology
from test_ontology_enrichment import MODERN, _ontology, _PublicHTTP, _reference


pytestmark = pytest.mark.local_contract


def _calendar(ontology, directory, fetcher):
    return enrich_ontology(ontology, directory, country="US", fetcher=fetcher, **MODERN)


def _no_fetch(url):
    pytest.fail(f"Invalid join reached fetch: {url}")


def _add_date_alias(ontology, name, availability):
    entity = ontology.entities[0]
    source = next(prop for prop in entity.properties if prop.name == "decision_day")
    entity.properties.append(source.model_copy(update={"name": name, "availability": availability}))


@pytest.mark.parametrize("mapping", ["explicit", "inferred", "country"])
def test_after_outcome_key_blocks_new_join_before_fetch(tmp_path, mapping):
    ref = _reference("public_holidays")
    if mapping == "inferred":
        ref.update(left_on=[], right_on=[])
    ontology = _ontology(ref)
    if mapping == "inferred":
        _add_date_alias(ontology, "target_date", "after_outcome")
    else:
        key = "country_code" if mapping == "country" else "decision_day"
        next(prop for prop in ontology.entities[0].properties if prop.name == key).availability = "after_outcome"

    result = _calendar(ontology, tmp_path, _no_fetch)
    blocked, = result.external_references
    assert blocked.status == "blocked"
    assert "after_outcome" in blocked.join_or_blocker
    assert not (tmp_path / "public_holidays.csv").exists()


def test_two_date_aliases_require_explicit_mapping(tmp_path):
    ontology = _ontology(_reference("public_holidays", left_on=[], right_on=[]))
    for alias in ("calendar_date", "target_date"):
        _add_date_alias(ontology, alias, "known_in_advance")
    blocked, = _calendar(ontology, tmp_path, _no_fetch).external_references
    assert blocked.status == "blocked"
    assert "explicit left_on and right_on" in blocked.join_or_blocker

    ref, = ontology.external_references
    ref.left_on, ref.right_on = ["target_date"], ["calendar_date"]
    joined, = _calendar(ontology, tmp_path, _PublicHTTP()).external_references
    assert joined.status == "joined"
    assert joined.left_on == ["target_date", "country_code"]


def test_receipt_reuse_and_asof_recheck_current_left_key_availability(tmp_path):
    joined = _calendar(_ontology(_reference("public_holidays")), tmp_path, _PublicHTTP())
    assert joined.external_references[0].status == "joined"
    entity = next(entity for entity in joined.entities if entity.entity_id == "decision")
    next(prop for prop in entity.properties if prop.name == "decision_day").availability = "after_outcome"

    with pytest.raises(ValueError, match="decision_day.*after_outcome"):
        build_enriched_asof_frame(pd.DataFrame(), joined, tmp_path)
    blocked, = enrich_ontology(joined, tmp_path, offline=True, fetcher=_no_fetch).external_references
    assert blocked.status == "blocked"
    assert "after_outcome" in blocked.join_or_blocker
