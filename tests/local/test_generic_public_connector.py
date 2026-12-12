import hashlib
import json
from urllib.error import HTTPError

import pytest

from harness.service_ontology._generic_public import GenericPublicError, resolve_generic
from harness.service_ontology.catalog import ExternalReference, GenericPublicParameters, PublicParameters


DATA = "https://statistics.example.org/weekly.csv"
CATALOG = "https://catalog.example.org/index.json"
CSV = b"effective_date,published_at,visitors\n2026-10-01,2026-10-02T09:00:00+09:00,35\n"


def _ref(url=DATA, **kwargs):
    return ExternalReference(
        reference_id="test-source", name="Weekly statistics", url=url, status="candidate",
        rationale="Predict demand using published public statistics", join_or_blocker="Check publication time",
        connector="generic_public_table", **kwargs,
    )


def _params(**kwargs):
    license_name = kwargs.pop("license", "CC BY 4.0")
    return PublicParameters(generic=GenericPublicParameters(license=license_name, **kwargs))


def _manifest(**kwargs):
    dataset = {
        "id": "weekly", "name": "Weekly statistics", "aliases": ["Alternate Series"],
        "url": DATA, "free": True, "requires_auth": False, "data_format": "csv", "license": "CC BY 4.0",
        **kwargs,
    }
    return json.dumps({"datasets": [dataset]}).encode()


def test_direct_csv_resolves_publication_schema_and_hashes():
    params, spec = resolve_generic(_ref(), _params(), {DATA: CSV}.__getitem__)
    assert params.generic.published_at_column == "published_at"
    assert params.generic.effective_at_column == "effective_date"
    assert spec.join_key_cols == ("effective_date",)
    assert spec.feature_cols == ("visitors",)
    dataset = spec.fetch(None, None)
    assert len(dataset.rows) == 1
    assert dataset.rows[0]["visitors"] == 35
    response = dataset.sources[0]
    assert response.url == DATA
    assert response.sha256 == hashlib.sha256(CSV).hexdigest()
    assert response.request_sha256 == hashlib.sha256(DATA.encode()).hexdigest()


def test_manifest_preserves_data_and_catalog_receipts_for_custom_release_clock():
    csv = CSV.replace(b"published_at", b"retrievable_since")
    manifest = _manifest(published_at_column="retrievable_since")
    responses = {CATALOG: manifest, DATA: csv}
    params, spec = resolve_generic(_ref(CATALOG), _params(data_format="catalog", dataset_id="weekly"),
                                   responses.__getitem__)
    assert params.generic.catalog_url == CATALOG
    dataset = spec.fetch(None, None)
    assert [item.url for item in dataset.sources] == [DATA, CATALOG]
    assert dataset.sources[1].sha256 == hashlib.sha256(manifest).hexdigest()
    assert params.generic.published_at_column == "retrievable_since"
    assert "weekly" in dataset.publication_evidence


def test_nested_public_json_license_and_rows():
    url = "https://statistics.example.org/api/v1/counts"
    result = {
        "license": "CC0", "results": [
            {"date": "2026-10-01", "publication_time": "2026-10-01T09:00:00Z", "value": 71.2},
        ],
    }
    params, spec = resolve_generic(_ref(url), _params(license=None), lambda _url: json.dumps(result).encode())
    assert params.generic.license == "CC0"
    assert params.generic.data_format == "json"
    assert spec.fetch(None, None).rows[0]["value"] == 71.2


def test_csv_types_numeric_features_but_preserves_identifiers_and_mixed_columns():
    csv = (
        b"effective_date,published_at,station_code,report_id,visitors,ratio,category\n"
        b"2026-10-01,2026-10-02T09:00:00+09:00,001,17,35,4.7,02\n"
        b"2026-10-02,2026-10-03T09:00:00+09:00,002,18,42,4,unknown\n"
    )
    params = _params(join_key_columns=["station_code"], feature_columns=["report_id", "visitors", "ratio", "category"])
    _, spec = resolve_generic(_ref(), params, lambda _url: csv)
    first, second = spec.fetch(None, None).rows
    assert (first["station_code"], first["report_id"], first["category"]) == ("001", "17", "02")
    assert type(first["visitors"]) is int and first["visitors"] == 35
    assert type(second["ratio"]) is float and second["ratio"] == 4.0


@pytest.mark.parametrize("clock", ["observation_timestamp", "updated_at", "retrieved_at"])
def test_nonpublication_mapping_cannot_authorize_join(clock):
    source = CSV.replace(b"published_at", clock.encode())
    with pytest.raises(GenericPublicError, match="No verified publication clock"):
        resolve_generic(_ref(), _params(published_at_column=clock), lambda _url: source)
    with pytest.raises(GenericPublicError, match="No verified publication clock"):
        responses = {CATALOG: _manifest(published_at_column=clock), DATA: source}
        resolve_generic(_ref(CATALOG), _params(data_format="catalog"), responses.__getitem__)


def test_rejects_naive_clock_and_future_effective_partial_join():
    naive = CSV.replace(b"+09:00", b"")
    with pytest.raises(GenericPublicError, match="timezone-aware"):
        resolve_generic(_ref(), _params(), lambda _url: naive)
    with pytest.raises(GenericPublicError, match="must join on its effective date"):
        resolve_generic(_ref(), _params(availability_basis="known_in_advance", join_key_columns=[]), lambda _url: CSV)


def test_catalog_rejected_alias_is_checked_before_data_request():
    seen = []

    def fetch(url):
        seen.append(url)
        return {CATALOG: _manifest()}[url]

    def reject(names):
        if "Alternate Series" in names:
            raise PermissionError("rejected")

    with pytest.raises(PermissionError, match="rejected"):
        resolve_generic(_ref(CATALOG), _params(data_format="catalog"), fetch, reject_source=reject)
    assert seen == [CATALOG]


@pytest.mark.parametrize(("access", "category"), [
    ("credentials", "external_api_credentials"),
    ("internal", "internal_snapshot"),
    ("stream", "realtime_stream"),
])
def test_declared_operator_sources_are_sent_directly_to_operator(access, category):
    with pytest.raises(GenericPublicError) as failure:
        resolve_generic(_ref(), _params(access=access), {}.__getitem__)
    assert failure.value.data_category == category


@pytest.mark.parametrize("access", [[], {"source": "test"}, "unknown"])
def test_malformed_catalog_access_stops_at_catalog(access):
    with pytest.raises(GenericPublicError, match="unsupported access"):
        resolve_generic(_ref(CATALOG), _params(data_format="catalog"),
                        {CATALOG: _manifest(access=access)}.__getitem__)


@pytest.mark.parametrize("status", [401, 403])
def test_auth_http_status_creates_credentials_category(status):
    def fetch(url):
        raise HTTPError(url, status, "credentials", {}, None)

    with pytest.raises(GenericPublicError) as failure:
        resolve_generic(_ref(), _params(), fetch)
    assert failure.value.data_category == "external_api_credentials"
    assert failure.value.status_code == status


@pytest.mark.parametrize(("body", "category"), [
    (b"<html><title>Sign in</title></html>", "external_api_credentials"),
    (b"event: new\ndata: 123\n", "realtime_stream"),
    (b"<html><title>Data portal</title></html>", "historical_archive"),
    (b"effective_date,visitors\n2026-10-01,35\n", "historical_archive"),
])
def test_unusable_source_has_specific_provisioning_category(body, category):
    with pytest.raises(GenericPublicError) as failure:
        resolve_generic(_ref(), _params(), lambda _url: body)
    assert failure.value.data_category == category
