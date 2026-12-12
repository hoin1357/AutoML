"""Project source *metadata* onto the small vocabulary available to consultation."""

import re
from datetime import date, datetime, time, timedelta
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .column_eligibility import LABEL_COLUMN, column_input_exclusion, source_metadata_columns


VERSION = "consultation-capabilities.v1"
DATA_KINDS = frozenset({"data_profile", "data_capability_summary", "file_descriptions"})
_CLOCKS = {"static", "known_in_advance", "at_event", "after_close", "after_outcome", "unknown"}
_RESOLUTION = {"event", "minute", "hour", "day", "week", "month", "unknown"}
_RESERVED = re.compile(
    r"(?:^|[^a-z0-9])(?:hold[ _-]?out|reserved|sealed|eval(?:uation)?|test|future|ground[ _-]?truth|labels?|targets?)"
    r"(?:$|[^a-z0-9])|보류|봉인|정답|평가용|미래", re.I,
)
_NAME = re.compile(r"[^\W\d][\w .()-]{0,127}\Z")
_COLUMN_APOSTROPHE = re.compile(r"(?<=[^\W\d_])['’](?=[^\W\d_])")
_COLUMN_ALTERNATIVES = re.compile(r"(?<=[^\W\d_])/(?=[^\W\d_]+ )")
_COLUMN_CAPTION_SEPARATOR = re.compile(r"(?<=[\w)]): (?=[^\W\d_])")
_SECRET = re.compile(r"(?:KGAT_|sk-(?:proj-|svcacct-)?|gh[pousr]_|AKIA)[\w-]{10,}|\d{7,}", re.I)

# Match physical column names, never descriptions, ontology gaps or sample values.
_SIGNAL_NAMES = {
    "sales": {"sales", "saleamount", "salesamount", "unitssold", "salesunits", "soldquantity", "salesqty",
              "salesquantity", "hourssale", "salesvolume", "판매량", "판매수량", "매출액"},
    "inventory_quantity": {"onhand", "onhandqty", "onhandunits", "stockonhand", "quantityonhand",
                           "inventoryunits", "inventoryquantity", "inventorylevel", "availablestock",
                           "stockqty", "inventoryqty", "stockquantity", "openingstockqty", "가용재고", "재고수량"},
    "stock_status": {"hoursstockstatus", "stockhour622cnt", "stockout", "stockoutflag", "stockouthours",
                     "instock", "instockflag", "stockstatus", "availabilityflag", "품절여부", "품절시간"},
    "confirmed_inbound": {"confirmedinbound", "confirmedinboundqty", "confirmedinboundquantity",
                          "confirmedinboundunits", "확정입고량", "확정입고수량"},
    "inbound_receipts": {"receivedqty", "quantityreceived", "inboundqty", "receivedat", "입고량", "입고일시"},
    "supplier_cutoff": {"supplierordercutoff", "suppliercutoff", "nextsuppliercutoff", "ordercutoff",
                        "발주마감", "발주마감시각"},
    "price": {"price", "unitprice", "sellingprice", "단가", "판매가격"},
    "discount": {"discount", "discountrate", "discountamount", "할인율", "할인액"},
    "promotion": {"activityflag", "promotion", "promotionflag", "promoflag", "promotionid", "행사여부"},
    "holiday": {"holiday", "holidayflag", "isholiday", "공휴일", "휴일여부"},
    "weather": {"precpt", "precipitation", "rainfall", "temperature", "avgtemperature", "humidity",
                "avghumidity", "avgwindlevel", "기온", "강수량"},
    "shipping": {"shippedat", "deliveredat", "deliverydate", "orderdeliveredcustomerdate",
                 "trackingstatus", "shippingstatus", "배송상태", "배송완료일"},
    "clickstream": {"clickevent", "clickid", "clicktype", "pageview", "buttonevent", "buttonclick", "클릭이벤트"},
}
_INVOICE_KEYS = {"invoice", "invoiceno", "invoiceid", "orderid", "orderno", "주문번호", "송장번호"}
_OPERATIONS = {
    "production": {"production", "productionqty", "producedquantity", "productionvolume", "생산", "생산량"},
    "factory_issue": {"factoryissue", "factoryissues", "factoryoutbound", "공장반출", "공장출고", "출고이슈"},
    "dispatch": {"dispatch", "dispatched", "dispatchdate", "dispatchtime", "distributor_dispatch",
                 "deliverytodistributor", "deliverytodistributors", "배차", "배차시각", "출고", "출고량"},
    "delivery": {"delivery", "deliverydate", "deliveredat", "leadtime", "deliveryleadtime", "shippingdays",
                 "deliverytodistributor", "deliverytodistributors", "distributor_dispatch", "배송", "배송일", "리드타임"},
    "customer_behavior": {"click", "clicks", "clickevent", "pageview", "view", "session", "sessionid", "cart",
                          "addtocart", "buttonevent", "클릭", "장바구니", "세션", "페이지조회"},
    "returns": {"return", "returns", "returned", "returnqty", "returnflag", "refund", "cancellation",
                "cancelled", "canceled", "cancelledat", "반품", "반품량", "취소", "취소여부"},
}
_MEASURE_SUFFIXES = ("units","tonnes","tons","kg","count","qty","quantity","amount","volume","days","hours","량","수량")
_KEYS = {
    "date": {"date", "day", "origin", "businessdate", "orderdate", "invoicedate", "eventdate", "observationdate",
             "servicedate", "transactiondate", "calendardate", "timestamp", "날짜", "일자", "영업일"},
    "region": {"region", "regionid", "regioncode", "city", "cityid", "citycode", "district", "country",
               "countrycode", "postalcode", "지역", "도시", "국가"},
    "category": {"category", "categoryid", "groupcode", "subgroupcode", "productgroup", "categorycode",
                 "카테고리", "상품군"},
    "site": {"site", "siteid", "facility", "facilityid", "store", "storeid", "branchid", "plant", "plantid",
             "warehouseid", "storagelocation", "매장", "시설", "창고"},
    "item": {"item", "itemid", "itemcode", "sku", "skuid", "productcode", "productid", "stockcode",
             "품목코드", "상품코드"},
}
_ENRICHMENTS = (
    ("calendar", {"date"}, "Use the calendar edition published by origin; verify jurisdiction and effective date."),
    ("weather_forecast", {"date","region"}, "Match location and valid date; require forecast issue time at or before origin."),
    ("traffic_mobility", {"date","region"}, "Check geographic coverage, reporting lag and the available historical vintage."),
    ("macro_price_index", {"date","region"}, "Use the release available at origin; do not substitute later revised figures."),
    ("category_price_index", {"date","category"}, "Verify category mapping, effective period, release time and vintage."),
)
_RETAIL_KEYS = {"customerid", "customer", "buyerid", "sellingprice", "unitprice", "price", "고객번호", "판매단가"}
_AS_OF_NOTES = [
    "열의 존재는 결정 시점의 조회 가능성을 보장하지 않는다. 최초 조회 시각과 마감 시각을 대조한다.",
    "판매·품절·실측 날씨와 사후 집계는 결정 전에 확정된 과거 기록만 검토한다.",
    "할인·행사·휴일은 당시 공지본이나 버전 기록이 있어야 사전 입력으로 쓸 수 있다.",
    "품절 기록만으로 놓친 수요, 남은 수량, 확정 입고량을 알 수 없다.",
]
_DECISION_NOTES = [
    "열의 존재와 결정 전에 받은 값을 구분한다. 사건 시각, 최초 수신 시각, 정답 확정 시각을 대조한다.",
    "사전 공표 자료는 그때 공개됐던 판본을 확인한다. 이후 수정치와 사후 실측치는 과거 결정을 재현할 때 제외한다.",
    "공통 키의 단위, 시간대, 행 중복과 합산 가능성을 확인한 뒤 외부 자료를 연결하고 행동 단위를 정한다.",
]
_DIMENSION_NAMES = set().union(*_KEYS.values())

# A quantity is distinct from an order ID, price or status. Prefixes identify
# the direction of recorded orders, not a particular dataset or customer.
_ORDER_ROOTS = {"order", "orders", "ordered", "주문", "발주"}
_ORDER_PARTIES = {"", "purchase", "sales", "customer", "buyer", "supplier", "distributor"}
_ORDER_UNITS = {"units", "qty", "quantity", "count", "cnt", "tonnes", "tons", "kg", "volume", "량", "수량", "건수"}
_EXTRA_SIGNALS = {
    "orders": {"orders", "주문량", "발주량"} | {
        party + root + unit for party in _ORDER_PARTIES for root in _ORDER_ROOTS for unit in _ORDER_UNITS
    },
    "usage_count": {
        root + unit for root in ("use", "usage", "uses", "visit", "visits", "rental", "rentals", "이용", "사용", "방문", "대여")
        for unit in ("cnt", "count", "건수", "횟수")
    },
}
_NUMERIC_TYPES = {"integer", "number", "integer[]", "number[]"}
_TEMPORAL_TYPES = {"date", "timestamp"}
_COLUMN_CARDINALITIES = {"unique", "mostly_unique", "repeated", "low", "constant"}
_GENERIC_SIGNALS = {
    "count": {"count", "cnt", "counts", "건수", "횟수"},
    "amount": {"amount", "quantity", "qty", "cost", "expense", "volume", "금액", "수량", "비용"},
    "rate": {"rate", "ratio", "pct", "percent", "percentage", "fraction", "proportion", "비율"},
    "indicator": set(),
    "numeric_measure": set(),
}
_OUTCOMES = ("sales", "orders", "usage_count", "stock_status", "production", "factory_issue", "dispatch",
             "delivery", "returns", "inventory_quantity", "inbound_receipts")
_TOTAL_CANDIDATES = {"sales", "orders", "usage_count", "production", "factory_issue", "dispatch", "count"}
_CLOCK_FACTS_VERSION = "consultation-source-clock-facts.v1"
_PUBLICATION_KINDS = {"listed_modification_date", "press_release_date", "gazette_date"}
_TIME_WORDS = re.compile(r"(?<=[a-z])(?=[A-Z])|[\W_]+")
_ADMIN_DATES = {"published", "publication", "release", "received", "confirmed", "effective", "valid",
                "issue", "modified", "updated", "ingested", "processed", "loaded", "cutoff", "deadline"}
_DNS_HOST = re.compile(r"(?=.{1,253}\Z)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}\Z")


def _key(name):
    return re.sub(r"[\W_]+", "", name.casefold())


def _name(value):
    if not isinstance(value, str) or not _NAME.fullmatch(value) or _SECRET.search(value):
        raise ValueError("Invalid metadata identifier; provide column and table names only.")
    return value


def _column_name(value):
    # Column labels can contain an internal apostrophe, an alternatives slash,
    # or a section separator in a caption. Table identifiers remain strict.
    if not isinstance(value, str):
        return _name(value)
    normalized = _COLUMN_APOSTROPHE.sub(" ", value)
    if normalized.count("/") == 1 and "." not in normalized:
        normalized = _COLUMN_ALTERNATIVES.sub(" ", normalized)
    if normalized.count(":") == 1:
        normalized = _COLUMN_CAPTION_SEPARATOR.sub("  ", normalized)
    _name(normalized)
    if _SECRET.search(value):
        raise ValueError("Invalid metadata identifier; provide column and table names only.")
    return value


def check_metadata_scope(item, case_id, episode_id):
    for field, expected in (("case_id", case_id), ("episode_id", episode_id)):
        if expected is not None and field in item and item[field] != expected:
            raise PermissionError("Metadata belongs to another case or episode.")
    origin = item.get("artifact_scope")
    if isinstance(origin, str) and origin != "test_only" and reserved_identifier(origin):
        raise PermissionError("Reserved metadata is unavailable to consultation.")


def _reserved(item, fields):
    return any(reserved_identifier(str(item.get(key, ""))) for key in fields)


def reserved_identifier(value):
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value)
    return bool(_RESERVED.search(words))


_SCOPE_KEYS = ("split", "splits", "partition", "data_scope", "scope", "kind", "purpose", "artifact_kind",
               "source_split", "dataset_split", "schema_version")


def _type(value, *, column_profiles=False):
    if not isinstance(value, str) or len(value) > 80:
        return "unknown"
    word = value.lower().strip().removeprefix("nullable ")
    if word.endswith("[]"):
        return _type(word[:-2], column_profiles=column_profiles) + "[]"
    if column_profiles and re.fullmatch(r"datetime64\[(?:s|ms|us|ns)(?:, [\w/+-]+)?\]", word):
        return "timestamp"
    if column_profiles and word in {"uuid", "uniqueidentifier"}:
        return "text"
    if column_profiles and re.fullmatch(r"(?:decimal|numeric)\(\d{1,3}(?:, ?\d{1,3})?\)", word):
        return "number"
    for canonical, pattern in (
        ("timestamp", r"(?:timestamp(?: without time ?zone| with time ?zone)?|datetime(?:64\[ns\])?)"),
        ("date", r"(?:date|month)"), ("integer", r"(?:u?int(?:8|16|32|64)?|integer|bigint|smallint)"),
        ("number", r"(?:float(?:32|64)?|double|number|numeric|decimal(?: gbp)?)"),
        ("boolean", r"(?:bool(?:ean)?|binary)"), ("text", r"(?:text|string|varchar|object|identifier|category)"),
    ):
        if re.fullmatch(pattern, word):
            return canonical
    return "unknown"


def _period(value, case_id, episode_id):
    if not isinstance(value, dict):
        return None
    check_metadata_scope(value, case_id, episode_id)
    if _reserved(value, _SCOPE_KEYS):
        return None
    try:
        start, end = (date.fromisoformat(value[key]) for key in ("start", "end"))
    except (KeyError, TypeError, ValueError):
        return None
    if start > end:
        raise ValueError("Reversed observation period.")
    return {"start": start.isoformat(), "end": end.isoformat()}


def _column_list(raw):
    if isinstance(raw, dict):
        return [dict(meta, name=name) if isinstance(meta, dict) else {"name": name, "data_type": meta}
                for name, meta in raw.items()]
    if not isinstance(raw, list):
        raise ValueError("Provide structural column metadata, not source rows.")
    return [{"name": col} if isinstance(col, str) else col for col in raw]


def _source_clocks(profile, selected, case_id, episode_id, *, match_scope=False):
    clocks = {}
    for entity in profile.get("entities", []):
        if _reserved(entity, (*_SCOPE_KEYS, "entity_id")):
            continue
        for prop in entity.get("properties", []):
            if match_scope and _reserved(prop, _SCOPE_KEYS):
                continue
            for source in prop.get("sources", []):
                if match_scope and _reserved(source, (*_SCOPE_KEYS, "asset", "path", "filename", "table_id")):
                    continue
                key = (source.get("table_id"), source.get("column"))
                # A lag or a derived calendar feature cannot certify its input's clock.
                if key[0] in selected and key[1] == prop.get("name") and prop.get("availability") in _CLOCKS:
                    for record in (entity, prop, source):
                        check_metadata_scope(record, case_id, episode_id)
                    clocks.setdefault(key, set()).add(prop["availability"])
    return {key: next(iter(values)) for key, values in clocks.items() if len(values) == 1}


def _fraction(value):
    return value if type(value) in {int, float} and 0 <= value <= 1 else None


def _cadence(seconds):
    if type(seconds) not in {int, float} or not 0 < seconds <= 315_360_000:
        return None
    for threshold, resolution in ((2_419_200, "month"), (604_800, "week"), (86_400, "day"),
                                  (3_600, "hour"), (60, "minute")):
        if seconds >= threshold:
            return resolution
    return "event"


def _column_profile(raw, rows, data_type, missing_rate, case_id, episode_id):
    """Reduce development statistics to safe evidence without values or exact counts."""
    metadata = raw.get("column_profile", raw)
    if not isinstance(metadata, dict) or _reserved(metadata, _SCOPE_KEYS):
        return {}
    check_metadata_scope(metadata, case_id, episode_id)
    result = {}
    ratio = _fraction(metadata.get("cardinality_ratio", metadata.get("unique_ratio")))
    distinct = metadata.get("distinct_count", metadata.get("n_unique"))
    if ratio is None and type(rows) is int and rows > 1 and type(distinct) is int and 1 <= distinct <= rows:
        ratio = distinct / rows
    cardinality = metadata.get("cardinality")
    if isinstance(cardinality, str) and cardinality in _COLUMN_CARDINALITIES:
        result["cardinality"] = cardinality
    if ratio is not None:
        if (type(distinct) is int and distinct == 1) or ratio == 0:
            result["cardinality"] = "constant"
        elif ratio == 1:
            result["cardinality"] = "unique"
        elif ratio >= .95:
            result["cardinality"] = "mostly_unique"
        elif ratio <= .2:
            result["cardinality"] = "low"
        else:
            result["cardinality"] = "repeated"
    unique = metadata.get("is_unique")
    if unique is True and result.get("cardinality") in {None, "unique"}:
        result["cardinality"] = "unique"
    if result.get("cardinality") == "unique" and (unique is False or missing_rate not in (None, 0)):
        result["cardinality"] = "mostly_unique"

    dtype = raw.get("data_type", raw.get("type", raw.get("dtype")))
    if metadata.get("identifier_like") is True or (
        isinstance(dtype, str) and dtype.strip().casefold() in {"identifier", "uuid", "uniqueidentifier"}
    ):
        result["identifier_like"] = True
    monotonic = metadata.get("monotonic", metadata.get("is_monotonic"))
    if type(monotonic) is not bool:
        directions = [metadata.get(f"is_monotonic_{direction}") for direction in ("increasing", "decreasing")]
        monotonic = any(value is True for value in directions) if any(type(v) is bool for v in directions) else None
    if type(monotonic) is bool:
        result["monotonic"] = monotonic
    parse_ratio = _fraction(metadata.get("date_parse_ratio"))
    if metadata.get("date_like") is True or (parse_ratio is not None and parse_ratio >= .95):
        result["date_like"] = True
    if data_type in _TEMPORAL_TYPES or result.get("date_like"):
        cadence = metadata.get("time_resolution")
        if not isinstance(cadence, str) or cadence not in _RESOLUTION - {"unknown"}:
            cadence = _cadence(metadata.get("median_step_seconds"))
        if cadence:
            result["time_resolution"] = cadence
    if data_type in _NUMERIC_TYPES:
        for field in ("integer_like", "nonnegative", "binary"):
            value = metadata.get(field)
            if type(value) is bool:
                result[field] = value
    return result


def _words(name):
    return tuple(term.casefold() for term in _TIME_WORDS.split(name) if term)


def _identifier(column, parts):
    return (column.get("column_profile", {}).get("identifier_like") is True
            or parts[-1:] in {("id",), ("identifier",), ("key",), ("code",), ("uuid",)}
            or parts[-2:] in {("record", "number"), ("reference", "number"), ("serial", "number")})


def _inferred_date(column, parts):
    profile = column.get("column_profile", {})
    return (_ADMIN_DATES.isdisjoint(parts) and {"available", "availability"}.isdisjoint(parts)
            and not _identifier(column, parts)
            and (column["data_type"] in _TEMPORAL_TYPES
                 or profile.get("date_like", False) and (
                     bool(profile.get("monotonic") or profile.get("time_resolution"))
                     or parts[-1:] in {("date",), ("day",), ("time",), ("dt",)}
                 )))


def _generic_signal(column, parts):
    data_type = column["data_type"]
    profile = column.get("column_profile", {})
    if _identifier(column, parts) or _key(column["name"]) in _DIMENSION_NAMES or _inferred_date(column, parts):
        return None
    if data_type in {"boolean", "boolean[]"}:
        return "indicator"
    if data_type not in _NUMERIC_TYPES:
        return None
    suffix = parts[-1] if parts else ""
    if suffix in _GENERIC_SIGNALS["rate"] or "per" in parts:
        return "rate"
    if suffix in _GENERIC_SIGNALS["amount"]:
        return "amount"
    count_named = suffix in _GENERIC_SIGNALS["count"] or parts[:2] == ("number", "of")
    if count_named and profile.get("integer_like") is not False and profile.get("nonnegative") is not False:
        return "count"
    if profile.get("binary"):
        return "indicator"
    if profile.get("cardinality") in _COLUMN_CARDINALITIES - {"constant"} and not (
        profile.get("cardinality") == "unique" and profile.get("monotonic")
        and (data_type == "integer" or profile.get("integer_like"))
    ):
        return "numeric_measure"
    return None


def _safe_columns(table, table_id, clocks, case_id, episode_id, *, column_profiles=False, input_eligibility=False):
    columns = []
    metadata_columns = source_metadata_columns(table) if input_eligibility else ()
    for raw in _column_list(table.get("columns", [])):
        if not isinstance(raw, dict):
            raise ValueError("Invalid structural column metadata.")
        check_metadata_scope(raw, case_id, episode_id)
        name = raw.get("name", "")
        if not isinstance(name, str):
            raise ValueError("Column metadata needs a physical name.")
        # A development label's existence helps diagnose feasibility. Its
        # values and missingness are not inputs. Still exclude reserved shards.
        is_label = bool(LABEL_COLUMN.search(name))
        non_label_name = LABEL_COLUMN.sub("_", name)
        if _reserved(raw, _SCOPE_KEYS) or reserved_identifier(non_label_name):
            continue
        name = _column_name(name)
        clock = "after_outcome" if is_label else raw.get("availability", clocks.get((table_id, name), "unknown"))
        if input_eligibility and isinstance(raw.get("role"), str) and raw["role"].strip().casefold() == "outcome":
            clock = "after_outcome"
        rate = None if clock == "after_outcome" else raw.get("missing_rate", raw.get("null_rate"))
        if rate is not None and (type(rate) not in {int, float} or not 0 <= rate <= 1):
            raise ValueError("Missing rates must be fractions between zero and one.")
        nullable = None if clock == "after_outcome" else raw.get("nullable")
        data_type = _type(raw.get("data_type", raw.get("type", raw.get("dtype"))), column_profiles=column_profiles)
        column = {"name": name, "data_type": data_type, "nullable": nullable if type(nullable) is bool else None,
                  "missing_rate": rate, "availability": clock if isinstance(clock, str) and clock in _CLOCKS else "unknown"}
        if column_profiles and not is_label and clock != "after_outcome" and rate != 1:
            profile = _column_profile(raw, table.get("rows"), data_type, rate, case_id, episode_id)
            if profile:
                column["column_profile"] = profile
        if input_eligibility and (exclusion := column_input_exclusion(name, raw, metadata_columns=metadata_columns)):
            # Keep the structural restriction across projections without forwarding free-form source notes.
            if exclusion != "after_outcome":
                column["input_exclusion"] = exclusion
        columns.append(column)
    if len({col["name"] for col in columns}) != len(columns):
        raise ValueError("Duplicate source column.")
    return columns


def _signals(tables, *, legacy, extended=False, physical_names_only=False, column_profiles=False):
    vocabulary = dict(_SIGNAL_NAMES)
    if not legacy:
        for kind, aliases in _OPERATIONS.items():
            roots = {_key(alias) for alias in aliases}
            vocabulary[kind] = roots | {base + suffix for base in roots for suffix in _MEASURE_SUFFIXES}
    if extended:
        vocabulary.update(_EXTRA_SIGNALS)
    if column_profiles:
        vocabulary.update(dict.fromkeys(_GENERIC_SIGNALS, ()))
    signals = {kind: {"status": "not_identified", "columns": [], "known_in_advance": False}
               for kind in vocabulary}
    for table in tables:
        documented = extended and table["source_status"] == "documented"
        if table["source_status"] != "profiled" and not documented:
            continue
        names = {_key(col["name"]) for col in table["columns"]}
        retail_invoice = bool(names & _INVOICE_KEYS) and bool(names & _RETAIL_KEYS)
        for col in table["columns"]:
            if extended and LABEL_COLUMN.search(col["name"]):
                continue
            name = _key(col["name"])
            generic = _generic_signal(col, _words(col["name"])) if column_profiles and not documented else None
            for kind, aliases in vocabulary.items():
                if documented and kind not in _EXTRA_SIGNALS:
                    continue
                if kind in _EXTRA_SIGNALS and col["data_type"] not in _NUMERIC_TYPES | {"unknown"}:
                    continue
                invoice_units = kind == "sales" and name in {"quantity", "qty", "수량"} and retail_invoice
                wide_measure = (not physical_names_only and kind in _OPERATIONS and _key(table["table_id"]) in aliases
                                and col["data_type"] in {"integer","number"} and name not in _DIMENSION_NAMES)
                if name in aliases or invoice_units or wide_measure or kind == generic:
                    signal = signals[kind]
                    ref = {"table_id": table["table_id"], "column": col["name"]}
                    if documented:
                        if signal["status"] in {"not_identified", "documented_column"}:
                            signal["status"] = "documented_column"
                            signal["columns"].append(ref)
                        continue
                    if signal["status"] == "documented_column":
                        signal["columns"].clear()
                    if col["missing_rate"] == 1:
                        if signal["status"] != "observed_column":
                            signal["status"] = "all_missing"
                            signal["columns"].append(ref)
                        continue
                    if signal["status"] == "all_missing":
                        signal["columns"].clear()
                    signal["status"] = "observed_column"
                    signal["columns"].append(ref)
                    if col["availability"] == "known_in_advance":
                        signal["known_in_advance"] = True
    return signals


def _dimensions(table, *, extended=False, verified_roles=(), column_profiles=False):
    found = {}
    verified = {role["column"]: role["role"] for role in verified_roles if role["table_id"] == table["table_id"]}
    for column in table["columns"]:
        if column["missing_rate"] == 1 or column["availability"] == "after_outcome":
            continue
        name = column["name"]
        parts = _words(name) if extended else ()
        roles = []
        for role, aliases in _KEYS.items():
            matched = _key(name) in aliases
            if parts and role == "date":
                date_suffix = parts[-1] in {"date", "dt"}
                temporal = column["data_type"] in {"date", "timestamp"}
                matched |= date_suffix and _ADMIN_DATES.isdisjoint(parts) and (
                    temporal or (_key(name) == "dt" and table["time_resolution"] in {"day", "week", "month"})
                )
            if column_profiles and role == "date":
                matched |= _inferred_date(column, parts)
            if name in verified:
                matched = verified[name] == role
            if matched:
                roles.append(role)
        if not roles and column_profiles and name not in verified:
            profile = column.get("column_profile", {})
            cardinality = profile.get("cardinality")
            if _identifier(column, parts):
                if cardinality == "unique":
                    roles.append("record_key")
                elif cardinality in {"low", "repeated", "mostly_unique"}:
                    roles.append("entity")
            elif column["data_type"] == "text" and cardinality == "low":
                roles.append("category")
        for role in roles:
            found.setdefault(role, []).append(name)
    return found


def _join_diagnosis(tables, *, extended=False, verified_roles=(), column_profiles=False):
    keys, grains, opportunities = [], [], []
    profiled = [table for table in tables if table["source_status"] == "profiled"]
    layouts = {t["table_id"]: _dimensions(t, extended=extended, verified_roles=verified_roles,
                                          column_profiles=column_profiles) for t in profiled}
    for table in profiled:
        table_id = table["table_id"]
        found = layouts[table_id]
        keys.extend({"table_id": table_id, "dimension": role, "columns": cols} for role, cols in found.items())
        dimensions = [role for role in found if role not in {"date", "record_key"}]
        if "date" not in found:
            if dimensions:
                grains.append({"table_id": table_id, "observed_dimensions": dimensions,
                               "time_resolution": table["time_resolution"], "rollup_candidates": [],
                               "verification": "Verify the object key and effective dates before using this lookup."})
            continue
        candidates = [[d, "date"] for d in dimensions if extended or d != "item"] + [["date"]]
        lookups = []
        for other_id, other in layouts.items():
            if other_id == table_id or "date" in other:
                continue
            # A shared role alone (e.g. city vs country) does not establish a common identifier.
            for dimension in ("item", "site", "category", "entity"):
                left = {_key(c): c for c in found.get(dimension, [])}
                right_columns = other.get(dimension, [])
                if dimension == "entity":
                    right_columns = [*right_columns, *other.get("record_key", [])]
                right = {_key(c): c for c in right_columns}
                shared = sorted(left.keys() & right.keys())
                if len(shared) != 1:
                    continue
                for upper in sorted((other.keys() - found.keys()) & {"region", "category", "site"}):
                    lookup = {"lookup_table": other_id, "left_column": left[shared[0]],
                              "right_column": right[shared[0]], "adds_dimension": upper}
                    lookups.append(lookup)
                    if [upper, "date"] not in candidates:
                        candidates.append([upper, "date"])
                    for category, needed, caution in _ENRICHMENTS:
                        if upper in needed and needed <= found.keys() | {upper}:
                            opportunities.append({"table_id": table_id, "category": category, "key_dimensions": sorted(needed),
                                                  "status": "candidate_via_lookup", "via": lookup, "as_of_caution": caution})
        grains.append({"table_id": table_id, "observed_dimensions": [*dimensions, "date"],
                       "time_resolution": table["time_resolution"], "rollup_candidates": candidates,
                       "candidate_lookups": lookups,
                       "verification": "Verify key namespace, many-to-one mapping, effective dates and additivity before rollup."})
        for category, needed, caution in _ENRICHMENTS:
            if needed <= found.keys():
                opportunities.append({"table_id":table_id,"category":category,"key_dimensions":sorted(needed),
                                      "status":"candidate","as_of_caution":caution})
    return {"joinable_keys":keys, "enrichment_opportunities":opportunities, "supported_grains":grains}


def _source_proof(entry, allowed_kinds):
    """The caller verifies source bytes out of band. Project only their identity."""
    host, sha = entry.get("official_host"), entry.get("evidence_sha256")
    if not isinstance(host, str) or not _DNS_HOST.fullmatch(host):
        return None
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
        return None
    source = entry.get("source_url")
    if not isinstance(source, str):
        return None
    try:
        url = urlsplit(source)
        if url.scheme != "https" or url.hostname != host or url.netloc != host:
            return None
    except ValueError:
        return None
    evidence_kind = entry.get("evidence_kind")
    if not isinstance(evidence_kind, str) or evidence_kind not in allowed_kinds:
        return None
    return {"official_host": host, "evidence_sha256": sha, "evidence_kind": evidence_kind}


def _public_source_facts(metadata, tables, case_id, episode_id):
    """Rebuild dates and column roles from the independently verified case sidecar."""
    if not metadata or metadata.get("schema_version") != _CLOCK_FACTS_VERSION:
        return [], []
    if not case_id or metadata.get("case_id") != case_id:
        raise PermissionError("Publisher evidence must be bound to the selected case.")
    columns = {t["table_id"]: {c["name"] for c in t["columns"]} for t in tables
               if t["source_status"] in {"profiled", "documented"}}

    def eligible(field):
        entries = metadata.get(field, [])
        if not isinstance(entries, list):
            raise ValueError("Publisher evidence must be a list of structural records.")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Invalid publisher evidence record.")
            check_metadata_scope(entry, case_id, episode_id)
            if _reserved(entry, (*_SCOPE_KEYS, "evidence_file", "table_id")):
                continue
            if isinstance(entry.get("table_id"), str) and entry["table_id"] in columns:
                yield entry

    roles = []
    for entry in eligible("column_roles"):
        role, table, name = entry.get("role"), entry["table_id"], entry.get("column")
        if not isinstance(role, str) or role not in _KEYS.keys() | {"measure"}:
            continue
        if not isinstance(name, str) or name not in columns[table] or reserved_identifier(name):
            continue
        proof = _source_proof(entry, {"source_dictionary_transcription", "publisher_file"})
        if proof:
            roles.append({"table_id": table, "column": name, "role": role, **proof})
    # A source dictionary that assigns conflicting meanings cannot certify a key.
    meanings = {}
    for entry in roles:
        meanings.setdefault((entry["table_id"], entry["column"]), set()).add(entry["role"])
    roles = [r for r in roles if len(meanings[(r["table_id"], r["column"])]) == 1]

    try:
        zone = ZoneInfo(metadata["timezone"])
    except (KeyError, TypeError, ValueError, ZoneInfoNotFoundError):
        zone = None
    windows = []
    for entry in eligible("facts"):
        kind = entry.get("publication_kind")
        if not isinstance(kind, str) or kind not in _PUBLICATION_KINDS:
            continue
        proof = _source_proof(entry, {"publisher_file", "source_listing_transcription"})
        if not proof:
            continue
        try:
            start, end, published = (date.fromisoformat(entry[key]) for key in
                                     ("valid_from", "valid_through", "published_on"))
        except (KeyError, TypeError, ValueError):
            continue
        if start > end:
            continue
        conservative = None
        if zone is not None and published < date.max:
            next_midnight = datetime.combine(published + timedelta(days=1), time.min, tzinfo=zone).isoformat()
            if entry.get("conservative_usable_at") == next_midnight:
                conservative = next_midnight
        relation = "before_period" if published < start else "after_period" if published > end else "within_period"
        windows.append({"table_id": entry["table_id"], "valid_from": start.isoformat(), "valid_through": end.isoformat(),
                        "published_on": published.isoformat(), "publication_kind": kind, "precision": "day",
                        "publication_relation": relation, "conservative_usable_at": conservative,
                        "timezone": zone.key if zone else None, "operational_received_at": None, **proof})
    return windows, roles


def _decision_opportunities(tables, verified_roles, *, column_profiles=False):
    options = []
    for table in tables:
        status, period, resolution = table["source_status"], table["observation_period"], table["time_resolution"]
        if status not in {"profiled", "documented"} or not period or resolution == "unknown":
            continue
        start, end = (date.fromisoformat(period[key]) for key in ("start", "end"))
        if start == end or (resolution == "month" and (start.year, start.month) == (end.year, end.month)):
            continue
        if resolution == "week" and start.isocalendar()[:2] == end.isocalendar()[:2]:
            continue
        keys = _dimensions(table, extended=True, verified_roles=verified_roles, column_profiles=column_profiles)
        keys.pop("record_key", None)
        if "date" not in keys or not (keys.keys() - {"date"}):
            continue
        table_id = table["table_id"]
        columns = {c["name"]: c for c in table["columns"]}
        measures = {}
        # A better-profiled table elsewhere cannot replace this table's own
        # evidence. A table title alone does not identify a numeric column.
        signals = _signals([table], legacy=False, extended=True, physical_names_only=True,
                           column_profiles=column_profiles)
        outcomes = (*_OUTCOMES, *_GENERIC_SIGNALS) if column_profiles else _OUTCOMES
        key_columns = {name for names in keys.values() for name in names}
        for role in outcomes:
            for ref in signals[role]["columns"]:
                if ref["column"] in measures:
                    continue
                col = columns[ref["column"]]
                if role in _GENERIC_SIGNALS and (
                    col["name"] in key_columns or col["availability"] in {"static", "known_in_advance"}
                ):
                    continue
                if col["data_type"] in _NUMERIC_TYPES | {"boolean", "boolean[]"} and col["missing_rate"] != 1:
                    measures[col["name"]] = role
        for record in verified_roles:
            if record["table_id"] == table_id and record["role"] == "measure":
                col = columns[record["column"]]
                if col["data_type"] in _NUMERIC_TYPES and col["missing_rate"] != 1:
                    measures.setdefault(col["name"], "recorded_measure")
        if not measures:
            continue

        def add(kind, names, question, checks):
            options.append({
                "kind": kind, "status": "hypothesis", "table_id": table_id, "source_status": status,
                "question": question, "grouping_keys_to_check": keys, "time_resolution": resolution,
                "calendar_days_in_reported_period": (end - start).days + 1, "complete_time_series_verified": False,
                "measure_columns": [{"column": n, "signal": measures[n], "availability": columns[n]["availability"],
                                     "missing_rate": columns[n]["missing_rate"]} for n in names],
                "checks": ["verify_observation_coverage", "verify_receipt_before_decision", *checks],
            })

        totals = [n for n, role in measures.items() if role in _TOTAL_CANDIDATES and
                  columns[n]["data_type"] in {"integer", "number"}]
        if totals:
            add("aggregate_to_action_grain", totals,
                "지금 보는 수치를 실제로 한 번에 처리하는 단위로 묶으면 어느 곳에 먼저 손을 쓸지 정하기 쉬워질까요?",
                ["confirm_action_grain", "verify_key_uniqueness_and_additivity", "align_measure_units"])
        if status != "profiled":
            continue
        if len(set(measures.values())) >= 2:
            add("compare_recorded_outcomes", measures,
                "지금 보시는 표와 함께, 같은 대상에 기록된 다른 결과까지 보면 먼저 확인할 대상이 달라질까요?",
                ["choose_outcome_with_customer", "compare_to_existing_order", "exclude_later_outcomes_from_inputs"])
        slots = [n for n in measures if columns[n]["data_type"].endswith("[]") and
                 {"hour", "hours", "hourly", "minute", "minutes"} & {s.casefold() for s in _TIME_WORDS.split(n)}]
        if slots:
            add("align_outcome_with_work_window", slots,
                "하루 전체 합계와 직원이 일하는 시간대의 결과를 따로 보면, 기존 순서에서 놓치는 대상을 확인할 수 있을까요?",
                ["verify_slot_timestamps_and_missing_slots", "separate_predecision_inputs_and_later_outcome",
                 "agree_action_and_comparison_with_customer"])
    return options


def _published_period(metadata, table, case_id, episode_id):
    """Bind the date envelope to the selected file hash (and worksheet, if any)."""
    expected = table.get("sha256")
    if not expected or not metadata:
        return None
    entry = metadata.get("files", {}).get(table.get("asset"), {})
    if entry.get("sha256") == expected:
        return _period(entry, case_id, episode_id)
    if metadata.get("source_sha256") == expected:
        for sheet in metadata.get("source_sheets", []):
            if sheet.get("name") == table.get("table"):
                return _period({**sheet, "start": sheet.get("first_date"), "end": sheet.get("last_date")},
                               case_id, episode_id)
    return None


def _source_status(table, external, descriptions_only):
    status = table.get("source_status", table.get("status", "documented" if descriptions_only else "profiled"))
    if status == "unavailable":
        return status
    if table.get("kind") == "documentation":
        return "documented"
    if table.get("external_reference_id") and external.get(table["external_reference_id"]) != "joined":
        return "unlinked"
    if table.get("rows") == 0:
        return "empty"
    return status if status in ("profiled", "documented", "empty", "unlinked") else "documented"


def build_data_capability_summary(profile: dict, *, table_ids=None, case_id=None, episode_id=None,
                                  source_metadata=None, descriptions_only=False, legacy=False,
                                  opportunity_metadata=True, column_profile_metadata=True) -> dict:
    """Accept a Model Lab profile, ontology inventory or structured file descriptions.

    Read only schema metadata. Unknown rates/clocks stay unknown. Project an
    already built summary again at the broker boundary; never trust its claims.
    New publication dates and semantic roles need the same independently
    verified source_metadata on each projection. Optional column profile facts
    are reduced to structural categories and never include values or extrema.
    Legacy overrides new options.
    """
    if not isinstance(profile, dict):
        raise ValueError("Consultation expects a metadata object.")
    case_id = case_id or profile.get("case_id") or profile.get("service_id")
    episode_id = episode_id or profile.get("episode_id")
    check_metadata_scope(profile, case_id, episode_id)
    if "case_id" not in profile and "service_id" in profile and profile["service_id"] != case_id:
        raise PermissionError("Service inventory is not bound to this case.")
    if _reserved(profile, _SCOPE_KEYS):
        raise PermissionError("Reserved metadata is unavailable to consultation.")
    tables = profile.get("tables", profile.get("inventory", profile.get("files")))
    if tables is None:
        tables = [profile] if "columns" in profile else []
    if not isinstance(tables, list):
        raise ValueError("Provide a list of table or file descriptors.")
    selected = {}
    requested = None if table_ids is None else set(table_ids)
    for table in tables:
        if not isinstance(table, dict):
            raise ValueError("Provide structured file descriptions.")
        if _reserved(table, (*_SCOPE_KEYS, "table_id", "table", "asset", "file_id", "filename", "name")):
            continue
        table_id = table.get("table_id") or table.get("file_id") or table.get("filename") or table.get("name") or "source"
        if requested is not None and table_id not in requested:
            continue
        table_id = _name(table_id)
        check_metadata_scope(table, case_id, episode_id)
        if table_id in selected:
            raise ValueError("Duplicate source table.")
        selected[table_id] = table
    if requested is not None and requested != selected.keys():
        raise ValueError("Requested source table is missing or reserved.")
    if source_metadata is not None:
        check_metadata_scope(source_metadata, case_id, episode_id)
        if _reserved(source_metadata, _SCOPE_KEYS):
            raise PermissionError("Reserved metadata is unavailable to consultation.")
    extended = bool(opportunity_metadata and not legacy)
    column_profiles = bool(extended and column_profile_metadata)
    clocks = _source_clocks(profile, selected, case_id, episode_id, match_scope=extended)
    external = {}
    for ref in profile.get("external_references", []):
        check_metadata_scope(ref, case_id, episode_id)
        external[ref.get("reference_id")] = ref.get("status")
    safe_tables = []
    for table_id, table in selected.items():
        grain = table.get("grain", "")
        resolution = table.get("time_resolution", table.get("granularity"))
        if resolution is None and legacy:
            resolution = {"원본 송장품목 관측 행": "event", "매장×상품×영업일": "day",
                          "하루 한 행": "day"}.get(grain, "unknown")
        elif resolution is None and isinstance(grain, str):
            units = {"hour": r"\bhour(?:ly)?\b|시간별", "day": r"\b(?:daily|day|date)\b|영업일|일별|하루",
                     "week": r"\bweek(?:ly)?\b|주별|주간", "month": r"\bmonth(?:ly)?\b|월별|월간",
                     "event": r"\bevent\b|이벤트|건별|관측 행"}
            resolution = next((unit for unit, pattern in units.items() if re.search(pattern, grain, re.I)), None)
        if isinstance(resolution, str):
            resolution = {"hourly": "hour", "daily": "day", "weekly": "week", "monthly": "month",
                          "per_event": "event"}.get(resolution, resolution)
        period = _period(table.get("observation_period"), case_id, episode_id)
        if period is None:
            period = _published_period(source_metadata, table, case_id, episode_id)
        status = _source_status(table, external, descriptions_only)
        if descriptions_only and extended and status == "profiled":
            status = "documented"
        columns = _safe_columns(table, table_id, clocks, case_id, episode_id,
                                column_profiles=column_profiles and status == "profiled", input_eligibility=column_profiles)
        if column_profiles and resolution is None:
            cadences = {col.get("column_profile", {}).get("time_resolution") for col in columns
                        if _inferred_date(col, _words(col["name"]))} - {None}
            if len(cadences) == 1:
                resolution = cadences.pop()
        safe_tables.append({
            "table_id": table_id, "columns": columns,
            "source_status": status,
            "observation_period": period,
            "time_resolution": resolution if isinstance(resolution, str) and resolution in _RESOLUTION else "unknown",
        })
    result = {"schema_version": VERSION, "tables": safe_tables,
              "signals": _signals(safe_tables, legacy=legacy, extended=extended, column_profiles=column_profiles),
              "as_of_cautions": list(_AS_OF_NOTES if legacy else _DECISION_NOTES)}
    verified_roles = []
    if extended:
        windows, verified_roles = _public_source_facts(source_metadata, safe_tables, case_id, episode_id)
        result["publication_windows"] = windows
        result["publisher_column_roles"] = verified_roles
        result["decision_opportunities"] = _decision_opportunities(safe_tables, verified_roles,
                                                                   column_profiles=column_profiles)
    if not legacy:
        result.update(_join_diagnosis(safe_tables, extended=extended, verified_roles=verified_roles,
                                      column_profiles=column_profiles))
    if any(item.get("artifact_scope") == "test_only" for item in (profile, source_metadata or {}, *selected.values())):
        result["artifact_scope"] = "test_only"
    elif profile.get("artifact_scope") == "service":
        result["artifact_scope"] = "service"
    if profile.get("schema_version") == "model-lab-development-profile.v1":
        dev = {"start": profile.get("first_origin"), "end": profile.get("last_origin")}
    else:
        dev = profile.get("development_origin_period")
    if (period := _period(dev, case_id, episode_id)) is not None:
        result["development_origin_period"] = period
    if case_id is not None:
        result["case_id"] = case_id
    if episode_id is not None:
        result["episode_id"] = episode_id
    return result
