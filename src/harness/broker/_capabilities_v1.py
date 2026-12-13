"""Reproduce historical v1 metadata projections for archived consultations.

New consultations use measured structure in capabilities.py. This module
is imported only when an older projection is explicitly requested.
"""

from datetime import date
import re

from .capabilities import (
    _ADMIN_DATES, _GENERIC_SIGNALS, _NUMERIC_TYPES, _TIME_WORDS,
    _generic_signal, _identifier, _inferred_date, _words, build_data_capability_summary,
)
from .column_eligibility import LABEL_COLUMN


def project(profile, **options):
    return build_data_capability_summary(profile, structural_only=False, **options)


def resolution(grain):
    return {"원본 송장품목 관측 행": "event", "매장×상품×영업일": "day", "하루 한 행": "day"}.get(grain, "unknown")


def add_context(result, *, legacy, extended, verified_roles, column_profiles):
    tables = result["tables"]
    if legacy:
        result["as_of_cautions"] = list(_AS_OF_NOTES)
    result["signals"] = _signals(tables, legacy=legacy, extended=extended, column_profiles=column_profiles)
    if extended:
        result["decision_opportunities"] = _decision_opportunities(tables, verified_roles, column_profiles=column_profiles)
    if not legacy:
        result.update(_join_diagnosis(tables, extended=extended, verified_roles=verified_roles,
                                      column_profiles=column_profiles))


SIGNAL_LABELS = {
    "sales": ("판매량", "판매수량", "매출액", "판매기록", "매출", "sales"),
    "inventory_quantity": ("가용재고", "재고수량", "재고량", "on-hand quantity"),
    "confirmed_inbound": ("확정 입고 수량", "확정 입고량", "confirmed inbound"),
    "stock_status": ("품절 기록", "품절 시간", "품절 여부", "stock status"),
    "returns": ("반품 기록", "반품량", "returns"),
}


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

_OUTCOMES = ("sales", "orders", "usage_count", "stock_status", "production", "factory_issue", "dispatch",
             "delivery", "returns", "inventory_quantity", "inbound_receipts")
_TOTAL_CANDIDATES = {"sales", "orders", "usage_count", "production", "factory_issue", "dispatch", "count"}

def _key(name):
    return re.sub(r"[\W_]+", "", name.casefold())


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
            generic = (_generic_signal(col, _words(col["name"]))
                       if column_profiles and not documented and name not in _DIMENSION_NAMES else None)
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
