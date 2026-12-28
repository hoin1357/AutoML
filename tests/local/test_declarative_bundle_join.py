"""Invented byte strings only. Nothing in this module exercises a real authority."""
import copy
import csv
import hashlib
import io
import random
import unittest
from unittest.mock import patch

from harness.model_lab import declarative_bundle_join as bj


def h(data):
    return hashlib.sha256(data).hexdigest()


def csv_bytes(rows):
    output = io.StringIO(newline="")
    csv.writer(output).writerows(rows)
    return output.getvalue().encode()


def unpack(data):
    return list(csv.reader(io.StringIO(data.decode(), newline="")))


def fixture():
    members = {
        "fact.csv": b"id,zone,dept,target\n001,k,A,0\n1,j,B,1\n001,j,A,2\n",
        "catalog/region.csv": b"code,area,unselected\nk,north,x\nj,south,y\n",
    }
    admission = {
        "schema_version": "bundle-admission.v1", "source_edition_sha256": h(b"invented edition"),
        "fact": {"member": "fact.csv", "sha256": h(members["fact.csv"]),
                 "columns": ["id", "zone", "dept", "target"], "target": "target"},
        "lookups": [{
            "kind": "static_exogenous_immutable", "member": "catalog/region.csv",
            "static_evidence_sha256": h(b"invented immutable reference note"),
            "sha256": h(members["catalog/region.csv"]), "columns": ["code", "area", "unselected"],
            "permitted_pairs": [{"fact_key": "zone", "lookup_key": "code"}],
            "eligible_attributes": ["area"],
        }],
    }
    plan = {"schema_version": "bundle-join.v1", "fact_member": "fact.csv", "joins": [{
        "lookup_member": "catalog/region.csv", "fact_key": "zone", "lookup_key": "code",
        "cardinality": "N:1", "unmatched": "reject",
        "outputs": [{"column": "area", "alias": "region_name"}],
    }]}
    return admission, plan, members


class BundleJoinTest(unittest.TestCase):
    def setUp(self):
        self.a, self.p, self.m = fixture()
        self.l = self.a["lookups"][0]
        self.j = self.p["joins"][0]

    def replace(self, name, raw):
        descriptor = self.a["fact"] if name == "fact.csv" else self.l
        self.m[name] = raw
        descriptor["sha256"] = h(raw)

    def run_join(self):
        pin = bj.validate_bundle_join(self.a, self.p)
        return bj.apply_bundle_join(self.a, self.p, self.m, expected_join_sha256=pin)

    def test_preserves_fact_order_values_count_and_repeated_keys(self):
        result = self.run_join()
        self.assertEqual(unpack(result.csv_bytes), [
            ["id", "zone", "dept", "target", "region_name"], ["001", "k", "A", "0", "north"],
            ["1", "j", "B", "1", "south"], ["001", "j", "A", "2", "south"],
        ])
        receipt = result.receipt
        self.assertEqual(receipt.fact_rows, 3)
        self.assertEqual(receipt.members[0].sha256, h(self.m["fact.csv"]))
        self.assertEqual(receipt.members[1].rows, 2)
        self.assertEqual(receipt.steps[0].matched, 3)
        self.assertEqual(receipt.output_sha256, h(result.csv_bytes))
        lineage = b"bundle-join-lineage.v1\0" + bytes.fromhex(receipt.join_sha256)
        for row, lookup in [(1,1), (2,2), (3,2)]:
            lineage += row.to_bytes(8, "big") + lookup.to_bytes(8, "big")
        self.assertEqual(receipt.lineage_sha256, h(lineage))
        self.assertEqual(receipt, self.run_join().receipt)
        self.assertNotIn("north", repr(result))

    def test_literal_lexical_keys_without_cast_strip_or_normalize(self):
        keys = ["01", "1", "1.0", " 1", "1 ", "é", "e\u0301", "a\rb", "a\nb", "a,b"]
        self.replace("fact.csv", csv_bytes([self.a["fact"]["columns"]] + [
            [str(i), k, "x", "1"] for i, k in enumerate(reversed(keys))]))
        self.replace(self.l["member"], csv_bytes([self.l["columns"]] + [
            [k, str(i), ""] for i, k in enumerate(keys)]))
        self.j["cardinality"] = "1:1"
        self.assertEqual([r[-1] for r in unpack(self.run_join().csv_bytes)[1:]],
                         [str(i) for i in reversed(range(len(keys)))])

    def test_keep_unmatched_marks_missing_and_never_drops(self):
        self.replace(self.l["member"], b"code,area,unselected\nk,,a\n")
        self.j["unmatched"] = "keep"
        result = self.run_join()
        self.assertEqual(len(unpack(result.csv_bytes)), 4)
        self.assertEqual([r[-1] for r in unpack(result.csv_bytes)[1:]], ["", "", ""])
        self.assertEqual((result.receipt.steps[0].matched, result.receipt.steps[0].unmatched), (1, 2))

    def test_reject_unmatched_fails_whole_join_without_row_values(self):
        self.replace(self.l["member"], b"code,area,unselected\nk,north,y\n")
        with self.assertRaisesRegex(bj.BundleJoinError, "^unmatched_fact_key$"):
            self.run_join()

    def test_unreferenced_duplicate_lookup_key_fails_not_only_matches(self):
        self.replace(self.l["member"], self.m[self.l["member"]] + b"UNUSED,x,1\nUNUSED,y,2\n")
        with self.assertRaisesRegex(bj.BundleJoinError, "^duplicate_lookup_key$"):
            self.run_join()

    def test_one_to_one_enforces_fact_uniqueness(self):
        self.j["cardinality"] = "1:1"
        with self.assertRaisesRegex(bj.BundleJoinError, "^duplicate_fact_key$"):
            self.run_join()

    def test_n_to_one_cannot_be_relabelled_as_many_to_many(self):
        self.j["cardinality"] = "M:N"
        with self.assertRaises(bj.BundleJoinError):
            self.run_join()

    def test_members_and_header_exact_not_inferred(self):
        a,p,m = fixture()
        for broken in ({}, {**m, "surprise.csv": b"no"}, {**m, "fact.csv": b"x"},
                       {**m, "fact.csv": bytearray(m["fact.csv"])}):
            with self.subTest(), self.assertRaises(bj.BundleJoinError):
                bj.apply_bundle_join(a,p,broken,expected_join_sha256=bj.validate_bundle_join(a,p))
        self.replace(self.l["member"], b"code,unselected,area\nk,any,attr\n")
        with self.assertRaises(bj.BundleJoinError):
            self.run_join()

    def test_prebody_rejects_unauthorized_or_implicit_selections(self):
        for changes in ({"fact_key": "id"}, {"lookup_key": "area"}, {"fact_key": "target"},
                        {"unmatched": "drop"}, {"as_of": "today"}, {"outputs": []},
                        {"outputs": [{"column": "unselected", "alias": "new"}]},
                        {"outputs": [{"column": "area", "alias": "TARGET"}]},
                        {"outputs": [{"column": "area", "alias": "area"}, {"column": "area","alias":"x"}]}):
            with self.subTest(changes=changes), self.assertRaises(bj.BundleJoinError):
                a,p,_ = fixture()
                p["joins"][0].update(changes)
                bj.validate_bundle_join(a,p)
        for field in self.j:
            with self.subTest(field=field), self.assertRaises(bj.BundleJoinError):
                _,p,_=fixture()
                del p["joins"][0][field]
                bj.validate_bundle_join(self.a,p)

    def test_admission_is_separate_no_target_or_unsupported_member_role(self):
        for changes in ({"kind":"outcome"}, {"kind":"temporal"}, {"eligible_attributes":["code"]},
                        {"permitted_pairs":[{"fact_key":"target","lookup_key":"code"}]}):
            with self.subTest(changes=changes), self.assertRaises(bj.BundleJoinError):
                a,p,_=fixture()
                a["lookups"][0].update(changes)
                bj.validate_bundle_join(a,p)

    def test_stale_pin_rejected_before_members_considered(self):
        old = bj.validate_bundle_join(self.a, self.p)
        self.j["unmatched"] = "keep"
        with self.assertRaisesRegex(bj.BundleJoinError, "^join_binding$"):
            bj.apply_bundle_join(self.a,self.p,None,expected_join_sha256=old)

    def test_private_lineage_binds_exact_lookup_ordinals_and_raw_bytes(self):
        before = self.run_join()
        self.replace(self.l["member"], b"code,area,unselected\nj,south,y\nk,north,x\n")
        after = self.run_join()
        self.assertEqual(after.csv_bytes, before.csv_bytes)
        self.assertNotEqual(before.receipt.lineage_sha256, after.receipt.lineage_sha256)
        self.assertNotEqual(before.receipt.receipt_sha256, after.receipt.receipt_sha256)
        self.assertNotEqual(before.receipt.join_sha256, after.receipt.join_sha256)
        self.replace(self.l["member"], self.m[self.l["member"]].replace(b"south,y", b"south,w"))
        altered = self.run_join()
        self.assertEqual(altered.csv_bytes, after.csv_bytes)
        self.assertNotEqual(altered.receipt.receipt_sha256, after.receipt.receipt_sha256)

    def test_unsafe_member_names_and_casefold_collisions(self):
        for name in ("../x.csv", "/a.csv", "C:/a.csv", "x\\z.csv", "a//b.csv",
                     "a/./b.csv", "not.zip", "FACT.CSV", "a.csv\0"):
            with self.subTest(name=name), self.assertRaises(bj.BundleJoinError):
                self.j["lookup_member"] = self.l["member"] = name
                bj.validate_bundle_join(self.a,self.p)

    def test_empty_keys_are_invalid_even_under_keep(self):
        self.j["unmatched"] = "keep"
        for raw in (b"id,zone,dept,target\ni,,a,1\n",b"id,zone,dept,target\ni,  ,a,1\n"):
            self.replace("fact.csv", raw)
            with self.assertRaisesRegex(bj.BundleJoinError, "^invalid_key$"):
                self.run_join()

    def test_bounded_reader_rejects_blank_rows_width_and_oversize_values(self):
        for row in (b"a,b\n", b"\n", b'v,"unterminated', b"x,1,2,\xff\n",
                    b"z,q,r,1\0\n", b"a," + b"x"*1025 + b",3,4\n"):
            with self.subTest(), self.assertRaises(bj.BundleJoinError):
                self.replace("fact.csv", b"id,zone,dept,target\n" + row)
                self.run_join()

    def test_rejects_identical_bytes_across_roles_and_literal_target_in_lookup(self):
        for changes in ({"sha256": self.a["fact"]["sha256"]},
                       {"columns": ["code", "area", "TARGET"]}, {"static_evidence_sha256": None}):
            with self.subTest(), self.assertRaises(bj.BundleJoinError):
                a,p,_ = fixture()
                a["lookups"][0].update(changes)
                bj.validate_bundle_join(a,p)

    def test_documentary_identity_is_bound(self):
        before = self.run_join()
        self.l["static_evidence_sha256"] = h(b"different edition of reference documentation")
        after = self.run_join()
        self.assertEqual(before.csv_bytes, after.csv_bytes)
        self.assertNotEqual(before.receipt.join_sha256, after.receipt.join_sha256)
        self.assertNotEqual(before.receipt.receipt_sha256, after.receipt.receipt_sha256)

    def test_generated_exact_join_and_lineage_against_nested_loop_oracle(self):
        rng = random.Random(681220)
        keys = ["001","1","+1","1.0","null","NA"," 23 ","å","a\u030a","\nZ","a,b",'X"Y']
        self.j["unmatched"]="keep"
        for trial in range(75):
            rng.shuffle(keys)
            active = rng.sample(keys, rng.randint(1,len(keys)))
            catalog = [[key, rng.choice(["", "aa", "x,y", "1", "01", "가", "line\r\nbreak"]), "-"]
                       for key in active]
            fact = [[str(i), rng.choice(keys), "D", "y"] for i in range(rng.randint(1,30))]
            self.replace("fact.csv",csv_bytes([self.a["fact"]["columns"],*fact]))
            self.replace(self.l["member"], csv_bytes([self.l["columns"],*catalog]))
            res = self.run_join()
            expected, ordinals, matched = [], [], 0
            for number, row in enumerate(fact,1):
                ordinal,value = next(((n,r[1]) for n,r in enumerate(catalog,1)
                                      if r[0] == row[1]),(0,""))
                ordinals.extend((number,ordinal))
                matched += bool(ordinal)
                expected.append(row+[value])
            with self.subTest(trial=trial):
                self.assertEqual(unpack(res.csv_bytes)[1:],expected)
                self.assertEqual(res.receipt.steps[0].matched,matched)
                raw_ordinals = b"".join(i.to_bytes(8,"big") for i in ordinals)
                self.assertEqual(res.receipt.lineage_sha256,h(b"bundle-join-lineage.v1\0"+
                    bytes.fromhex(res.receipt.join_sha256)+raw_ordinals))

    def test_lookup_fanout_cannot_expand_result_past_bound(self):
        self.replace(self.l["member"], b"code,area,unselected\nk," + b"x"*400+b",a\nj,"+b"x"*400+b",b\n")
        with patch.object(bj, "MAX_DATA_BYTES", 1024):
            with self.assertRaisesRegex(bj.BundleJoinError, "^output_bounds$"):
                self.run_join()

    def test_second_lookup_only_joins_on_original_fact_fields(self):
        self.m["dept.csv"] = b"d,descr\nA,aa\nB,bb\n"
        self.a["lookups"].append({"kind":"static_exogenous_immutable","member":"dept.csv",
            "columns":["d","descr"],"sha256":h(self.m["dept.csv"]),
            "static_evidence_sha256":h(b"invented dept docs"),
            "permitted_pairs":[{"fact_key":"dept","lookup_key":"d"}],"eligible_attributes":["descr"]})
        j2 = {"lookup_member":"dept.csv","fact_key":"dept","lookup_key":"d","cardinality":"N:1",
              "unmatched":"reject","outputs":[{"column":"descr","alias":"dept_name"}]}
        self.p["joins"].insert(0,j2)
        result=self.run_join()
        rows=unpack(result.csv_bytes)
        self.assertEqual(rows[0][-2:], ["dept_name","region_name"])
        self.assertEqual(rows[1][-2:], ["aa","north"])
        self.assertEqual([m.member for m in result.receipt.members],["fact.csv","dept.csv","catalog/region.csv"])
        for changes in ({"fact_key":"region_name"}, {"lookup_member":"catalog/region.csv"},
                        {"outputs":[{"column":"descr","alias":"REGION_name"}]}):
            with self.subTest(),self.assertRaises(bj.BundleJoinError):
                p=copy.deepcopy(self.p)
                p["joins"][0].update(changes)
                bj.validate_bundle_join(self.a,p)
        self.p["joins"].pop(0)
        with self.assertRaises(bj.BundleJoinError):
            self.run_join()


if __name__ == "__main__":
    unittest.main()
