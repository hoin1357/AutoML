"""Invented byte strings only; no files, authority, provider, or real data."""
import hashlib
import io
import stat
import unittest
import warnings
import zipfile
from unittest.mock import patch

from harness.model_lab import declarative_bundle_zip as bz


FACT = "observations/f.csv"
LOOKUP = "map/class.csv"
SECOND = "map/region.csv"
NOTE = "docs/README.txt"
FACT_BODY = b"id,x,label\nA,1,0\nB,2,1\n"
LOOKUP_BODY = b"key,value\nA,red\nB,blue\n"
SIMPLE = [(FACT, FACT_BODY), (LOOKUP, LOOKUP_BODY)]


def zbytes(items=SIMPLE, method=zipfile.ZIP_DEFLATED, *, stream=None, comment=b""):
    stream = io.BytesIO() if stream is None else stream
    with zipfile.ZipFile(stream, "w", method) as z:
        z.comment = comment
        for name, data in items:
            z.writestr(name, data)
    return stream.getvalue()


def extract(raw, lookup=(LOOKUP,), ignores=()):
    return bz.extract_bundle_zip(raw, fact_member=FACT, lookup_members=lookup, ignored_members=ignores)


class ZipEnvelopeTest(unittest.TestCase):
    def test_exact_raw_and_member_hashes_and_plan_order(self):
        for method in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            with self.subTest(method=method):
                second = (SECOND, b"code,direction\nwest,w\n")
                raw = zbytes([second, (NOTE, b"not a CSV"), *reversed(SIMPLE)], method,
                             comment=b"ordinary publisher comment")
                result = extract(raw, (LOOKUP, SECOND), (NOTE,))
                self.assertEqual(list(result.members), [FACT, LOOKUP, SECOND])
                self.assertEqual(result.members, dict([*SIMPLE, second]))
                self.assertEqual(result.archive_sha256, hashlib.sha256(raw).hexdigest())
                self.assertEqual(result.member_sha256,
                                 {k: hashlib.sha256(v).hexdigest() for k, v in [*SIMPLE, second]})
                self.assertNotIn("label", repr(result))

    def test_ignored_body_never_decoded_or_returned_but_in_archive_identity(self):
        results = []
        for note in (b"opaque A", b"opaque B"):
            with patch.object(bz, "_extract_one", wraps=bz._extract_one) as dispatch:
                result = extract(zbytes([*SIMPLE, (NOTE, note)]), ignores=(NOTE,))
                visited = [call.args[1][0].name for call in dispatch.call_args_list]
                self.assertEqual(visited, [FACT.encode(), LOOKUP.encode()])
                self.assertNotIn(NOTE, result.members)
                results.append(result)
        self.assertEqual(results[0].member_sha256, results[1].member_sha256)
        self.assertNotEqual(results[0].archive_sha256, results[1].archive_sha256)

    def test_unseekable_writer_uses_standard_data_descriptors(self):
        class Streaming(io.BytesIO):
            def seek(self, *args):
                raise io.UnsupportedOperation("not seekable")
        self.assertEqual(extract(zbytes(stream=Streaming())).members, dict(SIMPLE))

    def test_exact_member_set_before_extraction(self):
        for items, ignores in ((SIMPLE[:1], ()), (SIMPLE, (NOTE,)),
                               ([*SIMPLE, (NOTE, b"notes")], ()),
                               ([(FACT.upper(), FACT_BODY), SIMPLE[1]], ())):
            with self.subTest(items=items, ignores=ignores), patch.object(bz, "_extract_one") as run:
                with self.assertRaises(bz.BundleZipError):
                    extract(zbytes(items), ignores=ignores)
                run.assert_not_called()

    def test_duplicate_entries_and_aliases_are_rejected(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with self.assertRaises(bz.BundleZipError):
                extract(zbytes([SIMPLE[0], SIMPLE[0]]))
        for lookups, ignores in (((FACT,), ()), ((LOOKUP,), (LOOKUP.upper(),)),
                                ((LOOKUP, SECOND), ("map",)), ((LOOKUP,), ("Map/note",))):
            with self.assertRaises(bz.BundleZipError):
                bz.validate_bundle_zip_names(fact_member=FACT, lookup_members=lookups, ignored_members=ignores)

    def test_prebody_names_require_bounded_regular_relative_paths(self):
        for name in ("../x.csv", "safe/../x.csv", "/root.csv", "foo//x.csv", "a\\b.csv",
                     "c:/x.csv", "x.csv\0", "x.csv/", "é.csv", "file.xls", None,
                     "/".join(["x"] * 9) + ".csv", "a" * 81 + ".csv"):
            with self.subTest(name=name), self.assertRaises(bz.BundleZipError):
                bz.validate_bundle_zip_names(fact_member=name, lookup_members=(LOOKUP,))
        for lookups in ([], (), [LOOKUP], (LOOKUP, SECOND, "three.csv"), LOOKUP):
            with self.assertRaises(bz.BundleZipError):
                bz.validate_bundle_zip_names(fact_member=FACT, lookup_members=lookups)
        with self.assertRaises(bz.BundleZipError):
            bz.validate_bundle_zip_names(fact_member=FACT, lookup_members=(LOOKUP,),
                                         ignored_members=tuple(f"note{i}" for i in range(17)))

    def test_standard_timestamp_metadata_allowed_but_unknown_extensions_rejected(self):
        entry = zipfile.ZipInfo(NOTE)
        entry.extra = b"UT\x05\x00\x01\x00\x00\x00\x00"
        self.assertEqual(extract(zbytes([*SIMPLE, (entry, b"note")]), ignores=(NOTE,)).members,
                         dict(SIMPLE))
        entry.extra = b"XX\x01\x00x"
        with self.assertRaisesRegex(bz.BundleZipError, "^unsupported_zip$"):
            extract(zbytes([*SIMPLE, (entry, b"note")]), ignores=(NOTE,))

    def test_nonregular_file_or_unknown_method_even_if_ignored(self):
        info = zipfile.ZipInfo(NOTE)
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        with self.assertRaises(bz.BundleZipError):
            extract(zbytes([*SIMPLE, (info, b"example")]), ignores=(NOTE,))
        with self.assertRaises(bz.BundleZipError):
            extract(zbytes(method=zipfile.ZIP_BZIP2))

    def test_unsupported_header_flag_and_inconsistent_header_are_rejected(self):
        raw = zbytes(method=zipfile.ZIP_STORED)
        central = raw.index(b"PK\x01\x02")
        for at in (central + 8, 6):
            changed = bytearray(raw)
            changed[at] |= 1
            with self.assertRaises(bz.BundleZipError):
                extract(bytes(changed))

    def test_invalid_envelope_crc_and_size_have_safe_errors(self):
        raw = zbytes(method=zipfile.ZIP_STORED)
        bad_body = raw.replace(FACT_BODY, b"!" + FACT_BODY[1:], 1)
        for bad in (bad_body, raw[:-2], raw + b"extra", b"not-a-zip", b"", bytearray(raw), io.BytesIO(raw)):
            with self.assertRaises(bz.BundleZipError) as err:
                extract(bad)
            self.assertRegex(str(err.exception), r"^[a-z_]+$")

    def test_rejects_falsely_short_deflate_size_not_just_crc(self):
        raw = bytearray(zbytes())
        central = raw.index(b"PK\x01\x02")
        raw[22:26] = raw[central+24:central+28] = (len(FACT_BODY)-1).to_bytes(4, "little")
        with self.assertRaises(bz.BundleZipError):
            extract(bytes(raw))

    def test_archive_and_all_expanded_members_have_pre_inflate_limits(self):
        raw = zbytes([*SIMPLE, (NOTE, b"N" * 1200)])
        for patch_name, limit in (("_MAX_RATIO", 1), ("MAX_DATA_BYTES", len(raw) - 1),
                                  ("MAX_DATA_BYTES", len(raw) + 1)):
            with patch.object(bz, patch_name, limit), patch.object(bz, "_extract_one") as run:
                with self.assertRaisesRegex(bz.BundleZipError, "^zip_bounds$"):
                    extract(raw, ignores=(NOTE,))
                run.assert_not_called()

    def test_nonempty_extracted_members_only(self):
        with self.assertRaisesRegex(bz.BundleZipError, "^empty_zip_member$"):
            extract(zbytes([(FACT, b""), SIMPLE[1]]))
        self.assertEqual(extract(zbytes([*SIMPLE, (NOTE, b"")]), ignores=(NOTE,)).members, dict(SIMPLE))


if __name__ == "__main__":
    unittest.main()
