# Grouped-source development reservations

A grouped development run is **not** a new official evaluation right. The local
registry can recognize some duplicate sources; it cannot certify disjointness
from unregistered historical sources. The official gate always fails closed
with `grouped_source_freshness_unverified`. Do not substitute a user/LLM
attestation, a new project, an empty registry, or a new file digest for proof.

The host hashes the *original staged table* before splitting. It checks the
accepted target against the physical schema and, when supplied, verifies the
raw intake digest. The canonical source key includes sorted physical field
names and all original row signatures with multiplicity, but not the filename,
row/column order, target selection, or split seed. CSV and scalar Parquet are
compared by lossless scalar rendering (including decimal spellings and common
ISO timestamp formats); this is not fuzzy matching, entity resolution,
cross-schema mapping, or a conversion guarantee for lossy numeric/time data.
Conservative alias collisions, such as numeric-looking text IDs, block another
intake. **These normalized values are not modeling inputs or grouping rules.**

An independent SQLite transaction binds the source to the original raw bytes,
accepted target, ordered physical group columns, approved agreement hash, and
versioned split-policy hash (the host must include all split settings, including
seed). Only that exact registration can resume development. Reordered files,
alternate formats, and changed target, approval, seed or grouping cannot
reassign it. The same-schema, whole-row membership index also rejects an
incoming dataset that contains any recognizable row from a prior reservation
in this index. Concurrent conflicting registrations cannot both commit; a
failed overlap check rolls back all of the attempted registration.

The bounded preview supports comma-delimited staged UTF-8 CSV and simple
Parquet, at most 70 MB, 500,000 rows and 1,024 columns. Only the source/plan
receipt may leave the trusted host. Treat per-record digests as sensitive;
do **not** serialize the identity object or include it in role messages,
logs or customer reports. The source registry is a separate file under the
trusted referee ledger directory; it does not open, rewrite or populate
old sealed records or permit rescoring on recovery. Changing or deleting the
registry never establishes freshness. Real lineage connecting past and future
assessment scopes is still required before an official route can be enabled.