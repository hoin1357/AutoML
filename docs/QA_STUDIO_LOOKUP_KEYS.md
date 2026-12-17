# Studio lookup keys and name mismatches

## Observed in the unchanged build

The assisted NYC preview selected a flight table and an airport lookup, with
the former's destination code matching the latter's airport code and unmatched
flight rows retained. The app rejected the two-table combination and retried
with a single-table instruction. The fixture was not renamed and the run did
not proceed to consultation, modeling or evaluation. Two independent
restrictions existed: the old combination path inferred a single common
column name, and it rejected unmatched base rows even for a left join.

## Prospective fix (separate branch)

The preview can provide one typed binding per selected lookup: table number,
base-side column, lookup-side column, and unmatched handling. The app verifies
the chosen columns against their own tables. It applies the same single-key
many-to-one left join to CSV and disk-backed data. An approved keep choice
preserves unmatched base rows with empty additions; reject remains the
default for inferred legacy joins. Blank or duplicate lookup keys are always
rejected, as are duplicate output columns. The base-side value, order, and
number of rows are preserved. An explicit lookup cannot be replaced by a
single table on retry. Composite keys and one-to-many joins are not added.

The private project profile records an explicit join receipt containing
table numbers, exact column pairs, unmatched policy, joined row count,
normalized source/output SHA-256 values and a deterministic binding hash.
It does not include row values or source paths. This does not change the
chronological validation or prove an actual future label was available.
Only synthetic local tests were run on this implementation branch.
