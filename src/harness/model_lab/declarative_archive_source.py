"""Private evaluator mechanics for a single retrospective observation archive.

Observation dates order already-recorded rows. They are NOT publication,
availability, settlement, forecast-origin, or real-time eligibility clocks.
No model fit, source fetch, score, or implicit selection takes place here.
Only the typed LLM plan determines the half-open chronological populations.
"""
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import io

from harness._artifact_io import sha256
from harness.contracts.common import canonical_sha256
from harness.source_intake_reservation import ApprovedSource, CombinedDerivation
from .declarative_limits import MAX_DATA_BYTES, validate_csv_bounds, validate_shape_bounds
from .declarative_source_intake import NormalizationPlan
from .declarative_temporal_partition import (
    MIN_TRAINING_ROWS, MIN_VALIDATION_ROWS, MIN_CONFIRMATION_ROWS, parse_temporal_numeric,
)
from .declarative_temporal_receipt import TemporalPopulation


class ArchivePartitionRejected(ValueError):
    """Fixed private mechanical category; never includes physical row values."""
    _CATEGORIES=frozenset({"date_format_invalid","date_coverage_invalid","identity_invalid","partition_shape",
        "partition_invalid","search_numeric_invalid","partition_failed"})

    def __init__(self,category,message):
        self.category=category if type(category) is str and category in self._CATEGORIES else "partition_failed"
        super().__init__(message)


@dataclass(frozen=True, repr=False)
class ArchiveSourceMetadata:
    source: ApprovedSource
    normalization: NormalizationPlan
    descriptor_sha256: str
    plan_sha256: str

    def document(self):
        from dataclasses import asdict
        from .declarative_source_intake import normalization_plan_document
        return {**asdict(self),"normalization":normalization_plan_document(self.normalization)}

    @property
    def metadata_sha256(self):
        return canonical_sha256({"schema_version":"archive-source-metadata.v1",**self.document()})


def validate_archive_source_metadata(descriptor,plan,*,source,normalization,
                                     expected_descriptor_sha256,expected_plan_sha256,expected_source_binding_sha256):
    from .declarative_archive_plan import (
        ArchivePublisherDescriptor, ArchiveChronologyPlan, validate_archive_plan_against_descriptor,
    )
    if (type(source) is not ApprovedSource or type(normalization) is not NormalizationPlan
            or type(descriptor) is not ArchivePublisherDescriptor or type(plan) is not ArchiveChronologyPlan
            or source.binding_sha256!=expected_source_binding_sha256
            or source.descriptor_sha256!=expected_descriptor_sha256
            or descriptor.descriptor_sha256!=expected_descriptor_sha256
            or plan.plan_sha256!=expected_plan_sha256
            or normalization.digest!=source.normalization_sha256
            or normalization.columns!=tuple(col.name for col in descriptor.columns)):
        raise ValueError("Archive metadata, source or normalization identity differs.")
    validate_archive_plan_against_descriptor(plan,descriptor)
    return ArchiveSourceMetadata(source,normalization,expected_descriptor_sha256,expected_plan_sha256)


@dataclass(frozen=True, repr=False)
class ArchivePartitions:
    """Child-only population materialization. Never send the entire object."""
    derivation: CombinedDerivation
    receipt: object  # exact ArchivePartitionReceipt, constructed below
    folds: tuple[object,...]
    frozen_search_indices: tuple[int,...]
    frozen_search_csv: bytes
    confirmation_csv: bytes
    holdout_csv: bytes


def _observation_day(value, plan):
    from .declarative_archive_plan import parse_archive_observation_day
    return parse_archive_observation_day(value,plan.clock_format)


def _boundary_day(value):
    from .declarative_archive_plan import parse_archive_boundary_day
    return parse_archive_boundary_day(value)


def _scan(raw, plan, descriptor):
    """Check actual observation dates and documentary grain, not outcomes."""
    try:
        count=validate_csv_bounds(raw,max_header_chars=256)
    except ValueError:
        raise ArchivePartitionRejected("partition_shape","Invalid bounded archive CSV structure.") from None
    dates=[]
    seen=set()
    coverage=descriptor.observation_coverage
    low,high=_boundary_day(coverage.start),_boundary_day(coverage.end)
    with io.TextIOWrapper(io.BytesIO(raw),encoding="utf-8-sig",newline="") as stream:
        reader=csv.reader(stream,strict=True)
        header=next(reader)
        if header!=[col.name for col in descriptor.columns]:
            raise ArchivePartitionRejected("partition_shape","Archive schema differs from the approved descriptor.")
        date_pos=header.index(plan.observation_date_col)
        grain=[(header.index(name),descriptor.columns[header.index(name)].data_type) for name in plan.grain_columns]
        unique_date=descriptor.documented_row_grain.kind=="one_observation_per_date"
        seen_dates=set()
        for row in reader:
            if any("\x00" in value for value in row):
                raise ArchivePartitionRejected("partition_shape","Invalid archive row structure.")
            try:
                date=_observation_day(row[date_pos],plan)
            except (ValueError,TypeError,OverflowError):
                raise ArchivePartitionRejected("date_format_invalid","Invalid exact declared archive observation date.") from None
            if not low<=date<high:
                raise ArchivePartitionRejected("date_coverage_invalid","Observation date outside approved archive coverage.")
            if unique_date and date in seen_dates:
                raise ArchivePartitionRejected("identity_invalid","Archive observation-date grain overlaps.")
            if unique_date:
                seen_dates.add(date)
            if grain:
                # Numeric physical keys are compared as exact decimals,
                # not float-rounded or lexically padded representations
                # ("00", "0", "0.0" cannot become independent observations).
                values=[]
                for pos,kind in grain:
                    value=row[pos]
                    if not value or value!=value.strip():
                        raise ArchivePartitionRejected("identity_invalid","Archive physical observation grain is incomplete or ambiguous.")
                    if kind in {"number","integer"}:
                        try:
                            parse_temporal_numeric(value)
                        except ValueError:
                            raise ArchivePartitionRejected("identity_invalid","Invalid archive numeric grain.") from None
                        try:
                            key=Decimal(value)
                            if kind=="integer" and key!=key.to_integral_value():
                                raise ArchivePartitionRejected("identity_invalid","Archive integer grain is not integral.")
                        except InvalidOperation:
                            raise ArchivePartitionRejected("identity_invalid","Archive numeric grain is not canonical.") from None
                        values.append((kind,key))
                    else:
                        # Exact documented physical key identity. The
                        # observation parser has already validated the
                        # printed date or full local timestamp. Keep the
                        # full original timestamp here, not its day group;
                        # never infer locale, offset, category or UTC.
                        values.append((kind,value))
                identity=tuple(values)
                if identity in seen:
                    raise ArchivePartitionRejected("identity_invalid","Archive physical observation grain overlaps.")
                seen.add(identity)
            dates.append(date)
    if len(dates)!=count:
        raise ArchivePartitionRejected("partition_shape","Archive population differs from its exact row count.")
    return header,dates


def materialize_archive_partitions(normalized_csv,plan,descriptor,*,expected_source_sha256,
                                   expected_plan_sha256,descriptor_sha256,role_evidence_sha256):
    """Execute a single explicit chronological plan; keep same-date ties together.

    All physical observation values are interpreted only by the declared
    date-format grammar. Plan and documentary coverage boundaries remain
    ISO dates; no timestamp conversion or timezone inference is performed.
    Full keys and physical field values are unchanged by date grouping.
    Logical row ordinals refer to the original normalized whole archive,
    regardless of its physical ordering by date. All output CSVs maintain
    that source order, with canonical CRLF records. All non-final rows,
    including excluded gaps, form the private combined-derivation DEV slice.
    Only exact Search union/fold bytes and ordinals are releasable.
    """
    from .declarative_archive_plan import validate_archive_plan_against_descriptor
    from .declarative_archive_receipt import ArchiveFoldMaterialization, build_archive_partition_receipt
    validate_archive_plan_against_descriptor(plan,descriptor)
    if (type(normalized_csv) is not bytes or not 0<len(normalized_csv)<=MAX_DATA_BYTES
            or sha256(normalized_csv)!=expected_source_sha256
            or plan.plan_sha256!=expected_plan_sha256 or descriptor.descriptor_sha256!=descriptor_sha256):
        raise ArchivePartitionRejected("partition_invalid","Archive source or plan identity differs.")
    # Metadata only, including the held dates and declared grain. Numeric
    # outcomes/inputs outside Search are not inspected before their judge.
    header,dates=_scan(normalized_csv,plan,descriptor)
    fstart,fend,cstart,cend=(_boundary_day(value) for value in (
        plan.final_start,plan.final_end,plan.confirmation_start,plan.confirmation_end))
    final=tuple(i for i,date in enumerate(dates) if fstart<=date<fend)
    dev=tuple(i for i,date in enumerate(dates) if date<fstart)
    confirmation=tuple(i for i,date in enumerate(dates) if cstart<=date<cend)
    if len(dev)+len(final)!=len(dates) or len(final)<MIN_VALIDATION_ROWS or len(confirmation)<MIN_CONFIRMATION_ROWS:
        raise ArchivePartitionRejected("partition_invalid","Archive Confirmation or Final interval lacks required observations.")
    folds=[]
    frozen=set()
    for window in plan.search_windows:
        cutoff,start,end=(_boundary_day(value) for value in (window.train_cutoff,window.validation_start,window.validation_end))
        training=tuple(i for i,date in enumerate(dates) if date<cutoff)
        validation=tuple(i for i,date in enumerate(dates) if start<=date<end)
        if len(training)<MIN_TRAINING_ROWS or len(validation)<MIN_VALIDATION_ROWS:
            raise ArchivePartitionRejected("partition_invalid","Archive Search fold lacks required observations.")
        frozen.update(training);frozen.update(validation)
        folds.append((window,training,validation))
    if frozen & (set(confirmation)|set(final)) or not frozen<=set(dev):
        raise ArchivePartitionRejected("partition_invalid","Archive chronological population overlaps.")
    frozen=tuple(sorted(frozen))
    excluded=tuple(sorted(set(dev)-set(frozen)-set(confirmation)))
    memberships=[dev,final,frozen,confirmation,excluded,*[indices for _,train,valid in folds for indices in (train,valid)]]
    sets=[set(indices) for indices in memberships]
    numeric_positions=[header.index(name) for name in (*plan.feature_cols,plan.target_col)]
    with ExitStack() as stack:
        source=stack.enter_context(io.TextIOWrapper(io.BytesIO(normalized_csv),encoding="utf-8-sig",newline=""))
        buffers=[stack.enter_context(io.BytesIO()) for _ in memberships]
        streams=[stack.enter_context(io.TextIOWrapper(buf,encoding="utf-8",newline="")) for buf in buffers]
        writers=[csv.writer(stream,lineterminator="\r\n") for stream in streams]
        reader=csv.reader(source,strict=True)
        if next(reader)!=header:
            raise ArchivePartitionRejected("partition_shape","Archive header changed.")
        for writer in writers:
            writer.writerow(header)
        for ordinal,row in enumerate(reader):
            if ordinal in sets[2]:
                for pos in numeric_positions:
                    try:
                        parse_temporal_numeric(row[pos])
                    except ValueError:
                        raise ArchivePartitionRejected("search_numeric_invalid","Invalid exact archive Search numeric value.") from None
            for members,writer in zip(sets,writers,strict=True):
                if ordinal in members:
                    writer.writerow(row)
        for stream in streams:
            stream.flush()
        data=[buf.getvalue() for buf in buffers]
    for indices,raw in zip(memberships,data,strict=True):
        if indices:
            try:
                validate_shape_bounds(len(indices),len(header),len(raw))
            except ValueError:
                raise ArchivePartitionRejected("partition_shape","Archive projected population exceeds shape bounds.") from None
        elif len(raw)>MAX_DATA_BYTES:
            raise ArchivePartitionRejected("partition_shape","Archive projected empty slice exceeds capacity.")
    dev_raw,held_raw,frozen_raw,c_raw,excluded_raw=data[:5]
    fold_parts=tuple(ArchiveFoldMaterialization(window.fold_id,train,valid,data[5+2*i],data[6+2*i])
                     for i,(window,train,valid) in enumerate(folds))
    try:
        receipt=build_archive_partition_receipt(plan=plan,normalized_csv=normalized_csv,
            expected_full_sha256=expected_source_sha256,expected_plan_sha256=expected_plan_sha256,
            descriptor_sha256=descriptor_sha256,role_evidence_sha256=role_evidence_sha256,
            development_csv=dev_raw,development_indices=dev,final_csv=held_raw,final_indices=final,
            folds=fold_parts,frozen_search_csv=frozen_raw,frozen_search_indices=frozen,
            confirmation_csv=c_raw,confirmation_indices=confirmation,excluded_csv=excluded_raw,excluded_indices=excluded)
    except ValueError:
        raise ArchivePartitionRejected("partition_invalid","Archive partition proof differs from exact commitment.") from None
    full,dev_pop,held_pop=receipt.full_source,receipt.full_development,receipt.final
    derivation=CombinedDerivation(full.csv_sha256,dev_pop.csv_sha256,held_pop.csv_sha256,
        full.rows,dev_pop.rows,held_pop.rows,dev_pop.membership_sha256,held_pop.membership_sha256,
        expected_plan_sha256,role_evidence_sha256)
    return ArchivePartitions(derivation,receipt,fold_parts,frozen,frozen_raw,c_raw,held_raw)


def validate_archive_judge_population(raw,plan,descriptor,population,*,phase):
    """Judge-only semantic/shape check AFTER its one-use scoring reservation.

    Source-wide duplicate physical grain and date memberships were already
    checked at intake. This rechecks exact committed slice bytes, all dates
    and documentary grain. Numeric target and all approved feature values
    are inspected only now, not during Search.
    """
    if (phase not in {"confirmation","final"} or type(population) is not TemporalPopulation
            or type(raw) is not bytes or sha256(raw)!=population.csv_sha256):
        raise ValueError("Archive judge population differs from its commitment.")
    header,dates=_scan(raw,plan,descriptor)
    start,end=(_boundary_day(v) for v in (
        (plan.confirmation_start,plan.confirmation_end) if phase=="confirmation" else
        (plan.final_start,plan.final_end)))
    if len(dates)!=population.rows or not all(start<=date<end for date in dates):
        raise ValueError("Archive judge population interval or count differs.")
    pos=[header.index(name) for name in (*plan.feature_cols,plan.target_col)]
    with io.TextIOWrapper(io.BytesIO(raw),encoding="utf-8",newline="") as stream:
        reader=csv.reader(stream,strict=True)
        next(reader)
        for row in reader:
            for i in pos:
                parse_temporal_numeric(row[i])
