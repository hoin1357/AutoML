"""Trusted, host-only connector driver; no Library client, activation, or body access.

Transport callbacks receive native Library *arguments*, and must return the
unmodified tool result. They are not browser/worker input. Separate approval
and a trusted, independently recorded owner-private Library identity/head are
preconditions. A connector receipt is not an evaluation grant. No retry path.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from threading import Lock

from .recovery_checkpoint_mailbox import (
    _directory, _publish, _read, _sibling, _version, claim_checkpoint_request, confirm_checkpoint_readback,
)
from .recovery_epoch_guard import _digest, _id, _need
from .recovery_epoch_journal import RecoveryCheckpointJournal, _fixture_only_source, _hash
from .source_intake_reservation import ApprovedSource


@dataclass(frozen=True)
class PrivateLibraryPin:
    """Independently authorized stable file, owner-private directory and last known head."""
    library_file_id: str
    basename: str
    directory_id: str
    version: int
    checkpoint_sha256: str

    def __post_init__(self):
        _need(type(self.library_file_id) is str and re.fullmatch(r'[A-Za-z0-9_.:-]{1,256}', self.library_file_id))
        _need(type(self.directory_id) is str and re.fullmatch(r'[A-Za-z0-9_.:-]{1,256}', self.directory_id))
        _need(type(self.basename) is str and re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,150}\.json', self.basename))
        _version(self.version)
        _digest(self.checkpoint_sha256)

    def read_args(self):
        # No version_id: a successful historical read is NOT a current-head check.
        return {'read': [{'ref_id': self.library_file_id, 'mode': 'full', 'start_line': 1, 'max_lines': 1}]}


def _success(result):
    _need(type(result) is dict and result.get('isError', False) is False
          and type(result.get('structuredContent')) is dict,
          'Missing/unsuccessful Library result; stop without retry.')
    return result['structuredContent']


@dataclass(frozen=True)
class LibraryReadback:
    version: int
    content: bytes
    content_file_id: str


def checked_current_read(result, pin):
    """The native 'full' read exposes a one-line UTF-8 canonical journal. Reject clipping."""
    _need(type(pin) is PrivateLibraryPin)
    results = _success(result).get('results')
    _need(type(results) is list and len(results) == 1 and type(results[0]) is dict,
          'Incomplete Library checkpoint readback.')
    r = results[0]
    _need(r.get('library_file_id') == pin.library_file_id and r.get('name') == pin.basename
          and type(r.get('file_id')) is str and bool(r['file_id'])
          and r.get('warnings') == [] and r.get('has_more') is False
          and all(type(r.get(k)) is int and r[k] == 1 for k in ('start_line','end_line','total_lines'))
          and type(r.get('content')) is list and len(r['content']) == 1 and type(r['content'][0]) is str
          and type(r.get('version_id')) is str and re.fullmatch(r'(0|[1-9][0-9]{0,18})', r['version_id']),
          'Library current identity or one-line readback differs; no permit.')
    line = r['content'][0]
    _need(len(line) <= 4 * 1024 * 1024 and '\r' not in line and '\n' not in line,
          'Only bounded native journal text may be read.')
    raw = line.encode('utf-8')
    _need(type(r.get('size_bytes')) is int and 0 < len(raw) == r['size_bytes'] <= 4 * 1024 * 1024,
          'Missing or clipped Library current content.')
    v = _version(int(r['version_id']))
    _need(v == pin.version and _hash(raw) == pin.checkpoint_sha256, 'Library head differs from external pin.')
    RecoveryCheckpointJournal.read(raw)
    return LibraryReadback(v, raw, r['file_id'])


@dataclass(frozen=True)
class ReviewedTransition:
    """Out-of-band from approved project/card/app evidence; never copy from request."""
    source_binding_sha256: str
    phase: str
    evidence_sha256: str
    observed_content_sha256: tuple[str,...] = ()

    def verify(self,event):
        _digest(self.source_binding_sha256); _digest(self.evidence_sha256)
        _need(type(self.observed_content_sha256) is tuple)
        for h in self.observed_content_sha256:_digest(h)
        _need((self.source_binding_sha256,self.phase,self.evidence_sha256,tuple(sorted(self.observed_content_sha256)))
              == (event.source_binding_sha256,event.phase,event.evidence_sha256,event.observed_content_sha256),
              'Phase differs from independently reviewed operation; do not write.')


@dataclass(frozen=True, repr=False)
class ScoreReviewContext:
    """Trusted host-selected original app paths/source, not mailbox-derived values.

    The operator must know which live original app, private registry, reviewed
    card and scoring phase it is servicing. The independently read app parent
    metadata, role replay and score attestation are required even for fixtures.
    This context alone is not evidence or a grant; no permissive verifier can
    be supplied in place of the app's reconstruction.

    The remote journal stores the native spend commitment, not the full role
    attestation. The private parent and attestation records remain separate;
    the operator must independently reconstruct and match them on this live
    attempt. A journal digest alone cannot reconstruct or reissue that review.
    """
    project_dir: Path
    registry: object
    project_id: str
    bundle: bool
    source: ApprovedSource
    phase: str

    def __post_init__(self):
        _id(self.project_id)
        _need(type(self.source) is ApprovedSource and type(self.bundle) is bool
              and type(self.phase) is str and self.phase in ('confirmation','final'),
              'Expect independently selected score context.')
        _need(isinstance(self.project_dir,Path) and self.project_dir.is_absolute()
              and self.project_dir.name == self.project_id,
              'Expect the independently selected absolute app project path.')

    def verify(self, claim, *, binding, expected_binding_sha256, prior):
        from .model_lab.app_native_loop_process import read_native_loop_score_review
        from .recovery_score_attestation import verify_score_attestation

        root = _directory(self.project_dir, create=False)
        checkpoint = _directory(root/'checkpoint', create=False)
        _need(root.resolve() == root and checkpoint.resolve() == checkpoint
              and claim.request_path.absolute().parent == checkpoint,
              'Claim does not belong to selected private app project.')
        current = RecoveryCheckpointJournal.read(prior.content)
        event = RecoveryCheckpointJournal.read(claim.next_journal_bytes).events[-1]
        _need((event.family,event.source_binding_sha256,event.phase) ==
              (self.source.family,self.source.binding_sha256,self.phase),
              'Claim does not match independently selected source and phase.')
        expected = read_native_loop_score_review(root,self.registry,project_id=self.project_id,
                    bundle=self.bundle,source=self.source,phase=self.phase,binding=binding,
                    expected_binding_sha256=expected_binding_sha256,
                    expected_store_identity_sha256=binding.sha256,
                    current_version=prior.version,current_journal=current)
        verified = verify_score_attestation(checkpoint,expected=expected,
                    current_version=prior.version,current_journal=current)
        _need((verified.evidence_sha256,verified.grant.phase,verified.scope.source_binding_sha256,
               verified.scope.binding_sha256) == (event.evidence_sha256,event.phase,event.source_binding_sha256,
                                                   expected_binding_sha256)
              and (verified.ordered_roles[0][0]=='join') is self.bundle
              and not event.observed_content_sha256,
              'Score phase evidence differs from independent original-app review; no write.')
        return verified

    def verify_current_run(self, *, expected_binding_sha256):
        """Last lightweight live-state check after the expensive evidence audit.

        The authoritative audit already checked registry type, store IDs, source,
        reviewed project, original roles and runtime build pins. Re-read only the
        same pinned registry's metadata, not scores, model or population bytes.
        Cancellation/terminal transition may precede the mailbox abandonment
        marker; absence of that marker is not sufficient to authorize dispatch.
        """
        try:
            with self.registry._transaction(False) as db:
                identity=db.execute('SELECT recovery_binding_sha256 FROM identity').fetchall()
                run=db.execute('SELECT kind,source,stage,cancelled FROM loop16_runs WHERE id=?',
                               (self.project_id,)).fetchone()
            _need(identity==[(_digest(expected_binding_sha256),)]
                  and run==('bundle' if self.bundle else 'equivalence',self.source.binding_sha256,self.phase,0),
                  'Original app score run no longer current; do not dispatch.')
        except (OSError, sqlite3.Error, TypeError, AttributeError):
            raise ValueError('Original app score run state could not be verified; do not dispatch.') from None


def verify_write_scope(pin, prior, *, creation_result, metadata, current_private_scope):
    """Native metadata proves location/version, NOT its ACL. The host needs both.

    creation_result is the separately retained successful personal-root create
    result. metadata must be the intact native result metadata, from a fresh
    trusted search, never from the request. current_private_scope is a trusted
    host verifier of independent, current owner-private scope, not a default
    True flag. With no authoritative ACL or scope confirmation it must refuse.
    """
    d=_success(creation_result)
    _need(pin.directory_id=='personal-root:v1' and d.get('operation')=='create_library_file'
          and d.get('status')=='succeeded' and d.get('library_file_id')==pin.library_file_id
          and d.get('file_name')==pin.basename and d.get('directory_id')==pin.directory_id
          and type(d.get('current_version_number')) is int and d['current_version_number']==0
          and d.get('external_connectors_accessed') is False,
          'Missing independently retained personal-root creation evidence.')
    _need(type(metadata) is dict and metadata.get('kind')=='file' and metadata.get('surface')=='library'
          and metadata.get('model_generated') is True and metadata.get('mime_type')=='application/json'
          and metadata.get('name')==pin.basename and metadata.get('path')=='/'+pin.basename
          and metadata.get('library_file_id')==pin.library_file_id and metadata.get('file_id')==prior.content_file_id
          and metadata.get('version_id')==str(pin.version) and type(metadata.get('size_bytes')) is int
          and metadata['size_bytes']==len(prior.content),'Current native personal-root metadata differs.')
    _need(callable(current_private_scope) and current_private_scope(pin,prior.content_file_id) is True,
          'Current private and approved scope not independently established.')


class LibraryCheckpointTransaction:
    """Resume *only this live session*, and only across the two connector calls.
    
    `replace_args()` is consumable: dispatch exactly once. Any exception, timeout,
    cancellation, conflict or ambiguous delivery is terminal. The operation is
    burned even if the CAS committed before the connector failed to respond.
    """
    def __init__(self, claim, pin, payload, *, recheck=None):
        self._claim, self._pin, self._payload = claim, pin, payload
        self._recheck = recheck
        self._state, self._guard = 'prepared', Lock()

    def _verify_pending(self):
        path=self._claim.request_path

        def active():
            return not os.path.lexists(_sibling(path,'.abandoned')) and not os.path.lexists(_sibling(path,'.response.json'))

        _need(active()
              and _read(path)==self._claim.request_bytes
              and _read(_sibling(path,'.claim'))==self._claim.request_sha256.encode('ascii')
              and _read(self._payload)==self._claim.next_journal_bytes
              and active(),
              'Abandoned or changed prepared checkpoint; do not dispatch.')

    def replace_args(self):
        with self._guard:
            _need(self._state == 'prepared', 'Replacement already dispatched; do not retry.')
            # Any stale, abandoned, or locally changed proposal is terminal,
            # including a failed score review on dispatch after preparation.
            self._state = 'blocked'
            self._verify_pending()
            if self._recheck is not None:
                self._recheck()
                # A timeout/cancellation, substituted claim/request or edited
                # staged payload can appear while the role replay was running.
                self._verify_pending()
            self._state = 'dispatched'
        return dict(library_file_id=self._pin.library_file_id, file=str(self._payload),
                    expected_current_version=self._pin.version)

    def readback_args(self, replacement_result):
        with self._guard:
            _need(self._state == 'dispatched')
            self._state = 'blocked'
            d = _success(replacement_result)
            n = len(self._claim.next_journal_bytes)
            _need(d.get('operation') == 'replace_library_file' and d.get('status') == 'succeeded'
                  and d.get('library_file_id') == self._pin.library_file_id
                  and d.get('file_name') == self._pin.basename and d.get('directory_id') == self._pin.directory_id
                  and type(d.get('file_id')) is str and bool(d['file_id'])
                  and type(d.get('file_size_bytes')) is int and d['file_size_bytes'] == n
                  and type(d.get('current_version_number')) is int and d['current_version_number'] == self._pin.version+1
                  and d.get('external_connectors_accessed') is False,
                  'Uncertain or wrong Library replacement; stop without retry.')
            self._content_file = d['file_id']
            self._next = PrivateLibraryPin(self._pin.library_file_id,self._pin.basename,self._pin.directory_id,
                                           d['current_version_number'],_hash(self._claim.next_journal_bytes))
            # Complete returned native attachment xattrs, never execute shell input.
            attrs = d.get('xattrs')
            _need(type(attrs) is list and all(type(x) is dict and set(x) == {'name','value'}
                  and type(x['name']) is str and x['name'].startswith('user.')
                  and type(x['value']) is str for x in attrs), 'Invalid Library version metadata.')
            for attr in attrs:
                os.setxattr(self._payload,attr['name'],attr['value'].encode('utf-8'),follow_symlinks=False)
            self._state = 'awaiting_current'
            return self._next.read_args()

    def finish(self, current_read_result):
        with self._guard:
            _need(self._state == 'awaiting_current')
            self._state = 'blocked'
            back = checked_current_read(current_read_result, self._next)
            _need(back.content_file_id == self._content_file, 'Library payload identity changed after CAS.')
            response = confirm_checkpoint_readback(self._claim, committed_version=self._next.version,
                                                   readback_version=back.version,readback_journal_bytes=back.content)
            self._state = 'done'
            return response, self._next


def prepare_library_checkpoint(request_path, *, staging_directory, pin, prior_current_read,
                               binding, expected_binding_sha256, manifest, reviewed_transition, creation_result,
                               native_metadata, current_private_scope, score_review=None,
                               native_host_review=None, fixture_source=None):
    """Expose a canonical, validated CAS payload, never a caller-supplied raw body/path."""
    prior = checked_current_read(prior_current_read, pin)
    verify_write_scope(pin,prior,creation_result=creation_result,metadata=native_metadata,current_private_scope=current_private_scope)
    base = _directory(Path(staging_directory).absolute(),create=False)
    _need(base.resolve() == base and base != Path(request_path).parent.absolute(),
          'Use a separate controlled private staging directory.')
    claim = claim_checkpoint_request(request_path, binding=binding, expected_binding_sha256=expected_binding_sha256,
                                     manifest=manifest, expected_store_identity_sha256=binding.sha256,
                                     current_version=prior.version, current_journal_bytes=prior.content)
    event = RecoveryCheckpointJournal.read(claim.next_journal_bytes).events[-1]
    recheck = None
    if event.phase in ('confirmation','final'):
        _need(type(score_review) is ScoreReviewContext and reviewed_transition is None
              and native_host_review is None and fixture_source is None,
              'Score CAS requires independent app review, not a ReviewedTransition.')
        verified = score_review.verify(claim,binding=binding,expected_binding_sha256=expected_binding_sha256,prior=prior)

        def recheck():
            verify_write_scope(pin,prior,creation_result=creation_result,metadata=native_metadata,
                               current_private_scope=current_private_scope)
            _need(score_review.verify(claim,binding=binding,expected_binding_sha256=expected_binding_sha256,
                                      prior=prior) == verified,
                  'Independent score evidence changed after preparation; do not dispatch.')
            score_review.verify_current_run(expected_binding_sha256=expected_binding_sha256)
    elif native_host_review is not None:
        if event.phase=='closed':
            from .recovery_host_closed_review import NativeHostClosedReviewContext
            expected_review=NativeHostClosedReviewContext
        elif event.phase=='completed':
            from .recovery_host_completion_review import NativeHostCompletionReviewContext
            expected_review=NativeHostCompletionReviewContext
        else:
            from .recovery_host_review import NativeHostReviewContext
            expected_review=NativeHostReviewContext
        _need(type(native_host_review) is expected_review and reviewed_transition is None
              and score_review is None and fixture_source is None,
              'Native non-score CAS requires the exact phase-specific original app review.')
        if event.phase=='completed':
            from .recovery_host_completion_review import SupervisedHostCompletionObservation,NativeCompletionArchiveEvidence,CompletionEvidenceUnsupported
            source=native_host_review.source
            _need(type(source) is ApprovedSource and (event.family,event.source_binding_sha256)==(source.family,source.binding_sha256),
                  'Completion proof differs from the independently selected source.')
            source.__post_init__()
            try: _fixture_only_source(source)
            except ValueError:
                # A genuine supervisor and v3 record can now substantiate
                # prediction/restart, but cannot manufacture native ACL proof.
                # The available checkpoint connector scope evidence is
                # explicitly invented-fixture-only, and personal-root native
                # metadata is not an authoritative current owner-private ACL.
                # Do not dispatch or even stage a payload for an actual
                # source until both journal and archive have independently
                # authenticated real current ACL/approval observations.
                from .recovery_publication_backup import PreRestartObservation,ArchivedPublication
                wrapper=getattr(native_host_review,'wrapper',None)
                observation=getattr(native_host_review,'observation',None)
                archived=getattr(native_host_review,'archived',None)
                archive=getattr(native_host_review,'archive_evidence',None)
                _need(wrapper is not None and wrapper.base.fixture_only is False
                      and type(observation) is SupervisedHostCompletionObservation
                      and type(getattr(observation,'before',None)) is PreRestartObservation and observation.before.synthetic is False
                      and type(archived) is ArchivedPublication and archived.synthetic is False
                      and type(archive) is NativeCompletionArchiveEvidence,
                      'Actual completion requires exact supervised original prediction/restart and native archive evidence.')
                raise CompletionEvidenceUnsupported('Actual completed CAS unavailable: authoritative current owner-private journal and archive ACL proof is not available.')
        verified = native_host_review.verify(claim,binding=binding,expected_binding_sha256=expected_binding_sha256,
                                            manifest=manifest,prior=prior)
        _need(type(verified) is ReviewedTransition)
        verified.verify(event)

        def recheck():
            verify_write_scope(pin,prior,creation_result=creation_result,metadata=native_metadata,
                               current_private_scope=current_private_scope)
            _need(native_host_review.verify(claim,binding=binding,expected_binding_sha256=expected_binding_sha256,
                                            manifest=manifest,prior=prior)==verified,
                  'Independent native evidence changed after preparation; do not dispatch.')
            if event.phase!='completed':
                # Closed proof is based on the original still-current terminal
                # role, not a generic final state or an uncertain failure.
                native_host_review.verify_current_run(expected_binding_sha256=expected_binding_sha256)
    else:
        # The historical ReviewedTransition shortcut is not live evidence.
        # Allow it only for the explicitly pinned synthetic namespace that
        # the actual evaluator itself rejects. A live closed transition needs
        # the independent original terminal-role context, never this shortcut;
        # live completed remains unsupported without authenticated proof.
        _need(type(reviewed_transition) is ReviewedTransition and score_review is None)
        _fixture_only_source(fixture_source)
        _need((event.family,event.source_binding_sha256)==(fixture_source.family,fixture_source.binding_sha256),
              'Synthetic transition differs from independent fixture source.')
        reviewed_transition.verify(event)
    # Library names replacements from the uploaded local basename. Never invent
    # a differently named file, even for a concurrent/stale request.
    work = Path(tempfile.mkdtemp(prefix='one-replacement-',dir=base))
    payload = work / pin.basename
    _publish(payload,claim.next_journal_bytes)
    return LibraryCheckpointTransaction(claim,pin,payload,recheck=recheck)


def service_library_checkpoint(request_path, *, read, replace, staging_directory, pin, binding,
                               expected_binding_sha256, manifest, reviewed_transition, creation_result,
                               native_metadata, current_private_scope, score_review=None,
                               native_host_review=None, fixture_source=None):
    """Sync wrapper for a trusted action host; staged methods also accept async connector results."""
    op = prepare_library_checkpoint(request_path, staging_directory=staging_directory, pin=pin,
                                    prior_current_read=read(pin.read_args()),binding=binding,
                                    expected_binding_sha256=expected_binding_sha256,manifest=manifest,
                                    reviewed_transition=reviewed_transition,creation_result=creation_result,
                                    native_metadata=native_metadata,current_private_scope=current_private_scope,
                                    score_review=score_review,native_host_review=native_host_review,
                                    fixture_source=fixture_source)
    receipt = replace(op.replace_args())
    read_args = op.readback_args(receipt)
    return op.finish(read(read_args))
