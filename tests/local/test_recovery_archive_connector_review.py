"""Opaque invented bytes and native-shaped dictionaries; no Library/file access."""
from dataclasses import asdict,replace

import pytest

from harness.recovery_epoch_journal import _hash
from harness.recovery_archive_connector_review import (
    ArchiveConnectorReview,ArchiveEvidenceUnsupported,PrivateArchivePin,PrivateArchiveScopeEvidence,
    verify_archive_connector_readback,
)


RAW=b'invented\x00archive\x81contents\nonly'
PIN=PrivateArchivePin('1'*32,'2'*64,'3'*64,_hash(RAW),len(RAW),'lib-invented','file-invented','fake.zip')
SCOPE=PrivateArchiveScopeEvidence(PIN.review_id,PIN.sha256,'4'*64,'5'*64,True,True)


def evidence(*,wrapped=True,signed=False):
    create={'isError':False,'structuredContent':dict(operation='create_library_file',status='succeeded',
                library_file_id=PIN.library_file_id,file_id=PIN.file_id,file_name=PIN.basename,
                directory_id=PIN.directory_id,current_version_number=PIN.version,
                file_size_bytes=len(RAW),external_connectors_accessed=False)}
    meta=dict(kind='file',surface='library',mime_type='application/zip',model_generated=True,is_shared=False,
              name=PIN.basename,path='/'+PIN.basename,library_file_id=PIN.library_file_id,
              file_id=PIN.file_id,version_id=str(PIN.version),size_bytes=len(RAW))
    attrs=[{'name':'user.library-file-version','value':str(PIN.version)}]
    transfer=dict(library_file_id=PIN.library_file_id,file_id=PIN.file_id,file_name=PIN.basename,
                   xattrs=attrs)
    if signed: transfer['download_url']='https://fixture.invalid/opaque-not-accessed'
    else: transfer['workspace_path']='/invented/workspace/fresh/fake.zip'
    result=dict(transfers=[transfer])
    mat={'isError':False,'structuredContent':{'result':result} if wrapped else result}
    return dict(creation_result=create,current_metadata=meta,
                materialize_args=dict(items=[PIN.materialize_item()],destination={'directory':'/invented/workspace/fresh'}),
                materialize_result=mat,materialized_bytes=RAW,original_bytes=RAW,
                installed_path='/invented/workspace/fresh/fake.zip',
                installed_xattrs=attrs+[{'name':'user.library-file-id','value':PIN.library_file_id}],
                scope_evidence=SCOPE,current_private_scope=lambda p,s:p==PIN and s==SCOPE)


@pytest.mark.parametrize('wrapped,signed',[(True,False),(False,True)])
def test_exact_archive_readback_and_one_shot_port(wrapped,signed):
    e=evidence(wrapped=wrapped,signed=signed)
    receipt=verify_archive_connector_readback(PIN,**e)
    assert set(asdict(receipt))=={'archive_pin_sha256','archive_sha256','archive_size_bytes',
                                  'current_scope_sha256','authorization_sha256'}
    assert receipt.archive_sha256==PIN.archive_sha256 and receipt.archive_size_bytes==len(RAW)
    callback=ArchiveConnectorReview(PIN,**e)
    assert callback(PIN.archive_sha256)==receipt.sha256
    with pytest.raises(ValueError,match='consumed'): callback(PIN.archive_sha256)


@pytest.mark.parametrize('location,key,bad',[
    ('create','operation','replace_library_file'),('create','library_file_id','other-lib'),
    ('create','file_id','other-file'),('create','file_name','wrong.zip'),('create','directory_id','other-root'),
    ('create','current_version_number',1),('create','current_version_number',False),('create','file_size_bytes',1),
    ('create','external_connectors_accessed',True),('create','status','failed'),
    ('meta','library_file_id','other-lib'),('meta','file_id','other-file'),('meta','version_id','1'),
    ('meta','version_id','00'),('meta','size_bytes',1),('meta','size_bytes',True),('meta','path','/another/fake.zip'),
    ('meta','name','wrong.zip'),('meta','is_shared',True),('meta','has_more',True),('meta','mime_type','text/plain'),
    ('transfer','file_id','other-file'),('transfer','library_file_id','other-lib'),('transfer','file_name','wrong.zip'),
    ('transfer','version_id','1'),('transfer','file_size_bytes',1),('transfer','warnings',['partial']),
    ('transfer','workspace_path','/invented/workspace/old/fake.zip'),
    ('transfer','truncated',True),('transfer','xattrs',[{'name':'user.library-file-version','value':'1'}]),
    ('transfer','xattrs',[{'name':'user.library-file-version','value':'0'},{'name':'user.library-file-id','value':'other'}]),
    ('args','file_id','other-file'),('args','library_file_id','other-lib'),('args','file_name','wrong.zip'),
    ('args','selector',{'kind':'partial'}),('args','relative_directory','elsewhere')])
def test_mismatched_native_result_does_not_establish_residency_and_burns_review(location,key,bad):
    e=evidence()
    targets={'create':e['creation_result']['structuredContent'],'meta':e['current_metadata'],
             'transfer':e['materialize_result']['structuredContent']['result']['transfers'][0],
             'args':e['materialize_args']['items'][0]}
    targets[location][key]=bad
    review=ArchiveConnectorReview(PIN,**e)
    with pytest.raises(ValueError): review(PIN.archive_sha256)
    with pytest.raises(ValueError,match='consumed'): review(PIN.archive_sha256)


@pytest.mark.parametrize('fault',['truncated','same_size_wrong_bytes','changed_original','wrong_attr','missing_attr',
           'scope_not_private','scope_not_approved','scope_wrong_review','scope_wrong_archive','scope_unverified','scope_bool_like',
           'wrong_digest','extra_transfer','text_read','missing_native_version','missing_create_id','wrong_installed_path','wrong_destination'])
def test_full_binary_identity_and_separate_scope_must_be_reviewed(fault):
    e=evidence(); requested_digest=PIN.archive_sha256; error=ValueError
    if fault=='truncated': e['materialized_bytes']=RAW[:-1]
    elif fault=='same_size_wrong_bytes': e['materialized_bytes']=b'X'+RAW[1:]
    elif fault=='changed_original': e['original_bytes']=b'X'+RAW[1:]
    elif fault=='wrong_attr': e['installed_xattrs']=[{'name':'user.library-file-id','value':'other'},{'name':'user.library-file-version','value':'0'}]
    elif fault=='missing_attr': e['installed_xattrs']=[]
    elif fault=='wrong_installed_path': e['installed_path']='/invented/workspace/old/fake.zip'
    elif fault=='wrong_destination': e['materialize_args']['destination']['directory']='/invented/workspace/../old'
    elif fault=='scope_not_private': e['scope_evidence']=replace(SCOPE,owner_private_only=False)
    elif fault=='scope_not_approved': e['scope_evidence']=replace(SCOPE,approved_archive_only=False)
    elif fault=='scope_wrong_review': e['scope_evidence']=replace(SCOPE,review_id='a'*32)
    elif fault=='scope_wrong_archive': e['scope_evidence']=replace(SCOPE,archive_pin_sha256='b'*64)
    elif fault=='scope_unverified': e['current_private_scope']=lambda *_:False
    elif fault=='scope_bool_like': e['current_private_scope']=lambda *_:1
    elif fault=='wrong_digest': requested_digest='c'*64
    elif fault=='extra_transfer': e['materialize_result']['structuredContent']['result']['transfers']*=2
    elif fault=='text_read':
        e['materialize_result']={'structuredContent':{'results':[dict(file_id=PIN.file_id,library_file_id=PIN.library_file_id,
            version_id='0',name=PIN.basename,size_bytes=len(RAW),has_more=False,content=['excerpt'])]}}
        error=ArchiveEvidenceUnsupported
    elif fault=='missing_native_version':
        e['materialize_result']['structuredContent']['result']['transfers'][0]['xattrs']=[]
        error=ArchiveEvidenceUnsupported
    elif fault=='missing_create_id':
        del e['creation_result']['structuredContent']['file_id']
        error=ArchiveEvidenceUnsupported
    review=ArchiveConnectorReview(PIN,**e)
    with pytest.raises(error): review(requested_digest)
    # The host cannot retry the same review after uncertainty or stale scope.
    with pytest.raises(ValueError,match='consumed'): review(PIN.archive_sha256)


def test_prior_scope_review_not_replayable_as_current_distinct_review():
    fresh=replace(PIN,review_id='d'*32)
    e=evidence()  # same intact bytes/identity but old independently approved review
    with pytest.raises(ValueError,match='scope'):
        ArchiveConnectorReview(fresh,**e)(fresh.archive_sha256)
