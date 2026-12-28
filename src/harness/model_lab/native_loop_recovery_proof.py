"""Read-only checkpoint evidence checks inside the original v2 evaluator child.

No CAS, role call or phase authorisation is issued by this module. The
independent operator and its private mailbox are trusted; the child must see
the complete matching written acknowledgement, not a bare command/boolean.
"""
from pathlib import Path

from harness._artifact_io import json_bytes,sha256
from harness.recovery_epoch_guard import RecoveryEpochBinding,_digest,_id


def _need(ok):
    if not ok: raise ValueError("native_child_recovery_proof")


def reviewed_execution_card(source,planning_sha256,fixture_only,*,bundle_publisher=None,
                              member_aliases=None,ignored_members=()):
    """Reconstruct the reviewed documentary commitment from actual child inputs."""
    members=None
    if bundle_publisher is not None:
        members=dict(aliases={k:sorted(v) for k,v in member_aliases.items()},
            edition=bundle_publisher.source_edition_sha256,ignored=tuple(ignored_members),
            promised=sorted(m.publisher_sha256 for m in (bundle_publisher.fact,*bundle_publisher.lookups)
                            if m.publisher_sha256 is not None))
    kind='bundle' if members is not None else 'equivalence'
    return sha256(json_bytes(dict(schema='recovery-reviewed-source-card.v1',kind=kind,fixture=fixture_only,
                               source=source.binding_sha256,planning=planning_sha256,members=members)))


def _intent(project_id,source,card):
    return sha256(json_bytes(dict(schema='native-recovery-prebody-intent.v1',project_id=_id(project_id),
                                   source_binding_sha256=source.binding_sha256,reviewed_card_sha256=card)))


def checked_child_reader(reg,root,s,b,mode,config,*,bundle):
    from harness.equivalence_admission_runtime import _private
    from harness.native_loop_admission_runtime import VERSION
    from harness.recovery_runtime_gate import recovery_marked,runtime_build_pins,_require_documentary_aliases
    from harness.recovery_checkpoint_mailbox import RecoveryCheckpointReader
    if not recovery_marked(reg):
        _need(config['recovery_proof'] is None and config['recovery_binding_sha256'] is None)
        return None
    p=config['recovery_proof']
    _need(type(p) is dict and set(p)=={'expected_binding_sha256','epoch_id','expected_manifest_sha256',
                'expected_store_identity_sha256','expected_source_binding_sha256','initial_version',
                'expected_initial_checkpoint_sha256','intent_sha256'})
    root=_private(root)
    project_id=_id(root.parent.name)
    planning_sha256=_digest(b.scope.planning_sha256)
    if bundle: _require_documentary_aliases(s,b.bundle_descriptor)
    scope=dict(bundle_publisher=b.bundle_descriptor,member_aliases=config['member_aliases'],
               ignored_members=config['ignored_members']) if bundle else {}
    card=reviewed_execution_card(s,planning_sha256,mode=='invented_test_transport',**scope)
    expected=_intent(project_id,s,card)
    _need(expected==_digest(p['intent_sha256']) and s.binding_sha256==p['expected_source_binding_sha256']
          and config['recovery_binding_sha256']==p['expected_store_identity_sha256']==p['expected_binding_sha256'])
    with reg._transaction(False) as db:
        version,private_root=db.execute('SELECT version,private_root FROM loop16_location').fetchone()
        _need(db.execute('SELECT card_sha256 FROM loop17_reviewed WHERE project_id=?',(project_id,)).fetchone()==(card,)
              and version==VERSION and root==_private(_private(Path(private_root))/project_id)/'evaluator'
              and db.execute('SELECT kind,source,authority,stage,cancelled FROM loop16_runs WHERE id=?',(project_id,)).fetchone()==
              ('bundle' if bundle else 'equivalence',s.binding_sha256,planning_sha256,'acquiring',0)
              and db.execute('SELECT recovery_binding_sha256 FROM identity').fetchall()==[(p['expected_binding_sha256'],)])
    # Rebuild the independently pinned commitment from the child's actual
    # registry, three store IDs, code and installed dependency inventory.
    binding=RecoveryEpochBinding(p['epoch_id'],p['expected_manifest_sha256'],reg.store_id,
                                 *(l.store_id for l in reg._ledgers()),*runtime_build_pins())
    _need(binding.sha256==p['expected_binding_sha256'])
    for store,role in zip(reg._ledgers(),('intake','confirmation','final'),strict=True):
        with store._transaction(False) as db:
            _need(db.execute('SELECT epoch_id,manifest_sha256,binding_sha256,store_id,role FROM recovery_epoch_meta').fetchall()==
                  [(p['epoch_id'],p['expected_manifest_sha256'],p['expected_binding_sha256'],store.store_id,role)])
    reader=RecoveryCheckpointReader(_private(root.parent/'checkpoint'),**{k:v for k,v in p.items() if k!='intent_sha256'})
    reader.verify(source=s,phase='source',evidence_sha256=expected)
    return reader
