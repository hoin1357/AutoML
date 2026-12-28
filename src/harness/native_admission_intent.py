"""Native v1/v2 pre-acquisition intent lineage; documentary identities only.

Compare both historical literal-ID and hashed-locator namespaces. Do not
upgrade/migrate spent rows, open sources, or infer content identity from
a descriptor, recipe, short filename, or generic edition label.
"""
from hashlib import sha256

_INTENT_TABLES = ('eq13_aliases', 'bundle15_aliases', 'loop16_aliases')


def native_intent_keys(source, *, bundle_publisher=None):
    keys = source._keys() | {'id:'+source.locator}
    for name in (source.family, *source.aliases):
        if name.startswith('https://'):
            # An exact HTTPS source locator can have been submitted earlier either
            # as an ID-only constituent alias or as a standalone locator-only key.
            keys.add('locator:'+sha256(name.encode('utf-8')).hexdigest())
    if bundle_publisher is not None:
        keys.add('bundle-edition:'+bundle_publisher.source_edition_sha256)
        keys.update('content:'+m.publisher_sha256 for m in (bundle_publisher.fact,*bundle_publisher.lookups)
                    if m.publisher_sha256 is not None)
    return tuple(sorted(keys))


def native_intent_available(registry, db, keys):
    slots = ','.join('?' for _ in keys)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for table in _INTENT_TABLES:
        if table in tables and db.execute(f'SELECT 1 FROM {table} WHERE key IN ({slots})',keys).fetchone():
            return False
    promised = tuple(k[len('content:'):] for k in keys if k.startswith('content:'))
    for ledger in registry._ledgers():
        with ledger._transaction(False) as store:
            if ledger is registry._intake and promised:
                # Intake observations use a separate durable content index, even
                # for committed source-only imports that never reached scoring.
                where = ','.join('?' for _ in promised)
                if store.execute(f'SELECT 1 FROM content WHERE digest IN ({where})',promised).fetchone():
                    return False
            if store.execute(f'SELECT 1 FROM aliases WHERE key IN ({slots})',keys).fetchone():
                return False
    return True
