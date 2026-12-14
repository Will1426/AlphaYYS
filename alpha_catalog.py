"""Build the minimal local catalog without network requests or any image assets."""
from contextlib import closing
from pathlib import Path
import json
import os
import sqlite3
import tempfile

ROOT = Path(__file__).resolve().parent


def ensure_offline(root=ROOT):
    """Create once without overwriting an existing developer or player catalog."""
    target = Path(root) / 'data' / 'onmyoji.sqlite'
    if target.is_file():
        return target
    from catalog import SCHEMA
    from decision_catalog import refresh
    from shikigami_registry import registry

    roster = json.loads((ROOT / 'offline-roster.json').read_text('utf-8'))
    target.parent.mkdir(parents=True, exist_ok=True)
    version = roster['version']
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        staged = Path(work) / 'catalog.sqlite'
        with closing(sqlite3.connect(staged)) as db, db:
            db.executescript(SCHEMA)
            db.execute('INSERT INTO revision VALUES (?,?,?,?,?,?)',
                       (version, '2026-11-03T02:25:59Z', 'offline',
                        'https://github.com/Free-swallow1/dsh-onmyoji-guide/tree/'+version,
                        roster['credits'], '{}'))
            db.execute('INSERT INTO active VALUES (1, ?)', (version,))
            for ident, name, _, hp, atk, *stats in roster['units']:
                db.execute('INSERT INTO character_version VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                           (version, ident, name, '', None, atk, hp, *stats, '[]',
                            f'https://yys.huijiwiki.com/wiki/Data:Character/{ident}.json'))
            for ident, name, kind, suit, count in roster['sets']:
                db.execute('INSERT INTO soul_version VALUES (?,?,?,?,?,?,?)',
                           (version, ident, name, kind, suit, '', count))
            refresh(db, ROOT / 'public-defaults.json')
            for _, name, role, hp, atk, defense, speed, crit, damage, hit, resist, url in roster['extra']:
                db.execute('INSERT INTO decision_unit_patch VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
                           (name, role, '', None, url, atk, hp, defense, speed, crit, damage, hit, resist))
            owners = {r[0] for r in db.execute('SELECT name FROM decision_unit')}
            for name in owners.intersection(registry.names):
                for skill in registry.skills_of(name):
                    kind = {'basic':'普攻','passive':'被动'}.get(skill['kind'], '技能')
                    db.execute('INSERT OR IGNORE INTO decision_skill VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
                               (name, skill['name'], skill['slot'], skill['scope'], skill.get('cost'),
                                kind, None, skill.get('source') or 'local', 'kit', 'base', None, None, None))
        if not target.exists():
            os.replace(staged, target)
    return target

