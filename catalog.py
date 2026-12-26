from pathlib import Path
ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "onmyoji.sqlite"
SCHEMA = """
CREATE TABLE IF NOT EXISTS revision(
    sha TEXT PRIMARY KEY, upstream_time TEXT NOT NULL, imported_utc TEXT NOT NULL, source_url TEXT NOT NULL,
    attribution TEXT NOT NULL, files_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS active(singleton INTEGER PRIMARY KEY CHECK(singleton=1), sha TEXT REFERENCES revision);
CREATE TABLE IF NOT EXISTS character_version(
    rev TEXT REFERENCES revision, id INTEGER, name TEXT NOT NULL, rarity TEXT NOT NULL, release_date TEXT,
    atk REAL, hp REAL, def REAL, spd REAL, cri REAL, crid REAL, efh REAL, efr REAL,
    aliases_json TEXT, wiki_data_url TEXT, PRIMARY KEY(rev,id), UNIQUE(rev,name));
CREATE TABLE IF NOT EXISTS skill_version(
    rev TEXT, character_id INTEGER, ordinal INTEGER, name TEXT NOT NULL, kind TEXT, orbs INTEGER, effect TEXT NOT NULL,
    before_awakening TEXT, levels_json TEXT, buffs_json TEXT, terms_json TEXT,
    PRIMARY KEY(rev,character_id,ordinal), FOREIGN KEY(rev,character_id) REFERENCES character_version);
CREATE TABLE IF NOT EXISTS soul_version(
    rev TEXT REFERENCES revision, id INTEGER, name TEXT, kind TEXT, suit_text TEXT, effect_text TEXT,
    effect_pieces INTEGER, PRIMARY KEY(rev,id), UNIQUE(rev,name));
CREATE TABLE IF NOT EXISTS icon_version(
    rev TEXT REFERENCES revision, filename TEXT, kind TEXT, owner TEXT, variant TEXT, rgb16 BLOB NOT NULL,
    PRIMARY KEY(rev,kind,filename));
CREATE VIEW IF NOT EXISTS shikigami AS SELECT c.* FROM character_version c JOIN active a ON a.sha=c.rev;
CREATE VIEW IF NOT EXISTS skill AS SELECT s.* FROM skill_version s JOIN active a ON a.sha=s.rev;
CREATE VIEW IF NOT EXISTS soul AS SELECT s.* FROM soul_version s JOIN active a ON a.sha=s.rev;
CREATE VIEW IF NOT EXISTS icon AS SELECT i.* FROM icon_version i JOIN active a ON a.sha=i.rev;
"""
