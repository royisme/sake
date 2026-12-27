"""SQLite schema + FTS5 sync triggers for the context-mode store."""

from __future__ import annotations

CONTEXT_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    public_id TEXT UNIQUE NOT NULL,
    session_id TEXT NOT NULL,
    label TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    raw_bytes INTEGER NOT NULL,
    returned_bytes INTEGER NOT NULL,
    is_auto INTEGER NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    heading TEXT NOT NULL,
    content TEXT NOT NULL,
    UNIQUE(source_id, chunk_index)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_porter USING fts5(
    heading, content, content='chunks', content_rowid='id',
    tokenize='porter unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_trigram USING fts5(
    heading, content, content='chunks', content_rowid='id',
    tokenize='trigram'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_porter(rowid, heading, content)
        VALUES (new.id, new.heading, new.content);
    INSERT INTO chunks_trigram(rowid, heading, content)
        VALUES (new.id, new.heading, new.content);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_porter(chunks_porter, rowid, heading, content)
        VALUES ('delete', old.id, old.heading, old.content);
    INSERT INTO chunks_trigram(chunks_trigram, rowid, heading, content)
        VALUES ('delete', old.id, old.heading, old.content);
END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_porter(chunks_porter, rowid, heading, content)
        VALUES ('delete', old.id, old.heading, old.content);
    INSERT INTO chunks_porter(rowid, heading, content)
        VALUES (new.id, new.heading, new.content);
    INSERT INTO chunks_trigram(chunks_trigram, rowid, heading, content)
        VALUES ('delete', old.id, old.heading, old.content);
    INSERT INTO chunks_trigram(rowid, heading, content)
        VALUES (new.id, new.heading, new.content);
END;
"""
