from datetime import UTC, datetime, timedelta
from pathlib import Path

import peewee

from server import config


def utc_now() -> datetime:
    """Naive UTC timestamp compatible with existing SQLite rows."""
    return datetime.now(UTC).replace(tzinfo=None)


_db_path = Path(config.DATABASE_PATH)
_is_memory = str(_db_path) == ':memory:'
if not _is_memory:
    _db_path.parent.mkdir(parents=True, exist_ok=True)

if _is_memory:
    # Plain ":memory:" is per-connection. FastAPI runs sync routes (e.g.
    # /healthz) on worker threads, so share one in-memory DB across them.
    # Keep at least one connection open (see connect() below) or SQLite
    # discards the shared database when the last connection closes.
    db = peewee.SqliteDatabase(
        'file:capital_region_feed?mode=memory&cache=shared',
        uri=True,
    )
else:
    db = peewee.SqliteDatabase(
        str(_db_path),
        pragmas={
            'journal_mode': 'wal',
            'synchronous': 'normal',
        },
    )


class BaseModel(peewee.Model):
    class Meta:
        database = db


class Post(BaseModel):
    uri = peewee.CharField(unique=True, index=True)
    cid = peewee.CharField()
    author_did = peewee.CharField(null=True, index=True)
    reply_parent = peewee.CharField(null=True, default=None)
    reply_root = peewee.CharField(null=True, default=None)
    match_reason = peewee.CharField(null=True, default=None)
    dedup_key = peewee.CharField(null=True)  # pragma: allowlist secret
    created_at = peewee.DateTimeField(null=True, index=True)
    indexed_at = peewee.DateTimeField(default=utc_now, index=True)
    like_count = peewee.IntegerField(default=0)
    repost_count = peewee.IntegerField(default=0)


class SubscriptionState(BaseModel):
    service = peewee.CharField(unique=True)
    cursor = peewee.BigIntegerField()


class AuthorLocalStats(BaseModel):
    """Per-author strong-match counts stored with the feed database."""

    author_did = peewee.CharField(primary_key=True)
    strong_match_count = peewee.IntegerField(default=0)
    last_strong_at = peewee.DateTimeField(null=True, index=True)


class AuthorDecision(BaseModel):
    """Decider keep/reject rows that earn or revoke author privileges.

    ``lane`` is ``mention`` for place, event, and allowlist candidates, and
    ``resident`` for the no-placename resident pass. Older rows predate the
    column and are treated as mention.
    """

    author_did = peewee.CharField(index=True)
    kept = peewee.BooleanField()
    decided_at = peewee.DateTimeField(default=utc_now, index=True)
    lane = peewee.CharField(default='mention', index=True)


def _ensure_columns() -> None:
    """Add columns introduced after the initial schema (SQLite has no auto-migrate)."""
    rows = db.execute_sql('PRAGMA table_info("post")').fetchall()
    columns = {row[1] for row in rows}
    if 'like_count' not in columns:
        db.execute_sql('ALTER TABLE "post" ADD COLUMN like_count INTEGER DEFAULT 0 NOT NULL')
    if 'repost_count' not in columns:
        db.execute_sql('ALTER TABLE "post" ADD COLUMN repost_count INTEGER DEFAULT 0 NOT NULL')
    if 'dedup_key' not in columns:
        db.execute_sql('ALTER TABLE "post" ADD COLUMN dedup_key TEXT')
    # Peewee creates model indexes before legacy tables have the column.
    db.execute_sql(
        'CREATE INDEX IF NOT EXISTS post_dedup_key ON post (dedup_key) WHERE dedup_key IS NOT NULL'
    )
    decision_rows = db.execute_sql('PRAGMA table_info("authordecision")').fetchall()
    decision_columns = {row[1] for row in decision_rows}
    if decision_rows and 'lane' not in decision_columns:
        db.execute_sql(
            'ALTER TABLE "authordecision" ADD COLUMN lane TEXT NOT NULL DEFAULT \'mention\''
        )


def create_tables() -> None:
    """Create feed tables, including decider soft-prior rows."""
    db.create_tables([Post, SubscriptionState, AuthorLocalStats, AuthorDecision])
    _ensure_columns()


if db.is_closed():
    db.connect()
    create_tables()


def prune_old_posts(retention_days: int | None = None) -> int:
    days = config.POST_RETENTION_DAYS if retention_days is None else retention_days
    cutoff = utc_now() - timedelta(days=days)
    deleted = Post.delete().where(Post.indexed_at < cutoff).execute()
    decision_cutoff = utc_now() - timedelta(days=config.SOFT_PRIOR_WINDOW_DAYS)
    AuthorDecision.delete().where(AuthorDecision.decided_at < decision_cutoff).execute()
    return deleted
