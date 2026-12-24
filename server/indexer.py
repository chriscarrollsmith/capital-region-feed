"""Apply matcher rules to Jetstream post events and update the DB."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from peewee import IntegrityError

from server import config
from server.author_priors import (
    author_has_soft_prior,
    author_is_resident,
    lane_for_reason,
    record_decision,
)
from server.content_filters import author_is_blocked, text_is_muted
from server.database import Post, db, prune_old_posts, utc_now
from server.decider import DECISION_KEEP_PREFIX, DECISION_REJECT_PREFIX
from server.logger import logger
from server.matcher import extract_alt_text, match_post
from server.weather import bulletin_key

_last_prune = utc_now()


def _parse_created_at(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        # Bluesky timestamps are ISO-8601; normalize Z.
        normalized = value.replace('Z', '+00:00')
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is not None:
            dt = dt.astimezone(UTC).replace(tzinfo=None)
        return dt
    except ValueError:
        return None


def _is_archived(created_at: datetime | None, *, reference: datetime | None = None) -> bool:
    """True when created_at is more than one day before ``reference``.

    ``reference`` defaults to wall clock. During Jetstream catch-up, pass the
    event's ``time_us`` so a lagged consumer does not drop the backlog as
    soon as wall-clock age crosses 24h.
    """
    if not created_at:
        return False
    ref = reference if reference is not None else utc_now()
    return ref - created_at > timedelta(days=1)


def _event_reference_time(event: dict[str, Any]) -> datetime | None:
    time_us = event.get('time_us')
    if not isinstance(time_us, int) or time_us <= 0:
        return None
    return datetime.fromtimestamp(time_us / 1_000_000, tz=UTC).replace(tzinfo=None)


def _maybe_prune() -> None:
    global _last_prune
    now = utc_now()
    if now - _last_prune < timedelta(minutes=30):
        return
    deleted = prune_old_posts()
    _last_prune = now
    if deleted:
        logger.info('pruned %s old posts', deleted)


def handle_engagement_event(event: dict[str, Any]) -> None:
    """Increment like/repost counts when engagement targets an indexed post."""
    operation = event.get('operation')
    subject_uri = event.get('subject_uri')
    kind = event.get('engagement')
    if operation != 'create' or not subject_uri or kind not in {'like', 'repost'}:
        return

    field = Post.like_count if kind == 'like' else Post.repost_count
    updated = Post.update({field: field + 1}).where(Post.uri == subject_uri).execute()
    if updated:
        logger.debug('engagement %s +1 for %s', kind, subject_uri)


def handle_event(event: dict[str, Any]) -> None:
    if event.get('engagement'):
        handle_engagement_event(event)
        return

    operation = event.get('operation')
    uri = event.get('uri')
    if not uri or not operation:
        return

    if operation == 'delete':
        deleted = Post.delete().where(Post.uri == uri).execute()
        if deleted:
            logger.debug('deleted %s', uri)
        return

    if operation != 'create':
        return

    record = event.get('record') or {}
    if config.IGNORE_REPLY_POSTS and record.get('reply'):
        return

    created_at = _parse_created_at(record.get('createdAt'))
    if config.IGNORE_ARCHIVED_POSTS and _is_archived(
        created_at, reference=_event_reference_time(event)
    ):
        return

    author_did = event.get('author')
    if author_is_blocked(
        author_did if isinstance(author_did, str) else None,
        blocklist_dids=config.BLOCKLIST_DIDS,
        blocklist_handles=config.BLOCKLIST_HANDLES,
    ):
        logger.debug('blocklisted %s', uri)
        return

    text = record.get('text') or ''
    alt_text = extract_alt_text(record.get('embed'))
    if text_is_muted(text, alt_text, keywords=config.MUTED_KEYWORDS):
        logger.debug('muted %s', uri)
        return

    langs = record.get('langs') or []
    if not isinstance(langs, list):
        langs = []
    author = author_did if isinstance(author_did, str) else None
    soft_prior_dids = {author} if author_has_soft_prior(author) else set()
    resident_dids = {author} if author_is_resident(author) else set()
    result = match_post(
        text,
        alt_text=alt_text,
        langs=langs,
        author_did=author,
        allowlist_dids=config.ALLOWLIST_DIDS,
        allowlist_handles=config.ALLOWLIST_HANDLES,
        soft_prior_dids=soft_prior_dids,
        resident_dids=resident_dids,
        embed=record.get('embed'),
        use_default_decider=True,
    )
    # A rejection revokes a mention-lane prior, or counts against residency.
    # A timeout (decision_unscored) does not.
    if result.reason.startswith(DECISION_REJECT_PREFIX):
        record_decision(author, kept=False, lane=lane_for_reason(result.reason))
    if not result.matched:
        return

    reply = record.get('reply') or {}
    parent = (reply.get('parent') or {}).get('uri')
    root = (reply.get('root') or {}).get('uri')

    try:
        with db.atomic():
            Post.insert(
                uri=uri,
                cid=event.get('cid') or '',
                author_did=author_did,
                reply_parent=parent,
                reply_root=root,
                match_reason=result.reason,
                dedup_key=bulletin_key(author, record.get('facets')),
                created_at=created_at,
                like_count=0,
                repost_count=0,
            ).execute()
    except IntegrityError:
        return

    if result.reason.startswith(DECISION_KEEP_PREFIX):
        record_decision(author, kept=True, lane=lane_for_reason(result.reason))

    logger.info('indexed %s reason=%s', uri, result.reason)
    _maybe_prune()
