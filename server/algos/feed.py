from datetime import datetime
from typing import Any

from peewee import ModelSelect, fn

from server import config
from server.database import Post

uri = config.FEED_URI
CURSOR_EOF = 'eof'


def _engagement_score(post: Post) -> int:
    return int(post.like_count or 0) + 2 * int(post.repost_count or 0)


def _cursor_time(value: str) -> datetime:
    """Read precise post timestamps and legacy Unix millisecond cursors."""
    if 'T' in value:
        return datetime.strptime(value, '%Y-%m-%dT%H:%M:%S.%f')
    try:
        return datetime.fromtimestamp(int(value) / 1000)
    except (OverflowError, OSError) as exc:
        raise ValueError('Malformed cursor') from exc


def _time_cursor(stamp: datetime, cid: str) -> str:
    return f'{stamp.isoformat(timespec="microseconds")}::{cid}'


def _visible_posts() -> ModelSelect[Post]:
    """Pick the earliest surviving copy independently of ranking and page cursors."""
    copy = Post.alias()
    stamp = fn.COALESCE(copy.created_at, copy.indexed_at)  # pragma: allowlist secret
    earliest = (
        copy.select(copy.uri)
        .where(copy.dedup_key == Post.dedup_key)
        .order_by(stamp, copy.uri)
        .limit(1)
    )
    return Post.select().where(Post.dedup_key.is_null() | (Post.uri == earliest))


def handler(cursor: str | None, limit: int) -> dict[str, Any]:
    limit = max(1, min(limit, 100))
    mode = config.RANKING_MODE

    if mode == 'engagement':
        return _handler_engagement(cursor, limit)
    if mode == 'created':
        return _handler_created(cursor, limit)
    return _handler_indexed(cursor, limit)


def _handler_indexed(cursor: str | None, limit: int) -> dict[str, Any]:
    posts = (
        _visible_posts()
        .order_by(
            Post.indexed_at.desc(),  # pragma: allowlist secret
            Post.cid.desc(),
        )
        .limit(limit)
    )

    if cursor:
        if cursor == CURSOR_EOF:
            return {'cursor': CURSOR_EOF, 'feed': []}
        cursor_parts = cursor.split('::')
        if len(cursor_parts) != 2:
            raise ValueError('Malformed cursor')
        stamp, cid = cursor_parts
        indexed_at = _cursor_time(stamp)  # pragma: allowlist secret
        posts = posts.where(
            ((Post.indexed_at == indexed_at) & (Post.cid < cid)) | (Post.indexed_at < indexed_at)
        )

    post_list = list(posts)
    feed = [{'post': post.uri} for post in post_list]
    next_cursor = CURSOR_EOF
    if post_list:
        last_post = post_list[-1]
        next_cursor = _time_cursor(last_post.indexed_at, last_post.cid)  # pragma: allowlist secret

    return {
        'cursor': next_cursor,
        'feed': feed,
    }


def _handler_created(cursor: str | None, limit: int) -> dict[str, Any]:
    # Prefer author created_at; fall back to indexed_at for legacy/null rows.
    post_time = fn.COALESCE(Post.created_at, Post.indexed_at)  # pragma: allowlist secret
    posts = _visible_posts().order_by(post_time.desc(), Post.cid.desc()).limit(limit)

    if cursor:
        if cursor == CURSOR_EOF:
            return {'cursor': CURSOR_EOF, 'feed': []}
        cursor_parts = cursor.split('::')
        if len(cursor_parts) != 2:
            raise ValueError('Malformed cursor')
        stamp, cid = cursor_parts
        created_at = _cursor_time(stamp)
        posts = posts.where(
            ((post_time == created_at) & (Post.cid < cid)) | (post_time < created_at)
        )

    post_list = list(posts)
    feed = [{'post': post.uri} for post in post_list]
    next_cursor = CURSOR_EOF
    if post_list:
        last_post = post_list[-1]
        stamp = last_post.created_at or last_post.indexed_at
        next_cursor = _time_cursor(stamp, last_post.cid)

    return {
        'cursor': next_cursor,
        'feed': feed,
    }


def _handler_engagement(cursor: str | None, limit: int) -> dict[str, Any]:
    # SQLite expression: likes + 2 * reposts, then recency, then cid.
    posts = (
        _visible_posts()
        .order_by(
            (Post.like_count + 2 * Post.repost_count).desc(),
            Post.indexed_at.desc(),
            Post.cid.desc(),
        )
        .limit(limit)
    )

    if cursor:
        if cursor == CURSOR_EOF:
            return {'cursor': CURSOR_EOF, 'feed': []}
        cursor_parts = cursor.split('::')
        if len(cursor_parts) != 3:
            raise ValueError('Malformed cursor')
        score_s, stamp, cid = cursor_parts
        score = int(score_s)
        indexed_at = _cursor_time(stamp)  # pragma: allowlist secret
        eng = Post.like_count + 2 * Post.repost_count
        posts = posts.where(
            (eng < score)
            | ((eng == score) & (Post.indexed_at == indexed_at) & (Post.cid < cid))
            | ((eng == score) & (Post.indexed_at < indexed_at))
        )

    post_list = list(posts)
    feed = [{'post': post.uri} for post in post_list]
    next_cursor = CURSOR_EOF
    if post_list:
        last_post = post_list[-1]
        position = _time_cursor(last_post.indexed_at, last_post.cid)  # pragma: allowlist secret
        next_cursor = f'{_engagement_score(last_post)}::{position}'

    return {
        'cursor': next_cursor,
        'feed': feed,
    }
