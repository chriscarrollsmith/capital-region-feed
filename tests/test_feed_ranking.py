"""Feed skeleton ranking mode tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

import pytest
from server.database import AuthorDecision, AuthorLocalStats, Post, SubscriptionState, db


@pytest.fixture()
def isolated_db() -> Any:
    db.connect(reuse_if_open=True)
    db.drop_tables([Post, SubscriptionState, AuthorLocalStats, AuthorDecision], safe=True)
    db.create_tables([Post, SubscriptionState, AuthorLocalStats, AuthorDecision])
    yield
    AuthorDecision.delete().execute()
    AuthorLocalStats.delete().execute()
    Post.delete().execute()


def _insert(
    *,
    key: str,
    indexed_at: datetime,
    created_at: datetime | None = None,
    like_count: int = 0,
    repost_count: int = 0,
    dedup_key: str | None = None,
) -> None:
    Post.create(
        uri=f'at://did:plc:test/app.bsky.feed.post/{key}',
        cid=f'cid{key}',
        author_did='did:plc:test',
        created_at=created_at,
        indexed_at=indexed_at,
        like_count=like_count,
        repost_count=repost_count,
        dedup_key=dedup_key,
        match_reason='strong_positive',
    )


@pytest.mark.parametrize('mode', ['indexed', 'created', 'engagement'])  # pragma: allowlist secret
def test_dedup_precedes_ranking_limit_and_cursor(isolated_db: None, mode: str) -> None:
    from server.algos.feed import handler

    now = datetime(2026, 7, 29, 18, 23)
    for i, key in enumerate(['older', 'original', 'copy', 'newer']):
        stamp = now + timedelta(minutes=i)
        _insert(
            key=key,
            indexed_at=stamp,  # pragma: allowlist secret
            created_at=stamp,
            like_count=100 if key == 'copy' else i,
            dedup_key='warning' if key in {'original', 'copy'} else None,
        )

    with patch('server.algos.feed.config.RANKING_MODE', mode):
        first = handler(None, 2)
        second = handler(first['cursor'], 2)
    assert [p['post'].split('/')[-1] for p in first['feed']] == ['newer', 'original']
    assert [p['post'].split('/')[-1] for p in second['feed']] == ['older']


def test_duplicate_cannot_reappear_beyond_cursor(isolated_db: None) -> None:
    from server.algos.feed import handler

    now = datetime(2026, 7, 29, 18, 23)
    for key in ('b', 'a'):
        _insert(
            key=key,
            indexed_at=now,  # pragma: allowlist secret
            like_count=int(key == 'a'),
            dedup_key='climate',
        )
    with patch('server.algos.feed.config.RANKING_MODE', 'engagement'):
        first = handler(None, 1)
        assert first['feed'][0]['post'].endswith('/a')
        assert handler(first['cursor'], 1)['feed'] == []


@pytest.mark.parametrize('mode', ['indexed', 'created', 'engagement'])  # pragma: allowlist secret
def test_cursor_preserves_distinct_bulletins_within_one_millisecond(
    isolated_db: None, mode: str
) -> None:
    from server.algos.feed import handler

    now = datetime(2026, 7, 29, 18, 23)
    for key, delay in [('z', 100), ('a', 200), ('b', 300)]:
        _insert(
            key=key,
            indexed_at=now + timedelta(microseconds=delay),  # pragma: allowlist secret
            created_at=now + timedelta(microseconds=min(delay, 200)),
            dedup_key=key,
        )
    with patch('server.algos.feed.config.RANKING_MODE', mode):
        cursor = None
        for key in ('b', 'a', 'z'):
            page = handler(cursor, 1)
            assert page['feed'][0]['post'].endswith('/' + key)
            cursor = page['cursor']
        assert handler(cursor, 1)['feed'] == []


def test_created_cursor_uses_same_tiebreaker_as_ordering(isolated_db: None) -> None:
    from server.algos.feed import handler

    now = datetime(2026, 7, 29, 18, 23)
    for i, key in enumerate(('z', 'a')):
        _insert(
            key=key,
            indexed_at=now + timedelta(seconds=i),  # pragma: allowlist secret
            created_at=now,
        )
    with patch('server.algos.feed.config.RANKING_MODE', 'created'):
        assert handler(None, 1)['feed'][0]['post'].endswith('/z')
        legacy = f'{int(now.timestamp() * 1000)}::cidz'
        assert handler(legacy, 1)['feed'][0]['post'].endswith('/a')


def test_migrate_existing_posts_without_grouping_them(isolated_db: None) -> None:
    from server.database import create_tables

    _insert(key='legacy', indexed_at=datetime(2026, 7, 29))  # pragma: allowlist secret
    db.execute_sql('ALTER TABLE post DROP COLUMN dedup_key')
    create_tables()
    create_tables()
    assert Post.get().dedup_key is None
    assert any(index.columns == ['dedup_key'] for index in db.get_indexes('post'))


def test_handler_engagement_orders_by_score(isolated_db: None) -> None:
    now = datetime.now(UTC).replace(tzinfo=None)
    _insert(key='low', indexed_at=now, like_count=1, repost_count=0)
    _insert(key='high', indexed_at=now - timedelta(hours=1), like_count=2, repost_count=2)

    with patch('server.algos.feed.config.RANKING_MODE', 'engagement'):
        from server.algos.feed import handler

        body = handler(None, 10)

    uris = [item['post'] for item in body['feed']]
    assert uris[0].endswith('/high')
    assert uris[1].endswith('/low')
    assert '::' in body['cursor']
    assert body['cursor'].count('::') == 2


def test_handler_created_prefers_author_time(isolated_db: None) -> None:
    now = datetime.now(UTC).replace(tzinfo=None)
    _insert(
        key='older-created',
        indexed_at=now,
        created_at=now - timedelta(days=2),
    )
    _insert(
        key='newer-created',
        indexed_at=now - timedelta(hours=3),
        created_at=now - timedelta(hours=1),
    )

    with patch('server.algos.feed.config.RANKING_MODE', 'created'):
        from server.algos.feed import handler

        body = handler(None, 10)

    uris = [item['post'] for item in body['feed']]
    assert uris[0].endswith('/newer-created')
    assert uris[1].endswith('/older-created')


def test_handle_engagement_increments_counts(isolated_db: None) -> None:
    from server.indexer import handle_event

    now = datetime.now(UTC).replace(tzinfo=None)
    uri = 'at://did:plc:test/app.bsky.feed.post/eng1'
    Post.create(
        uri=uri,
        cid='cideng1',
        author_did='did:plc:test',
        indexed_at=now,
        like_count=0,
        repost_count=0,
    )
    handle_event(
        {
            'operation': 'create',
            'engagement': 'like',
            'subject_uri': uri,
        }
    )
    handle_event(
        {
            'operation': 'create',
            'engagement': 'repost',
            'subject_uri': uri,
        }
    )
    row = Post.get(Post.uri == uri)
    assert row.like_count == 1
    assert row.repost_count == 1
