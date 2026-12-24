"""Syndication identifiers from Albany weather bots."""

import pytest
from server.weather import bulletin_key

_IEM = 'did:plc:4pe7tzu7bdwxn7ipeqg3incr'
_BASE = 'https://mesonet.agron.iastate.edu/'
_WARNING = _BASE + 'vtec/f/2026-O-NEW-KALY-FF-W-0022_2026-07-29T18:23Z'
_CLIMATE = _BASE + 'p.php?pid=202612222145-KALY-CDUS41-CLIALB'


def _facet(uri: str) -> dict[str, list[dict[str, str]]]:
    return {'features': [{'$type': 'app.bsky.richtext.facet#link', 'uri': uri}]}


def test_bulletin_key_preserves_event_action_time_and_station() -> None:
    urls = [
        _WARNING,
        _BASE + 'vtec/f/2026-O-CAN-KALY-FF-W-0022_2026-07-30T00:02Z',
        _BASE + 'vtec/f/2026-O-CAN-KALY-FF-W-0014_2026-07-29T10:30Z',
        _BASE + 'vtec/f/2026-O-EXT-KALY-FF-W-0017_2026-07-29T17:03Z',
        _BASE + 'vtec/f/2026-O-EXT-KALY-FF-W-0017_2026-07-29T19:09Z',
        _CLIMATE,
        _BASE + 'p.php?pid=202612222145-KALY-CDUS41-CLIGFL',
    ]
    assert [bulletin_key(_IEM, [_facet(url)]) for url in urls] == urls


@pytest.mark.parametrize(
    'facets',
    [
        None,
        [{'features': None}],
        [{'features': [{'$type': 'app.bsky.richtext.facet#mention', 'uri': _WARNING}]}],
        [_facet('https://www.weather.gov/ALY/')],
        [_facet(_BASE + 'lsr/?by=wfo&wfo=ALY&sts=202607291200&ets=202607291200')],
        [_facet(_WARNING.split('_')[0])],
        [_facet(_WARNING.replace('KALY', 'KCYS'))],
        [_facet(_WARNING), _facet(_CLIMATE)],
        [_facet(_WARNING), _facet('https://example.com/')],
    ],
)
def test_unidentified_or_multiple_bulletins_stay_separate(facets: object) -> None:
    assert bulletin_key(_IEM, facets) is None


def test_other_authors_can_discuss_the_same_bulletin() -> None:
    assert bulletin_key('did:plc:localreporter', [_facet(_WARNING)]) is None
