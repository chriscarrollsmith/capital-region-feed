"""Identify syndicated Albany weather bulletins without matching on prose."""

import re

_SYNDICATORS = {
    'did:plc:4pe7tzu7bdwxn7ipeqg3incr',  # aly.weather.im
    'did:plc:3bvo6hnztf6jd5gncrf7yf5w',  # aly.nws-bot.us
}

# Keep the VTEC action and timestamp: one event can have several extensions.
_BULLETIN = re.compile(
    r'https://mesonet\.agron\.iastate\.edu/(?:'
    r'vtec/f/[0-9]{4}-O-[A-Z]{3}-KALY-[A-Z]{2}-[A-Z]-[0-9]{4}_'
    r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}Z'
    r'|p\.php\?pid=[0-9]{12}-KALY-[A-Z]{4}[0-9]{2}-[A-Z0-9]{3,6}'
    r')'
)


def bulletin_key(author: str | None, facets: object) -> str | None:
    """Return the single bulletin URL, never a shared landing page or a bundle."""
    if author not in _SYNDICATORS or not isinstance(facets, list):
        return None

    key = None
    for facet in facets:
        if not isinstance(facet, dict) or not isinstance(features := facet.get('features'), list):
            return None
        for feature in features:
            if (
                not isinstance(feature, dict)
                or feature.get('$type') != 'app.bsky.richtext.facet#link'
            ):
                continue
            uri = feature.get('uri')
            if not isinstance(uri, str) or not _BULLETIN.fullmatch(uri):
                return None
            if key is not None and key != uri:
                return None
            key = uri
    return key
