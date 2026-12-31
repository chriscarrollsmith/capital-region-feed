import json
from pathlib import Path
from typing import Any

import pytest
from server.allowlists import load_allowlist_dids, load_allowlist_handles
from server.matcher import extract_alt_text, match_post

ALL_CASES = json.loads(
    (Path(__file__).resolve().parents[1] / 'data' / 'eval_cases.json').read_text(encoding='utf-8')
)
# Gap cases (regression=false) are measured by scripts/eval_filter.py but not
# asserted here — they track known author/event recall misses until backlog
# items close them, without treating precision-gate drops as the only goal.
CASES = [c for c in ALL_CASES if c.get('regression', True)]

ALLOWLIST_HANDLES = load_allowlist_handles()
ALLOWLIST_DIDS = load_allowlist_dids()


@pytest.mark.parametrize('case', CASES, ids=[c['id'] for c in CASES])
def test_eval_case(case: dict[str, Any]) -> None:
    soft_prior_dids: set[str] = set()
    if case.get('soft_prior') and case.get('author_did'):
        soft_prior_dids.add(str(case['author_did']))
    langs = case.get('langs')
    result = match_post(
        case.get('text', ''),
        alt_text=case.get('alt_text', ''),
        langs=langs if isinstance(langs, list) else None,
        author_did=case.get('author_did'),
        author_handle=case.get('author_handle'),
        allowlist_dids=ALLOWLIST_DIDS,
        allowlist_handles=ALLOWLIST_HANDLES,
        soft_prior_dids=soft_prior_dids,
    )
    assert result.matched is bool(case['expected']), (
        f'{case["id"]}: expected={case["expected"]} got={result.matched} '
        f'reason={result.reason} note={case.get("note")}'
    )


def test_soft_prior_unlocks_bare_ambiguous_not_hard_negative() -> None:
    did = 'did:plc:softpriortest0000000000001'
    priors = {did}
    keep = match_post(
        'Dinner in Troy tonight.',
        author_did=did,
        soft_prior_dids=priors,
    )
    assert keep.matched is True
    assert keep.reason == 'soft_prior_ambiguous:troy'

    drop = match_post(
        'Dinner in Troy tonight.',
        author_did=did,
        soft_prior_dids=set(),
    )
    assert drop.matched is False
    assert drop.reason == 'ambiguous_no_context:troy'

    blocked = match_post(
        'Nice day in Albany Park.',
        author_did=did,
        soft_prior_dids=priors,
    )
    assert blocked.matched is False
    assert blocked.reason in {'hard_negative', 'entity_other:albany_park_chicago'}


def test_allowlist_did_matches_without_handle_or_placename() -> None:
    """Production Jetstream path: author DID only, no placename text."""
    assert ALLOWLIST_DIDS, 'allowlist_dids.txt must be populated for production recall'
    did = next(iter(sorted(ALLOWLIST_DIDS)))
    result = match_post(
        'Thanks for reading — more updates tomorrow.',
        author_did=did,
        allowlist_dids=ALLOWLIST_DIDS,
        allowlist_handles=ALLOWLIST_HANDLES,
    )
    assert result.matched is True
    assert result.reason == 'allowlist_did'


def test_event_local_venue_requires_cue_and_venue() -> None:
    keep = match_post('Tickets on sale for Saturday comedy night at Proctors. Doors at 7.')
    assert keep.matched is True
    assert keep.reason.startswith('event_local_venue:')

    no_cue = match_post('Proctors is a beautiful historic building downtown.')
    assert no_cue.matched is False

    off_region = match_post(
        'Tickets on sale for Saturday comedy night at The Fillmore. Doors at 7.'
    )
    assert off_region.matched is False

    bare_albany_event = match_post(
        "Don't miss the Albany Veterans Day Parade this Saturday downtown!"
    )
    assert bare_albany_event.matched is False


def test_hash_518_and_new_scotland_precision() -> None:
    """Bare #518 / New Scotland phrasing must not over-keep off-region posts."""
    assert match_post('Union Pacific West: #518 Per Metra realtime data.').matched is False
    assert match_post('Food truck Friday in the lot — come hang #518ny').matched is True
    assert match_post('Local 518 Music Fest this Saturday.').matched is True

    assert match_post('a new voice for a new Scotland radio schedule').matched is False
    assert (
        match_post(
            'Watch this',
            alt_text='Smoker with Blue White TShirt, New Scotland Shirt; music video',
        ).matched
        is False
    )
    assert match_post('Town board meets in New Scotland, NY on Tuesday.').matched is True

    # Upstate NY alone is broader than the Capital Region.
    assert (
        match_post(
            'So relieved they backed down.',
            alt_text='After backlash, Upstate NY school district pauses robot plan',
        ).matched
        is False
    )
    assert match_post('Albany in upstate is prettier in the fall').matched is True


def test_named_cap_region_events_and_nyc_context() -> None:
    eufuria = match_post("I'll be suiting and hanging out at Eufuria in Albany this weekend.")
    assert eufuria.matched is True
    assert eufuria.reason == 'strong_positive'

    alive = match_post('Official Alive at 5 After Party in Albany with Lespecial.')
    assert alive.matched is True
    assert alive.reason == 'strong_positive'

    nyc_context = match_post("They've never went bankrupt in Albany: NYC almost did in the '70s.")
    assert nyc_context.matched is True
    assert nyc_context.reason == 'albany_with_ny_context'

    # Generic bare-Albany events still drop (precision gate).
    generic = match_post('See you in Albany this weekend!')
    assert generic.matched is False
    assert generic.reason == 'bare_albany'


def test_capital_regional_spanish_is_not_strong_positive() -> None:
    """Spanish 'capital regional' must not match capital region\\b."""
    result = match_post(
        'durante el estallido en cada capital regional estaba copada por pacos. '
        'En todo Chile había un número impresionante de pacos.'
    )
    assert result.matched is False


def test_canadian_capital_region_is_hard_negative() -> None:
    result = match_post(
        'The footnote is that the capital region does have a 70mm IMAX screen, '
        'but the museum of history is useless. #CanadianInnovation',
        alt_text=(
            'Q&A: How The Odyssey new IMAX cameras were designed in Canada | BetaKit '
            'IMAX Theatres global president says the Canadian film company wants to redesign.'
        ),
    )
    assert result.matched is False

    # Victoria BC / #yyj talk-radio "capital region" is not NY.
    bc = match_post('Zooming out for a birds-eye view of capital region politics. #yyj #BCpoli')
    assert bc.matched is False

    # Greater Victoria / Livable CRD / Times Colonist "capital region" is not NY.
    victoria = match_post(
        'Mayoral candidates should answer transit surveys.',
        alt_text=(
            'Coalition of transit advocates to grade Greater Victoria candidates. '
            'Livable CRD plans to survey capital region candidates on housing.'
        ),
    )
    assert victoria.matched is False
    assert victoria.reason == 'hard_negative:canadian_capital_region'

    # RCAF Snowbirds flyovers / Times Colonist author handle.
    snowbirds = match_post(
        '',
        alt_text=(
            'Parkland Secondary grad Capt. Brendan Pellow will return to the capital '
            'region with the Snowbirds team on Monday.'
        ),
    )
    assert snowbirds.matched is False
    assert snowbirds.reason == 'hard_negative:canadian_capital_region'

    tc_handle = match_post(
        'Flyover returns to the capital region on Monday.',
        author_handle='timescolonist.bsky.social',
    )
    assert tc_handle.matched is False

    # NY Capital Region + Canada mention in passing can still keep.
    keep = match_post(
        'Capital Region exporters shipped goods to Canada through the Port of Albany (#AlbanyNY).'
    )
    assert keep.matched is True


def test_md_dc_capital_region_is_hard_negative() -> None:
    md = match_post(
        '7 things to do in the capital region, from Karol G to wine and jazz',
        alt_text=(
            "Things to do across Montgomery and Prince George's counties this week "
            'include festivals showcasing books, wine and jazz.'
        ),
    )
    assert md.matched is False
    assert md.reason == 'hard_negative:md_dc_capital_region'

    # Curly apostrophe as seen in AppView external descriptions.
    curly = match_post(
        '7 things to do in the capital region, from Karol G to wine and jazz',
        alt_text=(
            'Things to do across Montgomery and Prince George\u2019s counties this week '
            'include festivals showcasing books, wine and jazz.'
        ),
    )
    assert curly.matched is False

    # DC Snipers exhibit copy — "DC" alone is not a geo cue, but "DC Snipers" is.
    snipers = match_post(
        'It’s been nearly 24 years since the DC Snipers terrorized the capital region. '
        'Without Warning, an exhibit at the National Law Enforcement Museum.'
    )
    assert snipers.matched is False
    assert snipers.reason == 'hard_negative:md_dc_capital_region'

    # MoCo community media often omits Maryland in the body.
    mymc = match_post(
        'It’s been nearly 24 years since snipers terrorized the capital region.',
        author_handle='mymcmedia.bsky.social',
    )
    assert mymc.matched is False
    assert mymc.reason == 'hard_negative:md_dc_capital_region'

    # Baltimore Banner SMART-tool cards: capital region + BWI/Dulles/DCA, no Maryland token.
    bwi = match_post(
        'Feds to debut AI air traffic tool at BWI, DC-area airports before nationwide rollout',
        alt_text=(
            'Federal officials said this week that the Strategic Management of Airspace '
            'Routing Trajectories system, or SMART tool, is launching for the capital '
            "region's three main airports — BWI, Dulles and DCA — before expanding nationwide."
        ),
    )
    assert bwi.matched is False
    assert bwi.reason == 'hard_negative:md_dc_capital_region'

    # NY Capital Region keeps even if Maryland is mentioned in passing.
    keep = match_post(
        'Capital Region students visited museums in Maryland before returning to #AlbanyNY.'
    )
    assert keep.matched is True


def test_png_national_capital_district_is_hard_negative() -> None:
    png = match_post(
        'The National Capital District Provincial Health Authority (NCDPHA) has submitted '
        'its 2027 Annual Budget for Port Moresby and Motu Koitabu areas.'
    )
    assert png.matched is False

    keep = match_post(
        'Capital District aid groups sent supplies after floods in Port Moresby (#AlbanyNY).'
    )
    assert keep.matched is True


def test_troy_avenue_brooklyn_not_troy_ny() -> None:
    crown = match_post(
        'A major new development planned for the corner of Troy Avenue and East New York '
        'Avenue is prompting questions among Crown Heights residents.'
    )
    assert crown.matched is False
    assert crown.reason == 'hard_negative'

    keep = match_post('Architecture walking tour on River Street in Troy, NY.')
    assert keep.matched is True


def test_bay_area_albany_not_albany_ny() -> None:
    bay = match_post(
        'like obviously piedmont and atherton and albany should not exist. but we should '
        'seriously consider large-scale consolidation in the bay area like new york city '
        'did in 1898'
    )
    assert bay.matched is False
    assert bay.reason == 'hard_negative:albany_bay_area'

    keep = match_post('#AlbanyNY officials toured Bay Area transit projects before returning home.')
    assert keep.matched is True


def test_bay_area_albany_saratoga_multi_local_not_ny() -> None:
    bay = match_post(
        'various city/county consolidation concepts',
        alt_text=(
            'cupertino+saratoga+monte sereno+los gatos\n'
            'albany+berkeley+emeryville\noakland+piedmont'
        ),
    )
    assert bay.matched is False
    assert bay.reason == 'hard_negative:albany_bay_area'

    keep = match_post('Drive from Albany to Saratoga Springs for the races.')
    assert keep.matched is True


def test_stillwater_film_not_stillwater_ny() -> None:
    film = match_post(
        '',
        alt_text=(
            "Tom McCarthy's 'A Statement' to World Premiere at 64th New York Film Festival. "
            'It\'s been five years since "Stillwater," starring Matt Damon.'
        ),
    )
    assert film.matched is False
    assert film.reason == 'hard_negative:stillwater_film'

    keep = match_post('Stillwater, NY town board meets Tuesday.')
    assert keep.matched is True


def test_stillwater_road_lewis_co_not_stillwater_ny() -> None:
    road = match_post(
        '11 ESE Croghan [Lewis Co, NY] 911 Call Center reports Tstm Wnd Dmg — '
        'Multiple trees on wires on Stillwater Road.',
        author_handle='buf.nws-bot.us',
    )
    assert road.matched is False
    assert road.reason == 'hard_negative:stillwater_road'

    keep = match_post('Farmers market returns to Stillwater, NY this Saturday.')
    assert keep.matched is True


def test_troy_michigan_with_ny_context_not_troy_ny() -> None:
    odyssey = match_post(
        'a couple’s odyssey from Troy Michigan to Ithaca New York and their separate '
        'adventures after one of them seeks asylum in Canada once they hit Sarnia.'
    )
    assert odyssey.matched is False

    detroit = match_post(
        'New York City • August 25–28\nLas Vegas • September 10–12\nDetroit/Troy • September 28–30'
    )
    assert detroit.matched is False

    keep = match_post('Concert in Troy, NY tonight at the Music Hall.')
    assert keep.matched is True


def test_indiana_albany_saratoga_weather_not_multi_local() -> None:
    indiana = match_post(
        'Severe Thunderstorm Near Albany or 7 Miles NE of Muncie Moving SE At 50 MPH. '
        'Locations Impacted Include Muncie, Winchester, Union City, Albany, Eaton, '
        'Parker City, Farmland, Lynn, Selma, Ridgeville, Saratoga, Modoc & '
        'Ball State University. #inwx Details'
    )
    assert indiana.matched is False
    assert indiana.reason == 'hard_negative:indiana_albany_saratoga'

    keep = match_post('Drive from Albany to Saratoga Springs for the races.')
    assert keep.matched is True


def test_van_helderbergh_not_helderberg_escarpment() -> None:
    sculptor = match_post(
        'Pulpit of the Small Beguinage of Ghent, executed by Jan Baptist van Helderbergh, '
        '1731–1732.'
    )
    assert sculptor.matched is False

    keep = match_post('Hike the Helderberg Escarpment this weekend near #AlbanyNY.')
    assert keep.matched is True


def test_saratoga_amtrak_spac_jazz_without_ny_token() -> None:
    assert match_post('UNSAFE DE-BOARDING by Amtrak in Saratoga Springs').matched is True
    assert match_post('Show at SPAC in Saratoga Springs this Friday').matched is True
    assert (
        match_post(
            'From the Saratoga Jazz Festival to the Toying Around Block Party in Johnstown'
        ).matched
        is True
    )


def test_saratoga_avenue_subway_not_saratoga_springs() -> None:
    mta = match_post(
        'Uptown 3 trains are running with delays after we requested NYPD assistance for an '
        'unauthorized person on the tracks at Saratoga Av. #nyc #mta #subway'
    )
    assert mta.matched is False
    assert mta.reason == 'hard_negative'

    keep = match_post('March On Washington meetup in Saratoga New York this Thursday.')
    assert keep.matched is True


def test_louisiana_capital_region_is_hard_negative() -> None:
    la = match_post(
        'Governments across the Capital Region, including East Baton Rouge Parish, '
        'are preparing shelters ahead of the storm.'
    )
    assert la.matched is False
    assert la.reason == 'hard_negative:louisiana_capital_region'

    # WBRZ weather copy often omits Baton Rouge; gate on author handle.
    wbrz = match_post(
        'Storms are expected to move through the Capital Region overnight, '
        'but most of the rain should be out by sunrise.',
        author_handle='wbrz-mirror.bsky.social',
    )
    assert wbrz.matched is False
    assert wbrz.reason == 'hard_negative:louisiana_capital_region'

    # wbrznews2 (prefix, not a bare \bwbrz\b token) and Ascension Parish towns.
    wbrznews = match_post(
        'First day of qualifying ends for US House, local races across Capital Region.',
        author_handle='wbrznews2.bsky.social',
    )
    assert wbrznews.matched is False
    assert wbrznews.reason == 'hard_negative:louisiana_capital_region'

    ascension = match_post(
        'From St. Amant to Sorrento to Prairieville, we deliver portable storage across '
        'Ascension and the wider Capital Region.'
    )
    assert ascension.matched is False
    assert ascension.reason == 'hard_negative:louisiana_capital_region'

    # Indivisible BR GOTV pages say Capital Region; handle often omits parish names.
    indivis = match_post(
        'Join Team Jamie Davis Every Saturday for our GOTV Activation Day!! '
        'https://indivisiblebr.org/team-jamie-davis-super-saturday-gotv-activation-capital-region/',
        alt_text='Team Jamie Davis-SUPER SATURDAY-GOTV Activation-CAPITAL REGION',
        author_handle='indivisbatonrouge.bsky.social',
    )
    assert indivis.matched is False
    assert indivis.reason == 'hard_negative:louisiana_capital_region'

    keep = match_post(
        'Capital Region exporters shipped goods to Louisiana through the Port of Albany '
        '(#AlbanyNY).'
    )
    assert keep.matched is True


def test_pennsylvania_capital_region_is_hard_negative() -> None:
    pa = match_post(
        'Capital Region Water replaces manholes in Harrisburg through March.',
    )
    assert pa.matched is False

    forum = match_post(
        'Spent Sunday at the Pennsylvania Capital Region Stands Up forum on judicial retention.'
    )
    assert forum.matched is False

    # Harrisburg Day of Caring — Allison Hill is not Albany's United Way chapter.
    allison = match_post(
        'Brown Plus team members proudly participated in the United Way of the Capital '
        "Region's 2026 Day of Caring last Friday, helping Wildheart Ministries with litter "
        'removal along the sidewalks of Allison Hill!'
    )
    assert allison.matched is False
    assert allison.reason == 'hard_negative:pennsylvania_capital_region'

    harrisburg_job = match_post(
        'Senior Branch Premier Banker Capital District - 140207-PA-Harrisburg Capitol Job'
    )
    assert harrisburg_job.matched is False
    assert harrisburg_job.reason == 'hard_negative:pennsylvania_capital_region'

    keep = match_post('Capital Region students visited Harrisburg before returning to #AlbanyNY.')
    assert keep.matched is True
    assert (
        match_post(
            'United Way of the Capital Region Day of Caring volunteers downtown (#AlbanyNY).'
        ).matched
        is True
    )


def test_bogota_capital_district_is_hard_negative() -> None:
    bogota = match_post(
        '98-0002 Landed near Bogota, Bogotá Capital District, Colombia. Apx. flt. time 0 min.',
        author_handle='usairforcevip.bsky.social',
    )
    assert bogota.matched is False

    keep = match_post(
        'Capital District aid groups sent supplies after floods in Colombia (#AlbanyNY).'
    )
    assert keep.matched is True


def test_maryland_banner_capital_region_is_hard_negative() -> None:
    olney = match_post(
        '7 things to do in the capital region, including a free day of theater.',
        alt_text=(
            'Weekend guide for the capital region, including Olney Theatre Center '
            'and a water lantern festival in National Harbor.'
        ),
        author_handle='bannerpgcounty.bsky.social',
    )
    assert not olney.matched
    assert olney.reason == 'hard_negative:md_dc_capital_region'

    handle_only = match_post(
        '7 things to do in the capital region this weekend.',
        author_handle='bannermoco.bsky.social',
    )
    assert not handle_only.matched
    assert handle_only.reason == 'hard_negative:md_dc_capital_region'

    # Jetstream supplies DIDs only — handle gates never fire at ingest.
    did_only = match_post(
        'Things to do in the capital region, including Christmas jazz and '
        'last-minute gift shopping',
        alt_text=(
            'Here’s what to do in the capital region in the week leading up to '
            'Christmas, including festive holiday activities, last-minute shopping '
            'and a basketball showcase.'
        ),
        author_did='did:plc:h2iawbdcehlhmqjrs7ekmnwu',
    )
    assert not did_only.matched
    assert did_only.reason == 'hard_negative:md_dc_capital_region'

    keep = match_post('Capital Region exporters shipped goods through Maryland to #AlbanyNY.')
    assert keep.matched


def test_cfax_canadian_capital_region_long_window() -> None:
    # #yyj sits ~196 chars after "capital region" — beyond the old 160-char window.
    cfax = match_post(
        'Explore debates in the capital region with local callers weighing deer '
        'immunocontraception efforts, downtown street disorder, the role of advocacy '
        'groups in municipal politics and more. #yyj #BCpoli',
        author_handle='cfax1070.bsky.social',
    )
    assert cfax.matched is False
    assert cfax.reason == 'hard_negative:canadian_capital_region'

    handle_only = match_post(
        'Callers weigh in on deer control across the capital region this hour.',
        author_handle='cfax1070.bsky.social',
    )
    assert handle_only.matched is False
    assert handle_only.reason == 'hard_negative:canadian_capital_region'


def test_virginia_capital_region_is_hard_negative() -> None:
    va = match_post(
        'She notes the harm this merger can have for people across the Capital region.',
        alt_text='Opinion | Abigail Spanberger: Why I’m intervening in the Dominion-NextEra merger',
    )
    assert va.matched is False
    assert va.reason == 'hard_negative:virginia_capital_region'

    keep = match_post('Capital Region students visited Richmond before returning to #AlbanyNY.')
    assert keep.matched is True


def test_virginia_capital_district_hs_athletics_is_hard_negative() -> None:
    vhs = match_post(
        'Breaking down the Capital District: Season previews for Armstrong, Atlee, '
        'Varina, Highland Springs, Patrick Henry (Ashland), Mechanicsville, Henrico '
        'and Hanover.'
    )
    assert vhs.matched is False
    assert vhs.reason == 'hard_negative:virginia_capital_district'

    # Hashtag-only VA/MD "Capital Region" sweeps (word boundaries miss #VirginiaNews).
    sweep = match_post(
        'Huge Number of Illegal Immigrants Arrested in Massive Capital Region Sweep '
        '#CapitalRegion #VirginiaNews #MarylandNews',
        alt_text='Govs Spanberger, Moore Going to Be Big Mad As ICE Swoops Down on VA and MD',
    )
    assert sweep.matched is False
    assert sweep.reason in {
        'hard_negative:virginia_capital_region',
        'hard_negative:md_dc_capital_region',
    }

    keep = match_post(
        'Capital District students from Henrico County visited #AlbanyNY on a class trip.'
    )
    assert keep.matched is True


def test_germany_berlin_brandenburg_capital_region_is_hard_negative() -> None:
    de = match_post(
        'Announced at the Medienboard Berlin-Brandenburg Sundowner, Berlin State '
        'Secretary Michael Biel has revealed that the Berlin-Brandenburg capital '
        'region will have one million euros more for games funding.'
    )
    assert de.matched is False
    assert de.reason == 'hard_negative'

    keep = match_post('Capital Region orchestra plays Berlin repertoire this weekend in #AlbanyNY.')
    assert keep.matched is True


def test_louisiana_crpc_capital_region_planning_commission_is_hard_negative() -> None:
    crpc = match_post(
        'Gonzales council just greenlit a crucial $1.35 million grant application '
        'to enhance traffic signals on Highway 44. #GonzalesAscensionParish #LA',
        alt_text=(
            'Council authorized submission of a Capital Region Planning Commission '
            'carbon-reduction grant application to upgrade three traffic signals.'
        ),
    )
    assert crpc.matched is False
    assert crpc.reason == 'hard_negative'

    keep = match_post(
        'Capital Region exporters shipped goods to Louisiana through the Port of Albany '
        '(#AlbanyNY).'
    )
    assert keep.matched is True


def test_aircraft_type_suffix_ny_does_not_unlock_malta() -> None:
    jet = match_post(
        'A321-271NY, Wizz Air Malta, D-AVYQ, 9H-XLG (MSN 13123) | Fourth Flight '
        'XFW-XFW - Customer Acceptance Flight'
    )
    assert jet.matched is False
    assert jet.reason in {'hard_negative:malta_europe', 'ambiguous_no_context:malta'}

    keep = match_post('Malta, NY town board meets about the solar farm tonight.')
    assert keep.matched is True


def test_brunswick_pike_nj_is_hard_negative() -> None:
    pike = match_post(
        'BLUE BOX: 2542 BRUNSWICK PIKE, LAWRENCEVILLE NJ 08648 '
        'BLUE BOX: 1342 CENTRAL AVE, FAR ROCKAWAY NY 11691'
    )
    assert pike.matched is False
    assert pike.reason == 'hard_negative'

    keep = match_post('Town of Brunswick NY planning board meets Thursday.')
    assert keep.matched is True


def test_saratoga_maiden_watch_and_ccc_are_strong_positive() -> None:
    maiden = match_post(
        'American History and Forever Carina lead this week’s Maiden Watch after '
        'Aug. 22 maiden special weight races at Saratoga.'
    )
    assert maiden.matched is True
    assert maiden.reason == 'strong_positive'

    ccc = match_post(
        'In 1939, the CCC arrived at Saratoga. Young men cleared vegetation, '
        'removed fences, built roads and trails.'
    )
    assert ccc.matched is True
    assert ccc.reason == 'strong_positive'


def test_disney_saratoga_springs_not_multi_local() -> None:
    disney = match_post(
        'Room-by-room tour of the new Treehouse Villas at Saratoga Springs is out.\n'
        'https://www.wdwmagic.com/resorts/Treehouse-Villas-at-Disneys-Saratoga-Springs'
        '-Resort-and-Spa/news/06Aug2026.htm',
        author_handle='wdwmagic.bsky.social',
    )
    assert disney.matched is False
    assert disney.reason == 'hard_negative:disney_saratoga'

    resort = match_post("Staying at Disney's Saratoga Springs Resort next month.")
    assert resort.matched is False

    keep = match_post('Saratoga Springs, NY weekend at the Race Course.')
    assert keep.matched is True


def test_malta_europe_ais_not_multi_local() -> None:
    ais = match_post(
        'VesselAlert\nName: PRYSMIAN MARCO POLO\nMMSI: 249023000\n'
        'Callsign: 9HA6070\nType: Other\nFlag: Malta\n'
        'Dest.: ROTTERDAM\nSpeed: 6.9 kts'
    )
    assert ais.matched is False
    assert ais.reason == 'hard_negative:malta_europe'

    # Town of Malta / Rotterdam NY still keep with NY context.
    assert match_post('Malta, NY town board meets about the solar farm tonight.').matched is True
    assert match_post('Rotterdam, NY fire department open house this weekend.').matched is True


def test_troy_weight_is_not_troy_ny() -> None:
    assert (
        match_post(
            'Silver ecclesiastical chalice with Nelson & Nelson, NYC',
            alt_text='Very good condition. Weight: 10.8 troy. French and Dutch import marks.',
        ).matched
        is False
    )
    assert match_post('Antique spoon listed at 2 troy ounces — shipping from NYC.').matched is False
    # Real Troy NY + NYC still keeps.
    assert match_post('Heading from Troy to NYC for the weekend show.').matched is True


def test_new_albany_bus_station_does_not_block_empire_state_plaza() -> None:
    result = match_post(
        "Could the Empire State Plaza play host to Albany's next bus terminal?",
        alt_text="State Says 'Not So Fast' On New Albany Bus Station - Streetsblog Empire State",
    )
    assert result.matched is True
    # True New Albany IN/MS still drops.
    assert match_post('Weekend plans in New Albany, Indiana.').matched is False


def test_other_capital_region_phrases_are_hard_negatives() -> None:
    assert (
        match_post(
            'Sporty Group is hiring in Copenhagen, Capital Region Of Denmark, Denmark'
        ).matched
        is False
    )
    assert (
        match_post(
            'Grace Marion in our Capital Region Bureau and '
            'Jaylin Smith as our Delta Bureau reporter.'
        ).matched
        is False
    )


def test_new_brunswick_nova_scotia_not_multi_local() -> None:
    assert (
        match_post(
            'Police watchdog in New Brunswick and Nova Scotia is hiring an Indigenous investigator.'
        ).matched
        is False
    )
    # Town of Scotia / Brunswick NY still keep with NY context.
    assert match_post('Town board meets in Scotia, NY tonight.').matched is True
    assert match_post('Brunswick, NY planning board agenda posted.').matched is True


def test_wisconsin_east_troy_waterford_not_multi_local() -> None:
    assert (
        match_post(
            'Severe Thunderstorm Near E Troy Moving E. Locations Impacted Include '
            'E Troy, Wind Lake, Rochester, Waterford North, Troy Center. #wiwx'
        ).matched
        is False
    )
    # Cap Region Troy + Waterford still keep.
    assert match_post('Drive from Troy to Waterford for the farmers market.').matched is True


def test_galway_ireland_not_town_of_galway() -> None:
    assert (
        match_post(
            'Protecting human rights in New York and around the world as well.',
            alt_text="University of Galway's online publication Cois Coiribe.",
        ).matched
        is False
    )
    # Tourism itineraries: Ireland + Galway + NYC must not unlock Town of Galway NY.
    tourism = match_post(
        'Ireland is one of the safest places you will visit. NYC to Dublin is under '
        '6 hours. Start with Dingle, Galway, Kinsale. #VisitIreland #WildAtlanticWay'
    )
    assert tourism.matched is False
    assert tourism.reason == 'hard_negative:galway_ireland'
    # "Irish" (not only "Ireland") + Galway + New York must still drop.
    irish = match_post(
        'My latest adventures in and around Galway.',
        alt_text=(
            'Day Tripping from Galway | My Irish road trip envy started with a '
            'Facebook post I saw while still living in New York.'
        ),
    )
    assert irish.matched is False
    assert irish.reason == 'hard_negative:galway_ireland'
    # RTÉ Galway Bay / Connemara drama cards pair "New York detective" without Ireland.
    rte = match_post(
        'Wow I cannot wait for this on ITV.',
        alt_text=(
            'The Galway Bay Murders | RTÉ Following a family tragedy, a New York detective '
            'arrives in Connemara and finds herself at the centre of a chilling murder '
            'investigation.'
        ),
    )
    assert rte.matched is False
    assert rte.reason == 'hard_negative:galway_ireland'
    assert match_post('Town of Galway, NY board meets Thursday.').matched is True


def test_clifton_park_uk_cricket_not_ny() -> None:
    cricket = match_post(
        "Yorkshire make light work of Durham on Clifton Park's grand occasion",
        alt_text=(
            "Yorkshire make light work of Durham on Clifton Park's grand occasion | The Cricketer"
        ),
    )
    assert cricket.matched is False
    assert cricket.reason == 'hard_negative:clifton_park_uk'

    # Rotherham Show / .gov.uk Clifton Park is England, not NY.
    rotherham = match_post(
        'The Rotherham Show returns to Clifton Park, with one of its most vibrant programmes yet. '
        'www.rotherham.gov.uk/rotherham-show'
    )
    assert rotherham.matched is False
    assert rotherham.reason == 'hard_negative:clifton_park_uk'

    # Council Watersplash promos often omit "Rotherham" in the body.
    watersplash = match_post(
        "If you're planning a visit to Clifton Park during this school holidays, "
        "don't forget that the Watersplash is open.",
        author_handle='rotherhamcouncil.bsky.social',
    )
    assert watersplash.matched is False
    assert watersplash.reason == 'hard_negative:clifton_park_uk'

    # Bristol UK bus bots: Citylines / inbound route opposite Clifton Park.
    bristol = match_post(
        'The inbound 5 was right on time opposite Clifton Park. Wearing a '
        'Citylines East livery this far west is a mild geographical identity crisis.',
        author_handle='bristolbusbot.live',
    )
    assert bristol.matched is False
    assert bristol.reason == 'hard_negative:clifton_park_uk'

    assert match_post('Water main break on Carlton Road in Clifton Park, NY.').matched is True


def test_clifton_park_baltimore_md_not_ny() -> None:
    md = match_post(
        'Volunteers clean up part of Clifton Park on 9/11 in tribute to a young woman '
        'from Catonsville who perished on Flight 93.',
        alt_text='Tribute to 9/11 victim from Catonsville — www.wmar2news.com',
    )
    assert md.matched is False
    assert md.reason == 'hard_negative:clifton_park_md'
    assert (
        match_post('Farmers market opens Saturday in Clifton Park near #AlbanyNY.').matched is True
    )


def test_clifton_park_lakewood_oh_not_ny() -> None:
    lakewood = match_post(
        'Would you pay $2.25 million for this Lakewood home? The 1902 Clifton Park '
        'property mixes historic details, modern updates and access to a private beach.'
    )
    assert lakewood.matched is False
    assert lakewood.reason == 'hard_negative:clifton_park_oh'

    handle = match_post(
        'The 1902 Clifton Park property mixes historic details and modern updates.',
        author_handle='cleveland.com',
    )
    assert handle.matched is False
    assert handle.reason == 'hard_negative:clifton_park_oh'

    assert (
        match_post('Farmers market opens Saturday in Clifton Park near #AlbanyNY.').matched is True
    )


def test_california_capital_region_is_hard_negative() -> None:
    sac = match_post(
        'In recent years, numerous social clubs geared toward women in the capital region '
        'have sprung up.',
        alt_text='Sacramento meet-up clubs help women form community in adulthood.',
    )
    assert sac.matched is False
    assert sac.reason == 'hard_negative:california_capital_region'

    # SacBee cards may omit Sacramento in short body copy.
    handle = match_post(
        'Are social clubs in the capital region creating true friendships?',
        author_handle='sacbee.com',
    )
    assert handle.matched is False
    assert handle.reason == 'hard_negative:california_capital_region'

    keep = match_post('Capital Region students visited Sacramento before returning to #AlbanyNY.')
    assert keep.matched is True


def test_korea_capital_region_is_hard_negative() -> None:
    seoul = match_post(
        "Seoul and parts of Gyeonggi Province came under the capital region's first "
        'Heat Wave Emergency Warning on Monday, as record-breaking heat in southeastern '
        'South Korea spread westward.'
    )
    assert seoul.matched is False
    assert seoul.reason == 'hard_negative:korea_capital_region'

    keep = match_post(
        'Capital Region exporters shipped goods to Seoul through the Port of Albany (#AlbanyNY).'
    )
    assert keep.matched is True


def test_ukraine_capital_region_is_hard_negative() -> None:
    wire = match_post(
        'Russian missile and drone barrage in Ukrainian capital region kills at least 15'
    )
    assert wire.matched is False

    kyiv = match_post('Overnight strikes in the capital region near Kyiv killed 15 people.')
    assert kyiv.matched is False
    assert kyiv.reason == 'hard_negative:ukraine_capital_region'

    keep = match_post('Capital Region aid groups sent medical supplies to Kyiv from #AlbanyNY.')
    assert keep.matched is True


def test_russia_capital_region_is_hard_negative() -> None:
    russia = match_post(
        'Escalating drone campaign against Russian military infrastructure.\n'
        'Russia: Inland sabotage routes now threaten the capital region.'
    )
    assert russia.matched is False
    assert russia.reason == 'hard_negative:russia_capital_region'

    keep = match_post(
        'Capital Region aid groups shipped medical supplies to Moscow from #AlbanyNY.'
    )
    assert keep.matched is True


def test_malta_jfk_tourism_not_malta_ny() -> None:
    tourism = match_post(
        'eturbonews.com/endless-summ...',
        alt_text=(
            "Malta's Endless Summer for Americans goes until October 23. "
            "Delta's Nonstop New York JFK- Malta service. Malta Tourism USA explains."
        ),
    )
    assert tourism.matched is False
    assert tourism.reason == 'hard_negative:malta_europe'

    keep = match_post('Hiring store associates in Malta, NY this fall.')
    assert keep.matched is True


def test_saratoga_battlefield_and_racing_strong_positives() -> None:
    assert (
        match_post('Hear 18th-century fife & drum at Saratoga Battlefield this weekend.').matched
        is True
    )
    assert (
        match_post(
            "Ancient Egypt is the top pick in Saturday's $500,000 Christophe Clement at Saratoga."
        ).matched
        is True
    )
    assert (
        match_post('Survie makes her second Saratoga start after winning the Glens Falls.').matched
        is True
    )
    assert match_post('#Saratoga 8/14/26 Race 9 - Smart and Fancy projected odds').matched is True


def test_sudan_capital_region_is_hard_negative() -> None:
    sudan = match_post(
        "For more than a century, the Sunut Forest was an oasis in Khartoum, Sudan's capital.",
        alt_text=(
            "Three years into a brutal civil war, the country's capital region is awash "
            'in rubble, sewage and bodies.'
        ),
    )
    assert sudan.matched is False
    assert sudan.reason == 'hard_negative:sudan_capital_region'

    keep = match_post(
        'Capital Region aid groups shipped medical supplies to Khartoum from #AlbanyNY.'
    )
    assert keep.matched is True


def test_brussels_capital_region_hyphen_is_hard_negative() -> None:
    hyphen = match_post(
        'The Iris Festival celebrates the Brussels-Capital Region each year around 8 May.'
    )
    assert hyphen.matched is False

    spaced = match_post('Tourism board promotes the Brussels Capital Region this spring.')
    assert spaced.matched is False


def test_schenectady_hashtag_stuffing_is_not_strong_positive() -> None:
    """Compound hashtags must not unlock bare Schenectady strong positives."""
    spam = match_post(
        'Cleaning & Organization Cuts Cleanup Costs by 45%\n'
        '#schenectadyparkcleanup #tennisclubvolunteerguide #juneteenthcommunityevent'
    )
    assert spam.matched is False

    assert match_post('Schenectady City Council meets Tuesday at City Hall.').matched is True
    assert match_post('Computer repair service in Schenectady, NY.').matched is True


def test_scotia_montreal_not_village_of_scotia() -> None:
    osheaga = match_post(
        'New York five-piece WHATMORE introduced Osheaga audiences on the '
        'Scotia Forest Stage at Parc Jean-Drapeau.'
    )
    assert osheaga.matched is False
    assert osheaga.reason == 'hard_negative:scotia_montreal'

    cinema = match_post(
        'Wacky hijinks in modern day New York.',
        alt_text='Tuesday, August 4th, 2026 - 10:00 PM Cinéma Banque Scotia Montréal',
    )
    assert cinema.matched is False
    assert cinema.reason == 'hard_negative:scotia_montreal'

    assert match_post('Scotia, NY fire department open house this Saturday.').matched is True


def test_watervliet_mi_not_watervliet_ny() -> None:
    mi = match_post('RN Acute Inpatient Rehab - Watervliet, MI Job listing')
    assert mi.matched is False
    assert mi.reason in {'entity_other:watervliet_mi', 'hard_negative'}

    assert match_post('Watervliet, NY water main break on 19th Street.').matched is True


def test_the_egg_with_albany_is_strong_positive() -> None:
    """The Egg + Albany keeps even without explicit NY (tour footnotes, PT copy)."""
    assert match_post('show especial para familiares e amigos no The Egg, em Albany.').matched
    assert match_post('Family-and-friends show at The Egg in Albany.').matched


def test_saratoga_venue_cues_without_ny() -> None:
    """Caffe Lena / High Rock Park imply Saratoga Springs NY even without ', NY'."""
    caffe = match_post('Got to see Rory Block over the weekend at Caffe Lena in Saratoga Springs.')
    assert caffe.matched is True

    accented = match_post(
        'An Evening with Jane Monheit: Live at Caffè Lena, Saratoga Springs, July 2024.'
    )
    assert accented.matched is True
    assert accented.reason == 'strong_positive'

    high_rock = match_post(
        'We are popping up again in SARATOGA SPRINGS in September at High Rock Park Pavilions!'
    )
    assert high_rock.matched is True


def test_ny_dot_abbrev_and_nys_are_ny_context() -> None:
    """Wire datelines use N.Y.; locals often write NYS for New York State."""
    assert match_post('SARATOGA SPRINGS, N.Y. — Local Knowledge wins the Amsterdam Stakes.').matched
    assert match_post('ALBANY, N.Y. (WRGB) — Lawmakers met in the state Capitol.').matched
    assert match_post('MALTA, N.Y. (WNYT) – Deputies tracked a missing person.').matched
    assert match_post(
        'I moved all the way to Albany and I am still far from Rochester, best city in NYS.'
    ).matched


def test_troy_hyphenated_name_not_troy_ny() -> None:
    """Hyphenated troy- names/domains must not unlock via New York art titles."""
    assert (
        match_post(
            'Snow in New York print sold. See troy-caperton.pixels.com — email troy@example.com'
        ).matched
        is False
    )
    assert match_post('Heading from Troy to NYC for the weekend show.').matched is True


def test_galway_united_waterford_not_multi_local() -> None:
    ireland = 'Galway United 0-0 Waterford\n\nGalway United:\n-\n\nWaterford:\n-'
    assert match_post(ireland).matched is False
    assert match_post('Drive from Galway to Waterford for the farmers market.').matched is True


def test_bethlehem_pa_not_town_of_bethlehem_ny() -> None:
    assert (
        match_post(
            'Two shows in PA and one in NYC.\n\nFri 8/21 - Bethlehem, PA\n'
            'Sat 8/22 - Philly, PA\nSun 8/23 - Brooklyn, NY'
        ).matched
        is False
    )
    assert match_post('Town of Bethlehem, NY board meeting tonight.').matched is True


def test_waterford_ct_not_waterford_ny() -> None:
    assert (
        match_post(
            'Waterford town beach, meets rocky area, where fisherman often sit patiently. '
            'Ferry from New London CT. to Long Island NY, in the background.'
        ).matched
        is False
    )
    assert match_post('Town of Waterford, NY board meeting tonight.').matched is True


def test_donna_troy_not_troy_ny() -> None:
    assert (
        match_post(
            "GREEN LANTERN #68 | Nov '95\n"
            'Can Kyle and Donna Troy stop Mr. Freeze before he puts the city of '
            'New York on ice forever?'
        ).matched
        is False
    )
    assert match_post('Dinner in Troy, New York tonight.').matched is True


def test_loudonville_ohio_not_loudonville_ny() -> None:
    assert (
        match_post('Advantage Air Heating & Cooling HVAC Contractor in Loudonville, OH').matched
        is False
    )
    hashtag = match_post(
        '#Ohio voter alert #Parma #Brunswick #Wooster #Loudonville #Massillon #Canton'
    )
    assert hashtag.matched is False
    assert hashtag.reason == 'hard_negative:loudonville_oh'
    assert match_post('Road work begins in Loudonville near Albany this week.').matched is True
    # Ohio high-school soccer (Waynedale / Golden Bears) without ", OH".
    soccer = match_post(
        'In a thrilling season opener, the Golden Bears emerged victorious against '
        'Loudonville with a 1-0 win.'
    )
    assert soccer.matched is False
    assert soccer.reason == 'hard_negative:loudonville_oh'


def test_ottawa_citizen_capital_region_not_ny() -> None:
    assert (
        match_post(
            'Busy overnight shift for OPP highway patrol in capital region '
            'ottawacitizen.com/news/busy-shift',
            author_handle='ottawacitizen.com',
        ).matched
        is False
    )
    assert match_post("New York's Capital Region flash flood warning until 10pm.").matched is True


def test_albany_ga_radio_market_not_multi_local() -> None:
    nielsen = (
        "Today's markets include Nielsen Spring ratings for Albany GA, Ann Arbor, "
        'Beaumont/Port Arthur, Bloomington IL, Brunswick, Dothan, and Savannah.'
    )
    result = match_post(nielsen)
    assert result.matched is False
    assert result.reason in {'entity_other:albany_georgia', 'hard_negative'}
    assert match_post('Drive from Albany to Brunswick for the farmers market.').matched is True


def test_reinvent_albany_nyc_advocacy_not_capital_region() -> None:
    assert (
        match_post(
            'reinventalbany.org/2026/08/mayoral-election-systems',
            alt_text=(
                'Mayoral Election Systems in the 50 Largest U.S. Cities - Reinvent Albany '
                'looked at how the 50 most populous cities select their mayors. '
                'New York City’s election process is unique.'
            ),
        ).matched
        is False
    )
    assert match_post('Moved from NYC to Albany for outdoor activities.').matched is True


def test_iceland_capital_region_is_hard_negative() -> None:
    quiet = match_post(
        'Police record 56 cases during relatively quiet Saturday #Iceland #police #reykjavik',
        alt_text=(
            'Police in the capital region recorded 56 cases between 5am and 5pm on Saturday, '
            'mbl.is reported.'
        ),
    )
    assert quiet.matched is False
    assert quiet.reason == 'hard_negative:iceland_capital_region'

    pride = match_post(
        'Police step up security for Pride parade #police #Prideparade #reykjavik',
        alt_text=(
            'Árni Friðleifsson, deputy chief of the traffic division of the Capital Region '
            'Police, told mbl.is.'
        ),
    )
    assert pride.matched is False
    assert pride.reason == 'hard_negative:iceland_capital_region'

    # mbl.is "Capital District Fire and Rescue" uses district, not region.
    crash = match_post(
        'One taken to hospital after two-car crash #police #reykjavik #trafficaccident',
        alt_text=(
            'One person was taken to hospital after a two-car crash at Miklabraut and '
            'Grensásvegur late Tuesday night, mbl.is reported. According to the Capital '
            'District Fire and Rescue Service, two ambulances were sent to the scene.'
        ),
    )
    assert crash.matched is False

    # Bytes Europe AppView cards often omit Iceland tokens from short copy.
    byteseu = match_post(
        'Capital Region Police are warning parents about an iPhone VPN profile.',
        alt_text=(
            'Police Warn of Fake-ID VPN Exposing Children’s Data - Bytes Europe '
            'Capital Region Police are warning parents about an iPhone VPN profile.'
        ),
        author_handle='byteseu.bsky.social',
    )
    assert byteseu.matched is False
    assert byteseu.reason == 'hard_negative:iceland_capital_region'

    kennitala = match_post(
        'Capital Region Police warn about a VPN that can change the kennitala on websites.'
    )
    assert kennitala.matched is False
    assert kennitala.reason == 'hard_negative:iceland_capital_region'

    keep = match_post('Capital Region exporters shipped fish to Reykjavik from #AlbanyNY.')
    assert keep.matched is True


def test_egg_kansas_city_art_garden_is_hard_negative() -> None:
    kc = match_post(
        'Bottom’s Up Festival at The Egg and Art Garden KC',
        alt_text=(
            'The second annual Bottoms Up festival was greeted by a sunny early summer '
            'weekend in Northeast Kansas City.'
        ),
    )
    assert kc.matched is False

    keep = match_post('Jazz night at The Egg in downtown #AlbanyNY this Friday.')
    assert keep.matched is True
    assert keep.reason == 'strong_positive'


def test_finland_capital_region_is_hard_negative() -> None:
    hsl = match_post(
        'HSL introduces winter timetables with more trains and buses',
        alt_text=(
            'Helsinki Region Transport (HSL) will introduce its winter timetable from '
            '10 August, bringing more frequent public transport services across the '
            'capital region.'
        ),
    )
    assert hsl.matched is False
    assert hsl.reason == 'hard_negative:finland_capital_region'

    keep = match_post('Capital Region exporters shipped goods to Helsinki from #AlbanyNY.')
    assert keep.matched is True


def test_australia_capital_region_cancer_relief_is_hard_negative() -> None:
    charity = match_post(
        'Rise Above celebrates 40 years of helping cancer patients',
        alt_text=(
            'Rise Above – Capital Region Cancer Relief will celebrate 40 years of supporting '
            'cancer patients and their families with a free event at the Royal Hotel Queanbeyan.'
        ),
    )
    assert charity.matched is False
    assert charity.reason == 'hard_negative:australia_capital_region'

    keep = match_post('Capital Region aid groups sent supplies to Canberra from #AlbanyNY.')
    assert keep.matched is True


def test_georgia_atlanta_capital_region_is_hard_negative() -> None:
    ice = match_post(
        'PHOTOS: 1,200 Illegal Aliens Arrested in Georgia #BorderCrisis',
        alt_text=(
            'Federal authorities rounded up more than 1,200 people during a major operation '
            'in the state of Georgia. ICE announced Operation Safe Community – Atlanta, '
            'which was carried out statewide but focused on the capital region.'
        ),
    )
    assert ice.matched is False
    assert ice.reason == 'hard_negative:georgia_atlanta_capital_region'

    keep = match_post('Capital Region exporters shipped goods to Atlanta from #AlbanyNY.')
    assert keep.matched is True


def test_malta_gozo_film_troy_title_not_multi_local() -> None:
    gozo = match_post(
        'The Guardian piece on Malta as a film magnet notes Madame Blanc was filmed on Gozo. '
        'Over 100 productions have shot here, from Troy to The Count of Monte Cristo.',
        alt_text='The beautiful cove of Mgarr ix-Xini, where Two Weeks in August filmed.',
    )
    assert gozo.matched is False
    assert gozo.reason == 'hard_negative:malta_europe'

    assert (
        match_post('Town of Malta planning board meets with Troy officials tonight.').matched
        is True
    )


def test_rotterdam_netherlands_oda_new_york_not_ambiguous() -> None:
    tower = match_post(
        'POST Rotterdam Tower / ODA New York - https://www.archdaily.com/1181776/post-rotterdam',
        alt_text='Completed in 2026 in Rotterdam, The Netherlands. Images by Ossip van Duivenbode.',
    )
    assert tower.matched is False
    assert tower.reason == 'hard_negative:malta_europe'

    assert (
        match_post('Town of Rotterdam meeting; see also Troy City Council agenda.').matched is True
    )


def test_rotterdam_new_york_pizza_dutch_chain_not_ny() -> None:
    pizza = match_post(
        'Twee Rotterdamse vestigingen van New York Pizza failliet',
        alt_text='https://dagblad010.nl/rotterdam/twee-rotterdamse-vestigingen-van-new-york-pizza',
    )
    assert pizza.matched is False
    assert pizza.reason == 'hard_negative:malta_europe'

    rijnmond = match_post(
        'New York Pizza wil na faillissement doorgaan met Rotterdamse vestigingen #rijnmond',
        alt_text=(
            'De vestigingen van pizzaketen New York Pizza in Rotterdam-Keizerswaard '
            'zijn failliet verklaard.'
        ),
    )
    assert rijnmond.matched is False
    assert rijnmond.reason == 'hard_negative:malta_europe'

    assert match_post('Rotterdam, NY fire department open house this weekend.').matched is True


def test_loi_galway_waterford_fixture_list_not_multi_local() -> None:
    loi = match_post(
        '#DerryCityFC have 9 League fixtures remaining. Home against Rovers, Galway, '
        'St Pats and Dundalk and away to Bohs, Waterford, Shels, Drogheda, Sligo.'
    )
    assert loi.matched is False
    assert loi.reason == 'hard_negative:galway_ireland'


def test_aging_albany_ny_pubmed_journal_not_local() -> None:
    journal = match_post(
        'Aging is indexed by PubMed/Medline abbreviated as “Aging (Albany NY)”, '
        'PubMed Central, and Web of Science.'
    )
    assert journal.matched is False
    assert journal.reason == 'hard_negative'


def test_delmar_avenue_street_not_town_of_delmar() -> None:
    usps = match_post(
        'BLUE BOX: 886 MARYVALE DR, CHEEKTOWAGA NY 14225 PO LOBBY: 125 S DELMAR AVE, SALEM IL 62881'
    )
    assert usps.matched is False
    assert usps.reason == 'hard_negative'


def test_japan_capital_district_senryu_is_hard_negative() -> None:
    senryu = match_post(
        '萬歳の足駄に府下の霜柱\n'
        'Celebrating “Banzai!” in wooden clogs—the frost columns of the capital district\n\n'
        '- Kenkabo Inoue\n\n#senryu'
    )
    assert senryu.matched is False
    assert senryu.reason == 'hard_negative:japan_capital_district'

    assert match_post("New York's Capital District flash flood warning until 10pm.").matched is True


def test_burnt_hills_drought_alt_text_not_town() -> None:
    drought = match_post(
        'We still have some green! It is next to a river though.',
        alt_text=(
            'A green playing field with houses and brown drought/burnt hills in the distance'
        ),
    )
    assert drought.matched is False
    assert drought.reason == 'hard_negative:burnt_hills_descriptive'

    assert match_post('Concert tonight in Burnt Hills, NY at the high school.').matched is True


def test_rensselaer_county_roblox_not_local() -> None:
    roblox = match_post(
        'Je parle des jeux #roblox Greenville, Rensselaer County et STU26.',
        alt_text="Chaîne dédiée à l'immersion dans l'univers Roblox !",
    )
    assert roblox.matched is False
    assert roblox.reason == 'hard_negative:rensselaer_roblox'

    assert match_post('Rensselaer County legislature meets Tuesday in Troy.').matched is True


def test_rowonebrand_albany_city_list_not_local() -> None:
    spam = match_post(
        'Row One | Historic Sports Art Prints\n'
        'Montreal | Buffalo | Syracuse, NY | Albany | Rochester | NYC rowonebrand.com'
    )
    assert spam.matched is False

    assert match_post('Moved from NYC to Albany for outdoor activities.').matched is True


def test_e_greenbush_nws_abbreviation_is_strong_positive() -> None:
    alert = match_post(
        'Severe Thunderstorm Near Ravena or 13 Miles S of Delmar Moving E At 30 MPH. '
        'Locations Impacted Include Albany, E Greenbush, Rensselaer, Chatham, Nassau, '
        'Delmar, New Baltimore'
    )
    assert alert.matched is True
    assert match_post('Road work on Route 4 in East Greenbush this week.').matched is True
    assert match_post('N Greenbush fire department open house Saturday.').matched is True


def test_proctors_theatre_not_surname_proctor() -> None:
    assert (
        match_post(
            'Join us for Deep Dives on space exploration this September.',
            alt_text='A conversation with Mary Robinette Kowal and Dr. Sian Proctor.',
        ).matched
        is False
    )
    assert match_post('Comedy night at Proctors this Saturday — tickets on sale.').matched is True

    # Academic exam proctors + time-of-day cue must not unlock the theatre.
    academic = match_post(
        "Here's what my must-do to-do list for today looks like at 3:30 pm.\n\n"
        '1. Answer urgent emails\n2. Record announcement video\n3. Email proctors\n'
        '4. Fix grade syncing\n5. Letter of rec\n10. Proctor exam'
    )
    assert academic.matched is False
    assert match_post('Sold out night at Proctors — doors at 7pm').matched is True


def test_saratoga_race_course_and_spac_are_strong_positives() -> None:
    assert match_post('What to wear to Saratoga Race Course this August.').matched is True
    assert (
        match_post(
            'SPAC is where unforgettable moments happen.',
            alt_text='Saratoga Performing Arts Center (SPAC): A Music Hotspot',
        ).matched
        is True
    )
    assert (
        match_post(
            'this week’s grateful deadcast visits saratoga springs ’85',
            alt_text='Grateful Dead at Saratoga Springs Performing Arts Center',
        ).matched
        is True
    )
    assert (
        match_post(
            'Best view of morning works.',
            alt_text="Whitney Viewing Stand at Saratoga's Oklahoma Training Track",
        ).matched
        is True
    )
    assert (
        match_post(
            "This weekend marks the band's 50th show at #SPAC. "
            'Thanks for coming to Saratoga year after year.'
        ).matched
        is True
    )
    assert (
        match_post(
            'Casino Night at the National Museum of Racing and Hall of Fame in Saratoga Springs.'
        ).matched
        is True
    )
    assert match_post('The filly is expected to make her debut at Saratoga.').matched is True
    assert (
        match_post(
            'We’re at Sara’s Kitchen in Saratoga Springs. Tomorrow we’ll play the ponies '
            'and go to Boca Bistro.'
        ).matched
        is True
    )


def test_handle_mentions_do_not_supply_albany_or_nyc_context() -> None:
    """@…albany… plus @….nyc must not keep a Portland/national share post."""
    result = match_post(
        'Share, share, share @portlanddsa.bsky.social @socialists.nyc '
        '#pdx #nokings @indivisible-oregon.bsky.social @nokings-albany.bsky.social'
    )
    assert result.matched is False

    # @eufuria.org remains a strong-positive path (full haystack).
    eufuria = match_post('Made it back home from @eufuria.org without issue.')
    assert eufuria.matched is True
    assert eufuria.reason == 'strong_positive'

    # Stripping mentions must not turn troy@email into a bare Troy place hit.
    assert (
        match_post(
            'Thanks to my friend in Mount Sinai, New York. Order today — email troy@example.com'
        ).matched
        is False
    )


def test_extract_alt_text_from_images() -> None:
    embed = {
        '$type': 'app.bsky.embed.images',
        'images': [{'alt': 'Sunset over the Hudson', 'image': {}}],
    }
    assert 'Hudson' in extract_alt_text(embed)


def test_extract_alt_text_caps_external_description() -> None:
    buried = (
        'Opening graphs about a Chicago concert. ' + ('word ' * 80) + 'Albany, New York tour stop.'
    )
    embed = {
        '$type': 'app.bsky.embed.external',
        'external': {
            'title': 'Review: Benson Boone in Chicago',
            'description': buried,
        },
    }
    alt = extract_alt_text(embed)
    assert 'Benson Boone' in alt
    assert 'Albany, New York' not in alt
    assert match_post('', alt_text=alt).matched is False


def test_collision_toponyms_need_ny_context() -> None:
    assert match_post('Lady Ravena rates for Edinburgh.').matched is False
    assert match_post('Mesonet station SNLW4 Sand Lake. #wywx').matched is False
    assert match_post('Near Green Island on the Jersey shore.').matched is False
    assert match_post('lush, green islands under a cloudy sky').matched is False
    assert match_post('#DelMar Race 10 projected odds').matched is False
    assert match_post('Post time from Del Mar this afternoon.').matched is False
    assert match_post('Now playing by The Lords of Altamont').matched is False
    assert match_post('#horseracing #saratoga #delmar #delmarthoroughbredclub').matched is False
    assert (
        match_post(
            'Susan Collins cash edge in Maine – ny times. Troy Jackson wins the nod.'
        ).matched
        is False
    )
    assert match_post('76 Delmar St Rochester, NY Single-family home').matched is False
    assert (
        match_post('Friend in Mount Sinai, New York. Email troy@example.com for prints.').matched
        is False
    )

    assert match_post('Meeting in Green Island, NY tonight.').matched is True
    assert match_post('Fire on Route 43 in Sand Lake, NY.').matched is True
    assert match_post('Altamont-based duo releases a new album.').matched is True
    assert match_post('See you at the Altamont Fair this August.').matched is True
    assert match_post('Day trip from Albany to Troy for the market.').matched is True


def test_new_york_times_masthead_is_not_ny_context_for_troy() -> None:
    """Person-name Troy + NYT masthead in link-card text must not keep."""
    embed = {
        '$type': 'app.bsky.embed.external',
        'external': {
            'title': 'Democrats pick new Senate candidate in Maine',
            'description': (
                'Troy Jackson Picked to Replace Platner as Democratic Nominee '
                'in Maine Senate Race  The New York Times'
            ),
        },
    }
    alt = extract_alt_text(embed)
    result = match_post(
        'Democrats pick new Senate candidate in Maine - Google News',
        alt_text=alt,
        langs=['en'],
    )
    assert result.matched is False
    assert result.reason in {'ambiguous_no_context:troy', 'hard_negative'}

    keep = match_post('Dinner in Troy, New York tonight.', langs=['en'])
    assert keep.matched is True


def test_lang_gate_drops_french_colonie_not_english_local() -> None:
    fr = match_post(
        'La colonie organise une sortie demain matin.',
        langs=['fr'],
    )
    assert fr.matched is False
    assert fr.reason == 'lang_non_local:fr'

    # Bilingual EN+FR keeps the regex/entity path (Colonie NY police).
    bilingual = match_post(
        'Colonie Police responded to a crash on Central Ave this morning.',
        langs=['fr', 'en'],
    )
    assert bilingual.matched is True

    english = match_post(
        'Colonie Police responded to a crash on Central Ave this morning.',
        langs=['en'],
    )
    assert english.matched is True


def test_victoria_bc_island_rail_capital_region_not_ny() -> None:
    """Vancouver Island / Goldstream 'Capital Region' is not NY."""
    island = match_post(
        'Track clearing in the Capital Region from Goldstream to Victoria may be '
        'part of the island rail feasibility study.',
        author_handle='restoreislandrail.bsky.social',
    )
    assert island.matched is False
    assert island.reason == 'hard_negative:canadian_capital_region'

    handle_only = match_post(
        'Sightings of track clearing in the Capital Region this week.',
        author_handle='restoreislandrail.bsky.social',
    )
    assert handle_only.matched is False

    keep = match_post('Track work continues across the Capital Region from Albany to Schenectady.')
    assert keep.matched is True


def test_waterford_crystal_not_waterford_ny() -> None:
    crystal = match_post(
        'New listing up.',
        alt_text=(
            'Waterford Crystal Seahorse Ball Ornament - Etsy. Ships from Huntington Station, NY.'
        ),
    )
    assert crystal.matched is False
    assert match_post('Town of Waterford, NY board meeting tonight.').matched is True


def test_norwegian_ny_does_not_unlock_troy() -> None:
    """Sentence-initial Norwegian/Danish 'Ny' ('New') is not the NY abbreviation."""
    norway = match_post(
        'Ny bok om stortingsvalget 2025. Jeg og Troy bidrar med eget kapittel.',
        alt_text='Norsk politikk er i endring. Tromsø, Trondheim, Bergen og Oslo.',
    )
    assert norway.matched is False
    assert match_post('Dinner in Troy, NY tonight.').matched is True
    assert match_post('Dinner in troy, ny tonight.').matched is True


def test_rensselaer_city_and_rpi_not_indiana() -> None:
    protest = match_post('Honk and wave in Rensselaer, NY at Washington Ave and I-90 exit 7.')
    assert protest.matched is True

    rpi = match_post('Rensselaer Polytechnic Institute hosted a career fair on campus.')
    assert rpi.matched is True
    assert rpi.reason == 'strong_positive'

    indiana = match_post('Hiring CNC operators in Rensselaer, Indiana this fall.')
    assert indiana.matched is False


def test_saratoga_thoroughbred_and_fasig_tipton_without_ny() -> None:
    thoroughbred = match_post(
        'The Thoroughbred Aftercare Alliance summit in Saratoga Springs brought '
        'together retired racehorse groups. ##OTTB'
    )
    assert thoroughbred.matched is True

    fasig = match_post("Cody's Wish led first-crop yearling sires after Fasig-Tipton Saratoga.")
    assert fasig.matched is True

    stakes = match_post(
        'Outfielder returns in the $225,000 Mahony Stakes (G3T) Aug. 16 at Saratoga.'
    )
    assert stakes.matched is True

    # National Del Mar + Saratoga hashtag soup must stay dropped.
    assert match_post('#horseracing #saratoga #delmar #delmarthoroughbredclub').matched is False


def test_i787_requires_highway_prefix_not_study_n() -> None:
    study = match_post(
        'Monteris Medical Announces Landmark Study on 787 Brain Tumor Patients '
        'Treated with NeuroBlate',
        alt_text='MINNETONKA, Minn., Aug. 19, 2026 /PRNewswire/',
    )
    assert study.matched is False

    assert match_post('Crash on I-787 northbound near downtown Albany.').matched is True
    assert match_post('Backup on I-787 south of Madison Ave.').matched is True


def test_troy_aikman_not_troy_ny() -> None:
    aikman = match_post(
        '2026 NFL Preseason Week 2 Schedule, TV, Announcers',
        alt_text=(
            'Thursday Las Vegas @ Houston 8:00PM ESPN Joe Buck and Troy Aikman. '
            'Friday New York Jets @ New England.'
        ),
    )
    assert aikman.matched is False
    assert match_post('Dinner in Troy, New York tonight.').matched is True


def test_saratoga_race_cards_and_albany_region_recall() -> None:
    race = match_post("Wednesday's Bettor Bets play of the day is the 6th race at Saratoga.")
    assert race.matched is True

    stakes_at = match_post(
        'NYSS Statue of Liberty Stakes Preview @ Saratoga | DRF Wednesday Race of the Day'
    )
    assert stakes_at.matched is True

    special = match_post(
        'Brendan Walsh trainees Real Restraint and Title Role are buds! '
        'Shot for The Saratoga Special'
    )
    assert special.matched is True

    battles = match_post(
        'On Aug. 19, 1777, Horatio Gates took command. The Battles of Saratoga '
        'began long before Sept. 19.'
    )
    assert battles.matched is True

    region = match_post(
        '7 Brew Coffee now has five locations in the Albany region and more are on the way.'
    )
    assert region.matched is True


def test_waynedale_handle_loudonville_not_ny() -> None:
    soccer = match_post(
        "Highlights from Tuesday's 1-0 victory over Loudonville.",
        author_handle='waynedalesoccer.bsky.social',
    )
    assert soccer.matched is False
    assert soccer.reason == 'hard_negative:loudonville_oh'
    assert match_post('Road work begins in Loudonville near Albany this week.').matched is True


def test_dc_go_go_capital_region_not_ny() -> None:
    go_go = match_post(
        'Go-go music has an age problem. Plus, more things to do this weekend.',
        alt_text=(
            '7 things to do in the capital region, from a go-go concert to a demolition derby'
        ),
        author_handle='zuriberry.com',
    )
    assert go_go.matched is False
    assert go_go.reason == 'hard_negative:md_dc_capital_region'
    assert match_post("New York's Capital Region flash flood warning until 10pm.").matched is True


def test_rotterdam_film_festival_not_rotterdam_ny() -> None:
    trailer = match_post(
        "NYC's Hidden Libraries Occult Mystery Thriller 'Chronovisor' Trailer",
        alt_text='It premiered at the 2026 Rotterdam Film Festival.',
    )
    assert trailer.matched is False
    assert trailer.reason == 'hard_negative:malta_europe'
    assert match_post('Town board meeting in Rotterdam, NY tonight.').matched is True


def test_troy_nyhammer_not_troy_ny() -> None:
    card = match_post(
        'Pre-match vibe: Brighton visit Tromso in the Conference League Qual.',
        alt_text=(
            'Tromsø IL: Jakob Haugaard, Vetle Skjærvik, Troy Nyhammer\n'
            'Brighton & Hove Albion: Bart Verbruggen'
        ),
    )
    assert card.matched is False
    assert match_post('Dinner in Troy, NY tonight.').matched is True


def test_brunswick_records_not_brunswick_ny() -> None:
    shellac = match_post(
        'The Cotton Pickers - Mishawaka Blues (1925). Recorded in New York, NY 6 Feb. 1925.',
        alt_text='"Mishawaka Blues" The Cotton Pickers (Brunswick, 1925)',
    )
    assert shellac.matched is False
    assert shellac.reason == 'hard_negative:brunswick_records'

    session = match_post(
        'THE JUNGLE BAND: Duke Ellington(p). New York City, 08 January 1929. '
        'Brunswick recording session'
    )
    assert session.matched is False
    assert session.reason == 'hard_negative:brunswick_records'
    assert match_post('Dinner in Brunswick, NY tonight.').matched is True


def test_nouveau_brunswick_not_brunswick_ny() -> None:
    nb = match_post(
        'Toute une histoire vécue par deux collectionneurs de Tracadie, dans la '
        'Péninsule acadienne, en obtenant une carte unique de Matthew Schaefer, '
        'des Islanders de New York.',
        alt_text=(
            'Une carte de hockey rare mise aux enchères par des collectionneurs '
            'du Nouveau-Brunswick'
        ),
    )
    assert nb.matched is False
    assert nb.reason == 'hard_negative:brunswick_nb'
    assert match_post('Town of Brunswick, NY planning board meets Tuesday.').matched is True


def test_albany_business_review_and_rentredi_recall() -> None:
    abr = match_post(
        'Walter Thorne, market president and publisher of the Albany Business Review, '
        'has announced he will exit the role.'
    )
    assert abr.matched is True

    rentredi = match_post(
        "A few years back, the founder of what's now RentRedi in Latham lost out on "
        'an apartment because of paperwork.'
    )
    assert rentredi.matched is True

    race_card = match_post(
        'Play the low takeout Cross Country Pick 5 today!\n'
        'Leg A: Saratoga – Race 5 (3:29 PM ET)\n'
        'Leg B: Horseshoe Indianapolis – Race 6'
    )
    assert race_card.matched is True


def test_denmark_and_alberta_capital_region_not_ny() -> None:
    flight = match_post('09-0540 Took off from Copenhagen, Capital Region, Denmark.')
    assert flight.matched is False
    assert flight.reason == 'hard_negative:denmark_capital_region'

    letbane = match_post(
        'Capital region light rail reaches full opening with public celebration',
        alt_text=(
            'DR reports that the capital region’s light rail system will open between '
            'Ishøj and Lundtofte. The Hovedstadens Letbane festival is at Gladsaxe.'
        ),
    )
    assert letbane.matched is False
    assert letbane.reason == 'hard_negative:denmark_capital_region'

    alberta = match_post(
        'The project would double the energy needs for the entire Capital region.',
        alt_text='ALBERTA FACES OUTRAGE #CdnPoli #AbLeg #AbPoli Nate Glubish',
        author_handle='barbh-ab.bsky.social',
    )
    assert alberta.matched is False
    assert alberta.reason == 'hard_negative:alberta_capital_region'


def test_nps_outside_capital_region_and_victoria_island_peers() -> None:
    nps = match_post(
        'Funding allocated to national parks outside the capital region plunged by $854 million.'
    )
    assert nps.matched is False
    assert nps.reason == 'hard_negative:md_dc_capital_region'

    peers = match_post(
        'The program spoke with Peers Victoria Resources Society.\n'
        'vancouverislandmentalhealthsociety.org/podcast/vict...',
        alt_text='Organization offers variety of programming in the capital region',
    )
    assert peers.matched is False
    assert peers.reason == 'hard_negative:canadian_capital_region'


def test_troy_fautanu_helen_of_troy_and_troy_sc() -> None:
    fautanu = match_post(
        'Pittsburgh’s offense struggled badly against New York, but Troy Fautanu '
        'delivered a positive performance in the loss.'
    )
    assert fautanu.matched is False

    helen = match_post(
        'Helen of Troy, 1993',
        alt_text='Helen of Troy, 1993: Poems —The New York Times Book Review',
    )
    assert helen.matched is False

    gsp = match_post(
        'Severe Thunderstorm Warning by NWS Greenville-Spartanburg SC',
        alt_text=(
            'Southern Greenwood County in Upstate South Carolina... '
            '6 miles east of Troy, moving east at 20 mph.'
        ),
        author_handle='gsp.nws-bot.us',
    )
    assert gsp.matched is False
    assert gsp.reason == 'hard_negative:troy_sc'
    assert match_post('Dinner in Troy, New York tonight.').matched is True


def test_new_york_hotel_rotterdam_not_rotterdam_ny() -> None:
    hotel = match_post(
        "New York's decision to reinvigorate public-sector infrastructure.",
        alt_text='Photo in front of the New York Hotel in Rotterdam.',
    )
    assert hotel.matched is False
    assert hotel.reason == 'hard_negative:malta_europe'
    assert match_post('Town board meeting in Rotterdam, NY tonight.').matched is True


def test_valleycats_egg_crossgates_park_playhouse_saratoga250_recall() -> None:
    assert (
        match_post('Catch the Tri-City ValleyCats at Joseph L. Bruno Stadium tonight.').matched
        is True
    )
    assert match_post('The Egg presents a jazz night Saturday.').matched is True
    assert match_post('7 Brew opening at Crossgates Commons this fall.').matched is True
    assert match_post('Park Playhouse is back in Washington Park with free seats.').matched is True
    assert (
        match_post("Burgoyne's defeat. Read it against Saratoga's landscape. #Saratoga250").matched
        is True
    )


def test_bulgaria_japan_michigan_capital_region_not_ny() -> None:
    bulgaria = match_post(
        'Bulgarian authorities identified a GPS jamming device in Sofia. '
        'The device degraded GPS reception in the capital region.'
    )
    assert bulgaria.matched is False
    assert bulgaria.reason == 'hard_negative:bulgaria_capital_region'

    japan = match_post(
        'A magnitude 5.9 earthquake off the coast of Ibaraki disrupted rail '
        'services across the capital region.',
        alt_text='Magnitude 5.9 earthquake strikes eastern Japan',
    )
    assert japan.matched is False
    assert japan.reason == 'hard_negative:japan_capital_region'

    lansing = match_post(
        'NWS Grand Rapids MI tracked a thunderstorm over Capital Region '
        'International Airport, or near Lansing, moving east at 30 mph.'
    )
    assert lansing.matched is False

    grr = match_post(
        'Special Weather Statement issued by NWS Grand Rapids MI',
        alt_text='Thunderstorm over Capital Region International Airport near Lansing',
        author_handle='grr.nws-bot.us',
    )
    assert grr.matched is False
    assert match_post("Dinner plans in New York's Capital Region tonight.").matched is True


def test_albany_county_wy_not_rescued_by_albany_county_strong() -> None:
    flood = match_post(
        'Flash Flood Warning for Albany, WY #WYwx FFWCYS. '
        'Southeastern Albany County in southeastern Wyoming.',
        alt_text='Flash Flood Warning issued by NWS Cheyenne WY',
    )
    assert flood.matched is False
    assert flood.reason == 'entity_other:albany_county_wy'
    assert match_post('Albany County legislators meet in downtown #AlbanyNY.').matched is True


def test_around_lake_george_not_round_lake() -> None:
    okeeffe = match_post(
        'Yellow Hickory Leaves with Daisy',
        alt_text=(
            'She frequently depicted leaves, inspired by the examples she found on '
            'her walks around Lake George in upstate New York.'
        ),
    )
    assert okeeffe.matched is False
    assert match_post('Farmers market in Round Lake, NY this Saturday.').matched is True


def test_brunswick_tulsa_ok_not_brunswick_ny() -> None:
    jobs = match_post(
        'Summer internships: Software Engineer Intern @ Ambrook NYC; '
        'Software Engineer Intern @ Brunswick Tulsa, OK'
    )
    assert jobs.matched is False
    assert jobs.reason == 'hard_negative:brunswick_ok'
    assert match_post('Zoning hearing in Brunswick, NY next week.').matched is True


def test_saratoga_park_montclair_ca_not_saratoga_ny() -> None:
    park = match_post(
        "Saratoga Park is on the brink of construction — what's next for "
        "Montclair's infrastructure? #MontclairSanBernardinoCounty #CA",
        alt_text='Saratoga Park grant pursuit continues as council reviews capital projects',
    )
    assert park.matched is False
    assert park.reason == 'hard_negative:saratoga_park_ca'
    assert match_post('Morning run in Saratoga Springs, NY.').matched is True


def test_gta_liberty_city_albany_not_albany_ny() -> None:
    gta = match_post(
        'Replaying GTA IV with mods.',
        alt_text=(
            'An "Albany" with Liberty City (New York) plates from Cousin Roman\'s '
            'taxi company in Broker (Brooklyn).'
        ),
    )
    assert gta.matched is False
    assert match_post('ICE activity concerns in #AlbanyNY this week.').matched is True


def test_thacher_harness_spac_orchestra_recall() -> None:
    assert match_post('WildPlay Thacher offers ziplines at Thacher State Park.').matched is True
    assert (
        match_post('17 horses killed in Saratoga Springs Harness Track barn fire.').matched is True
    )
    spac = match_post('Star Wars night with The Philadelphia Orchestra at SPAC.')
    assert spac.matched is True
    assert spac.reason.startswith('event_local_venue')


def test_white_greenbush_not_e_greenbush_abbreviation() -> None:
    madison = match_post(
        'Wrapped up my weekend in Madison with a stop at Greenbush Bakery.',
        alt_text='A white Greenbush Bakery, advertising kosher doughnuts.',
    )
    assert madison.matched is False
    assert match_post('Road work on Route 4 in East Greenbush this week.').matched is True
    assert (
        match_post('Locations Impacted Include Albany, E Greenbush, Rensselaer, Delmar').matched
        is True
    )


def test_helderberg_cape_town_not_helderberg_escarpment() -> None:
    cape = match_post(
        'Congratulations to new members at BP Helderberg in Strand, Cape Town. '
        'Western Cape recruitment team.'
    )
    assert cape.matched is False
    assert match_post('Hike the Helderberg Escarpment this weekend near #AlbanyNY.').matched is True


def test_brussels_slash_capital_region_is_hard_negative() -> None:
    slash = match_post(
        'Brussels authorities keep the yellow drought alert in place across '
        'Brussels/Capital Region despite cooler temperatures.'
    )
    assert slash.matched is False


def test_malta_aircraft_reg_9h_nyc_not_ny_context() -> None:
    flight = match_post(
        'Aterrizaje Vuelo: AXY361A Aeronave: Lineage 1000 (9H-NYC) '
        'Origen: Malta Llegada: Palma de Mallorca (PMI)'
    )
    assert flight.matched is False
    assert flight.reason in {
        'ambiguous_no_context:malta',
        'hard_negative:malta_europe',
    }


def test_nbc4_telemundo_capital_region_is_md_dc() -> None:
    card = match_post(
        'www.thedailybeast.com/nbc-news-anc...',
        alt_text=(
            'NBC News Anchor Quits Live on the Air Joseph Olmo has covered the '
            'capital region for about seven years, with NBC4 and Telemundo 44.'
        ),
    )
    assert card.matched is False
    assert card.reason == 'hard_negative:md_dc_capital_region'


def test_old_albany_post_road_not_albany_ny() -> None:
    listing = match_post(
        'Discover peaceful living at 298 Old Albany Post Road in beautiful '
        'Garrison, NY! #PutnamCounty #HudsonValley'
    )
    assert listing.matched is False
    assert match_post('Walking tour of downtown #AlbanyNY this Saturday.').matched is True


def test_rentredi_hashtag_spam_needs_local_place() -> None:
    spam = match_post(
        '5 Ways Property Management Bleeds Your Budget #rentredi '
        '#aitenantcommunication #propertymanagementproductivity'
    )
    assert spam.matched is False
    assert (
        match_post(
            "A few years back, the founder of what's now RentRedi in Latham "
            'lost out on an apartment because of paperwork.'
        ).matched
        is True
    )


def test_socal_saratoga_hashtag_stuffing_not_race_course() -> None:
    socal = match_post(
        'cynthiapublishing.com/hp_wordpress...\n'
        '#heat #losangeles #socal #horses #horseracing #thoroughbreds '
        '#delmar #saratoga #mountaineerpark',
        alt_text='First Post: roasting Southern California generally',
    )
    assert socal.matched is False
    assert (
        match_post(
            'Check out the likely fields for stakes at Saratoga, Del Mar, '
            'Kentucky Downs and Charles Town.'
        ).matched
        is True
    )


def test_saratoga_meet_and_fort_schuyler_campaign_recall() -> None:
    meet = match_post(
        'Jockey Irad Ortiz, with lingering foot injury, will miss remainder of Saratoga meet'
    )
    assert meet.matched is True

    campaign = match_post(
        'What happened at Fort Schuyler helps explain what happened at Saratoga. '
        'Oriskany, Haudenosaunee political divisions, and Benedict Arnold.'
    )
    assert campaign.matched is True


def test_helderberg_college_capetown_hashtag_not_escarpment() -> None:
    cape = match_post(
        'Unplanned Maintenance - Burst Pipe in Die Wingerd\n'
        'C/O Helderberg College Rd & Hermitage Ave\n'
        '#WaterAndSanitation #CapeTown'
    )
    assert cape.matched is False
    assert match_post('Hike the Helderberg Escarpment this weekend near #AlbanyNY.').matched is True


def test_burnt_hillside_wildfire_alt_not_burnt_hills_ny() -> None:
    fire = match_post(
        "Still a lot of damage from last year's fire on Castle Hill.",
        alt_text=(
            'burnt gorse in front of the Victoria Tower, Castle Hill, Huddersfield '
            'Burnt hillside by the Victoria Tower'
        ),
    )
    assert fire.matched is False
    assert match_post('Concert tonight in Burnt Hills NY at the high school.').matched is True


def test_michigan_hashtag_troy_waterford_not_multi_local() -> None:
    spam = match_post(
        '#Michigan #Detroit #GrandRapids #Warren #SterlingHeights #AnnArbor '
        '#Lansing #Dearborn #Livonia #Troy #FarmingtonHills #Wyoming #Flint '
        '#Kalamazoo #Waterford #Novi #Pontiac #RoyalOak'
    )
    assert spam.matched is False
    assert spam.reason == 'hard_negative:troy_michigan'
    assert match_post('Dinner in Troy NY tonight.').matched is True


def test_saratoga_terrace_binghamton_not_saratoga_ny() -> None:
    terrace = match_post(
        "Binghamton's planning committee reviews the Saratoga Terrace Housing "
        'Development pilot agreement. #BinghamtonCityBroomeCounty #NY'
    )
    assert terrace.matched is False
    assert match_post('Canvass launch at Congress Park in Saratoga Springs NY.').matched is True


def test_parx_thistledown_saratoga_hashtag_stuffing_not_race_course() -> None:
    spam = match_post(
        '#nationaldogday #thoroughbreds #parxracing #horseshoeindy #saratoga '
        '#thistledown #assiniboia #manitoba'
    )
    assert spam.matched is False
    assert (
        match_post(
            'Check out the likely fields for stakes at Saratoga, Del Mar, '
            'Kentucky Downs and Charles Town.'
        ).matched
        is True
    )


def test_woodbine_charlestown_remington_saratoga_hashtag_stuffing() -> None:
    spam = match_post(
        'cynthiapublishing.com/hp_wordpress...\n'
        '#thursday #horses #horseracing #handicapping #longshots #thoroughbreds '
        '#delmar #saratoga #woodbine #charlestownraces #remingtonpark'
    )
    assert spam.matched is False
    assert (
        match_post(
            'Check out the likely fields for stakes at Saratoga, Del Mar, '
            'Kentucky Downs and Charles Town.'
        ).matched
        is True
    )


def test_onca_troy_nymex_not_city_of_troy() -> None:
    gold = match_post(
        'Ouro fecha em leve alta com expectativa por sinalizações do Fed em Jackson Hole',
        alt_text=(
            'Na Comex, divisão de metais da New York Mercantile Exchange (Nymex), '
            'o ouro para dezembro encerrou em alta de 0,23%, a US$ 4 653,30 por onça-troy'
        ),
    )
    assert gold.matched is False
    assert match_post('Dinner in Troy NY tonight.').matched is True


def test_forego_jerkens_grade1_saratoga_and_albany_exec_recall() -> None:
    assert (
        match_post('Mike Welsch previews the Grade 1, $500,000 H. Allen Jerkens Memorial.').matched
        is True
    )
    assert match_post("Book'em Danno looks to go back-to-back in Forego").matched is True
    assert (
        match_post('Chris Gracie is tied to three Grade 1 runners at Saratoga on Aug. 29.').matched
        is True
    )
    assert (
        match_post(
            'LASNNY is hiring a Disability Advocacy Staff Attorney (Albany/Amsterdam).'
        ).matched
        is True
    )
    assert (
        match_post(
            'ALBANY EXEC, DA investigating possible fraud within county employee benefits'
        ).matched
        is True
    )
    assert (
        match_post("Kathy Hochul's Sikorsky just touched down at 4B0 (South Albany).").matched
        is True
    )
    assert (
        match_post(
            'Severe Thunderstorm 7 Miles S of Corinth or 7 Miles NW of Saratoga Springs '
            'Moving E. Locations Impacted Include Corinth, Wilton, Greenfield.'
        ).matched
        is True
    )


def test_long_island_albany_hashtag_stuffing_not_local() -> None:
    spam = match_post(
        'IXCHEL Anxiety Relief #usa #longisland #longislandny #longislandnewyork '
        '#newyork #longislandrealestate #albany #albanyny #Magnesium'
    )
    assert spam.matched is False
    assert (
        match_post('Taking the train from Long Island to #AlbanyNY this weekend.').matched is True
    )


def test_travers_saratoga_feature_and_wins_at_saratoga_recall() -> None:
    travers = match_post(
        'Silent Tactic will try for a first grade 1 win in the $1.25 million '
        'Saratoga feature after the Travers Stakes draw.'
    )
    assert travers.matched is True

    wins = match_post(
        'Javier Castellano reached 6,000 North American wins Aug. 26 at Saratoga, '
        'guiding Starship Lizzy to victory in the finale.'
    )
    assert wins.matched is True

    # Away-meet past-performance cards must not glue "won at this track" to a
    # later "at Saratoga" mention (Horseshoe Indy handicapping).
    indy = match_post(
        'Horseshoe Indy race 2, 2:41 ET. Our top pick is #3 Fountain Lake (5-1), '
        'the only one in the field who has won at this track and distance. '
        'Solo Venturi is 3-2 off a pulled-up run at Saratoga. Too short.\n\n'
        '#HorseRacing #Indy'
    )
    assert indy.matched is False

    belmont_day = match_post(
        'Photo Tuesday. Belmont day at Saratoga last year. Renegade walking in '
        'the post parade, then the gates opening on the 2025 Belmont Stakes, '
        'the first one run at the Spa. Every phone in the crowd went up. '
        'Sovereignty won it.\n\n#HorseRacing #Saratoga'
    )
    assert belmont_day.matched is True


def test_lark_hall_and_albany_mayor_recall() -> None:
    assert match_post('Albany: Helmet @ Lark Hall this Friday.').matched is True
    assert (
        match_post(
            "Albany Mayor leaves for Martha's Vineyard day after city workers hurt "
            'in explosion at city site.'
        ).matched
        is True
    )


def test_sun_times_union_not_times_union() -> None:
    suntimes = match_post(
        'Support the Sun-Times union',
        alt_text='Join us in demanding no layoffs from Chicago Public Media. Sun-Times Guild.',
    )
    assert suntimes.matched is False
    assert (
        match_post('Times Union coverage of the Travers at Saratoga Race Course.').matched is True
    )


def test_newtonville_ma_mbta_not_colonie() -> None:
    villages = match_post(
        'Newton Highlands ≠ Newtonville ≠ West Newton. Know before you search.',
        alt_text="Newton MA's 13 Villages: The Complete Buyer's Guide to Boston's Garden City",
    )
    assert villages.matched is False
    assert villages.reason == 'hard_negative:newtonville_ma'

    mbta = match_post('Train 534 is running 15 minutes late at Newtonville. #MBTA #WorcesterLine')
    assert mbta.matched is False
    assert mbta.reason == 'hard_negative:newtonville_ma'
    assert match_post('Road work on Newtonville Avenue in Colonie near #AlbanyNY.').matched is True

    nj = match_post(
        'Opening Reception 10/10/2026 at the Dr. Martin Luther King Jr. Center Newtonville NJ.'
    )
    assert nj.matched is False
    assert nj.reason == 'hard_negative:newtonville_ma'


def test_dc_capital_district_not_ny() -> None:
    dc = match_post(
        'Trump has ruined not only the White House, but the entire Capital district, '
        'Washington, D.C., & many of its buildings, monuments, & parks.'
    )
    assert dc.matched is False
    assert dc.reason == 'hard_negative:md_dc_capital_region'
    assert match_post("New York's Capital District sees strong job growth.").matched is True


def test_french_capital_region_not_ny() -> None:
    paris = match_post(
        'France DESTRUCTION',
        alt_text=(
            'Severe weather chaos in Paris! The French capital region was destroyed by a storm.'
        ),
    )
    assert paris.matched is False
    assert paris.reason == 'hard_negative:france_capital_region'
    assert (
        match_post('French exchange students visit the Capital Region this fall. #AlbanyNY').matched
        is True
    )


def test_iceland_kringlan_capital_region_window() -> None:
    iceland = match_post(
        'Long queues form at Kringlan polling station #elections #Iceland #voting',
        alt_text=(
            'mbl.is reported, as many capital-area residents appeared eager to vote. '
            'A similar queue was reported earlier outside the premises of the District '
            'Commissioner of the Capital Region.'
        ),
    )
    assert iceland.matched is False
    assert iceland.reason == 'hard_negative:iceland_capital_region'


def test_green_island_sangha_long_island_not_village() -> None:
    sangha = match_post(
        'Long Island, New York: This Sunday, Green Island Sangha will sit together '
        'at the Mindfulness Center at Adelphi University.'
    )
    assert sangha.matched is False
    assert sangha.reason == 'hard_negative:green_island_other'
    assert match_post('Village of Green Island, NY holds budget hearing.').matched is True


def test_ct_east_hartford_capital_district_not_ny() -> None:
    job = match_post('Roving Personal Banker Capital District - 144783-CT-East Hartford Job')
    assert job.matched is False
    assert job.reason == 'hard_negative:ct_capital_district'


def test_albany_county_library_wyoming_not_ny() -> None:
    lib = match_post(
        'Join us September 29 at 6:30 at the Albany County Library.',
        author_handle='wyomingpublicmedia.bsky.social',
    )
    assert lib.matched is False
    assert lib.reason == 'entity_other:albany_county_wy'
    assert match_post('Albany County legislators meet in downtown #AlbanyNY.').matched is True


def test_brunswick_schools_nyc_not_brunswick_ny() -> None:
    schools = match_post(
        '',
        alt_text=(
            'Kidder student and teacher take Brunswick Schools global at NBA Hoops '
            'championship, June 22-25 in New York City.'
        ),
    )
    assert schools.matched is False
    assert schools.reason == 'hard_negative:brunswick_schools_other'
    assert match_post('Zoning hearing in Brunswick, NY next week.').matched is True


def test_rensselaer_sheriff_and_latham_halfmoon_hq_recall() -> None:
    assert (
        match_post(
            'Caribbean immigration advocates praise lawsuit against Rensselaer sheriff '
            'for violating law against ICE'
        ).matched
        is True
    )
    assert (
        match_post(
            'Banking giant to build new regional HQ in Latham. Spending $23 million on '
            'a new regional office in Latham.'
        ).matched
        is True
    )
    assert (
        match_post(
            'Auto wholesaler buys, renovates new Halfmoon HQ at its new Halfmoon location.'
        ).matched
        is True
    )


def test_boston_mattapan_river_street_not_troy_corridor() -> None:
    boston = match_post(
        'Open Streets Boston returns to Mattapan two weeks from today!\n\n'
        'On Saturday, September 12, Blue Hill Avenue between River Street and '
        'Babson Street will transform into a car-free pedestrian zone.'
    )
    assert boston.matched is False
    assert match_post('Open mic tomorrow on River Street — sign-ups start at 6.').matched is True


def test_bethlehem_pa_steel_unesco_not_town_of_bethlehem() -> None:
    pa = match_post(
        'My birthplace. I grew up there, then moved on to upstate NY.',
        alt_text=(
            'An American steel town with serious Christmas spirit. Bethlehem '
            'showcases its industrial heritage and is home to one of the newest '
            'UNESCO sites in the US.'
        ),
    )
    assert pa.matched is False
    assert pa.reason == 'hard_negative:bethlehem_pa'
    assert match_post('Town of Bethlehem, NY board meeting tonight.').matched is True


def test_troy_person_name_and_jana_not_troy_ny() -> None:
    person = match_post(
        'Thoughts on Jana from Last Page First clique accusations',
        alt_text=(
            'And No Jana and Troy, Just Because My 3rd Cousin Built Malls in '
            'New York State Doesn’t Mean I Know Leslie Wexner.'
        ),
    )
    assert person.matched is False
    assert person.reason == 'hard_negative:troy_person_name'
    assert match_post('Dinner in Troy, New York tonight.').matched is True
    assert match_post('Drive between Albany and Troy, NY this weekend.').matched is True


def test_schenectady_style_cuisine_not_city() -> None:
    food = match_post(
        'We set up at Anaheim and Marine in Wilmington! Try our new '
        'Schenectady-style black bean eggrolls!'
    )
    assert food.matched is False
    assert food.reason == 'hard_negative:schenectady_style'
    assert match_post('Schenectady City Council meets Tuesday at City Hall.').matched is True


def test_albany_state_university_not_ualbany() -> None:
    asu = match_post(
        'How learning a language helps our brains',
        alt_text=(
            'Dr Lou Stelling, professor at Albany State University in New York’s '
            'capital city, gave an excellent talk about language learning.'
        ),
    )
    assert asu.matched is False
    assert asu.reason == 'entity_other:albany_georgia'
    assert (
        match_post('University at Albany professor gave a talk on language learning.').matched
        is True
    )


def test_capital_rep_travers_day_and_saratoga_campaign_recall() -> None:
    assert (
        match_post(
            'Check out #LastAmericanNewspaper at #CapitalRep in #Albany Sept. 25-Oct. 18.'
        ).matched
        is True
    )
    assert (
        match_post("It's Travers Day at Saratoga. The main event is at 6:35 p.m.").matched is True
    )
    assert (
        match_post('Bears Cup in Saratoga was ROCKIN this morning. Travers weekend.').matched
        is True
    )
    assert (
        match_post(
            'Historical markers remind us that the Saratoga Campaign unfolded across '
            'a much larger landscape.'
        ).matched
        is True
    )
    assert (
        match_post('I spoke ahead of the Travers about the lessons of the long meet.').matched
        is True
    )


def test_troy_deeney_mt_kisco_not_troy_ny() -> None:
    deeney = match_post(
        'Why is Troy Deeney at my local in watching the game?  Welcome to Mt Kisco, NY, Troy.'
    )
    assert deeney.matched is False
    assert match_post('Dinner in Troy, New York tonight.').matched is True
    assert match_post('Drive between Albany and Troy, NY this weekend.').matched is True


def test_hungarian_new_brunswick_url_not_brunswick_ny() -> None:
    hu = match_post(
        'New Brunswick: Okostelefon-tilalom az iskolákban szeptembertől\n\n'
        'New Brunswick tartomány új rendeletet vezet be az iskolákban.\n\n'
        'https://itouch.hu/new-brunswick-okostelefon-tilalom-az-iskolakban-szeptembertol/'
    )
    assert hu.matched is False
    assert match_post('Town of Brunswick, NY board meeting Thursday.').matched is True


def test_albany_med_amtrak_alb_saratoga_breeze_and_bjs_rotterdam_recall() -> None:
    assert (
        match_post('The man was flown to Albany Medical Center with serious injuries.').matched
        is True
    )
    assert (
        match_post(
            'Mayfield schools will offer telemedicine through the Albany Med Health System.'
        ).matched
        is True
    )
    assert (
        match_post(
            'AMTRAK Maple Leaf (63) NYP->TWO Alert: Train 63 is currently stopped in '
            'Albany (ALB) due to a mechanical assessment.'
        ).matched
        is True
    )
    # Cascades uses Albany, Oregon station code ALY — must stay dropped.
    assert (
        match_post(
            'AMTRAK Cascades (504) EUG->SEA Alert: delay south of Albany (ALY) '
            'due to a signal outage.'
        ).matched
        is False
    )
    assert (
        match_post(
            'Stirring Words died after a cardiac event while warming up to breeze '
            'Friday at Saratoga.'
        ).matched
        is True
    )
    assert match_post("Golden Tempo's chance for Saratoga immortality has arrived.").matched is True
    assert (
        match_post(
            "BJ's Wholesale Club is gearing up to open a new warehouse in Rotterdam."
        ).matched
        is True
    )


def test_latham_watkins_office_not_latham_hq() -> None:
    firm = match_post(
        "Leading Capital Markets and M&A Partners Strengthen Latham & Watkins' "
        'Hong Kong Office #China #Hong_Kong #Latham_Watkins'
    )
    assert firm.matched is False
    assert firm.reason == 'hard_negative'
    assert (
        match_post(
            'Banking giant to build new regional HQ in Latham. Spending $23 million on '
            'a new regional office in Latham.'
        ).matched
        is True
    )
    assert match_post('Traffic backed up at Latham Circle this afternoon.').matched is True


def test_oregon_south_west_albany_not_south_albany_ny() -> None:
    oregon = match_post(
        '',
        alt_text=(
            'Mid-Willamette Conference football preview: 2026 team outlooks, predicted '
            'order of finish Breaking down the 5A Mid-Willamette, including Dallas, '
            'Corvallis, Crescent Valley, Lebanon, Silverton, South Albany and West Albany'
        ),
    )
    assert oregon.matched is False
    assert oregon.reason == 'hard_negative'
    assert (
        match_post("Kathy Hochul's Sikorsky just touched down at 4B0 (South Albany).").matched
        is True
    )
    assert match_post('Construction starts in South Albany near the airport.').matched is True

    volleyball = match_post(
        'New Girls Volleyball photo gallery: South Albany RedHawks vs West Albany Bulldogs '
        '- Oct 27, 2026 by Jay Johnson featuring schools: South Albany, West Albany'
    )
    assert volleyball.matched is False
    assert volleyball.reason == 'hard_negative'
    assert match_post('South Albany RedHawks vs West Albany Bulldogs').matched is False

    greater = match_post(
        "Greater Albany's school board is weighing pension-obligation bonds.\n\n"
        '#OR #MarketReadiness #FinancialTransparency #PublicEducation',
        alt_text=(
            'Board hears pension-bond briefing; bond adviser urges early authorization. '
            'Piper Jaffray briefed the Greater Albany Public School District.'
        ),
        author_handle='citizenptnewsor.bsky.social',
    )
    assert greater.matched is False
    assert greater.reason == 'hard_negative'
    assert (
        match_post(
            'Greater Albany trail network expansions were discussed at City Hall (#AlbanyNY).'
        ).matched
        is True
    )


def test_palace_ichabod_howes_518_and_section2_bethlehem_recall() -> None:
    assert (
        match_post(
            "Trey Anastasio Band will perform at Albany's Palace Theatre on Nov. 12 "
            'before joining Billy Strings for benefit concerts later in November.'
        ).matched
        is True
    )
    assert (
        match_post(
            'Ichabod Crane Central School district board members say they will give public '
            'financial updates, with Valatie residents wanting more answers.'
        ).matched
        is True
    )
    assert (
        match_post(
            'The Iroquois Museum in Howes Cave houses a comprehensive collection of '
            'modern Iroquois art.'
        ).matched
        is True
    )
    assert match_post('Burn ban goes into effect this week. #518outdoors').matched is True
    assert (
        match_post(
            "With confidence skyrocketed, Bethlehem girls' basketball is surging into the "
            'state final four (Section 2). #518hoops'
        ).matched
        is True
    )
    assert match_post('Shenendehowa senior Liam Anderson started powerlifting.').matched is True


def test_lasnny_amtrak_window_saratoga_special_and_1777_recall() -> None:
    assert (
        match_post(
            'Help keep families in their homes. LASNNY is hiring a Foreclosure Prevention '
            'Attorney in Albany to represent homeowners facing foreclosure.'
        ).matched
        is True
    )
    assert (
        match_post(
            'AMTRAK Empire Service (233) NYP->ALB [2026-08-31] Alert:\n'
            'Delay Notification: As of 2:07 PM ET Empire Service Train 233 is operating '
            'approximately 40 minutes late into Albany (ALB) due to rail congestion '
            'along the route.'
        ).matched
        is True
    )
    assert (
        match_post(
            'Twinkle Town, the impressive six-length winner of the Grade 2 Saratoga '
            'Special on Aug. 1 who was scheduled to run in Sunday’s Grade 1 Hopeful.'
        ).matched
        is True
    )
    assert (
        match_post(
            'In 1777, no one knew Saratoga would become a turning point. An American '
            'army was still being built.'
        ).matched
        is True
    )


def test_seattle_times_union_not_times_union() -> None:
    seattle = match_post(
        'Help the Seattle Times union keep AI out of the newsroom.',
        alt_text=(
            'Save Seattle journalism. Members of The Seattle Times Union are being '
            'asked to tell these essential stories.'
        ),
    )
    assert seattle.matched is False
    assert seattle.reason == 'hard_negative'
    assert match_post('Times Union coverage of downtown #AlbanyNY redevelopment.').matched is True


def test_helderberg_southafrica_hashtag_not_escarpment() -> None:
    sa = match_post(
        "Montego's Bags o Wags partners with Sweet Paws to support Helderberg "
        'community caregivers #southafrica',
        alt_text='Sweet Paws Rescue and Care in the Helderberg community.',
    )
    assert sa.matched is False
    assert sa.reason == 'hard_negative'
    assert match_post('Hike the Helderberg Escarpment this weekend near #AlbanyNY.').matched is True


def test_schaghticoke_rd_kent_ct_not_town() -> None:
    ct = match_post(
        'South Cascades along Schaghticoke Rd., Kent, CT. Roadside…60 feet. '
        '#Connecticut #NewEngland #waterfalls'
    )
    assert ct.matched is False
    assert ct.reason == 'hard_negative:schaghticoke_ct'
    assert match_post('Town of Schaghticoke, NY board meeting tonight.').matched is True


def test_watervliet_mi_bridgman_hs_ratings_not_ny() -> None:
    mi = match_post(
        '2026 Ratings: Bridgman. BOYS TEAM RATINGS Buchanan Red Arrow Watervliet '
        'Hartford Bloomingdale.'
    )
    assert mi.matched is False
    assert mi.reason == 'entity_other:watervliet_mi'
    assert match_post('Watervliet, NY water main break on 19th Street.').matched is True


def test_troy_pa_bradford_nws_not_troy_ny() -> None:
    pa = match_post(
        'Tornado Warning issued by NWS Binghamton NY',
        alt_text=(
            'Western Bradford County in northeastern Pennsylvania. At 631 PM EDT, '
            'a severe thunderstorm was located over Springfield, or over Troy, '
            'moving southeast at 25 mph.'
        ),
    )
    assert pa.matched is False
    assert pa.reason == 'hard_negative:troy_pa'
    assert (
        match_post(
            'Democrats and Republicans in Troy, New York, took on a national '
            'Catholic health system.'
        ).matched
        is True
    )


def test_rotterdam_world_city_architecture_not_ny() -> None:
    arch = match_post(
        'Ten architecture and design events this month in Detroit, NYC, LA, '
        'San Francisco, Houston, London, Hong Kong, Paris, and Rotterdam.',
        alt_text='architecture & design events available in Paris and Rotterdam.',
    )
    assert arch.matched is False
    assert arch.reason == 'hard_negative:malta_europe'
    assert match_post('Meal Train for Rotterdam Community Center Free Food Fridge').matched is True


def test_troy_johnson_founder_not_troy_ny() -> None:
    person = match_post(
        'The Future of Book Publishing from the WSJ Future of Everything Festival',
        alt_text=(
            'The festival was held in New York City on May 18, 2022. In this clip, '
            "AALBC.com's Founder, Troy Johnson discusses publishing."
        ),
    )
    assert person.matched is False
    assert person.reason == 'hard_negative:troy_person_name'
    assert match_post('Dinner in Troy, New York tonight.').matched is True


def test_albany_riverfront_powers_park_saratoga_derby_liberty_recall() -> None:
    assert (
        match_post(
            'Critically Acclaimed Jazz Artists set to Perform at Albany Riverfront '
            'Jazz Festival returning to Jennings Landing.'
        ).matched
        is True
    )
    assert match_post("The second jam, held at Troy's Powers Park on August 15.").matched is True
    assert (
        match_post('Saratoga Derby winner Glacius returns in Saturday Nashville Derby.').matched
        is True
    )
    assert (
        match_post("Ben Weaver is working in George Weaver's Saratoga barn this meet.").matched
        is True
    )
    assert (
        match_post(
            "The Liberty Park redevelopment in Albany will team two of the region's "
            'biggest development companies.'
        ).matched
        is True
    )
    assert match_post('Campaign to keep the Burdett Birth Center open.').matched is True


def test_new_york_times_union_not_times_union() -> None:
    nyt = match_post(
        'Unionized New York Times staffers are speaking out against Kalshi.',
        alt_text='New York Times Union Demands Company Abandon Kalshi Talks',
    )
    assert nyt.matched is False
    assert nyt.reason == 'hard_negative'
    assert match_post('Times Union coverage of downtown #AlbanyNY redevelopment.').matched is True


def test_troy_road_ithaca_not_troy_ny() -> None:
    ithaca = match_post(
        'The Ithaca Planning Board approved the community solar project on Troy Road. '
        '#EastIthacaTompkinsCounty #NY'
    )
    assert ithaca.matched is False
    assert ithaca.reason == 'hard_negative:troy_road_ithaca'
    assert match_post('Road work on Troy Road near #AlbanyNY starts Monday.').matched is True


def test_troy_pa_near_troy_nws_binghamton() -> None:
    pa = match_post(
        'Severe Thunderstorm Warning issued by NWS Binghamton NY. '
        'Storm over Springfield, or near Troy, moving southeast at 30 mph.'
    )
    assert pa.matched is False
    assert pa.reason == 'hard_negative:troy_pa'
    assert (
        match_post(
            'Democrats and Republicans in Troy, New York, took on a national '
            'Catholic health system.'
        ).matched
        is True
    )


def test_troy_achilles_film_not_troy_ny() -> None:
    film = match_post(
        'Troy Achilles Speech to Myrmidons [HD]',
        alt_text='ALL Democrats: NY Rep Jeffries, NY Sen Schumer follow the Mag 7.',
    )
    assert film.matched is False
    assert film.reason == 'hard_negative:troy_person_name'
    pitt = match_post('Brad Pitt in Troy (2004). Watching in New York tonight.')
    assert pitt.matched is False
    assert pitt.reason == 'hard_negative:troy_person_name'
    assert match_post('Dinner in Troy, New York tonight.').matched is True


def test_yaddo_saratoga_and_rotterdamcc_allowlist() -> None:
    assert match_post('The Yaddo Mansion in Saratoga, 2025.').matched is True
    from server.allowlists import load_allowlist_dids, load_allowlist_handles

    dids = load_allowlist_dids()
    handles = load_allowlist_handles()
    kept = match_post(
        "Don't forget, Rotterdam! Sister Harmony Group this Friday.",
        author_did='did:plc:4larojxjaliyaswc47za27zi',
        author_handle='rotterdamcc.bsky.social',
        allowlist_dids=dids,
        allowlist_handles=handles,
    )
    assert kept.matched is True
    assert kept.reason == 'allowlist_did'


def test_albany_wire_remote_albuquerque_not_local() -> None:
    remote = match_post(
        'ALBANY, N.Y., Sept. 03, 2026 (GLOBE NEWSWIRE) — Curia Global, Inc. '
        'today announced the grand opening of its expanded campus in '
        'Albuquerque, New Mexico.'
    )
    assert remote.matched is False
    assert remote.reason == 'hard_negative:albany_wire_remote'
    assert (
        match_post(
            'ALBANY, N.Y. (WRGB) — Lawmakers met in the state Capitol about housing.'
        ).matched
        is True
    )
    assert match_post('ALBANY, N.Y. — A new brewery opens on Lark Street downtown.').matched is True


def test_albany_wire_remote_queens_hospital_not_local() -> None:
    """Albany dateline + Queens/statewide hospital awards drop; local rescues keep."""
    queens = match_post(
        'ALBANY, N.Y. - Gov. Kathy Hochul announced Monday that eight New York '
        'hospitals will receive energy-efficiency awards. The photograph shows '
        'Elmhurst Hospital Center in Queens, one of the hospitals receiving funds.'
    )
    assert queens.matched is False
    assert queens.reason in {
        'hard_negative:albany_wire_remote',
        'hard_negative:albany_wire_statewide_hospitals',
    }

    # Truncated link-card copy (no Queens token) still drops via statewide hospitals.
    truncated = match_post(
        'ALBANY, N.Y. - Gov. Kathy Hochul announced Monday that eight New York '
        'hospitals will receive a combined nearly $28 million for energy projects.'
    )
    assert truncated.matched is False
    assert truncated.reason == 'hard_negative:albany_wire_statewide_hospitals'

    rescued = match_post(
        'ALBANY, N.Y. — Albany Med and a Queens hospital both received NYSERDA '
        'energy grants announced at Empire State Plaza.'
    )
    assert rescued.matched is True

    queensbury = match_post('ALBANY, N.Y. — Early voting opens in Queensbury near Glens Falls.')
    assert queensbury.matched is True
    assert queensbury.reason == 'strong_positive'


def test_albany_ithaca_contrast_not_cap_region() -> None:
    poem = match_post(
        'I decided to become The Poet Laureate Of Tompkins County, New York. '
        "I don't want to stray again - Not up to Albany, Where the bureaucracy "
        'Survives. Ithaca is where The hearts and souls Of New York Naturally reside.'
    )
    assert poem.matched is False
    assert poem.reason == 'hard_negative:albany_ithaca_contrast'
    assert (
        match_post(
            'Jules Netherland traveled from the Bronx to the New York state Capitol '
            'in Albany several times to lobby for medical aid in dying.'
        ).matched
        is True
    )


def test_glens_falls_and_empire_underground_keep() -> None:
    assert match_post('GLENS FALLS NY Sep 3 Climate Report: High: 82 Low: 59').matched is True
    assert match_post('Glens Falls boys soccer beat Ichabod Crane 3-0').matched is True
    assert match_post('Show tonight at Empire Underground').matched is True
    assert (
        match_post('Moon Tooth announce East Coast dates: Nov. 21 @ Empire Underground').matched
        is True
    )
    assert match_post('Tickets on sale for Saturday at Empire Underground').matched is True
    assert match_post('Doors at 7 — #empireunderground').matched is True
    # Mycelium Empire / Capra Solutions card: lowercase "fungal empire underground".
    fungal = match_post(
        "It's National Mushroom Day! Play Mycelium Empire.",
        alt_text=(
            'Mycelium Empire by Capra Solutions Grow a fungal empire underground — '
            'spread, mutate, and dominate every ecosystem.'
        ),
    )
    assert fungal.matched is False


def test_brussels_municipality_capital_region_is_belgium() -> None:
    brussels = match_post(
        'The City of Brussels is now the seventh municipality in the Capital Region '
        'to throw its weight behind the Region’s legal proceedings.',
        alt_text=(
            'City of Brussels joins other municipalities in the fight against RNP-07L overflights'
        ),
    )
    assert brussels.matched is False
    assert brussels.reason == 'hard_negative:belgium_capital_region'
    assert (
        match_post(
            'Capital Region mayors meet partners in Brussels for a twinning trip '
            'with #AlbanyNY officials.'
        ).matched
        is True
    )


def test_delhi_imd_capital_region_is_india() -> None:
    delhi = match_post(
        'IMD Red Alert Delhi Issued: Heavy Rains and Severe Waterlogging!',
        alt_text=(
            'IMD red alert Delhi brings heavy rain and severe waterlogging to the '
            'capital region, disrupting flights and transit. #India #DelhiRain'
        ),
    )
    assert delhi.matched is False
    assert delhi.reason == 'hard_negative:india_capital_region'
    assert (
        match_post('Flood advisory for the Capital Region tonight near #AlbanyNY.').matched is True
    )


def test_schenectady_multi_state_hashtag_spam_drops() -> None:
    spam = match_post(
        'Fire up @\nSnap: funkykush.85\n\n'
        '#Creek #Frederick #Maryland #Oshkosh #Wisconsin #Pittsburg '
        '#Palo-Alto #Bossier-City #Louisiana #Portland #Maine '
        '#Schenectady #New-York'
    )
    assert spam.matched is False
    assert spam.reason == 'hard_negative:schenectady_hashtag_spam'
    assert match_post('Schenectady City Council meets Tuesday at City Hall.').matched is True


def test_albany_fm_bandscan_nyc_not_ny_context() -> None:
    dx = match_post(
        'Drove to Mt Greylock Summit with family. Did FM Bandscan on the way down: '
        'VT, NH, Boston, Albany, Springfield, CT. No NYC or HV. #fmdx #dx'
    )
    assert dx.matched is False
    assert dx.reason == 'hard_negative:albany_bandscan'
    assert match_post('FM bandscan from downtown #AlbanyNY caught WRPI tonight.').matched is True


def test_empac_and_pine_bush_and_proctors_sold_out_keep() -> None:
    assert match_post('EMPAC presents a new media installation this week.').matched is True
    assert match_post('Albany Pine Bush Preserve trail conditions after rain.').matched is True
    assert match_post('Sold out night at Proctors — what a show.').matched is True
    assert match_post('Proctors is a beautiful historic building downtown.').matched is False


def test_dutch_rotterdam_bethlehem_person_not_multi_local() -> None:
    dutch = match_post(
        'Gifmoorden lijken maar zelden voor te komen. Toch werden zowel Rotterdam '
        'als Den Haag deze zomer opgeschrikt door opzienbarende zaken. '
        'Toxicoloog Corine Bethlehem legt uit waarom gif zo’n angstaanjagend '
        'effectief moordmiddel kan zijn.'
    )
    assert dutch.matched is False
    assert dutch.reason in {
        'hard_negative:malta_europe',
        'hard_negative:bethlehem_person_name',
    }
    short = match_post('Rotterdam. Toxicoloog Corine Bethlehem legt uit.')
    assert short.matched is False
    assert short.reason == 'hard_negative:bethlehem_person_name'
    assert match_post('Town of Bethlehem NY board meeting tonight.').matched is True
    assert match_post('Tonight at Rotterdam Square Mall in Rotterdam, NY').matched is True


def test_galway_dublin_city_walk_list_not_galway_ny() -> None:
    walk = match_post(
        'Walked London, Birmingham, Glasgow, Edinburgh, NYC, DC, Berlin, '
        'Galway, Dublin, Paris, Wellfleet etc'
    )
    assert walk.matched is False
    assert walk.reason == 'hard_negative:galway_ireland'
    assert match_post('Galway NY high school soccer tonight').matched is True


def test_schenectady_avenue_not_city() -> None:
    ave = match_post('Schenectady Ave.')
    assert ave.matched is False
    assert ave.reason == 'hard_negative'
    assert match_post('Schenectady Avenue in Brooklyn').matched is False
    assert match_post('Schenectady was built by General Electric.').matched is True


def test_opera_saratoga_thespa_and_with_anticipation_recall() -> None:
    opera = match_post(
        'Mary Birnbaum, currently the General and Artistic Director of '
        "Saratoga Springs' Opera Saratoga, will transition to an advisory role."
    )
    assert opera.matched is True
    spa = match_post(
        'Last 3 Days of the Saratoga summer meet! Prints available. #Saratoga #TheSpa #horseracing'
    )
    assert spa.matched is True
    stakes = match_post(
        "Saratoga: Liam's Law holds off heavily favored stablemate to win the With Anticipation."
    )
    assert stakes.matched is True


def test_massry_harriman_quackenbush_peebles_corning_nysm_recall() -> None:
    assert (
        match_post('HVCC Foundation is acquiring the Massry Center for the Arts.').matched is True
    )
    assert match_post('Renovations continue at the Harriman Campus.').matched is True
    assert match_post('Brunch at Quackenbush Square this Saturday.').matched is True
    assert match_post('Peebles Island State Park hike tomorrow.').matched is True
    assert match_post('Walk along the Corning Preserve trail.').matched is True
    assert match_post('New exhibit opens at the New York State Museum.').matched is True


def test_nested_saratoga_springs_prefers_longer_token() -> None:
    """Nested saratoga ⊂ saratoga springs must not pick bare saratoga alphabetically."""
    both = match_post("Visiting Saratoga Springs' downtown shops near Broadway.")
    assert both.matched is False
    assert both.reason == 'ambiguous_no_context:saratoga springs'
    assert match_post('Saratoga Springs, NY city council meets Tuesday.').matched is True


def test_cardiff_wales_capital_region_not_ny() -> None:
    card = match_post(
        'Major infrastructure and regeneration projects across south-east Wales '
        'could gain access to investment expertise and capital under a new '
        "partnership with the UK's National Wealth Fund.",
        alt_text=(
            'Cardiff Capital Region to gain access to UK National Wealth Fund '
            'Nation.Cymru staff report.'
        ),
        author_handle='nation.cymru',
    )
    assert card.matched is False
    assert card.reason in {
        'hard_negative',
        'hard_negative:uk_wales_capital_region',
    }
    # Body "Capital Region" + Wales without the Cardiff phrase.
    wales = match_post(
        'Investment across south-east Wales for the Capital Region.',
    )
    assert wales.matched is False
    assert wales.reason == 'hard_negative:uk_wales_capital_region'
    handle_only = match_post(
        'A Capital Region partnership with the National Wealth Fund.',
        author_handle='nation.cymru',
    )
    assert handle_only.matched is False
    assert handle_only.reason == 'hard_negative:uk_wales_capital_region'
    assert (
        match_post('Anyone in the Capital District/Saratoga area, Mohawk Valley?').matched is True
    )


def test_fai_cup_waterford_galway_not_multi_local() -> None:
    fai = match_post(
        'Gonna be a Waterford/Galway final, calling it now. With the Blues to '
        'prevail and get our hands on only our 3rd FAI Cup.'
    )
    assert fai.matched is False
    assert fai.reason == 'hard_negative:galway_ireland'
    assert match_post('Drive from Galway to Waterford for the farmers market.').matched is True


def test_siege_of_troy_film_not_troy_ny() -> None:
    siege = match_post(
        'Did you ever feel that King of New York could have done with a bit more '
        'Wing Chun? That the siege of Troy might have been handled a bit more '
        'successfully if the Greeks had a bazooka?',
        alt_text='Father Joe Review – Venice Film Festival',
    )
    assert siege.matched is False
    assert siege.reason == 'hard_negative:troy_person_name'
    assert match_post('Dinner in Troy, New York tonight.').matched is True


def test_hopeful_stakes_and_worktab_saratoga_recall() -> None:
    hopeful = match_post(
        'Saratoga: The Good Life is 2-for-2 after his 4-length triumph in the '
        'Grade 1 Hopeful Stakes.'
    )
    assert hopeful.matched is True
    worktab = match_post(
        'Magnitude returned to the worktab at Saratoga on Sept. 6, breezing a '
        'half-mile in his first move since the Whitney.'
    )
    assert worktab.matched is True


def test_castor_troy_wrestling_not_multi_local() -> None:
    nxt = match_post(
        'More NXT Releases according to Pro Wrestling Illustrious:\n'
        '* Bryceton Cleese\n'
        '* Axel Rainstorm\n'
        '* Castor Troy\n'
        '* Bethlehem Jesusface\n'
        '* Oaklynnsleigh Zee'
    )
    assert nxt.matched is False
    assert nxt.reason == 'hard_negative:troy_person_name'
    assert match_post('Castor Street reopen in Troy, New York next week.').matched is True


def test_downtown_albany_and_troy_iron_nail_recall() -> None:
    downtown = match_post(
        'Investors are lining up apartment conversions of two downtown Albany buildings.'
    )
    assert downtown.matched is True
    iron = match_post('1800s Factory RUINS and FORGOTTEN Tunnel (Troy Iron and Nail Factory)')
    assert iron.matched is True


def test_america250_and_funny_cide_gio_ponti_saratoga_recall() -> None:
    america = match_post('I explore that question through Saratoga and America250.')
    assert america.matched is True
    funny = match_post('Scramjet won the Funny Cide Stakes on closing day.')
    assert funny.matched is True
    gio = match_post('Siyouincanada took the Gio Ponti on the last card of the meet.')
    assert gio.matched is True


def test_gio_ponti_designer_not_stakes() -> None:
    designer = match_post("L'objet design : la théière Aéro, le chef-d'oeuvre fuselé de Gio Ponti")
    assert designer.matched is False
    stakes = match_post('Gio Ponti Stakes drew a full field on closing day.')
    assert stakes.matched is True


def test_saratoga_national_historical_park_and_battlefield_landmarks() -> None:
    park = match_post(
        "On Sept. 19, 1777, Burgoyne's army fought at Freeman's Farm. "
        'Walk the ground today at Saratoga National Historical Park.'
    )
    assert park.matched is True
    assert match_post('Tour Bemus Heights before the evening lecture.').matched is True
    assert match_post('Bemis Heights overlooks the Hudson battlefield trail.').matched is True


def test_funny_bones_albany_comedy_recall() -> None:
    show = match_post('Omg we saw comedian Trae Crowder at Funny Bones in Albany- we howled.')
    assert show.matched is True
    # Other-city Funny Bone franchises without Cap Region towns stay out.
    other = match_post('Caught a set at Funny Bones in Dayton last night.')
    assert other.matched is False


def test_philippines_metro_manila_capital_region_not_ny() -> None:
    manila = match_post(
        'Jobless rate climbs as growth slows.',
        alt_text=(
            'Philippine jobless rate surges to 4-year high as growth slows '
            'The capital region of Metro Manila logged the highest jobless rate '
            'of 8.2 per cent.'
        ),
    )
    assert manila.matched is False
    assert manila.reason in {
        'hard_negative',
        'hard_negative:philippines_capital_region',
    }
    assert (
        match_post(
            'Capital Region students visited Metro Manila on exchange before '
            'returning to #AlbanyNY.'
        ).matched
        is True
    )


def test_florida_crtpa_capital_region_not_ny() -> None:
    crtpa = match_post(
        'Today we visited the Orchard Pond Greenway with the team from Capital '
        'Region Transportation Planning Agency to look at SunTrail upgrades. '
        'CRTPA will hold another public meeting soon.'
    )
    assert crtpa.matched is False
    assert crtpa.reason in {
        'hard_negative',
        'hard_negative:florida_crtpa_capital_region',
    }
    orchard = match_post(
        'Capital Region trail planners toured Orchard Pond Greenway near Tallahassee.'
    )
    assert orchard.matched is False
    assert orchard.reason == 'hard_negative:florida_crtpa_capital_region'
    assert match_post('Capital Region trail planners met in Saratoga County.').matched is True


def test_clark_hall_not_lark_hall() -> None:
    guelph = match_post(
        '33 years ago today Fugazi played Peter Clark Hall University of Guelph, '
        'Guelph, ON, Canada with Burn 51 and Shudder to Think.',
        alt_text='location map',
    )
    assert guelph.matched is False
    assert match_post('Albany: Helmet @ Lark Hall this Friday.').matched is True


def test_travers_brothers_not_travers_stakes() -> None:
    creed = match_post(
        'Edward recruits Lucy to the Jackdaw and helps Assassins Rhona Dinsmore '
        'and the Travers brothers.',
        alt_text="Assassin's Creed: Black Flag Resynced | Part 5",
    )
    assert creed.matched is False
    assert (
        match_post("It's Travers Day at Saratoga. The main event is at 6:35 p.m.").matched is True
    )


def test_stillwater_ok_acars_not_stillwater_ny() -> None:
    acars = match_post(
        'Air to Ground Message: NYC CREW who got taken off. '
        'Area: Stillwater, OK, USA Type: Airbus A319'
    )
    assert acars.matched is False
    assert acars.reason == 'hard_negative:stillwater_ok'
    assert match_post('Stillwater, NY town board meets Tuesday.').matched is True


def test_erasmusbrug_rotterdam_not_rotterdam_ny() -> None:
    dutch = match_post(
        'Brooklyn Bridge en Ponte Vecchio naast bruggetje over de Dommel',
        alt_text=(
            'De Ponte Vecchio in Florence, de Brooklyn Bridge in New York, '
            'het viaduct in Millau en de Erasmusbrug in Rotterdam: wat heeft '
            'dat te maken met het simpele nieuwe bruggetje over de Dommel in '
            'Den Bosch?'
        ),
    )
    assert dutch.matched is False
    assert dutch.reason == 'hard_negative:malta_europe'
    assert match_post('New bakery opens in Rotterdam, NY this weekend.').matched is True


def test_tipsy_taco_latham_recall() -> None:
    tipsy = match_post(
        'Tipsy Taco Cantina in Latham is getting a different name and a new menu.',
        alt_text='Latham restaurant to get different name, new menu',
    )
    assert tipsy.matched is True


def test_monica_latham_routledge_not_latham_ny() -> None:
    academic = match_post(
        'Publication: Monica Latham, "Virginia Woolf in the French Imagination". '
        'London; New York: Routledge, 2026. ISBN 9781032878904'
    )
    assert academic.matched is False
    assert academic.reason == 'hard_negative:latham_person_name'
    assert match_post('New cafe opens in Latham, NY next to the circle.').matched is True


def test_loudonville_nws_cleveland_ashland_not_ny() -> None:
    nws = match_post(
        'Special Weather Statement issued September 9 at 6:03PM EDT by NWS Cleveland OH '
        'At 603 PM EDT, Doppler radar was tracking a strong thunderstorm over '
        'Loudonville, or 16 miles south of Ashland, moving east at 40 mph.'
    )
    assert nws.matched is False
    assert nws.reason == 'hard_negative:loudonville_oh'
    northeast = match_post(
        'Loudonville Dog Breeder Hit With 10 New Charges, Including Animal Cruelty '
        '#NortheastOhio #News'
    )
    assert northeast.matched is False
    assert northeast.reason == 'hard_negative:loudonville_oh'
    assert match_post('Road work begins in Loudonville near Albany this week.').matched is True


def test_rotterdam_filmmaker_venice_not_rotterdam_ny() -> None:
    film = match_post(
        'Educated in Moscow and then New York, Georgian filmmaker Levan Kogashvili '
        'was discovered in Rotterdam in 2010 with his debut film. After winning awards '
        'at Tribeca and Jeddah, he is presenting Guria at #Venice2026.'
    )
    assert film.matched is False
    assert film.reason == 'hard_negative:malta_europe'
    assert match_post('New bakery opens in Rotterdam, NY this weekend.').matched is True


def test_capitaldistrict_hashtag_and_local_festival_recall() -> None:
    assert (
        match_post(
            'Bus trip from #GlensFalls to #Albany for the show. #capitaldistrict #northcountry'
        ).matched
        is True
    )
    assert match_post('Autumn Glow Festival opens in Rotterdam').matched is True
    assert match_post('Giant Saratoga Pumpkinfest set to stage for 11th year').matched is True
    assert (
        match_post(
            "Recovery Sports Grill on New Scotland Ave has been Albany's go-to sports bar"
        ).matched
        is True
    )
    assert (
        match_post('Second venture for Albany Ale & Oyster owners offers neighborhood feel').matched
        is True
    )
    assert (
        match_post('Man rescued on Thruway after dump truck overturns in Rotterdam').matched is True
    )
    assert match_post("From Scotia-Glenville's signing ceremony this week").matched is True
    assert (
        match_post("It's Whitney Day at Saratoga, and first post is about 40 minutes away.").matched
        is True
    )
    assert (
        match_post(
            'Saratoga Springs traveling to Christian Brothers Academy in a rematch '
            'of the Class AA sectional championship game.'
        ).matched
        is True
    )
    assert (
        match_post(
            "Amid NYSDOH's investigation into the Albany Center for Independent Living "
            'and Delmar Center for Rehabilitation and Nursing'
        ).matched
        is True
    )


def test_route_787_takoma_park_md_not_albany_i787() -> None:
    md = match_post(
        'Twice-yearly #TakomaPark check: new (9/6/2026) Ride On Route 18 schedule '
        'still shows Flower Avenue as Route 787. It is no longer a Maryland state route.\n'
        'assets.montgomerycountymd.gov/files/2026-0...'
    )
    assert md.matched is False
    assert md.reason == 'hard_negative:route_787_md'
    assert match_post('Crash on I-787 northbound near downtown Albany.').matched is True
    assert match_post('Construction on Route 787 in Albany NY this weekend.').matched is True


def test_albany_sheriff_library_semiconductor_and_saratoga_dining_recall() -> None:
    assert (
        match_post(
            "ALBANY SHERIFF'S INVESTIGATOR Busted for Allegedly Using Flock Cameras "
            'to Track Ex-girlfriend 3,000 TIMES'
        ).matched
        is True
    )
    assert (
        match_post(
            'Tattoo artist talk about Japanese Yokai drawing at the Albany public library'
        ).matched
        is True
    )
    assert (
        match_post(
            "An auction of a defunct semiconductor startup's equipment is on hold after "
            "the firm's Albany landlord sought protections from potential damage."
        ).matched
        is True
    )
    assert (
        match_post(
            "It's always exciting when a new restaurant comes to Saratoga. But when "
            "Noah's Italian and Bear's Cup Bakehouse opened within about a week…"
        ).matched
        is True
    )


def test_venezuela_capital_region_not_ny() -> None:
    venezuela = match_post(
        'How Organized Communities Are Rebuilding in the Wake of Venezuela’s Twin Earthquakes',
        alt_text=(
            'At 3:55 a.m. on June 25, a flicker of cellular service allowed Carlos '
            'to send word from La Guaira that he and his family had survived the '
            'twin earthquakes that shook Venezuela’s capital region hours earlier.'
        ),
    )
    assert venezuela.matched is False
    assert venezuela.reason in {
        'hard_negative',
        'hard_negative:venezuela_capital_region',
    }
    assert (
        match_post(
            'Capital Region students visited Caracas after studying Venezuela’s '
            'capital region, then returned to #AlbanyNY.'
        ).matched
        is True
    )


def test_troy_conner_spartanburg_not_troy_ny() -> None:
    sc = match_post(
        'Seventh Circuit Solicitor Barry Barnette explained Christopher Kastner '
        'tracked his wife to the tattoo shop, attacked her, and then shot Troy Conner.',
        alt_text=(
            'Suspect accused of Upstate tattoo shop murder denied bond An arrest '
            'has been made in a Spartanburg County shooting late Thursday night '
            'that has left a man dead.'
        ),
    )
    assert sc.matched is False
    assert sc.reason in {
        'hard_negative:troy_sc',
        'hard_negative:troy_person_name',
    }
    assert match_post('Dinner in Troy, New York tonight.').matched is True


def test_bethlehem_area_lehigh_valley_not_town_of_bethlehem() -> None:
    area = match_post(
        'Bethlehem Area students remember 9/11 first responders by climbing 110 flights of steps',
        alt_text=(
            'Over 2,000 Liberty and Freedom high school students got together '
            'Friday to climb 110 flights of steps, in honor of the floors New York '
            'firefighters climbed on Sept. 11, 2001.'
        ),
    )
    assert area.matched is False
    assert area.reason == 'hard_negative:bethlehem_pa'
    lehigh = match_post(
        'From my longtime news home... #LehighValley #Allentown #Bethlehem #Easton #Pa07 mcall.com'
    )
    assert lehigh.matched is False
    assert lehigh.reason == 'hard_negative:bethlehem_pa'
    assert match_post('Town of Bethlehem, NY board meeting tonight.').matched is True


def test_brook_tavern_stillwater_burgoyne_and_section2_recall() -> None:
    assert match_post('Brook Tavern in Saratoga is sold, minimal changes planned.').matched is True
    assert (
        match_post(
            'On Sept. 11, 1777, the American army waited at Stillwater for Burgoyne.'
        ).matched
        is True
    )
    assert (
        match_post(
            'Stand at Stillwater today and the landscape looks quiet. In Sept. 1777, '
            'thousands of soldiers were preparing for battle.'
        ).matched
        is True
    )
    assert match_post('Section 2 football: Shaker vs Colonie at 7 tonight.').matched is True
    assert match_post('Pine Bush Observatory open house this weekend.').matched is True
    assert match_post('Town of Halfmoon board meeting tonight.').matched is True


def test_rotterdam_netherlands_oil_exchange_not_ny() -> None:
    nl = match_post(
        'Ab Montag wird mit massivem Anstieg des Ölpreises gerechnet an den Börsen in '
        'New York in den USA u. Rotterdam in den Niederlanden u. Frankfurt am Main '
        'in der BRD!'
    )
    assert nl.matched is False
    assert nl.reason == 'hard_negative:malta_europe'
    assert match_post('Town board meeting in Rotterdam, NY tonight.').matched is True
    assert match_post("BJ's Warehouse Club in Rotterdam is hiring.").matched is True


def test_town_of_malta_cdta_and_local_venue_recall() -> None:
    assert match_post('Town of Malta community day this Saturday.').matched is True
    assert match_post('GlobalFoundries Malta campus hiring fair next week.').matched is True
    assert match_post('CDTA route 12 schedule changes Monday.').matched is True
    assert match_post('Howe Caverns school field trip Friday.').matched is True
    assert match_post('USS Slater destroyer escort tours this Sunday.').matched is True
    assert match_post('LarkFest street festival this weekend.').matched is True
    assert match_post('Pearlpalooza downtown this weekend.').matched is True
    assert match_post('Five Rivers Environmental Education Center programs.').matched is True
    assert match_post('Indian Ladder Trail open for hiking.').matched is True
    assert match_post('Thacher Park overlook hike Sunday.').matched is True
    assert match_post('Collar City Tweed Ride Sunday.').matched is True
    assert match_post('Canfield Casino ghost tour tickets.').matched is True
    assert match_post('Vischer Ferry firefighters respond to a garage fire.').matched is True
    assert match_post('Hart Cluett Museum exhibit opens.').matched is True
    assert match_post('Burden Iron Works museum Saturday.').matched is True
    assert match_post('Bombers Burrito Bar downtown special.').matched is True
    assert match_post('WAMC Roundtable tomorrow morning.').matched is True
    assert match_post('Siena Saints tip off tonight.').matched is True
    assert (
        match_post(
            'Siena hosts Binghamton on Nov. 8, 2026 at 4 p.m. ET, with Siena '
            'coming off a 70-68 loss to Maine.'
        ).matched
        is True
    )
    assert match_post('Princeton hosts Siena on Nov. 8 at 1 p.m. ET.').matched is True
    assert (
        match_post(
            'The strip club near our Franciscan college in Albany was named Night '
            'Moves. We had party friars at Siena, so it was only a mildly '
            'surprised reaction.'
        ).matched
        is True
    )
    # Italian tourism and Times/Siena poll shorthand stay out without College.
    assert match_post('Visiting Siena this fall for the Palio.').matched is False
    assert (
        match_post(
            'A New York Times/Siena poll from mid-September found 62% of likely '
            'voters did not know who Piker was.'
        ).matched
        is False
    )
    assert match_post('Secret Caverns after dark tour.').matched is True


def test_wamc_westfield_ma_not_capital_region() -> None:
    """WAMC Western Mass Westfield/UMass wires must not keep on bare wamc."""
    shot_down = match_post(
        'For @wamc.org: JUST IN. The Westfield Planning Board has shot down a '
        'request to extend special permitting for a data center project proposed '
        'by Servistar.'
    )
    assert shot_down.matched is False
    assert shot_down.reason == 'hard_negative:wamc_western_mass'

    umass = match_post(
        "For @wamc.org - Tonight, Westfield's planning board could finally vote "
        'on a permit extension for the Servistar data center project. Last month, '
        'we reported on UMass Amherst polling that showed dismal numbers when it '
        'comes to support for data centers.'
    )
    assert umass.matched is False
    assert umass.reason == 'hard_negative:wamc_western_mass'

    assert match_post('For @wamc.org: Albany Common Council votes tonight.').matched is True
    assert match_post('WAMC Roundtable tomorrow morning.').matched is True


def test_bethlehem_universal_hall_houston_institute_stillwater_recall() -> None:
    assert match_post('Town of Bethlehem board meeting tonight on Delaware Ave.').matched is True
    assert match_post('Bethlehem Public Library hosts author night.').matched is True
    assert (
        match_post(
            'Wish Benefit Tour at Universal Preservation Hall in Saratoga Springs on October 6.'
        ).matched
        is True
    )
    assert match_post("Show at RPI's Houston Field House tonight.").matched is True
    assert match_post('New show at the Albany Institute of History & Art.').matched is True
    assert (
        match_post('America250 events in Stillwater along the Hudson this weekend.').matched is True
    )
    assert match_post('See you at Washington Park farmers market Saturday.').matched is True


def test_loudonville_mid_ohio_county_flood_not_ny() -> None:
    flood = match_post(
        'Flood Advisory in effect until 11:45 PM for Ashland, Holmes, Knox, Morrow, and '
        'Richland Counties. Avoid flooded roads near Mansfield, Loudonville, Mount Gilead.'
    )
    assert flood.matched is False
    assert flood.reason == 'hard_negative:loudonville_oh'
    severe = match_post(
        'Severe Thunderstorm Warning for Ashland, Holmes, Knox, and Richland Counties '
        'with rotation near Loudonville affecting Perrysville and Bellville.'
    )
    assert severe.matched is False
    assert severe.reason == 'hard_negative:loudonville_oh'
    assert match_post('Road work begins in Loudonville near Albany this week.').matched is True


def test_ireland_metrolink_capital_region_not_ny() -> None:
    metro = match_post(
        'Irish Government has approved MetroLink for detailed tendering. The line will '
        'link Swords and Dublin city centre, improving links across the capital region.'
    )
    assert metro.matched is False
    assert metro.reason == 'hard_negative:ireland_capital_region'
    assert (
        match_post('Join us for Capital Region Voter Registration Day in Albany.').matched is True
    )


def test_galway_girl_song_not_galway_ny() -> None:
    song = match_post(
        'R.E.M. - Leaving New York / Ed Sheeran - Galway Girl / The Police - Reggatta De Blanc'
    )
    assert song.matched is False
    assert song.reason == 'hard_negative:galway_ireland'
    assert match_post('Town of Galway NY hosts a farmers market this Saturday.').matched is True


def test_troy_nader_and_troy_davis_person_names_not_city() -> None:
    attorney = match_post(
        'Immigration Attorney Troy Nader Moslemi at Chinese Community event in NYC.'
    )
    assert attorney.matched is False
    assert attorney.reason == 'hard_negative:troy_person_name'
    heisman = match_post(
        'Rand-O thoughts on Iowa State, Eddie George, Troy Davis — and Paul McCartney. '
        'A 1995 weekend in downtown New York City.'
    )
    assert heisman.matched is False
    assert heisman.reason == 'hard_negative:troy_person_name'
    assert match_post('New cafe opens in Troy, NY near the waterfront.').matched is True


def test_stillwater_township_nj_not_stillwater_ny() -> None:
    nj = match_post(
        'CBS News New York: road rage on Millbrook Road in Stillwater Township. '
        'Sussex County, N.J. chair disputes allegations.'
    )
    assert nj.matched is False
    assert nj.reason == 'hard_negative:stillwater_nj'
    assert (
        match_post('Town of Stillwater hosts America250 celebration on Burgoyne Avenue.').matched
        is True
    )


def test_times_union_photo_credit_not_local_paper() -> None:
    credit = match_post(
        'Flock might be a tipping point in a broader anti-tech movement. '
        'Is Flock spying on you? (Jim Franco/Times Union/Getty)'
    )
    assert credit.matched is False
    assert credit.reason == 'hard_negative:times_union_photo_credit'
    article = match_post(
        'Times Union coverage: Common Council debates housing on Lark Street. '
        'Photo (Jim Franco/Times Union/Getty)'
    )
    assert article.matched is True


def test_albany_corporation_counsel_and_newyork_hashtag_recall() -> None:
    counsel = match_post(
        "John Reilly Jr. has been named as Albany's corporation counsel, setting up a "
        'Common Council confirmation process that will likely focus on his experience.'
    )
    assert counsel.matched is True
    sand = match_post(
        "Outdoor #News: #NewYork's Saratoga Sand Plains WMA is #Northern Zone hunting "
        'with a #Southern Zone feel'
    )
    assert sand.matched is True


def test_albany_avenue_crown_heights_not_city() -> None:
    nyc = match_post(
        'NYC yellow school bus slams apartment building during morning rush. '
        'Eastern Parkway near Albany Avenue in Crown Heights around 7:20 a.m.'
    )
    assert nyc.matched is False
    assert nyc.reason == 'hard_negative'
    assert match_post('Crash near Hackett Blvd in #AlbanyNY').matched is True


def test_curtain_call_theatre_and_colonie_local_cues() -> None:
    curtain = match_post(
        "Curtain Call Theater in Latham has a brilliant production of Delia Ephron's "
        'play Left on 10th showing through October 4th.'
    )
    assert curtain.matched is True
    assert match_post('Left on 10th at Curtain Call Theatre through October 4th').matched is True
    towers = match_post(
        'Six people have been sent to the hospital after a fire at the Towers of '
        'Colonie on Thursday'
    )
    assert towers.matched is True
    assert towers.reason == 'colonie_local'
    south = match_post('South Colonie CSD is looking for businesses to host Toys for Tots drives.')
    assert south.matched is True
    assert south.reason == 'colonie_local'


def test_bethlehem_town_board_not_person_or_star_of() -> None:
    board = match_post(
        'Tempers run hot at Town Board meeting as land-use battle drags on in '
        'Bethlehem with residents and Town Board divided over solutions.'
    )
    assert board.matched is True
    star = match_post(
        'A little waterfall of grass lily, star of Bethlehem & a little waterfall, '
        'both in the New York Botanical Garden'
    )
    assert star.matched is False
    assert star.reason == 'hard_negative:bethlehem_star_of'


def test_thespa_gunma_not_saratoga_spa() -> None:
    jp = match_post('【新生日本代表】#fcgifu #fctokyo #giravanz #hollyhock #thespa #trinita #verdy')
    assert jp.matched is False
    spa = match_post(
        'Last 3 Days of the Saratoga summer meet! Prints available. #Saratoga #TheSpa #horseracing'
    )
    assert spa.matched is True


def test_ichabod_crane_literary_not_school() -> None:
    lyric = match_post("Someday I'll win I'm not Ichabod Crane And though dark my days")
    assert lyric.matched is False
    merch = match_post(
        'Headless Horseman Ichabod Crane greeting card #Halloween #SleepyHollow #classic'
    )
    assert merch.matched is False
    school = match_post(
        'Ichabod Crane Central School district board members say they will give public '
        'financial updates, with Valatie residents wanting more answers.'
    )
    assert school.matched is True


def test_globalfoundries_wordcloud_not_malta_campus() -> None:
    cloud = match_post("Bluesky's Top 10 Trending Words: ukraine, globalfoundries, monaco, malta")
    assert cloud.matched is False
    campus = match_post('GlobalFoundries Malta campus hiring fair next week.')
    assert campus.matched is True
    ny = match_post('GlobalFoundries secures a federal award to expand manufacturing in Malta, NY.')
    assert ny.matched is True


def test_troy_kingston_person_not_city() -> None:
    person = match_post('Troy Kingston: Fighting for real New Yorkers with his viral videos')
    assert person.matched is False
    assert person.reason == 'hard_negative:troy_person_name'
    assert match_post('Downtown Troy hosts a First Friday art walk tonight.').matched is True


def test_frear_park_downtown_troy_crossings_colonie_recall() -> None:
    frear = match_post(
        'Two developers are seeking tax exemptions to build a 72-unit apartment complex '
        'off Oakwood Avenue near the entrance to Frear Park in Troy.'
    )
    assert frear.matched is True
    downtown = match_post(
        "One of downtown Troy's most prominent buildings will be in the hands of a "
        'lender following a foreclosure auction Friday.'
    )
    assert downtown.matched is True
    crossings = match_post(
        'Colonie will be welcoming the change of seasons with the return of their '
        'annual Harvest Fest at the Crossings of Colonie on September 26.'
    )
    assert crossings.matched is True
    officials = match_post(
        'Troy city officials confirmed that a teen was injured in an e-bike-involved '
        'crash on Thursday night near Fourth Avenue and Monroe Avenue.'
    )
    assert officials.matched is True
    # Comma before "New York Botanical Garden" must not look like "Bethlehem, NY".
    star_comma = match_post('grass lily, star of Bethlehem, New York Botanical Garden')
    assert star_comma.matched is False
    assert star_comma.reason == 'hard_negative:bethlehem_star_of'
    assert match_post('Town of Bethlehem Public Library book sale this weekend.').matched is True


def test_prospect_park_troy_buy_nothing_veterans_miracle_center_recall() -> None:
    prospect = match_post('Great day for disc golf in Prospect Park in Troy')
    assert prospect.matched is True
    assert match_post('Prospect Park is beautiful today').matched is False
    assert match_post('Great day for disc golf in Prospect Park in Brooklyn').matched is False

    buy = match_post(
        'I posted to the Albany Buy Nothing group and everything has been claimed '
        'within literal 5 minutes'
    )
    assert buy.matched is True
    assert match_post('posted to the Oakland Buy Nothing group today').matched is False

    miracle = match_post(
        'Join NYSDVS at the Veterans Miracle Center! Thurs 9 AM–3 PM '
        'at 10 Interstate Ave. Albany for FreshConnect checks.'
    )
    assert miracle.matched is True
    assert match_post('Meet at 10 Interstate Ave. Albany for the pantry').matched is True


def test_bethlehem_holy_land_carol_not_town() -> None:
    carol = match_post(
        "I'm trying to figure out why this morning's earworm is O Little Town Of Bethlehem"
    )
    assert carol.matched is False
    assert carol.reason == 'hard_negative:bethlehem_holy_land'
    palestine = match_post(
        "Park Slope farmers market selling olive oil and za'atar from Bethlehem, Palestine. "
        '#nyc #palestine'
    )
    assert palestine.matched is False
    assert palestine.reason == 'hard_negative:bethlehem_holy_land'
    assert match_post('Bethlehem Town Board voted on the budget at Town Hall.').matched is True


def test_newtonville_village_day_not_colonie() -> None:
    village = match_post(
        '[PHOTOS] Newtonville Village Day and the dedication of Setti D. Warren Plaza. '
        'Newton turned out Sunday. Mayor Marc Laredo and John Kerry were on hand beside '
        'the Austin Street development.'
    )
    assert village.matched is False
    assert village.reason == 'hard_negative:newtonville_ma'
    assert (
        match_post('New shops opening on Newtonville Avenue in Colonie near #AlbanyNY.').matched
        is True
    )


def test_cdta_algeria_not_capital_district_transit() -> None:
    algeria = match_post(
        'Le CDTA produit désormais des puces électroniques entièrement conçues en Algérie.'
    )
    assert algeria.matched is False
    assert algeria.reason == 'hard_negative:cdta_algeria'
    assert match_post('CDTA route 12 schedule changes Monday.').matched is True


def test_blue_collar_city_not_troy_nickname() -> None:
    browns = match_post(
        "Congratulations Cleveland Browns! I'll root for any blue collar city, "
        'especially an underdog.'
    )
    assert browns.matched is False
    hyphen = match_post('Mike Ditka turned the cozy garment into a symbol of a blue-collar city.')
    assert hyphen.matched is False
    assert match_post('Collar City Tweed Ride Sunday.').matched is True


def test_idiomatic_larkfest_not_albany_festival() -> None:
    britain = match_post(
        "The Sixties weren't quite the non-stop larkfest we've been led to believe."
    )
    assert britain.matched is False
    assert match_post('LarkFest street festival this weekend.').matched is True
    assert match_post('See you at #larkfest downtown!').matched is True


def test_capitalregionny_albanycounty_waterfordny_hashtags() -> None:
    capital = match_post('Cat rescue intake day this week. #capitalregionny #adoptme')
    assert capital.matched is True
    assert capital.reason == 'strong_positive'
    county = match_post('#Catskills cemetery photos from last weekend. #AlbanyCounty')
    assert county.matched is True
    waterford = match_post(
        'Aerials from Fright of the Locks at the Flight of the Locks. #WaterfordNY'
    )
    assert waterford.matched is True
    assert match_post('Bus trip for the show. #capitaldistrict #northcountry').matched is True


def test_rotterdam_denhaag_hashtags_not_ny() -> None:
    dutch = match_post('Eindelijk naar bed Een #Rotterdam #DenHaag #Curaçao #NewYork Big Apple dag')
    assert dutch.matched is False
    assert dutch.reason == 'hard_negative:malta_europe'
    assert match_post('Mabee Farm Autumn Glow Festival in Rotterdam Junction.').matched is True


def test_albany_democrats_hochul_and_war_room_recall() -> None:
    dems = match_post('HOCHUL to join Albany Democrats at Saturday campaign rally.')
    assert dems.matched is True
    assert dems.reason == 'strong_positive'
    tavern = match_post(
        "Mets legend resurrects iconic Albany tavern: 'A real save'. "
        'The War Room Tavern, a bar hot spot for lawmakers in the capital, reopens.'
    )
    assert tavern.matched is True


def test_sooke_firesmoke_capital_region_not_ny() -> None:
    sooke = match_post(
        'South Island friends should batten down — the wildfire north of Sooke grew overnight.',
        alt_text='firesmoke.ca predicting the smoke to drift over capital region tonight.',
    )
    assert sooke.matched is False
    assert sooke.reason == 'hard_negative:canadian_capital_region'
    local = match_post('Capital Region air quality advisory for #AlbanyNY this evening.')
    assert local.matched is True


def test_times_union_busting_not_local_paper() -> None:
    bingo = match_post(
        'This seems like a good format for the current times',
        alt_text='Union Busting BINGO YouTube video by Sam Maxis',
    )
    assert bingo.matched is False
    assert match_post('Times Union coverage of downtown #AlbanyNY redevelopment.').matched is True


def test_brunswick_boat_manufacturer_not_town_ny() -> None:
    boats = match_post(
        'Dubliner named chief executive of New York-listed boat manufacturer Brunswick'
    )
    assert boats.matched is False
    assert boats.reason == 'hard_negative:brunswick_corp'
    assert match_post('Town of Brunswick, NY board meeting tonight.').matched is True


def test_malta_independence_day_not_town_ny() -> None:
    indep = match_post(
        'Malta Independence Day\nNew York City Appreciation day\nArmenia Independence day'
    )
    assert indep.matched is False
    assert indep.reason == 'hard_negative:malta_europe'
    assert match_post('Concert tonight at the Malta Amphitheater, Malta, NY.').matched is True


def test_schuylerville_town_hall_and_central_warehouse_recall() -> None:
    hall = match_post(
        "What can Saratoga's landscape tell us about the Revolution? "
        'Thursday at 7 p.m. at Saratoga Town Hall in Schuylerville.'
    )
    assert hall.matched is True
    assert hall.reason == 'strong_positive'
    warehouse = match_post(
        "Asbestos remediation has been completed at Albany's Central Warehouse. "
        "Now the city's longstanding eyesore is entering its final stages of demolition."
    )
    assert warehouse.matched is True
    assert warehouse.reason == 'strong_positive'


def test_french_colonie_tech_praxis_not_town_ny() -> None:
    praxis = match_post(
        'La startup Praxis annonce vouloir installer sa colonie tech en Uruguay. '
        'Le retour des néocolons tech.',
        alt_text=(
            'Praxis, a New York-based crypto-backed digital nation, has signed a deal '
            'to build a physical city in Uruguay.'
        ),
    )
    assert praxis.matched is False
    assert match_post('Town of Colonie police responded on Central Avenue.').matched is True


def test_ancient_troy_turkey_not_city_of_troy_ny() -> None:
    ancient = match_post(
        'Troy: 2,800-year-old market discovered. The ancient city of Troy, located in '
        'northwestern Turkey, continues to hold surprises for researchers.'
    )
    assert not ancient.matched
    assert ancient.reason in {
        'hard_negative:troy_person_name',
        'hard_negative:troy_ancient',
        'ambiguous_no_context:troy',
    }
    assert match_post('City of Troy announces downtown paving for October.').matched


def test_schliemann_site_of_troy_not_city_of_troy_ny() -> None:
    schliemann = match_post(
        'He dug all the way through the city of Troy he was looking for, '
        'he faked some treasures and stole others...',
        alt_text=(
            'On this day in 1890 H. Schliemann died. During his digging at the '
            'site of Troy he obliterated countless architectural remains and '
            'artefacts.'
        ),
    )
    assert not schliemann.matched
    assert schliemann.reason == 'hard_negative:troy_ancient'
    assert match_post('City of Troy announces downtown paving for October.').matched


def test_fort_miller_knox_diary_keeps() -> None:
    fort = match_post(
        "No Christmas in Am officer Henry Knox's diary. Snow, distance, shelter "
        "— and a sleigh procured at William Duer's Fort Miller house. "
        'Walk the river road.'
    )
    assert fort.matched
    assert fort.reason == 'strong_positive'


def test_drupalcon_rotterdam_not_town_ny() -> None:
    conf = match_post(
        'With DrupalCon Rotterdam approaching, plan your week. '
        '#Drupal #DrupalConRotterdam\nPhoto credits: Drupal AI Summit NYC 2026'
    )
    assert conf.matched is False
    assert conf.reason == 'hard_negative:malta_europe'
    assert match_post('On Pangburn Rd Rotterdam New York').matched is True


def test_idiomatic_five_rivers_not_nature_center() -> None:
    idiom = match_post('I just want to give him this box so I can go home and pee five rivers.')
    assert idiom.matched is False
    nature = match_post('Hike the trails at Five Rivers Environmental Education Center in Delmar.')
    assert nature.matched is True


def test_freeman_farm_curly_apostrophe_and_albany_edu_recall() -> None:
    curly = match_post(
        'On Sept. 19, 1777, Burgoyne won Freeman’s Farm after seven hours of fighting. '
        'He did not open the road to Albany.'
    )
    assert curly.matched is True
    assert curly.reason == 'strong_positive'
    campus = match_post('Pathogen morphology research continues at www.albany.edu/cihs/faculty...')
    assert campus.matched is True
    assert campus.reason == 'strong_positive'


def test_albany_intl_airport_mvp_arena_downtowntroy_recall() -> None:
    airport = match_post('Delayed at Albany International Airport for two hours.')
    assert airport.matched is True
    assert airport.reason == 'strong_positive'

    mvp = match_post('See you at the MVP Arena.')
    assert mvp.matched is True
    assert mvp.reason == 'strong_positive'

    troy_bid = match_post('CHOWDERFEST? www.downtowntroyny.org/chowderfest okay well i got plans')
    assert troy_bid.matched is True
    assert troy_bid.reason == 'strong_positive'


def test_rotterdam_diesel_futures_and_dutch_landscape_not_ny() -> None:
    diesel = match_post(
        "How Trump's threat to ban diesel makes US exports more profitable. "
        'Diesel traders monitor the difference between New York futures and prices in Rotterdam.'
    )
    assert diesel.matched is False
    assert diesel.reason == 'hard_negative:malta_europe'

    west8 = match_post(
        'West 8, the award-winning Dutch landscape architecture and urban design firm '
        'with offices in Rotterdam and New York City, has unveiled the Houston Botanic Garden.'
    )
    assert west8.matched is False
    assert west8.reason == 'hard_negative:malta_europe'

    assert match_post('Town of Rotterdam NY hosts a community meeting tonight.').matched is True


def test_malta_un_netanyahu_walkout_not_malta_ny() -> None:
    un = match_post(
        'Malta not in UN chamber during walkout over Netanyahu speech. '
        'A language interpreter looks out from behind a glass wall inside the General Assembly '
        'Hall at U.N. headquarters in New York City, New York, U.S.'
    )
    assert un.matched is False
    assert un.reason == 'hard_negative:malta_europe'
    assert match_post('Town of Malta NY board meets about campus traffic.').matched is True


def test_ctv_vancouver_capital_region_not_ny() -> None:
    ctv = match_post(
        'As parallel elections loom, The Sign Pad says business is booming',
        alt_text=(
            'Two elections in one month is good for business when you own a sign shop. '
            'The streets around the capital region are beginning to look a little crowded '
            'with signs as a municipal election is to be held on Oct. 17.'
        ),
        author_handle='ctvnewsvancouver.bsky.social',
    )
    assert ctv.matched is False
    assert ctv.reason == 'hard_negative:canadian_capital_region'
    assert (
        match_post('Capital Region students visited Vancouver before returning home.').matched
        is True
    )


def test_albany_firebirds_nine_pin_erie_canal_cidery_recall() -> None:
    firebirds = match_post(
        'Months of hard work has led the Albany Firebirds to this weekend as the '
        'Birds will look to win their 2nd consecutive title.'
    )
    assert firebirds.matched is True
    assert firebirds.reason == 'strong_positive'

    nine_pin = match_post('Nine Pin Cider Works is hiring an experienced Head Cider Maker.')
    assert nine_pin.matched is True
    assert nine_pin.reason == 'strong_positive'
    assert match_post('Nine pin bowling league results from the weekend.').matched is False

    erie = match_post(
        'Ian Mackay is traveling 351 miles in his wheelchair along the Erie Canal '
        'from Albany to Buffalo to highlight accessibility.'
    )
    assert erie.matched is True
    assert erie.reason == 'strong_positive'

    cidery = match_post("How Trump's trade war with Canada is squeezing a farm cidery in Albany")
    assert cidery.matched is True
    assert cidery.reason == 'strong_positive'


def test_poland_warsaw_capital_region_is_hard_negative() -> None:
    warsaw = match_post(
        'Five Polish regions generated 56.4% of national GDP in 2024. The Warsaw '
        'Capital Region alone accounted for 18.6%, while GDP per capita there '
        'exceeded PLN 197,000 — more than twice the national average.'
    )
    assert warsaw.matched is False
    assert warsaw.reason in {
        'hard_negative',
        'hard_negative:poland_capital_region',
    }

    keep = match_post(
        'Capital Region exporters shipped goods through Poland before returning to #AlbanyNY.'
    )
    assert keep.matched is True


def test_bethlehem_brooklyn_church_not_town() -> None:
    church = match_post('Bethlehem Lutheran Church, 6917 4th Ave, Brooklyn, NY 11209')
    assert church.matched is False
    assert church.reason == 'hard_negative:bethlehem_other_city'

    keep = match_post('Town of Bethlehem board meets tonight about the library (#AlbanyNY).')
    assert keep.matched is True


def test_rotterdam_glasgow_scotland_bio_not_ny() -> None:
    bio = match_post(
        'Edward A. Wilson was born in Glasgow, Scotland. He moved with his family '
        'to Rotterdam, and then to Chicago. He settled in New York City and '
        'summered on Cape Cod.'
    )
    assert bio.matched is False
    assert bio.reason == 'hard_negative:malta_europe'

    keep = match_post('Town of Rotterdam thruway crash closed the westbound lanes.')
    assert keep.matched is True


def test_burnt_hills_italy_travel_poetry_not_town() -> None:
    poetry = match_post(
        '…burnt hills, sweet wine, olive cicada summons to cross ocean, drink sea '
        'air, climb medieval walls… #lucca #italy #poetry #travel'
    )
    assert poetry.matched is False
    assert poetry.reason == 'hard_negative:burnt_hills_descriptive'

    keep = match_post('Burnt Hills-Ballston Lake delayed opening (#AlbanyNY).')
    assert keep.matched is True


def test_pa_harrisburg_capital_district_job_not_ny() -> None:
    job = match_post(
        'Senior Branch Premier Banker Capital District - 140207-PA-Harrisburg Capitol Job'
    )
    assert job.matched is False
    assert job.reason == 'hard_negative:pennsylvania_capital_region'

    keep = match_post(
        'Capital District residents visited Harrisburg before returning to #AlbanyNY.'
    )
    assert keep.matched is True


def test_united_tenants_of_albany_recall() -> None:
    award = match_post(
        'I was honored last night to receive the Legislator of the Year award from '
        'the United Tenants of Albany.'
    )
    assert award.matched is True
    assert award.reason == 'strong_positive'


def test_dutch_burgemeester_rotterdam_nyc_summit_not_ny() -> None:
    dutch = match_post(
        'Carola Schouten ontmoet Mamdani op burgemeesterstop, maar slaat deel over '
        'wegens Veteranendag in Rotterdam. Burgemeester Carola Schouten heeft vorige '
        'week tijdens een burgemeesterstop in de VS kennisgemaakt met collega Zohran '
        'Mamdani van New York.'
    )
    assert dutch.matched is False
    assert dutch.reason == 'hard_negative:malta_europe'

    keep = match_post('Town of Rotterdam thruway crash closed the westbound lanes.')
    assert keep.matched is True


def test_fredericton_capital_region_not_ny() -> None:
    fredericton = match_post(
        'Jesse Campbell has 2 shows in Fredericton on October 24th. Family show '
        'matinee information from the Fredericton Capital Region.'
    )
    assert fredericton.matched is False
    assert fredericton.reason in {
        'hard_negative',
        'hard_negative:canadian_capital_region',
    }

    keep = match_post('Capital Region students visited Fredericton before returning to #AlbanyNY.')
    assert keep.matched is True


def test_burnt_hills_multi_state_usps_dump_not_town() -> None:
    usps = match_post(
        'BLUE BOX: 43 ROUND LAKE RD, BURNT HILLS NY 12027\n'
        'BLUE BOX: 2759 MEMORIAL HWY, DALLAS PA 18612\n'
        'PO LOBBY: 16015 CAIRNWAY DR, HOUSTON TX 77084'
    )
    assert usps.matched is False
    assert usps.reason == 'hard_negative:usps_multi_state'

    keep = match_post('Burnt Hills-Ballston Lake delayed opening (#AlbanyNY).')
    assert keep.matched is True


def test_usps_multi_state_duanesburg_slingerlands_not_local_only() -> None:
    duanesburg = match_post(
        'PO LOBBY: 16771 S MAIN ST, GALESVILLE WI 54630\n'
        'BLUE BOX: 2150 W 29TH AVE, DENVER CO 80211\n'
        'PO LOBBY: 7000 DUANESBURG RD, DUANESBURG NY 12056\n'
        'PO LOBBY: 609 MAPLE ST, FENTON IA 50539'
    )
    assert duanesburg.matched is False
    assert duanesburg.reason == 'hard_negative:usps_multi_state'

    slingerlands = match_post(
        'BLUE BOX: 707 8TH ST, COLFAX LA 71417\n'
        'PO LOBBY: 1214 3RD ST, MOUNDSVILLE WV 26041\n'
        'BLUE BOX: 1011 MAITLAND CENTER COMMONS BLVD, MAITLAND FL 32751\n'
        'PO LOBBY: 1399 NEW SCOTLAND RD, SLINGERLANDS NY 12159'
    )
    assert slingerlands.matched is False
    assert slingerlands.reason == 'hard_negative:usps_multi_state'

    keep = match_post('Duanesburg Central delayed opening (#AlbanyNY).')
    assert keep.matched is True


def test_troy_nyc_animal_care_pet_not_city() -> None:
    pet = match_post(
        'URGENT LIST. This sweet boy is located at the NYC Animal Care Center '
        'NYC QUEENS LOCATION. accnyc.org',
        alt_text='Troy 204602 back again and in need! YouTube video by Rachel Bennett',
    )
    assert pet.matched is False
    assert pet.reason == 'hard_negative:troy_nyc_animal'

    keep = match_post('Thank you Troy Record for the coverage of tonight’s council meeting.')
    assert keep.matched is True
    assert keep.reason == 'strong_positive'


def test_saratoga_springs_library_rankings_thirty_year_farm_recall() -> None:
    library = match_post(
        'Trevor Oakley, librarian at the Saratoga Springs Public Library, has '
        'been snapping shots of horror authors for years.'
    )
    assert library.matched is True
    assert library.reason == 'strong_positive'

    ranked = match_post(
        'Saratoga Springs ranked No. 5 among America’s best small cities for '
        '2026, recognized for quality of life, amenities, culture, safety, '
        'and walkability.'
    )
    assert ranked.matched is True
    assert ranked.reason == 'strong_positive'

    farm = match_post('Weanlings at Thirty Year Farm in Saratoga, fall 2025.')
    assert farm.matched is True
    assert farm.reason == 'strong_positive'


def test_albany_funny_bone_food_scene_cook_park_recall() -> None:
    funny = match_post(
        'The Albany Funny Bone will be hosting multiple stand-up performances '
        'by “Jersey Shore” star Vinny Guadagnino on January 22 and 23.'
    )
    assert funny.matched is True
    assert funny.reason == 'strong_positive'

    food = match_post(
        'So, I think the Albany food scene punches below its weight for a '
        'city of its size, but these are the reasons why.'
    )
    assert food.matched is True
    assert food.reason == 'strong_positive'

    cook = match_post(
        'Were you Seen at the Walk for Wildwood on Sept. 26, 2026, at Cook Park in Colonie?'
    )
    assert cook.matched is True
    assert cook.reason == 'colonie_local'

    stacks = match_post('Pumpkin lattes at Stacks Espresso Bar this fall.')
    assert stacks.matched is True
    assert stacks.reason == 'strong_positive'


def test_winter_park_playhouse_not_albany_park_playhouse() -> None:
    orlando = match_post(
        'After a decade, “Rat Pack Lounge” is back with an almost all-new production '
        'at Winter Park Playhouse. I checked it out.',
        alt_text='At Winter Park Playhouse, good-time ‘Rat Pack’ is back | Review',
    )
    assert orlando.matched is False

    keep = match_post('Park Playhouse is back in Washington Park with free seats.')
    assert keep.matched is True
    assert keep.reason == 'strong_positive'


def test_dutch_rotterdam_zuid_fashion_week_not_town() -> None:
    dutch = match_post(
        'In Rotterdam-Zuid houden ze hun eigen fashion week: geen champagne maar halve liters bier',
        alt_text=(
            'In Rotterdam-Zuid houden ze hun eigen fashion week: geen champagne maar '
            'halve liters bier Na Parijs, Londen en New York heeft nu ook Rotterdam-Zuid '
            'een eigen Fashion Week. Die moet een brug slaan tussen de inwoners van het '
            'snel veranderde stadsdeel.'
        ),
    )
    assert dutch.matched is False
    assert dutch.reason == 'hard_negative:malta_europe'

    keep = match_post('Town of Rotterdam Thruway exit closed overnight (#AlbanyNY).')
    assert keep.matched is True


def test_bethlehem_md_usps_dump_not_town() -> None:
    usps = match_post(
        'PO LOBBY: 22015 DOVER BRIDGE RD, BETHLEHEM MD 21609\n'
        'BLUE BOX: 420 KENYON RD, FORT DODGE IA 50501\n'
        'PO LOBBY: 817 E DALE ST, NEW IBERIA LA 70560\n'
        'BLUE BOX: 1900 LEXINGTON AVE, NEW YORK NY 10035'
    )
    assert usps.matched is False
    assert usps.reason == 'hard_negative:bethlehem_pa'

    keep = match_post('Bethlehem Town Board meets Thursday at Town Hall.')
    assert keep.matched is True


def test_rotterdam_elks_mohawk_hudson_recall() -> None:
    elks = match_post(
        'Stopped by today’s LORE Harvest Dinner at the Rotterdam Elks Lodge to '
        'support their Scholarship Fund!'
    )
    assert elks.matched is True
    assert elks.reason == 'strong_positive'

    humane = match_post(
        'The Mohawk Hudson Humane Society has temporarily paused all on-site cat '
        'adoptions following suspected cases of feline panleukopenia.'
    )
    assert humane.matched is True
    assert humane.reason == 'strong_positive'


def test_viaport_northern_rivers_parting_glass_preservation_hall_recall() -> None:
    viaport = match_post(
        'Meeting with the Viaport Mall in Rotterdam — discussing some space that may '
        'be needed for the Concerned for the Hungry, Thanksgiving food drive this year'
    )
    assert viaport.matched is True
    assert viaport.reason == 'strong_positive'

    living = match_post(
        'Kicked off National Disability Employment Awareness Month with Living '
        'Resources and Northern Rivers in Albany.'
    )
    assert living.matched is True
    assert living.reason == 'strong_positive'
    assert (
        match_post(
            'Flooding across the Northern Rivers has cut the Pacific Highway near Lismore.'
        ).matched
        is False
    )
    assert (
        match_post('Northern Rivers Family Services is hiring peer advocates this fall.').matched
        is True
    )

    parting = match_post(
        'Fast Tony Productions has announced a new annual holiday concert at '
        'The Parting Glass in Saratoga Springs.'
    )
    assert parting.matched is True
    assert parting.reason == 'strong_positive'

    hall = match_post(
        'Looking forward to sharing my new book at The Preservation Hall in '
        'Saratoga Springs tonight at 7.'
    )
    assert hall.matched is True
    assert hall.reason == 'strong_positive'


def test_egg_brussels_and_egg_festival_not_albany_venue() -> None:
    brussels = match_post(
        "On 18 November 2026, the fourth xTEF event brings Europe's four "
        'sectorial AI Testing and Experimentation Facilities under one roof '
        'at The EGG in Brussels.'
    )
    assert brussels.matched is False

    festival = match_post(
        'Had lots of fun together with the cuet bnuy — we took part at the '
        'egg festival and the bnuy did win!'
    )
    assert festival.matched is False

    egg_farm = match_post(
        'PETA: Yet, at the egg farm where he worked he was fired after '
        'reuniting a baby opossum with its mom.'
    )
    assert egg_farm.matched is False

    keep = match_post('Join us tonight at The Egg for jazz.')
    assert keep.matched is True
    assert keep.reason == 'event_local_venue:at the egg'


def test_ct_capital_region_crcog_not_ny() -> None:
    crcog = match_post(
        'Willington selectmen signed a multi-town animal-control agreement with '
        'Stafford, Tolland, and the Capital Region Council of Governments. '
        '#WillingtonCapitolPlanningRegion #CT',
        author_handle='citizenptnewsct.bsky.social',
    )
    assert crcog.matched is False
    assert crcog.reason == 'hard_negative:ct_capital_region'

    keep = match_post(
        'Capital Region Council of Governments staff visited #AlbanyNY for a CDRPC workshop.'
    )
    assert keep.matched is True


def test_helderberg_strand_before_not_escarpment() -> None:
    cape = match_post(
        'Planned Water Maintenance in Strand. Strandfoam Group (Pty) Ltd to N2, '
        'Lwandle Helderberg Industrial & surrounding streets.',
        author_handle='coct-service-alerts.mastodon.africa.ap.brid.gy',
    )
    assert cape.matched is False

    keep = match_post('Hike the Helderberg Escarpment this weekend near #AlbanyNY.')
    assert keep.matched is True


def test_sacramento_capital_region_long_window_not_ny() -> None:
    pad = ' arts recovery funding notes. ' * 12
    sac = match_post(
        "Sacramento's arts scene is on the rise!"
        + pad
        + 'Staff said grants support artists and organizations in the capital region. '
        '#SacramentoSacramentoCounty #CA',
        author_handle='citizenptnewsca.bsky.social',
    )
    assert sac.matched is False
    assert sac.reason == 'hard_negative:california_capital_region'


def test_freeman_farm_rd_sc_not_battlefield() -> None:
    street = match_post(
        'Tesla Supercharger in Duncan, SC - Freeman Farm Rd, USA is being planned (325 kW).'
    )
    assert street.matched is False

    battlefield = match_post(
        'On Sept. 19, 1777, Burgoyne won Freeman’s Farm after seven hours of fighting.'
    )
    assert battlefield.matched is True
    assert battlefield.reason == 'strong_positive'


def test_saratoga_springs_roosevelt_baths_and_van_rensselaer_square_recall() -> None:
    spa = match_post(
        'Planning a Saratoga Springs spa weekend. This guide explains why the '
        'naturally effervescent mineral baths at Roosevelt Baths & Spa should be your anchor.'
    )
    assert spa.matched is True
    assert spa.reason == 'strong_positive'

    plaza = match_post('Party & Event Host - Rensselaer-102 Van Rensselaer Square, Ste B')
    assert plaza.matched is True
    assert plaza.reason == 'strong_positive'


def test_stena_scotia_rotterdam_not_village_of_scotia() -> None:
    stena = match_post(
        'Stena Line zet twee eigen schepen in op vrachtverbinding '
        'Rotterdam-Harwich. De Stena Hibernia en Stena Scotia vervangen de '
        'momenteel gecharterde Mistral.'
    )
    assert stena.matched is False
    assert stena.reason == 'hard_negative:scotia_montreal'

    keep = match_post('Town board meets in Scotia, NY tonight.')
    assert keep.matched is True


def test_keeneland_jerkens_personal_ensign_not_saratoga_meet() -> None:
    jerkens = match_post(
        "Breeders' Cup Sprint hopefuls missed English workout at Keeneland. "
        'He progressed with a 3-length victory in the Grade 1 H. Allen '
        'Jerkens Memorial.'
    )
    assert jerkens.matched is False
    assert jerkens.reason == 'hard_negative:saratoga_stakes_away'

    ensign = match_post(
        'Fully Subscribed heads the Oct. 4 Spinster at Keeneland after wins '
        'in the Shuvee and Personal Ensign.'
    )
    assert ensign.matched is False
    assert ensign.reason == 'hard_negative:saratoga_stakes_away'

    keep_jerkens = match_post(
        'Mike Welsch previews the Grade 1, $500,000 H. Allen Jerkens Memorial.'
    )
    assert keep_jerkens.matched is True

    # Cap Region press credit still keeps Keeneland form copy.
    special = match_post(
        'Saratoga maiden winner Forever Carina is entered in the Grade I '
        'Alcibiades Stakes at Keeneland today. Shot for The Saratoga Special'
    )
    assert special.matched is True


def test_juniors_colonie_hospitality_recall() -> None:
    juniors = match_post(
        'The hospitality group is taking over a location in Colonie.',
        alt_text="BMT Hospitality to open another Junior's",
    )
    assert juniors.matched is True
    assert juniors.reason == 'colonie_local'

    bare = match_post('The hospitality group is taking over a location in Colonie.')
    assert bare.matched is False
    assert bare.reason == 'bare_colonie'


def test_care_bears_cup_not_bears_cup_bakehouse() -> None:
    care = match_post('Creamy asparagus soup in a Care Bears cup and homemade buttermilk bread.')
    assert care.matched is False
    assert (
        match_post("Noah's Italian and Bear's Cup Bakehouse opened within a week.").matched is True
    )


def test_troy_michigan_city_council_oakland_not_troy_ny() -> None:
    mi = match_post(
        'The Troy City Council has just approved a bold new firefighter incentive plan '
        'that prioritizes annual benefits over lump-sum payouts!\n\n'
        '#TroyCityOaklandCounty #MI #CitizenPortal #TroyCityCouncil'
    )
    assert mi.matched is False
    assert mi.reason == 'hard_negative:troy_michigan'
    assert match_post('Troy City Council meets Tuesday at City Hall in Troy, NY.').matched is True


def test_troy_sowell_greece_ny_not_troy_ny() -> None:
    greece = match_post(
        'Man arrested in deadly shooting at Greece apartment complex\n\n'
        'Greece, N.Y. — A man has been arrested after he shot and killed another man '
        'at an apartment complex early Friday, according to the Greece Police Department. '
        'Police said Troy Sowell, 36, fatally shot …'
    )
    assert greece.matched is False
    assert greece.reason == 'hard_negative:troy_person_name'
    assert match_post('Dinner in Troy, NY tonight.').matched is True


def test_quebec_national_capital_region_hyphen_not_ny() -> None:
    hyphen = match_post(
        "The PQ wasn't able to beat any of the QS seats (the Liberals grabbed two) "
        "and they didn't win a single seat in the National-Capital region, which "
        'will make governing pretty weird.'
    )
    assert hyphen.matched is False

    quebec = match_post(
        "It looks like we'll end up with the Quebec Liberals in control of Montreal "
        'and the Conservatives dominant in the capital region. The PQ will have fun '
        'navigating the politics of that.'
    )
    assert quebec.matched is False
    assert quebec.reason == 'hard_negative:canadian_capital_region'

    assert (
        match_post(
            'Capital Region students visited Ottawa after studying Canada, '
            'then returned to #AlbanyNY.'
        ).matched
        is True
    )


def test_peru_lima_capital_region_not_ny() -> None:
    lima = match_post(
        '',
        alt_text=(
            'Lima Municipal Elections: Right-Wing Bloc Gains Administrative Control '
            'in Key Districts Municipal elections in Lima, Peru, scheduled for 2026, '
            'are unfolding amid a shift in the electoral landscape where right-wing '
            'and centrist forces hold a sustained advantage in key districts of the '
            'capital region.'
        ),
    )
    assert lima.matched is False
    assert lima.reason in {'hard_negative', 'hard_negative:peru_capital_region'}
    assert (
        match_post(
            'Capital Region students visited Lima after studying Peru, then returned to #AlbanyNY.'
        ).matched
        is True
    )


def test_cheknews_capital_region_not_ny() -> None:
    chek = match_post(
        'Commuters across the capital region are once again facing longer waits, '
        'packed buses, and sudden cancellations as labour talks stall.',
        author_handle='cheknews.ca',
    )
    assert chek.matched is False
    assert chek.reason == 'hard_negative:canadian_capital_region'


def test_in_saratoga_springs_and_albany_community_recall() -> None:
    assert (
        match_post(
            'In Saratoga Springs with my wife while she attends some... law conference?'
        ).matched
        is True
    )
    # Utah crash copy uses "in Saratoga Springs crash" — must not keep.
    utah = match_post(
        'Via KSL 5 News: Semi-tractor driver charged in Saratoga Springs crash '
        'that killed 13-year-old boy #Utah'
    )
    assert utah.matched is False
    assert (
        match_post(
            'Albany community recalls moments after shooting kills 15-year-old on Hudson Ave'
        ).matched
        is True
    )


def test_dutch_de_kooning_rijksmuseum_rotterdam_not_town() -> None:
    dutch = match_post(
        'Willem de Kooning verovert plek in Eregalerij Rijksmuseum: woest geschilderde '
        'vrouwen tegenover Rembrandts Joodse bruidje\n\n'
        'Precies honderd jaar nadat Willem de Kooning vanuit Rotterdam als verstekeling '
        'aan boord van een vrachtschip naar New York reisde om een carrière als '
        'reclametekenaar na te jagen.',
        alt_text=(
            'Willem de Kooning tussen Oude Meesters in het Rijksmuseum: ontdek op '
            'telegraaf.nl meer over zijn unieke teken- en schildertechnieken.'
        ),
        author_handle='news-flows-nl.bsky.social',
    )
    assert dutch.matched is False
    assert dutch.reason == 'hard_negative:malta_europe'

    keep = match_post(
        'ROTTERDAM, N.Y. – Senator Fahy announced capital funds for Rotterdam-Carman '
        'Little League turf and batting cages.'
    )
    assert keep.matched is True


def test_newtonville_books_newton_ma_not_colonie() -> None:
    books = match_post(
        'OCTOBER 7- NEWTON, MA\n'
        'Join Marianne Leone in discussion with Elizabeth Searle at Newtonville Books\n'
        '7PM\nNewtonville Books\n10 Langley Rd\nNewton, MA'
    )
    assert books.matched is False
    assert books.reason == 'hard_negative:newtonville_ma'

    assert match_post('Road work on Newtonville Avenue in Colonie near #AlbanyNY.').matched is True


def test_saratoga_springs_rte50_skidmore_stewarts_pip_recall() -> None:
    rte = match_post('Party and Event Host - Saratoga Springs-3037 Rte 50 Job')
    assert rte.matched is True
    assert rte.reason == 'strong_positive'

    skidmore = match_post(
        'Ensemble Connect Residency Program to Return to Skidmore College. '
        'Skidmore College will host Ensemble Connect musicians from Carnegie Hall.'
    )
    assert skidmore.matched is True
    assert skidmore.reason == 'strong_positive'

    # Architecture firm must not match via bare Skidmore.
    som = match_post('Designed by Skidmore, Owings & Merrill in a Chicago style Beaux-Arts tower.')
    assert som.matched is False

    stewarts = match_post(
        "Stewart's Shops recalls some ice cream over possible metal contamination"
    )
    assert stewarts.matched is True
    assert stewarts.reason == 'strong_positive'

    pip = match_post(
        'PIP Global Safety and W. L. Gore Team Up to Boost Worker Protection #USA #Latham'
    )
    assert pip.matched is True
    assert pip.reason == 'strong_positive'


def test_troy_reeder_jets_not_troy_ny() -> None:
    reeder = match_post(
        'Scouting New York Jets linebacker Troy Reeder\n\n'
        'The Jets recently acquired former Rams linebacker Troy Reeder, who has been '
        'active several times due to linebacker injuries.'
    )
    assert reeder.matched is False
    assert reeder.reason == 'hard_negative:troy_person_name'

    hashtag = match_post(
        'Scouting New York Jets linebacker Troy Reeder '
        '#NewYorkJets #TroyReeder #NFL #Football #Linebacker'
    )
    assert hashtag.matched is False
    assert hashtag.reason == 'hard_negative:troy_person_name'

    keep = match_post(
        'Register Democrats in the Empire State! Join us for an upcoming drive in Troy on Oct. 11.',
        alt_text='Sign up to register Dems in NY!',
    )
    assert keep.matched is True


def test_dutch_luxor_theater_rotterdam_not_town() -> None:
    cats = match_post(
        'In het Winter Garden-theater in New York ging op 7 oktober 1982 de musical '
        'Cats in première. Ook vanaf 7 oktober, maar dan in 2006, was de musical te '
        'zien in het @LuxorTheater in Rotterdam. Elaine Paige’s versie van ‘Memory’, '
        'komt uit de Britse versie.'
    )
    assert cats.matched is False
    assert cats.reason == 'hard_negative:malta_europe'

    keep = match_post(
        'A vehicle and a train were involved in an accident in Rotterdam on Wednesday '
        'night near #AlbanyNY.'
    )
    assert keep.matched is True


def test_newtonville_ma_dash_job_not_colonie() -> None:
    job = match_post('Store Associate - MA - Newtonville Job educativ.net/jobs/job/66550...')
    assert job.matched is False
    assert job.reason == 'hard_negative:newtonville_ma'

    assert match_post('Road work on Newtonville Avenue in Colonie near #AlbanyNY.').matched is True


def test_pacific_surfliner_via_rail_not_amtrak_alb() -> None:
    surfliner = match_post(
        'AMTRAK Pacific Surfliner (782) GTA->SAN Alert: Train 782 is late.',
        alt_text=(
            'Mechanical Assessment: Train 291 is currently experiencing a delay at '
            'Albany-Rensselaer (ALB) station due to a mechanical assessment.'
        ),
    )
    assert surfliner.matched is False
    assert surfliner.reason == 'hard_negative'

    via = match_post(
        'VIA_RAIL Corridor (54) TRTO->OTTW Alert: delay due to rail traffic.',
        alt_text=('Mechanical Assessment: Train 291 delay at Albany-Rensselaer (ALB) station.'),
    )
    assert via.matched is False
    assert via.reason == 'hard_negative'

    ethan = match_post(
        'AMTRAK Ethan Allen Express (291) NYP->BTN Alert: delay at '
        'Albany-Rensselaer (ALB) station due to a mechanical assessment.'
    )
    assert ethan.matched is True


def test_nyt_bestseller_saratoga_store_and_civic_recall() -> None:
    store = match_post(
        'New York Times bestselling author Andrea Bartz stopped by our '
        'Saratoga Springs store to sign copies of her latest mystery novel.'
    )
    assert store.matched is True
    assert store.reason == 'strong_positive'

    parade = match_post('Photos: Saratoga Springs Flag Day Parade')
    assert parade.matched is True

    freezes = match_post('Saratoga Springs freezes new employee hires for the year')
    assert freezes.matched is True

    rise = match_post(
        'Today, I was thrilled to be in Saratoga Springs to celebrate the opening of '
        'RISE’s new Homebase Clubhouse.'
    )
    assert rise.matched is True

    grounds = match_post(
        'Our Coffee with Comrades event will be in Saratoga Springs this Sunday at '
        'Uncommon Grounds 11-1!'
    )
    assert grounds.matched is True

    utah = match_post('Saratoga Springs Utah library event this weekend.')
    assert utah.matched is False


def test_troyny_hashtag_and_spac_lodging_recall() -> None:
    troy = match_post('Get the Flock out of #TroyNY!')
    assert troy.matched is True
    assert troy.reason == 'strong_positive'

    spac = match_post(
        'Staying near SPAC makes concert nights even better. Find hotels, inns, and '
        'nearby places to stay so you can spend less time driving.'
    )
    assert spac.matched is True
    assert spac.reason == 'strong_positive'


def test_oktoberfest_capital_region_not_germany_conflict() -> None:
    local = match_post(
        'Oktoberfest originated in Munich, Germany as a way to celebrate German culture, '
        'food and beer. Here’s where you can find Oktoberfest events in the Capital Region.'
    )
    assert local.matched is True
    assert local.reason == 'strong_positive'

    de = match_post(
        'Economic growth in Germany and the capital region remains uneven this quarter.'
    )
    assert de.matched is False
    assert de.reason == 'hard_negative:germany_capital_region'


def test_richmond_capital_region_airport_commission_not_ny() -> None:
    sandston = match_post(
        'The Capital Region Airport Commission is seeking to rezone the 1.7-acre site at '
        'the southeastern corner of Lewis and Huntsman roads in Sandston to allow the '
        'YMCA to operate the facility.'
    )
    assert sandston.matched is False
    assert sandston.reason == 'hard_negative:virginia_capital_region'

    keep = match_post(
        'Two cases of measles have been reported in the Capital Region for the first time.'
    )
    assert keep.matched is True


def test_klan_lansing_capital_region_not_kalb() -> None:
    klan = match_post(
        "Dick's Sporting Goods's Gulfstream G280 just touched down at KLAN "
        '(Capital Region) — 47m from Pittsburgh.',
        alt_text="Dick's Sporting Goods · KPIT → KLAN · 47m.",
    )
    assert klan.matched is False
    assert klan.reason == 'hard_negative:michigan_capital_region'

    arrow = match_post(
        "Dick's Sporting Goods's Gulfstream G280 closed out a 41m Capital Region→Pittsburgh run.",
        alt_text="Dick's Sporting Goods · KLAN → KPIT · 41m.",
    )
    assert arrow.matched is False
    assert arrow.reason == 'hard_negative:michigan_capital_region'

    kalb = match_post(
        "General Electric's HondaJet HA-420 just touched down at KALB (Albany) — "
        '1h 30m from Cincinnati Northern Kentucky.'
    )
    assert kalb.matched is True
    assert kalb.reason == 'strong_positive'

    # "Klan" is not Lansing ICAO KLAN; a Capital Region post should stay.
    kkk = match_post(
        'Protesters in the Capital Region condemned the Klan after flyers appeared downtown.'
    )
    assert kkk.matched is True
    assert kkk.reason == 'strong_positive'

    # KALB-TV (Alexandria, LA) is not Albany International.
    kalb_tv = match_post(
        'KALB News at 6: Alexandria city council approved the budget tonight in Louisiana.'
    )
    assert kalb_tv.matched is False


def test_delveinsight_albany_dateline_not_local() -> None:
    delve = match_post(
        'Giant Cell Arteritis market size was valued approximately $960 million USD in 2023.',
        alt_text=(
            '(Albany, New York) – October 07, 2026 – DelveInsight’s Giant Cell Arteritis '
            'Market Insights, Epidemiology, and Market Forecast-2034'
        ),
    )
    assert delve.matched is False
    assert delve.reason == 'hard_negative:delveinsight_albany'

    keep = match_post(
        'Albany Medical Center researchers presented new findings on giant cell arteritis '
        'at a conference downtown near #AlbanyNY.'
    )
    assert keep.matched is True


def test_saint_rose_kalb_saratoga_rensselaer_recall() -> None:
    saint = match_post(
        'The county-backed organization overseeing redevelopment of the former College of '
        'Saint Rose campus in Albany selected a developer for a key corner of the site.'
    )
    assert saint.matched is True
    assert saint.reason == 'strong_positive'

    airport = match_post(
        'Headed ALBANY INTERNATIONAL → BALTIMORE/WASHINGTON on a private jet this week?'
    )
    assert airport.matched is True

    idle = match_post(
        'Eric Idle was in Saratoga Springs last week, sharing stories from his new memoir.'
    )
    assert idle.matched is True

    chip = match_post('A Black chef named George Crum created the potato chip in Saratoga Springs.')
    assert chip.matched is True

    homes = match_post('Residents planted signs saying Save our historic Saratoga Springs homes.')
    assert homes.matched is True

    bridge = match_post('Come join us on the bridge over I-90 in Rensselaer — Oct 10, 12-1:30!')
    assert bridge.matched is True


def test_victoria_ca_capital_region_and_utah_saratoga_and_exam_proctors() -> None:
    """2026-10-10 audit: Victoria BC / Utah Saratoga / exam-proctor FPs; Spa City FNs."""
    victoria = match_post(
        'Make your voice heard – and help Victoria lead voter turnout in the Capital Region.\n'
        'victoria.ca/election',
        author_handle='victoria.ca',
    )
    assert victoria.matched is False
    assert victoria.reason == 'hard_negative:canadian_capital_region'

    utah = match_post(
        'Saratoga Springs City Council approved a rezone near Redwood Road.\n\n#UT #CitizenPortal',
        alt_text=(
            'Council approves Spring Heights 2 near 2300 North Redwood Road. '
            'The Saratoga Springs City Council unanimously approved the plan.'
        ),
        author_handle='citizenptnewsut.bsky.social',
    )
    assert utah.matched is False
    assert utah.reason == 'hard_negative:saratoga_springs_utah'

    exam = match_post(
        'Some will take an exam while others will act as teachers and proctors at the '
        'album-release party in New York.'
    )
    assert exam.matched is False

    assert (
        match_post(
            'A Saratoga Springs healthcare staffing firm that generated $110 million has shut down.'
        ).matched
        is True
    )
    assert match_post('Five new restaurants opened in the Spa City this month.').matched is True
    assert match_post("Albany Academy girls' golf regains Section 2 championship.").matched is True
    assert (
        match_post(
            'Saratoga Springs City Council approved the downtown parking plan this week.'
        ).matched
        is True
    )
    assert match_post('Comedy night at Proctors this Saturday — tickets on sale.').matched is True


def test_parting_glass_song_greater_albany_or_and_saratoga_civic_wires() -> None:
    """2026-10-11 audit: Parting Glass / Greater Albany OR FPs; Saratoga Springs FNs."""
    assert match_post("Oh, 'The Parting Glass' was dirty pool, Ted Lasso.").matched is False
    assert (
        match_post(
            "I'm fresh off of The Parting Glass so this one's for the WoL's who started in Ul'dah."
        ).matched
        is False
    )
    assert match_post('Watch The Parting Glass on Amazon prime.').matched is False
    ontario = match_post(
        'The end of an era. The Dam Pub in Meaford, Ontario closes.',
        alt_text='The parting glass Last night I visited Meaford.',
    )
    assert ontario.matched is False
    assert (
        match_post(
            'Holiday concert at The Parting Glass in Saratoga Springs this December.'
        ).matched
        is True
    )

    oregon = match_post(
        'ICE arrests parent of Greater Albany School District student (OR)\n\n'
        'The school district postponed two high school soccer games Thursday night.',
        alt_text='ICE arrest multiple people in Albany this week, nonprofit says',
    )
    assert oregon.matched is False
    assert oregon.reason == 'hard_negative'
    assert (
        match_post(
            'Greater Albany trail network expansions were discussed at City Hall (#AlbanyNY).'
        ).matched
        is True
    )

    crime = match_post(
        'www.news10.com/news/crime/m...',
        alt_text=(
            "Man accused of slashing coworker's throat in Saratoga Springs "
            'A Mexican man was arrested on Friday after he allegedly attacked his '
            'coworker as she was driving in Saratoga Springs, according to police.'
        ),
    )
    assert crime.matched is True
    assert crime.reason == 'strong_positive'

    finance = match_post(
        '#trumprecession\nwww.yahoo.com/news/politic...',
        alt_text=(
            "Saratoga Springs finance leader's 2027 plan seeks layoffs, "
            "18% property tax hike The city's finance commissioner says a tax "
            'increase is needed.'
        ),
    )
    assert finance.matched is True
    assert finance.reason == 'strong_positive'

    # Utah Saratoga Springs civic cards must still drop.
    utah = match_post(
        'Saratoga Springs City Council approved a rezone near Redwood Road.\n\n#UT',
        author_handle='citizenptnewsut.bsky.social',
    )
    assert utah.matched is False
    assert utah.reason == 'hard_negative:saratoga_springs_utah'


def test_cdta_spanish_recipe_not_capital_district_transit() -> None:
    recipe = match_post(
        'Ensalada de un otoño suave.\n#govegan #coruñavegana',
        alt_text=(
            'ENSALADA DE SETAS Ingredientes: 100g de rúcula y canónigos mezclados '
            '8 tomates cherry 1/2 pimiento rojo 4 cdta de aceite de oliva.'
        ),
    )
    assert recipe.matched is False
    assert recipe.reason == 'hard_negative:cdta_spanish_recipe'
    assert match_post('CDTA route 12 schedule changes Monday.').matched is True
    assert match_post('#10 CDTA bus into Stuyvesant Plaza').matched is True


def test_canadian_capital_region_flag_emoji() -> None:
    flag = match_post('Fall in the capital region is stunning. 🇨🇦')
    assert flag.matched is False
    assert flag.reason == 'hard_negative:canadian_capital_region'
    keep = match_post(
        'Capital Region exporters shipped goods to Canada through the Port of Albany (#AlbanyNY).'
    )
    assert keep.matched is True


def test_spa_city_hot_springs_arkansas_not_saratoga() -> None:
    arkansas = match_post(
        'The Annual Hot Springs Documentary Film Festival is underway in '
        "Arkansas's Spa City, October 9-17, 2026. #documentaries #filmfest"
    )
    assert arkansas.matched is False
    assert arkansas.reason == 'hard_negative:spa_city_hot_springs'
    assert match_post('Weekend in Spa City — mineral baths and racing.').matched is True
    assert match_post('Spa City weekend near Saratoga Springs.').matched is True


def test_troy_hills_nj_not_city_of_troy() -> None:
    hills = match_post(
        'Summer 2026 Internships\n'
        'Data Science Intern @ GAF\n'
        'Parsippany-Troy Hills, NJ\n'
        'Technology Intern\n'
        'San Diego, CA\n'
        '#Internships'
    )
    # NYC on a prior line must not unlock Cap Region Troy.
    nyc_glue = match_post('Summer 2026 Internships\nNYC\nParsippany-Troy Hills, NJ\nSan Diego, CA')
    assert hills.matched is False
    assert hills.reason == 'hard_negative:troy_hills_nj'
    assert nyc_glue.matched is False
    assert nyc_glue.reason == 'hard_negative:troy_hills_nj'
    assert match_post('Concert at Troy Music Hall tonight.').matched is True


def test_albany_street_cazenovia_cny_not_city_of_albany() -> None:
    cazenovia = match_post(
        "If you're in the CNY area, I'm at the Cazenovia Public Library next week!\n"
        '#cazenoviany #cnywriters',
        alt_text=(
            'Cazenovia Public Library. 100 Albany Street Cazenovia, NY '
            'Thursday October 22nd, 6:00-7:30 PM.'
        ),
    )
    assert cazenovia.matched is False
    assert cazenovia.reason == 'hard_negative:albany_street_cny'
    groton = match_post(
        '#Voting is your superpower.\n'
        'In #NY19, our candidate for Congress is #JoshRiley.\n'
        '#VoteEarly on Brown Road near the airport or on N. Albany St. (Veterans Center).'
    )
    assert groton.matched is False
    assert groton.reason == 'hard_negative:albany_street_cny'
    assert (
        match_post('Road work on Albany Street near Lark Street downtown (#AlbanyNY).').matched
        is True
    )


def test_ny_district_hashtag_unlocks_saratoga_springs() -> None:
    """#NY21 / #NY20 must unlock ambiguous Saratoga Springs (hyphenated NY-21 already did)."""
    district = match_post(
        'This argumentative idiot (see his attacks on people walking down Broadway in '
        'Saratoga Springs) is not qualified to represent #NY21.'
    )
    assert district.matched is True
    assert district.reason == 'ambiguous_with_context:saratoga springs'
    assert match_post('Town board meets in Saratoga Springs #NY20').matched is True
    # Bare Saratoga Springs without NY context still drops.
    bare = match_post('Beautiful afternoon walking Broadway in Saratoga Springs.')
    assert bare.matched is False
    assert bare.reason == 'ambiguous_no_context:saratoga springs'


def test_chicago_south_albany_avenue_not_south_albany_airport() -> None:
    chicago = match_post(
        'The City is selling 16 vacant lots near the Kedzie Pink Line station.',
        alt_text=(
            'Map of blocks around the Kedzie Pink Line in Chicago, between Kedzie Avenue '
            'and Albany Avenue. Lots along South Troy Street and South Albany Avenue.'
        ),
        author_handle='abundanthousingil.bsky.social',
    )
    assert chicago.matched is False
    assert chicago.reason == 'hard_negative'
    assert match_post('Sikorsky touched down at 4B0 (South Albany).').matched is True
    assert match_post('Construction starts in South Albany near the airport.').matched is True


def test_troy_mo_lincoln_county_not_rensselaer_county() -> None:
    troy_mo = match_post(
        "Troy's council is raising eyebrows over the sales tax forecast for 2027.\n\n"
        '#TroyLincolnCounty #MO #CitizenPortal #BudgetTransparency',
        alt_text=(
            'Council pressed administration about sales tax assumptions; administration '
            'said conversations with Rensselaer County have begun.'
        ),
        author_handle='citizenptnewsmo.bsky.social',
    )
    assert troy_mo.matched is False
    assert troy_mo.reason == 'hard_negative:rensselaer_troy_mo'
    assert (
        match_post('Rensselaer County early voting sites open this weekend in Troy, NY.').matched
        is True
    )


def test_brunswick_far_rockaway_ave_not_town_of_brunswick() -> None:
    far_rockaway = match_post('NEW showroom: 1250 Brunswick Ave, Far Rockaway, NY\n#Sponsored')
    assert far_rockaway.matched is False
    assert far_rockaway.reason == 'hard_negative:brunswick_far_rockaway'
    assert match_post('Town of Brunswick, NY board meeting tonight.').matched is True


def test_wamc_springfield_ma_healey_not_capital_region() -> None:
    springfield = match_post(
        "For @wamc.org: I'm at Springfield's Union Station where Gov. Maura Healey "
        'and WMass lawmakers announced $130M for east-west rail.'
    )
    assert springfield.matched is False
    assert springfield.reason == 'hard_negative:wamc_western_mass'
    assert match_post('For @wamc.org: Common Council votes tonight (#AlbanyNY).').matched is True
    assert (
        match_post('For @wamc.org: east-west rail funding would help downtown riders.').matched
        is True
    )


def test_albany_governors_mansion_and_leandras_law_recall() -> None:
    mansion = match_post("Girl, 15, shot near the governor's mansion downtown (#AlbanyNY).")
    # Bare city name + mansion without hashtag (live FP rematch pattern).
    mansion_bare = match_post("Girl, 15, shot in Albany near governor's mansion…")
    assert mansion.matched is True
    assert mansion_bare.matched is True
    leandra = match_post(
        'State Police reported three DWI arrests in Amsterdam, Milton and Rotterdam, '
        "including two Leandra's Law cases involving children under 16."
    )
    assert leandra.matched is True
    assert leandra.reason == 'ambiguous_with_context:rotterdam'


def test_victoria_oak_bay_saanich_capital_region_not_ny() -> None:
    victoria = match_post(
        'How are people in the Capital region (Victoria, Oak Bay, Saanich, etc.) '
        'feeling about the election results thus far...'
    )
    assert victoria.matched is False
    assert victoria.reason == 'hard_negative:canadian_capital_region'
    assert (
        match_post(
            'How are people in the Capital Region near Albany feeling about early voting?'
        ).matched
        is True
    )


def test_east_brunswick_nj_usps_not_town_of_brunswick() -> None:
    usps = match_post(
        'BLUE BOX: 314 DOGWOOD ST, PARK FOREST IL 60466\n'
        'BLUE BOX: 12 MYRON PL, EAST BRUNSWICK NJ 08816\n'
        'BLUE BOX: 156 WINCHESTER ST, BROOKLINE MA 02446\n'
        'BLUE BOX: 5691 STATE ROUTE 52, KENOZA LAKE NY 12750'
    )
    assert usps.matched is False
    assert usps.reason == 'hard_negative'
    assert match_post('Town of Brunswick, NY planning board meets Thursday.').matched is True


def test_bethlehem_nh_usps_not_town_of_bethlehem() -> None:
    usps = match_post(
        'BLUE BOX: 2159 MAIN ST, BETHLEHEM NH 03574\n'
        'PO LOBBY: 152 S 2ND ST, JEFFERSON OR 97352\n'
        'BLUE BOX: 1178 YONKERS AVE, YONKERS NY 10704\n'
        'BLUE BOX: 155 WADSWORTH DR, N CHESTERFLD VA 23236'
    )
    assert usps.matched is False
    assert usps.reason == 'hard_negative:bethlehem_pa'
    assert match_post('Bethlehem Town Board meets Thursday at Town Hall.').matched is True


def test_tartarian_city_of_troy_not_municipal() -> None:
    myth = match_post(
        'Odin, a survivor of destruction of a Tartarian city of Troy. He brought '
        'civilization to northern Europe among the Germanic tribes.'
    )
    assert myth.matched is False
    assert myth.reason == 'hard_negative:troy_ancient'
    assert match_post('City of Troy announces downtown paving for October.').matched is True


def test_newtonvillebooks_handle_not_colonie() -> None:
    books = match_post(
        'Book launch on Wed, Nov. 18, at @newtonvillebooks.bsky.social - '
        'hope Boston area friends can join! #booksky'
    )
    assert books.matched is False
    assert books.reason in {'no_match', 'hard_negative:newtonville_ma'}
    assert match_post('Road work on Newtonville Avenue in Colonie near #AlbanyNY.').matched is True


def test_live_in_saratoga_springs_bootleg_recall() -> None:
    live = match_post(
        'youtu.be/2rtJsIelMaY',
        alt_text=(
            'Genesis - Live in Saratoga Springs - July 31st, 1978 - NEW SOUNDBOARD '
            'YouTube video by Genesis Live Archive'
        ),
    )
    assert live.matched is True
    assert live.reason == 'strong_positive'
    utah = match_post('Serene Moments at Saratoga Springs Utah Temple')
    assert utah.matched is False


def test_im_in_saratoga_springs_recall() -> None:
    visiting = match_post(
        "I'm in Saratoga Springs this weekend and legit no bars are playing any PL games."
    )
    assert visiting.matched is True
    assert visiting.reason == 'strong_positive'
    curly = match_post('I’m in Saratoga Springs this weekend watching the race replay on my phone.')
    assert curly.matched is True
    utah = match_post("I'm in Saratoga Springs, Utah for the temple open house")
    assert utah.matched is False
    assert utah.reason == 'hard_negative:saratoga_springs_utah'


def test_concert_in_saratoga_springs_recall() -> None:
    concert = match_post(
        'With over 200+ concerts under my belt, this concert in Saratoga Springs '
        'easily ranks in the top 3.'
    )
    assert concert.matched is True
    assert concert.reason == 'strong_positive'
    at_venue = match_post('Caught an amazing concert at Saratoga Springs last night.')
    assert at_venue.matched is True
    utah = match_post('Temple open house concert in Saratoga Springs, Utah this weekend')
    assert utah.matched is False
    assert utah.reason == 'hard_negative:saratoga_springs_utah'
    disney = match_post('Disney World concert in Saratoga Springs resort tonight')
    assert disney.matched is False
    assert disney.reason == 'hard_negative:disney_saratoga'


def test_albany_common_council_recall() -> None:
    bare = match_post('Albany Common Council votes on the budget tonight.')
    assert bare.matched is True
    assert bare.reason == 'strong_positive'
    possessive = match_post(
        "Some members of Albany's Common Council are considering a proposal "
        'to tax nonresident commuters.'
    )
    assert possessive.matched is True
    card = match_post(
        'Pushback mounts against Albany #CommuterTax proposal',
        alt_text=(
            'Work at the Capital? Albany wants a cut of your paycheck '
            "Some members of Albany's Common Council are considering a proposal "
            'to tax nonresident commuters to address a significant budget deficit'
        ),
    )
    assert card.matched is True
    assert card.reason == 'strong_positive'


def test_ballston_lake_recall() -> None:
    bare = match_post('Ballston Lake is quiet this morning.')
    assert bare.matched is True
    assert bare.reason == 'strong_positive'
    childhood = match_post(
        "Wait. There's a Saratoga Springs themed resort? We used to go to that "
        'city when I was a young kid because my grandparents lived down the '
        'road in Ballston Lake. Went to some park or something.'
    )
    assert childhood.matched is True
    assert childhood.reason == 'strong_positive'
    # Disney / Utah Saratoga Springs conflicts still win without Ballston Lake.
    disney = match_post(
        'Oh yes! Saratoga Springs Resort and Spa is our home resort for Disney Vacation Club.'
    )
    assert disney.matched is False
    assert disney.reason == 'hard_negative:disney_saratoga'


def test_albany_operative_statehouse_hashtag_precision() -> None:
    operative = match_post(
        'A longtime Albany operative has joined forces with local lawmakers for '
        'a statewide push against anti-Jewish hate. New York Dems launch PAC.'
    )
    assert operative.matched is False
    assert operative.reason == 'hard_negative:albany_operative'
    operative_local = match_post(
        'A longtime Albany operative spoke at the Capital Region forum downtown.'
    )
    assert operative_local.matched is True

    metonym = match_post(
        'Just an indication of how dysfunctional Albany can be, that the Dems '
        'took over from the Dems. NY Senate: Dem to Dem.'
    )
    assert metonym.matched is False
    assert metonym.reason == 'hard_negative:albany_statehouse_metonym'
    metonym_local = match_post(
        'The dysfunctional Albany Common Council still cannot pass a budget.'
    )
    assert metonym_local.matched is True

    albany_sent = match_post(
        'Costs are the top issue in NY-17. My guys made sure Albany sent rebate '
        'checks, free school lunches, and a property tax cap. Vote for the people '
        'who touched your wallet kindly.'
    )
    assert albany_sent.matched is False
    assert albany_sent.reason == 'hard_negative:albany_statehouse_metonym'
    albany_sent_local = match_post(
        'Albany sent crews to clear Central Ave after the storm near #AlbanyNY.'
    )
    assert albany_sent_local.matched is True

    rest_of = match_post(
        'Attention voters in the NY State Senate District 27. Early voting begins '
        'this Saturday. Important message to send to Grace Lee and the rest of Albany.'
    )
    assert rest_of.matched is False
    assert rest_of.reason == 'hard_negative:albany_statehouse_metonym'
    rest_of_county = match_post('The rest of Albany County is under a wind advisory tonight.')
    assert rest_of_county.matched is True
    rest_of_local = match_post(
        'The rest of Albany turned out for the Capital Region festival downtown.'
    )
    assert rest_of_local.matched is True

    out_of = match_post(
        'First day of early voting in New York State! Keep Blakeman out of Albany. '
        'REELECT HOCHUL. VOTE GENDEBIEN IN #NY21.'
    )
    assert out_of.matched is False
    assert out_of.reason == 'hard_negative:albany_statehouse_metonym'
    leadership = match_post(
        'Bruce Blakeman wants to bring Trump-style leadership to Albany. '
        'A pro-Blakeman super PAC just raised $2 million to buy control of New York.'
    )
    assert leadership.matched is False
    assert leadership.reason == 'hard_negative:albany_statehouse_metonym'
    out_of_local = match_post(
        'Keep the dump trucks out of Albany near the Empire State Plaza this weekend.'
    )
    assert out_of_local.matched is True

    albany_bill = match_post(
        'Albany bill touted as path for public power here - Rochester Beacon. '
        'Speakers included a state Assemblywoman who sponsored a bill that would let '
        'the state purchase the Central Hudson Gas and Electric Corp., which provides '
        'utilities to communities in the Hudson Valley.'
    )
    assert albany_bill.matched is False
    assert albany_bill.reason == 'hard_negative:albany_statehouse_metonym'
    albany_bill_local = match_post(
        'The Albany Common Council debated an Albany bill to fund Lark Street cleanup.'
    )
    assert albany_bill_local.matched is True

    geotag = match_post(
        'Beware of Medicare Enrollment Scams! #USA #Albany #Medicare #scams',
        alt_text=(
            'The New York StateWide Senior Action Council warns seniors about '
            'potential Medicare scams during the open enrollment period.'
        ),
    )
    assert geotag.matched is False
    assert geotag.reason == 'hard_negative:albany_hashtag_geotag'
    geotag_local = match_post('Snow advisory tonight for the Capital Region #Albany')
    assert geotag_local.matched is True


def test_christian_brothers_wny_precision() -> None:
    wny = match_post(
        'Canisius assistant football coach Paul Woods resigned rather than serve a '
        'one-year Monsignor Martin suspension for making contact with a referee after '
        "Saturday's game against Christian Brothers Academy."
    )
    assert wny.matched is False
    assert wny.reason == 'hard_negative:christian_brothers_wny'
    section2 = match_post(
        'Saratoga Springs traveling to Christian Brothers Academy in a rematch of '
        'the Class AA sectional championship game.'
    )
    assert section2.matched is True
    assert section2.reason == 'strong_positive'
    albany = match_post('Christian Brothers Academy Albany hosts the sectional final Saturday.')
    assert albany.matched is True
    assert albany.reason == 'strong_positive'


def test_saratoga_springs_show_recall() -> None:
    show_in = match_post('Outstanding show in Saratoga Springs tonight')
    assert show_in.matched is True
    assert show_in.reason == 'strong_positive'
    springs_show = match_post(
        "Sorry I can't use my ticket but Saratoga Springs show was OUT-FREAKING-STANDING"
    )
    assert springs_show.matched is True
    assert springs_show.reason == 'strong_positive'
    disney = match_post('Outstanding show in Saratoga Springs Resort at Disney tonight')
    assert disney.matched is False
    assert disney.reason == 'hard_negative:disney_saratoga'


def test_saratoga_gideon_putnam_amtrak_vote_recall() -> None:
    gideon = match_post('Old telephone booths at the Gideon Putnam hotel in Saratoga Springs')
    assert gideon.matched is True
    assert gideon.reason == 'strong_positive'
    amtrak = match_post(
        'AMTRAK Ethan Allen Express (291) NYP->BTN Alert: Train 291 is currently '
        'stopped south of Saratoga Springs (SAR) due to a freight ahead on the tracks.'
    )
    assert amtrak.matched is True
    assert amtrak.reason == 'strong_positive'
    vote = match_post(
        'Saratoga Springs do not vote for Thomas Kenny (working families) they put '
        'him there to take away votes from Carrie Woerner!'
    )
    assert vote.matched is True
    assert vote.reason == 'strong_positive'
    disney = match_post(
        'Vote for the Saratoga Springs Resort and Spa as our home Disney Vacation Club.'
    )
    assert disney.matched is False
    assert disney.reason == 'hard_negative:disney_saratoga'


def test_saratoga_music_hall_home_made_theater_recall() -> None:
    hall = match_post(
        'Home Made Theater opened their season with Clue: On Stage at the Saratoga Music Hall.'
    )
    assert hall.matched is True
    assert hall.reason == 'strong_positive'
    card = match_post(
        'aroundtownwithamymodesti.substack.com/p/review-hom...',
        alt_text=(
            'REVIEW – Home Made Theater Presents Clue: On Stage '
            'Saratoga Springs theater company opened its 2026-2027 season'
        ),
    )
    assert card.matched is True
    assert card.reason == 'strong_positive'


def test_live_from_saratoga_kalb_window_rensselear_recall() -> None:
    live_from = match_post(
        'Join us live from Saratoga Springs – details and free livestream at the link.'
    )
    assert live_from.matched is True
    assert live_from.reason == 'strong_positive'
    disney = match_post(
        'Oh yes! Saratoga Springs Resort and Spa is our home resort for Disney Vacation Club.'
    )
    assert disney.matched is False
    assert disney.reason == 'hard_negative:disney_saratoga'

    kalb_outbound = match_post(
        "Howard Lutnick's Embraer Lineage 1000E just closed a 1h 14m Albany → "
        'Ronald Reagan Washington National run.\n'
        'KALB → KDCA\n\n'
        'Aggregated from public ADS-B.'
    )
    assert kalb_outbound.matched is True
    assert kalb_outbound.reason == 'strong_positive'
    kalb_tv = match_post(
        'KALB News at 6: Alexandria city council approved the budget tonight in Louisiana.'
    )
    assert kalb_tv.matched is False

    rensselear = match_post(
        'They combine the Adirondack with Maple Leaf trains at Rensselear (Albany) '
        'during the loco change.'
    )
    assert rensselear.matched is True
    assert rensselear.reason == 'strong_positive'


def test_kalb_icao_route_card_without_albany() -> None:
    """ADS-B hero cards keep on KALB↔peer ICAO arrows without an Albany token."""
    outbound = match_post('Corning · KALB → KELM · 31m. Hero card with photo and route.')
    assert outbound.matched is True
    assert outbound.reason == 'strong_positive'
    inbound = match_post('Lawrence Stroll · CYUL → KALB · 29m. Hero card with photo and route.')
    assert inbound.matched is True
    assert inbound.reason == 'strong_positive'
    ascii_arrow = match_post('KALB -> KCVG night flight from Albany International.')
    assert ascii_arrow.matched is True
    assert ascii_arrow.reason == 'strong_positive'

    kalb_tv = match_post(
        'KALB News at 6: Alexandria city council approved the budget tonight in Louisiana.'
    )
    assert kalb_tv.matched is False
    surname = match_post('Historian Marvin Kalb spoke about the election in Washington.')
    assert surname.matched is False
    shout_token = match_post('NEWS → KALB evening broadcast from the capital desk.')
    assert shout_token.matched is False


def test_wamc_bard_college_not_capital_region() -> None:
    """WAMC Mid-Hudson Bard College wires must not keep on bare wamc."""
    bard = match_post(
        'Here we go with the "missing email" defense.\n'
        'This is a lame attempt by Bard College to discredit the Jamie Raskin '
        'investigation.\n'
        'www.wamc.org/news/2026-10/bard-college-releases-analysis'
    )
    assert bard.matched is False
    assert bard.reason == 'hard_negative:wamc_bard_college'
    botstein = match_post(
        'For @wamc.org: Botstein and the Bard College board released a forensic '
        'email analysis this week.'
    )
    assert botstein.matched is False
    assert botstein.reason == 'hard_negative:wamc_bard_college'
    # Cap Region rescue still keeps WAMC + Bard when Albany anchors appear.
    rescue = match_post(
        'For @wamc.org: Bard College partners with UAlbany on a Capital Region '
        'research grant announced at the Empire State Plaza.'
    )
    assert rescue.matched is True
    # Existing Cap Region WAMC civic keep.
    albany = match_post('For @wamc.org: Albany Common Council votes on the budget tonight.')
    assert albany.matched is True
    assert albany.reason == 'strong_positive'


def test_wamc_statewide_wildlife_not_capital_region() -> None:
    """Bare WAMC + statewide Wildlife Action Plan wires must not keep."""
    wildlife = match_post(
        'New NYS Wildlife Action Plan includes plants, but leaves out apex predators\n'
        '->WAMC | More on "New York wildlife conservation policy changes"',
        alt_text=(
            'New NYS Wildlife Action Plan includes plants, but leaves out apex predators '
            'The updated New York State Wildlife Action Plan (SWAP) has been released'
        ),
    )
    assert wildlife.matched is False
    assert wildlife.reason == 'hard_negative:wamc_statewide_wildlife'
    rescue = match_post(
        'WAMC: Albany Pine Bush Preserve habitats featured in the NYS Wildlife Action Plan update'
    )
    assert rescue.matched is True
    albany = match_post('For @wamc.org: Albany Common Council votes on the budget tonight.')
    assert albany.matched is True
    assert albany.reason == 'strong_positive'


def test_wamc_north_country_ny21_not_capital_region() -> None:
    """Bare WAMC + NY-21 / North Country wires must not keep without Cap Region rescue."""
    ny21 = match_post(
        'Via @wamc #NY21 candidate criticized for creating #AI #deepfake video #AnthonyConstantino',
        embed={
            '$type': 'app.bsky.embed.external#view',
            'external': {
                'uri': 'https://www.wamc.org/news/2026-08/ny21-candidate',
                'title': 'NY-21 candidate criticized for creating AI deepfake video',
                'description': '',
            },
        },
    )
    assert ny21.matched is False
    assert ny21.reason == 'hard_negative:wamc_north_country'
    north = match_post(
        'WAMC: Vance coming to the North Country to rally for a congressional candidate.'
    )
    assert north.matched is False
    assert north.reason == 'hard_negative:wamc_north_country'
    rescue = match_post('WAMC: Capital Region voters react to a #NY21 ad bought on local cable.')
    assert rescue.matched is True
    albany = match_post('For @wamc.org: Albany Common Council votes on the budget tonight.')
    assert albany.matched is True
    assert albany.reason == 'strong_positive'


def test_ethan_allen_halfmoon_saratoga_street_recall() -> None:
    """Ethan Allen Express, Halfmoon property, and Saratoga street scenes keep."""
    ethan = match_post(
        'AMTRAK Ethan Allen Express (290) BTN->NYP Alert: Train 290 is currently '
        'operating approximately 30 minutes late.'
    )
    assert ethan.matched is True
    halfmoon = match_post(
        'A company in the waterworks industry has purchased property in Halfmoon '
        'with an eye toward expansion.'
    )
    assert halfmoon.matched is True
    street = match_post(
        'Down a side street in #Saratoga Springs.  Diamond-pattern pants, tufts of '
        'an orange mane. First thought: Johnny Rotten.'
    )
    assert street.matched is True
    utah = match_post('Suspect charged in Saratoga Springs crash on Redwood Road near Utah County.')
    assert utah.matched is False


def test_albany_suny_roster_not_capital_region() -> None:
    """Albany as one campus in a statewide SUNY roster must not keep."""
    roster = match_post(
        'UUP members from across New York State (Albany, Fredonia, Cobleskill, and '
        'University at Buffalo pictured here) are standing with German Machado, a '
        'UUP Brockport member who was detained by ICE earlier this month.'
    )
    assert roster.matched is False
    assert roster.reason == 'hard_negative:albany_suny_roster'
    rescue = match_post(
        'UUP members at the University at Albany chapter rally with colleagues from '
        'Fredonia across New York State.'
    )
    assert rescue.matched is True


def test_queensbury_glens_falls_hashtag_recall() -> None:
    """Queensbury NY / Aviation Mall / #glensfalls keep; Queensbury rules drop."""
    karting = match_post(
        'ADK Karting Experience in Queensbury has indoor go-karting',
        alt_text=(
            'ADK Karting: Indoor Go-Karts in Queensbury, NY '
            'Aviation Mall location in Queensbury, NY.'
        ),
    )
    assert karting.matched is True
    assert karting.reason == 'strong_positive'
    warren = match_post(
        'Early voting in #queensbury #townboard #northcountry #warrencountyny #glensfalls'
    )
    assert warren.matched is True
    assert warren.reason == 'strong_positive'
    bare = match_post('Had a great day in Queensbury')
    assert bare.matched is False
    rules = match_post('They fought under Queensbury rules in the championship bout.')
    assert rules.matched is False
    assert rules.reason == 'hard_negative:queensbury_rules'


def test_phish_saratoga_spac_albany_recall() -> None:
    """Phish/Saratoga/SPAC year cards and Albany pre-show dinner keep."""
    phish_ss = match_post(
        'Drove 2 hours to see Phish at Saratoga Springs and drove home after the concert.'
    )
    assert phish_ss.matched is True
    assert phish_ss.reason == 'strong_positive'
    disney = match_post('Disney World concert in Saratoga Springs resort tonight')
    assert disney.matched is False
    assert disney.reason == 'hard_negative:disney_saratoga'

    albany_phish = match_post(
        'I was in Albany getting a pre-show dinner when I got the call.\n'
        'Thankfully a Phish show was the perfect place to be that evening.'
    )
    assert albany_phish.matched is True
    assert albany_phish.reason == 'strong_positive'

    spac85 = match_post(
        "I've held off on the new box set even though SPAC '85 was my 2nd show "
        'and 1st "altered experience."'
    )
    assert spac85.matched is True
    assert spac85.reason in {'strong_positive', 'event_local_venue'}
    spac25 = match_post(
        'spac 25 and savannah 26 are two of my favorite modern phish multi show runs.'
    )
    assert spac25.matched is True
    assert spac25.reason in {'strong_positive', 'event_local_venue'}
    # Corporate/blank-check SPAC without venue year or Phish still drops.
    blank_check = match_post(
        'The blank-check SPAC merger closed this week after the shareholder vote.'
    )
    assert blank_check.matched is False

    # AppView paste often uses U+2018 left single quote before the year.
    spac_left_quote = match_post(
        'His first Dead show was SPAC \u201885, and she still has the ticket stub.'
    )
    assert spac_left_quote.matched is True
    assert spac_left_quote.reason in {'strong_positive', 'event_local_venue'}


def test_albany_oregon_public_library_not_cap_region_apl() -> None:
    """Oregon Albany Public Library drops; Cap Region APL keeps."""
    oregon = match_post(
        'Our next monthly meeting is December 3rd at 6:00 p.m. at the Albany '
        "public library. Can't be there in person? Please go to linncodems.org "
        'and sign up for the Zoom.',
        author_handle='linncodemsoregon.bsky.social',
    )
    assert oregon.matched is False
    assert oregon.reason == 'hard_negative:albany_oregon_public_library'

    oregon_body = match_post(
        'Town hall tonight at the Albany public library in Linn County, Oregon.'
    )
    assert oregon_body.matched is False
    assert oregon_body.reason == 'hard_negative:albany_oregon_public_library'

    ny_apl = match_post('Storytime at the Albany Public Library this Saturday morning.')
    assert ny_apl.matched is True
    assert ny_apl.reason == 'strong_positive'

    washington = match_post('Albany Public Library on Washington Ave hosts a reading tonight.')
    assert washington.matched is True
    assert washington.reason == 'strong_positive'


def test_capitol_region_misspelling_and_albany_comic_con() -> None:
    """Capitol Region misspelling and Albany Comic Con keep; MD capitol still drops."""
    comic = match_post(
        "If you're anywhere near the Capitol Region this weekend, make sure you "
        'stop by Albany Comic Con on Sunday, one of my favorite shows.'
    )
    assert comic.matched is True
    assert comic.reason == 'strong_positive'

    bare_comic = match_post(
        "I'll have this sketch with me this weekend at Albany Comic Con, so it'll be for sale."
    )
    assert bare_comic.matched is True
    assert bare_comic.reason == 'strong_positive'

    capitol = match_post('Capitol Region traffic is light this morning ahead of the commute.')
    assert capitol.matched is True
    assert capitol.reason == 'strong_positive'

    md = match_post(
        '7 things to do in the capitol region this weekend.',
        author_handle='bannermoco.bsky.social',
    )
    assert md.matched is False
    assert md.reason == 'hard_negative:md_dc_capital_region'

    ct = match_post('The Capitol Planning Region council meets in Hartford tomorrow.')
    assert ct.matched is False


def test_spac_lawn_pavilion_ticket_guide() -> None:
    """SPAC ticket guides that mention lawn/pavilion keep; blank-check SPAC drops."""
    guide = match_post(
        'Planning SPAC for 2026? Your ticket choice shapes your entire night. '
        'From lawn picnics to pavilion ballet, parking to bag rules, knowing '
        'whether it is a SPAC or Live Nation event can make the difference.'
    )
    assert guide.matched is True
    assert guide.reason == 'event_local_venue:spac'

    blank = match_post(
        'Forge Nano completes SPAC merger with Archimedes Tech II after the shareholder vote.'
    )
    assert blank.matched is False


def test_troy_night_out_whitney_estate_queensbury_board_recall() -> None:
    """Troy Night Out, Marylou Whitney estate, and Queensbury Town Board keep."""
    troy_night = match_post(
        "Just a reminder we've got a big Halloween weekend coming up, and it all "
        'starts with Troy Night Out SCARY-OKE starting at 7pm!'
    )
    assert troy_night.matched is True
    assert troy_night.reason == 'strong_positive'

    whitney = match_post(
        'A developer is proposing to subdivide the Saratoga Springs estate of the '
        'late Marylou Whitney into residential lots.'
    )
    assert whitney.matched is True
    assert whitney.reason == 'strong_positive'

    cady = match_post(
        'New buyer lined up for Cady Hill with development plans near Saratoga Springs.'
    )
    assert cady.matched is True
    assert cady.reason == 'strong_positive'

    board = match_post(
        'Krystle Sweetster is a breath of fresh air in the Queensbury Town Board Race. '
        'Unlike her opponent in Ward 3, she has opinions on how to make the town better.'
    )
    assert board.matched is True
    assert board.reason == 'strong_positive'

    ethics = match_post('Sweetser hopes to restore ethics to Queensbury board')
    assert ethics.matched is True
    assert ethics.reason == 'strong_positive'

    tunnel = match_post('LONG overdue. Fingers crossed for the Queensbury Tunnel.')
    assert tunnel.matched is False
    assert tunnel.reason == 'hard_negative:queensbury_uk'


def test_downtown_in_requires_saratoga_springs() -> None:
    """Verbose-mode escaped optional hash must not leave bare downtown/side-street-in."""
    costume = match_post(
        'The college kids are roaming downtown in costume and a pit-crew group '
        'costume just walked by with clipboards.'
    )
    assert costume.matched is False

    brooklyn = match_post('Photo from a side street in brooklyn tonight.')
    assert brooklyn.matched is False

    tagged = match_post(
        'Down a side street in #Saratoga Springs. Diamond-pattern pants, tufts of an orange mane.'
    )
    assert tagged.matched is True
    assert tagged.reason == 'strong_positive'

    plain = match_post('Walking downtown in Saratoga Springs this evening.')
    assert plain.matched is True
    assert plain.reason == 'strong_positive'


def test_gabler_realty_and_latham_glenville_hq_recall() -> None:
    """Gabler Realty Delmar and Latham→Glenville HQ moves keep; Ohio Glenville drops."""
    gabler = match_post(
        'Judi Gabler, who founded Gabler Realty and grew it over the past decade, '
        'has sold the firm.\nGabler Realty in Delmar acquired'
    )
    assert gabler.matched is True
    assert gabler.reason == 'strong_positive'

    hq = match_post(
        'ScotlandShop, a retailer of Scottish products, is moving its U.S. '
        'headquarters from Latham to Glenville.'
    )
    assert hq.matched is True
    assert hq.reason == 'strong_positive'

    town = match_post('Town of Glenville planning board meets Thursday on the solar petition.')
    assert town.matched is True
    assert town.reason == 'strong_positive'

    ohio = match_post(
        'Glenville football removed from 2026 playoffs amid investigation by the '
        'Ohio High School Athletic Association in Cleveland.'
    )
    assert ohio.matched is False


def test_times_union_mid_hudson_not_local_paper() -> None:
    """Bare Times Union source lines under Mid-Hudson bodies are not Cap Region."""
    dutchess = match_post(
        'Dutchess County ordered Flock to remove its license plate readers by '
        'Oct. 30 following a Sept. 25 deactivation. However, 22 Flock cameras '
        'remain up past an Oct. 25 deadline.\n\nTimes Union'
    )
    assert dutchess.matched is False
    assert dutchess.reason == 'hard_negative:times_union_mid_hudson'

    ulster = match_post('Ulster County flooding update — Times Union')
    assert ulster.matched is False
    assert ulster.reason == 'hard_negative:times_union_mid_hudson'

    capital = match_post(
        "There is an epidemic of murder suicides happening in the capital region, it's horrible"
    )
    assert capital.matched is True
    assert capital.reason == 'strong_positive'

    lark = match_post('Times Union coverage of downtown Lark Street #AlbanyNY')
    assert lark.matched is True
    assert lark.reason == 'strong_positive'


def test_albany_politicians_statehouse_precision() -> None:
    """Albany politician(s) is statewide metonym unless Cap Region civic rescue."""
    statewide = match_post(
        'Albany politicians keep their license to flatter adults\n'
        'ALBANY, NEW YORK - Governor Kathy Hochul has signed legislation '
        'restricting how AI companion chatbots interact with minors.'
    )
    assert statewide.matched is False
    assert statewide.reason == 'hard_negative:albany_statehouse_metonym'

    local = match_post('Albany politicians debated the Albany Common Council budget downtown.')
    assert local.matched is True
    assert local.reason == 'strong_positive'

    capital = match_post('Albany politicians spoke at the Capital Region forum downtown.')
    assert capital.matched is True
    assert capital.reason == 'strong_positive'


def test_anger_at_albany_who_run_albany_precision() -> None:
    """Statewide 'anger at Albany' / 'who run Albany' metonym drops unless rescued."""
    anger = match_post('New York Republicans bet anger at Albany can blunt a Trump backlash')
    assert anger.matched is False
    assert anger.reason == 'hard_negative:albany_statehouse_metonym'

    run_albany = match_post('ALBANY, New York — Blame the incumbent Democrats who run Albany.')
    assert run_albany.matched is False
    assert run_albany.reason == 'hard_negative:albany_statehouse_metonym'

    anger_local = match_post(
        'Voters voiced anger at Albany Common Council over the Lark Street bike lane.'
    )
    assert anger_local.matched is True
    assert anger_local.reason == 'strong_positive'

    run_local = match_post(
        'Residents asked who runs Albany after the Capital Region town hall at Empire State Plaza.'
    )
    assert run_local.matched is True


def test_albany_democrats_statehouse_metonym_precision() -> None:
    """Statewide 'Albany democrats' blame copy drops; local party organs keep."""
    statewide = match_post(
        "Albany democrats didn't assess tariffs, or start a war with Iran. "
        "Albany democrats can't vote in DC to stop Trump."
    )
    assert statewide.matched is False
    assert statewide.reason == 'hard_negative:albany_statehouse_metonym'

    rally = match_post('HOCHUL to join Albany Democrats at Saturday campaign rally.')
    assert rally.matched is True
    assert rally.reason == 'strong_positive'

    rescued = match_post("Albany democrats can't ignore the Albany Common Council budget downtown.")
    assert rescued.matched is True
    assert rescued.reason == 'strong_positive'


def test_troy_listening_room_and_north_broadway_saratoga_recall() -> None:
    """Troy Listening Room and North Broadway + Saratoga Springs keep; bare Broadway stays gated."""
    venue = match_post(
        'Sophia Vastek and Sam Torres transformed a former South Troy church hall '
        'into their home and Troy Listening Room, a unique venue for intimate live music.'
    )
    assert venue.matched is True
    assert venue.reason == 'strong_positive'

    bare_venue = match_post('Troy Listening Room hosts a show tonight.')
    assert bare_venue.matched is True
    assert bare_venue.reason == 'strong_positive'

    north = match_post(
        'The former Unitarian Universalist church property on North Broadway in '
        'Saratoga Springs sold for $1.21 million. The buyer plans to demolish the '
        'building and construct condos there.'
    )
    assert north.matched is True
    assert north.reason == 'strong_positive'

    broadway = match_post('Beautiful afternoon walking Broadway in Saratoga Springs.')
    assert broadway.matched is False
    assert broadway.reason == 'ambiguous_no_context:saratoga springs'

    utah = match_post("Crash investigation on North Broadway in Utah's Saratoga Springs.")
    assert utah.matched is False
    assert utah.reason == 'hard_negative:saratoga_springs_utah'


def test_saratoga_polo_club_recall() -> None:
    """Saratoga Polo Club redevelopment copy keeps without requiring ', NY'."""
    polo = match_post(
        'The owners of the historic Saratoga Polo Club site have a new vision '
        'that includes the development of residences, an event space and other amenities.'
    )
    assert polo.matched is True
    assert polo.reason == 'strong_positive'

    site = match_post('New plan at former Saratoga Polo site includes residences.')
    assert site.matched is True
    assert site.reason == 'strong_positive'

    utah = match_post(
        'A domestic violence incident prompted a shelter-in-place in '
        'Saratoga Springs, Utah on Halloween night.'
    )
    assert utah.matched is False
    assert utah.reason == 'hard_negative:saratoga_springs_utah'


def test_queensbury_supervisor_skidmore_handle_proctors_theatre_recall() -> None:
    """Queensbury Supervisor, @skidmorecollege, and Proctors Theatre forms keep."""
    supervisor = match_post(
        '“The problem is that we have a lot of elected people whose minds are '
        'stuck in the past” - Queensbury Supervisor at Large candidate, Mike '
        'Parwana. NY21, don’t forget to plan your vote for local candidates.'
    )
    assert supervisor.matched is True
    assert supervisor.reason == 'strong_positive'

    rules = match_post('no Marquis of Queensbury Rules!')
    assert rules.matched is False
    assert rules.reason == 'hard_negative:queensbury_rules'

    skidmore = match_post(
        'As one who taught at @skidmorecollege.bsky.social for 23 years, the '
        'Saratoga Springs reference is touching. I approve of this map.'
    )
    assert skidmore.matched is True
    assert skidmore.reason == 'strong_positive'

    som = match_post('Designed by Skidmore, Owings & Merrill in a Chicago tower.')
    assert som.matched is False

    proctors = match_post(
        'Halloween weekend kick-off @atproctorstheatre for the 30th anniversary '
        'screening with David Arquette live.'
    )
    assert proctors.matched is True
    assert proctors.reason == 'strong_positive'

    apostrophe = match_post("Tickets for Friday at Proctor's Theatre are still available.")
    assert apostrophe.matched is True
    assert apostrophe.reason == 'strong_positive'

    exam = match_post('Please email the proctors about the exam tomorrow.')
    assert exam.matched is False


def test_local_tv_albany_national_source_not_local() -> None:
    """Source: WNYT/WRGB Albany under Senate/House control copy must drop."""
    wnyt = match_post(
        'Democrats win control of Senate, House, NBC projects \n'
        'Source: WNYT NewsChannel 13 Albany, NY'
    )
    assert not wnyt.matched
    assert wnyt.reason == 'hard_negative:local_tv_albany_national_source'

    news10 = match_post(
        'Republicans win control of the House, AP projects\nSource: News10 Albany, NY'
    )
    assert not news10.matched
    assert news10.reason == 'hard_negative:local_tv_albany_national_source'

    # Hochul × nationwide ground-stop / Duffy resign under Source: NEWS10.
    hochul = match_post(
        'Source: NEWS10 ABC share.google/lHe0WFpwY46N...',
        alt_text=(
            'Gov. Hochul calls for Sean Duffy to resign after nationwide '
            'ground stop. New York Governor Kathy Hochul has called for '
            'U.S. Transportation Secretary Sean Duffy to resign following '
            'a nationwide ground stop on Friday.'
        ),
    )
    assert not hochul.matched
    assert hochul.reason == 'hard_negative:local_tv_albany_national_source'

    # Source: line plus bare short-link with no Cap Region body.
    url_only = match_post('Source: NEWS10 ABC share.google/lHe0WFpwY46N...')
    assert not url_only.matched
    assert url_only.reason == 'hard_negative:local_tv_albany_national_source'

    # Cap Region body after the source line still keeps.
    lark = match_post('Fire on Lark Street. Source: WNYT NewsChannel 13 Albany, NY')
    assert lark.matched
    assert lark.reason == 'strong_positive'

    # Wire byline form is not a Source: aggregator card.
    malta = match_post('MALTA, N.Y. (WNYT) – Deputies tracked a missing person.')
    assert malta.matched


def test_local_tv_wrgb_statewide_dental_and_tomhannock_1229() -> None:
    """2026-12-29 audit: WRGB statewide dental drops; Tomhannock / Old Saratoga keep."""
    dental = match_post(
        'NY joins 40 other states as dental hygienists gain authority to give '
        'block anesthesia\nSource: WRGB\nshare.newsbreak.com/kjp20agv'
    )
    assert not dental.matched
    assert dental.reason == 'hard_negative:local_tv_albany_national_source'

    # Cap Region body still rescues after the Source: line is scrubbed.
    lark = match_post('Fire on Lark Street downtown. Source: WRGB')
    assert lark.matched
    assert lark.reason == 'strong_positive'

    troy = match_post('Kitchen fire on 3rd Avenue in Troy, NY. Source: WRGB')
    assert troy.matched

    reservoir = match_post('Moonlight over the Tomhannock Reservoir in Melrose, New York.')
    assert reservoir.matched
    assert reservoir.reason == 'strong_positive'

    old = match_post(
        'Knox was 25. Winter artillery does not move itself. Old Saratoga, '
        'late 1775: #SaratogaCounty #RevolutionaryWarHistory'
    )
    assert old.matched
    assert old.reason == 'strong_positive'

    county_tag = match_post('School delays posted for #SaratogaCounty this morning.')
    assert county_tag.matched
    assert county_tag.reason == 'strong_positive'

    # Bronx Melrose / bare Melrose NY must not keep without Tomhannock.
    bronx = match_post('Walking through Melrose, New York near the elevated tracks.')
    assert not bronx.matched
    bare = match_post('Melrose, NY is lovely in winter.')
    assert not bare.matched


def test_burnt_hills_roster_mansion_vacate_washington_county_1230() -> None:
    """2026-12-30 audit: statewide BH roster / mansion vacate drop; Wash. Co keep."""
    roster = match_post(
        'New Girls Wrestling photo gallery: Frosty Freestyle Tournament-Round 2 '
        'by Michelle Gilbert featuring schools: Alexander, Brockport, '
        'Burnt Hills-Ballston Lake, Canandaigua Academy, Chautauqua Lake, '
        'Cicero-North Syracuse, Dansville, East Rochester, Fairport, Falconer, '
        'Groton'
    )
    assert not roster.matched
    assert roster.reason == 'hard_negative:burnt_hills_multi_school_roster'

    local_host = match_post(
        'Burnt Hills-Ballston Lake hosts Section II wrestling at the Rec Center.'
    )
    assert local_host.matched
    assert local_host.reason == 'strong_positive'

    vacate = match_post(
        "This is like when Cuomo refused to vacate the Governor's mansion in Albany."
    )
    assert not vacate.matched
    assert vacate.reason == 'hard_negative:albany_governors_mansion_vacate'

    crime = match_post("Girl, 15, shot in Albany near governor's mansion…")
    assert crime.matched
    assert crime.reason == 'strong_positive'

    wash = match_post(
        '[Delayed Report] On Dec 28, at 3:55 PM EST, Greenwich '
        '[Washington Co, NY] Emergency Mngr reports Non-Tstm Wnd Dmg.'
    )
    assert wash.matched
    assert wash.reason == 'strong_positive'

    fort_edward = match_post(
        'Fort Edward [Washington Co, NY] Emergency Mngr reports Non-Tstm Wnd Dmg'
    )
    assert fort_edward.matched

    great_escape = match_post('great escape fun park, lake george, new york, 1996')
    assert great_escape.matched
    assert great_escape.reason == 'strong_positive'

    fort_henry = match_post(
        'Replica Fort William Henry employed a scuba diver on the bottomlands of Lake George.'
    )
    assert fort_henry.matched

    nb = match_post(
        'Reading the Dennys Canada review for the one here in Lake George, New Brunswick.'
    )
    assert not nb.matched

    aly = match_post(
        'ALY cancels Winter Weather Advisory for Northern Herkimer [NY] and '
        'Bennington, Western Windham [VT]'
    )
    assert aly.matched
    assert aly.reason == 'strong_positive'

    cairo = match_post('Dogs stay free at Bear House Catskills in Cairo, NY.')
    assert cairo.matched

    black_dyke = match_post(
        'The Black Dyke Band was big in the 1880s…\n'
        'Black Dyke Band: Queensbury - James Kaye\n'
        'YouTube video by New York Staff Band'
    )
    assert not black_dyke.matched
    assert black_dyke.reason == 'hard_negative:queensbury_uk'


def test_troy_mo_saratoga_nye_schenectady_aly_extends_1231() -> None:
    """2026-12-31 audit: Troy MO / statewide NYE / Queens catch drop; ALY extends keep."""
    troy_mo = match_post(
        "Troy City Council's unanimous vote to renew its agreement with the "
        'Saratoga County Animal Shelter highlights a growing regional challenge '
        'as the shelter nears capacity and turns away animals.\n\n'
        '#TroyLincolnCounty #MO #AnimalWelfare #CitizenPortal #LocalGovernance',
        alt_text=(
            'Troy renews agreement with Saratoga County Animal Shelter Troy '
            'approved a memorandum of agreement with the Saratoga County '
            'Animal Shelter, voting 7-0.'
        ),
        author_handle='citizenptnewsmo.bsky.social',
    )
    assert not troy_mo.matched
    assert troy_mo.reason == 'hard_negative:rensselaer_troy_mo'

    shelter = match_post(
        'Saratoga County Animal Shelter in Ballston Spa needs donations after '
        'a busy holiday week #SaratogaCounty'
    )
    assert shelter.matched

    nye = match_post(
        'www.democratandchronicle.com/story/news/2...',
        alt_text=(
            "New Year's Eve in NY: Fireworks, ball drops and events near you "
            "Where to celebrate New Year's Eve in New York? Find free "
            'fireworks, ball drops, family-friendly activities and celebrations '
            'in NYC, Buffalo, Rochester, Syracuse, Albany and the'
        ),
    )
    assert not nye.matched
    assert nye.reason == 'hard_negative:albany_statewide_multi_metro_events'

    first_night = match_post(
        "Albany's First Night fireworks return to the Empire State Plaza for New Year's Eve"
    )
    assert first_night.matched

    queens = match_post(
        'Arrest in fatal Queens shooting Suspect caught in Schenectady after '
        'Christmas morning attack #USA #NewYork #Queens #Crime',
        alt_text=(
            'Arrest Made in Fatal Queens Christmas Morning Shooting Outside '
            'Lounge New York City police have arrested 31-year-old Jason '
            'Mohabir in connection with the fatal Christmas morning shooting'
        ),
    )
    assert not queens.matched
    assert queens.reason == 'hard_negative:schenectady_nyc_borough_crime'

    local_pd = match_post(
        'Schenectady police arrested a suspect in a downtown shooting near Proctors.'
    )
    assert local_pd.matched

    aly = match_post(
        'ALY extends time of Flood Warning for Schroon River at Riverbank [NY] '
        'till Jan 1, 1:00 AM EST'
    )
    assert aly.matched
    assert aly.reason == 'strong_positive'

    schroon = match_post('Minor flooding continues along the Schroon River after overnight rain.')
    assert schroon.matched
    assert schroon.reason == 'strong_positive'


def test_albany_art_institute_new_netherland_ny21_queensbury_recall() -> None:
    """Albany art institute / New Netherland / bare NY21+Queensbury keep."""
    art = match_post(
        'I’m legit so excited for this! Also to spend time in NNRC and Albany '
        'art institute. Anyone have bar and food recs for me (it’s been a few '
        'years since I’ve hung out at the capital)?'
    )
    assert art.matched is True
    assert art.reason == 'strong_positive'

    formal = match_post('New show at the Albany Institute of History & Art.')
    assert formal.matched is True

    nni = match_post("Last call to register for the New Netherland Institute's Annual Conference")
    assert nni.matched is True
    assert nni.reason == 'strong_positive'

    queensbury = match_post(
        'All eyes on NY21 as Dems eye upset',
        alt_text='Roundup of races around Queensbury and state',
    )
    assert queensbury.matched is True
    assert queensbury.reason == 'ambiguous_with_context:queensbury'

    bare = match_post('Had a great day in Queensbury')
    assert bare.matched is False
    assert bare.reason == 'ambiguous_no_context:queensbury'

    utah = match_post(
        'The suspect in a three-and-a-half hour standoff with police in '
        'Saratoga Springs on Halloween night now faces several felony charges.'
    )
    assert utah.matched is False
    assert utah.reason == 'ambiguous_no_context:saratoga springs'


def test_headed_return_history_albany_statehouse_precision() -> None:
    """Statewide headed/return/history-in-Albany metonym drops; local rescues keep."""
    history = match_post(
        'History continues in Albany. Gov. Kathy Hochul won reelection and, '
        'alongside Lt. Gov. Adrienne Adams, will lead New York.'
    )
    assert history.matched is False
    assert history.reason == 'hard_negative:albany_statehouse_metonym'

    lt_gov = match_post(
        'Gov. Kathy Hochul won re-election, Adrienne Adams is headed to Albany '
        'as Lt. Governor, and endorsed candidates won competitive races.'
    )
    assert lt_gov.matched is False
    assert lt_gov.reason == 'hard_negative:albany_statehouse_metonym'

    lawmakers = match_post(
        'Eight returning legislators make up the count of Sabbath-observant '
        'lawmakers headed to Albany.'
    )
    assert lawmakers.matched is False
    assert lawmakers.reason == 'hard_negative:albany_statehouse_metonym'

    jews = match_post('Pro-Israel Orthodox Jews are among the Jews headed to Albany.')
    assert jews.matched is False
    assert jews.reason == 'hard_negative:albany_statehouse_metonym'

    returned = match_post('The Democratic governor will return to Albany after blasting Trump.')
    assert returned.matched is False
    assert returned.reason == 'hard_negative:albany_statehouse_metonym'

    legislature = match_post(
        'Orthodox Jewish lawmakers will serve in the NY state legislature in Albany.'
    )
    assert legislature.matched is False
    assert legislature.reason == 'hard_negative:albany_statehouse_metonym'

    dc = match_post('From DC to Albany, we’re filling the halls of power with more socialists.')
    assert dc.matched is False
    assert dc.reason == 'hard_negative:albany_statehouse_metonym'

    lark = match_post("I'm headed to Albany this weekend for pizza on Lark Street.")
    assert lark.matched is True

    med = match_post('Heading to Albany Med for an appointment today.')
    assert med.matched is True

    rally = match_post('HOCHUL to join Albany Democrats at Saturday campaign rally.')
    assert rally.matched is True
    assert rally.reason == 'strong_positive'


def test_cowboystate_albany_county_wy_not_ny() -> None:
    """Cowboy State Daily Albany County sheriff cards are Wyoming, not NY."""
    wy = match_post(
        'cowboystatedaily.com/2026/11/03/a... Albany County Sheriff Aaron '
        'Appelhans Wins Reelection Against Outspoken Republican. Appelhans '
        'has won reelection for the second time, defeating Daron Wyatt.'
    )
    assert wy.matched is False
    assert wy.reason == 'entity_other:albany_county_wy'

    ny = match_post('Albany County, NY sheriff deputies responded to a crash on Route 7.')
    assert ny.matched is True


def test_saratoga_summit_news10_source_rogerson_rensco_tonko_recall() -> None:
    """Summit-in-Saratoga Springs, Source: NEWS10, Rogerson/Tedisco/Tonko/rensco keep."""
    summit = match_post(
        "Don't miss the 3rd Annual InUnity Alliance Veterans Summit in "
        "Saratoga Springs on November 10! This year's theme explores veteran wellness."
    )
    assert summit.matched is True
    assert summit.reason == 'strong_positive'

    utah = match_post('Veterans Summit in Saratoga Springs, Utah this weekend')
    assert utah.matched is False
    assert utah.reason == 'hard_negative:saratoga_springs_utah'

    news10 = match_post(
        'Sarah Rogerson declares victory in New York’s 44th Senate District\nSource: NEWS10 ABC'
    )
    assert news10.matched is True
    assert news10.reason == 'strong_positive'

    # National chamber-control Source: NEWS10 must still drop.
    national = match_post(
        'Democrats win control of Senate, House, NBC projects\nSource: NEWS10 ABC'
    )
    assert national.matched is False
    assert national.reason == 'hard_negative:local_tv_albany_national_source'

    rensco = match_post(
        'I spoke too soon, 100% reporting now and she won, hahahah, fuck you rensco maga!'
    )
    assert rensco.matched is True
    assert rensco.reason == 'strong_positive'

    tonko = match_post('We re-elected our house rep, Tonko, by 30 or so points.')
    assert tonko.matched is True
    assert tonko.reason == 'strong_positive'

    tedisco = match_post('Jim Tedisco conceded the 44th Senate District race.')
    assert tedisco.matched is True
    assert tedisco.reason == 'strong_positive'


def test_representation_in_albany_statehouse_precision() -> None:
    """Statewide 'representation in Albany' seat-count metonym drops; civic rescue keeps."""
    statewide = match_post(
        'A new crop of state legislators on the left flank of the party — the '
        'Democratic Socialists of America doubled its representation in Albany — '
        'is eager to hold the governor’s feet to the fire on signature issues '
        'like taxing the rich, expanding childcare and raising the minimum wage.\n'
        '‘We’re in Charge’: What the Blue Wave Means for New York City'
    )
    assert statewide.matched is False
    assert statewide.reason == 'hard_negative:albany_statehouse_metonym'

    rescued = match_post(
        'DSA doubled its representation in Albany Common Council after the Capital Region election.'
    )
    assert rescued.matched is True
    assert rescued.reason == 'strong_positive'


def test_caroline_street_and_saratoga_lake_recall() -> None:
    """Caroline Street + Saratoga Springs and Saratoga Lake keep; UK Caroline drops."""
    caroline = match_post(
        'Not me loling that Elise Stefanik’s replacement looks like the '
        'amalgamation of every Saratoga Springs asshole who gets into a fight '
        'on Caroline Street at 2am.'
    )
    assert caroline.matched is True
    assert caroline.reason == 'strong_positive'

    uk = match_post('Roadworks report for #Shipley: CLOSED: Caroline Street, Crosley Wood Road')
    assert uk.matched is False
    assert uk.reason == 'no_match'

    lake = match_post(
        'A Saratoga Lake home with 101 feet of shoreline and a pool just sold '
        'for $2.38 million. It is the fourth $2M-plus lake home sale this year.'
    )
    assert lake.matched is True
    assert lake.reason == 'strong_positive'

    utah = match_post('Saratoga Lake picnic near Saratoga Springs, Utah this weekend')
    assert utah.matched is False
    assert utah.reason == 'hard_negative:saratoga_springs_utah'


def test_hold_on_albany_and_albany_was_right_metonym_precision() -> None:
    """Statewide hold-on-Albany / Albany-was-right-to metonyms drop; civic rescue keeps."""
    hold = match_post(
        'The New York state legislature is about to be bluer than ever. Democrats '
        'flipped more than a dozen seats around the state, further cementing the '
        "party's hold on Albany."
    )
    assert hold.matched is False
    assert hold.reason == 'hard_negative:albany_statehouse_metonym'

    was_right = match_post(
        'Good. Albany was right right to bar state and local cops from entering '
        'into 287(g) agreements. NY law enforcement agencies have no business '
        "propping up Trump's deportation machine. Sheriffs across the state "
        'must comply with the law.'
    )
    assert was_right.matched is False
    assert was_right.reason == 'hard_negative:albany_statehouse_metonym'

    hold_rescued = match_post(
        "Albany Common Council debated the hold on Albany's parking plan at City Hall."
    )
    assert hold_rescued.matched is True
    assert hold_rescued.reason == 'strong_positive'

    right_rescued = match_post(
        'Albany was right to fund the Lark Street cleanup; Capital Region neighbors cheered.'
    )
    assert right_rescued.matched is True
    assert right_rescued.reason == 'strong_positive'


def test_lansingburgh_neighborhood_recall() -> None:
    """Lansingburgh / #LansingburghNY keep as Cap Region Troy neighborhood cues."""
    hashtag = match_post('Another nice sunset from the foot of 123rd Street in #LansingburghNY.')
    assert hashtag.matched is True
    assert hashtag.reason == 'strong_positive'

    bare = match_post('Lansingburgh block party on 123rd Street this Saturday.')
    assert bare.matched is True
    assert bare.reason == 'strong_positive'


def test_albany_passed_and_albany_years_metonym_precision() -> None:
    """Albany-passed / Albany-years / New York capital metonyms drop; civic rescues keep."""
    passed = match_post(
        'The City Bar joins 40+ organizations urging the Governor to sign the '
        'WiFi for Homeless Act. In June, Albany passed A. 1755 / S. 8026 '
        'requiring every shelter in New York State to have Wi-Fi.'
    )
    assert passed.matched is False
    assert passed.reason == 'hard_negative:albany_statehouse_metonym'

    years = match_post(
        "What Hakeem Jeffries' Albany years reveal about how he'd lead the House. "
        'The moderate Democrat developed a signature style in the New York capital.'
    )
    assert years.matched is False
    assert years.reason == 'hard_negative:albany_statehouse_metonym'

    passed_rescued = match_post(
        'Albany passed a local WiFi ordinance for shelters on Lark Street downtown.'
    )
    assert passed_rescued.matched is True
    assert passed_rescued.reason == 'strong_positive'

    years_rescued = match_post(
        'During his Albany years on the Common Council he fought for downtown housing.'
    )
    assert years_rescued.matched is True
    assert years_rescued.reason == 'strong_positive'


def test_nipper_991_broadway_and_lark_street_recall() -> None:
    """Nipper/991 Broadway landmark and Lark Street corridor keep; Clark Street stays out."""
    nipper = match_post(
        'As discussions heat up over the future of Nipper at 991 Broadway, the fate '
        'of this beloved statue hangs in the balance amid redevelopment proposals.'
    )
    assert nipper.matched is True
    assert nipper.reason == 'strong_positive'

    hashtag = match_post('#AlbanyCityAlbanyCounty commissioners advance the Nipper nomination.')
    assert hashtag.matched is True
    assert hashtag.reason == 'strong_positive'

    lark = match_post(
        "Herbie's Burgers, the local chain that started on Lark Street in Albany, "
        'is expanding with new franchise locations.'
    )
    assert lark.matched is True
    assert lark.reason == 'strong_positive'

    clark = match_post('Road work on Clark Street downtown Chicago this weekend.')
    assert clark.matched is False
    assert clark.reason == 'no_match'


def test_canestrari_acphs_globalfoundries_ny_fabs_recall() -> None:
    """Canestrari / Albany College of Pharmacy / GF NY fabs keep; bare GF stock stays out."""
    canestrari = match_post(
        "I'm deeply saddened by the loss of my dear friend and colleague, former "
        'NYS Assembly Majority Leader Ron Canestrari.'
    )
    assert canestrari.matched is True
    assert canestrari.reason == 'strong_positive'

    ronald = match_post('Former Assembly Majority Leader Ronald Canestrari has died.')
    assert ronald.matched is True
    assert ronald.reason == 'strong_positive'

    acphs = match_post(
        'Albany College of Pharmacy breach: opt-out closed Oct. 16, so claiming '
        'is the only move left.'
    )
    assert acphs.matched is True
    assert acphs.reason == 'strong_positive'

    health = match_post('Albany College of Pharmacy and Health Sciences hosts a campus open house.')
    assert health.matched is True
    assert health.reason == 'strong_positive'

    gf = match_post('GlobalFoundries selected to operate two new semiconductor fabs in New York.')
    assert gf.matched is True
    assert gf.reason == 'strong_positive'

    stock = match_post(
        'GLOBALFOUNDRIES ($GFS) – Insider Purchase • Insider: Jack R Lazar, Director'
    )
    assert stock.matched is False
    assert stock.reason == 'no_match'


def test_albany_surplus_voice_represent_moved_metonym_precision() -> None:
    """Albany surplus / voice / represent / moved-up metonyms drop; civic rescues keep."""
    surplus = match_post(
        "Hochul budget chief swats down tax hike push from Mamdani's DSA allies. "
        "Gov. Kathy Hochul's budget director said Albany has a substantial "
        '$8 billion revenue surplus more than anticipated when the budget was approved.'
    )
    assert surplus.matched is False
    assert surplus.reason == 'hard_negative:albany_statehouse_metonym'

    voice = match_post(
        'Ryan won by 570 votes and makes for one more voice in Albany for '
        'universal health and childcare in NYS.'
    )
    assert voice.matched is False
    assert voice.reason == 'hard_negative:albany_statehouse_metonym'

    represent = match_post(
        'Chris Murray is preparing to represent the East End in Albany with '
        "priorities ranging from community colleges to tax reform. New York's "
        '1st Senate District.'
    )
    assert represent.matched is False
    assert represent.reason == 'hard_negative:albany_statehouse_metonym'

    moved = match_post(
        'This goes back to Tammany Hall which I assumed moved up to Albany, '
        'it did and Hochul is acting.'
    )
    assert moved.matched is False
    assert moved.reason == 'hard_negative:albany_statehouse_metonym'

    voice_rescued = match_post(
        'One more voice in Albany Common Council backed the Lark Street cleanup.'
    )
    assert voice_rescued.matched is True
    assert voice_rescued.reason == 'strong_positive'

    surplus_rescued = match_post(
        'Albany has a substantial budget surplus for Capital Region road repairs '
        'near Empire State Plaza.'
    )
    assert surplus_rescued.matched is True


def test_albany_hochul_binghamton_wire_precision() -> None:
    """Albany/Hochul Binghamton campus wires drop; Cap Region rescue and Siena keep."""
    bare_dash = match_post(
        'ALBANY - Governor Kathy Hochul launched the New York Center for AI '
        'Responsibility and Research at SUNY Binghamton Tuesday.'
    )
    assert bare_dash.matched is False
    assert bare_dash.reason == 'hard_negative:albany_hochul_binghamton'

    dateline = match_post(
        'ALBANY, N.Y. - Governor Kathy Hochul launched the AI center at Binghamton University.'
    )
    assert dateline.matched is False
    assert dateline.reason == 'hard_negative:albany_wire_remote'

    rescued = match_post(
        'ALBANY - Governor Kathy Hochul visited SUNY Binghamton after touring Empire State Plaza.'
    )
    assert rescued.matched is True

    siena = match_post('Siena hosts Binghamton on Nov. 8, 2026 at 4 p.m. ET')
    assert siena.matched is True
    assert siena.reason == 'strong_positive'


def test_albany_law_colonie_based_price_chopper_recall() -> None:
    """Albany Law School / Colonie-based / Price Chopper keep; French colonie stays out."""
    law = match_post(
        'The inaugural Veterans Justice & Advocacy Program cohort has graduated '
        'from Albany Law School!'
    )
    assert law.matched is True
    assert law.reason == 'strong_positive'

    colonie = match_post('Sunmark is moving to add a small Colonie-based credit union.')
    assert colonie.matched is True
    assert colonie.reason == 'colonie_local'

    chopper = match_post(
        'Price Chopper has a ThanksVegan section on its website and three of the '
        'first ten items listed are various gravies.'
    )
    assert chopper.matched is True
    assert chopper.reason == 'strong_positive'

    market = match_post('Market 32 weekly circular is out with turkey deals.')
    assert market.matched is True
    assert market.reason == 'strong_positive'

    french = match_post("L'ancienne colonie britannique rejoint la liste des membres.")
    assert french.matched is False
    assert french.reason == 'bare_colonie'


def test_albany_dems_supermajority_green_wave_state_politics_precision() -> None:
    """Albany Dems supermajority / Green Wave / state-politics metonyms drop."""
    dems = match_post(
        "NYTIMES: Albany Dems' New Supermajority Sets Stage for Showdown With HOCHUL Over Taxes."
    )
    assert dems.matched is False
    assert dems.reason == 'hard_negative:albany_statehouse_metonym'

    green = match_post(
        'Across NY, candidates rode a tide of anger over data centers. '
        'My look at what that might mean for Albany climate politics.',
        alt_text=(
            "Data Centers, Energy Costs Fuel 'Green Wave' to Albany. "
            'At least 15 incoming New York lawmakers campaigned on climate.'
        ),
    )
    assert green.matched is False
    assert green.reason == 'hard_negative:albany_statehouse_metonym'

    curly = match_post(
        'Statewide climate slate.',
        alt_text='Data Centers Fuel \u2018Green Wave\u2019\xa0to Albany for New York lawmakers.',
    )
    assert curly.matched is False
    assert curly.reason == 'hard_negative:albany_statehouse_metonym'

    politics = match_post(
        '3 men in a room: long time followers of Albany and NY state politics '
        'recognize that phrase as an accurate description of how the state '
        'operated under Cuomo.'
    )
    assert politics.matched is False
    assert politics.reason == 'hard_negative:albany_statehouse_metonym'

    # Bare "Albany supermajorities" chamber shorthand (no "Dems" token).
    bare_super = match_post(
        "Democrats' national and Albany supermajorities strengthen their "
        'ability to pursue progressive tax increases despite Governor '
        "Kathy Hochul's veto power."
    )
    assert bare_super.matched is False
    assert bare_super.reason == 'hard_negative:albany_statehouse_metonym'

    dems_rescued = match_post(
        'Albany, NY Dems celebrate local Common Council supermajority downtown.'
    )
    assert dems_rescued.matched is True

    green_rescued = match_post(
        'Green Wave to Albany: Capital Region climate activists march on Empire State Plaza.'
    )
    assert green_rescued.matched is True

    rally = match_post('HOCHUL to join Albany Democrats at Saturday campaign rally.')
    assert rally.matched is True
    assert rally.reason == 'strong_positive'


def test_albany_law_review_stratton_va_rowing_center_recall() -> None:
    """Albany Law Review / Stratton VA / Albany Rowing Center keep; lawmakers stay out."""
    review = match_post(
        'Zachary Kimmel (Stanford Law School) has posted Establishment Clause '
        'Pluralism (Albany Law Review, forthcoming) on SSRN.'
    )
    assert review.matched is True
    assert review.reason == 'strong_positive'

    stratton = match_post(
        'Nurses from Albany Stratton VA are rallying outside the VA on Holland Ave.'
    )
    assert stratton.matched is True
    assert stratton.reason == 'strong_positive'

    stratton_va = match_post('Stratton VA Medical Center nurses rally Friday.')
    assert stratton_va.matched is True
    assert stratton_va.reason == 'strong_positive'

    rowing = match_post(
        'Albany Rowing Center veterans talk of friendship as they prepare to compete.'
    )
    assert rowing.matched is True
    assert rowing.reason == 'strong_positive'

    lawmakers = match_post('Albany lawmakers head to Washington for the hearing.')
    assert not lawmakers.matched
    assert lawmakers.reason == 'hard_negative:albany_statehouse_metonym'


def test_yimby_heastie_mid_hudson_precision() -> None:
    """YIMBY Comes-to-Albany / Heastie bribe / Mid-Hudson station FPs drop; rescues keep."""
    yimby = match_post(
        'My latest brief for the Manhattan Institute: progressive Democratic state '
        'legislators and housing supply.\n'
        'The Left-YIMBY Bargain Comes to Albany. Faced with housing shortages, '
        'many states preempt exclusionary land-use policies. But the New York '
        'State Legislature still lags.'
    )
    assert yimby.matched is False
    assert yimby.reason == 'hard_negative:albany_statehouse_metonym'

    heastie = match_post(
        "ALBANY BRIBE UPDATE: Funds NYS Speaker Carl Heastie's Sports Outings. "
        'New York Assembly Democrats have spent over $1 million on sports since '
        'Carl Heastie became speaker.'
    )
    assert heastie.matched is False
    assert heastie.reason == 'hard_negative:albany_statehouse_metonym'

    mid_hudson = match_post(
        'Train gets in. Then what? Hudson, Rhinecliff, Poughkeepsie, Albany - '
        'Titan Bow Transport coordinates pre-arranged station pickups across '
        'the Catskills and Hudson Valley.'
    )
    assert mid_hudson.matched is False
    assert mid_hudson.reason == 'hard_negative:albany_mid_hudson'

    yimby_rescued = match_post(
        'Bargain Comes to Albany: Capital Region housing activists meet at Empire State Plaza.'
    )
    assert yimby_rescued.matched is True

    heastie_rescued = match_post(
        'Speaker Heastie visits Albany Common Council to discuss Capital Region transit funding.'
    )
    assert heastie_rescued.matched is True

    albany_ny = match_post(
        'Visit Albany, NY and Poughkeepsie this weekend for a Capital Region rail day trip.'
    )
    assert albany_ny.matched is True

    # Bare Albany + Hudson Valley tourism without Mid-Hudson cities still keeps.
    hv = match_post('Explore Albany and the Hudson Valley this fall for leaf peeping.')
    assert hv.matched is True


def test_palace_theatre_tab_albany_recall() -> None:
    """Palace Theatre + Albany / #TAB Albany keep; LA Palace Theatre stays out."""
    palace = match_post(
        'Palace Theatre is hosting TAB tonight and DSO tomorrow, another common '
        'Albany jamband W goes up on the big board.'
    )
    assert palace.matched is True
    assert palace.reason == 'strong_positive'

    tab = match_post(
        '#TAB #pick5 @trey.com  Albany   Magilla Curlews Call Sand Mozambique Drifting'
    )
    assert tab.matched is True
    assert tab.reason == 'strong_positive'

    possessive = match_post(
        "Trey Anastasio Band will perform at Albany's Palace Theatre on Nov. 12."
    )
    assert possessive.matched is True
    assert possessive.reason == 'strong_positive'

    la = match_post('Secret Movie Club Film Festival 2026 at Palace Theatre, dtla. GET TIX.')
    assert la.matched is False
    assert la.reason == 'no_match'


def test_albany_international_equity_not_airport() -> None:
    """AIN equity-research cards drop; Albany International Airport / KALB keep."""
    equity = match_post(
        'Albany International price target raised by $10 at Truist. '
        'Reported Friday via TheFly (subscription required).'
    )
    assert equity.matched is False
    assert equity.reason == 'hard_negative:albany_international_equity'

    airport = match_post('Delayed at Albany International Airport for two hours.')
    assert airport.matched is True
    assert airport.reason == 'strong_positive'

    rescued = match_post(
        'Albany International Airport runway work — not an AIN price target story.'
    )
    assert rescued.matched is True
    assert rescued.reason == 'strong_positive'

    kalb = match_post('KALB -> KCVG night flight from Albany International.')
    assert kalb.matched is True
    assert kalb.reason == 'strong_positive'


def test_saratoga_springs_hashtag_workshop_recall() -> None:
    """Saratoga Springs + workshop keeps even with intervening hashtags."""
    walk = match_post(
        'A recent Saratoga Springs #Walk2Connect workshop focused on the power '
        'of social connection and walking together to train walkability advocates.'
    )
    assert walk.matched is True
    assert walk.reason == 'strong_positive'

    plain = match_post('Saratoga Springs workshop on downtown walkability this Saturday.')
    assert plain.matched is True
    assert plain.reason == 'strong_positive'

    utah = match_post('Workshop in Saratoga Springs, Utah for walkability advocates.')
    assert utah.matched is False
    assert utah.reason == 'hard_negative:saratoga_springs_utah'


def test_wamc_springfield_city_hall_not_capital_region() -> None:
    """WAMC Springfield MA City Hall / Council cards must not keep on bare wamc."""
    hall = match_post("For @wamc.org: I'm at Springfield City Hall! For a City Council meeting!")
    assert hall.matched is False
    assert hall.reason == 'hard_negative:wamc_western_mass'

    council = match_post(
        'For @wamc.org: After a glut of scams, a crypto ATM ban advances to '
        'Springfield City Council.'
    )
    assert council.matched is False
    assert council.reason == 'hard_negative:wamc_western_mass'

    assert match_post('For @wamc.org: Albany Common Council votes tonight.').matched is True


def test_albany_fixed_statehouse_and_hochul_mta_precision() -> None:
    """Albany Fixed statewide policy / Hochul×MTA Albany-watchdog cards drop."""
    fixed = match_post(
        "Opinion: Albany Fixed Half of New York's Renter Tax Credit. "
        "Now It's Time to Finish the Job."
    )
    assert fixed.matched is False
    assert fixed.reason == 'hard_negative:albany_statehouse_metonym'

    mta = match_post(
        'The Hochul administration robbed the MTA of $200 million in bus '
        'operating funds, a bombshell report from an Albany watchdog group shows.',
        alt_text='Raid! Hochul Leaves MTA Holding $200M Bag - Streetsblog New York City',
    )
    assert mta.matched is False
    assert mta.reason == 'hard_negative:hochul_albany_nyc_mta'

    rescued_fixed = match_post(
        'Albany Fixed the Lark Street snow route after Common Council testimony.'
    )
    assert rescued_fixed.matched is True

    rescued_hochul = match_post(
        'Hochul and an Albany watchdog group tour Empire State Plaza transit fixes.'
    )
    assert rescued_hochul.matched is True


def test_knickerbocker_troy_music_hall_wotkyns_recall() -> None:
    """Knickerbocker Arena / Troy Music Hall / Wotkyns keep without event cues."""
    knick = match_post(
        'Watch Jerry Garcia Band November 1991 at The Knick in Albany. '
        'Performance at The Knickerbocker Arena.'
    )
    assert knick.matched is True
    assert knick.reason == 'strong_positive'

    hall = match_post(
        'Don McLean stop at Troy Savings Bank Music Hall Saturday, Nov. 14 was bittersweet.'
    )
    assert hall.matched is True
    assert hall.reason == 'strong_positive'

    wotkyns = match_post(
        "The SECRET History of Troy's Vail's & Wotkyns' Blocks (Forgotten 1860s SYNAGOGUES)."
    )
    assert wotkyns.matched is True
    assert wotkyns.reason == 'strong_positive'

    # NYC medical drama shorthand without Albany must stay out.
    bare_knick = match_post('Rewatching The Knick this weekend.')
    assert bare_knick.matched is False


def test_bethlehem_pa_planning_commission_not_town_board() -> None:
    """Bethlehem PA Planning Commission / WFMZ cards must not keep as NY town civic."""
    pa = match_post(
        'Plans for second two-story data center in Bethlehem go under the microscope',
        alt_text=(
            'Plans for second two-story data center in Bethlehem go under the microscope '
            'Less than a week after plans for a two-story data center were approved by the '
            'Bethlehem Planning Commission, the review process is beginning for another '
            'double-decker proposal in the city.'
        ),
    )
    assert pa.matched is False
    assert pa.reason == 'hard_negative:bethlehem_pa'

    lehigh = match_post(
        'Bethlehem Planning Commission approved a data center in the Lehigh Valley.'
    )
    assert lehigh.matched is False
    assert lehigh.reason == 'hard_negative:bethlehem_pa'

    assert match_post('Town of Bethlehem board meeting tonight on Delaware Ave.').matched is True
    assert match_post('Bethlehem Planning Board hearing on Delaware Ave tonight.').matched is True
    assert match_post('Bethlehem Public Library hosts author night.').matched is True


def test_unity_house_troy_and_capital_region_url_recall() -> None:
    """Unity House Troy / teaching kitchen and capital-region URL slugs keep."""
    unity = match_post(
        'Unity House in Troy is working to open a pizza restaurant called '
        'A Nun and Two Friars. It will serve as a teaching kitchen for students.'
    )
    assert unity.matched is True
    assert unity.reason == 'strong_positive'

    friars = match_post(
        'A Nun and Two Friars prepares for its debut as a Unity House teaching kitchen.'
    )
    assert friars.matched is True
    assert friars.reason == 'strong_positive'

    url = match_post(
        'National Hunger & Homelessness Awareness Week reminds us of food insecurity. '
        'https://wnyt.com/top-stories/where-to-find-help-with-thanksgiving-meals-in-the-capital-region/'
    )
    assert url.matched is True
    assert url.reason == 'strong_positive'


def test_buffalo_to_albany_remote_and_albany_services_settlement_precision() -> None:
    """Buffalo-to-Albany WNY/CNY spans and Albany Services/Alba AG cards drop."""
    syracuse = match_post(
        'An ICE plan to detain women in a tent ignites protest in Syracuse. '
        'Democrats from Buffalo to Albany are demanding answers about the '
        'planned $17 million facility in Western NY.'
    )
    assert syracuse.matched is False
    assert syracuse.reason == 'hard_negative:albany_buffalo_to_albany_remote'

    western = match_post('Democrats from Buffalo to Albany denounce a Western NY detention plan.')
    assert western.matched is False
    assert western.reason == 'hard_negative:albany_buffalo_to_albany_remote'

    # Opposite direction (Erie Canal) and Cap Region destination travel keep.
    erie = match_post(
        'Ian Mackay is traveling 351 miles in his wheelchair along the Erie Canal '
        'from Albany to Buffalo to highlight accessibility.'
    )
    assert erie.matched is True

    plaza = match_post('Driving from Buffalo to Albany for a show at Empire State Plaza.')
    assert plaza.matched is True

    alba = match_post(
        'New York. Albany Services Settlement\n'
        'Alba Services silenced injured workers, manipulated insurance costs, '
        'and failed to address harassment. My office is delivering $1.4 million '
        'to workers harmed by Alba.'
    )
    assert alba.matched is False
    assert alba.reason == 'hard_negative:albany_statehouse_metonym'

    bare = match_post('New York. Albany Services Settlement')
    assert bare.matched is False
    assert bare.reason == 'hard_negative:albany_statehouse_metonym'

    rescued = match_post(
        'Albany Common Council reviews Albany Services Settlement funds for downtown nonprofits.'
    )
    assert rescued.matched is True


def test_saratoga_coworking_and_wolf_road_colonie_recall() -> None:
    """Saratoga coworking and Wolf Road×Colonie retail cards keep without ', NY'."""
    palette = match_post(
        'Palette to close Saratoga coworking space. Founder Catherine Hover is '
        'transitioning to a regional membership model.'
    )
    assert palette.matched is True
    assert palette.reason == 'strong_positive'

    springs = match_post('Closing our Saratoga Springs coworking location next month.')
    assert springs.matched is True
    assert springs.reason == 'strong_positive'

    # Utah Saratoga Springs must still drop.
    utah = match_post('Saratoga Springs UT coworking space opens near Utah Lake')
    assert utah.matched is False

    wolf = match_post(
        'Status uncertain for Don Tequila Mexican Cantina on Wolf Road\n'
        'COLONIE — The restaurant has been closed for more than three weeks.'
    )
    assert wolf.matched is True
    assert wolf.reason == 'colonie_local'

    retail = match_post('New shop opening on Wolf Road in Colonie this spring.')
    assert retail.matched is True
    assert retail.reason == 'colonie_local'


def test_times_union_aggregator_source_not_local() -> None:
    """Source: Times Union under statewide copy must drop; Cap Region body keeps."""
    statewide = match_post(
        "NY faces statewide electricity shortage and has nation's oldest grid\n"
        'Source: Times Union\n'
        'share.newsbreak.com/k7b77kho'
    )
    assert statewide.matched is False
    assert statewide.reason == 'hard_negative:times_union_aggregator_source'

    # Cap Region body after the source line still keeps.
    lark = match_post('Fire crews on Lark Street overnight.\nSource: Times Union')
    assert lark.matched is True
    assert lark.reason == 'strong_positive'

    # Bare Times Union masthead without Source: is unchanged.
    masthead = match_post('Times Union coverage of the weekend storm')
    assert masthead.matched is True
    assert masthead.reason == 'strong_positive'


def test_central_ave_albany_and_colonie_company_recall() -> None:
    """Central Ave×Albany and Colonie company/CEO keep; bare Central Ave stays out."""
    road_diet = match_post("They're putting a road diet in on Central Ave in Albany!!!! Ahhhh!!!!")
    assert road_diet.matched is True
    assert road_diet.reason == 'strong_positive'

    company = match_post("It's been a big year for Gabriel Stacy and his Colonie company.")
    assert company.matched is True
    assert company.reason == 'colonie_local'

    ceo = match_post(
        "Colonie CEO's acquisition strategy: Don't rush. "
        "It's been a big year for Gabriel Stacy and his Colonie company."
    )
    assert ceo.matched is True
    assert ceo.reason == 'colonie_local'

    # Bare Central Avenue without Albany must still drop (Hackensack / LI).
    bare = match_post(
        'Please attend the forum on Thursday at Logan Family Life Center, '
        '274 Central Avenue, Hackensack.'
    )
    assert bare.matched is False


def test_albany_usny_imprint_and_columbia_county_albany_rensselaer() -> None:
    """USNY bibliographic imprint and Columbia County×Albany-Rensselaer drop."""
    imprint = match_post(
        'Wild flowers of New York.\nAlbany, University of the State of New York, 1918.\n\n[Source]'
    )
    assert imprint.matched is False
    assert imprint.reason == 'hard_negative:albany_usny_imprint'

    bare = match_post('Albany, University of the State of New York, 1918.')
    assert bare.matched is False
    assert bare.reason == 'hard_negative:albany_usny_imprint'

    # Cap Region civic rescue still keeps.
    lark = match_post(
        'Albany, University of the State of New York, 1918 exhibit opens on Lark Street.'
    )
    assert lark.matched is True
    assert lark.reason == 'strong_positive'

    hudson = match_post(
        'Hudson\n'
        'Hudson, NY (Columbia County)\n'
        'Owner: Amtrak\n'
        'Trains Today:\n'
        'Amtrak\n'
        '7 to Albany-Rensselaer, NY\n'
        '13 to New York, NY\n'
        'Local Transit?: Columbia County Public Transit'
    )
    assert hudson.matched is False
    assert hudson.reason == 'hard_negative:columbia_county_albany_rensselaer'

    # Cap Region Albany-Rensselaer station cards still keep.
    station = match_post('Albany-Rensselaer Amtrak station is busy today.')
    assert station.matched is True
    assert station.reason == 'multi_local_places'

    rescued = match_post('Columbia County tourists rode Albany-Rensselaer then walked Lark Street.')
    assert rescued.matched is True
    assert rescued.reason == 'strong_positive'


def test_saratoga_springs_farmers_market_and_filming_recall() -> None:
    """Saratoga Springs farmers' market / filming cards keep without ', NY'."""
    farmers = match_post(
        "I once saw Bill Belichick at the Saratoga Springs farmers' market, "
        'but then my husband corrected me that that was Bill Parcells.'
    )
    assert farmers.matched is True
    assert farmers.reason == 'strong_positive'

    filming = match_post(
        'Back in the 80s. I saw Christy McNichol outside a movie theater '
        'waiting for her ride. She was filming a move in Saratoga Springs.'
    )
    assert filming.matched is True
    assert filming.reason == 'strong_positive'

    # Utah Saratoga Springs must still drop.
    utah = match_post("Saratoga Springs UT farmers' market near Utah Lake")
    assert utah.matched is False


def test_albany_charges_and_tonko_seec_national_precision() -> None:
    """Capital-court Albany Charges and national SEEC Tonko roster drops."""
    charges = match_post(
        'New York Real Estate Broker License Case Brings Two Albany Charges\n\n'
        'Prosecutors allege the Bronx broker gave false answers on a renewal. '
        'The charges are separate from earlier cases.'
    )
    assert charges.matched is False
    assert charges.reason == 'hard_negative:albany_statehouse_metonym'

    bare = match_post('New York Real Estate Broker License Case Brings Two Albany Charges')
    assert bare.matched is False
    assert bare.reason == 'hard_negative:albany_statehouse_metonym'

    # City-as-actor / Cap Region civic rescues still keep.
    lark = match_post('Albany police announce charges in Lark Street robbery')
    assert lark.matched is True
    assert lark.reason == 'strong_positive'

    rescued = match_post(
        'Two Albany Charges filed after a Lark Street robbery; Common Council briefed.'
    )
    assert rescued.matched is True

    tonko = match_post(
        'My Representative, Don Beyer, joined this House group, SEEC, in opposing BAAJA.',
        alt_text=(
            'SEEC Statement on the Bipartisan American Affordability and Jobs Act '
            'Washington, D.C. – The leaders of the House Sustainable Energy and '
            'Environment Coalition (SEEC), including Co-Chairs Reps. Doris Matsui, '
            'Mike Quigley, and Paul Tonko and Vice Chairs Reps. Don Beyer.'
        ),
    )
    assert tonko.matched is False
    assert tonko.reason == 'hard_negative:tonko_seec_national'

    # Bare Tonko reelect and Cap Region Tonko still keep.
    reelect = match_post('We re-elected our house rep, Tonko, by 30 or so points.')
    assert reelect.matched is True
    assert reelect.reason == 'strong_positive'

    local = match_post(
        'Proud to be in Schenectady today with Congressman Paul Tonko '
        'for the grocery groundbreaking.'
    )
    assert local.matched is True


def test_price_chopper_offregion_and_vincent_precision() -> None:
    """Utica / Vincent Price Chopper drop; Cap Region Price Chopper / Market 32 keep."""
    utica = match_post(
        'A man was arrested after police responded to a shoplifting complaint '
        'at the South Utica Price Chopper.',
        alt_text='Shoplifting Complaint in Utica Leads to Arrest',
    )
    assert utica.matched is False
    assert utica.reason == 'hard_negative:price_chopper_offregion'

    syracuse = match_post('Line out the door at the Syracuse Price Chopper this morning.')
    assert syracuse.matched is False
    assert syracuse.reason == 'hard_negative:price_chopper_offregion'

    vincent = match_post(
        '@brianfauteux.bsky.social',
        alt_text='Vincent Price Chopper (@brianfauteux): "This famously stops after college".',
    )
    assert vincent.matched is False

    chain = match_post(
        'Price Chopper has a ThanksVegan section on its website and three of the '
        'first ten items listed are various gravies.'
    )
    assert chain.matched is True
    assert chain.reason == 'strong_positive'

    albany = match_post('Stopped at the Price Chopper on Central Ave in Albany.')
    assert albany.matched is True

    market = match_post('waiting for the bus behind market 32')
    assert market.matched is True
    assert market.reason == 'strong_positive'


def test_culture_of_albany_and_call_on_albany_statehouse_precision() -> None:
    """Culture of Albany / Call on Albany statewide metonyms drop; civic rescues keep."""
    culture = match_post(
        'This article is hilarious.',
        alt_text=(
            'How Kathy Hochul learned to ditch cooperation and embrace power. '
            'The governor wanted to change the culture of Albany. It changed her instead.'
        ),
    )
    assert culture.matched is False
    assert culture.reason == 'hard_negative:albany_statehouse_metonym'

    call_on = match_post(
        'With Thanksgiving Approaching, Antipoverty Groups Call on Albany to '
        'Replace Stolen SNAP Benefits',
        alt_text=(
            'Card fraud leaves New Yorkers high and dry on the grocery line. '
            'The state has yet to step in since the federal government bowed out.'
        ),
    )
    assert call_on.matched is False
    assert call_on.reason == 'hard_negative:albany_statehouse_metonym'

    rescued_culture = match_post(
        'Locals want to change the culture of Albany nightlife on Lark Street.'
    )
    assert rescued_culture.matched is True

    rescued_call = match_post(
        'Neighbors Call on Albany Common Council to fund Lark Street snow routes.'
    )
    assert rescued_call.matched is True


def test_hangar_on_the_hudson_recall() -> None:
    """Hangar on the Hudson venue cards keep without Troy / , NY."""
    hangar = match_post(
        'radioradiox.com/2026/11/23/s...',
        alt_text='Staff! @ Hangar on the Hudson, 11/21/2026 | RadioRadioX & The Xperience Monthly',
    )
    assert hangar.matched is True
    assert hangar.reason == 'strong_positive'

    bare = match_post('Show tonight at Hangar on the Hudson')
    assert bare.matched is True
    assert bare.reason == 'strong_positive'


def test_fingerpaint_cosplay_rensselaer_anglers_recall() -> None:
    """2026-11-23 audit FNs: Spa City agency/cosplay, Rensselaer waterfront, Anglers."""
    fingerpaint = match_post(
        'Ed Mitzen, who founded the marketing agency Fingerpaint in Saratoga Springs, '
        'has now Superfan Health, a new agency that helps healthcare brands partner '
        'with sports teams and leagues.'
    )
    assert fingerpaint.matched is True
    assert fingerpaint.reason == 'strong_positive'

    cosplay = match_post(
        "Don't pack up that Comic-Con cosplay just yet! Mark your calendars, because "
        'November 30th is Cosplay Night Out hosted by Saratoga Cosplay Events!'
    )
    assert cosplay.matched is True
    assert cosplay.reason == 'strong_positive'

    rensselaer = match_post(
        'From the outside, the former run-down mill in Rensselaer appears ready to '
        'welcome the first tenants to the 72 market-rate apartments that now fill '
        'the complex, but the project still faces a hurdle.'
    )
    assert rensselaer.matched is True
    assert rensselaer.reason == 'strong_positive'

    waterfront = match_post('Rensselaer waterfront apartments nearly complete')
    assert waterfront.matched is True
    assert waterfront.reason == 'strong_positive'

    anglers = match_post(
        'Used to run into him at the anglers In queensbury back in the day '
        'he was famous to us for helping out distressed youth as much as countdown'
    )
    assert anglers.matched is True
    assert anglers.reason == 'strong_positive'

    # Off-region counterparts still drop.
    assert match_post('My ponysona has dark blue fingerpaint blue fur.').matched is False
    utah = match_post('She founded a marketing agency in Saratoga Springs UT near Utah Lake.')
    assert utah.matched is False
    indiana = match_post('New mill apartments open in Rensselaer, Indiana downtown.')
    assert indiana.matched is False
    uk = match_post('Dinner at the anglers in Queensbury, West Yorkshire.')
    assert uk.matched is False
    assert uk.reason == 'hard_negative:queensbury_uk'


def test_edmonton_capital_region_weld_off_precision() -> None:
    """CTV Edmonton capital-region weld-off cards drop; NY Capital Region keeps."""
    edmonton = match_post(
        'High schoolers compete in welding competition',
        alt_text=(
            'Students from five school districts in the capital region participated '
            'in the fourth annual River City Weld Off on Tuesday at the '
            'Boilermakers Union Hall.'
        ),
        author_handle='ctvnewsedmonton.bsky.social',
    )
    assert edmonton.matched is False
    assert edmonton.reason == 'hard_negative:alberta_capital_region'

    weld = match_post(
        'Capital region students compete at River City Weld Off',
        alt_text='Fourth annual River City Weld Off at the Boilermakers Union Hall.',
    )
    assert weld.matched is False
    assert weld.reason == 'hard_negative:alberta_capital_region'

    ny = match_post('Capital Region high schoolers compete in a welding contest in Albany.')
    assert ny.matched is True


def test_hochul_leaving_albany_carnegie_and_halt_prisons_precision() -> None:
    """Hochul×Carnegie Hall / HALT Act Albany dateline drop; civic rescues keep."""
    carnegie = match_post(
        'Hochul plans Jan. 8 inauguration at Carnegie Hall',
        alt_text=(
            'The governor is leaving Albany behind for a two-day, two-event big '
            'money fundraising extravaganza in Manhattan to kick off her second '
            'full term.'
        ),
    )
    assert carnegie.matched is False
    assert carnegie.reason in {
        'hard_negative:albany_statehouse_metonym',
        'hard_negative:hochul_albany_nyc_mta',
    }

    halt = match_post(
        "'Intentional failure': Report suggests NY prisons & jails are violating "
        'solitary confinement law',
        alt_text=(
            'ALBANY, N.Y. (WTEN) – A new report from the Cardozo Civil Rights '
            'Clinic suggests that New York State prisons and jails are not '
            'following the five-year-old HALT Act.'
        ),
    )
    assert halt.matched is False
    assert halt.reason == 'hard_negative:albany_wire_statewide_prisons'

    rescued = match_post('Hochul visited Lark Street in Albany ahead of the inauguration.')
    assert rescued.matched is True

    local_halt = match_post(
        'ALBANY, N.Y. — Advocates rallied at Empire State Plaza over HALT Act '
        'enforcement at local facilities.'
    )
    assert local_halt.matched is True


def test_saratoga_park_suny_empire_latham_south_broadway_recall() -> None:
    """2026-11-25 audit FNs: National Park short form, SUNY Empire, Latham, Broadway."""
    park = match_post(
        "This year's final driving trip on the tour road at Saratoga National Park "
        'before it closes on 12/1.'
    )
    assert park.matched is True
    assert park.reason == 'strong_positive'

    historical = match_post('Walk the ground today at Saratoga National Historical Park.')
    assert historical.matched is True

    suny = match_post(
        'SUNY Empire offering virtual food pantry to students.',
        alt_text=(
            'SUNY Empire offering virtual food pantry to students. '
            'SARATOGA SPRINGS — SUNY’s online university has just as many hungry '
            'students as the brick-and-mortar colleges.'
        ),
    )
    assert suny.matched is True
    assert suny.reason == 'strong_positive'

    # Empire 8 / SUNY Poly Utica must not keep via the SUNY Empire cue alone.
    empire8 = match_post('Local Sports: Utica and SUNY Poly Share Empire 8 Hoops Honor')
    assert empire8.matched is False

    latham = match_post(
        'An office building in Latham will become the new district office for an '
        'insurance company.',
        alt_text=(
            'Latham office building sold for $1.13M An office building in Latham '
            'will become the new district office for an insurance company.'
        ),
    )
    assert latham.matched is True
    assert latham.reason == 'strong_positive'

    broadway = match_post(
        'Said one of the developers of the plan for a site near South Broadway: '
        '"It\'s a small project, but it would be a good one."',
        alt_text=(
            'Developers want to build 12-unit apartment building in Saratoga '
            'Said one of the developers of the plan for a site near South Broadway.'
        ),
    )
    assert broadway.matched is True
    assert broadway.reason == 'strong_positive'

    utah = match_post(
        'Developers want to build a 12-unit apartment building in Saratoga Springs',
        alt_text='Saratoga Springs, Utah planning commission near Redwood Road',
        author_handle='abc4utah.bsky.social',
    )
    assert utah.matched is False
    assert utah.reason == 'hard_negative:saratoga_springs_utah'


def test_holding_albany_accountable_and_third_department_precision() -> None:
    """2026-11-26 audit FPs: NYS Focus tagline and Third Department venue wires."""
    nysfocus = match_post(
        'nysfocus.com',
        alt_text=(
            "New York Focus New York's only statewide nonprofit newsroom "
            'dedicated to holding Albany accountable.'
        ),
    )
    assert nysfocus.matched is False
    assert nysfocus.reason == 'hard_negative:albany_statehouse_metonym'

    ai_event = match_post(
        'Tech Lessons: AI in Schools — a timely discussion with the NYS Senate.',
        alt_text=(
            "Tech Lessons: AI in Schools New York's only statewide nonprofit "
            'newsroom dedicated to holding Albany accountable.'
        ),
    )
    assert ai_event.matched is False
    assert ai_event.reason == 'hard_negative:albany_statehouse_metonym'

    third = match_post(
        'Favored Trump prosecutor out of options with court as he loses bid to hide misconduct',
        alt_text=(
            "John Sarcone, President Donald Trump's choice to run federal "
            'prosecutions in upstate New York, lost his last two requests to a '
            'state appeals court. Appellate Division, Third Department in Albany '
            'denied Sarcone permission to appeal.'
        ),
    )
    assert third.matched is False
    assert third.reason == 'hard_negative:albany_statehouse_metonym'

    rescued = match_post('Holding Albany accountable starts with a rally on Lark Street tonight.')
    assert rescued.matched is True


def test_galleria7_dotty_lou_saratoga_comic_con_recall() -> None:
    """2026-11-26 audit FNs: Galleria 7 / Dotty Lou's BBQ Latham, Saratoga Comic Con."""
    dotty = match_post(
        "Dotty Lou's BBQ has opened a full restaurant in Latham, just across the "
        'lot from Galleria 7, where it has been operating since 2024.',
        alt_text="Dotty Lou's BBQ opens restaurant in Latham",
    )
    assert dotty.matched is True
    assert dotty.reason == 'strong_positive'

    galleria = match_post('Grab lunch at Galleria 7 before the evening show.')
    assert galleria.matched is True
    assert galleria.reason == 'strong_positive'

    comic = match_post(
        'At the VERY end of the LAST day of Saratoga Comic Con, I was holding ten autographed DVDs.'
    )
    assert comic.matched is True
    assert comic.reason == 'strong_positive'

    # Off-region Latham & Watkins must not keep via the new Latham retail cues.
    watkins = match_post(
        "Leading Capital Markets and M&A Partners Strengthen Latham & Watkins' Hong Kong Office"
    )
    assert watkins.matched is False


def test_stewart_cousins_albany_statehouse_and_price_chopper_kc_precision() -> None:
    """2026-11-28 audit FPs: Stewart-Cousins capital-venue wires; Price Chopper KC."""
    barriers = match_post(
        "New York's political landscape is shifting after the death of Senate "
        'Majority Leader Andrea Stewart-Cousins, a trailblazing lawmaker who '
        'broke barriers in Albany and led Democrats through years of sweeping '
        'legislative change.'
    )
    assert barriers.matched is False
    assert barriers.reason in {
        'hard_negative:albany_wire_stewart_cousins',
        'hard_negative:albany_statehouse_metonym',
    }

    conference = match_post(
        'State Senate Majority Leader Andrea Stewart-Cousins has died - Gothamist',
        alt_text=('She was the first Black woman to lead a legislative conference in Albany.'),
    )
    assert conference.matched is False
    assert conference.reason in {
        'hard_negative:albany_wire_stewart_cousins',
        'hard_negative:albany_statehouse_metonym',
    }

    chamber = match_post(
        'New York Senate Majority Leader Andrea Stewart-Cousins Dies at 76\n\n'
        'Andrea Stewart-Cousins in the Senate chamber in Albany, January 6, 2021.'
    )
    assert chamber.matched is False
    assert chamber.reason in {
        'hard_negative:albany_wire_stewart_cousins',
        'hard_negative:albany_statehouse_metonym',
    }

    ap_wire = match_post(
        'ALBANY, New York — Democratic state Senate Majority Leader Andrea '
        'Stewart-Cousins, one of the highest-ranking Black women in New York '
        'state history, died Thursday evening, state officials announced Friday.'
    )
    assert ap_wire.matched is False
    assert ap_wire.reason == 'hard_negative:albany_wire_stewart_cousins'

    # Cap Region paper masthead / plaza rescues still keep.
    times_union = match_post(
        'N.Y. Senate Majority Leader Andrea Stewart-Cousins dies at 76, weeks '
        'after reelection - Times Union'
    )
    assert times_union.matched is True
    assert times_union.reason == 'strong_positive'

    plaza = match_post(
        'ALBANY, N.Y. — Mourners gathered at Empire State Plaza after Andrea Stewart-Cousins died.'
    )
    assert plaza.matched is True

    lark = match_post('Neighbors broke barriers in Albany nightlife on Lark Street.')
    assert lark.matched is True

    kc = match_post(
        'Price Chopper(KC area) has a deal through Sunday where you can purchase '
        '$100 gift card for $85.'
    )
    assert kc.matched is False
    assert kc.reason == 'hard_negative:price_chopper_offregion'

    local_pc = match_post(
        'I need to call price chopper pharmacy to leave a compliment because a '
        'concerned pharmacist solved my insulin issue.'
    )
    assert local_pc.matched is True
    assert local_pc.reason == 'strong_positive'


def test_stewart_cousins_mourn_and_bring_with_us_albany_precision() -> None:
    """2026-11-29 audit FP: Staten Island mourn cards + bring-with-us metonym."""
    mourn = match_post(
        '“She made each and every one of us a better senator and ensured she '
        'gave space for the unique perspectives we bring with us to Albany.”',
        alt_text=(
            '‘Tough without being coarse’: Staten Island leaders mourn '
            'trailblazing N.Y. Senate titan Andrea Stewart-Cousins'
        ),
    )
    assert mourn.matched is False
    assert mourn.reason in {
        'hard_negative:albany_wire_stewart_cousins',
        'hard_negative:albany_statehouse_metonym',
    }

    bring = match_post(
        'Our conference members bring with us to Albany the unique perspectives of our districts.'
    )
    assert bring.matched is False
    assert bring.reason == 'hard_negative:albany_statehouse_metonym'

    plaza = match_post(
        'ALBANY, N.Y. — Mourners gathered at Empire State Plaza after Andrea Stewart-Cousins died.'
    )
    assert plaza.matched is True

    lark = match_post('Neighbors bring with us to Albany nightlife friends on Lark Street.')
    assert lark.matched is True


def test_saratoga_springs_pa_corridor_and_kalb_acars_recall() -> None:
    """2026-11-29 audit FNs: Scranton/Bucknell Spa City routes; KALB ACARS."""
    scranton = match_post(
        'did the longest EV road trip yet in the Kona. conditions were pretty '
        'bad: winter temps, some rain, somewhat remote route (Scranton to '
        'Saratoga Springs). the car also has mediocre range'
    )
    assert scranton.matched is True
    assert scranton.reason == 'strong_positive'

    bucknell = match_post(
        "I've run almost that same route a bunch in my Rivian, Saratoga springs "
        'to Bucknell in Lewisburg PA. Plenty of fast charger options even in '
        'the remote stretches.'
    )
    assert bucknell.matched is True
    assert bucknell.reason == 'strong_positive'

    # Boston↔Spa City travelogue about a Massachusetts town stays dropped.
    islands = match_post(
        'Northfield lies on both sides of the Connecticut River in far northern '
        'of Massachusetts, a rural small town surrounded by hiking trails.',
        alt_text=(
            'Between Boston And Saratoga Springs Is A Charming East Coast Town '
            'With River Fun, Craft Brews, And Trails'
        ),
    )
    assert islands.matched is False
    assert islands.reason == 'ambiguous_no_context:saratoga springs'

    kalb = match_post(
        'Air to Ground Message:\n\n'
        'Hi XXXXXX rides going up to kalb have been pretty bad FL 310 and up '
        'higher. Can you pls plan us below so that we have the fuel to stay '
        'low or climb high thanks\n\n'
        'Area: Philadelphia, PA, USA\n'
        'Type: Airbus A319'
    )
    assert kalb.matched is True
    assert kalb.reason == 'strong_positive'

    kalb_tv = match_post(
        'KALB News at 6: Alexandria city council approved the budget tonight in Louisiana.'
    )
    assert kalb_tv.matched is False

    german = match_post('Schönes Kalb!')
    assert german.matched is False


def test_divided_albany_statehouse_and_a_new_albany_research_precision() -> None:
    """2026-12-01 audit: divided-Albany Senate cards drop; NY Creates a-new-Albany keeps."""
    divided = match_post(
        "After winning full control of the state gov't in 2018, NY Dems were debating "
        'whether to push forward or to moderate.',
        alt_text=(
            'Andrea Stewart-Cousins Remade the Fractious NY State Senate The '
            'history-making majority leader, first woman and Black woman to lead '
            'the New York State Senate, united Democrats in a divided Albany.'
        ),
    )
    assert not divided.matched
    assert divided.reason == 'hard_negative:albany_statehouse_metonym'

    nys_focus = match_post(
        'The history-making majority leader was “made of love and steel,” '
        'people who worked with her said.',
        alt_text=(
            'Andrea Stewart-Cousins Remade the Fractious New York State Senate '
            'The history-making majority leader, first woman and Black woman to '
            'lead the New York State Senate, united Democrats in a divided Albany.'
        ),
    )
    assert not nys_focus.matched
    assert nys_focus.reason == 'hard_negative:albany_statehouse_metonym'

    # Cap Region civic rescues still keep.
    plaza = match_post('Mourners filled a divided Albany crowd at Empire State Plaza.')
    assert plaza.matched
    council = match_post('A divided Albany Common Council voted on the tax rate.')
    assert council.matched

    creates = match_post(
        'NY Creates Opens Albany High NA EUV Center and Runs First Wafers\n\n'
        'New York says a new Albany research tool has exposed its first wafers. '
        'The opening starts research work, not mass production.'
    )
    assert creates.matched
    assert creates.reason == 'albany_with_ny_context'

    # True New Albany IN/MS gates stay closed.
    assert not match_post('Weekend plans in New Albany, Indiana.').matched
    assert not match_post(
        'Starting to think we should imprison all New Albany CEOs until we '
        'figure out what’s going on.'
    ).matched
    bus = match_post(
        "Could the Empire State Plaza play host to Albany's next bus terminal?",
        alt_text="State Says 'Not So Fast' On New Albany Bus Station - Streetsblog Empire State",
    )
    assert bus.matched


def test_spac_opening_for_and_saratoga_mineral_spa_recall() -> None:
    """2026-11-30 audit FNs: SPAC opening-for lore; Spa City mineral-water history."""
    opener = match_post('I was there.\nMy first show was SPAC opening for Santana in 92 though.')
    assert opener.matched is True
    assert opener.reason == 'strong_positive'

    bare_opener = match_post('SPAC opening for Santana in 92')
    assert bare_opener.matched is True
    assert bare_opener.reason == 'strong_positive'

    # Blank-check / IPO "SPAC opening" without "opening for" still drops.
    ipo = match_post('SPAC opening IPO roadshow next week')
    assert ipo.matched is False
    blank = match_post('The blank-check SPAC merger closed this week after the shareholder vote.')
    assert blank.matched is False

    spa = match_post(
        "Yes! There's a second-hand association. Saratoga Springs had a Spa "
        '(named for the Belgian springs) that also served sparkling and '
        'mineral water & businesses wanted to be associated with healthful '
        'soda fountains!'
    )
    assert spa.matched is True
    assert spa.reason == 'strong_positive'

    utah = match_post('Saratoga Springs UT mineral water spa opens near Utah Lake')
    assert utah.matched is False
    disney = match_post('We are staying at Saratoga Springs, and going to Epcot')
    assert disney.matched is False


def test_albany_nanotech_nanofab_reflection_recall() -> None:
    """2026-12-02 audit FN: Albany NanoTech / NanoFab Reflection without , NY."""
    nanotech = match_post(
        "One of the world's most advanced machines — dedicated to making some "
        'of the smallest devices — has been switched on at Albany NanoTech.',
        alt_text=(
            "New chipmaking tool hits 'first light' at $614M NanoFab Reflection "
            "One of the world's most advanced machines — dedicated to making "
            'some of the smallest devices — has been switched on at Albany NanoTech.'
        ),
    )
    assert nanotech.matched
    assert nanotech.reason == 'strong_positive'

    bare = match_post('switched on at Albany NanoTech.')
    assert bare.matched
    assert bare.reason == 'strong_positive'

    reflection = match_post(
        'First light at NanoFab Reflection starts wafer runs this week.',
    )
    assert reflection.matched
    assert reflection.reason == 'strong_positive'

    # Bare Albany without NanoTech / NanoFab still drops.
    bare_albany = match_post('Big news out of Albany today.')
    assert not bare_albany.matched


def test_albany_lawmakers_statehouse_and_saratoga_housing_complex_precision() -> None:
    """2026-12-03 audit: Albany lawmakers metonym drops; Spa City housing CRE keeps."""
    lawmakers = match_post(
        'ZOOM TONIGHT, 8pm - to Protect Medical Freedom in New York',
        alt_text=(
            'ZOOM TONIGHT, 8pm - to Protect Medical Freedom in New York '
            'Will Albany Lawmakers Target Adults in 2027?'
        ),
    )
    assert not lawmakers.matched
    assert lawmakers.reason == 'hard_negative:albany_statehouse_metonym'

    bare = match_post('Will Albany Lawmakers Target Adults in 2027?')
    assert not bare.matched
    assert bare.reason == 'hard_negative:albany_statehouse_metonym'

    # Cap Region civic rescues still keep.
    lark = match_post('Albany lawmakers fund Lark Street snow clearing tonight.')
    assert lark.matched
    council = match_post('Albany lawmakers and the Common Council debated the tax rate.')
    assert council.matched

    housing = match_post(
        'A developer of affordable housing expects construction to start soon '
        'on a 50-unit complex in Saratoga Springs.',
        alt_text=(
            'Construction to start on Saratoga apartments A developer of '
            'affordable housing expects construction to start soon on a '
            '50-unit complex in Saratoga Springs.'
        ),
    )
    assert housing.matched
    assert housing.reason == 'strong_positive'

    complex_only = match_post('Construction starts soon on a 50-unit complex in Saratoga Springs.')
    assert complex_only.matched
    assert complex_only.reason == 'strong_positive'

    # Utah / Disney Spa City gates stay closed.
    utah = match_post('New apartments open in Saratoga Springs, Utah near Utah Lake.')
    assert not utah.matched
    disney = match_post(
        "Equestrian-Themed Holiday Decorations Arrive at Disney's Saratoga Springs Resort & Spa"
    )
    assert not disney.matched


def test_fight_to_albany_and_nyc_albany_launch_precision() -> None:
    """2026-12-04 audit: capital-lobbying / dual-city launch metonyms drop."""
    fight = match_post(
        "New York's first Palestinian state senator takes the fight against "
        'the occupation to Albany via Haaretz (Translated)'
    )
    assert not fight.matched
    assert fight.reason == 'hard_negative:albany_statehouse_metonym'

    dual = match_post(
        'Yesterday child care providers, parents and children launched '
        "#PayOurProviders in NYC & Albany on Shirley Chisholm's 102nd "
        "birthday. Universal child care can't be built on poverty wages. "
        'NY must pass the #ShirleyChisholmAct and pay providers what their '
        'work is worth.'
    )
    assert not dual.matched
    assert dual.reason == 'hard_negative:albany_statehouse_metonym'

    # Cap Region civic / bookstore rescues still keep.
    lark = match_post(
        'Activists take the fight to Albany Common Council over Lark Street snow routes.'
    )
    assert lark.matched
    dove = match_post('Neighbors launched a book drive in NYC & Albany Dove & Hudson shelves.')
    assert dove.matched


def test_dove_hudson_and_peppermint_pig_recall() -> None:
    """2026-12-04 audit FN: Dove & Hudson Albany bookstore; Spa City peppermint pig."""
    visit = match_post(
        "I didn't need an excuse to visit Dove and Hudson in Albany this "
        'weekend, but now I have one - what a a great bookstore.'
    )
    assert visit.matched
    assert visit.reason == 'strong_positive'

    treasure = match_post('Dove & Hudson is an Albany treasure')
    assert treasure.matched
    assert treasure.reason == 'strong_positive'

    pig = match_post(
        'Am I now buying a peppermint pig bc I love this so much? Maaaayyybe.',
        alt_text=(
            'The Christmas Tradition of Smashing a Peppermint Pig In '
            'Saratoga Springs, families finish dinner, then get out their hammers.'
        ),
    )
    assert pig.matched
    assert pig.reason == 'strong_positive'

    gastro = match_post(
        'Peppermint Pig - Gastro Obscura',
        alt_text=(
            'The Christmas Tradition of Smashing a Peppermint Pig In '
            'Saratoga Springs, families finish dinner, then get out their hammers.'
        ),
    )
    assert gastro.matched
    assert gastro.reason == 'strong_positive'

    # Utah / Disney Spa City gates stay closed.
    utah = match_post('Saratoga Springs UT peppermint pig sale near Utah Lake')
    assert not utah.matched
    disney = match_post(
        "Equestrian-Themed Holiday Decorations Arrive at Disney's "
        'Saratoga Springs Resort & Spa with peppermint pigs'
    )
    assert not disney.matched


def test_flex_muscle_albany_and_albany_court_riverhead_precision() -> None:
    """2026-12-05 audit: DSA muscle / Albany-court LI venue metonyms drop."""
    muscle = match_post("Mamdani and New York's democratic socialists flex new muscle in Albany")
    assert not muscle.matched
    assert muscle.reason == 'hard_negative:albany_statehouse_metonym'

    court = match_post(
        'A state judge rejected the effort by Riverhead and two other towns '
        "to overturn parts of New York's cannabis law, regulations and "
        'advisory opinions addressing local zoning restrictions.',
        alt_text=(
            "Albany court dismisses towns' challenge to cannabis law and regs "
            'A state judge rejected the effort by Riverhead and two other towns '
            "to overturn parts of New York's cannabis law."
        ),
    )
    assert not court.matched
    assert court.reason == 'hard_negative:albany_statehouse_metonym'

    # Cap Region civic rescues still keep.
    rescued_muscle = match_post(
        'DSA flexes new muscle in Albany Common Council after #AlbanyNY races.'
    )
    assert rescued_muscle.matched
    rescued_court = match_post(
        'Albany court calendar on Lark Street snow-route appeals opens Monday.'
    )
    assert rescued_court.matched


def test_albany_wire_buffalo_and_hochul_statewide_measles_precision() -> None:
    """2026-12-05 audit: Buffalo dateline wires + statewide measles HQ drop."""
    buffalo = match_post(
        'www.localsyr.com/news/local-n...',
        alt_text=(
            'Former Buffalo police commissioner recalls AR-15 carnage as '
            'Supreme Court reviews gun ban ALBANY, N.Y. (News10) – Nearly '
            'five years later, Joseph Gramaglia can still see the carnage.'
        ),
    )
    assert not buffalo.matched
    assert buffalo.reason == 'hard_negative:albany_wire_remote'

    measles = match_post(
        'ALBANY — Gov. Kathy Hochul on Friday extended a statewide emergency '
        'order aimed at curbing the spread of measles after a second child '
        'died from the disease earlier this week.'
    )
    assert not measles.matched
    assert measles.reason == 'hard_negative:hochul_albany_statewide'

    # Cap Region rescues / counterparts keep.
    arena = match_post('ALBANY, N.Y. — Buffalo fans pack MVP Arena for the playoff opener.')
    assert arena.matched
    local_measles = match_post(
        'Two cases of measles have been reported in the Capital Region for '
        "the first time on the state's dashboard tracking the disease."
    )
    assert local_measles.matched


def test_moreau_lake_state_park_recall() -> None:
    """2026-12-05 audit FN: Moreau Lake State Park photo cards keep."""
    moreau = match_post('Summit #scape. Moreau Lake State Park.')
    assert moreau.matched
    assert moreau.reason == 'strong_positive'

    lake = match_post('Morning fog over Moreau Lake before the hike.')
    assert lake.matched
    assert lake.reason == 'strong_positive'


def test_school_albany_educrats_precision() -> None:
    """2026-12-06 audit FP: Hochul school-Albany educrats statewide metonym."""
    educrats = match_post(
        "GIRARDIN: KATHY HOCHUL can unleash a unique power to school Albany's educrats…"
    )
    assert not educrats.matched
    assert educrats.reason == 'hard_negative:albany_statehouse_metonym'

    # Cap Region civic rescue still keeps.
    rescued = match_post(
        "Hochul will school Albany's educrats after a Lark Street education town hall."
    )
    assert rescued.matched


def test_shaker_outpost_and_albany_afghan_recall() -> None:
    """2026-12-06 audit FN: Shaker Outpost Chatham; Albany Afghan community."""
    visit = match_post('We stopped by the Shaker Outpost last weekend when we were in Chatham.')
    assert visit.matched
    assert visit.reason == 'strong_positive'

    nyt = match_post(
        'www.nytimes.com/2026/12/05/a...',
        alt_text=(
            "Maira Kalman Brings High Art to the Gift Shop The artist's "
            'pop-up shop at the Shaker Outpost in upstate New York gels '
            'with the lived-in whimsy of her new paintings.'
        ),
    )
    assert nyt.matched
    assert nyt.reason == 'strong_positive'

    afghan = match_post(
        "Appreciate this story about Albany's Afghan population\n\n"
        'www.timesunion.com/news/article...'
    )
    assert afghan.matched
    assert afghan.reason == 'strong_positive'

    home = match_post(
        'Between two worlds, Afghans are making a home in Albany | '
        "the region's growing Afghan community"
    )
    assert home.matched
    assert home.reason == 'strong_positive'


def test_price_chopper_kc_believeinkc_and_phillipsburg_precision() -> None:
    """2026-12-06 audit: Price Chopper #believeinKC / Cosentino's / Phillipsburg."""
    kc = match_post('Come find us in Brookside today at Price Chopper or Cosentino’s. #believeinKC')
    assert not kc.matched
    assert kc.reason == 'hard_negative:price_chopper_offregion'

    phillipsburg = match_post(
        'is 209 closed by price chopper? gf is about to leave from phillipsburg.'
    )
    assert not phillipsburg.matched
    assert phillipsburg.reason == 'hard_negative:price_chopper_offregion'

    local = match_post('Price Chopper pharmacy in Colonie saved my refill.')
    assert local.matched
    assert local.reason == 'strong_positive'


def test_albany_nypd_not_albany_ny_precision() -> None:
    """2026-12-07 audit FP: Albany, NYPD must not parse as Albany, NY."""
    nypd = match_post(
        'This week in the Amsterdam News: a love letter to Andrea Stewart-Cousins, '
        "what's next in Albany, NYPD reform, reparations, and a Jets rookie. "
        'Who could lead the State Senate next?'
    )
    assert not nypd.matched

    bare = match_post('Albany, NYPD announced a citywide initiative.')
    assert not bare.matched

    local = match_post('Albany, NY Common Council debates the downtown plan.')
    assert local.matched
    assert local.reason == 'strong_positive'


def test_stillwater_adirondack_fire_tower_precision() -> None:
    """2026-12-07 audit FP: Stillwater Fire Tower / Webb is Adirondack, not Cap Region."""
    tower = match_post('Stillwater Fire Tower Webb, NY')
    assert not tower.matched
    assert tower.reason == 'hard_negative:stillwater_adirondack'

    mountain = match_post('Hiked Stillwater Mountain Fire Tower today.')
    assert not mountain.matched
    assert mountain.reason == 'hard_negative:stillwater_adirondack'

    keep = match_post('Stillwater, NY town board meets Tuesday on the waterfront plan.')
    assert keep.matched


def test_troy_victorian_stroll_recall() -> None:
    """2026-12-07 audit FN: Troy Victorian Stroll cards often omit , NY."""
    stroll = match_post('At the Troy Victorian Stroll #magic')
    assert stroll.matched
    assert stroll.reason == 'strong_positive'

    cocoa = match_post(
        'Are you strolling around Troy today for the Troy Victorian Stroll? '
        'Be sure to stop by for some free hot cocoa.'
    )
    assert cocoa.matched
    assert cocoa.reason == 'strong_positive'


def test_watervliet_mi_i94_traffic_cam_precision() -> None:
    """2026-12-08 audit FP: MDOT I-94 Watervliet RA cams are Michigan, not NY."""
    cam = match_post(
        'I-94 @ Watervliet RA\n🕒 3:07 AM - 3:30 AM ET\n🌡️ 32°F | Clear\n\n📍: 42.180508,-86.239240',
        author_handle='mitrafficcams.bsky.social',
        alt_text='Traffic camera footage of I-94 @ Watervliet RA, recorded 3:07 AM-3:30 AM ET.',
    )
    assert not cam.matched
    assert cam.reason == 'entity_other:watervliet_mi'

    bare = match_post('I-94 @ Watervliet RA')
    assert not bare.matched
    assert bare.reason == 'entity_other:watervliet_mi'

    keep = match_post('An Italian restaurant in Watervliet, NY joined the historic registry.')
    assert keep.matched


def test_albany_updates_and_city_list_statehouse_precision() -> None:
    """2026-12-08 audit FPs: Albany updates / Albany-Buffalo-Rochester lists."""
    updates = match_post(
        'Join us for our monthly New York Statewide Criminal Justice Reform Call. '
        'Our lobbyist will provide Albany updates and you will hear from '
        'organizers working on campaigns across the state.'
    )
    assert not updates.matched
    assert updates.reason == 'hard_negative:albany_statehouse_metonym'

    city_list = match_post(
        'NYS faces a $3B deficit. NYC faces a $6B deficit. '
        'Albany, Buffalo, Rochester, Syracuse also face deficits.\n\n'
        "Hochul's proposal would leave us net-negative."
    )
    assert not city_list.matched
    assert city_list.reason == 'hard_negative:albany_statehouse_metonym'

    # Cap Region civic rescues still keep.
    plaza = match_post(
        'Our lobbyist will provide Albany updates after the Empire State Plaza rally.'
    )
    assert plaza.matched


def test_agenda_in_albany_statehouse_precision() -> None:
    """2026-12-09 audit FP: statewide poll 'on the agenda in Albany' metonym."""
    agenda = match_post(
        'Siena Poll of New Yorkers out today finds strong support for raising '
        'taxes on the wealthiest New Yorkers. 65% said it should be a priority, '
        "compared to 28% who didn't think it should be on the agenda in Albany."
    )
    assert not agenda.matched
    assert agenda.reason == 'hard_negative:albany_statehouse_metonym'

    # Cap Region civic rescues still keep.
    plaza = match_post(
        "Neighbors didn't think it should be on the agenda in Albany until "
        'the Empire State Plaza hearing.'
    )
    assert plaza.matched


def test_albany_wire_statewide_bridges_precision() -> None:
    """2026-12-08 audit FP: Albany dateline statewide bridge rankings drop."""
    bridges = match_post(
        'New York Ranks Among the Worst in the Nation for Bridge Conditions\n\n'
        'ALBANY, N.Y. - Rebuild New York Now today released a comprehensive, '
        'region-by-region analysis of federal bridge inspection data.'
    )
    assert not bridges.matched
    assert bridges.reason == 'hard_negative:albany_wire_statewide_bridges'

    local = match_post('ALBANY, N.Y. - The Albany Common Council debated the tax rate.')
    assert local.matched


def test_putnam_place_and_anderon_recall() -> None:
    """2026-12-08 audit FNs: Putnam Place + Saratoga; bare Anderon foundry cards."""
    putnam = match_post(
        'Putnam Place is the Place for Live Music in Saratoga Springs this Winter\n\n'
        "Saratoga Springs' Putnam Place has an exciting lineup for this winter."
    )
    assert putnam.matched
    assert putnam.reason == 'strong_positive'

    anderon = match_post(
        'Anderon and Rigetti Computing Sign Manufacturing Agreement to '
        'Accelerate Commercial Production of Quantum Processors'
    )
    assert anderon.matched
    assert anderon.reason == 'strong_positive'

    hashtag = match_post(
        'Anderon and Rigetti Team Up to Revolutionize Quantum Processor '
        'Manufacturing #USA #Quantum_Computing #Albany #Anderon #Rigetti'
    )
    assert hashtag.matched
    assert hashtag.reason == 'strong_positive'

    # Putnam County street without Spa City still drops.
    putnam_county = match_post(
        'Discover peaceful living at 298 Old Albany Post Road in beautiful '
        'Garrison, NY! #PutnamCounty #HudsonValley'
    )
    assert not putnam_county.matched


def test_golden_leaf_books_waterford_recall() -> None:
    """2026-12-09 audit FN: Golden Leaf Books in Waterford rescue event cards."""
    event = match_post(
        'Come see us at Golden Leaf Books in Waterford this Saturday! '
        'Meet Dodger, one of our adoptable dogs.'
    )
    assert event.matched
    assert event.reason == 'strong_positive'

    bare = match_post('Holiday gift shopping at Golden Leaf Books this weekend.')
    assert bare.matched
    assert bare.reason == 'strong_positive'

    # Bare Waterford without the bookstore still needs NY / local context.
    bare_waterford = match_post('Come see us in Waterford this Saturday!')
    assert not bare_waterford.matched
    assert bare_waterford.reason == 'ambiguous_no_context:waterford'


def test_pressure_albany_and_court_of_appeals_precision() -> None:
    """2026-12-10 audit FPs: pressure-Albany lobbying; Albany-based Court of Appeals."""
    pressure = match_post(
        'Zohran Mamdani rallied supporters to pressure Albany for higher taxes '
        'on wealthy New Yorkers and corporations.'
    )
    assert not pressure.matched
    assert pressure.reason == 'hard_negative:albany_statehouse_metonym'

    court = match_post(
        'The Albany-based Court of Appeals said the four lawsuits fail to '
        "establish that the shooter's actions were foreseeable.",
        alt_text=("Social media firms not liable for Buffalo mass shooting, N.Y.'s top court says"),
    )
    assert not court.matched
    assert court.reason == 'hard_negative:albany_statehouse_metonym'

    # Cap Region civic rescues still keep.
    rescued_pressure = match_post(
        'Activists pressure Albany Common Council over Lark Street snow routes.'
    )
    assert rescued_pressure.matched
    rescued_court = match_post('Court of Appeals in Albany calendar on Lark Street opens Monday.')
    assert rescued_court.matched


def test_hochul_albany_capitol_file_photo_precision() -> None:
    """2026-12-10 audit FP: Hochul×Capitol file photo on statewide pharmacy bill."""
    pharmacy = match_post(
        'NY Pharmacies Push Hochul to Sign Bill on Drug Middleman Pay\n\n'
        'File photo: New York State Capitol, Albany, 2018. A.S. / Wikimedia '
        'Commons / CC0 A bill that would force the companies that manage '
        'prescription drug benefits to pay pharmacies at least what the drugs '
        "cost is waiting on Gov. Kathy Hochul's decision."
    )
    assert not pharmacy.matched
    assert pharmacy.reason == 'hard_negative:hochul_albany_capitol_file_photo'

    # Plaza / local civic cue still keeps Hochul×Albany pharmacy copy.
    plaza = match_post(
        'Hochul met pharmacy owners at Empire State Plaza in Albany about '
        'local prescription access.'
    )
    assert plaza.matched


def test_albany_symphony_and_albany_brooklyn_shows_recall() -> None:
    """2026-12-10 audit FNs: Albany Symphony; Albany and Brooklyn tour shows."""
    symphony = match_post('Albany Symphony Celebrates 20 Years of Holiday Classics')
    assert symphony.matched
    assert symphony.reason == 'strong_positive'

    beck = match_post(
        'Beck 2027 Tour Kicks Off with Albany and Brooklyn Shows\n\n'
        'Genre-bending artist Beck has announced April performances in '
        'Albany and Brooklyn.'
    )
    assert beck.matched
    assert beck.reason == 'strong_positive'

    performances = match_post('performances in Albany and Brooklyn next April')
    assert performances.matched
    assert performances.reason == 'strong_positive'


def test_albany_suffolk_seo_and_albany_office_precision() -> None:
    """2026-12-11 audit FPs: Albany & Suffolk SEO; legislator Albany office."""
    estate = match_post(
        'When Was Your Estate Plan Last Reviewed?\n\n'
        'Explore insights from an estate planning attorney in Albany.\n\n'
        '#EstatePlanningAttornyAlbany #AlbanyNY',
        alt_text=(
            'Estate Planning Lawyer Albany & Suffolk | Wills & Trusts — '
            'Top Rated Estate Planning Lawyers in Albany & Suffolk.'
        ),
    )
    assert not estate.matched
    assert estate.reason == 'hard_negative'

    office = match_post(
        'On Human Rights Day, this photograph of Eleanor Roosevelt in our '
        "Albany office reminds me why we championed New York State's Equal "
        'Rights Amendment.'
    )
    assert not office.matched
    assert office.reason == 'hard_negative:albany_statehouse_metonym'

    # Cap Region civic rescues still keep.
    rescued_office = match_post(
        'Our Albany office on Lark Street is hiring for the spring Common Council session.'
    )
    assert rescued_office.matched
    rescued_suffolk = match_post(
        'Albany Common Council and Suffolk Street neighbors meet at Empire State Plaza.'
    )
    assert rescued_suffolk.matched


def test_city_of_albany_and_tin_lint_recall() -> None:
    """2026-12-11 audit FNs: City of Albany municipal; Tin & Lint bar lore."""
    city = match_post('City of Albany launches new overtime rules in bid to drive down costs')
    assert city.matched
    assert city.reason == 'strong_positive'

    tin_and = match_post(
        'Inside the Tin and Lint, a bar in my home town of Saratoga Springs, '
        'Don McLean scribbled American Pie.'
    )
    assert tin_and.matched
    assert tin_and.reason == 'strong_positive'

    tin_amp = match_post('Pour one out at the Tin & Lint — historic Saratoga Springs bar lore.')
    assert tin_amp.matched
    assert tin_amp.reason == 'strong_positive'

    # Off-region City of Albany namesakes stay dropped.
    oregon = match_post('City of Albany, Oregon council approved the budget Tuesday.')
    assert not oregon.matched
    georgia = match_post('The City of Albany GA opened a new park downtown.')
    assert not georgia.matched


def test_us_attorney_albany_las_vegas_precision() -> None:
    """2026-12-12 audit FP: U.S. Attorney's Offices in Albany and Las Vegas."""
    usao = match_post(
        "The case, which involves figures installed to lead the U.S. Attorney's "
        'Offices in Albany and Las Vegas, involves the legality of the Trump '
        "administration's mechanism for installing temporary top prosecutors.",
        alt_text=(
            "Supreme Court agrees to look at Trump's acting U.S. attorney "
            'appointments. The Supreme Court will review cases involving '
            'acting U.S. attorneys in New York and Nevada.'
        ),
    )
    assert not usao.matched
    assert usao.reason == 'hard_negative:albany_statehouse_metonym'

    rescued = match_post(
        "U.S. Attorney's Office in Albany announced charges against a Troy man "
        'for wire fraud on Lark Street.'
    )
    assert rescued.matched


def test_rensselaer_county_nassau_zelle_precision() -> None:
    """2026-12-12 audit FP: Rensselaer County tag on Nassau/Manhattan scam."""
    remote = match_post(
        '**Developing: Manhattan man arrested in Zelle scam of 72-year-old '
        'Nassau woman, police say**\n\n#RensselaerCountyNY #US',
        alt_text=(
            'Manhattan Man Arrested In Zelle Scam Of 72-Year-Old Nassau Woman, '
            'Police Say Report in Rensselaer County, New York.'
        ),
    )
    assert not remote.matched
    assert remote.reason == 'hard_negative:rensselaer_county_remote'

    local = match_post(
        'Rensselaer County lawmakers in Troy approved the 2027 budget after a '
        'hearing at the county office building.'
    )
    assert local.matched


def test_hochul_albany_signature_season_precision() -> None:
    """2026-12-12 audit FP: Hochul signature-season PFAS lobbying in Albany."""
    pfas = match_post(
        "It's signature season in #Albany! Governor Hochul has until Dec 18 "
        "to sign two critical bills: Protect NY's drinking water from PFAS "
        'forever chemicals.'
    )
    assert not pfas.matched
    assert pfas.reason == 'hard_negative:hochul_albany_signature_season'

    plaza = match_post(
        'Hochul signed PFAS drinking-water protections after a rally at '
        'Empire State Plaza in Albany.'
    )
    assert plaza.matched


def test_madison_theatre_albany_recall() -> None:
    """2026-12-12 audit FN: Madison Theatre Albany vandalism card."""
    vandalism = match_post(
        "Last week it was the local used bookstore. This week it's the local "
        'movie theater currently being restored.',
        alt_text=(
            'Madison Theatre targeted in two break-ins, vandalism The damage '
            "to the Madison's biggest screen, doors and more come amid a "
            "restoration of Albany's neighborhood movie theater."
        ),
    )
    assert vandalism.matched
    assert vandalism.reason == 'strong_positive'

    theater = match_post('Madison Theater restoration continues in Albany after weekend vandalism.')
    assert theater.matched
    assert theater.reason == 'strong_positive'

    # Long body: Albany in text, Madison Theatre only in the GoFundMe card.
    gofundme = match_post(
        'This is the theatre my buddy Jordan and his partner Dayva are '
        'restoring in Albany. Some dipshit broke in this week (twice!) and '
        'destroyed the movie screen and a $5,000 fire door. There is a '
        'GoFundMe to cover some of the losses, if you are able to give.',
        alt_text=(
            'Donate to Help the Madison Theatre Recover from Vandalism '
            '(TWICE), organized by Dayva Weiss Hi everyone - Dayva from the '
            'Madison Theatre here.'
        ),
    )
    assert gofundme.matched
    assert gofundme.reason == 'strong_positive'

    # Bare Madison Theatre without Albany stays out (other cities share the name).
    bare = match_post('Madison Theatre restoration fundraiser this weekend')
    assert not bare.matched


def test_common_roots_brewery_albany_recall() -> None:
    """2026-12-13 audit FN: Common Roots Brewery / Big Gay Market Albany cards."""
    brewery = match_post(
        'My last market for the year is from noon to 4 today at Common Roots '
        'Brewery in Albany! Come out and check out what I and all the other '
        'vendors have to offer.'
    )
    assert brewery.matched
    assert brewery.reason == 'strong_positive'

    possessive = match_post(
        "All set up at Big Gay Market in Albany's Common Roots Brewery from 12-4 today!"
    )
    assert possessive.matched
    assert possessive.reason == 'strong_positive'

    market_at = match_post(
        'today I had my first market for a loss. Sold just four prints, so '
        'today will likely be the first and last time I do a market at '
        'Common Roots.'
    )
    assert market_at.matched
    assert market_at.reason == 'strong_positive'

    # Geological / ancestry "common roots" without brewery or Albany stays out.
    geology = match_post('Antarctic Mountains Share Ancient Geological Roots with Texas')
    assert not geology.matched


def test_albany_for_all_recall() -> None:
    """2026-12-13 audit FN: Albany for All municipal grant cards."""
    grants = match_post(
        'www.timesunion.com/news/article...',
        alt_text=(
            'Albany moves millions to pay groups awarded money from troubled '
            'COVID-19 program The $2 million transfer is only a fraction of '
            'the millions the city may still have to pay to recipients of '
            'grants from Albany for All initiative.'
        ),
    )
    assert grants.matched
    assert grants.reason == 'strong_positive'


def test_newtonville_cooper_center_not_colonie() -> None:
    """2026-12-14 audit FP: Newton MA Cooper Center / Walnut Street Newtonville."""
    social = match_post(
        'Dec 16: LGBTQIA+ Social, bring your lunch, invite a friend and join '
        'the conversation! Location is Cooper Center for Active Living, '
        '345 Walnut Street, Newtonville … second floor, Activity Room #3.'
    )
    assert not social.matched
    assert social.reason == 'hard_negative:newtonville_ma'

    trivia = match_post(
        'Trivia Monday at Cooper Center for Active Living, 345 Walnut Street, '
        'Newtonville. Pay when you arrive.'
    )
    assert not trivia.matched
    assert trivia.reason == 'hard_negative:newtonville_ma'

    colonie = match_post('Road work on Newtonville Avenue in Colonie near #AlbanyNY.')
    assert colonie.matched


def test_albany_hottest_controversies_campaign_finance_precision() -> None:
    """2026-12-14 audit FP: Albany hottest-controversies campaign-finance metonym."""
    finance = match_post(
        '#vote',
        alt_text=(
            'New Yorkers sour on public campaign finance A battle over '
            "publicly funded elections may be one of Albany's hottest "
            'controversies in 2027.'
        ),
    )
    assert not finance.matched
    assert finance.reason == 'hard_negative:albany_statehouse_metonym'

    rescue = match_post(
        'Public campaign finance hearing at Albany Common Council chambers '
        'on Lark Street near #AlbanyNY.'
    )
    assert rescue.matched


def test_saratoga_spa_state_park_and_mineral_springs_recall() -> None:
    """2026-12-14 audit FNs: Spa State Park; Saratoga Springs mineral springs."""
    park = match_post(
        'In 1908 the state passed laws against the pumping, and the springs '
        'were taken into a state reservation, now Saratoga Spa State Park.'
    )
    assert park.matched
    assert park.reason == 'strong_positive'

    springs = match_post(
        'Saratoga Springs, whose mineral springs the Mohawk had used long '
        "before European settlement, was by then the country's grandest spa."
    )
    assert springs.matched
    assert springs.reason == 'strong_positive'

    utah = match_post('Saratoga Springs UT mineral springs spa opens near Utah Lake')
    assert not utah.matched


def test_proctors_mighty_wurlitzer_recall() -> None:
    """2026-12-14 audit FN: Proctors' Mighty Wurlitzer / organ Goldie cards."""
    organ = match_post(
        'The nearly 95-year-old instrument is getting a high-tech makeover',
        alt_text=(
            "The next act for Proctors' Mighty Wurlitzer organ, Goldie "
            'The nearly 95-year-old instrument is getting a high-tech makeover'
        ),
    )
    assert organ.matched
    assert organ.reason == 'strong_positive'

    bare = match_post("Proctors' Mighty Wurlitzer restoration fundraiser")
    assert bare.matched
    assert bare.reason == 'strong_positive'

    academic = match_post('Please email proctors before the exam tomorrow at 3pm')
    assert not academic.matched


def test_alb_uua_pirep_and_latham_gym_holiday_avenue_recall() -> None:
    """2026-12-15 audit FNs: ALB PIREPs; Latham gym / New Loudon; Holiday Avenue."""
    pirep_kalb = match_post(
        'Urgent pilot report at 0021Z: ALB UUA /OV ALB010005/TM 0021/FL020/'
        'TP BCS3/TB LGT-MOD/RM LLWS +/- 10 KTS DURD RY 19 KALB'
    )
    assert pirep_kalb.matched
    assert pirep_kalb.reason == 'strong_positive'

    pirep_ry = match_post(
        'Urgent pilot report at 2324Z: ALB UUA /OV ALB010005/TM 2324/FL20/'
        'TP CRJ9/RM +/-10KTS FINAL RY19'
    )
    assert pirep_ry.matched
    assert pirep_ry.reason == 'strong_positive'

    kalb_tv = match_post(
        'KALB News at 6: Alexandria city council approved the budget tonight in Louisiana.'
    )
    assert not kalb_tv.matched

    gym = match_post(
        'A kickboxing gym in Latham has temporarily canceled in-person classes '
        'after a car crashed into the side of their building Sunday.'
    )
    assert gym.matched
    assert gym.reason == 'strong_positive'

    loudon = match_post(
        'Girl Flight Fitness, located on New Loudon Road, will be offering '
        'zoom classes while the wall is repaired.'
    )
    assert loudon.matched
    assert loudon.reason == 'strong_positive'

    watkins = match_post(
        'Latham & Watkins opens a fitness wellness suite for associates in Manhattan.'
    )
    assert not watkins.matched

    holiday = match_post(
        'Were you Seen at the 30th annual Holiday on the Avenue on Dec. 13, 2026, in Scotia?'
    )
    assert holiday.matched
    assert holiday.reason == 'strong_positive'

    indiana = match_post('Holiday shopping on the avenue in Griffith, Indiana tonight.')
    assert not indiana.matched


def test_mechanicville_rva_and_capitol_medicaid_precision() -> None:
    """2026-12-16 audit FPs: RVA Mechanicville TPKE; Capitol file-photo CDPAP."""
    rva = match_post(
        '12/15/2026 13:21  / RPD  Precinct 1  794  / ASSIST - OTHER AGENCY OR '
        'CALLER , CITIZEN  - 1300-BLK MECHANICVILLE TPKE  Dispatched   #rva',
        author_handle='rva-active-calls.bsky.social',
    )
    assert not rva.matched
    assert rva.reason == 'hard_negative:mechanicville_rva'

    local = match_post('Fire on Main Street in Mechanicville, NY this morning')
    assert local.matched
    assert local.reason == 'strong_positive'

    bare = match_post('Lunch in Mechanicville today')
    assert bare.matched
    assert bare.reason == 'strong_positive'

    cdpap = match_post(
        'New York Appeals Court Strikes Down State’s CDPAP Payment Change\n\n'
        'File photo: The New York State Capitol in Albany, 2019. A New York '
        'appeals court has struck down a 2024 state Health Department change '
        'to how Medicaid managed care plans pay the fiscal intermediaries.'
    )
    assert not cdpap.matched
    assert cdpap.reason == 'hard_negative:albany_capitol_file_photo_medicaid'

    rescued = match_post(
        'CDPAP advocates meet Albany Common Council about local fiscal '
        'intermediaries near Lark Street.'
    )
    assert rescued.matched


def test_grafton_lakes_green_island_bridge_mounted_unit_recall() -> None:
    """2026-12-16 audit FNs: Grafton Lakes; Green Island bridge; mounted unit."""
    grafton = match_post('Moon Giant // Grafton Lakes State Park')
    assert grafton.matched
    assert grafton.reason == 'strong_positive'

    grafton_short = match_post('Hiking Grafton Lakes this weekend with the kids')
    assert grafton_short.matched
    assert grafton_short.reason == 'strong_positive'

    # Compact hashtag form from park photo posts (no spaces in the tag).
    grafton_hash = match_post(
        'And the day after. No signs of snow down in the valley. '
        '#GraftonLakesStatePark #Photography'
    )
    assert grafton_hash.matched
    assert grafton_hash.reason == 'strong_positive'

    green = match_post(
        'a warm grey day sea smoke on the river',
        alt_text='Hudson River at Green Island bridge 12/15/26',
    )
    assert green.matched
    assert green.reason == 'strong_positive'

    mounted = match_post(
        'Saratoga Springs is ending its police mounted unit after 26 years. '
        'Meet the horses who served. #SaratogaSprings #PoliceHorses'
    )
    assert mounted.matched
    assert mounted.reason == 'strong_positive'


def test_oregon_south_albany_girls_basketball_precision() -> None:
    """2026-12-17 audit FP: Oregon South Albany girl's basketball / RedHawks card."""
    oregon = match_post(
        'After three straight state semifinal appearances, these young and '
        'inexperienced RedHawks are building a new foundation.',
        alt_text=(
            "After successful four-year run, South Albany girl's basketball begins a new era"
        ),
        author_handle='democratherald.com',
    )
    assert not oregon.matched
    assert oregon.reason == 'hard_negative'

    girls = match_post("South Albany girl's basketball begins a new era")
    assert not girls.matched
    assert girls.reason == 'hard_negative'

    # Cap Region South Albany airport / construction still keeps.
    assert match_post('Construction starts in South Albany near the airport.').matched
    assert match_post("Kathy Hochul's Sikorsky just touched down at 4B0 (South Albany).").matched


def test_capitol_suicide_prevention_and_bills_in_albany_precision() -> None:
    """2026-12-17 audit FPs: Capitol file-photo suicide veto; bills in Albany."""
    suicide = match_post(
        'New York Lawmakers Seek Rural Suicide Prevention Council in Budget '
        'After Veto\n\n'
        'File photo: New York State Capitol in Albany, 2009. Matt H. Wade / '
        'Wikimedia Commons, CC BY 3.0 (cropped). New York lawmakers said '
        'Wednesday that Gov. Kathy Hochul vetoed a bill to create a Rural '
        'Suicide Prevention Council after both houses passed it unanimously.'
    )
    assert not suicide.matched
    assert suicide.reason == 'hard_negative:hochul_albany_capitol_file_photo'

    rescued = match_post(
        'Hochul discussed rural suicide prevention with Albany Common Council '
        'at Empire State Plaza.'
    )
    assert rescued.matched

    bills = match_post(
        'Architectural Workers United is advocating for new AI transparency '
        'bills in Albany\n\n'
        'AWU is advocating four new AI transparency bills with SAG-AFTRA, '
        'AIGA NY. Coalition for AI & Creative Labor at The New School sent a '
        'letter to Governor Kathy Hochul.'
    )
    assert not bills.matched
    assert bills.reason == 'hard_negative:albany_statehouse_metonym'

    civic = match_post(
        'Transparency bills in Albany Common Council get a Lark Street hearing next week.'
    )
    assert civic.matched


def test_capitol_vaccine_podium_year_end_energy_precision() -> None:
    """2026-12-19 audit FPs: vaccine Capitol file photo / podium / year-end / energy."""
    vaccine = match_post(
        'New York Adds Liability Protections for Providers Who Vaccinate Children\n\n'
        'File photo: New York State Capitol in Albany (2018). Carol M. Highsmith '
        'Archive. New York has added legal protections for health care providers '
        "who give vaccines to children. Gov. Kathy Hochul's office announced the "
        'law Friday.'
    )
    assert not vaccine.matched
    assert vaccine.reason == 'hard_negative:hochul_albany_capitol_file_photo'

    vaccine_rescue = match_post(
        'Hochul discussed vaccine-provider liability with Albany Common Council '
        'at Empire State Plaza.'
    )
    assert vaccine_rescue.matched

    podium = match_post(
        'A felony conviction in New York carries a mandatory $300 surcharge. '
        "State Sen. Julia Salazar's bill to end that has sat in committee "
        'since 2021.',
        alt_text=(
            'State Sen. Julia Salazar speaking at a State Senate podium in '
            'Albany in May 2025, with supporters holding Communities Not Cages '
            'signs'
        ),
    )
    assert not podium.matched
    assert podium.reason == 'hard_negative:albany_statehouse_metonym'

    podium_rescue = match_post(
        'State Senate podium in Albany photos hang in the Lark Street campaign '
        'office ahead of Common Council night.'
    )
    assert podium_rescue.matched

    year_end = match_post(
        "What's left for Albany to accomplish before the year's out?",
        alt_text=(
            'Albany Year-End Roundup | WNYC Rebecca Lewis, state bureau chief '
            'at City & State New York, talks about the bills passed by the '
            'legislature still awaiting Gov.'
        ),
    )
    assert not year_end.matched
    assert year_end.reason == 'hard_negative:albany_statehouse_metonym'

    year_end_rescue = match_post(
        "What's left for Albany Common Council to accomplish on Lark Street before the year's out?"
    )
    assert year_end_rescue.matched

    energy = match_post(
        'Celebrating a BIG win for affordability and climate! On December 19, '
        'New York will end the 100-foot rule, saving gas customers $600 million '
        'a year! It happened because people across the state pushed for it, the '
        'legislature passed it, and Governor Hochul signed it.',
        alt_text=(
            'New Yorkers to save $600 million annually in energy bills thanks to '
            'new legislation - Renewable Heat Now ALBANY, NY — New York '
            'households will save $600 million annually on energy bills thanks '
            'to new legislation that curbs the unnecessary expansion of the '
            'utility natural gas system. The law ends the 100-foot rule.'
        ),
    )
    assert not energy.matched
    assert energy.reason == 'hard_negative:albany_wire_statewide_energy'

    energy_rescue = match_post(
        'ALBANY, NY — National Grid ends the 100-foot rule after testimony at Empire State Plaza.'
    )
    assert energy_rescue.matched


def test_albany_abc_affiliate_remote_and_times_union_north_country_1220() -> None:
    """2026-12-20 audit: Rochester ABC attribution / Constantino×Times Union drop."""
    rochester = match_post(
        'Two NY Municipalities Sue WH Over "Lake America"...',
        alt_text=(
            "Two NY Municipalities Sue WH Over “Lake America” Albany's ABC "
            'affiliate reports: Monroe County Executive Adam Bello and Rochester '
            'Mayor Malik Evans announced Friday they filed a joint federal '
            "lawsuit challenging the Trump administration's renaming of Lake "
            'Ontario.'
        ),
    )
    assert not rochester.matched
    assert rochester.reason == 'hard_negative:albany_abc_affiliate_remote'

    abc_rescue = match_post(
        "Albany's ABC affiliate reports: Troy Common Council passed a Lark Street budget."
    )
    assert abc_rescue.matched

    constantino = match_post(
        'North Country GOP to seek 2028 challenger after Constantino’s latest outburst',
        alt_text=(
            'The latest episode was a profanity-laden phone call between '
            'Constantino and an Albany Times Union reporter.'
        ),
    )
    assert not constantino.matched
    assert constantino.reason == 'hard_negative:times_union_north_country'

    tu_only = match_post(
        'He seems nice',
        alt_text=(
            'Congressman-elect Constantino swears at and insults reporter '
            'Constantino called the Times Union reporter creepy'
        ),
    )
    assert not tu_only.matched
    assert tu_only.reason == 'hard_negative:times_union_north_country'

    tu_rescue = match_post('Times Union: Constantino visits Troy for a downtown forum.')
    assert tu_rescue.matched

    plaza_rescue = match_post(
        'Constantino yelled at a Times Union reporter outside Empire State Plaza.'
    )
    assert plaza_rescue.matched


def test_caffelena_and_broadway_deli_saratoga_1220() -> None:
    """2026-12-20 audit FNs: compact @caffelena / Broadway Deli Spa City cards."""
    caffe = match_post(
        'January 2nd in Saratoga Springs at our beloved @caffelena! Come early '
        'for the kids and family show at 3pm, or catch our full set at 8pm.'
    )
    assert caffe.matched
    assert caffe.reason == 'strong_positive'

    compact = match_post('January 2nd in Saratoga Springs at our beloved caffelena!')
    assert compact.matched

    deli = match_post(
        'So we’ve been at this Deli about an hour. Way better than Xmas shopping',
        alt_text='Map of classic Arcade style video games Broadway Deli in Saratoga Springs',
    )
    assert deli.matched
    assert deli.reason == 'strong_positive'

    utah = match_post(
        'Via KSL 5 News: Semi-tractor driver charged in Saratoga Springs crash '
        'that killed 13-year-old boy #Utah'
    )
    assert not utah.matched


def test_capitol_search_warrants_troy_tribune_albany_officials_1221() -> None:
    """2026-12-21 audit FPs: Capitol search warrants / Troy Tribune / Albany officials energy."""
    warrants = match_post(
        'New York Sets 72-Hour Deadline for Search Warrants Served on Covered '
        'Online Platforms\n\n'
        'File photo: The New York State Capitol in Albany. Connor Scott '
        "McManus/Pexels. New York Gov. Kathy Hochul's office announced Sunday "
        'that she signed a law requiring certain large online platforms to '
        'comply with qualifying search warrants within 72 hours.'
    )
    assert not warrants.matched
    assert warrants.reason == 'hard_negative:hochul_albany_capitol_file_photo'

    warrants_rescue = match_post(
        'Hochul signed the search-warrant deadline after testimony at Empire State Plaza in Albany.'
    )
    assert warrants_rescue.matched

    tribune = match_post(
        '“New York man sentenced for involvement in business email phishing '
        'scam” — The Troy Times Tribune\n\n#PhishingNews #Scam #Phishing',
        alt_text=(
            'White text on a dark blue background reads, “New York man '
            'sentenced for involvement in business email phishing scam”. '
            'Underneath, The Troy Times Tribune is listed as the source.'
        ),
    )
    assert not tribune.matched
    assert tribune.reason == 'hard_negative:troy_times_tribune'

    tribune_rescue = match_post(
        'The Troy Times Tribune covers a River Street fire in downtown Troy tonight.'
    )
    assert tribune_rescue.matched

    energy = match_post(
        'New York’s Energy Crossroads #NYISO #ElectricBills #EnergyCrisis '
        '#RenewableEnergy #ClimatePolicy #PowerGrid',
        alt_text=(
            'New York’s Energy Crossroads - Cozzy Energy Solutions Albany '
            'officials are facing mounting pressure to address escalating '
            'electric costs and concerns about power reliability following the '
            'recent mid-term elections, which saw record Democratic majorities '
            'elected to the New York State Senate and Assembly. Acknowledging '
            'the challenges, lawmakers are reassessing the state’s timeline for '
            'transitioning away from fossil fuels'
        ),
    )
    assert not energy.matched
    assert energy.reason == 'hard_negative:albany_officials_statewide_energy'

    energy_rescue = match_post(
        'Albany officials toured Lark Street microgrids with Common Council '
        'after the NYISO briefing.'
    )
    assert energy_rescue.matched


def test_capitol_dignity_dateline_wrgb_metonym_1222() -> None:
    """2026-12-22 audit FPs: Capitol Dignity / dateline policy / WRGB / metonym."""
    dignity = match_post(
        'Hochul Signs Traveling With Dignity Act, With Changes Still Ahead\n\n'
        'New York State Capitol, Albany, file photo: Carol M. Highsmith / '
        'Library of Congress (cropped). New York Gov. Kathy Hochul signed the '
        'Traveling With Dignity Act on Dec. 19. It calls for adult-sized '
        'changing tables at certain public venues.'
    )
    assert not dignity.matched
    assert dignity.reason == 'hard_negative:hochul_albany_capitol_file_photo'

    medicaid = match_post(
        'Federal Medicaid Funding for New York Social Adult Day Care Ends '
        'March 19\n\n'
        'File photo: New York state government buildings on State Street in '
        "Albany, May 2022. Federal Medicaid funding under New York's waiver "
        'for social adult day care will end March 19, 2027.'
    )
    assert not medicaid.matched
    assert medicaid.reason == 'hard_negative:albany_capitol_file_photo_medicaid'

    grants = match_post(
        'New York Awards $72.4 Million to 268 Local Law Enforcement Agencies\n\n'
        'File photo: The New York State Capitol in Albany. New York awarded '
        '$72.4 million Monday to help 268 local law enforcement agencies '
        'outside New York City buy technology.'
    )
    assert not grants.matched
    assert grants.reason == 'hard_negative:albany_capitol_file_photo_law_enforcement'

    senate = match_post(
        'Moderate suburban and upstate Democrats pushed back against a bid by '
        'Mayor Zohran Mamdani and DSA allies to elevate State Sen. Julia '
        'Salazar to New York State Senate leadership.',
        alt_text=(
            'New York State Capitol in Albany with inset portraits of state '
            'Sen. Julia Salazar and Senate Majority Leader Shelley Mayer'
        ),
    )
    assert not senate.matched
    assert senate.reason == 'hard_negative:albany_capitol_file_photo_senate_leadership'

    shake = match_post(
        'amsterdamnews.com/news/2026/12...',
        alt_text=(
            'How state assemblymember Phara Souffrant Forrest is looking to '
            'shake up Albany in her new term'
        ),
    )
    assert not shake.matched
    assert shake.reason == 'hard_negative:albany_statehouse_metonym'

    lobby = match_post(
        'Waymo wants New York. Cab drivers, Uber, and a task force stand in '
        'the way. #Waymo #Robotaxis',
        alt_text=(
            'Waymo is lobbying Albany to legalize robotaxis statewide while '
            'New York City launches its own task force.'
        ),
    )
    assert not lobby.matched
    assert lobby.reason == 'hard_negative:albany_statehouse_metonym'

    fair_price = match_post(
        'A returning customer receives a special offer from their favorite local business.',
        alt_text=(
            "3C Statement on Governor Hochul's Veto of the One Fair Price "
            'Act - Connected Commerce Council ALBANY, N.Y. (December 19, '
            '2026) — Connected Commerce Council (3C) Executive Director '
            "released the following statement in response to Governor Hochul's "
            'veto of the One Fair Price Act.'
        ),
    )
    assert not fair_price.matched
    assert fair_price.reason == 'hard_negative:albany_wire_statewide_hochul_policy'

    data_centers = match_post(
        'ICYMI: How NY Gov. Hochul Can Protect New Yorkers from Data Centers\n\n'
        'Albany, N.Y. — Over the weekend, a new op-ed outlined how Governor '
        'Hochul can protect New Yorkers from rising energy bills tied to '
        'data centers.'
    )
    assert not data_centers.matched
    assert data_centers.reason == 'hard_negative:albany_wire_statewide_hochul_policy'

    veterans = match_post(
        "Our veterans and their families shouldn't have to struggle to find "
        'out what care options are available for them at home.',
        alt_text=(
            "Bill to expand notice of veterans' home care services "
            'signed into law - The River Reporter Albany, NY – Governor '
            'Hochul signed bill A7627B/S7786B into law to authorize the '
            'Department of Veterans’ Services to collaborate with relevant '
            'offices.'
        ),
    )
    assert not veterans.matched
    assert veterans.reason == 'hard_negative:albany_wire_statewide_hochul_policy'

    aoc = match_post(
        'New York Gov. Kathy Hochul Endorses AOC to Replace Chuck Schumer in Senate',
        alt_text=(
            'ALBANY, NEW YORK — New York Democratic Gov. Kathy Hochul '
            'endorsed Rep. Alexandria Ocasio-Cortez for U.S. Senate.'
        ),
    )
    assert not aoc.matched
    assert aoc.reason == 'hard_negative:albany_wire_statewide_hochul_policy'

    wrgb = match_post(
        '“Our law ensures that law enforcement gets timely access to the '
        'evidence they need from these platforms.” – Senator Michelle Hinchey '
        'cbs6albany.com/news/local/n...',
        alt_text=(
            'New law sets 72-hour deadline for social media platforms to '
            'respond to search warrants WRGB CBS 6 provides local news, '
            'weather forecasts, traffic updates, notices of events and items '
            'of interest in the community, sports and entertainment '
            'programming for Albany, New York and nearby towns.'
        ),
    )
    assert not wrgb.matched
    assert wrgb.reason == 'hard_negative:wrgb_about_boilerplate'

    plaza = match_post(
        'Hochul signed the Traveling With Dignity Act after a briefing at '
        'Empire State Plaza in Albany.'
    )
    assert plaza.matched

    climate = match_post(
        'Albany releases first draft climate action plan in 15 years, mayor '
        'says\n\n'
        "ALBANY, N.Y. (WRGB) — Albany's mayor says her city has developed a "
        'draft climate action plan for the first time in 15 years.'
    )
    assert climate.matched

    lark = match_post(
        'Waymo is lobbying Albany after a Lark Street small-business forum with the Common Council.'
    )
    assert lark.matched


def test_albany_wire_measles_journalism_fishing_and_from_saratoga_1223() -> None:
    """2026-12-23 audit: statewide Albany wires drop; from Saratoga Springs keeps."""
    measles = match_post(
        'New York measles cases pass 500 as outbreak grows, with two deaths '
        "this year\n\nAlbany, Dec 22 (SocialNews.XYZ) — New York's measles "
        'outbreak passed 500 cases on Tuesday, the state health department '
        'reported, as the highly contagious disease continues to spread '
        'across the country.'
    )
    assert not measles.matched
    assert measles.reason == 'hard_negative:albany_wire_statewide_measles'

    stalking = match_post(
        '#NewYork Gov. Kathy #Hochul signed 4 laws expanding protections for '
        '#stalking, #harassment & domestic violence.',
        alt_text=(
            'Hochul Signs Four Laws Expanding Protections For Stalking, '
            'Domestic Violence Victims ALBANY, N.Y. (VINnews) — New York '
            'Gov. Kathy Hochul signed four bills Monday aimed at '
            'strengthening protections for victims of stalking, harassment, '
            'domestic violence and other crimes.'
        ),
    )
    assert not stalking.matched
    assert stalking.reason == 'hard_negative:albany_wire_statewide_hochul_policy'

    period = match_post(
        '“Period products should be as commonly accessible in public '
        'restrooms as soap and toilet paper.” — Senator Michelle Hinchey',
        alt_text=(
            'New law requires free period products in state-owned public '
            'buildings ALBANY – Governor Kathy Hochul has signed legislation '
            'requiring public buildings owned and operated by the state '
            'Office of General Services to provide free period products.'
        ),
    )
    assert not period.matched
    assert period.reason == 'hard_negative:albany_wire_statewide_hochul_policy'

    journalism = match_post(
        "Strong local news depends on journalists. New York's $30M-a-year "
        'tax credit helps outlets keep them and hire more.',
        alt_text=(
            'Local News Organizations Across New York Celebrate Historic '
            'Investment in Local Journalism ALBANY, N.Y. — The Empire State '
            'Local News Coalition celebrated New York’s nation-leading '
            'journalism tax credit.'
        ),
    )
    assert not journalism.matched
    assert journalism.reason == 'hard_negative:albany_wire_statewide_journalism_tax'

    fishing = match_post(
        'NY sets new freshwater fishing rules for walleye, northern pike – '
        'Troy Record\n\n'
        'ALBANY, N.Y. — The New York State Department of Environmental '
        'Conservation adopted northern pike and walleye fishing regulations.'
    )
    assert not fishing.matched
    assert fishing.reason == 'hard_negative:albany_wire_statewide_fishing'

    refugees = match_post(
        'New York is built on the strength of immigrants and refugees. Over '
        'the past decade, refugee arrivals have contributed to population '
        'and economic growth across upstate New York.',
        alt_text=(
            'Refugees contribute to population growth in upstate cities In '
            'an analysis of state and federal data, the Times Union found '
            'most refugees resettled in five upstate counties, supporting '
            'population growth.'
        ),
    )
    assert not refugees.matched
    assert refugees.reason == 'hard_negative:times_union_statewide_upstate'

    from_saratoga = match_post(
        'Drove down to Croton in Westchester County from Saratoga Springs '
        'and back today for the Christmas Cassoulet Quest.'
    )
    assert from_saratoga.matched

    local_measles = match_post(
        'Two cases of measles have been reported in the Capital Region for '
        'the first time this season.'
    )
    assert local_measles.matched

    plaza = match_post(
        'Hochul signed a period products bill after a briefing at Empire State Plaza in Albany.'
    )
    assert plaza.matched

    tu_local = match_post(
        'The Times Union covers refugee resettlement at Albany County’s '
        'welcome center on Lark Street.'
    )
    assert tu_local.matched

    utah = match_post('Traffic backup near Saratoga Springs, UT this morning.')
    assert not utah.matched


def test_albany_wire_pardon_and_today_in_albany_bills_1224() -> None:
    """2026-12-24 audit: Albany dateline pardons and Today-in-Albany bills drop."""
    pardon = match_post(
        'New York governor pardons 50 Cent for 1994 drug convictions, along '
        'with rapper Shyne\n\n'
        'Albany, Dec 22 (SocialNews.XYZ) — New York Governor Kathy Hochul on '
        "Tuesday pardoned rapper Curtis '50 Cent' Jackson for two drug "
        'convictions dating back to 1994.'
    )
    assert not pardon.matched
    assert pardon.reason == 'hard_negative:albany_wire_statewide_pardon'

    today_bills = match_post(
        "Today in Albany. Since yesterday's edition: 103 bills introduced. #NYleg #nypol",
        alt_text=(
            'New York today on Statehouse Sunshine Statehouse Sunshine · '
            'Track your reps: who brings each bill, what they are paid, and '
            'where it sits.'
        ),
    )
    assert not today_bills.matched
    assert today_bills.reason == 'hard_negative:albany_statehouse_metonym'

    plaza = match_post(
        'Hochul pardoned a neighborhood organizer after a briefing at Empire State Plaza in Albany.'
    )
    assert plaza.matched

    lark = match_post(
        'Today in Albany: twelve bills introduced at the Lark Street civic '
        'forum with the Common Council.'
    )
    assert lark.matched

    kennedy = match_post(
        'In a career that spanned seven decades, William Kennedy put his '
        'hometown of Albany, N.Y., on the literary map.'
    )
    assert kennedy.matched


def test_multi_metro_hiring_and_kalb_if_not_1225() -> None:
    """2026-12-25 audit: statewide nursing roster drops; if-not KALB ACARS keeps."""
    nursing = match_post(
        'Have a passion for nursing? Become a Nursing Home Surveyor/'
        'Complaint Investigator today!\n\n'
        'We are looking for New York-licensed registered nurses in Syracuse, '
        'Albany, Central Islip, New Rochelle, and New York City.\n\n'
        'Check out our open positions here: workforcenow.adp.com/mascsr/defau...'
    )
    assert not nursing.matched
    assert nursing.reason == 'hard_negative:albany_statewide_multi_metro_hiring'

    county_hire = match_post(
        'Albany County is hiring nursing home surveyors for positions on '
        'Lark Street near the Common Council chambers.'
    )
    assert county_hire.matched

    kalb = match_post(
        'Air to Ground Message:\n\n'
        'WINDS R GNARLY POSSIBLE LOW VIS WHERE WOULD U HAVE US GO IF NOT KALB '
        'IFIFIFIFIF\n\n'
        'Area: Virginia, USA\n'
        'Type: Bombardier CRJ900\n'
        'A: #a058dea3c82\n'
        'F: #f7b4a96c04d'
    )
    assert kalb.matched
    assert kalb.reason == 'strong_positive'

    kalb_tv = match_post(
        'KALB News at 6: Alexandria city council approved the budget tonight in Louisiana.'
    )
    assert not kalb_tv.matched

    german = match_post('Schönes Kalb!')
    assert not german.matched


def test_northshire_spac_year_troy_rewind_1226() -> None:
    """2026-12-26 audit: bare Northshire drops; SPAC 2004 / Troy Rewind keep."""
    hometown = match_post(
        'Got a gift card to my hometown bookstore (Northshire Bookstore). What should I get?'
    )
    assert not hometown.matched

    manchester = match_post('Stopped by Northshire Bookstore in Manchester Center, Vermont.')
    assert not manchester.matched

    saratoga = match_post('Browsing Northshire Bookstore in Saratoga Springs this afternoon.')
    assert saratoga.matched
    assert saratoga.reason == 'strong_positive'

    broadway = match_post('Met friends at Northshire on Broadway.')
    assert broadway.matched
    assert broadway.reason == 'strong_positive'

    spac2004 = match_post(
        'I should have just hung it up after SPAC 2004. Cause in the back of '
        "my mind I know I'll probably never witness jams that good ever again. "
        "But of course I'll keep on chasing."
    )
    assert spac2004.matched
    assert spac2004.reason == 'strong_positive'

    blank = match_post(
        'Five years, three firms, two SPAC deals and a bankruptcy are the '
        "hallmarks of the nominee's stint in the tech industry."
    )
    assert not blank.matched

    troy_rewind = match_post(
        'Merry Christmas from all of us here at Troy Rewind! We will be back '
        'to our regular hours starting tomorrow.'
    )
    assert troy_rewind.matched
    assert troy_rewind.reason == 'strong_positive'

    troy_hudson = match_post(
        'u look easy free foot wing painted scene',
        alt_text=(
            'late Summer mushrooms from a decade or so ago in the climbing '
            'hills above the Hudson river where Troy bleeds into a more '
            'rural setting'
        ),
    )
    assert troy_hudson.matched
    assert troy_hudson.reason == 'strong_positive'


def test_albany_nyc_search_foil_and_schoharie_esperance_1228() -> None:
    """2026-12-28 audit: NYC travel-search foil drops; Schoharie/Esperance keep."""
    foil = match_post(
        'The hallmark of a good travel app is that, when I type “New York” or '
        '“NYC” into the search box, it figures out I want to go to the largest '
        'city in the country and doesn’t suggest Albany as the first result.'
    )
    assert not foil.matched
    assert foil.reason == 'hard_negative:albany_nyc_search_foil'

    moved = match_post('Moved from NYC to Albany for outdoor activities.')
    assert moved.matched

    plaza = match_post('Booked a weekend near Empire State Plaza in Albany after a NYC trip.')
    assert plaza.matched

    creek = match_post('Schoharie Creek Preserve\nEsperance, NY')
    assert creek.matched
    assert creek.reason == 'strong_positive'

    county = match_post(
        'Winter Storm Warning issued for Schoharie County, New York. '
        'Hazardous conditions are expected by 7:00 AM on December 28.'
    )
    assert county.matched
    assert county.reason == 'strong_positive'

    # French "espérance" / Tunisia football must not keep via Esperance.
    french = match_post("Depuis 2008, l'espérance de vie sans incapacité à 65 ans a augmenté.")
    assert not french.matched
