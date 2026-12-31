"""Capital Region post matcher.

Rejects the main SkyFeed false positives:
- Albany Park (Chicago), New Albany (MS/IN), other U.S. Albanys
- French "colonie", NFL "JC Latham", Saratoga Springs UT
- Bare town names without NY / local context

Also aims for recall without placenames via author allowlists, soft author
priors (earned only from decider keeps, which let a bare ambiguous place reach
the decider), a resident tier (the same mention-lane keeps let no-placename
posts reach a separate decider prompt), and event/venue cues (local venue +
upcoming-event phrasing). A checked-in gazetteer resolves known place
homographs to Capital Region vs other-region entities. Jetstream ``langs`` can
drop French *colonie* without NY cues. Ambiguous leftovers and event
near-misses route to a small linear classifier. The regex floor proposes
candidates; an optional content decider is authoritative for every positive
candidate. Precision stays strict for ambiguous bare names unless a soft prior
or classifier keep applies; see README matching policy and BACKLOG.md.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from server.classifier import ClassifierModel, classify_candidate
from server.decider import (
    DECISION_KEEP_PREFIX,
    DECISION_REJECT_PREFIX,
    DECISION_UNSCORED_PREFIX,
    PROMPT_MENTION,
    PROMPT_RESIDENT,
    DecisionBackend,
)
from server.gazetteer import Gazetteer, default_gazetteer
from server.thumbnails import load_thumbnails


@dataclass(frozen=True)
class MatchResult:
    matched: bool
    reason: str


# Unique phrases / places that almost always mean NY Capital Region.
_STRONG_POSITIVE = re.compile(
    r"""
    (?:
        # Word-boundary after ny — "Albany, NYPD" / "Albany, NYC" are not Albany, NY.
        albany\s*,?\s*(?:ny\b|n\.y\.|new\s+york)
      | \#albanyny\b
      | \#albany_ny\b
      # Word-boundary after region/district — "capital regional" (ES/LatAm) is not NY.
      | (?:new\s+york(?:'s)?\s+)?capital\s+(?:region|district)\b
      | greater\s+albany
      | albany\s+county
      | rensselaer\s+county
      # Common misspelling in Amtrak / rail posts ("Rensselear (Albany)").
      | \brensselear\b
      | schenectady\s+county
      | saratoga\s+county
      # Word-boundary: reject hashtag stuffing like #schenectadyparkcleanup.
      # Negative lookahead: cuisine "Schenectady-style" and Brooklyn
      # "Schenectady Ave" are not the city.
      | \bschenectady\b(?![\s-]+style\b)(?!\s+(?:ave(?:nue)?|av|st(?:reet)?)\b)
      | \bguilderland\b
      | \bniskayuna\b
      | \bwatervliet\b
      | \bcohoes\b
      | \bmenands\b
      # Troy neighborhood — #LansingburghNY photo cards often omit ", NY".
      | \blansingburgh\b
      | \#lansingburghny\b
      | loudonville
      | slingerlands
      | voorheesville
      | schaghticoke
      | hoosick\s+falls
      | wynantskill
      | poestenkill
      | \bschodack\b
      | \bduanesburg\b
      | \bdelanson\b
      # NWS / scanner copy often abbreviates East/North Greenbush.
      # Leading word boundary: "white Greenbush Bakery" must not match "e Greenbush".
      | \b(?:e\.?|east)\s+greenbush
      | \b(?:n\.?|north)\s+greenbush
      | mechanicville
      # Word boundary after "hills" so "Burnt hillside" (wildfire terrain) does not match.
      | burnt\s+hills\b
      | ballston\s+spa
      # Saratoga County hamlet — often paired with Saratoga Springs childhood copy
      # without ", NY" (distinct from Ballston Spa strong above).
      | ballston\s+lake\b
      # Cap Region Clifton Park — UK cricket ground gated in conflict helper.
      | clifton\s+park
      | averill\s+park
      # Wire datelines often use "N.Y." with periods.
      | saratoga\s+springs\s*,?\s*(?:ny|n\.y\.|new\s+york)
      # Concert/bootleg cards often say "Live in Saratoga Springs" without ", NY".
      # Livestream / reading cards say "live from Saratoga Springs" the same way.
      # First-person "I'm in Saratoga Springs this weekend" likewise omits ", NY".
      # "this concert in Saratoga Springs" travel posts similarly omit ", NY".
      # Utah / Disney conflicts still gate non-NY resorts.
      | live\s+(?:in|at|from)\s+saratoga\s+springs\b
      | i(?:['\u2019]?m|\s+am)\s+in\s+saratoga\s+springs\b
      | concert\s+(?:in|at)\s+saratoga\s+springs\b
      # "Phish at Saratoga Springs … after the concert" travel posts omit ", NY".
      | (?:phish|grateful\s+dead)\s+at\s+saratoga\s+springs\b
      | \bat\s+saratoga\s+springs\b[\s\S]{0,120}\bconcert\b
      | \bconcert\b[\s\S]{0,120}\bat\s+saratoga\s+springs\b
      # Ticket / review cards say "show in Saratoga Springs" or "Saratoga Springs show"
      # without ", NY". Utah / Disney conflicts still gate non-NY resorts.
      | show\s+(?:in|at)\s+saratoga\s+springs\b
      | saratoga\s+springs\s+show\b
      # Civic / wellness summits and conferences often omit ", NY".
      # Allow a short hashtag / handle run between the city and the event noun
      # ("Saratoga Springs #Walk2Connect workshop").
      | (?:summit|conference|workshop|meetup|expo)\s+(?:in|at)\s+saratoga\s+springs\b
      | saratoga\s+springs(?:[\s\#@]+[\w'-]+){0,4}\s+(?:summit|conference|workshop|meetup|expo)\b
      # Distinctive Saratoga Springs venues / companies often omit ", NY".
      | saratoga\s+music\s+hall\b
      | home\s+made\s+theater\b
      | saratoga\s+springs\s+theater\b
      | gideon\s+putnam\b
      # Palette / coworking cards often say "Saratoga coworking" without Springs or ", NY".
      | saratoga(?:\s+springs)?\s+coworking\b
      | coworking[\s\S]{0,48}saratoga(?:\s+springs)?\b
      # Amtrak station code / obstruction copy often omits ", NY".
      | saratoga\s+springs\s*\(\s*sar\s*\)
      | south\s+of\s+saratoga\s+springs\b
      # Early-voting / ballot cards name the city without ", NY".
      | saratoga\s+springs[\s\S]{0,80}\b(?:vote|voting|ballot|election)\b
      | \b(?:vote|voting|ballot|election)[\s\S]{0,80}saratoga\s+springs\b
      # Require a word boundary after "ny" so "Troy Nyhammer" does not match.
      | (?<!\d\s)(?<![\w.])troy(?![\w@.-])\s*,?\s*(?:ny\b|n\.y\.|new\s+york)
      | boght\s+corners
      # Word boundary so @newtonvillebooks.bsky.social (Newton MA) does not match.
      | \bnewtonville\b
      | \bcoeymans\b
      # Word boundary: Belgian sculptor "van Helderbergh" must not match.
      | \bhelderbergs?\b
      # Cap Region Altamont cues only — bare "Altamont" stays ambiguous (CA festival / band names).
      | \baltamont-based\b
      | altamont\s+fair
      | altamont(?:\s*,)?\s*ny\b
      | empire\s+state\s+plaza
      | albany\s+capital\s+center
      | albany\s+mayor\b
      | albany['\u2019]?s\s+corporation\s+counsel\b
      | corporation\s+counsel[\s\S]{0,80}\balbany\b
      | \balbany\b[\s\S]{0,80}corporation\s+counsel\b
      # City of Albany legislature — often in cards without ", NY".
      | albany['\u2019]?s\s+common\s+council\b
      | albany\s+common\s+council\b
      | common\s+council[\s\S]{0,80}\balbany\b
      | \balbany\b[\s\S]{0,80}common\s+council\b
      # Municipal "City of Albany" wires often omit ", NY" and otherwise fall
      # through as bare Albany. Oregon / Georgia namesakes stay gazetteer-other.
      | city\s+of\s+albany\b
      | university\s+at\s+albany
      | \bualbany\b
      | \balbany\.edu\b
      | suny\s+albany
      # Albany music venue — often listed as "Albany: … @ Lark Hall" without ", NY".
      # Leading word boundary: "Peter Clark Hall" (Guelph) must not match "lark Hall".
      | \blark\s+hall\b
      # Palace Theatre (Albany) — possessive / adjacent forms, or same-card Albany.
      | albany['\u2019]?s\s+palace\s+(?:theatre|theater)
      | albany\s+palace\s+(?:theatre|theater)
      | palace\s+(?:theatre|theater)\s+(?:albany|in\s+albany)
      | \bpalace\s+(?:theatre|theater)\b[\s\S]{0,160}\balbany\b
      | \balbany\b[\s\S]{0,160}\bpalace\s+(?:theatre|theater)\b
      # Madison Theatre (Albany Pine Hills) restoration / vandalism cards often
      # pair the venue with Albany without ", NY". Long GoFundMe bodies can put
      # Albany in the post text and Madison Theatre only in the card title.
      | madison\s+theat(?:re|er)\b[\s\S]{0,320}\balbany\b
      | \balbany\b[\s\S]{0,320}madison\s+theat(?:re|er)\b
      # Common Roots Brewery (Albany) — Big Gay Market / vendor cards often omit
      # ", NY". Bare "common roots" ancestry / geology stays out unless Albany
      # or an explicit brewery / market-at cue is present.
      | common\s+roots\s+(?:brewery|brewing)\b
      | market\s+at\s+common\s+roots\b
      | common\s+roots\b[\s\S]{0,80}\balbany\b
      | \balbany\b[\s\S]{0,80}common\s+roots\b
      # Albany for All municipal grant program — cards often omit ", NY".
      | albany\s+for\s+all\b
      # Curtain Call Theatre (Latham) — often omits ", NY".
      | curtain\s+call\s+(?:theatre|theater)\b
      # Capital Repertory Theatre (Albany) — hashtag #CapitalRep often omits venue cues.
      | \#?capitalrep\b
      | capital\s+rep(?:ertory)?\b
      | proctors\s+collaborative\b
      # Schenectady Proctors Theatre — apostrophe / handle forms often omit ", NY".
      | proctor['\u2019]?s\s+(?:theatre|theater)\b
      | proctors\s+(?:theatre|theater)\b
      | \#?atproctorstheatre\b
      | @atproctorstheatre\b
      # Proctors' Mighty Wurlitzer / organ Goldie cards often omit Theatre / ", NY".
      | proctor['\u2019]?s?\s+(?:mighty\s+)?wurlitzer\b
      | \bproctors\b[\s\S]{0,80}\b(?:mighty\s+)?wurlitzer\b
      | \b(?:mighty\s+)?wurlitzer\b[\s\S]{0,80}\bproctors\b
      | \bproctors\b[\s\S]{0,60}\borgan\s*,?\s*goldie\b
      | organ\s*,?\s*goldie[\s\S]{0,60}\bproctors\b
      # Interstate 787 — require I-/interstate/route prefix. Bare "on 787" matches
      # medical PR ("Study on 787 Brain Tumor Patients"). Maryland "Route 787"
      # (Takoma Park / Flower Ave) is gated by _route_787_md_conflict.
      | \b(?:i-?|interstate\s+|route\s+|ny\s+)787\b
      | \bon\s+i-?787\b
      | local\s*518
      # Prefer #518ny / #518area — bare #518 collides with train/jersey numbers.
      # Local sports/outdoors tags (#518hoops, #518outdoors) are Cap Region signal.
      | \#518(?:ny|area|outdoors|hoops|hockey|bowling)\b
      # Hashtag forms omit the space inside "capital region/district".
      # Trailing ny / _ny (#capitalregionny) is a common local spelling.
      | \#capital(?:region|district)(?:ny|_ny)?\b
      | \#albanycounty\b
      | \#waterford(?:ny|_ny)\b
      | reddit\.com/r/albany\b
      | \br/albany\b
      | saratoga\s+springs\s+police
      | saratoga\s+casino
      | saratoga\s+race\s+course
      # Common phrasing inserts "Springs" before Performing Arts Center.
      | saratoga(?:\s+springs)?\s+performing\s+arts\s+center
      # Fan / guest cards often omit ", NY" for the annual Albany Comic Con.
      | albany\s+comic\s+con\b
      # Saratoga Springs city-center con cards often say "Saratoga Comic Con"
      # without "Springs" / ", NY".
      | saratoga\s+comic\s+con\b
      # Saratoga Race Course training facility (tourism / race-day copy).
      | oklahoma\s+training\s+track
      | national\s+museum\s+of\s+racing
      # Horse-racing debut copy often omits "Race Course".
      | debut\s+at\s+saratoga\b
      # Travers / Midsummer Derby / "Saratoga feature" wires often omit ", NY".
      # Negative lookahead: Assassin's Creed "the Travers brothers" is not the stakes.
      | travers\s+stakes\b
      | travers\s+(?:day|weekend)\b
      | \bthe\s+travers\b(?!\s+brothers?\b)
      | \bahead\s+of\s+(?:the\s+)?travers\b
      | \bwins?\s+(?:the\s+)?travers\b
      | travers\s+at\s+saratoga\b
      | midsummer\s+derby\b
      | saratoga\s+feature\b
      # Distinctive Cap Region restaurant — bizjournals cards often omit ", NY".
      | \btipsy\s+taco(?:\s+cantina)?\b
      | brook\s+tavern\b
      # Revolutionary War campaign / battlefield copy often omits ", NY".
      | saratoga\s+campaign\b
      | battles?\s+of\s+saratoga\b
      # Burgoyne / Stillwater battlefield tourism often omits ", NY".
      | \bburgoyne\b[\s\S]{0,120}\bstillwater\b
      | \bstillwater\b[\s\S]{0,120}\bburgoyne\b
      | \b1777\b[\s\S]{0,120}\bstillwater\b
      | \bstillwater\b[\s\S]{0,120}\b1777\b
      # Albany Pine Bush Observatory (not only the Preserve trails).
      | pine\s+bush\s+observatory\b
      # Town of Halfmoon civic copy often omits ", NY".
      | town\s+of\s+halfmoon\b
      | halfmoon\s+(?:town\s+)?(?:board|council|ceremony|ceremonies)\b
      # Town of Malta / GlobalFoundries campus copy often omits ", NY".
      # Require campus/in-Malta/NY cues so trending-word clouds pairing both
      # tokens without locality do not keep. NY fab-operator wires also keep.
      | town\s+of\s+malta\b
      | malta\s+(?:town\s+)?(?:board|council|planning)\b
      | globalfoundries[\s\S]{0,120}(?:
            \bin\s+malta\b|\bat\s+malta\b|malta\s+campus\b|malta\s*,?\s*ny\b
          | fabs?\s+in\s+new\s+york\b
          | semiconductor\s+fabs?\s+in\s+new\s+york\b
          )
      | (?:
            \bin\s+malta\b|\bat\s+malta\b|malta\s+campus\b|malta\s*,?\s*ny\b
          | fabs?\s+in\s+new\s+york\b
          | semiconductor\s+fabs?\s+in\s+new\s+york\b
          )[\s\S]{0,120}globalfoundries
      # Albany NanoTech Complex / NanoFab Reflection (NY Creates) chipmaking
      # cards often omit ", NY" and otherwise fall through as bare Albany.
      | albany\s+nanotech\b
      | albany\s+nanofab\b
      | nanofab\s+reflection\b
      # Anderon (IBM / NY Creates quantum foundry in Albany) partnership cards
      # often omit ", NY" and otherwise fall through as no_match / geotag spam.
      | \banderon\b
      # Dove & Hudson (Albany secondhand bookstore) visit / treasure cards often
      # omit ", NY" and otherwise fall through as bare Albany.
      | dove\s*(?:&|and)\s*hudson\b
      # Golden Leaf Books (Waterford NY indie bookstore) event / rescue cards
      # often omit ", NY" and otherwise fall through as bare Waterford.
      | golden\s+leaf\s+books?\b
      # Albany Symphony Orchestra holiday / concert cards often omit ", NY"
      # and otherwise fall through as bare Albany.
      | albany\s+symphony\b
      # Dual-city NY tour cards ("Albany and Brooklyn Shows" / performances)
      # name Cap Region dates without ", NY".
      | albany\s+and\s+brooklyn\s+shows?\b
      | performances?\s+in\s+albany\s+and\s+brooklyn\b
      # Shaker Outpost (Chatham NY gallery / general store) NYT / visit cards
      # often omit ", NY" and otherwise fall through as no_match.
      | shaker\s+outpost\b
      # Albany Afghan community feature cards often omit ", NY".
      | albany(?:[\u2019\']s)?\s+afghan
      | afghan(?:s)?\b[\s\S]{0,100}\b(?:home|community|population)\b[\s\S]{0,80}\balbany\b
      | \balbany\b[\s\S]{0,100}\bafghan(?:s)?\b[\s\S]{0,60}\b(?:home|community|population)\b
      # Town of Bethlehem NY civic / library copy often omits ", NY".
      # Exclude Christmas carol "little town of Bethlehem".
      # Require "planning board" — bare "Bethlehem Planning Commission" is
      # Bethlehem, PA (city commission), not the NY town board.
      | (?<!little\s)town\s+of\s+bethlehem\b
      | bethlehem\s+(?:town\s+)?(?:board|council)\b
      | bethlehem\s+(?:town\s+)?planning\s+board\b
      | town\s+board[\s\S]{0,120}\bbethlehem\b
      | \bbethlehem\b[\s\S]{0,120}town\s+board
      | bethlehem\s+public\s+library\b
      # Distinctive Cap Region transit / parks / venues / festivals.
      | \bcdta\b
      | howe\s+caverns?\b
      | secret\s+caverns?\b
      # Howes Cave hamlet / Iroquois Museum tourism often omit ", NY".
      | howes?\s+cave\b
      | iroquois\s+museum\b
      | \buss\s+slater\b
      # Cap Region LarkFest / Lark Fest / #larkfest — not idiomatic British "larkfest".
      | (?-i:\bLarkFest\b|\bLark\s+Fest\b)
      | \#larkfest\b
      | \bpearlpalooza\b
      # Five Rivers Environmental Education Center (Delmar) — not idiomatic "five rivers".
      | five\s+rivers\s+environmental(?:\s+education(?:\s+center)?)?\b
      | five\s+rivers[\s\S]{0,60}(?:
            delmar|wildlife|nature\s+center|education\s+center
          )
      | (?:
            delmar|wildlife|nature\s+center|education\s+center
          )[\s\S]{0,60}five\s+rivers
      | indian\s+ladder(?:\s+trail)?\b
      | thacher\s+park\b
      # Troy's Collar City nickname — not generic "blue collar" / "blue-collar city".
      | (?<!blue\s)(?<!blue-)collar\s+city\b
      | canfield\s+casino\b
      | vischer\s+ferry\b
      | hart\s+cluett\b
      | burden\s+iron\s+works\b
      | bombers\s+burrito(?:\s+bar)?\b
      | \bwamc\b
      | siena\s+(?:college|saints)\b
      # Cap Region Siena basketball wire often omits College/Saints ("Siena hosts").
      # Do not bare-match Italian Siena tourism or Times/Siena national poll shorthand.
      | \bsiena\s+hosts\b
      | \bhosts\s+siena\b
      | \bsiena\s+(?:vs\.?|versus)\b
      | \bsiena\s+coming\s+off\b
      # Loudonville Franciscan campus / alumni recall without "Siena College".
      | franciscan\s+college[\s\S]{0,80}\balbany\b
      | \balbany\b[\s\S]{0,80}franciscan\s+college
      | \bfriars?\s+at\s+siena\b
      # RCA Nipper statue / 991 Broadway landmark cards often omit ", NY".
      | \bnipper\s+(?:statue|building|landmark)\b
      | \bnipper\b[\s\S]{0,100}991\s+broadway\b
      | 991\s+broadway\b[\s\S]{0,100}\bnipper\b
      # Citizen-portal compound geotag for Albany city/county NY copy.
      | \#albanycityalbanycounty\b
      # Cap Region downtown corridor — word-boundary so Clark Street stays out.
      | \blark\s+street\b
      # Central Ave / Avenue corridor cards often pair with Albany without ", NY".
      # Do not bare-match Central Ave alone (Hackensack / Long Island FPs).
      | central\s+ave(?:nue)?[\s\S]{0,60}\balbany\b
      | \balbany\b[\s\S]{0,60}central\s+ave(?:nue)?
      # State-politics / Albany civic copy often omits ", NY".
      | albany\s+democrats?\b
      | hochul[\s\S]{0,120}\balbany\b
      | \balbany\b[\s\S]{0,120}hochul
      | war\s+room\s+tavern\b
      # Suburban Council districts / towns often omit ", NY".
      # Bare "Ichabod Crane" is also the Sleepy Hollow character / song lyric.
      | ichabod\s+crane\s+(?:central\s+)?(?:school|district|csd)\b
      | ichabod\s+crane[\s\S]{0,100}\bvalatie\b
      | \bvalatie\b[\s\S]{0,100}ichabod\s+crane
      | \bvalatie\b
      | \bshenendehowa\b
      # Saratoga / RPI / Albany museums & halls often omit ", NY".
      | universal\s+preservation\s+hall\b
      | houston\s+field\s+house\b
      | albany\s+institute(?:\s+of\s+history\s*(?:&|and)\s*art)?\b
      # Colloquial reorder — "Albany art institute" for the same museum.
      | albany\s+art\s+institute\b
      # New Netherland Institute / Research Center (Albany State Library campus).
      | new\s+netherland\s+(?:institute|research\s+center)\b
      | \bnnrc\b[\s\S]{0,80}\balbany\b
      | \balbany\b[\s\S]{0,80}\bnnrc\b
      # America250 Revolutionary tourism with Stillwater (as with Saratoga).
      | \bamerica\s*250\b[\s\S]{0,120}\bstillwater\b
      | \bstillwater\b[\s\S]{0,120}\bamerica\s*250\b
      # Albany Washington Park market — distinctive enough without event cues.
      | washington\s+park\s+farmers?\s+markets?\b
      # Named Grade 1 / meet stakes at the Race Course often omit ", NY".
      | (?:h\.?\s*allen\s+)?jerkens(?:\s+memorial)?\b
      | \bgrade\s+[123i]+\s+forego\b
      | \b(?:the\s+)?forego\s+stakes\b
      | \bin\s+(?:the\s+)?forego\b
      | \bballerina\s+stakes\b
      | personal\s+ensign(?:\s+stakes)?\b
      | \bskidmore(?:\s+stakes)?\b[\s\S]{0,80}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,80}\bskidmore(?:\s+stakes)?\b
      # Skidmore College (Saratoga Springs) — not Skidmore, Owings & Merrill.
      | \bskidmore\s+college\b
      # Mentions often use the Bluesky handle without a space (@skidmorecollege).
      | \#?skidmorecollege\b
      | @skidmorecollege\b
      # Stewart's Shops (Cap Region convenience chain) recalls / store copy.
      | stewart['\u2019]?s\s+shops?\b
      # Saratoga Springs Route 50 corridor job / retail listings often omit ", NY".
      | saratoga\s+springs[\s\-–—,]{0,12}\d{0,6}\s*(?:rte|route)\s*50\b
      | (?:rte|route)\s*50\b[\s\S]{0,60}saratoga\s+springs\b
      # PIP Global Safety (Latham HQ) product wires often omit ", NY".
      | pip\s+global\s+safety\b
      # "Grade 1 runners at Saratoga" wires omit the word "stakes".
      | grade\s+[123i]+\b[\s\S]{0,80}\bat\s+saratoga\b
      | at\s+saratoga\b[\s\S]{0,80}grade\s+[123i]+\b
      # Win / victory wires: "6,000 wins … at Saratoga" without Race Course.
      # Do not cross an intervening "at <other track>" (Horseshoe Indy past-performance
      # cards: "won at this track … run at Saratoga").
      | \b(?:wins?|won|victory)\b(?:(?!\bat\s+(?!saratoga\b))[\s\S]){0,80}\bat\s+saratoga\b
      | \bat\s+saratoga\b(?:(?!\bat\s+(?!saratoga\b))[\s\S]){0,80}\b(?:wins?|won|victory)\b
      # Legal Aid / county-exec / South Albany Airport copy often omits ", NY".
      # Do not match Chicago "South Albany Avenue" / "South Albany Ave".
      | albany\s*/\s*amsterdam\b
      | albany\s+exec(?:utive)?\b
      | albany\s+county\s+exec(?:utive)?\b
      | south\s+albany\b(?!\s+(?:ave(?:nue)?|av|st(?:reet)?)\b)
      # NYS Executive Mansion wires often say "Albany" + "governor's mansion" without ", NY".
      | albany[\s\S]{0,100}governor['\u2019]?s\s+mansion\b
      | governor['\u2019]?s\s+mansion\b[\s\S]{0,100}albany
      # NWS / storm copy: Corinth NY cluster with Saratoga Springs (no ", NY").
      | \bcorinth\b[\s\S]{0,100}saratoga\s+springs\b
      | saratoga\s+springs\b[\s\S]{0,100}\bcorinth\b
      # SPAC / #SPAC next to Saratoga (avoid bare SPAC webinars without venue).
      | \#?spac\b[\s\S]{0,200}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,200}\#?spac\b
      # Amtrak station / jazz festival often omit ", NY".
      | amtrak[\s\S]{0,80}saratoga\s+springs\b
      | saratoga\s+springs[\s\S]{0,80}amtrak
      | saratoga\s+jazz\s+festival
      # Eastern PA corridor EV / road-trip cards name Cap Region Spa City without ", NY".
      # Scranton / Bucknell / Lewisburg imply NY Saratoga Springs (not Utah County).
      | \bscranton\b[\s\S]{0,100}saratoga\s+springs\b
      | saratoga\s+springs[\s\S]{0,100}\bscranton\b
      | \bbucknell\b[\s\S]{0,100}saratoga\s+springs\b
      | saratoga\s+springs[\s\S]{0,100}\bbucknell\b
      | \blewisburg\b[\s\S]{0,100}saratoga\s+springs\b
      | saratoga\s+springs[\s\S]{0,100}\blewisburg\b
      # Spa-city etymology / mineral-water history is NY Saratoga Springs (not Utah).
      | saratoga\s+springs[\s\S]{0,120}\b(?:
            mineral\s+(?:waters?|springs?)|soda\s+fountains?|belgian\s+springs
        )\b
      | \b(?:
            mineral\s+(?:waters?|springs?)|soda\s+fountains?|belgian\s+springs
        )\b[\s\S]{0,120}saratoga\s+springs
      # Saratoga Spa State Park cards often omit ", NY".
      | saratoga\s+spa\s+state\s+park\b
      | saratoga(?:\s+springs)?[\s\S]{0,80}\bspa\s+state\s+park\b
      | \bspa\s+state\s+park\b[\s\S]{0,80}saratoga(?:\s+springs)?\b
      # Tourism / race-week phrasing often omits ", NY".
      | play\s+the\s+ponies[\s\S]{0,80}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,80}play\s+the\s+ponies
      # Thoroughbred / OTTB / Fasig-Tipton sales often omit ", NY".
      # Require word boundaries so #delmarthoroughbredclub cannot pair with #saratoga.
      | (?:\bthoroughbreds?\b|\#?ottb\b|\baftercare\b)[\s\S]{0,100}saratoga(?:\s+springs)?\b
      | saratoga(?:\s+springs)?\b[\s\S]{0,100}(?:\bthoroughbreds?\b|\#?ottb\b|\baftercare\b)
      | fasig[-\s]?tipton[\s\S]{0,40}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,40}fasig[-\s]?tipton
      # Graded stakes copy often says "at Saratoga" without Springs/NY.
      | \bstakes\b[\s\S]{0,80}\bat\s+saratoga\b
      | at\s+saratoga\b[\s\S]{0,80}\bstakes\b
      # Battlefield NPS / tourism often omits ", NY".
      # Short "Saratoga National Park" appears in tour-road photo cards.
      | saratoga\s+battlefield\b
      | saratoga\s+national\s+(?:historical\s+)?park\b
      | \bbemus\s+heights\b
      | \bbemis\s+heights\b
      # Curly apostrophe (Freeman’s) appears in live AppView copy.
      # Require the possessive/plural ``s`` so "Freeman Farm Rd" (SC street) drops.
      | freeman['\u2019]?s\s+farm\b
      # Graded race titles / starts often omit "stakes" beside Saratoga.
      | christophe\s+clement[\s\S]{0,80}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,80}christophe\s+clement
      | glens\s+falls[\s\S]{0,80}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,80}glens\s+falls
      | \#saratogaracing\b
      | \#saratoga\b[\s\S]{0,120}\b(?:race|racing|stakes|turf|odds|handicap)\b
      | \b(?:race|racing|stakes|turf|odds|handicap)\b[\s\S]{0,120}\#saratoga\b
      # Race cards often say "6th race at Saratoga" or "Stakes Preview @ Saratoga".
      | \brace\b[\s\S]{0,40}\bat\s+saratoga\b
      | at\s+saratoga\b[\s\S]{0,40}\brace\b
      | \bstakes\b[\s\S]{0,80}@\s*saratoga\b
      | @\s*saratoga\b[\s\S]{0,80}\bstakes\b
      # Cross-country pick cards: "Saratoga – Race 5" (en/em dash or colon).
      | \bsaratoga\b[\s]*[\u2013\u2014\-:]\s*race\s*\d
      # DRF / stakes wires omit "the" ("Grade 2 Saratoga Special").
      | (?:the\s+|grade\s+[12]\s+)?saratoga\s+special\b
      | battles?\s+of\s+saratoga\b
      # America 250 / Revolutionary War copy often omits ", NY".
      | \b1777\b[\s\S]{0,100}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,100}\b1777\b
      # Race-meet wires often omit ", NY" ("remainder of Saratoga meet").
      | \bsaratoga\s+meet\b
      # Harness track / barn-fire wires often omit ", NY".
      | saratoga\s+springs\s+harness\s+track
      | harness\s+track[\s\S]{0,40}saratoga\s+springs
      # Thacher State Park / WildPlay adventure copy often omits ", NY".
      | thacher\s+state\s+park
      | wildplay\s+thacher
      # Moreau Lake State Park (Saratoga County) photo cards often omit ", NY".
      | moreau\s+lake(?:\s+state\s+park)?\b
      # Grafton Lakes State Park (Rensselaer County) photo cards often omit ", NY".
      # Prefer the park name so Grafton County NH / Grafton MA stay out.
      | grafton\s+lakes(?:\s+state\s+park)?\b
      # Compact hashtag form (no spaces) from park photo posts.
      | \#graftonlakes(?:statepark)?\b
      # Revolutionary War anniversary / tourism often omits ", NY".
      | \#saratoga250\b
      | \bburgoyne\b[\s\S]{0,120}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,120}\bburgoyne\b
      # Saratoga campaign wires often name Fort Schuyler / Oriskany without ", NY".
      | fort\s+schuyler[\s\S]{0,160}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,160}fort\s+schuyler
      | \boriskany\b[\s\S]{0,160}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,160}\boriskany\b
      # Maiden / race cards often say "races at Saratoga" without ", NY".
      | (?:maiden|races?|racing)\s+at\s+saratoga\b
      | \bat\s+saratoga\b[\s\S]{0,60}(?:maiden|stakes|races?\b)
      | maiden\s+watch[\s\S]{0,100}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,100}maiden\s+watch
      # CCC battlefield preservation wires often omit ", NY".
      | \bccc\b[\s\S]{0,80}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,80}\bccc\b
      # City of Rensselaer / RPI (county is already covered above).
      | rensselaer\s+polytechnic
      # Distinctive Saratoga Springs venues (often omit ", NY").
      # Accented "Caffè" is common in venue branding.
      # Compact @caffelena / caffelena handles omit the space.
      | caff[eèé]?\s*lena\b
      # South Troy house-concert venue — name is distinctive without ", NY".
      | troy\s+listening\s+room\b
      | high\s+rock\s+park\s+pavilions?\b
      # The Egg (Empire State Plaza) — co-occur with Albany; bare "egg" is too noisy.
      | \bthe\s+egg\b[\s\S]{0,80}\balbany\b
      | \balbany\b[\s\S]{0,80}\bthe\s+egg\b
      | \bthe\s+egg\s+presents\b
      | high\s+rock\s+park[\s\S]{0,80}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,80}high\s+rock\s+park\b
      # Local paper — reject hyphenated "Sun-Times union" (Chicago),
      # "Seattle Times union", and "New York Times Union" guild phrasing.
      # "current times" + "Union Busting" alt cards must not glue into Times Union.
      | (?<!york\s)(?<!seattle\s)(?<![\w-])times\s+union(?!\s+busting)\b
      # Aggregator Source: lines for Cap Region TV (national chamber-control /
      # Hochul×ground-stop / Source:+URL-only cards stay gated in
      # _local_tv_albany_national_source_conflict).
      | source:\s*(?:news\s*10|wnyt|wrgb|wten|wxxa|cbs\s*6|newschannel\s*13)\b
      # Cap Region incumbents / nicknames often appear without a place name.
      | \bsarah\s+rogerson\b
      | \b(?:jim(?:my)?\s+)?tedisco\b
      | \b(?:paul\s+)?tonko\b
      | \b(?:ron(?:ald)?\s+)?canestrari\b
      | \brensco\b
      | albany\s+business\s+review\b
      # Albany College of Pharmacy (and Health Sciences) — not bare Albany.
      | albany\s+college\s+of\s+pharmacy\b
      | albany\s+pharmacy\b
      # Albany Law School / Albany Law Review campus copy often omits ", NY".
      # Do not bare-match "Albany lawmakers" / "Albany law enforcement".
      | albany\s+law\s+(?:school|review)\b
      # Samuel S. Stratton VA Medical Center (Albany) — do not bare-match other Strattons.
      | albany\s+stratton\b
      | \bstratton\s+va\b
      # Albany Rowing Center Hudson river club copy often omits ", NY".
      | albany\s+rowing\s+center\b
      # Price Chopper / Market 32 (Golub Cap Region grocery) product wires.
      # Negative lookbehind: "Vincent Price Chopper" comedy / handle copy.
      | (?<!vincent\s)price\s+chopper\b
      | \bmarket\s*32\b
      # Troy waterfront venue; concert / review cards often omit ", NY".
      | hangar\s+on\s+the\s+hudson\b
      # SUNY Empire (Empire State University / College, Saratoga Springs HQ).
      # Do not bare-match "Empire 8" athletic conference / SUNY Poly Utica.
      | \bsuny\s+empire\b
      | empire\s+state\s+(?:college|university)\b
      # Albany Central Warehouse demolition / asbestos wires often omit ", NY".
      | albany['\u2019]?s\s+central\s+warehouse\b
      | central\s+warehouse[\s\S]{0,100}\balbany\b
      | \balbany\b[\s\S]{0,100}central\s+warehouse\b
      # Town of Saratoga / Schuylerville civic copy often omits ", NY".
      | \bschuylerville\b
      | saratoga\s+town\s+hall\b
      # Fort Miller (Washington County / Knox expedition) often omits ", NY".
      | \bfort\s+miller\b
      # Washington County (NWS Albany CWA) LSR brackets and civic cards.
      | washington\s+county\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
      | \[\s*washington\s+co,\s*ny\s*\]
      | \#washingtoncountyny\b
      # Fort Edward / Fort Ann (Washington County) scanner and history cards.
      | \bfort\s+edward\b
      | \bfort\s+ann\b
      # Lake George NY / Fort William Henry / Great Escape — require NY or venue.
      # Bare Lake George stays out (New Brunswick / Colorado / art titles).
      | lake\s+george\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
      | \#lakegeorgeny\b
      | fort\s+william\s+henry\b
      | great\s+escape[\s\S]{0,60}lake\s+george\b
      | lake\s+george[\s\S]{0,60}great\s+escape\b
      # IEMbot NWS Albany product lines (CWA cancels/extends/issues, incl. VT fringe).
      | \baly\s+(?:cancels|extends|issues|expires|continues|updates)\b
      # Schroon River (Warren/Essex; NWS Albany CWA) flood/LSR cards.
      | \bschroon\s+river\b
      # Greene County / Cairo (NWS Albany CWA) tourism and weather cards.
      | greene\s+county\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
      | \[\s*greene\s+co,\s*ny\s*\]
      | cairo\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
      # Schoharie County / Schoharie Creek (NWS Albany CWA) trail and weather cards.
      | schoharie\s+county\b
      | schoharie\s+creek\b
      # Town of Esperance (Schoharie County) — require NY; bare "espérance" is French.
      | esperance\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
      # Tomhannock Reservoir (Pittstown / Melrose, Rensselaer County) photo cards.
      | \btomhannock(?:\s+reservoir)?\b
      # Historic "Old Saratoga" (Schuylerville / Town of Saratoga) campaign copy.
      | \bold\s+saratoga\b
      # Compact #SaratogaCounty hashtags omit the space in "Saratoga County".
      | \#saratogacounty\b
      # Albany Riverfront Jazz Festival / Jennings Landing often omit ", NY".
      | albany\s+riverfront\s+jazz
      | jennings\s+landing\b
      # Town of Rotterdam community orgs often omit ", NY".
      | rotterdam\s+community\s+center\b
      # Troy Powers Park concert copy often omits ", NY".
      | \btroy['\u2019]?s\s+powers\s+park\b
      | powers\s+park[\s\S]{0,80}\btroy\b
      | \btroy\b[\s\S]{0,80}powers\s+park\b
      # Monthly downtown arts crawl — omit ", NY" / #TroyNY.
      | troy\s+night\s+out\b
      # Annual Troy Victorian Stroll cards often omit ", NY" / #TroyNY.
      | troy\s+victorian\s+stroll\b
      | victorian\s+stroll[\s\S]{0,60}\btroy\b
      | \btroy\b[\s\S]{0,60}victorian\s+stroll\b
      # Yaddo artist colony (Saratoga Springs) often pairs with bare Saratoga.
      | \byaddo\b
      # Glens Falls (Warren County / Cap Region media market) — climate bots and
      # local sports often omit ", NY" beyond the city+state token order.
      # Hashtag form omits the space (#glensfalls).
      | \bglens\s+falls\b
      | \#glensfalls\b
      # Queensbury (Warren County / Glens Falls market). Bare "Queensbury rules"
      # boxing copy stays out via NY / mall / hashtag gates below.
      | queensbury\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
      # Prefer #queensburyny — bare #queensbury also tags the West Yorkshire town.
      | \#queensbury(?:ny|_ny)\b
      | \#warrencountyny\b
      | warren\s+county\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
      | aviation\s+mall\b
      # Town Board / board race wires often omit ", NY" (UK Queensbury Tunnel stays out).
      | queensbury\s+town\s+board\b
      | queensbury\s+board\b
      # Supervisor / Supervisor at Large race cards often omit ", NY".
      | queensbury\s+supervisor\b
      # The Anglers (Queensbury / Glens Falls market) restaurant cards omit ", NY".
      # Require the restaurant determiner so bare "anglers" fishing / UK Queensbury
      # stay out; Queensbury Rules boxing stays gated.
      | the\s+anglers[\s\S]{0,40}\bqueensbury\b
      | \bqueensbury\b[\s\S]{0,40}the\s+anglers\b
      # Albany music venue — title case only so "fungal empire underground"
      # (Mycelium Empire game copy) does not keep. Tour posters use Empire Underground.
      | (?-i:\bEmpire\s+Underground\b)
      | \#empireunderground\b
      # RPI Experimental Media and Performing Arts Center — listings often omit Troy.
      | \bempac\b
      | experimental\s+media\s+and\s+performing\s+arts\s+center\b
      # Albany Pine Bush Preserve — trail/habitat copy often drops ", NY".
      | albany\s+pine\s+bush(?:\s+preserve)?\b
      | pine\s+bush\s+preserve\b
      # Opera Saratoga / race-meet spa nicknames often omit ", NY".
      # Bare #thespa also tags Japan's Thespa Gunma — require Saratoga nearby.
      | opera\s+saratoga\b
      | \#thespa\b[\s\S]{0,80}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,80}\#thespa\b
      | \bthe\s+spa\b[\s\S]{0,80}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,80}\bthe\s+spa\b
      | \bsaratoga\s+summer\s+meet\b
      | with\s+anticipation\s+stakes\b
      | \bsaratoga\b[\s\S]{0,80}with\s+anticipation\b
      | with\s+anticipation\b[\s\S]{0,80}\bsaratoga\b
      # Hopeful / Grade wires often lead with "Saratoga:" without "at Saratoga".
      | \bhopeful\s+stakes\b[\s\S]{0,120}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,120}\bhopeful\s+stakes\b
      | grade\s+[123i]+\b[\s\S]{0,120}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,120}grade\s+[123i]+\b
      # Workout / worktab copy often omits Race Course / ", NY".
      | worktab\s+at\s+saratoga\b
      | \bat\s+saratoga\b[\s\S]{0,80}\b(?:worktab|breezing|breeze[sd]?|worked)\b
      | \b(?:worktab|breezing|breeze[sd]?|worked)\b[\s\S]{0,80}\bat\s+saratoga\b
      # Named closing-day / summer-meet stakes often omit ", NY".
      | funny\s+cide(?:\s+stakes)?\b
      # Gio Ponti Stakes (Saratoga); bare "Gio Ponti" is the Italian designer.
      | gio\s+ponti\s+stakes\b
      | gio\s+ponti\b[\s\S]{0,80}\b(?:stakes|meet|saratoga|race\s+course|card|turf|won|wins?)\b
      | \b(?:stakes|meet|saratoga|race\s+course|card|turf|won|wins?)\b[\s\S]{0,80}gio\s+ponti\b
      # Funny Bone(s) (Albany-area comedy club) often omits ", NY".
      # Singular "Funny Bone" appears in venue wires; plural is the club brand.
      | funny\s+bones?[\s\S]{0,60}\b(?:albany|latham|colonie)\b
      | \b(?:albany|latham|colonie)\b[\s\S]{0,60}funny\s+bones?\b
      # Distinctive local dining / food-scene copy often omits ", NY".
      | albany\s+food\s+scene\b
      | stacks\s+espresso(?:\s+bar)?\b
      # Saratoga Springs Public Library / civic ranking wires often omit ", NY".
      | saratoga\s+springs\s+public\s+library\b
      | saratoga\s+springs\s+ranked\b
      | ranked[\s\S]{0,80}saratoga\s+springs\b
      | saratoga\s+springs[\s\S]{0,80}(?:
            best\s+small\s+cities|america['\u2019]?s\s+best\s+small
          )
      | (?:
            best\s+small\s+cities|america['\u2019]?s\s+best\s+small
          )[\s\S]{0,80}saratoga\s+springs\b
      # Cap Region Thoroughbred nursery — race cards often say bare Saratoga.
      | thirty\s+year\s+farm\b
      # America250 / Revolutionary tourism often pairs bare Saratoga.
      | \bamerica\s*250\b[\s\S]{0,120}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,120}\bamerica\s*250\b
      # Historic Troy Iron Works / Nail Factory tourism often omits ", NY".
      | troy\s+iron\s+and\s+nail(?:\s+factory)?\b
      | iron\s+and\s+nail\s+factory\b
      # Troy Record (local newspaper) bylines / shout-outs often omit ", NY".
      | troy\s+record\b
      # Downtown Albany / Troy redevelopment wires often omit ", NY".
      | downtown\s+albany\b
      | downtown\s+troy\b
      # Troy Frear Park / civic copy often omits ", NY".
      | \bfrear\s+park\b
      # Troy Prospect Park (not Brooklyn Prospect Park) — require Troy nearby.
      | \bprospect\s+park\b[\s\S]{0,60}\btroy\b
      | \btroy\b[\s\S]{0,60}\bprospect\s+park\b
      | troy\s+city\s+(?:officials?|council|hall|school)\b
      # Municipal "City of Troy" — not "ancient city of Troy" (Turkey archaeology).
      # Tartarian myth "city of Troy" is gated in ``_troy_ancient_conflict``.
      | (?<!ancient\s)\bcity\s+of\s+troy\b
      # Crossings of Colonie (town park) often omits ", NY".
      | crossings\s+of\s+colonie\b
      # Distinctive Albany campuses / plazas often omit ", NY".
      | massry\s+(?:center|school|hall)\b
      | harriman\s+(?:state\s+office\s+)?campus\b
      | (?:w\.?\s+averell\s+)?harriman\s+state\s+office\s+campus\b
      | quackenbush\s+square\b
      | peebles\s+island(?:\s+state\s+park)?\b
      | corning\s+preserve\b
      | new\s+york\s+state\s+museum\b
      # Named Saratoga Race Course stakes / barn copy often omits ", NY".
      | saratoga\s+derby\b
      | saratoga\s+barn\b
      # Albany Liberty Park redevelopment wires often omit ", NY".
      | liberty\s+park[\s\S]{0,80}\balbany\b
      | \balbany\b[\s\S]{0,80}liberty\s+park\b
      # Burdett Birth Center (Troy) NPR wires sometimes drop the city qualifier.
      | burdett\s+birth(?:ing)?\s+center\b
      # County sheriff ICE wires often omit "County" / ", NY".
      | rensselaer\s+sheriff\b
      # Albany County sheriff wires often omit "County" / ", NY".
      | albany\s+sheriff(?:['\u2019]?s)?\b
      # Albany Public Library event copy often omits ", NY".
      | albany\s+public\s+library\b
      # Neighborhood Buy Nothing groups often say bare "Albany Buy Nothing".
      | albany\s+buy\s+nothing\b
      | buy\s+nothing\s+group\b[\s\S]{0,40}\balbany\b
      | \balbany\b[\s\S]{0,40}buy\s+nothing\s+group\b
      # Veterans Miracle Center (Interstate Ave, Albany) outreach often omits ", NY".
      | veterans\s+miracle\s+center\b
      | interstate\s+ave(?:nue)?\.?\s*,?\s*albany\b
      # Cap Region chip / landlord auction wires often omit ", NY".
      | semiconductor[\s\S]{0,120}\balbany\b
      | \balbany\b[\s\S]{0,120}semiconductor
      # Albany Med / AMC trauma wires often omit ", NY".
      | albany\s+medical\s+center\b
      | albany\s+med(?:ical)?\s+health\s+system\b
      | albany\s+med\b
      # Amtrak station code ALB (Albany–Rensselaer); not Cascades Albany (ALY).
      # Status bots put the station code far below the Amtrak header (~160–220 chars).
      | amtrak[\s\S]{0,240}albany\s*\(\s*alb\s*\)
      | albany\s*\(\s*alb\s*\)[\s\S]{0,240}amtrak
      | stopped\s+in\s+albany\s*\(\s*alb\s*\)
      | empire\s+service[\s\S]{0,160}albany\s*\(\s*alb\s*\)
      | albany\s*\(\s*alb\s*\)[\s\S]{0,160}empire\s+service
      | amtrak[\s\S]{0,80}(?:nyp|nyc)\s*->\s*alb\b
      | amtrak[\s\S]{0,80}alb\s*->\s*(?:nyp|nyc)\b
      # Cap Region Amtrak corridor — status bots often omit station names.
      | ethan\s+allen\s+express\b
      # Workout / immortality race-meet copy often omits "Race Course" / ", NY".
      | \bbreeze\b[\s\S]{0,80}\bat\s+saratoga\b
      | \bat\s+saratoga\b[\s\S]{0,80}\bbreeze\b
      | saratoga\s+immortality\b
      # BJ's Wholesale Club warehouse wires for Town of Rotterdam NY.
      | bj['\u2019]?s\b[\s\S]{0,120}\brotterdam\b
      | \brotterdam\b[\s\S]{0,120}bj['\u2019]?s\b
      # Legal Aid Society of Northeastern NY — org handle/acronym without ", NY".
      | \blasnny\b
      # Biz-journal HQ copy often omits ", NY" for Cap Region Latham / Halfmoon.
      # Require "… in Latham" (or Latham regional HQ) — not "Latham & Watkins' … Office".
      | (?:regional\s+)?(?:office|hq)\s+in\s+latham\b
      | \blatham\b(?![\s\S]{0,40}watkins)[\s\S]{0,40}regional\s+(?:office|hq)\b
      # Sale / CRE cards: "office building in Latham" / "Latham office building".
      | office\s+building\s+in\s+latham\b
      | \blatham\s+office\s+building\b
      | \blatham\s+circle\b
      | \blatham\s+farms\b
      # HQ relocation wires often say "from Latham to Glenville" without ", NY".
      # Do not bare-match Glenville (Cleveland HS / CT campus homographs).
      | (?:headquarters|hq|office)\s+from\s+latham\b
      | from\s+latham\s+to\s+glenville\b
      | \blatham\b[\s\S]{0,40}\bto\s+glenville\b
      | town\s+of\s+glenville\b
      | halfmoon\s+hq\b
      | (?:office|hq)\s+in\s+halfmoon\b
      | new\s+halfmoon\s+(?:location|hq)\b
      # Biz-journal expansion wires often omit ", NY" for Town of Halfmoon.
      | (?:property|properties|parcel|acreage)\s+in\s+halfmoon\b
      | (?:purchased|buying|acquired)\s+(?:property|properties|parcel|land)\s+in\s+halfmoon\b
      | halfmoon\s+with\s+an\s+eye\s+toward\b
      # Local PropTech — require Cap Region place (bare #rentredi is SEO spam).
      | \brentredi\b[\s\S]{0,80}(?:\blatham\b|\balbany\b|capital\s+region\b|\#albanyny\b)
      | (?:\blatham\b|\balbany\b|capital\s+region\b|\#albanyny\b)[\s\S]{0,80}\brentredi\b
      # Local business / tourism copy often says "Albany region" without ", NY".
      | albany\s+region\b
      # Crossgates Mall / Commons (Guilderland) — often omit ", NY".
      | crossgates\s+(?:commons|mall)\b
      # Galleria 7 food hall (Latham / Airport Area) — biz cards often omit ", NY".
      | galleria\s*7\b
      # Dotty Lou's BBQ (Latham) — restaurant cards often omit ", NY".
      | dotty\s+lou['\u2019]?s(?:\s+bbq)?\b
      # Retail / restaurant openers in Town of Latham often omit ", NY".
      # Require open/restaurant phrasing so Latham & Watkins / surname stays out.
      | (?:restaurant|cafe|shop(?:pe)?|bakery|bbq)\s+in\s+latham\b
      | (?:opens?|opened|opening)\s+(?:a\s+)?(?:full\s+)?
        (?:restaurant|cafe|shop(?:pe)?)\s+in\s+latham\b
      | (?:shop(?:pe)?|restaurant|cafe)\s+(?:now\s+)?open(?:s|ed)?\s+in\s+latham\b
      # Gym / fitness studios in Town of Latham (New Loudon Road corridor).
      | (?:gym|fitness|kickboxing|dojo|yoga)\s+in\s+latham\b
      | \blatham\b[\s\S]{0,80}(?:gym|fitness|kickboxing|dojo)\b
      | new\s+loudon\s+(?:road|rd)\b
      # Albany International Airport (ALB) — often omit ", NY"; not bare Albany.
      | albany\s+international\s+airport\b
      # MVP Arena (Albany) — venue-only posts often omit event cues / placename.
      | mvp\s+arena\b
      # Pre-renaming name / short form; require Albany so NYC "The Knick" stays out.
      | knickerbocker\s+arena\b
      | \bthe\s+knick\b[\s\S]{0,60}\balbany\b
      | \balbany\b[\s\S]{0,60}\bthe\s+knick\b
      # Troy Music Hall — venue-only cards often omit event cues / ", NY".
      | troy\s+savings\s+bank\s+music\s+hall\b
      | troy\s+music\s+hall\b
      # Troy historic block name — distinctive without ", NY".
      | \bwotkyns?\b
      # Unity House (Troy nonprofit) / teaching-kitchen brand — often omit ", NY".
      | unity\s+house[\s\S]{0,80}\btroy\b
      | \btroy\b[\s\S]{0,80}unity\s+house\b
      | a\s+nun\s+and\s+two\s+friars\b
      # Downtown Troy BID domain — Chowderfest / event cards may omit "Troy".
      | downtowntroyny\.org
      # Tri-City ValleyCats / Joseph L. Bruno Stadium (Troy).
      | tri-?city\s+valleycats\b
      | \bvalleycats\b
      | joseph\s+l\.?\s+bruno\s+stadium
      | \bbruno\s+stadium\b
      # Albany Firebirds (arena football) — local sports wires often omit ", NY".
      | albany\s+firebirds?\b
      # United Tenants of Albany — awards / advocacy cards often omit ", NY".
      | united\s+tenants\s+of\s+albany\b
      # Viaport Mall (Rotterdam NY) / Concerned for the Hungry food-drive copy.
      | viaport\s+(?:mall|plaza)\b
      | concerned\s+for\s+the\s+hungry\b
      # Northern Rivers Family Services (Albany) — not Australia's Northern Rivers.
      | northern\s+rivers\s+family\s+services\b
      | northern\s+rivers[\s\S]{0,40}\balbany\b
      | \balbany\b[\s\S]{0,40}northern\s+rivers\b
      | living\s+resources[\s\S]{0,80}\balbany\b
      | \balbany\b[\s\S]{0,80}living\s+resources
      # The Parting Glass / Preservation Hall (Saratoga Springs) venue cards.
      # Require Saratoga cues — bare "The Parting Glass" is also the folk song /
      # Ted Lasso cue / Amazon film title.
      | parting\s+glass[\s\S]{0,80}saratoga(?:\s+springs)?\b
      | saratoga(?:\s+springs)?\b[\s\S]{0,80}parting\s+glass
      | preservation\s+hall[\s\S]{0,80}saratoga(?:\s+springs)?\b
      | saratoga(?:\s+springs)?\b[\s\S]{0,80}preservation\s+hall
      # Putnam Place (Saratoga Springs music venue) lineup cards often omit ", NY".
      # Require Saratoga cues — Putnam County / Hudson Valley streets stay out.
      | putnam\s+place[\s\S]{0,100}saratoga(?:\s+springs)?\b
      | saratoga(?:\s+springs)?\b[\s\S]{0,100}putnam\s+place
      # Nine Pin Cider Works (Albany) — not nine-pin bowling.
      | nine\s+pin\s+cider(?:\s+works)?\b
      # Erie Canal corridor copy that names Albany as origin/destination.
      | erie\s+canal[\s\S]{0,100}\balbany\b
      | \balbany\b[\s\S]{0,100}erie\s+canal
      # Farm cidery / cider works in Albany (Canada trade / agri wires).
      | (?:farm\s+)?cidery[\s\S]{0,60}\balbany\b
      | \balbany\b[\s\S]{0,60}(?:farm\s+)?cidery
      # Park Playhouse (Washington Park, Albany) — not Winter Park Playhouse (FL).
      | (?<!\bwinter\s)park\s+playhouse\b
      # Town of Rotterdam Elks Lodge / scholarship dinners often omit ", NY".
      | rotterdam\s+elks(?:\s+lodge)?\b
      # Mohawk Hudson Humane Society shelter wires often omit placenames.
      | mohawk\s+hudson(?:\s+humane(?:\s+society)?)?\b
      # Town of New Scotland — not "a new Scotland" / "New Scotland Shirt".
      | new\s+scotland(?:\s*,?\s*ny\b|\s+town\b)
      # New Scotland Avenue (Albany) sports-bar / corridor copy often omits ", NY".
      | new\s+scotland\s+ave(?:nue)?\b
      | recovery\s+sports\s+grill\b
      # Distinctive Cap Region restaurants / festivals often omit ", NY".
      | albany\s+ale\s*(?:&|and)\s*oyster
      | autumn\s+glow\s+festival
      | saratoga\s+pumpkinfest\b
      | pumpkinfest[\s\S]{0,40}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,40}pumpkinfest
      # Saratoga Springs dining wires often say bare "Saratoga" without Springs/NY.
      | noah['\u2019]?s\s+italian\b
      # Require apostrophe so "Care Bears cup" does not match Bear's Cup Bakehouse.
      | bear['\u2019]s\s+cup(?:\s+bakehouse)?\b
      # Conversational "in Saratoga Springs with …" travel posts often omit ", NY".
      # Avoid "charged in Saratoga Springs crash" (UT) by requiring "with".
      | \bin\s+saratoga\s+springs\s+with\b
      # Venue / show cards say "in Saratoga Springs at …" without ", NY".
      # Utah crash wires use "in Saratoga Springs crash", not "at".
      | \bin\s+saratoga\s+springs\s+at\b
      # Travel posts say "from Saratoga Springs" / "drove … from Saratoga Springs"
      # without ", NY". Utah / Disney tokens still hard-negative first.
      | \bfrom\s+saratoga\s+springs\b
      # Farmers' market / filming cards often omit ", NY".
      # Possessive ``farmers' market`` / typoed ``filming a move`` included.
      | saratoga\s+springs\s+farmers?['\u2019]?\s*markets?\b
      | farmers?['\u2019]?\s*markets?[\s\S]{0,60}saratoga\s+springs\b
      | filming\s+(?:a\s+)?(?:mov(?:ie|e)|film)\s+in\s+saratoga\s+springs\b
      | filming\s+in\s+saratoga\s+springs\b
      | movie\s+theater[\s\S]{0,100}saratoga\s+springs\b
      | saratoga\s+springs[\s\S]{0,100}movie\s+theater\b
      # Fingerpaint (Spa City marketing agency) / agency-founded cards omit ", NY".
      # Bare fingerpaint art / pony-color posts stay out without Saratoga Springs.
      | \bfingerpaint\b[\s\S]{0,80}saratoga\s+springs\b
      | saratoga\s+springs[\s\S]{0,80}\bfingerpaint\b
      | marketing\s+agency\s+fingerpaint\b
      | (?:marketing\s+)?agency[\s\S]{0,60}in\s+saratoga\s+springs\b
      | founded[\s\S]{0,100}in\s+saratoga\s+springs\b
      # Saratoga Cosplay Events / Cosplay Night Out often omit Springs / ", NY".
      | saratoga\s+cosplay\b
      | cosplay\s+night\s+out[\s\S]{0,80}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,80}cosplay\s+night\s+out\b
      # Civic / tourism / bookstore copy often omits ", NY" for Saratoga Springs.
      | \bin\s+saratoga\s+springs\s+to\b
      | (?:was|were)\s+in\s+saratoga\s+springs\b
      | \bin\s+saratoga\s+springs\s+last\b
      # Street-scene photo cards often omit ", NY" (Utah crash wires lack "side street").
      # Optional leading ``#`` covers ``#Saratoga Springs`` hashtag splits.
      # Escape ``#`` as ``\#`` — in (?x) an unescaped ``#`` starts a comment, so
      # ``#?saratoga…`` would leave only ``downtown/side street in`` as the match.
      | (?:side\s+street|downtown)\s+in\s+\#?saratoga\s+springs\b
      | historic\s+saratoga\s+springs\b
      # North Broadway is Spa City's main drag — Utah Saratoga Springs wires do not
      # use this street name, and Utah tokens still hard-negative first.
      | north\s+broadway[\s\S]{0,80}saratoga\s+springs\b
      | saratoga\s+springs[\s\S]{0,80}north\s+broadway\b
      # Broadway Deli arcade / dining cards often omit ", NY".
      | broadway\s+deli[\s\S]{0,80}saratoga(?:\s+springs)?\b
      | saratoga(?:\s+springs)?[\s\S]{0,80}broadway\s+deli\b
      # South Broadway CRE / apartment cards often say bare "in Saratoga".
      | south\s+broadway[\s\S]{0,100}\bsaratoga(?:\s+springs)?\b
      | \bsaratoga(?:\s+springs)?\b[\s\S]{0,100}south\s+broadway\b
      | apartment(?:s|\s+building)?\s+in\s+saratoga(?:\s+springs)?\b
      # Affordable-housing / unit-complex CRE cards often omit ", NY"
      # ("50-unit complex in Saratoga Springs" / "Saratoga apartments").
      # Utah / Disney tokens still hard-negative first.
      | (?:\d+[-\s]?unit\s+)?(?:apartment|housing)\s+complex\s+in\s+saratoga(?:\s+springs)?\b
      | complex\s+in\s+saratoga\s+springs\b
      | affordable\s+housing[\s\S]{0,100}saratoga(?:\s+springs)?\b
      | saratoga(?:\s+springs)?[\s\S]{0,100}affordable\s+housing\b
      | saratoga\s+apartments?\b
      # Caroline Street is Spa City nightlife — UK Caroline Street roadworks stay out
      # without Saratoga Springs; Utah tokens still hard-negative first.
      | caroline\s+street[\s\S]{0,100}saratoga\s+springs\b
      | saratoga\s+springs[\s\S]{0,100}caroline\s+street\b
      # Saratoga Lake (Saratoga County) real-estate / shoreline cards often omit ", NY".
      | saratoga\s+lake\b
      # Saratoga Polo Club (Greenfield / Wilton) redevelopment wires often omit ", NY".
      | saratoga\s+polo(?:\s+club)?\b
      | potato\s+chips?[\s\S]{0,80}saratoga\s+springs\b
      | saratoga\s+springs[\s\S]{0,80}potato\s+chips?\b
      | \bgeorge\s+crum\b
      # Spa City peppermint-pig Christmas tradition cards often omit ", NY".
      # Utah / Disney Spa City tokens still hard-negative first.
      | peppermint\s+pigs?[\s\S]{0,120}saratoga(?:\s+springs)?\b
      | saratoga(?:\s+springs)?[\s\S]{0,120}peppermint\s+pigs?\b
      | saratoga\s+springs\s+(?:
            store|location|parade|clubhouse|freezes|hires|library|city\s+council|
            homes|healthcare|staffing|finance|budget|layoffs
          )\b
      | (?:flag\s+day\s+parade|homebase\s+clubhouse)[\s\S]{0,80}saratoga\s+springs\b
      | saratoga\s+springs[\s\S]{0,80}(?:flag\s+day\s+parade|homebase\s+clubhouse)
      # Roosevelt Baths & Spa / mineral-bath tourism cards often omit ", NY".
      | roosevelt\s+baths?(?:\s*(?:&|and)\s*spa)?\b
      | saratoga\s+springs[\s\S]{0,100}(?:mineral\s+baths?|spa\s+weekend|spa\s+hotels?)
      | (?:mineral\s+baths?|spa\s+weekend|spa\s+hotels?)[\s\S]{0,100}saratoga\s+springs
      # City of Rensselaer shopping plaza — job cards often omit ", NY".
      | van\s+rensselaer\s+square\b
      # Waterfront mill / apartment redevelopment wires often omit ", NY".
      # Indiana Rensselaer still hard-negatives first.
      | rensselaer\s+waterfront\b
      | waterfront[\s\S]{0,60}\brensselaer\b
      | \brensselaer\b[\s\S]{0,80}(?:waterfront|apartments?)\b
      | (?:waterfront|apartments?|mill)[\s\S]{0,80}\brensselaer\b
      # Crime / civic wire cards often say "in Saratoga Springs" without ", NY".
      | (?:
            arrested|attacked|slashing|coworker|driving\s+in|according\s+to\s+police|
            property\s+tax|finance\s+(?:leader|commissioner)|layoffs|18%\s+property
          )[\s\S]{0,100}saratoga\s+springs\b
      | saratoga\s+springs[\s\S]{0,100}(?:
            arrested|attacked|slashing|coworker|according\s+to\s+police|
            property\s+tax|finance\s+(?:leader|commissioner)|layoffs
          )\b
      | driving\s+in\s+saratoga\s+springs\b
      # Saratoga Springs nickname — require word boundaries so "foot spa … City" drops.
      | \bspa\s+city\b
      | uncommon\s+grounds\b
      # Tin & Lint (Saratoga Springs) American Pie / bar lore often omits ", NY".
      | tin\s*(?:&|and)\s*lint\b
      # Northshire Bookstore: Saratoga Springs NY location — not Manchester VT
      # hometown cards without Cap Region co-context.
      | northshire\b[\s\S]{0,120}(?:
            saratoga|broadway|\#?albanyny|capital\s+region|\#capitalregion
          )\b
      | (?:
            saratoga|broadway|\#?albanyny|capital\s+region|\#capitalregion
          )\b[\s\S]{0,120}northshire\b
      # Troy Rewind (local arcade / family venue) holiday hours cards.
      | \btroy\s+rewind\b
      # Photo alt / poetry: Troy along the Hudson River without ", NY".
      | \btroy\b[\s\S]{0,120}hudson\s+river\b
      | hudson\s+river\b[\s\S]{0,120}\btroy\b
      # College of Saint Rose campus redevelopment wires often omit ", NY".
      | college\s+of\s+saint\s+rose\b
      | saint\s+rose\s+campus\b
      # Albany Academy (Boys/Girls) sports wires often omit ", NY".
      | albany\s+academy\b
      # Albany International / ICAO KALB flight cards often omit ", NY".
      # Bare KALB is also KALB-TV (Alexandria, LA) and the surname Kalb.
      # ADS-B cards put "Albany → … National run." then "KALB → KDCA" ~42+ chars apart.
      # Equity-research "Albany International price target" (AIN ticker) is gated
      # by _albany_international_equity_conflict — airport / KALB rescues keep.
      | albany\s+international(?:\s+airport)?\b
      | \bkalb\b[\s\S]{0,80}\balbany\b
      | \balbany\b[\s\S]{0,80}\bkalb\b
      # CelebPlanes / ADS-B hero cards: "KALB → KELM" / "CYUL → KALB" with no Albany token.
      # Uppercase ICAO only — not KALB News / surname Kalb. Peer is US K*** or
      # Canadian C*** so English shout-tokens like "NEWS → KALB" stay dropped.
      | (?-i:\bKALB\b)\s*[→\->]+\s*(?-i:\b[KC][A-Z0-9]{3}\b)
      | (?-i:\b[KC][A-Z0-9]{3}\b)\s*[→\->]+\s*(?-i:\bKALB\b)
      # ACARS turbulence cards say "going up to kalb" / "if not kalb" with
      # flight level / airframe cues and no Albany token. German Kalb /
      # KALB-TV lack FL / Airbus / ACARS / Bombardier cues.
      | (?:going\s+up\s+to|rides?\s+(?:going\s+)?(?:up\s+)?to|if\s+not)\s+kalb\b[\s\S]{0,160}(?:
            \bfl\s*\d{2,3}\b | airbus | air\s+to\s+ground | \bacars\b
          | bombardier | \bcrj\d*\b
          )
      | (?:
            \bfl\s*\d{2,3}\b | airbus | air\s+to\s+ground | \bacars\b
          | bombardier | \bcrj\d*\b
          )[\s\S]{0,160}(?:going\s+up\s+to|rides?\s+(?:going\s+)?(?:up\s+)?to|if\s+not)\s+kalb\b
      # ACARS "Air to Ground Message" cards name KALB as the alternate without
      # "going up to" / "if not" phrasing.
      | air\s+to\s+ground[\s\S]{0,400}\bkalb\b
      | \bkalb\b[\s\S]{0,400}air\s+to\s+ground
      # ZBW / IEMbot urgent PIREPs use IATA ALB + runway / ICAO KALB without "Albany".
      # Uppercase station tokens only — not KALB-TV / surname Kalb.
      | (?-i:\bALB\s+UUA\b)
      | (?-i:\bALB\b)[\s\S]{0,120}(?-i:\b(?:FINAL\s+)?RY\s*19\b)
      | (?-i:\b(?:FINAL\s+)?RY\s*19\b)[\s\S]{0,120}(?-i:\bALB\b)
      | (?-i:\bRY\s*19\s+KALB\b)
      | (?-i:\bKALB\b)[\s\S]{0,80}(?-i:\b(?:LLWS|UUA)\b)
      | (?-i:\b(?:LLWS|UUA)\b)[\s\S]{0,80}(?-i:\bKALB\b)
      # I-90 visibility bridges in the City of Rensselaer often omit ", NY".
      | (?:bridge\s+over\s+)?i-?90[\s\S]{0,60}\brensselaer\b
      | \brensselaer\b[\s\S]{0,60}(?:bridge\s+over\s+)?i-?90
      # Hashtag city form (mirrors #AlbanyNY) — not bare #Troy (MI/person noise).
      | \#troyny\b
      # SPAC lodging copy often omits Saratoga / ", NY".
      | staying\s+near\s+\#?spac\b
      | near\s+\#?spac\b[\s\S]{0,100}(?:hotels?|inns?|concert)
      | (?:hotels?|inns?)[\s\S]{0,100}near\s+\#?spac\b
      # Dead/Phish tape talk: "SPAC '85" / "spac 25" / "SPAC 2004" without Saratoga.
      # Include U+2018 left single quote (common in AppView paste) plus ASCII / U+2019.
      # Four-digit years are concert seasons; two-digit stays for tape slang.
      | \bspac\s*['\u2018\u2019]?\s*(?:\d{2}|\d{4})\b
      | \bphish\b[\s\S]{0,100}\bspac\b
      | \bspac\b[\s\S]{0,100}\bphish\b
      # Concert lore: "SPAC opening for Santana" / "show was SPAC" without Saratoga.
      # Require "opening for" — bare "SPAC opening" collides with IPO / blank-check copy.
      | \#?spac\s+opening\s+for\b
      | \b(?:my\s+)?(?:first\s+)?show\s+was\s+\#?spac\b
      # Jam-band reminiscence: "after SPAC … jams" without a year token.
      | \bspac\b[\s\S]{0,100}\bjams?\b
      | \bjams?\b[\s\S]{0,100}\bspac\b
      # Phish / TAB / Trey Anastasio / pre-show dinner copy names Albany without ", NY".
      | \bin\s+albany\b[\s\S]{0,160}\b(?:pre-?show|phish|trey\s+anastasio)\b
      | \b(?:pre-?show|phish|trey\s+anastasio)\b[\s\S]{0,160}\bin\s+albany\b
      | \bphish\b[\s\S]{0,120}\balbany\b
      | \balbany\b[\s\S]{0,120}\bphish\b
      | \btrey\s+anastasio\b[\s\S]{0,120}\balbany\b
      | \balbany\b[\s\S]{0,120}\btrey\s+anastasio\b
      # Prefer \#TAB / @trey.com — bare "TAB" collides with spreadsheet / UI jargon.
      | \#tab\b[\s\S]{0,100}\balbany\b
      | \balbany\b[\s\S]{0,100}\#tab\b
      | @trey\.com\b[\s\S]{0,100}\balbany\b
      | \balbany\b[\s\S]{0,100}@trey\.com\b
      # Local crime / community wires often say "Albany community" without ", NY".
      | albany\s+community\b
      # Thruway incident wires for Town of Rotterdam often omit ", NY".
      | thruway[\s\S]{0,80}\brotterdam\b
      | \brotterdam\b[\s\S]{0,80}thruway
      # Scotia-Glenville school / sports copy often omits ", NY".
      | scotia-?glenville\b
      # Whitney / Section 2 high-school wires often omit Race Course / ", NY".
      | whitney\s+day[\s\S]{0,60}\bsaratoga\b
      | \bsaratoga\b[\s\S]{0,60}whitney\s+day\b
      | \bwhitney\b[\s\S]{0,40}\bat\s+saratoga\b
      | at\s+saratoga\b[\s\S]{0,40}\bwhitney\b
      # Marylou Whitney / Cady Hill estate wires often omit Race Course / ", NY".
      | marylou\s+whitney\b
      | cady\s+hill\b[\s\S]{0,80}saratoga\s+springs\b
      | saratoga\s+springs\b[\s\S]{0,80}cady\s+hill\b
      | christian\s+brothers\s+academy\b
      | section\s+2[\s\S]{0,100}saratoga\s+springs\b
      | saratoga\s+springs[\s\S]{0,100}(?:christian\s+brothers|section\s+2)\b
      | section\s+2[\s\S]{0,80}(?:\bshaker\b|\bniskayuna\b|\bcolonie\b|\bcba\b|\bbethlehem\b)
      | (?:\bshaker\b|\bniskayuna\b|\bcolonie\b|\bcba\b|\bbethlehem\b)[\s\S]{0,80}section\s+2
      # Albany / Delmar care-facility wires often omit ", NY".
      | albany\s+center\s+for\s+independent\s+living\b
      | delmar\s+center\s+for\s+rehabilitation\b
      # Local realty wires name Gabler Realty / Delmar office without ", NY".
      | gabler\s+realty\b
      | realty\s+in\s+delmar\b
      # Distinctive Cap Region named events (not bare "Albany this weekend").
      | \beufuria\b
      | black\s+paw-?rade
      | alive\s+at\s+5\s+after\s+party
      # Village of Scotia winter stroll — cards often omit ", NY".
      | holiday\s+on\s+the\s+avenue\b
      # Green Island Bridge photo alt / captions often omit ", NY".
      | green\s+island\s+bridge\b
      # Spa City police mounted-unit civic cards often omit ", NY".
      | (?:police\s+)?mounted\s+unit[\s\S]{0,80}saratoga(?:\s+springs)?\b
      | saratoga(?:\s+springs)?\b[\s\S]{0,80}(?:police\s+)?mounted\s+unit\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Ambiguous place names that need NY / Capital Region context.
# Includes Cap Region micro-toponyms that collide with personal names,
# other U.S./world places, or common phrases (e.g. "green islands").
# ``troy`` ignores email local-parts (``troy@…``), hyphenated names/domains
# (``troy-caperton``), troy weight (oz / "10.8 troy" / Portuguese ``onça-troy``),
# "Donna Troy", broadcaster "Troy Aikman", NFL "Troy Fautanu", and footballer
# "Troy Deeney".
_TROY_PLACE = (
    r'(?<!\d\s)(?<![\w.])(?<!donna\s)'
    r'(?<!on[cç]a[- ])(?<!onza[- ])(?<!ounce[- ])'
    r'troy(?![\w@.-])'
    r'(?!\s*(?:oz|ounces?|ozt|weight|aikman|fautanu|deeney)\b)'
)

_AMBIGUOUS_PLACE = re.compile(
    rf"""
    (?:
        \balbany\b
      | {_TROY_PLACE}
      | \blatham\b
      | \bmalta\b
      # Town of Scotia — not the province inside "Nova Scotia".
      | (?<!nova\s)\bscotia\b
      | \bbethlehem\b
      # Town of Brunswick — not the province inside "New Brunswick" / URL
      # slug "new-brunswick-…".
      | (?<!new[\s-])\bbrunswick\b
      | \bgalway\b
      | \bstillwater\b
      | \bwaterford\b
      | \brotterdam\b
      | \bhalfmoon\b
      | \bcolonie\b
      # City of Rensselaer (not only "Rensselaer County" strong/entity).
      | \brensselaer\b
      | saratoga\s+springs
      | \bsaratoga\b
      # Leading boundary: do not match inside "around Lake George".
      | \bround\s+lake\b
      | \bdelmar\b
      | \bravena\b
      | \baltamont\b
      | \bsand\s+lake\b
      | \bgreen\s+island\b
      # Town of Queensbury (Warren County) — not bare "Queensbury rules" boxing.
      | \bqueensbury\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Collision micro-toponyms: do not unlock multi_local_places by pairing with
# another ambiguous token alone (e.g. #Saratoga + #DelMar racing hashtags).
_MULTI_LOCAL_EXCLUDED = frozenset(
    {
        'delmar',
        'ravena',
        'altamont',
        'sand lake',
        'green island',
    }
)

# "New York Times/Post/…" mastheads are national media names, not place context.
# Also reject abbreviated ``ny times`` (including NBSP variants via ``\s``).
# Wire datelines use ``N.Y.``; locals often write ``NYS`` for New York State.
# The two-letter form is case-sensitive (``NY`` / ``ny`` only): Norwegian/Danish
# sentence-initial ``Ny`` ("New") must not unlock Troy / Waterford / etc.
_NY_CONTEXT = re.compile(
    r"""
    (?:
      # Reject letters AND digits before NY so aircraft type suffixes like
      # A321-271NY (Wizz Air Malta) do not unlock Cap Region context.
      # Use Unicode ``\w`` so non-ASCII letters (e.g. Hungarian tartomány)
      # cannot leave a bare ``ny`` token.
        (?-i:(?<!\w)(?:NY|ny)(?!\w))(?!\s*times\b)
      # Reject handle TLDs like @socialists.nyc (dot before nyc) and aircraft
      # registrations such as 9H-NYC (Malta → Palma flight trackers).
      | (?<![.-])\bnyc\b
      | n\.y\.
      | \bnys\b
      | new\s+york(?!\s+(?:
            times|post|daily\s+news|magazine|observer|herald|metro|sun
          )\b)
      # Bare "upstate" usually means NY; do not unlock "Upstate South Carolina".
      | upstate(?!\s+(?:south|north)\s+carolina\b)
      | capital\s+(?:region|district)\b
      | \#ny\b
      # Congressional district hashtags (#NY20 / #NY21) omit the hyphen that
      # already unlocks via bare NY before a hyphenated digit (NY-21).
      | \#ny\d{1,2}\b
      # Compact district forms (NY21 / ny20) omit both the hyphen and the '#'.
      # Bare ``NY`` before a digit fails ``(?!\w)``; keep this next to the
      # hashtag form so card titles like "All eyes on NY21" unlock Queensbury.
      | (?<![\w#])ny\d{1,2}\b
      | \#upstateny\b
      | \#newyork\b
      | upstate\s+ny\b
      | hudson\s+valley
      | \#albanyny\b
      # NY DWI-with-child statute — unlocks Cap Region Rotterdam / Milton wires.
      | leandra['\u2019]?s\s+law\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# @handles can embed place-like tokens (nokings-albany, socialists.nyc) that
# must not unlock ambiguous-place keeps. Strong positives still see full text.
# Require a non-word char before @ so email local-parts (troy@example.com) stay
# intact for the troy ambiguous-place guard (``troy`` must not match ``troy@``).
_HANDLE_MENTION = re.compile(r'(?<![\w.])@[\w.-]+', flags=re.UNICODE)

# Hard negatives that always win over an otherwise-strong local phrase
# (e.g. "capital region" inside "capital region of Madrid").
# "New Albany Bus Station" is Albany NY's proposed terminal, not New Albany IN/MS.
# "(?<!\ba\s)" keeps "a new Albany research tool" (NY Creates) from the Indiana /
# Mississippi place-name gate.
_HARD_NEGATIVE_BLOCKS_STRONG = re.compile(
    r"""
    (?:
        albany\s+park
      | (?<!\ba\s)new\s+albany(?!\s+bus\s+(?:station|terminal|depot))
      | albany\s+state\s+university
      # Hyphen form appears in Quebec politics ("National-Capital region").
      | national[\s\-]+capital\s+region
      # Slash form appears in Brussels Times cards ("Brussels/Capital Region").
      | brussels[- /]capital\s+region
      # Polandinsight / Eurostat cards: "Warsaw Capital Region" / Polish GDP wires.
      | warsaw\s+capital\s+region
      | polish\s+capital\s+region
      | canadian\s+capital\s+region
      # New Brunswick tourism / concert cards: "Fredericton Capital Region".
      | fredericton\s+capital\s+region
      # Lima / Peru municipal wires: "districts of the capital region".
      | (?:lima|peru(?:vian)?)\s+capital\s+region
      # Other-state / non-NY newsroom jargon (e.g. Jackson MS bureau).
      | capital\s+region\s+bureau\b
      # Putnam / Hudson Valley street — not City of Albany.
      | albany\s+post\s+road
      # Cape Town suburb / wine region / municipal alerts — not Helderberg Escarpment.
      # Prefer #capetown / #southafrica / Helderberg College; window covers text→hashtag.
      # ``Strand`` / Lwandle often precede Helderberg in City of Cape Town alerts.
      | helderberg\s+college\b
      | helderberg\s+industrial\b
      | helderberg[\s\S]{0,280}(?:
            cape\s+town|\#capetown\b|western\s+cape|south\s+africa|
            \#southafrica\b|\#africa\b|\bstrand\b|sweet\s+paws|pressportal\.co\.za|
            \blwandle\b|mastodon\.africa
          )
      | (?:
            cape\s+town|\#capetown\b|western\s+cape|south\s+africa|
            \#southafrica\b|\#africa\b|\bstrand\b|sweet\s+paws|pressportal\.co\.za|
            \blwandle\b|mastodon\.africa
          )[\s\S]{0,280}helderberg
      # Seattle / New York Times guild phrasing — not Albany Times Union.
      # Bare "New York Times" (bestselling author cards) is handled by stripping
      # the masthead from NY context, not a whole-post hard negative.
      | seattle\s+times(?:\s+union)?\b
      | seattle[\s\S]{0,100}times\s+union\b
      | times\s+union[\s\S]{0,100}seattle
      | new\s+york\s+times\s+union\b
      | times\s+union[\s\S]{0,100}new\s+york\s+times
      # SoCal / multi-track handicap hashtag stuffing — not Race Course NY.
      | (?:\#socal\b|\#losangeles\b|southern\s+california)[\s\S]{0,200}\#saratoga\b
      | \#saratoga\b[\s\S]{0,200}(?:\#socal\b|\#losangeles\b|southern\s+california)
      | (?:\#parxracing\b|\#thistledown\b|\#horseshoeindy\b|
         \#assiniboia(?:downs)?\b|\#mountaineerpark\b|
         \#woodbine\b|\#charlestownraces\b|\#remingtonpark\b)[\s\S]{0,200}\#saratoga\b
      | \#saratoga\b[\s\S]{0,200}(?:\#parxracing\b|\#thistledown\b|
         \#horseshoeindy\b|\#assiniboia(?:downs)?\b|\#mountaineerpark\b|
         \#woodbine\b|\#charlestownraces\b|\#remingtonpark\b)
      # Long Island SEO hashtag stuffing with #albany / #albanyny — not Cap Region.
      | (?:\#longisland(?:ny|newyork)?\b|\#longislandrealestate\b)[\s\S]{0,200}\#albany(?:ny|_ny)?\b
      | \#albany(?:ny|_ny)?\b[\s\S]{0,200}(?:\#longisland(?:ny|newyork)?\b|\#longislandrealestate\b)
      # Dual-market LI / Cap Region elder-law SEO ("Albany & Suffolk") — not Cap
      # Region place news. #AlbanyNY / attorney-in-Albany copy must not rescue.
      | albany\s*(?:&|and)\s*suffolk\b
      | suffolk\s*(?:&|and)\s*albany\b
      # Binghamton housing development — not Saratoga Race Course / Springs.
      | saratoga\s+terrace\b
      # Louisiana MPO — not NY Capital District Regional Planning Commission (CDRPC).
      | capital\s+region\s+planning\s+commission
      # Tallahassee FL MPO — not NY Capital Region / CDRPC.
      | capital\s+region\s+transportation\s+planning\s+agency
      | \bcrtpa\b
      # Berlin-Brandenburg / Germany "capital region" (Medienboard wires).
      | berlin[- /]brandenburg\s+capital\s+region
      | berlin[- ]brandenburg[\s\S]{0,80}capital\s+region\b
      | capital\s+region\b[\s\S]{0,80}berlin[- ]brandenburg
      # NJ street — not Town of Brunswick NY.
      | brunswick\s+pike\b
      # East Brunswick Township NJ (USPS dumps) — not Town of Brunswick NY.
      | east\s+brunswick\b
      # NYC / Chicago street names — not City of Albany / City of Troy.
      # Otherwise ``south albany`` strong can override ``Albany Avenue`` / ``Troy Street``.
      | albany\s+(?:ave(?:nue)?|av)\b
      | troy\s+(?:ave(?:nue)?|st(?:reet)?)\b
      | capital\s+region\s+of\s+(?:
            madrid|spain|belgium|brussels|paris|france|berlin|germany|
            tokyo|seoul|beijing|delhi|ottawa|canberra|rome|italy|
            amsterdam|vienna|warsaw|prague|lisbon|athens|dublin|
            canada|denmark|copenhagen|mississippi|louisiana|pennsylvania|
            california|sacramento|korea|south\s+korea|ukraine|kyiv|kiev|
            sudan|khartoum|virginia|richmond|colombia|bogot[aá]|
            iceland|reykjav[ií]k|finland|helsinki|australia|
            georgia|atlanta|russia|moscow|bulgaria|sofia|japan|tokyo|
            michigan|lansing|wales|cardiff|manila|philippines|metro\s+manila|
            venezuela|caracas|la\s+guaira|peru|lima
          )\b
      | ukrainian\s+capital\s+region
      | (?:russian|moscow)\s+capital\s+region
      | sudan(?:ese)?\s+capital\s+region
      | icelandic\s+capital\s+region
      | french\s+capital\s+region
      | finnish\s+capital\s+region
      | australian\s+capital\s+region
      | (?:virginia|richmond)\s+capital\s+region
      | (?:bulgarian?|sofia)\s+capital\s+region
      | (?:japanese?|tokyo)\s+capital\s+region
      | michigan\s+capital\s+region
      | cardiff\s+capital\s+region
      | welsh\s+capital\s+region
      | irish\s+capital\s+region
      | dublin\s+capital\s+region
      | philippine\s+capital\s+region
      | (?:manila|metro\s+manila)\s+capital\s+region
      | venezuela(?:n)?\s+capital\s+region
      | (?:caracas|la\s+guaira)\s+capital\s+region
      | peru(?:vian)?\s+capital\s+region
      | lima\s+capital\s+region
      | bogot[aá]\s+capital\s+district
      | capital\s+district\s*,?\s*colombia\b
      | icelandic\s+capital\s+district
      | capital\s+district\s+fire\s+and\s+rescue
      | (?:the\s+)?egg\s+and\s+art\s+garden
      | art\s+garden\s+kc\b
      # Papua New Guinea — "National Capital District" contains Cap District.
      | national[\s\-]+capital\s+district
      # Harrisburg PA utility — not NY Capital Region.
      | capital\s+region\s+water\b
      | pennsylvania\s+capital\s+region
      # Canberra / ACT charity branding (Rise Above).
      | capital\s+region\s+cancer\s+relief
      | rise\s+above\s*[-–—]?\s*capital\s+region
      | hauptstadtregion
      # Law firm — not Town of Latham NY HQ wires.
      | latham\s*(?:&|and)\s*watkins
      # Oregon 5A Mid-Willamette / South Albany & West Albany high schools.
      | mid[- ]?willamette
      | west\s+albany\s+high(?:\s+school)?
      | south\s+albany\s+high(?:\s+school)?
      # Oregon HS nicknames / dual-school cards omit "High School" and Oregon.
      | south\s+albany\s+redhawks\b
      | west\s+albany\s+bulldogs\b
      # Democrat-Herald cards separate "South Albany girl's basketball" from "RedHawks".
      | south\s+albany\b[\s\S]{0,220}redhawks\b
      | redhawks\b[\s\S]{0,220}south\s+albany\b
      | south\s+albany\b[\s\S]{0,160}(?:girl['\u2019]?s|girls'?)\s+basketball\b
      | (?:girl['\u2019]?s|girls'?)\s+basketball\b[\s\S]{0,160}south\s+albany\b
      | south\s+albany\b[\s\S]{0,160}west\s+albany\b
      | west\s+albany\b[\s\S]{0,160}south\s+albany\b
      | (?:south|west)\s+albany\b[\s\S]{0,200}(?:
            \boregon\b|\#oregon\b|\#or\b|corvallis|crescent\s+valley|
            \blebanon\b|silverton|mid[- ]?willamette|\.oregonlive\.
          )
      | (?:
            \boregon\b|\#oregon\b|\#or\b|corvallis|crescent\s+valley|
            \blebanon\b|silverton|mid[- ]?willamette|\.oregonlive\.
          )[\s\S]{0,200}(?:south|west)\s+albany\b
      # Greater Albany OR school district / civic cards (strong "greater albany").
      | greater\s+albany\s+public\s+school(?:s|\s+district)?\b
      | greater\s+albany\s+school\s+district\b
      | greater\s+albany\b[\s\S]{0,200}(?:
            \boregon\b|\#oregon\b|\#or\b|\(\s*or\s*\)|corvallis|crescent\s+valley|
            \blebanon\b|silverton|mid[- ]?willamette|\.oregonlive\.
          )
      | (?:
            \boregon\b|\#oregon\b|\#or\b|\(\s*or\s*\)|corvallis|crescent\s+valley|
            \blebanon\b|silverton|mid[- ]?willamette|\.oregonlive\.
          )[\s\S]{0,200}greater\s+albany\b
      | disney(?:['\u2019]?s)?\s+saratoga\s+springs
      | watervliet\s*,?\s*(?:mi|michigan)\b
      | troy\s*,?\s*(?:mi|michigan)\b
      | detroit\s*/\s*troy\b
      | loudonville\s*,?\s*(?:oh|ohio)\b
      | reinvent\s*albany
      # PubMed journal abbreviation — not Albany NY local news.
      | aging\s*\(\s*albany\s*ny\s*\)
      # Sports-print spam lists Albany among many cities.
      | rowonebrand
      # Belgian sculptor surname — not Helderberg Escarpment.
      | van\s+helderbergh
      # Irish crystal brand — not Town of Waterford NY.
      | waterford\s+crystal
      | waterford\s+wedgwood
      # Rensselaer, Indiana — not City of Rensselaer NY.
      | rensselaer\s*,?\s*(?:in|indiana)\b
      # Myth / poetry title — not the City of Troy.
      | helen\s+of\s+troy
      # Albany County WY NWS — do not let "Albany County" strong override.
      | albany\s*,\s*(?:wy|wyoming)\b
      | albany\s+county[\s\S]{0,80}(?:\b(?:wy|wyoming)\b|\#wy\b|\#wywx\b|\blaramie\b|cheyenne)
      | (?:\b(?:wy|wyoming)\b|\#wy\b|\#wywx\b|\blaramie\b|nws\s+cheyenne)[\s\S]{0,80}albany\s+county
      # Lansing MI airport — not NY Capital Region.
      | capital\s+region\s+international\s+airport
      | capital\s+region\b[\s\S]{0,80}(?:\blansing\b|grand\s+rapids)
      | (?:\blansing\b|grand\s+rapids|nws\s+grand\s+rapids)[\s\S]{0,80}capital\s+region\b
      # Sofia / Tokyo "capital region" wires.
      | (?:bulgarian?|sofia)\s+capital\s+region
      | (?:japanese?|tokyo)\s+capital\s+region
      | capital\s+region\s+of\s+(?:bulgaria|sofia|japan|tokyo)\b
      # GTA Liberty City car named Albany — not Albany NY.
      | liberty\s+city
      | \bgta\s*iv?\b
      # Montclair CA park — not Saratoga Springs NY.
      | saratoga\s+park[\s\S]{0,120}montclair
      | montclair[\s\S]{0,120}saratoga\s+park
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Canadian "capital region" cues (Ottawa national, Victoria BC / #yyj / CRD).
# Snowbirds = RCAF demo team (Victoria-area flyovers); not birdwatching copy.
# Window is 240 chars: CFAX call-in intros often put #yyj / #BCpoli after a long clause.
# Goldstream / Vancouver Island rail copy often says bare "Victoria" (no "BC").
# Sooke / South Island / firesmoke.ca wildfire cards often say bare "capital region".
# Fredericton is New Brunswick's capital (tourism / concert "Fredericton Capital Region").
# Quebec politics often says "National-Capital region" or bare "capital region" with PQ/Montreal.
_CANADIAN_GEO_CUE = (
    r'\bcanada\b|\bcanadian\b|\bottawa\b|\#canadian\w*|'
    # Bare 🇨🇦 next to "capital region" is Ottawa / national, not NY.
    r'🇨🇦|'
    r'\#yyj\b|\#bcpoli\b|british\s+columbia|\blangford\b|'
    r'victoria(?:\s*,?\s*bc\b)|greater\s+victoria|victoria\.ca|'
    # Greater Victoria municipalities often listed without "BC" after bare Victoria.
    r'\boak\s+bay\b|\bsaanich\b|'
    r'\bgoldstream\b|vancouver\s*island|vancouverisland|peers\s+victoria|'
    r'restoreislandrail|'
    r'\bsooke\b|south\s+island|firesmoke\.ca|'
    r'capital\s+regional\s+district|\blivable\s+crd\b|'
    r'timescolonist\.com|ottawacitizen\.com|\bsnowbirds?\b|parkland\s+secondary|'
    r'\bcfax\b|cfax\.com|'
    r'\bfredericton\b|nouveau[\s\-]+brunswick\b|\bnew\s+brunswick\b|'
    r'\bquebec\b|\bqu[eé]bec\b|\bmontr[eé]al\b|\#qcpoli\b|\#polqc\b|'
    r'parti\s+qu[eé]b[eé]cois|\bthe\s+pq\b|\bquebec\s+liberals\b'
)

# Ottawa / Canada / BC "capital region" co-occurring with Canadian cues (not NY).
_CANADIAN_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        canadian\s+capital\s+region
      | capital\s+region\s+of\s+(?:canada|ottawa)\b
      | capital\s+region\b[\s\S]{{0,240}}(?:{_CANADIAN_GEO_CUE})
      | (?:{_CANADIAN_GEO_CUE})[\s\S]{{0,240}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Maryland / DC-metro "capital region" (Prince George's, MoCo MD tourism, etc.).
# Avoid bare "montgomery county" — NYS Montgomery County appears in ALY weather.
_MD_DC_GEO_CUE = (
    # AppView cards often use a curly apostrophe in "George's".
    r"prince\s+george['\u2019]?s|\bmaryland\b|\#md(?:wx|politics|gov|news)?\b|"
    r'\#maryland\w*|'
    r'washington(?:\s*,?\s*d\.?c\.?\b)|(?<![\w.])dc\s+metro\b|'
    r'(?<![\w.])dc\s+snipers?\b|national\s+law\s+enforcement\s+museum|'
    r'\bdmv\b|silver\s+spring|\bbethesda\b|\brockville\b|'
    r'olney\s+theatre|national\s+harbor|college\s+park|\bannapolis\b|'
    # DC-metro airport cards say "capital region's … airports" with BWI/Dulles/DCA
    # and no Maryland/DC place token beyond the airport codes.
    r'\bbwi\b|baltimore(?:\s*[/\-]\s*washington)?\s+international|'
    r'\bdulles\b|washington\s+dulles|'
    r'(?<![\w.])dca\b|reagan\s+national|'
    # NPS funding wires contrast "national parks outside the capital region".
    r'national\s+parks?\s+outside|'
    # DC go-go music listings often omit Maryland / DC place tokens.
    r'\bgo-go\b|go\s+go\s+(?:music|concert|band)|'
    # NBC4 / Telemundo 44 are DC-metro stations; AppView cards say "capital region".
    r'\bnbc\s*4\b|\btelemundo\s*44\b'
)

# MD/DC "capital region/district" co-occurring with Maryland / DC cues (not NY).
# AppView cards say "Capital district, Washington, D.C." as well as "capital region".
_MD_DC_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        capital\s+(?:region|district)\b[\s\S]{{0,280}}(?:{_MD_DC_GEO_CUE})
      | (?:{_MD_DC_GEO_CUE})[\s\S]{{0,280}}capital\s+(?:region|district)\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Louisiana "capital region" (Baton Rouge / WBRZ). Handles like wbrz-mirror /
# wbrznews2 are checked via author_handle because short copy often omits geo.
_LA_GEO_CUE = (
    r'\bbaton\s+rouge\b|\blouisiana\b|\#la(?:wx|politics|gov)?\b|'
    r'\bwbrz\b|wbrz\.com|east\s+baton\s+rouge|west\s+feliciana|'
    r'\bfeliciana\b|st\.?\s+mary\s+parish|'
    r'\bascension(?:\s+parish)?\b|\bprairieville\b|\bsorrento\b|'
    r'\bst\.?\s+amant\b|\bgonzales\b|'
    # Indivisible Baton Rouge GOTV pages say "Capital Region" without parish names.
    r'indivisiblebr(?:\.org)?\b|'
    # LA MPO name (NY uses CDRPC — Capital District Regional Planning Commission).
    r'capital\s+region\s+planning\s+commission|\bcrpc\b'
)

_LA_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        capital\s+region\s+of\s+louisiana\b
      | capital\s+region\s+planning\s+commission
      | capital\s+region\b[\s\S]{{0,480}}(?:{_LA_GEO_CUE})
      | (?:{_LA_GEO_CUE})[\s\S]{{0,480}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Pennsylvania "capital region" / job-board "Capital District" (Harrisburg).
# Allison Hill / Wildheart Ministries are Harrisburg neighborhoods / orgs —
# "United Way of the Capital Region" alone collides with the Albany NY chapter.
# Educativ-style jobs: "Capital District - 140207-PA-Harrisburg Capitol".
_PA_GEO_CUE = (
    r'\bharrisburg\b|\bpennsylvania\b|\#pa(?:wx|politics|gov)\b|'
    r'capital\s+region\s+water\b|pennlive|susquehanna\b|'
    r'pennsylvania\s+capital\s+region|'
    r'allison\s+hill\b|wildheart\s+ministries\b|'
    r'(?<![a-z0-9])pa[-_]harrisburg\b|(?<![a-z0-9])pa[-_](?=harrisburg)'
)

_PA_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        pennsylvania\s+capital\s+region
      | capital\s+region\s+of\s+pennsylvania\b
      | capital\s+region\s+water\b
      | capital\s+region\b[\s\S]{{0,480}}(?:{_PA_GEO_CUE})
      | (?:{_PA_GEO_CUE})[\s\S]{{0,480}}capital\s+region\b
      # PA bank-job "Capital District" (Harrisburg Capitol) — not NY Capital District.
      | capital\s+district[\s\S]{{0,160}}(?:{_PA_GEO_CUE})
      | (?:{_PA_GEO_CUE})[\s\S]{{0,160}}capital\s+district
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# California "capital region" (Sacramento / SacBee).
_CA_GEO_CUE = (
    r'\bsacramento\b|\bcalifornia\b|\#ca(?:wx|politics|gov)?\b|'
    r'\bsacbee\b|sacbee\.com|folsom\b|elk\s+grove\b|'
    r'west\s+sacramento|roseville\b|sacramento\s+county\b'
)

_CA_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        capital\s+region\s+of\s+(?:california|sacramento)\b
      | capital\s+region\b[\s\S]{{0,480}}(?:{_CA_GEO_CUE})
      | (?:{_CA_GEO_CUE})[\s\S]{{0,480}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# South Korea "capital region" (Seoul / Gyeonggi / KMA heat alerts).
_KR_GEO_CUE = (
    r'\bseoul\b|\bgyeonggi\b|\bkorea\b|south\s+korea|'
    r'\bincheon\b|\bkoreaherald\b|korea\s+herald|'
    r'\bgangnam\b|han\s+river|\bkma\b'
)

_KR_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        capital\s+region\s+of\s+(?:korea|south\s+korea|seoul)\b
      | greater\s+seoul
      | capital\s+region\b[\s\S]{{0,160}}(?:{_KR_GEO_CUE})
      | (?:{_KR_GEO_CUE})[\s\S]{{0,160}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Ukraine "capital region" (Kyiv / AP wire mirrors).
_UA_GEO_CUE = (
    r'\bukraine\b|\bukrainian\b|\bkyiv\b|\bkiev\b|'
    r'\#ukraine\b|\#kyiv\b|kyivunderattack'
)

_UA_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        ukrainian\s+capital\s+region
      | capital\s+region\s+of\s+(?:ukraine|kyiv|kiev)\b
      | capital\s+region\b[\s\S]{{0,160}}(?:{_UA_GEO_CUE})
      | (?:{_UA_GEO_CUE})[\s\S]{{0,160}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Russia "capital region" (Moscow drone / sabotage wire mirrors).
_RU_GEO_CUE = (
    r'\brussia\b|\brussian\b|\bmoscow\b|\bkremlin\b|'
    r'\#russia\b|\#moscow\b|\#putin\b'
)

_RU_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        (?:russian|moscow)\s+capital\s+region
      | capital\s+region\s+of\s+(?:russia|moscow)\b
      | capital\s+region\b[\s\S]{{0,160}}(?:{_RU_GEO_CUE})
      | (?:{_RU_GEO_CUE})[\s\S]{{0,160}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Sudan "capital region" (Khartoum UNEP / wire cards).
_SD_GEO_CUE = r'\bsudan\b|\bsudanese\b|\bkhartoum\b|\#sudan\b|\#khartoum\b'

_SD_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        sudan(?:ese)?\s+capital\s+region
      | capital\s+region\s+of\s+(?:sudan|khartoum)\b
      | capital\s+region\b[\s\S]{{0,160}}(?:{_SD_GEO_CUE})
      | (?:{_SD_GEO_CUE})[\s\S]{{0,160}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Virginia "capital region" (Richmond / Spanberger / Dominion Energy).
_VA_GEO_CUE = (
    r'\bvirginia\b|\brichmond\b|\#va(?:wx|politics|gov|news)?\b|'
    r'\#virginia\w*|'
    r'\bspanberger\b|dominion(?:\s+energy)?\b|\bnextera\b|'
    r'hampton\s+roads|northern\s+virginia|'
    r'\bsandston\b|\bhenrico\b|\bhenricocitizen\b'
)

_VA_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        (?:virginia|richmond)\s+capital\s+region
      | capital\s+region\s+of\s+(?:virginia|richmond)\b
      # Richmond-area airport authority — not Albany County Airport Authority.
      | capital\s+region\s+airport\s+commission
      | capital\s+region\b[\s\S]{{0,280}}(?:{_VA_GEO_CUE})
      | (?:{_VA_GEO_CUE})[\s\S]{{0,280}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# VHSL / Richmond-area "Capital District" high-school athletics — not NY.
_VA_CAPITAL_DISTRICT_CUE = (
    r'\bhenrico\b|\bhanover\b|mechanicsville|\bashland\b|\batlee\b|'
    r'\bvarina\b|highland\s+springs|\brichmond\b|\bvirginia\b|'
    r'\#va(?:wx|politics|gov|news)?\b|\#virginia\w*'
)

_VA_CAPITAL_DISTRICT = re.compile(
    rf"""
    (?:
        capital\s+district\b[\s\S]{{0,200}}(?:{_VA_CAPITAL_DISTRICT_CUE})
      | (?:{_VA_CAPITAL_DISTRICT_CUE})[\s\S]{{0,200}}capital\s+district\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Berlin-Brandenburg / Germany "capital region" (Medienboard / games funding).
# Prefer compound / funding cues over bare "Berlin" (orchestra repertoire posts).
_DE_GEO_CUE = (
    r'berlin[- ]brandenburg|\bbrandenburg\b|\bmedienboard\b|hauptstadtregion|'
    r'\bgermany\b|\bgerman\b|\#brandenburg\b|\#germany\b|'
    r'berlin[- /]brandenburg'
)

_DE_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        berlin[- /]brandenburg\s+capital\s+region
      | (?:german|brandenburg)\s+capital\s+region
      | capital\s+region\s+of\s+(?:germany|berlin|brandenburg)\b
      | capital\s+region\b[\s\S]{{0,200}}(?:{_DE_GEO_CUE})
      | (?:{_DE_GEO_CUE})[\s\S]{{0,200}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Bogotá "Capital District" / Colombia — not NY Capital District.
_CO_CAPITAL_DISTRICT = re.compile(
    r"""
    (?:
        bogot[aá]\s*,?\s*bogot[aá]\s+capital\s+district
      | bogot[aá]\s+capital\s+district
      | capital\s+district\s*,?\s*colombia
      | capital\s+district\b[\s\S]{0,80}\bcolombia\b
      | \bcolombia\b[\s\S]{0,80}capital\s+district\b
      | \bbogot[aá]\b[\s\S]{0,80}capital\s+district\b
      | capital\s+district\b[\s\S]{0,80}\bbogot[aá]\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Papua New Guinea "National Capital District" (Port Moresby) — not NY.
_PNG_GEO_CUE = (
    r'national\s+capital\s+district|\bport\s+moresby\b|\bmotu\s+koitabu\b|'
    r'\bncdpha\b|papua\s+new\s+guinea|\bpost\s+courier\b'
)

_PNG_CAPITAL_DISTRICT = re.compile(
    rf"""
    (?:
        national\s+capital\s+district
      | capital\s+district\b[\s\S]{{0,160}}(?:{_PNG_GEO_CUE})
      | (?:{_PNG_GEO_CUE})[\s\S]{{0,160}}capital\s+district\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Bay Area Albany / Saratoga (CA) city lists — not Albany NY / Saratoga Springs NY.
_BAY_AREA_PLACE_CUE = (
    r'\bbay\s+area\b|\bpiedmont\b|\batherton\b|\boakland\b|'
    r'\bberkeley\b|\bemeryville\b|\bcupertino\b|\blos\s+gatos\b|'
    r'\bmenlo\s+park\b|\bsan\s+mateo\b|\bsanta\s+clara\b|'
    r'\bfremont\b|\bhayward\b|\blivermore\b|\bmillbrae\b|'
    r'\bpalo\s+alto\b|\bsunnyvale\b|\balameda\s+co\b|'
    r'sfchronicle|san\s+francisco'
)

_BAY_AREA_ALBANY = re.compile(
    rf"""
    (?:
        \balbany\b[\s\S]{{0,200}}(?:{_BAY_AREA_PLACE_CUE})
      | (?:{_BAY_AREA_PLACE_CUE})[\s\S]{{0,200}}\balbany\b
      | \bsaratoga\b[\s\S]{{0,200}}(?:{_BAY_AREA_PLACE_CUE})
      | (?:{_BAY_AREA_PLACE_CUE})[\s\S]{{0,200}}\bsaratoga\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Matt Damon / Tom McCarthy film "Stillwater" — not the Town of Stillwater NY.
_STILLWATER_FILM = re.compile(
    r"""
    (?:
        ["'“”]?stillwater["'“”]?\s*,?\s*starring
      | (?:film|movie|picture)\s+["'“”]stillwater["'“”]
      | since\s+["'“”]stillwater["'“”]
      | \bstillwater\b[\s\S]{0,100}\b(?:matt\s+damon|tom\s+mccarthy)\b
      | \b(?:matt\s+damon|tom\s+mccarthy)\b[\s\S]{0,100}\bstillwater\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Stillwater, Oklahoma (OSU / ACARS aviation) — not Town of Stillwater NY.
# NYC crew mentions must not unlock Cap Region context for "Stillwater, OK".
_STILLWATER_OK = re.compile(
    r"""
    (?:
        stillwater\s*,?\s*(?:ok|oklahoma)\b
      | stillwater[\s\S]{0,120}\b(?:oklahoma|\bok\b|osu\s+cowboys?)\b
      | \b(?:oklahoma|\bok\b|osu\s+cowboys?)\b[\s\S]{0,120}stillwater
      | area:\s*stillwater\s*,?\s*ok\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Stillwater Township (Sussex County, NJ) — not Town of Stillwater NY.
_STILLWATER_NJ = re.compile(
    r"""
    (?:
        stillwater\s+township\b
      | stillwater[\s\S]{0,160}\bsussex\s+county\b
      | \bsussex\s+county\b[\s\S]{0,160}stillwater
      | stillwater[\s\S]{0,100}\b(?:n\.?j\.?|new\s+jersey)\b
      | \b(?:n\.?j\.?|new\s+jersey)\b[\s\S]{0,100}stillwater
      | millbrook\s+road[\s\S]{0,100}stillwater
      | stillwater[\s\S]{0,100}millbrook\s+road
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# North Country "Stillwater Road" (Lewis Co / Croghan) — not Town of Stillwater NY.
_STILLWATER_ROAD_NORTH = re.compile(
    r"""
    (?:
        \bstillwater\s+road\b
      | \bcroghan\b
      | lewis\s+co(?:unty)?\b
      | \bbuf\.nws
      | \bbuf\.weather
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Adirondack Stillwater (Town of Webb / Stillwater Mountain Fire Tower /
# Stillwater Reservoir) — not Town of Stillwater in Saratoga County.
# "Webb, NY" otherwise unlocks ambiguous Stillwater via bare NY context.
_STILLWATER_ADIRONDACK = re.compile(
    r"""
    (?:
        stillwater\s+fire\s+tower\b
      | stillwater\s+mountain\b
      | stillwater\s+reservoir\b
      | \bstillwater\b[\s\S]{0,100}\b(?:
            webb\b|old\s+forge\b|adirondack(?:s)?\b|herkimer\s+county\b
          )
      | \b(?:
            webb\b|old\s+forge\b|adirondack(?:s)?\b|herkimer\s+county\b
          )[\s\S]{0,100}\bstillwater\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Troy, Michigan (Detroit suburb) — not Troy NY, even when NYC/Ithaca appear.
# Hashtag metro dumps (#Michigan … #Troy) need a wider window than "Troy, MI".
_TROY_MICHIGAN = re.compile(
    r"""
    (?:
        troy\s*,?\s*(?:mi|michigan)\b
      | detroit\s*/\s*troy\b
      | troy\s*/\s*detroit\b
      | (?<![\w.])troy(?![\w@.-])[\s\S]{0,40}\b(?:mi|michigan)\b
      | \b(?:mi|michigan)\b[\s\S]{0,40}(?<![\w.])troy(?![\w@.-])
      | \#troy\b[\s\S]{0,280}(?:\#michigan\b|\#detroit\b|\#grandrapids\b)
      | (?:\#michigan\b|\#detroit\b|\#grandrapids\b)[\s\S]{0,280}\#troy\b
      # Citizen Portal / Oakland County municipal cards use Troy City Council.
      | \#troycityoaklandcounty\b
      | troy\s+city\s+(?:council|officials?|hall|school)[\s\S]{0,240}(?:
            \#mi\b|\#michigan\b|\#citizenportal\b|oakland\s+county|
            \#troycityoaklandcounty\b
          )
      | (?:
            \#mi\b|\#michigan\b|\#citizenportal\b|oakland\s+county|
            \#troycityoaklandcounty\b
          )[\s\S]{0,240}troy\s+city\s+(?:council|officials?|hall|school)
      | oakland\s+county[\s\S]{0,160}\btroy\b
      | \btroy\b[\s\S]{0,160}oakland\s+county
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Indiana Albany + Saratoga weather towns (Muncie / Ball State / #inwx).
# Keep cues distinctive — avoid Bay Area "Union City" / generic "farmland".
_IN_ALBANY_SARATOGA = re.compile(
    r"""
    (?:
        \#inwx\b
      | \bmuncie\b
      | ball\s+state
      | \bindiana\b
      | \bmodoc\b
      | \bridgeville\b
      | parker\s+city
      | \bwinchester\b[\s\S]{0,80}\b(?:eaton|lynn|selma)\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Iceland "capital region" / "capital district" (Reykjavik Police / mbl.is mirrors).
# Window 280 covers mbl.is → "District Commissioner of the Capital Region" card distance.
_IS_GEO_CUE = (
    r'\biceland\b|\bicelandic\b|\breykjav[ií]k\b|'
    r'\#iceland\b|\#reykjav[ií]k\b|mbl\.is|'
    r'miklabraut|grens[aá]svegur|\bkringlan\b|'
    # AppView cards for Reykjavik Capital Region Police often omit "Iceland"
    # but keep kennitala / Ísland.is / Hverfisgata / Island Surge VPN.
    r'\bkennitala\b|hverfisgata|\bísland\.is\b|island\.is|'
    r'island\s+surge(?:\s+vpn)?'
)

_IS_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        icelandic\s+capital\s+(?:region|district)
      | capital\s+(?:region|district)\s+of\s+(?:iceland|reykjav[ií]k)\b
      | capital\s+(?:region|district)\b[\s\S]{{0,280}}(?:{_IS_GEO_CUE})
      | (?:{_IS_GEO_CUE})[\s\S]{{0,280}}capital\s+(?:region|district)\b
      # Reykjavik emergency services branding.
      | capital\s+district\s+fire\s+and\s+rescue
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Paris / France "capital region" (YouTube storm cards: "French capital region").
_FR_GEO_CUE = (
    r'\bfrance\b|\bfrench\b|\bparis\b|'
    r'\#france\b|\#paris\b|\#french\b'
)

_FR_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        french\s+capital\s+region
      | capital\s+region\s+of\s+(?:france|paris)\b
      | capital\s+region\b[\s\S]{{0,200}}(?:{_FR_GEO_CUE})
      | (?:{_FR_GEO_CUE})[\s\S]{{0,200}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Brussels / Belgium "Capital Region" (Brussels Times municipality / RNP-07L cards).
# Hyphen and slash forms are already hard-negatives; this catches co-occurrence
# ("City of Brussels … municipality in the Capital Region").
_BE_GEO_CUE = (
    r'\bbrussels\b|\bbelgium\b|\bbelgian\b|'
    r'\#brussels\b|\#belgium\b|\#belgian\b|'
    r'brussels\s+times|rnp-?07l\b|brusselsairport|'
    r'flanders\b|wallonia\b|anderlecht\b|schaerbeek\b'
)

_BE_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        brussels[- /]capital\s+region
      | belgian\s+capital\s+region
      | capital\s+region\s+of\s+(?:belgium|brussels)\b
      | capital\s+region\b[\s\S]{{0,280}}(?:{_BE_GEO_CUE})
      | (?:{_BE_GEO_CUE})[\s\S]{{0,280}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Warsaw / Poland "Capital Region" (Eurostat / Polandinsight GDP cards).
_PL_GEO_CUE = (
    r'\bwarsaw\b|\bpoland\b|\bpolish\b|\bpln\b|'
    r'\#warsaw\b|\#poland\b|\#polish\b|'
    r'polandinsight|eurostat\b|mazowieckie\b'
)

_PL_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        warsaw\s+capital\s+region
      | polish\s+capital\s+region
      | capital\s+region\s+of\s+(?:poland|warsaw)\b
      | capital\s+region\b[\s\S]{{0,280}}(?:{_PL_GEO_CUE})
      | (?:{_PL_GEO_CUE})[\s\S]{{0,280}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Delhi / India "capital region" (IMD flood cards; not NY Capital Region).
_IN_GEO_CUE = (
    r'\bdelhi\b|\bindia\b|\bindian\b|new\s+delhi\b|'
    r'\#delhi\b|\#india\b|\#indian\b|\#delhirain\b|'
    r'\#innews\b|imd\s+red\s+alert|\bimd\b[\s\S]{0,40}\bdelhi\b|'
    r'noida\b|gurugram\b|gurgaon\b|ncr\s+delhi\b'
)

_IN_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        (?:indian|delhi)\s+capital\s+region
      | capital\s+region\s+of\s+(?:india|delhi)\b
      | capital\s+region\b[\s\S]{{0,280}}(?:{_IN_GEO_CUE})
      | (?:{_IN_GEO_CUE})[\s\S]{{0,280}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Cardiff / Wales "Capital Region" (Nation.Cymru / UK city-region cards).
_UK_WALES_GEO_CUE = (
    r'\bcardiff\b|\bwales\b|\bwels[h]\b|\bcymru\b|'
    r'\#cardiff\b|\#wales\b|\#cymru\b|\#welsh\b|'
    r'nation\.cymru|south[- ]east\s+wales|'
    r'national\s+wealth\s+fund|\bswansea\b'
)

_UK_WALES_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        cardiff\s+capital\s+region
      | welsh\s+capital\s+region
      | capital\s+region\s+of\s+(?:wales|cardiff)\b
      | capital\s+region\b[\s\S]{{0,280}}(?:{_UK_WALES_GEO_CUE})
      | (?:{_UK_WALES_GEO_CUE})[\s\S]{{0,280}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Dublin / Ireland "capital region" (MetroLink / Irish Government cards).
_IRELAND_GEO_CUE = (
    r'\bdublin\b|\bireland\b|\birish\b|\bswords\b|'
    r'\#dublin\b|\#ireland\b|\#irish\b|'
    r'\bmetrolink\b|irish\s+government|'
    r'dublin\s+city\s+centre|republic\s+of\s+ireland'
)

_IRELAND_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        (?:irish|dublin)\s+capital\s+region
      | capital\s+region\s+of\s+(?:ireland|dublin)\b
      | capital\s+region\b[\s\S]{{0,280}}(?:{_IRELAND_GEO_CUE})
      | (?:{_IRELAND_GEO_CUE})[\s\S]{{0,280}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Metro Manila / Philippines "capital region" (Straits Times jobless cards).
_PH_GEO_CUE = (
    r'\bmanila\b|\bphilippines?\b|\bfilipino\b|'
    r'metro\s+manila\b|\#manila\b|\#philippines?\b|'
    r'straitstimes\.com|\#inquirer\b|\binquirer\.net\b'
)

_PH_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        (?:philippine|manila|metro\s+manila)\s+capital\s+region
      | capital\s+region\s+of\s+(?:the\s+)?(?:philippines|manila|metro\s+manila)\b
      | capital\s+region\b[\s\S]{{0,280}}(?:{_PH_GEO_CUE})
      | (?:{_PH_GEO_CUE})[\s\S]{{0,280}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Tallahassee FL "Capital Region" MPO (CRTPA / Orchard Pond / SunTrail).
_FL_CRTPA_GEO_CUE = (
    r'\bcrtpa\b|orchard\s+pond(?:\s+greenway)?\b|\bsuntrail\b|'
    r'\btallahassee\b|\#tallahassee\b|\#tlh\b|'
    r'leon\s+county|wakulla\s+county|gadsden\s+county'
)

_FL_CRTPA_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        capital\s+region\s+transportation\s+planning\s+agency
      | capital\s+region\b[\s\S]{{0,280}}(?:{_FL_CRTPA_GEO_CUE})
      | (?:{_FL_CRTPA_GEO_CUE})[\s\S]{{0,280}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Venezuela "capital region" (Caracas / La Guaira earthquake / CounterPunch cards).
_VE_GEO_CUE = (
    r'\bvenezuela\b|\bvenezuelan\b|\bcaracas\b|la\s+guaira\b|'
    r'\#venezuela\b|\#caracas\b|\#laguaira\b|counterpunch\.org'
)

_VE_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        venezuela(?:n)?\s+capital\s+region
      | capital\s+region\s+of\s+(?:venezuela|caracas)\b
      | (?:caracas|la\s+guaira)\s+capital\s+region
      | capital\s+region\b[\s\S]{{0,280}}(?:{_VE_GEO_CUE})
      | (?:{_VE_GEO_CUE})[\s\S]{{0,280}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Lima / Peru "capital region" municipal election wires — not NY.
_PE_GEO_CUE = (
    r'\bperu\b|\bperuvian\b|\blima\b|'
    r'\#peru\b|\#lima\b|\#peruvian\b'
)

_PE_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        peru(?:vian)?\s+capital\s+region
      | lima\s+capital\s+region
      | capital\s+region\s+of\s+(?:peru|lima)\b
      | capital\s+region\b[\s\S]{{0,280}}(?:{_PE_GEO_CUE})
      | (?:{_PE_GEO_CUE})[\s\S]{{0,280}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Boston Newton village / MBTA Worcester Line / Newtonville NJ — not Colonie.
_NEWTONVILLE_MA = re.compile(
    r"""
    (?:
        newtonville[\s\S]{0,220}(?:
            \bboston\b|\bmbta\b|\#mbta\b|newton\s*,?\s*ma\b|newton\s+highlands|
            west\s+newton|worcester\s+line|garden\s+city|
            \bnj\b|\bnew\s+jersey\b|\#newjersey\b|
            village\s+day|setti\s+(?:d\.?\s+)?warren|marc\s+laredo|
            austin\s+street|john\s+kerry|newton\s+turned\s+out|
            newtonville\s+books|langley\s+rd|newtonvillebooks\.com|
            newtonvillebooks(?:\.bsky\.social)?|
            \bmassachusetts\b|\#massachusetts\b|
            # Newton MA senior center / village street (not Colonie Newtonville Ave).
            cooper\s+center(?:\s+for\s+active\s+living)?|
            walnut\s+street
        )
      | (?:
            \bboston\b|\bmbta\b|\#mbta\b|newton\s*,?\s*ma\b|newton\s+highlands|
            west\s+newton|worcester\s+line|
            \bnj\b|\bnew\s+jersey\b|\#newjersey\b|
            village\s+day|setti\s+(?:d\.?\s+)?warren|marc\s+laredo|
            austin\s+street|john\s+kerry|newton\s+turned\s+out|
            newtonville\s+books|langley\s+rd|newtonvillebooks\.com|
            newtonvillebooks(?:\.bsky\.social)?|
            \bmassachusetts\b|\#massachusetts\b|
            cooper\s+center(?:\s+for\s+active\s+living)?|
            walnut\s+street
        )[\s\S]{0,220}newtonville
      | newtonville\s*,?\s*(?:nj|n\.j\.|new\s+jersey|ma|m\.a\.|massachusetts)\b
      # Job boards: "MA - Newtonville" / "Massachusetts - Newtonville".
      | \bma\s*[-–—]\s*newtonville\b
      | \bmassachusetts\s*[-–—]\s*newtonville\b
      | newtonville\s+books\b
      | newtonvillebooks(?:\.bsky\.social)?\b
      | cooper\s+center\s+for\s+active\s+living\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# WAMC's Mid-Hudson desk covers Bard College (Annandale); bare ``wamc`` + Bard
# must not keep without Cap Region anchors.
_WAMC_BARD_HUDSON = re.compile(
    r"""
    (?:
        bard\s+college\b
      | \bbotstein\b
      | annandale(?:-|\s+)on(?:-|\s+)hudson\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# WAMC covers Western Mass as well as Cap Region; Westfield MA civic / UMass
# Amherst data-center wires must not keep on a bare ``wamc`` strong positive.
_WAMC_WESTERN_MASS = re.compile(
    r"""
    (?:
        westfield(?:['\u2019]?s)?\s+planning\s+board\b
      | \bwestfield\b[\s\S]{0,120}(?:
            \bumass\b|university\s+of\s+massachusetts|
            \bamherst\b|\#amherst\b|
            \bmassachusetts\b|\#massachusetts\b|
            westfield\s*,?\s*ma\b|\#westfieldma\b|
            \bservistar\b
        )
      | (?:
            \bumass\b|university\s+of\s+massachusetts|
            \bamherst\b|\#amherst\b|
            \bmassachusetts\b|\#massachusetts\b|
            westfield\s*,?\s*ma\b|\#westfieldma\b|
            \bservistar\b
        )[\s\S]{0,120}\bwestfield\b
      | westfield\s*,?\s*ma\b
      | \#westfieldma\b
      # Springfield MA / Healey / WMass east-west rail wires (not Cap Region).
      # Keep cues paired with Springfield so Cap Region WAMC east-west rail
      # advocacy (Albany terminus) is not dropped.
      | springfield(?:['\u2019]?s)?\s+union\s+station\b
      # Springfield City Hall / City Council civic copy (Western Mass desk).
      | springfield(?:['\u2019]?s)?\s+city\s+(?:hall|council)\b
      | \bspringfield\b[\s\S]{0,100}city\s+(?:hall|council)\b
      | city\s+(?:hall|council)[\s\S]{0,100}\bspringfield\b
      | \bspringfield\b[\s\S]{0,140}(?:
            \bhealey\b|\bwmass\b|west(?:ern)?\s+mass(?:achusetts)?\b|
            \bmassachusetts\b|\#massachusetts\b|springfield\s*,?\s*ma\b|
            east[\s\-]+west\s+rail\b|gov\.?\s+maura\s+healey\b
        )
      | (?:
            \bhealey\b|\bwmass\b|west(?:ern)?\s+mass(?:achusetts)?\b|
            \bmassachusetts\b|\#massachusetts\b|springfield\s*,?\s*ma\b|
            east[\s\-]+west\s+rail\b|gov\.?\s+maura\s+healey\b
        )[\s\S]{0,140}\bspringfield\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# CT bank-job "Capital District" (East Hartford) — not NY Capital District.
_CT_CAPITAL_DISTRICT = re.compile(
    r"""
    (?:
        capital\s+district[\s\S]{0,140}(?:
            east\s+hartford|\bhartford\b|\bconnecticut\b|(?<![a-z0-9])ct-
        )
      | (?:
            east\s+hartford|\bhartford\b|\bconnecticut\b|(?<![a-z0-9])ct-
        )[\s\S]{0,140}capital\s+district
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Connecticut "Capital Region" (CRCOG / Capitol Planning Region) — not NY.
_CT_GEO_CUE = (
    r'\bconnecticut\b|\#ct\b|\#connecticut\b|'
    r'\bwillington\b|\bstafford\b|\btolland\b|'
    r'\bhartford\b|east\s+hartford|'
    r'capitol\s+planning\s+region|'
    r'\#\w*capitolplanningregion\b'
)

_CT_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        capital\s+region\s+council\s+of\s+governments\b
      | capital\s+region\s+of\s+connecticut\b
      | connecticut\s+capital\s+region
      | capitol\s+planning\s+region
      | \#\w*capitolplanningregion\b
      | capital\s+region\b[\s\S]{{0,280}}(?:{_CT_GEO_CUE})
      | (?:{_CT_GEO_CUE})[\s\S]{{0,280}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Long Island / Adelphi "Green Island Sangha" — not Village of Green Island NY.
_GREEN_ISLAND_OTHER = re.compile(
    r"""
    (?:
        green\s+island\s+sangha
      | green\s+island[\s\S]{0,160}(?:adelphi|long\s+island|plum\s+village)
      | (?:adelphi|long\s+island|plum\s+village)[\s\S]{0,160}green\s+island
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Brunswick Schools (OH) + NYC tournament cards — not Town of Brunswick NY.
_BRUNSWICK_SCHOOLS_OTHER = re.compile(
    r"""
    (?:
        brunswick\s+schools?\b[\s\S]{0,220}(?:
            new\s+york\s+city|nba\s+math\s+hoops|\bcleveland\b
        )
      | (?:
            new\s+york\s+city|nba\s+math\s+hoops|\bcleveland\b
        )[\s\S]{0,220}brunswick\s+schools?\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Off-region "The Egg" — Kansas City Art Garden, Brussels EGG, egg festivals.
_EGG_KANSAS_CITY = re.compile(
    r"""
    (?:
        (?:the\s+)?egg\s+and\s+art\s+garden
      | art\s+garden\s+kc\b
      | \bat\s+the\s+egg\b[\s\S]{0,120}(?:
            kansas\s+city|\bkc\b|\bbrussels\b|\bbelgium\b|\beurope(?:'s|s)?\b
        )
      | (?:
            kansas\s+city|\bkc\b|\bbrussels\b|\bbelgium\b|\beurope(?:'s|s)?\b
        )[\s\S]{0,120}\bat\s+the\s+egg\b
      | bottoms?\s+up\s+festival[\s\S]{0,80}\bthe\s+egg\b
      | \bat\s+the\s+egg\s+festival\b
      | \begg\s+festival\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Saratoga stakes titles often appear as prior form in Keeneland / Breeders' Cup
# workout wires — not Cap Region race-day copy.
_SARATOGA_STAKES_AWAY = re.compile(
    r"""
    (?:
        (?:h\.?\s*allen\s+)?jerkens(?:\s+memorial)?\b
      | personal\s+ensign(?:\s+stakes)?\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

_KEENELAND_AWAY = re.compile(
    r"""
    (?:
        \bkeeneland\b
      | breeders['\u2019]?\s+cup\b[\s\S]{0,80}\bkeeneland\b
      | \bkeeneland\b[\s\S]{0,80}breeders['\u2019]?\s+cup\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Finland "capital region" (Helsinki / HSL winter timetables).
_FI_GEO_CUE = (
    r'\bfinland\b|\bfinnish\b|\bhelsinki\b|'
    r'\#finland\b|\#helsinki\b|helsinki\s+region\s+transport|'
    r'(?<![a-z0-9])hsl(?![a-z0-9])'
)

_FI_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        finnish\s+capital\s+region
      | capital\s+region\s+of\s+(?:finland|helsinki)\b
      | capital\s+region\b[\s\S]{{0,160}}(?:{_FI_GEO_CUE})
      | (?:{_FI_GEO_CUE})[\s\S]{{0,160}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Denmark "capital region" (Copenhagen / Hovedstaden / light-rail wires).
_DK_GEO_CUE = (
    r'\bdenmark\b|\bdanish\b|\bcopenhagen\b|\bhovedstaden\b|'
    r'hovedstadens\s+letbane|\bletbane\b|'
    r'\bish[øo]j\b|\blundtofte\b|\bgladsaxe\b|'
    r'\bdr\s+reports\b|\#dkpol\b'
)

_DK_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        danish\s+capital\s+region
      | capital\s+region\s*,?\s*denmark\b
      | capital\s+region\s+of\s+(?:denmark|copenhagen)\b
      | capital\s+region\b[\s\S]{{0,200}}(?:{_DK_GEO_CUE})
      | (?:{_DK_GEO_CUE})[\s\S]{{0,200}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Alberta "capital region" (Edmonton metro / #AbPoli data-centre wires).
_AB_GEO_CUE = (
    r'\balberta\b|\bedmonton\b|\bcalgary\b|'
    r'\#ab(?:poli|leg)\b|\#cdnpoli\b|\bglubish\b|'
    r'\bcdnpoli\b|alberta\s+faces\b|'
    # CTV Edmonton school cards often omit Alberta in short weld-off copy.
    r'river\s+city\s+weld\s+off\b'
)

_AB_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        alberta\s+capital\s+region
      | capital\s+region\s+of\s+(?:alberta|edmonton)\b
      | capital\s+region\b[\s\S]{{0,200}}(?:{_AB_GEO_CUE})
      | (?:{_AB_GEO_CUE})[\s\S]{{0,200}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Bulgaria "capital region" (Sofia GPS / aviation wires).
_BG_GEO_CUE = (
    r'\bbulgaria\b|\bbulgarian\b|\bsofia\b|'
    r'informat\.ro|\#bgpoli\b'
)

_BG_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        bulgarian\s+capital\s+region
      | capital\s+region\s+of\s+(?:bulgaria|sofia)\b
      | capital\s+region\b[\s\S]{{0,200}}(?:{_BG_GEO_CUE})
      | (?:{_BG_GEO_CUE})[\s\S]{{0,200}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Japan "capital region" (Tokyo metro earthquake / rail wires).
_JP_GEO_CUE = (
    r'\bjapan\b|\bjapanese\b|\btokyo\b|'
    r'\bibaraki\b|\bchiba\b|\bsaitama\b|\bkanagawa\b|'
    r'\byokohama\b|\bosaka\b|\#japan\b'
)

_JP_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        japanese\s+capital\s+region
      | capital\s+region\s+of\s+(?:japan|tokyo)\b
      | capital\s+region\b[\s\S]{{0,200}}(?:{_JP_GEO_CUE})
      | (?:{_JP_GEO_CUE})[\s\S]{{0,200}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Michigan "capital region" (Lansing / Capital Region International Airport).
_MI_GEO_CUE = (
    r'\blansing\b|\bmichigan\b|\#miwx\b|'
    r'grand\s+rapids|nws\s+grand\s+rapids|'
    r'capital\s+region\s+international\s+airport|'
    # ICAO for Capital Region International Airport (Lansing). Case-sensitive so
    # "the Klan" next to a NY capital-region post is not a Michigan cue.
    r'(?-i:\bKLAN\b)'
)

_MI_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        michigan\s+capital\s+region
      | capital\s+region\s+international\s+airport
      | capital\s+region\s+of\s+(?:michigan|lansing)\b
      # Celebplanes / flight trackers: "KLAN (Capital Region)" / "Capital Region→PIT".
      # Uppercase ICAO only — "Klan" is not Lansing.
      | (?-i:\bKLAN\b)[\s\S]{{0,80}}capital\s+region\b
      | capital\s+region\b[\s\S]{{0,80}}(?-i:\bKLAN\b)
      | capital\s+region\s*[→\->]+\s*pittsburgh\b
      | capital\s+region\b[\s\S]{{0,200}}(?:{_MI_GEO_CUE})
      | (?:{_MI_GEO_CUE})[\s\S]{{0,200}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Australia "capital region" (Canberra / ACT / Queanbeyan charities).
_AU_GEO_CUE = (
    r'\bcanberra\b|\bqueanbeyan\b|\baustralia\b|\baustralian\b|'
    r'\#auspol\b|riseabovecbr|\.org\.au\b|'
    r'australian\s+capital\s+territory|\bact\s+eden'
)

_AU_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        australian\s+capital\s+region
      | capital\s+region\s+cancer\s+relief
      | rise\s+above\s*[-–—]?\s*capital\s+region
      | capital\s+region\s+of\s+(?:australia|canberra|act)\b
      | capital\s+region\b[\s\S]{{0,160}}(?:{_AU_GEO_CUE})
      | (?:{_AU_GEO_CUE})[\s\S]{{0,160}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Georgia (US) "capital region" (Atlanta metro ICE / wire mirrors).
_GA_ATLANTA_GEO_CUE = (
    r'\batlanta\b|\bgeorgia\b|\#ga(?:pol|wx|politics)\b|'
    r'state\s+of\s+georgia|operation\s+safe\s+community'
)

_GA_ATLANTA_CAPITAL_REGION = re.compile(
    rf"""
    (?:
        (?:atlanta|georgia)\s+capital\s+region
      | capital\s+region\s+of\s+(?:georgia|atlanta)\b
      | capital\s+region\b[\s\S]{{0,160}}(?:{_GA_ATLANTA_GEO_CUE})
      | (?:{_GA_ATLANTA_GEO_CUE})[\s\S]{{0,160}}capital\s+region\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Japanese poetry / translation using "capital district" (not NY).
_JP_CAPITAL_DISTRICT = re.compile(
    r"""
    (?:
        \#senryu\b
      | \bsenryu\b
      | \bbanzai\b
      | capital\s+district\b[\s\S]{0,120}[\u3040-\u30ff\u3400-\u9fff]
      | [\u3040-\u30ff\u3400-\u9fff][\s\S]{0,120}capital\s+district\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Image alt-text "drought/burnt hills" / "Burnt hillside" / Italy travel poetry —
# not the town of Burnt Hills.
_BURNT_HILLS_DESCRIPTIVE = re.compile(
    r"""
    (?:
        (?:drought|wildfire|scorched|charred|brown|fire|gorse)\b[\s\S]{0,60}burnt\s+hills
      | burnt\s+hills(?:ide)?\b[\s\S]{0,60}(?:drought|wildfire|scorched|
         charred|fire|gorse|huddersfield)
      | drought\s*/\s*burnt\s+hills
      | burnt\s+hillside\b
      # Lucca / Italy travel poetry: "burnt hills, sweet wine, olive cicada…"
      | burnt\s+hills[\s\S]{0,160}(?:
            \#lucca\b|\#italy\b|\blucca\b|\bitaly\b|olive\s+cicada|
            sweet\s+wine|medieval\s+walls|\#poetry\b|\#travel\b
          )
      | (?:
            \#lucca\b|\#italy\b|\blucca\b|\bitaly\b|olive\s+cicada|
            sweet\s+wine|medieval\s+walls
          )[\s\S]{0,160}burnt\s+hills
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# National USPS / mailbox dump bots list Cap Region places beside out-of-state ZIPs.
_OTHER_STATE_ZIP = (
    r'(?-i:\b(?:'
    r'AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|'
    r'MT|NE|NV|NH|NJ|NM|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY'
    r')\b)\s+\d{5}\b'
)
# Cap Region places seen in national mailbox dumps beside out-of-state ZIPs.
# Keep this list narrow: some single Cap Region rows in dump bots are intentional
# keeps (e.g. Wynantskill alone with one PA ZIP).
_CAP_REGION_USPS_PLACE = (
    r'(?:'
    r'burnt\s+hills|duanesburg|slingerlands'
    r')'
)
_USPS_MULTI_STATE = re.compile(
    rf"""
    (?:
        {_CAP_REGION_USPS_PLACE}\s*,?\s*ny\s+\d{{5}}[\s\S]{{0,500}}(?:{_OTHER_STATE_ZIP})
      | (?:{_OTHER_STATE_ZIP})[\s\S]{{0,500}}{_CAP_REGION_USPS_PLACE}\s*,?\s*ny\s+\d{{5}}
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Roblox game maps named after Rensselaer County — not local news.
_RENSSELAER_ROBLOX = re.compile(
    r"""
    (?:
        \#roblox\b
      | \broblox\b
      | rensselaer\s+county[\s\S]{0,80}\broblox\b
      | \broblox\b[\s\S]{0,80}rensselaer\s+county
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Disney's Saratoga Springs Resort (WDW) — not Saratoga Springs NY.
_DISNEY_SARATOGA = re.compile(
    r"""
    (?:
        disney(?:['\u2019]?s)?\s+saratoga\s+springs
      | saratoga\s+springs\s+resort
      | treehouse\s+villas
      | \bwdwmagic\b
      | wdwmagic\.com
      | disney\s+world
      | \bwdw\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# European Malta / AIS shipping / Gozo film / Netherlands Rotterdam — not
# Town of Malta NY or Town of Rotterdam NY.
_MALTA_EUROPE = re.compile(
    r"""
    (?:
        \bmmsi\b
      | \bvesselalert\b
      | \bais\b
      | flag:\s*malta\b
      | bandera:\s*malta\b
      | dest\.?\s*:\s*rotterdam\b
      | \blmml\b
      | isle\s+of\s+mtv
      | mediterranean
      | \bmalti\b
      | callsign:\s*9ha
      | \b9ha\d+\b
      | \b9h-[a-z0-9]+\b
      | wizz\s+air\s+malta
      | malta\s+international
      | malta\s+sends\b
      | wildfires?\s+in\s+portugal
      | \bportugal\b[\s\S]{0,80}\bmalta\b
      | \bmalta\b[\s\S]{0,80}\bportugal\b
      # Gozo / Lovin Malta film tourism (Troy as film title, not Troy NY).
      | \bgozo\b
      | lovin\s+malta
      | film(?:ed|ing)?\s+on\s+gozo
      | malta\s+as\s+a\s+film
      | \bmgarr\b
      # Malta Tourism / JFK nonstop (Delta Endless Summer cards).
      | malta\s+tourism
      | endless\s+summer[\s\S]{0,60}\bmalta\b
      | \bmalta\b[\s\S]{0,60}endless\s+summer
      | jfk[\s\-–—]*malta
      | malta[\s\-–—]*jfk
      | delta(?:['\u2019]?s)?\s+nonstop[\s\S]{0,60}\bmalta\b
      | \beturbonews\b
      | eturbonews\.com
      # Country of Malta national holidays / republic cues (not Town of Malta NY).
      | malta\s+independence(?:\s+day)?\b
      | independence\s+day[\s\S]{0,40}\bmalta\b
      | \bmalta\b[\s\S]{0,40}independence\s+day
      | republic\s+of\s+malta\b
      | \bvalletta\b
      # Rotterdam, The Netherlands (architecture / football wire mirrors).
      | \bthe\s+netherlands\b
      | \bnetherlands\b
      | \bfeyenoord\b
      | sparta\s+rotterdam
      | \barchdaily\b
      | archdaily\.com
      # Dutch "New York Pizza" chain bankruptcies (vestigingen / failliet / Rijnmond).
      | new\s+york\s+pizza
      | \brotterdamse\b
      | \bfailliet\b
      | \bvestigingen?\b
      | \brijnmond\b
      | rijnmond\.nl
      | \bdagblad010\b
      | dagblad010\.nl
      | \bomroepdelft\b
      | omroepdelft\.nl
      # International Film Festival Rotterdam (IFFR) — not Town of Rotterdam NY.
      | rotterdam\s+film(?:s)?\b
      | film\s+festival[\s\S]{0,40}\brotterdam\b
      | \biffr\b
      # DrupalCon Rotterdam / #DrupalConRotterdam — not Town of Rotterdam NY.
      | drupalcon\s*rotterdam\b
      | \#drupalconrotterdam\b
      | drupalcon[\s\S]{0,60}\brotterdam\b
      | \brotterdam\b[\s\S]{0,60}drupalcon
      | \#drupal\b[\s\S]{0,80}\#?drupalconrotterdam\b
      # Book / tourism photos of Hotel New York in Rotterdam.
      | new\s+york\s+hotel[\s\S]{0,60}\brotterdam\b
      | \brotterdam\b[\s\S]{0,60}new\s+york\s+hotel
      | hotel\s+new\s+york[\s\S]{0,60}\brotterdam\b
      # World-city architecture/design calendars list NL Rotterdam next to NYC.
      | archinect\.com
      | architecture\s+(?:&|and)\s+design[\s\S]{0,160}\brotterdam\b
      | \brotterdam\b[\s\S]{0,160}architecture\s+(?:&|and)\s+design
      | \b(?:paris|london|hong\s+kong|detroit)\b[\s\S]{0,220}\brotterdam\b
      | \brotterdam\b[\s\S]{0,220}\b(?:paris|london|hong\s+kong|detroit)\b
      # Dutch copy uses Parijs / Londen (not Paris / London) next to Rotterdam.
      | \b(?:parijs|londen)\b[\s\S]{0,220}\brotterdam\b
      | \brotterdam\b[\s\S]{0,220}\b(?:parijs|londen)\b
      # Rotterdam-Zuid fashion week / Trouw binnenland cards + bare "New York".
      | rotterdam[\s\-]+zuid\b
      | fashion\s+week[\s\S]{0,80}\brotterdam\b
      | \brotterdam\b[\s\S]{0,80}fashion\s+week
      | trouw\.nl
      # Artist bios: Glasgow/Scotland → Rotterdam → Chicago / Cape Cod / NYC.
      | \bglasgow\b[\s\S]{0,240}\brotterdam\b
      | \brotterdam\b[\s\S]{0,240}\bglasgow\b
      | \bscotland\b[\s\S]{0,240}\brotterdam\b
      | \brotterdam\b[\s\S]{0,240}\bscotland\b
      | \bcape\s+cod\b[\s\S]{0,240}\brotterdam\b
      | \brotterdam\b[\s\S]{0,240}\bcape\s+cod\b
      | moved\s+with\s+(?:his|her|their)\s+family\s+to\s+rotterdam\b
      # Dutch domestic news (AD.nl) often names Rotterdam + Den Haag without
      # the English word "Netherlands". Hashtag forms (#DenHaag / #Curaçao)
      # lack the space that ``den haag`` requires.
      | \bden\s+haag\b
      | \#denhaag\b
      | \bdenhaag\b
      | \bthe\s+hague\b
      | \bcura[cç]ao\b
      | \#cura[cç]ao\b
      | \bnederland(?:er|se)?\b
      | \#nederland\b
      | \bahoy\s+rotterdam\b
      | ad\.nl/
      | \bbinnenland\b
      # Dutch bridge / Brabant wires list Erasmusbrug Rotterdam next to Brooklyn Bridge.
      | \berasmusbrug\b
      | \bden\s+bosch\b
      | \bdommel\b
      | \bbrabant(?:s)?\b
      | brabantsdagblad
      | ponte\s+vecchio
      # IFFR / festival discovery copy: "discovered in Rotterdam" + Venice/Tribeca.
      | discovered\s+in\s+rotterdam\b
      | filmmaker[\s\S]{0,100}\brotterdam\b
      | \brotterdam\b[\s\S]{0,100}filmmaker
      | \brotterdam\b[\s\S]{0,200}(?:tribeca|jeddah|\#?venice\d*|venice\s+film)
      | (?:tribeca|jeddah|\#?venice\d*|venice\s+film)[\s\S]{0,200}\brotterdam\b
      | georgian\s+filmmaker
      # German oil-market wires list NL Rotterdam with New York / Frankfurt exchanges.
      | \bniederlanden\b
      | \bniederlande\b
      | \bniederl[aä]nd(?:isch|ische|ischer|isches)?\b
      | frankfurt\s+am\s+main\b
      | \bb[oö]rsen\b
      | \b[oö]lpreis(?:es)?\b
      | oil\s+(?:price|market|hub)[\s\S]{0,140}\brotterdam\b
      | \brotterdam\b[\s\S]{0,140}oil\s+(?:price|market|hub)
      # Diesel / fuel export wires: "New York futures and prices in Rotterdam".
      | prices?\s+in\s+rotterdam\b
      | \bdiesel\b[\s\S]{0,140}\brotterdam\b
      | \brotterdam\b[\s\S]{0,140}\bdiesel\b
      | new\s+york\s+futures[\s\S]{0,100}\brotterdam\b
      | \brotterdam\b[\s\S]{0,100}new\s+york\s+futures
      | fuel\s+(?:exports?|traders?)[\s\S]{0,140}\brotterdam\b
      | \brotterdam\b[\s\S]{0,140}fuel\s+(?:exports?|traders?)
      # Dutch landscape / architecture firms listing Rotterdam + NYC offices.
      | dutch\s+landscape
      | offices\s+in\s+rotterdam\b
      | rotterdam\s+and\s+new\s+york\s+city\b
      | new\s+york\s+city[\s\S]{0,80}offices?\s+in\s+rotterdam\b
      | \bhouston\b[\s\S]{0,220}\brotterdam\b
      | \brotterdam\b[\s\S]{0,220}\bhouston\b
      | \brotterdam\b[\s\S]{0,180}(?:
            frankfurt|niederlanden|niederlande|\bbrd\b|saudi|yemen|houthi|huthi
          )
      | (?:
            frankfurt|niederlanden|niederlande|\bbrd\b|saudi|yemen|houthi|huthi
          )[\s\S]{0,180}\brotterdam\b
      # Dutch AD.nl / mayor-summit wires: Rotterdam + New York (Mamdani) unlocked
      # Town of Rotterdam via bare "New York" context without English "Netherlands".
      | \bburgemeester(?:stop)?\b
      | \bveteranendag\b
      | carola\s+schouten
      | \bin\s+de\s+vs\b
      | \bkennisgemaakt\b
      | \bcollega\b[\s\S]{0,80}\b(?:new\s+york|mamdani)\b
      | \b(?:new\s+york|mamdani)\b[\s\S]{0,80}\bcollega\b
      # Dutch art / Telegraaf wires: de Kooning left Rotterdam for New York +
      # Rijksmuseum — not Town of Rotterdam NY.
      | \brijksmuseum\b
      | telegraaf\.nl
      | \btelegraaf\b
      | \beregalerij\b
      | de\s+kooning
      | \bverstekeling\b
      | \breclametekenaar\b
      | \bvrachtschip\b
      # Dutch musical calendars: LuxorTheater Rotterdam + Winter Garden NYC premiere.
      | \bluxortheater\b
      | luxor\s+theater
      | \bde\s+musical\b
      | in\s+premi[eè]re
      | \belaine\s+paige\b
      | winter\s+garden[- ]theater
      # Country of Malta at the UN / Netanyahu walkouts (NYC headquarters photo).
      | \bmalta\b[\s\S]{0,180}(?:
            netanyahu|united\s+nations|\bun\s+chamber|general\s+assembly|
            u\.?n\.?\s+headquarters
          )
      | (?:
            netanyahu|united\s+nations|\bun\s+chamber|general\s+assembly|
            u\.?n\.?\s+headquarters
          )[\s\S]{0,180}\bmalta\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Brunswick Records (jazz/shellac discographies) — not Town of Brunswick NY.
_BRUNSWICK_RECORDS = re.compile(
    r"""
    (?:
        \(\s*brunswick\s*,\s*\d{4}\s*\)
      | brunswick\s+records?\b
      | brunswick\s+recording\s+session
      | on\s+brunswick\s+(?:records?\b|78s?\b|label\b)
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Nouveau-Brunswick / New Brunswick (Canada) French copy — not Town of Brunswick NY.
# Lookbehind on ambiguous ``brunswick`` already skips ``new-brunswick``; French
# ``Nouveau-Brunswick`` still unlocks via New York sports context.
_BRUNSWICK_NB = re.compile(
    r"""
    (?:
        nouveau[\s\-]+brunswick\b
      | \bnew\s+brunswick\b
      | p[eé]ninsule\s+acadienne
      | \btracadie\b
      | \bacadie\b[\s\S]{0,80}\bbrunswick\b
      | \bbrunswick\b[\s\S]{0,80}\bacadie\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Brunswick Corporation / Tulsa OK job listings — not Town of Brunswick NY.
_BRUNSWICK_OK = re.compile(
    r"""
    (?:
        brunswick[\s\S]{0,80}\b(?:tulsa|oklahoma|\bok\b)\b
      | \b(?:tulsa|oklahoma)\b[\s\S]{0,80}brunswick
      | brunswick\s*,?\s*ok\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Brunswick Corporation (boats / engines / NYSE) — not Town of Brunswick NY.
# "New York-listed boat manufacturer Brunswick" unlocks via bare New York context.
_BRUNSWICK_CORP = re.compile(
    r"""
    (?:
        boat\s+manufacturer\s+brunswick\b
      | brunswick\s+(?:corporation|boat(?:s|ing)?|marine|engines?)\b
      | new\s+york[- ]listed[\s\S]{0,80}\bbrunswick\b
      | \bbrunswick\b[\s\S]{0,80}new\s+york[- ]listed
      | \bnyse\b[\s\S]{0,80}\bbrunswick\b
      | \bbrunswick\b[\s\S]{0,80}\bnyse\b
      | \bmercury\s+marine\b[\s\S]{0,80}\bbrunswick\b
      | \bbrunswick\b[\s\S]{0,80}\bmercury\s+marine\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Far Rockaway / Queens "Brunswick Ave" showroom ads — not Town of Brunswick NY.
_BRUNSWICK_FAR_ROCKAWAY = re.compile(
    r"""
    (?:
        far\s+rockaway\b
      | \#farrockaway\b
      | brunswick\s+ave(?:nue)?\b[\s\S]{0,120}(?:
            far\s+rockaway|\#farrockaway\b|\bqueens\b|\#queens\b
          )
      | (?:
            far\s+rockaway|\#farrockaway\b|\bqueens\b|\#queens\b
        )[\s\S]{0,120}brunswick\s+ave(?:nue)?\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Troy MO / Lincoln County MO citizen-portal cards that mention Rensselaer County
# (often AI-glued Cap Region county names onto Missouri Troy).
_RENSSELAER_TROY_MO = re.compile(
    r"""
    (?:
        \#troylincolncounty\b
      | troy\s+lincoln\s+county\b
      | lincoln\s+county[\s\S]{0,80}\b(?:mo|missouri)\b
      | \b(?:mo|missouri)\b[\s\S]{0,80}lincoln\s+county
      | troy\s*,?\s*mo\b
      | \#mo\b
      | \bmissouri\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Montclair / San Bernardino "Saratoga Park" — not Saratoga Springs NY.
_SARATOGA_PARK_CA = re.compile(
    r"""
    (?:
        saratoga\s+park[\s\S]{0,160}(?:montclair|san\s+bernardino|\#montclair|\bca\b)
      | (?:montclair|san\s+bernardino|\#montclair)[\s\S]{0,160}saratoga\s+park
      | \#montclairsanbernardinocounty
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# GTA / Liberty City vehicle named Albany — not Albany NY.
_GTA_ALBANY = re.compile(
    r"""
    (?:
        liberty\s+city
      | \bgta\s*iv?\b
      | \brockstar\b[\s\S]{0,120}\balbany\b
      | \balbany\b[\s\S]{0,120}(?:liberty\s+city|\bgta\b|cousin\s+roman)
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Wisconsin East Troy / Waterford weather (and similar) must not unlock
# multi_local_places via Cap Region town-name collisions.
_WI_TROY_WATERFORD = re.compile(
    r"""
    (?:
        \#wiwx\b
      | \bwisconsin\b
      | \beast\s+troy\b
      | \be\s+troy\b
      | troy\s+center\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Troy, South Carolina (NWS Greenville-Spartanburg / Greenwood County).
_TROY_SC = re.compile(
    r"""
    (?:
        greenville[- ]spartanburg
      | \bnws\s+greenville
      | upstate\s+south\s+carolina
      | \bspartanburg\b
      | \bwspa\.com\b
      | greenwood\s+county
      | troy\s*,?\s*(?:sc|south\s+carolina)\b
      | (?<![\w.])gsp\.(?:nws|weather)
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Galway Ireland (university / county / League of Ireland / tourism itineraries).
_GALWAY_IRELAND = re.compile(
    r"""
    (?:
        university\s+of\s+galway
      | galway\s*,?\s*ireland\b
      | galway\s+united\b
      | galway\s+fc\b
      | league\s+of\s+ireland
      | county\s+mayo\b
      | cois\s+coiribe
      | \bireland\b
      | \birish\b
      | day\s+tripping\s+from\s+galway
      | \#visitireland\b
      | \#wildatlanticway\b
      | wild\s+atlantic\s+way
      | \bdingle\b
      | \bkinsale\b
      # RTÉ drama / Connemara / Galway Bay — not Town of Galway NY.
      # Reject "Rte 9" / "rte 7" highway abbreviations (digit after).
      | \bconnemara\b
      | galway\s+bay\b
      | \brt[eé]\b(?!\s*\d)
      # Song / playlist titles — not Town of Galway NY.
      | galway\s+girl\b
      | \bed\s+sheeran\b[\s\S]{0,80}galway
      | galway[\s\S]{0,80}\bed\s+sheeran\b
      # Multi-city walking / tourism lists pair Galway with Dublin (and often
      # London/Paris) while NYC only unlocks Cap Region Galway NY.
      | \bdublin\b
      | galway[\s\S]{0,220}\b(?:london|paris|berlin|edinburgh|glasgow)\b
      | \b(?:london|paris|berlin|edinburgh|glasgow)\b[\s\S]{0,220}galway
      # LOI fixture lists often omit "Ireland" / "United".
      | \#derrycityfc\b
      | derry\s+city
      | \bdundalk\b
      | \bsligo\b
      | \bshelbourne\b
      | \bshels\b
      | \bbohemians\b
      | \bbohs\b
      | \bdrogheda\b
      # FAI Cup / Waterford FC wires often omit "Ireland" / "United".
      | \bfai\s+cup\b
      | \#faicup\b
      | waterford\s+fc\b
      | galway\s*/\s*waterford\b
      | waterford\s*/\s*galway\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Scotia (Village of Scotia NY) vs Montreal Banque Scotia / Osheaga stage /
# Stena Line ship names on Rotterdam–Harwich freight routes.
_SCOTIA_MONTREAL = re.compile(
    r"""
    (?:
        banque\s+scotia
      | cin[eé]ma\s+banque\s+scotia
      | scotia\s+forest\s+stage
      | parc\s+jean[-\s]?drapeau
      | \bosheaga\b
      | \bmontr[eé]al\b
      | stena\s+scotia\b
      | \b(?:ms|mv)\s+scotia\b
      | stena\s+line[\s\S]{0,160}\bscotia\b
      | \bscotia\b[\s\S]{0,160}stena\s+line
      | \bscotia\b[\s\S]{0,120}(?:\brotterdam\b|\bharwich\b)
      | (?:\brotterdam\b|\bharwich\b)[\s\S]{0,120}\bscotia\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Watervliet, Michigan (jobs / hospital / HS ratings / I-94 cams) — not Watervliet NY.
_WATERVLIET_MI = re.compile(
    r"""
    (?:
        watervliet\s*,?\s*(?:mi|michigan)\b
      | watervliet[\s\S]{0,80}\b(?:mi|michigan)\b
      | \b(?:mi|michigan)\b[\s\S]{0,80}watervliet
      # SW Michigan HS ratings cards often omit ", MI".
      | watervliet[\s\S]{0,160}\b(?:bridgman|buchanan|red\s+arrow|bloomingdale)\b
      | \b(?:bridgman|buchanan|red\s+arrow|bloomingdale)\b[\s\S]{0,160}watervliet
      # MDOT I-94 rest-area traffic cams omit ", MI" but use I-94 / western lon.
      | i-?\s*94[\s\S]{0,60}watervliet
      | watervliet[\s\S]{0,60}i-?\s*94
      | watervliet\s+ra\b
      | watervliet[\s\S]{0,120}-8[4-7]\.\d
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Richmond VA Mechanicville Turnpike scanner bots — not Mechanicville NY.
_MECHANICVILLE_RVA = re.compile(
    r"""
    (?:
        mechanicville\s+(?:tpke|turnpike)\b
      | \#rva\b[\s\S]{0,160}mechanicville
      | mechanicville[\s\S]{0,160}\#rva\b
      | \brpd\b[\s\S]{0,120}mechanicville
      | mechanicville[\s\S]{0,120}\brpd\b
      | \brichmond\b[\s\S]{0,160}mechanicville
      | mechanicville[\s\S]{0,160}\brichmond\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Loudonville, Ohio (hashtag civic lists / high-school soccer / NWS CLE) —
# not Loudonville NY.
_LOUDONVILLE_OH = re.compile(
    r"""
    (?:
        loudonville\s*,?\s*(?:oh|ohio)\b
      | loudonville[\s\S]{0,160}(?:\#\w*ohio\b|\bohio\b|\#oh\d+\b)
      | (?:\#\w*ohio\b|\bohio\b|\#oh\d+\b)[\s\S]{0,160}loudonville
      | \bwaynedale\b
      | golden\s+bears[\s\S]{0,80}loudonville
      | loudonville[\s\S]{0,80}golden\s+bears
      | \bohsaa\b
      # NWS Cleveland CWA: "over Loudonville, or 16 miles south of Ashland".
      | nws\s+cleveland
      | cleveland\s+oh[\s\S]{0,360}loudonville
      | loudonville[\s\S]{0,360}cleveland\s+oh
      | loudonville[\s\S]{0,360}(?:south\s+of\s+)?ashland\b
      | (?:south\s+of\s+)?ashland[\s\S]{0,360}loudonville
      # Mid-Ohio county lists / NWS copy omit ", OH" and put Ashland far from Loudonville.
      | \b(?:ashland|holmes|knox|morrow|richland)\s+count(?:y|ies)\b[\s\S]{0,400}loudonville
      | loudonville[\s\S]{0,400}\b(?:ashland|holmes|knox|morrow|richland)\s+count
      | \bmansfield\b[\s\S]{0,200}loudonville
      | loudonville[\s\S]{0,200}\bmansfield\b
      | \bmount\s+gilead\b
      | \bperrysville\b
      | \bbellville\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Clifton Park (York / Rotherham, England) — not Clifton Park, NY.
# Watersplash is the Rotherham council paddling pool; handles like
# rotherhamcouncil often omit "Rotherham" in the body.
# Bristol UK bus bots ("Citylines" / inbound route opposite Clifton Park) likewise.
_CLIFTON_PARK_UK = re.compile(
    r"""
    (?:
        \byorkshire\b
      | \bdurham\b
      | \bcricket(?:er)?s?\b
      | county\s+championship
      | \brotherham\b
      | rotherham\s+show
      | \.gov\.uk\b
      | south\s+yorkshire
      | \bwatersplash\b
      | \bbristol\b
      | \bcitylines\b
      | \binbound\s+\d+\b
      | bus\s+bot
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Academic exam proctors — not Schenectady's Proctors theatre.
# Time-of-day event cues ("3:30 pm") otherwise unlock event_local_venue:proctors.
_PROCTORS_ACADEMIC = re.compile(
    r"""
    (?:
        \bemail\s+proctors\b
      | \b(?:contact|notify|message|text|call|ask)\s+(?:the\s+)?proctors\b
      | \bproctors?\s+(?:exam|exams|midterms?|finals?|office\s+hours)\b
      | \bproctor\s+(?:an?\s+)?exam\b
      | \bteachers?\s+and\s+proctors\b
      | \bact\s+as\s+(?:[\w]+\s+){0,4}proctors\b
      | \bexam\b[\s\S]{0,100}\bproctors\b
      | \bproctors\b[\s\S]{0,100}\bexam\b
      | grade\s+syncing
      | letter\s+of\s+rec(?:ommendation)?\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Utah Saratoga Springs (Utah County / #UT / Redwood Road) — not NY Spa City.
# Citizen Portal UT cards and KSL crash copy often omit "Utah" beside the city name.
_SARATOGA_SPRINGS_UTAH = re.compile(
    r"""
    (?:
        saratoga\s+springs\s*,?\s*(?:ut|utah)\b
      | saratoga\s+springs\s+utah\b
      | \#ut\b
      | \#utah\b
      | \butah\s+county\b
      | \butah\b
      | redwood\s+road\b
      | \b2300\s+north\b
      | spring\s+heights\b
      | fox\s+hollow\b
      | talons?\s+cove\b
      | \bksl\b
      | citizenportal\.ai/articles/\d+/Utah\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Baltimore / Catonsville Clifton Park (WMAR 9/11 tributes) — not Clifton Park, NY.
_CLIFTON_PARK_MD = re.compile(
    r"""
    (?:
        \bcatonsville\b
      | \bbaltimore\b
      | \bmaryland\b
      | \#maryland\b
      | \bwmar\b
      | wmar2news
      | flight\s+93
      | \bshanksville\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Lakewood / Cleveland OH Clifton Park neighborhood — not Clifton Park, NY.
_CLIFTON_PARK_OH = re.compile(
    r"""
    (?:
        \blakewood\b
      | \bcleveland\b
      | cleveland\.com
      | \bohio\b
      | \#ohio\b
      | private\s+beach
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Bethlehem, Pennsylvania (SteelStacks / Lehigh Valley), Bethlehem, Maryland
# (USPS / Eastern Shore), or Bethlehem, New Hampshire — not Town of Bethlehem NY.
_BETHLEHEM_PA = re.compile(
    r"""
    (?:
        bethlehem\s*,?\s*(?:pa|pennsylvania|md|maryland|nh|n\.h\.|new\s+hampshire)\b
      | bethlehem\s+area\b
      # City of Bethlehem PA Planning Commission (NY town uses Planning Board).
      | bethlehem\s+planning\s+commission\b
      | bethlehem[\s\S]{0,160}\b(?:
            pa|pennsylvania|philly|philadelphia|md|maryland|nh|n\.h\.|new\s+hampshire
          )\b
      | \b(?:
            pa|pennsylvania|philly|philadelphia|md|maryland|nh|n\.h\.|new\s+hampshire
          )\b[\s\S]{0,160}bethlehem
      # Travel/heritage cards often omit ", PA" (CNN steel town / UNESCO / SteelStacks).
      # Lehigh Valley Morning Call / Allentown–Easton civic copy likewise omits ", PA".
      # WFMZ / Lehigh County URL cards often put PA cues only in the link path.
      | bethlehem[\s\S]{0,220}(?:
            steel(?:stacks|town|\s+town)?|unesco|lehigh\s+valley|
            christmas\s+spirit|industrial\s+heritage|snow\s+globe|
            \#lehighvalley\b|\#allentown\b|\#easton\b|\#pa07\b|
            mcall\.com|\ballentown\b|\beaston\b|
            liberty\s+(?:and|&)\s+freedom|freedom\s+high\s+school|
            wfmz\.com|lehighvalley|lehigh[\s\-]?county
          )
      | (?:
            steel(?:stacks|town|\s+town)?|unesco|lehigh\s+valley|
            christmas\s+spirit|industrial\s+heritage|
            \#lehighvalley\b|\#allentown\b|\#easton\b|\#pa07\b|
            mcall\.com|\ballentown\b|\beaston\b|
            liberty\s+(?:and|&)\s+freedom|freedom\s+high\s+school|
            wfmz\.com|lehighvalley|lehigh[\s\-]?county
          )[\s\S]{0,220}bethlehem
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Academic author surname Latham ("Monica Latham, … Routledge") — not Town of Latham.
# Keep "in Latham" / "Latham, NY" / Tipsy Taco Latham HQ wires as place mentions.
_LATHAM_PERSON_NAME = re.compile(
    r"""
    (?:
        \bmonica\s+latham\b
      | \b[a-z]+\s+latham\s*,\s*[\"“]
      | \blatham\b[\s\S]{0,100}\broutledge\b
      | \broutledge\b[\s\S]{0,100}\blatham\b
      | \blatham\b[\s\S]{0,60}\bisbn\b
      | \bisbn\b[\s\S]{0,100}\blatham\b
      | virginia\s+woolf[\s\S]{0,80}\blatham\b
      | \blatham\b[\s\S]{0,80}virginia\s+woolf
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Person surname Bethlehem (Dutch toxicologist Corine Bethlehem, etc.) — not the town.
# Require a plausible given name before Bethlehem; exclude place prepositions so
# "in Bethlehem" / "of Bethlehem" (Town of Bethlehem, star of Bethlehem) do not match.
_BETHLEHEM_PERSON_NAME = re.compile(
    r"""
    (?:
        toxicoloog[\s\S]{0,60}\bbethlehem\b
      | \bbethlehem\b[\s\S]{0,40}legt\s+uit
      | (?<!town\sof\s)(?<!city\sof\s)
        \b(?!(?:in|of|near|from|at|on|to|and|for|with|into|star)\b)[a-z]+\s+bethlehem\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Floral "star of Bethlehem" / botanical-garden copy — not Town of Bethlehem NY.
_BETHLEHEM_STAR_OF = re.compile(
    r"""
    (?:
        star\s+of\s+bethlehem\b
      | bethlehem[\s\S]{0,120}(?:
            botanical\s+garden|new\s+york\s+botanical|\#pompandpatterns\b|
            grass\s+lily|\blily\b
          )
      | (?:
            botanical\s+garden|new\s+york\s+botanical|\#pompandpatterns\b|
            grass\s+lily
          )[\s\S]{0,120}bethlehem
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Biblical / West Bank Bethlehem and Christmas carol — not Town of Bethlehem NY.
# "#nyc" / "New York" tags on Palestine solidarity posts must not unlock keep.
_BETHLEHEM_HOLY_LAND = re.compile(
    r"""
    (?:
        little\s+town\s+of\s+bethlehem\b
      | o\s+little\s+town\s+(?:of\s+)?bethlehem\b
      | bethlehem[\s\S]{0,200}(?:
            \bpalestine\b|\bisrael\b|west\s+bank|jerusalem|
            \#palestine\b|\#israel\b|palestinian|
            za['\u2019]?atar|earworm|christmas\s+carol|\bhymn\b
          )
      | (?:
            \bpalestine\b|\bisrael\b|west\s+bank|jerusalem|
            \#palestine\b|\#israel\b|palestinian|
            za['\u2019]?atar|earworm|christmas\s+carol|\bhymn\b
          )[\s\S]{0,200}bethlehem
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# NYC-borough churches named Bethlehem — not Town of Bethlehem NY.
# "Bethlehem Lutheran Church … Brooklyn, NY" unlocks NY context without Cap Region.
_BETHLEHEM_OTHER_CITY = re.compile(
    r"""
    (?:
        bethlehem\s+(?:lutheran\s+)?(?:church|congregation|parish)\b[\s\S]{0,120}(?:
            \bbrooklyn\b|\bqueens\b|\bmanhattan\b|\bbronx\b|staten\s+island|
            \#brooklyn\b|\#nyc\b
          )
      | (?:
            \bbrooklyn\b|\bqueens\b|\bmanhattan\b|\bbronx\b|staten\s+island|
            \#brooklyn\b|\#nyc\b
          )[\s\S]{0,120}bethlehem\s+(?:lutheran\s+)?(?:church|congregation|parish)\b
      | bethlehem[\s\S]{0,80}(?:
            \bbrooklyn\b|\bqueens\b|\bmanhattan\b|\bbronx\b|staten\s+island|
            \#brooklyn\b|\#nyc\b
          )
      | (?:
            \bbrooklyn\b|\bqueens\b|\bmanhattan\b|\bbronx\b|staten\s+island|
            \#brooklyn\b|\#nyc\b
          )[\s\S]{0,80}bethlehem
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Algerian Centre de Développement des Technologies Avancées — not Cap Region CDTA.
_CDTA_ALGERIA = re.compile(
    r"""
    (?:
        \bcdta\b[\s\S]{0,220}(?:
            alg[eé]rie|alg[eé]rienne|alg[eé]rien|\balgeria\b|\#algeria\b
          )
      | (?:
            alg[eé]rie|alg[eé]rienne|alg[eé]rien|\balgeria\b|\#algeria\b
          )[\s\S]{0,220}\bcdta\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Spanish recipe "cdta" (cucharadita / teaspoon) — not Cap Region transit CDTA.
# Numeric measures ("4 cdta") and "cdta de …" are culinary; Cap Region copy uses CDTA
# as an agency name (route / bus / schedule), not a measured ingredient.
_CDTA_SPANISH_RECIPE = re.compile(
    r"""
    (?:
        \d+\s*cdta\b
      | \bcdta\s+de\b
      | \bcdta\b[\s\S]{0,120}(?:
            ingredientes?|cucharaditas?|receta|r[uú]cula|tomates?\s+cherry|
            pimiento|aceite\s+de\s+oliva|\#\w*vegana?\b|\#govegan\b
          )
      | (?:
            ingredientes?|cucharaditas?|receta|r[uú]cula|tomates?\s+cherry|
            pimiento|aceite\s+de\s+oliva|\#\w*vegana?\b|\#govegan\b
          )[\s\S]{0,120}\bcdta\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Hot Springs, Arkansas "Spa City" nickname — not Saratoga Springs.
_SPA_CITY_HOT_SPRINGS = re.compile(
    r"""
    (?:
        \bspa\s+city\b[\s\S]{0,200}(?:
            hot\s+springs|\barkansas\b|\#arkansas\b|\#hotsprings\b|
            documentary\s+film\s+festival
          )
      | (?:
            hot\s+springs|\barkansas\b|\#arkansas\b|\#hotsprings\b|
            documentary\s+film\s+festival
          )[\s\S]{0,200}\bspa\s+city\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Parsippany-Troy Hills, NJ (and bare Troy Hills, NJ) — not City of Troy NY.
# Job boards often list NYC on a prior line, which otherwise unlocks NY context.
_TROY_HILLS_NJ = re.compile(
    r"""
    (?:
        parsippany[\s\-]*troy\s+hills\b
      | troy\s+hills\s*,?\s*(?:nj|n\.j\.|new\s+jersey)\b
      | troy\s+hills[\s\S]{0,80}\b(?:nj|n\.j\.|new\s+jersey)\b
      | \b(?:nj|n\.j\.|new\s+jersey)\b[\s\S]{0,80}troy\s+hills\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# "Albany Street" / "N. Albany St." addresses in CNY / Finger Lakes / Groton —
# not City of Albany. #NY19 often unlocks bare NY context on those street cards.
_ALBANY_STREET_CNY = re.compile(
    r"""
    (?:
        albany\s+st(?:reet|\.)?\b[\s\S]{0,160}(?:
            \bcazenovia\b|\#cazenovia\w*|\bcny\b|\#cny\w*|
            central\s+new\s+york|finger\s+lakes|
            \bgroton\b|\btompkins\b|\#ny19\b|\bny-?19\b
          )
      | (?:
            \bcazenovia\b|\#cazenovia\w*|\bcny\b|\#cny\w*|
            central\s+new\s+york|finger\s+lakes|
            \bgroton\b|\btompkins\b|\#ny19\b|\bny-?19\b
          )[\s\S]{0,160}albany\s+st(?:reet|\.)?\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Cuisine adjective "Schenectady-style …" (LA food trucks) — not the city.
_SCHENECTADY_STYLE = re.compile(
    r'\bschenectady[\s-]+style\b',
    re.IGNORECASE,
)

# NYC Animal Care Center / ACCNYC share cards name pets "Troy ####" — not City of Troy.
# Queens / ACCNYC copy unlocks via bare NYC context unless gated.
_TROY_NYC_ANIMAL = re.compile(
    r"""
    (?:
        # Shelter ID style common on ACCNYC urgency cards.
        \btroy\s+\d{5,}\b
      | (?:
            \baccnyc\b
          | accnyc\.org
          | nyc\s+animal\s+care
          | animal\s+care\s+center[\s\S]{0,40}\bnyc\b
          | \bnyc\b[\s\S]{0,40}animal\s+care\s+center
          | queens\s+location
          | \bacc\s+nyc\b
        )[\s\S]{0,240}\btroy\b
      | \btroy\b[\s\S]{0,240}(?:
            \baccnyc\b
          | accnyc\.org
          | nyc\s+animal\s+care
          | animal\s+care\s+center
          | queens\s+location
          | \bacc\s+nyc\b
        )
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Conversational "Firstname and Troy," person address — not the city.
# Keep Cap Region place lists ("Albany and Troy, NY") via the NY/place rescue below.
_TROY_PERSON_NAME = re.compile(
    r"""
    (?:
        \band\s+troy,
      | \bjana\s+and\s+troy\b
      | \btroy\s+deeney\b
      | \btroy\s+johnson\b
      # Bylines / founder intros: "Founder, Troy Johnson".
      | founder[,\s]+troy\b
      # Vocative "Welcome to Mt Kisco, NY, Troy." — not City of Troy.
      | welcome\s+to\b[^.]{0,100},\s*troy\.
      | mt\.?\s*kisco[\s\S]{0,100}\btroy\b
      | \btroy\b[\s\S]{0,100}mt\.?\s*kisco
      # Film / mythic Troy (Achilles, Brad Pitt 2004) — not City of Troy.
      | \btroy\s+achilles\b
      | \bachilles\b[\s\S]{0,40}\btroy\b
      | \btroy\b[\s\S]{0,40}\bachilles\b
      | \bmyrmidons?\b
      | brad\s+pitt[\s\S]{0,80}\btroy\b
      | \btroy\b[\s\S]{0,80}brad\s+pitt
      | \btroy\s*\(\s*2004\s*\)
      # Classical / film "siege of Troy" unlocked by King of New York reviews.
      | siege\s+of\s+troy\b
      | \btroy\b[\s\S]{0,80}\b(?:greeks?|homeric|homer|iliad)\b
      | \b(?:greeks?|homeric|homer|iliad)\b[\s\S]{0,80}\btroy\b
      | venice\s+film\s+festival[\s\S]{0,200}\btroy\b
      | \btroy\b[\s\S]{0,200}venice\s+film\s+festival
      # Pro wrestling ring names (Face/Off "Castor Troy") — not City of Troy.
      | \bcastor\s+troy\b
      # Crime / court wires: victim or defendant "Troy Conner" — not City of Troy.
      | \btroy\s+conner\b
      | shot\s+troy\s+[a-z]+\b
      # Age-tagged crime wires: "Police said Troy Sowell, 36, fatally shot".
      | \btroy\s+[a-z]+,\s*\d{1,2},
      | (?:police\s+said|arrested)\s+troy\s+[a-z]+\b
      # Rochester-suburb Greece, N.Y. + person Troy unlocked via NY context.
      | greece,\s*n\.?y\.?[\s\S]{0,200}\btroy\s+[a-z]+\b
      | \btroy\s+[a-z]+\b[\s\S]{0,200}greece,\s*n\.?y
      # Immigration / sports person names unlocked by NYC / New York context.
      | \btroy\s+nader\b
      | \btroy\s+davis\b
      | \btroy\s+kingston\b
      | immigration\s+attorney\s+troy\b
      | attorney\s+troy\s+[a-z]+\b
      # NFL scouting cards: "linebacker Troy Reeder" + New York Jets — not City of Troy.
      | \btroy\s+reeder\b
      | \#troyreeder\b
      | linebacker\s+troy\s+[a-z]+\b
      | \btroy\s+[a-z]+\b[\s\S]{0,80}(?:
            linebacker|\#newyorkjets\b|new\s+york\s+jets\b
          )
      | (?:
            linebacker|\#newyorkjets\b|new\s+york\s+jets\b
          )[\s\S]{0,80}\btroy\s+[a-z]+\b
      # Ancient / archaeological Troy (Turkey / Çanakkale) — not City of Troy NY.
      | ancient\s+city\s+of\s+troy\b
      | archaeological[\s\S]{0,100}\btroy\b
      | \btroy\b[\s\S]{0,100}archaeological
      | \bschliemann\b
      | site\s+of\s+troy\b[\s\S]{0,160}(?:
            dig(?:ging|s)?|excavati|arte?facts?|architectural\s+remains
          )
      | (?:
            dig(?:ging|s)?|excavati|arte?facts?|architectural\s+remains
          )[\s\S]{0,160}site\s+of\s+troy\b
      | \btroy\b[\s\S]{0,140}(?:
            \bturkey\b|\bt[uü]rkiye\b|\bçanakkale\b|\bcanakkale\b|
            turkish\s+ministry|2[\s,]*800[- ]year
          )
      | (?:
            \bturkey\b|\bt[uü]rkiye\b|\bçanakkale\b|\bcanakkale\b|
            turkish\s+ministry
          )[\s\S]{0,140}\btroy\b
      | northwestern\s+turkey[\s\S]{0,80}\btroy\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Troy, Pennsylvania (Bradford County / NWS Binghamton) — not City of Troy NY.
_TROY_PA = re.compile(
    r"""
    (?:
        troy\s*,?\s*(?:pa|pennsylvania)\b
      | \bbradford\s+county\b
      | western\s+bradford
      # NWS wording varies: "over Troy" or "near Troy" after Springfield.
      | over\s+springfield,\s+or\s+(?:over|near)\s+troy\b
      | \btroy\b[\s\S]{0,120}\bbradford\b
      | \bbradford\b[\s\S]{0,120}\btroy\b
      | \btroy\b[\s\S]{0,100}\bnortheastern\s+pennsylvania\b
      | \bnortheastern\s+pennsylvania\b[\s\S]{0,100}\btroy\b
      # NWS Binghamton CWA covers Troy PA; Troy NY is Albany CWA.
      | nws\s+binghamton[\s\S]{0,360}\b(?:over|near)\s+troy\b
      | \b(?:over|near)\s+troy\b[\s\S]{0,360}nws\s+binghamton
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Ithaca / Tompkins "Troy Road" solar/planning wires — not City of Troy NY.
# Hashtag alternatives must not sit behind ``\b`` (``#`` is non-word).
_TROY_ROAD_ITHACA = re.compile(
    r"""
    (?:
        troy\s+road\b[\s\S]{0,400}(?:
            \b(?:ithaca|tompkins)\b|\#eastithaca(?:tompkinscounty)?\b
          )
      | (?:
            \b(?:ithaca|tompkins)\b|\#eastithaca(?:tompkinscounty)?\b
          )[\s\S]{0,400}troy\s+road\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Schaghticoke Road in Kent, CT — not the Town of Schaghticoke NY.
_SCHAGHTICOKE_CT = re.compile(
    r"""
    (?:
        schaghticoke\s+(?:rd\.?|road|ave(?:nue)?|st(?:reet)?)\b[\s\S]{0,120}\b(?:
            ct\b|connecticut|\#connecticut\b|kent
          )
      | \b(?:ct\b|connecticut|\#connecticut\b|kent)\b[\s\S]{0,120}schaghticoke\s+(?:
            rd\.?|road|ave(?:nue)?|st(?:reet)?
          )\b
      | schaghticoke[\s\S]{0,120}\#(?:connecticut|newengland)\b
      | \#(?:connecticut|newengland)\b[\s\S]{0,120}schaghticoke
      | schaghticoke[\s\S]{0,80}\bkent\b[\s\S]{0,40}\bct\b
      | \bkent\b[\s\S]{0,40}\bct\b[\s\S]{0,80}schaghticoke
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Waterford, Connecticut (New London ferry / Hartford Tpke) — not Waterford NY.
_WATERFORD_CT = re.compile(
    r"""
    (?:
        waterford\s*,?\s*(?:ct|connecticut)\b
      | waterford[\s\S]{0,160}\b(?:new\s+london|hartford\s+tpke|connecticut)\b
      | \b(?:new\s+london|hartford\s+tpke|connecticut)\b[\s\S]{0,160}waterford
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Hard negatives: other Albanys / homographs that should never match alone.
# State abbreviations require a comma/space boundary so we do not trip on
# English words like "Albany or …" / "Albany in …".
_HARD_NEGATIVE = re.compile(
    r"""
    (?:
        albany\s+park
      # "New Albany Bus Station" is Albany NY's proposed terminal, not New Albany IN/MS.
      # "(?<!\ba\s)" keeps "a new Albany research tool" (NY Creates EUV) out of the
      # Indiana / Mississippi place-name gate.
      | (?<!\ba\s)new\s+albany(?!\s+bus\s+(?:station|terminal|depot))
      | albany\s*,\s*(?:
            or|oregon|ca|california|ga|georgia|tx|texas|
            mn|minnesota|mo|missouri|ky|kentucky|in|indiana|oh|ohio|
            wy|wyoming|il|illinois|wi|wisconsin|vt|vermont
          )\b
      | albany\s+(?:
            oregon|california|georgia|texas|minnesota|missouri|
            kentucky|indiana|ohio|wyoming|illinois|wisconsin|vermont
          )\b
      | albany\s+road
      # Georgia HBCU — not University at Albany / SUNY Albany.
      | albany\s+state\s+university
      # California city / racetrack (not Delmar, NY).
      | \bdel\s+mar\b
      # Street name elsewhere (e.g. Rochester / Salem IL) — not the Town of Delmar.
      | delmar\s+(?:st(?:reet)?|ave(?:nue)?)\b
      # Brooklyn / NYC street — not the City of Troy.
      | troy\s+(?:ave(?:nue)?|st(?:reet)?)\b
      # Brooklyn / NYC street — not the City of Schenectady.
      | schenectady\s+(?:ave(?:nue)?|av|st(?:reet)?)\b
      # Brooklyn / NYC street (Crown Heights) — not City of Albany.
      | albany\s+(?:ave(?:nue)?|av)\b
      # Brooklyn subway (Saratoga Av on the 3) — not Saratoga Springs.
      | saratoga\s+av(?:e(?:nue)?)?\b
      # PubMed journal abbreviation — not Albany NY local news.
      | aging\s*\(\s*albany\s*ny\s*\)
      # National politician, not Troy NY.
      | \btroy\s+jackson\b
      # Hyphen form appears in Quebec politics ("National-Capital region").
      | national[\s\-]+capital\s+region
      | national[\s\-]+capital\s+district
      # Slash form appears in Brussels Times cards ("Brussels/Capital Region").
      | brussels[- /]capital\s+region
      # Polandinsight / Eurostat cards: "Warsaw Capital Region".
      | warsaw\s+capital\s+region
      | polish\s+capital\s+region
      | canadian\s+capital\s+region
      # New Brunswick tourism / concert cards: "Fredericton Capital Region".
      | fredericton\s+capital\s+region
      | (?:lima|peru(?:vian)?)\s+capital\s+region
      | capital\s+region\s+bureau\b
      # Putnam / Hudson Valley street — not City of Albany.
      | albany\s+post\s+road
      # Cape Town suburb / wine region / municipal alerts — not Helderberg Escarpment.
      # Prefer #capetown / #southafrica / Helderberg College; window covers text→hashtag.
      # ``Strand`` / Lwandle often precede Helderberg in City of Cape Town alerts.
      | helderberg\s+college\b
      | helderberg\s+industrial\b
      | helderberg[\s\S]{0,280}(?:
            cape\s+town|\#capetown\b|western\s+cape|south\s+africa|
            \#southafrica\b|\#africa\b|\bstrand\b|sweet\s+paws|pressportal\.co\.za|
            \blwandle\b|mastodon\.africa
          )
      | (?:
            cape\s+town|\#capetown\b|western\s+cape|south\s+africa|
            \#southafrica\b|\#africa\b|\bstrand\b|sweet\s+paws|pressportal\.co\.za|
            \blwandle\b|mastodon\.africa
          )[\s\S]{0,280}helderberg
      # Seattle / New York Times guild phrasing — not Albany Times Union.
      # Bare "New York Times" (bestselling author cards) is handled by stripping
      # the masthead from NY context, not a whole-post hard negative.
      | seattle\s+times(?:\s+union)?\b
      | seattle[\s\S]{0,100}times\s+union\b
      | times\s+union[\s\S]{0,100}seattle
      | new\s+york\s+times\s+union\b
      | times\s+union[\s\S]{0,100}new\s+york\s+times
      # SoCal / multi-track handicap hashtag stuffing — not Race Course NY.
      | (?:\#socal\b|\#losangeles\b|southern\s+california)[\s\S]{0,200}\#saratoga\b
      | \#saratoga\b[\s\S]{0,200}(?:\#socal\b|\#losangeles\b|southern\s+california)
      | (?:\#parxracing\b|\#thistledown\b|\#horseshoeindy\b|
         \#assiniboia(?:downs)?\b|\#mountaineerpark\b|
         \#woodbine\b|\#charlestownraces\b|\#remingtonpark\b)[\s\S]{0,200}\#saratoga\b
      | \#saratoga\b[\s\S]{0,200}(?:\#parxracing\b|\#thistledown\b|
         \#horseshoeindy\b|\#assiniboia(?:downs)?\b|\#mountaineerpark\b|
         \#woodbine\b|\#charlestownraces\b|\#remingtonpark\b)
      # Long Island SEO hashtag stuffing with #albany / #albanyny — not Cap Region.
      | (?:\#longisland(?:ny|newyork)?\b|\#longislandrealestate\b)[\s\S]{0,200}\#albany(?:ny|_ny)?\b
      | \#albany(?:ny|_ny)?\b[\s\S]{0,200}(?:\#longisland(?:ny|newyork)?\b|\#longislandrealestate\b)
      # Dual-market LI / Cap Region elder-law SEO ("Albany & Suffolk") — not Cap
      # Region place news. #AlbanyNY / attorney-in-Albany copy must not rescue.
      | albany\s*(?:&|and)\s*suffolk\b
      | suffolk\s*(?:&|and)\s*albany\b
      # Binghamton housing development — not Saratoga Race Course / Springs.
      | saratoga\s+terrace\b
      # Louisiana MPO — not NY Capital District Regional Planning Commission (CDRPC).
      | capital\s+region\s+planning\s+commission
      # Tallahassee FL MPO — not NY Capital Region / CDRPC.
      | capital\s+region\s+transportation\s+planning\s+agency
      | \bcrtpa\b
      # Berlin-Brandenburg / Germany "capital region" (Medienboard wires).
      | berlin[- /]brandenburg\s+capital\s+region
      | berlin[- ]brandenburg[\s\S]{0,80}capital\s+region\b
      | capital\s+region\b[\s\S]{0,80}berlin[- ]brandenburg
      # NJ street — not Town of Brunswick NY.
      | brunswick\s+pike\b
      # East Brunswick Township NJ (USPS dumps) — not Town of Brunswick NY.
      | east\s+brunswick\b
      | capital\s+region\s+of\s+(?:
            madrid|spain|belgium|brussels|paris|france|berlin|germany|
            tokyo|seoul|beijing|delhi|ottawa|canberra|rome|italy|
            amsterdam|vienna|warsaw|prague|lisbon|athens|dublin|
            canada|denmark|copenhagen|mississippi|louisiana|pennsylvania|
            california|sacramento|korea|south\s+korea|ukraine|kyiv|kiev|
            sudan|khartoum|virginia|richmond|colombia|bogot[aá]|
            iceland|reykjav[ií]k|bulgaria|sofia|japan|michigan|lansing|
            wales|cardiff|manila|philippines|metro\s+manila|
            venezuela|caracas|la\s+guaira|peru|lima
          )\b
      | ukrainian\s+capital\s+region
      | sudan(?:ese)?\s+capital\s+region
      | icelandic\s+capital\s+(?:region|district)
      | (?:bulgarian?|sofia)\s+capital\s+region
      | (?:japanese?|tokyo)\s+capital\s+region
      | michigan\s+capital\s+region
      | cardiff\s+capital\s+region
      | welsh\s+capital\s+region
      | irish\s+capital\s+region
      | dublin\s+capital\s+region
      | philippine\s+capital\s+region
      | (?:manila|metro\s+manila)\s+capital\s+region
      | venezuela(?:n)?\s+capital\s+region
      | (?:caracas|la\s+guaira)\s+capital\s+region
      | peru(?:vian)?\s+capital\s+region
      | lima\s+capital\s+region
      | capital\s+region\s+international\s+airport
      | liberty\s+city
      | \bgta\s*iv?\b
      | capital\s+district\s+fire\s+and\s+rescue
      | (?:the\s+)?egg\s+and\s+art\s+garden
      | art\s+garden\s+kc\b
      | (?:virginia|richmond)\s+capital\s+region
      | bogot[aá]\s+capital\s+district
      | capital\s+district\s*,?\s*colombia\b
      | capital\s+region\s+water\b
      | pennsylvania\s+capital\s+region
      | hauptstadtregion
      # Law firm — not Town of Latham NY HQ wires.
      | latham\s*(?:&|and)\s*watkins
      # Oregon 5A Mid-Willamette / South Albany & West Albany high schools.
      | mid[- ]?willamette
      | west\s+albany\s+high(?:\s+school)?
      | south\s+albany\s+high(?:\s+school)?
      # Oregon HS nicknames / dual-school cards omit "High School" and Oregon.
      | south\s+albany\s+redhawks\b
      | west\s+albany\s+bulldogs\b
      # Democrat-Herald cards separate "South Albany girl's basketball" from "RedHawks".
      | south\s+albany\b[\s\S]{0,220}redhawks\b
      | redhawks\b[\s\S]{0,220}south\s+albany\b
      | south\s+albany\b[\s\S]{0,160}(?:girl['\u2019]?s|girls'?)\s+basketball\b
      | (?:girl['\u2019]?s|girls'?)\s+basketball\b[\s\S]{0,160}south\s+albany\b
      | south\s+albany\b[\s\S]{0,160}west\s+albany\b
      | west\s+albany\b[\s\S]{0,160}south\s+albany\b
      | (?:south|west)\s+albany\b[\s\S]{0,200}(?:
            \boregon\b|\#oregon\b|\#or\b|corvallis|crescent\s+valley|
            \blebanon\b|silverton|mid[- ]?willamette|\.oregonlive\.
          )
      | (?:
            \boregon\b|\#oregon\b|\#or\b|corvallis|crescent\s+valley|
            \blebanon\b|silverton|mid[- ]?willamette|\.oregonlive\.
          )[\s\S]{0,200}(?:south|west)\s+albany\b
      # Greater Albany OR school district / civic cards (strong "greater albany").
      | greater\s+albany\s+public\s+school(?:s|\s+district)?\b
      | greater\s+albany\s+school\s+district\b
      | greater\s+albany\b[\s\S]{0,200}(?:
            \boregon\b|\#oregon\b|\#or\b|\(\s*or\s*\)|corvallis|crescent\s+valley|
            \blebanon\b|silverton|mid[- ]?willamette|\.oregonlive\.
          )
      | (?:
            \boregon\b|\#oregon\b|\#or\b|\(\s*or\s*\)|corvallis|crescent\s+valley|
            \blebanon\b|silverton|mid[- ]?willamette|\.oregonlive\.
          )[\s\S]{0,200}greater\s+albany\b
      | jc\s+latham
      | saratoga\s+springs\s*,\s*ut\b
      | saratoga\s+springs\s+ut\b
      | saratoga\s+springs\s+utah\b
      | disney(?:['\u2019]?s)?\s+saratoga\s+springs
      # California Surfliner / Via Rail alerts — not Cap Region Amtrak (Ethan Allen).
      | pacific\s+surfliner\b
      | \bvia_rail\b
      | \bvia\s+rail\b
      | watervliet\s*,?\s*(?:mi|michigan)\b
      | troy\s*,?\s*(?:mi|michigan)\b
      | detroit\s*/\s*troy\b
      | loudonville\s*,?\s*(?:oh|ohio)\b
      | reinvent\s*albany
      | rowonebrand
      # Radio-market lists often omit the comma ("Albany GA").
      | albany\s+ga\b
      | waterford\s+crystal
      | waterford\s+wedgwood
      | rensselaer\s*,?\s*(?:in|indiana)\b
      | helen\s+of\s+troy
      | colonie\s+de\s+vacances
      | colonie\s+num[eé]rique
      | une\s+colonie
      | m[eê]me\s+colonie
      # French "sa colonie tech" / néocolons (Praxis Uruguay) — not Town of Colonie.
      | sa\s+colonie
      | son\s+colonie
      | leur\s+colonie
      | colonie\s+tech\b
      | n[eé]ocolons?
      | university\s+of\s+galway
      | galway\s*,?\s*ireland\b
      | galway\s+united\b
      | galway\s+fc\b
      | league\s+of\s+ireland
      | van\s+helderbergh
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# "Colonie" as a NY town usually appears with these local cues.
_COLONIE_LOCAL = re.compile(
    r"""
    (?:
        town\s+of\s+colonie
      | colonie(?:\s*,)?\s*ny
      | colonie\s+(?:police|center|senior|school|high|library|fire)
      | colonie\s+senior\s+service
      | towers\s+of\s+colonie
      | south\s+colonie\b
      | north\s+colonie\b
      # Cap Region business copy ("Colonie-based credit union") often omits ", NY".
      # French "colonie" / lunar-colony wires do not use this hyphenated form.
      | \bcolonie[\s\-]+based\b
      # Cap Region Junior's / BMT Hospitality often omit ", NY".
      | junior['\u2019]?s[\s\S]{0,100}\bcolonie\b
      | \bcolonie\b[\s\S]{0,100}junior['\u2019]?s
      | bmt\s+hospitality[\s\S]{0,100}\bcolonie\b
      | \bcolonie\b[\s\S]{0,100}bmt\s+hospitality
      # Cook Park (Colonie) community events often omit ", NY".
      | cook\s+park[\s\S]{0,60}\bcolonie\b
      | \bcolonie\b[\s\S]{0,60}cook\s+park
      # Wolf Road retail strip (Colonie) restaurant / shop cards often omit ", NY".
      | wolf\s+road[\s\S]{0,80}\bcolonie\b
      | \bcolonie\b[\s\S]{0,80}wolf\s+road
      # Cap Region business wires ("Colonie company" / "Colonie CEO") omit ", NY".
      # French "colonie" copy does not use these English business forms.
      | \bcolonie\s+compan(?:y|ies)\b
      | \bcolonie\s+ceo\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Upcoming-event phrasing. Alone this never keeps a post; it only unlocks
# high-confidence local venues below (not bare Albany / ambiguous towns).
_EVENT_CUE = re.compile(
    r"""
    \b(?:
        tonight|tomorrow|this\s+weekend|this\s+saturday|this\s+sunday|
        next\s+(?:friday|saturday|sunday|week)|
        # Require "doors at/open" — bare "doors" matches doorway photography.
        doors(?:\s+at|\s+open)|tickets?|presale|save\s+the\s+date|join\s+us|
        # "Sold out night at Proctors" is a venue event without "tickets".
        sold\s+out|
        open\s+mic|festival|concert|orchestra|philharmonic|comedy\s+night|show\s+starts|
        \d{1,2}:\d{2}\s*(?:am|pm)|(?<!\d)\d{1,2}\s*(?:am|pm)\b|
        january|february|march|april|june|july|august|september|
        october|november|december
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Venues that strongly imply Capital Region locality even without a city name.
# Prefer distinctive names; keep SPAC / The Egg narrow to avoid acronym/food FPs.
_LOCAL_EVENT_VENUE = re.compile(
    r"""
    (?:
        # Schenectady's Proctors theatre — not the surname "Proctor".
        \bproctors\b
      | saratoga(?:\s+springs)?\s+performing\s+arts\s+center
      | \bat\s+spac\b
      | \bspac\s+(?:season|lawn|amphitheatre|amphitheater|presents|tickets?|pavilion)
      | \bspac\s*['\u2018\u2019]?\s*(?:\d{2}|\d{4})\b
      | \#?spac\s+opening\s+for\b
      | \b(?:my\s+)?(?:first\s+)?show\s+was\s+\#?spac\b
      | \bspac\b[\s\S]{0,100}\bjams?\b
      | \bjams?\b[\s\S]{0,100}\bspac\b
      | national\s+museum\s+of\s+racing
      | mvp\s+arena
      | music\s+haven
      | troy\s+savings\s+bank\s+music\s+hall
      | troy\s+music\s+hall
      | cohoes\s+music\s+hall
      | caff[eèé]?\s*lena
      # Negative lookahead: egg festival / egg farm are not Albany's The Egg.
      | \bat\s+the\s+egg\b(?!\s+(?:festival|farm)\b)
      | \bthe\s+egg\s+presents\b
      | albany\s+palace\s+(?:theatre|theater)
      | albany['\u2019]?s\s+palace\s+(?:theatre|theater)
      | palace\s+(?:theatre|theater)\s+(?:albany|in\s+albany)
      | curtain\s+call\s+(?:theatre|theater)\b
      | capital\s+repertory
      | \bcap\s+rep\b
      | albany\s+civic\s+(?:theater|theatre)
      | park\s+playhouse\b
      | empire\s+underground\b
      | \bempac\b
      | experimental\s+media\s+and\s+performing\s+arts\s+center\b
      | joseph\s+l\.?\s+bruno\s+stadium
      | \bbruno\s+stadium\b
      | tri-?city\s+valleycats\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _normalize(text: str) -> str:
    """Collapse whitespace and fold common Cap Region misspellings.

    ``capitol region/district`` is a frequent misspelling of the NY Capital
    Region; folding it here lets strong positives and off-region conflict
    gates share one spelling. Connecticut's ``capitol planning region`` is
    unchanged (``planning`` sits between the words). Hyphen/underscore
    ``capital-region`` URL paths (WNYT / local news slugs) fold the same way.
    """
    collapsed = re.sub(r'\s+', ' ', text or '').strip()
    collapsed = re.sub(
        r'\bcapitol\s+(region|district)\b',
        r'capital \1',
        collapsed,
        flags=re.IGNORECASE,
    )
    collapsed = re.sub(
        r'#capitol(region|district)',
        r'#capital\1',
        collapsed,
        flags=re.IGNORECASE,
    )
    collapsed = re.sub(
        r'\bcapital[-_](region|district)\b',
        r'capital \1',
        collapsed,
        flags=re.IGNORECASE,
    )
    return collapsed


# Link-card / quote bodies can be full articles; matching on the whole blob
# pulls buried tour-stop footnotes (e.g. "Albany, New York" in a Chicago review).
_EMBED_TEXT_MAX = 320


def _clip_embed_text(value: object, *, max_len: int = _EMBED_TEXT_MAX) -> str:
    text = str(value or '').strip()
    if len(text) <= max_len:
        return text
    return text[:max_len].rstrip()


def extract_alt_text(embed: object | None) -> str:
    """Pull alt text from common Bluesky embed shapes (dict or SDK-like).

    External descriptions and quoted record text are length-capped so deep
    article body does not dominate matching. Titles and image alts are kept
    in full when short, and clipped at the same cap when longer.
    """
    if not embed:
        return ''

    chunks: list[str] = []

    if isinstance(embed, dict):
        images = embed.get('images')
        if isinstance(images, list):
            for image in images:
                if not isinstance(image, dict):
                    continue
                alt = image.get('alt')
                if alt:
                    chunks.append(_clip_embed_text(alt))
        external = embed.get('external')
        if isinstance(external, dict):
            title = external.get('title')
            if title:
                chunks.append(_clip_embed_text(title))
            description = external.get('description')
            if description:
                chunks.append(_clip_embed_text(description))
        media = embed.get('media')
        if isinstance(media, dict):
            chunks.append(extract_alt_text(media))
        record = embed.get('record')
        if isinstance(record, dict):
            nested = record.get('record') or record.get('value') or {}
            if isinstance(nested, dict):
                text = nested.get('text')
                if text:
                    chunks.append(_clip_embed_text(text))
                chunks.append(extract_alt_text(nested.get('embed')))
        return ' '.join(chunk for chunk in chunks if chunk)

    # SDK model fallbacks
    images = getattr(embed, 'images', None)
    if isinstance(images, list):
        for image in images:
            alt = getattr(image, 'alt', None)
            if alt:
                chunks.append(_clip_embed_text(alt))
    external = getattr(embed, 'external', None)
    if external is not None:
        title = getattr(external, 'title', None)
        if title:
            chunks.append(_clip_embed_text(title))
        description = getattr(external, 'description', None)
        if description:
            chunks.append(_clip_embed_text(description))
    return ' '.join(chunk for chunk in chunks if chunk)


def combine_text(text: str = '', *, alt_text: str = '', langs: Iterable[str] | None = None) -> str:
    del langs  # language tags are applied in match_post, not folded into text
    return _normalize(f'{text} {alt_text}')


def _normalize_langs(langs: Iterable[str] | None) -> list[str]:
    if not langs:
        return []
    out: list[str] = []
    for lang in langs:
        token = str(lang or '').strip().lower().replace('_', '-')
        if token:
            out.append(token)
    return out


def _has_lang_prefix(langs: list[str], prefix: str) -> bool:
    return any(lang == prefix or lang.startswith(f'{prefix}-') for lang in langs)


_ALBANY_COUNTY_WY = re.compile(
    r"""
    (?:
        albany\s+county(?:\s*,)?\s*(?:wy|wyoming)\b
      | albany\s*,\s*(?:wy|wyoming)\b
      # Laramie public library branding — Cap Region uses Albany Public Library.
      | albany\s+county\s+library\b
      # Cowboy State Daily (and similar) often omit WY next to Albany County.
      | cowboystate(?:daily)?
      # NWS bots tag state as [WY] / #WYwx; Laramie Valley is WY-only context.
      | albany\s+county[\s\S]{0,240}(?:
            \bwyoming\b|\#wy\b|\#wywx\b|\[wy\]|\blaramie\b|cheyenne|nws\s+cheyenne
          | cowboystate(?:daily)?
        )
      | (?:
            \#wy\b|\#wywx\b|\bwyoming\b|\[wy\]|\blaramie\b|cheyenne|nws\s+cheyenne
          | cowboystate(?:daily)?
        )[\s\S]{0,240}albany\s+county
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _albany_county_wy_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Albany County cues point at Wyoming, not NY."""
    handle = (author_handle or '').strip().lower()
    wy_handle = bool(re.search(r'wyomingpublicmedia|\bwpm\b', handle))
    if not _ALBANY_COUNTY_WY.search(haystack) and not (
        wy_handle and re.search(r'albany\s+county', haystack, flags=re.IGNORECASE)
    ):
        return False
    # Explicit NY state context wins (comparison posts, etc.).
    if re.search(r'\b(?:ny|new\s+york)\b', haystack, flags=re.IGNORECASE):
        return False
    return True


def _ny_capital_region_context(haystack: str) -> bool:
    """True when haystack has explicit NY Cap Region anchors."""
    return (
        re.search(
            rf"""
            (?:
              # Mirror _NY_CONTEXT: reject digit-prefixed aircraft suffixes (271NY)
              # and Unicode letters (e.g. Hungarian tartomány …ny).
                (?-i:(?<!\w)(?:NY|ny)(?!\w))
              | \b(?:nys|new\s+york)\b
              | n\.y\.
              | hudson\s+valley
              | \#albanyny\b
              | albany\s*,?\s*(?:ny\b|n\.y\.|new\s+york)
              | schenectady
              | {_TROY_PLACE}
            )
            """,
            haystack,
            flags=re.IGNORECASE | re.VERBOSE,
        )
        is not None
    )


def _canadian_capital_region_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when 'capital region' refers to Ottawa/Canada/BC, not NY."""
    if _ny_capital_region_context(haystack):
        return False
    if _CANADIAN_CAPITAL_REGION.search(haystack):
        return True
    # Times Colonist / CFAX / Ottawa Citizen / Island rail / CTV Vancouver cards
    # often omit domain cues in the body.
    handle = (author_handle or '').strip().lower()
    if re.search(
        r'timescolonist|\bcfax|ottawacitizen|restoreislandrail|ctvnewsvancouver|'
        r'ctv\.?news.*vancouver|cheknews|victoria\.ca',
        handle,
    ) and re.search(r'capital\s+region\b', haystack, flags=re.IGNORECASE):
        return True
    return False


def _saratoga_springs_utah_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Saratoga Springs refers to Utah County UT, not NY."""
    if not re.search(r'saratoga\s+springs', haystack, flags=re.IGNORECASE):
        return False
    if _ny_capital_region_context(haystack):
        return False
    if re.search(
        r'saratoga\s+springs\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|\#saratogasprings\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if _SARATOGA_SPRINGS_UTAH.search(haystack):
        return True
    handle = (author_handle or '').strip().lower()
    if re.search(r'citizenptnewsut|\.ut\b|utah|ksl\.com|deseret', handle):
        return True
    return False


# Maryland Banner / MoCo community publishers. Jetstream supplies DIDs only, so
# handle-based gates never fire at ingest — keep these DIDs in sync with the
# handle patterns below (resolve via AppView getProfile when an account rotates).
_MD_DC_BANNER_DIDS = frozenset(
    {
        'did:plc:h2iawbdcehlhmqjrs7ekmnwu',  # bannermoco.bsky.social
        'did:plc:e6kjirxudk7cbmmgmlrvgg7o',  # bannerpgcounty.bsky.social
        'did:plc:6ehrv6uovbq25tbsxlok2djk',  # mymcmedia.bsky.social
    }
)


def _md_dc_capital_region_conflict(
    haystack: str,
    author_handle: str | None = None,
    author_did: str | None = None,
) -> bool:
    """True when 'capital region/district' refers to MD/DC metro, not NY."""
    if _ny_capital_region_context(haystack):
        return False
    if _MD_DC_CAPITAL_REGION.search(haystack):
        return True
    if not re.search(r'capital\s+(?:region|district)\b', haystack, flags=re.IGNORECASE):
        return False
    # Maryland Banner / MoCo community media often omit "Maryland" in the body.
    handle = (author_handle or '').strip().lower()
    if re.search(r'banner(?:moco|pgcounty)|marylandbanner|\bmymcmedia\b', handle):
        return True
    did = (author_did or '').strip()
    if did in _MD_DC_BANNER_DIDS:
        return True
    return False


def _png_capital_district_conflict(haystack: str) -> bool:
    """True when 'capital district' refers to Port Moresby / PNG, not NY."""
    if not _PNG_CAPITAL_DISTRICT.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _albany_bay_area_conflict(haystack: str) -> bool:
    """True when bare Albany/Saratoga are Bay Area CA cities, not NY."""
    if re.search(
        r'(?:albany|saratoga(?:\s+springs)?)\s*,?\s*(?:ny|n\.y\.|new\s+york)|'
        r'\#albanyny\b|\#saratogasprings\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return _BAY_AREA_ALBANY.search(haystack) is not None


def _stillwater_film_conflict(haystack: str) -> bool:
    """True when Stillwater refers to the Matt Damon film, not Stillwater NY."""
    if not re.search(r'\bstillwater\b', haystack, flags=re.IGNORECASE):
        return False
    if not _STILLWATER_FILM.search(haystack):
        return False
    if re.search(
        r'stillwater\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|town\s+of\s+stillwater',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _stillwater_road_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Stillwater is a North Country street / Lewis Co spotter, not Town NY."""
    if not re.search(r'\bstillwater\b', haystack, flags=re.IGNORECASE):
        return False
    handle = (author_handle or '').strip().lower()
    handle_hit = bool(re.search(r'(?<![a-z0-9])buf\.(?:nws|weather)', handle))
    if not (_STILLWATER_ROAD_NORTH.search(haystack) or handle_hit):
        return False
    if re.search(
        r'stillwater\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|town\s+of\s+stillwater|'
        r'saratoga\s+county|\#albanyny\b|nws\s+albany',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _stillwater_ok_conflict(haystack: str) -> bool:
    """True when Stillwater refers to Oklahoma / ACARS aviation, not Stillwater NY."""
    if not re.search(r'\bstillwater\b', haystack, flags=re.IGNORECASE):
        return False
    if not _STILLWATER_OK.search(haystack):
        return False
    if re.search(
        r'stillwater\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|town\s+of\s+stillwater|'
        r'saratoga\s+county|\#albanyny\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _stillwater_nj_conflict(haystack: str) -> bool:
    """True when Stillwater refers to Sussex County NJ township, not Stillwater NY."""
    if not re.search(r'\bstillwater\b', haystack, flags=re.IGNORECASE):
        return False
    if not _STILLWATER_NJ.search(haystack):
        return False
    if re.search(
        r'stillwater\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|town\s+of\s+stillwater|'
        r'saratoga\s+county|\#albanyny\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _stillwater_adirondack_conflict(haystack: str) -> bool:
    """Return whether Stillwater is Adirondack Webb / fire-tower country, not Saratoga County."""
    if not re.search(r'\bstillwater\b', haystack, flags=re.IGNORECASE):
        return False
    if not _STILLWATER_ADIRONDACK.search(haystack):
        return False
    # Cap Region Town of Stillwater / battlefield tourism still keeps.
    if re.search(
        r"""
        (?:
            town\s+of\s+stillwater\b
          | stillwater\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
          | saratoga\s+county\b
          | \bburgoyne\b
          | \#albanyny\b
          | nws\s+albany\b
          | capital\s+(?:region|district)\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _troy_michigan_conflict(haystack: str) -> bool:
    """True when Troy refers to the Detroit suburb, not Troy NY."""
    if not re.search(r'\btroy\b', haystack, flags=re.IGNORECASE):
        return False
    if not _TROY_MICHIGAN.search(haystack):
        return False
    if re.search(
        r'troy\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|city\s+of\s+troy|'
        r'troy\s+(?:music\s+hall|savings\s+bank)',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _troy_sc_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Troy refers to Troy SC (NWS GSP), not Troy NY."""
    if not re.search(r'\btroy\b', haystack, flags=re.IGNORECASE):
        return False
    handle = (author_handle or '').strip().lower()
    handle_hit = bool(re.search(r'(?<![a-z0-9])gsp\.(?:nws|weather)', handle))
    if not handle_hit and not _TROY_SC.search(haystack):
        return False
    if re.search(
        r'troy\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|city\s+of\s+troy|'
        r'troy\s+(?:music\s+hall|savings\s+bank)',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _indiana_albany_saratoga_conflict(haystack: str, distinct: set[str]) -> bool:
    """True when Albany+Saratoga are Indiana weather towns, not NY Cap Region."""
    if not ({'albany', 'saratoga', 'saratoga springs'} & distinct):
        return False
    if len({'albany', 'saratoga', 'saratoga springs'} & distinct) < 2 and 'albany' not in distinct:
        return False
    # Require Albany paired with a Saratoga token (multi-local Indiana towns).
    if 'albany' not in distinct or not ({'saratoga', 'saratoga springs'} & distinct):
        return False
    if not _IN_ALBANY_SARATOGA.search(haystack):
        return False
    if re.search(
        r'(?:albany|saratoga(?:\s+springs)?)\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|'
        r'\#albanyny\b|\#nywx\b|nws\s+albany',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _california_capital_region_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when 'capital region' refers to Sacramento / CA, not NY."""
    if _ny_capital_region_context(haystack):
        return False
    if _CA_CAPITAL_REGION.search(haystack):
        return True
    handle = (author_handle or '').strip().lower()
    if re.search(r'\bsacbee\b|citizenptnewsca\b', handle) and re.search(
        r'capital\s+region\b', haystack, flags=re.IGNORECASE
    ):
        return True
    return False


def _korea_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Seoul / Gyeonggi, not NY."""
    if not _KR_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _ukraine_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Kyiv / Ukraine, not NY."""
    if not _UA_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _russia_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Moscow / Russia, not NY."""
    if not _RU_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _sudan_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Khartoum / Sudan, not NY."""
    if not _SD_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _virginia_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Richmond / Virginia, not NY."""
    if not _VA_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _virginia_capital_district_conflict(haystack: str) -> bool:
    """True when 'capital district' refers to VHSL Richmond-area athletics, not NY."""
    if not _VA_CAPITAL_DISTRICT.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _germany_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Berlin-Brandenburg / Germany, not NY."""
    if not _DE_CAPITAL_REGION.search(haystack):
        return False
    if _ny_capital_region_context(haystack):
        return False
    # Local Oktoberfest destination lists cite Munich/Germany origin then the NY
    # Capital Region — do not treat that origin story as Berlin-Brandenburg.
    if re.search(r'\boktoberfest\b', haystack, flags=re.IGNORECASE):
        return False
    return True


def _colombia_capital_district_conflict(haystack: str) -> bool:
    """True when 'capital district' refers to Bogotá / Colombia, not NY."""
    if not _CO_CAPITAL_DISTRICT.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _iceland_capital_region_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when 'capital region/district' refers to Reykjavik / Iceland, not NY."""
    if _ny_capital_region_context(haystack):
        return False
    if _IS_CAPITAL_REGION.search(haystack):
        return True
    # Bytes Europe mirrors often omit Iceland tokens from short Capital Region
    # Police cards (kennitala / Ísland.is only appear in the full article).
    handle = (author_handle or '').strip().lower()
    if re.search(r'\bbyteseu\b', handle) and re.search(
        r'capital\s+(?:region|district)\b', haystack, flags=re.IGNORECASE
    ):
        return True
    return False


def _france_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Paris / France, not NY."""
    if not _FR_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _belgium_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Brussels / Belgium, not NY."""
    if not _BE_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _poland_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Warsaw / Poland, not NY."""
    if not _PL_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _india_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Delhi / India, not NY."""
    if not _IN_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _uk_wales_capital_region_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when 'capital region' refers to Cardiff / Wales, not NY."""
    if _ny_capital_region_context(haystack):
        return False
    if _UK_WALES_CAPITAL_REGION.search(haystack):
        return True
    handle = (author_handle or '').strip().lower()
    # Nation.Cymru and similar Welsh outlets often put "Capital Region" only in
    # the card title while the body says Wales / UK National Wealth Fund.
    if re.search(r'(?:^|\.)cymru$|\bcymru\b|nation\.cymru|cardiff', handle):
        return bool(re.search(r'capital\s+region\b', haystack, flags=re.IGNORECASE))
    return False


def _ireland_capital_region_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when 'capital region' refers to Dublin / Ireland, not NY."""
    if _ny_capital_region_context(haystack):
        return False
    if _IRELAND_CAPITAL_REGION.search(haystack):
        return True
    handle = (author_handle or '').strip().lower()
    if re.search(r'\bdublin\b|\bireland\b|\bmetrolink\b', handle):
        return bool(re.search(r'capital\s+region\b', haystack, flags=re.IGNORECASE))
    return False


def _philippines_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Metro Manila / Philippines, not NY."""
    if not _PH_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _florida_crtpa_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Tallahassee CRTPA / FL, not NY."""
    if not _FL_CRTPA_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _venezuela_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Caracas / Venezuela, not NY."""
    if not _VE_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _peru_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Lima / Peru, not NY."""
    if not _PE_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _newtonville_ma_conflict(haystack: str) -> bool:
    """True when Newtonville refers to Boston Newton / MBTA / NJ, not Colonie NY."""
    if not re.search(
        r'\bnewtonville\b|newtonvillebooks(?:\.bsky\.social)?\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if not _NEWTONVILLE_MA.search(haystack):
        return False
    if re.search(
        r'newtonville\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|\#albanyny\b|colonie',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return not _ny_capital_region_context(haystack)


def _wamc_western_mass_conflict(haystack: str) -> bool:
    """True when WAMC is covering Westfield MA / UMass Amherst, not Cap Region."""
    if not re.search(r'\bwamc\b', haystack, flags=re.IGNORECASE):
        return False
    if not _WAMC_WESTERN_MASS.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _wamc_bard_college_conflict(haystack: str) -> bool:
    """True when WAMC is covering Bard College / Mid-Hudson, not Cap Region."""
    if not re.search(r'\bwamc\b', haystack, flags=re.IGNORECASE):
        return False
    if not _WAMC_BARD_HUDSON.search(haystack):
        return False
    # Do not treat bare "Hudson Valley" as Cap Region rescue — Bard is HV.
    if re.search(
        r"""
        (?:
            \#albanyny\b
          | albany\s*,?\s*(?:ny\b|n\.y\.|new\s+york)
          | \bualbany\b
          | university\s+at\s+albany\b
          | \bschenectady\b
          | (?<!\d\s)(?<![\w.])troy(?![\w@.-])\s*,?\s*(?:ny\b|n\.y\.|new\s+york)
          | capital\s+(?:region|district)\b
          | \bmvp\s+arena\b
          | empire\s+state\s+plaza\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


_WAMC_STATEWIDE_WILDLIFE = re.compile(
    r"""
    (?:
        wildlife\s+action\s+plan\b
      | nys\s+wildlife\b
      | new\s+york\s+state\s+wildlife\b
      | new\s+york\s+wildlife\s+conservation\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# WAMC North Country / NY-21 desk covers Stefanik's district; bare ``wamc`` must
# not keep those wires without Cap Region anchors. NY-20 (Albany area) is local.
_WAMC_NORTH_COUNTRY = re.compile(
    r"""
    (?:
        \#ny21\b
      | \bny[\s\-]?21\b
      | north\s+country\b
      | \badirondack(?:s)?\b[\s\S]{0,80}(?:
            \bcandidate\b|\brally\b|\bdeepfake\b|\belection\b|\brace\b
          )
      | (?:
            \bcandidate\b|\brally\b|\bdeepfake\b|\belection\b|\brace\b
          )[\s\S]{0,80}\badirondack(?:s)?\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

_WAMC_CAP_REGION_RESCUE = re.compile(
    r"""
    (?:
        \#albanyny\b
      | albany\s*,?\s*(?:ny\b|n\.y\.|new\s+york)
      | \bualbany\b
      | university\s+at\s+albany\b
      | \bschenectady\b
      | (?<!\d\s)(?<![\w.])troy(?![\w@.-])\s*,?\s*(?:ny\b|n\.y\.|new\s+york)
      | capital\s+(?:region|district)\b
      | \bmvp\s+arena\b
      | empire\s+state\s+plaza\b
      | albany\s+pine\s+bush\b
      | pine\s+bush\s+preserve\b
      | \bglens\s+falls\b
      | \#glensfalls\b
      | \#ny20\b
      | \bny[\s\-]?20\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _wamc_statewide_wildlife_conflict(haystack: str) -> bool:
    """True when WAMC is covering statewide DEC wildlife policy, not Cap Region.

    Bare ``wamc`` is a strong positive for Cap Region NPR, but statewide Wildlife
    Action Plan / NYS wildlife wires have no Capital Region place news. Cap Region
    anchors (not bare ``new york`` / ``nys``) still rescue.
    """
    if not re.search(r'\bwamc\b', haystack, flags=re.IGNORECASE):
        return False
    if not _WAMC_STATEWIDE_WILDLIFE.search(haystack):
        return False
    if _WAMC_CAP_REGION_RESCUE.search(haystack):
        return False
    return True


def _wamc_north_country_conflict(haystack: str) -> bool:
    """True when WAMC is covering NY-21 / North Country, not Cap Region.

    Bare ``wamc`` is a strong positive for Cap Region NPR, but NY-21 / North
    Country candidate wires are outside the feed geography. Cap Region anchors
    (including NY-20) still rescue.
    """
    if not re.search(r'\bwamc\b', haystack, flags=re.IGNORECASE):
        return False
    if not _WAMC_NORTH_COUNTRY.search(haystack):
        return False
    if _WAMC_CAP_REGION_RESCUE.search(haystack):
        return False
    return True


_SUNY_ROSTER_PEER = re.compile(
    r"""
    (?:
        \bfredonia\b
      | \bbrockport\b
      | university\s+at\s+buffalo\b
      | \bubuffalo\b
      | \bcobleskill\b
      | \boneonta\b
      | \boswego\b
      | \bplattsburgh\b
      | \bgeneseo\b
      | new\s+paltz\b
      | stony\s+brook\b
      | \bbinghampton\b
      | \bcortland\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _albany_suny_roster_conflict(haystack: str) -> bool:
    """True when Albany is one SUNY campus in a statewide roster, not Cap Region news.

    Union / advocacy copy lists Albany beside Fredonia, Buffalo, Brockport, and
    similar campuses under an across-New-York framing. University at Albany /
    Cap Region civic anchors still rescue.
    """
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not _SUNY_ROSTER_PEER.search(haystack):
        return False
    if not re.search(
        r"""
        (?:
            across\s+new\s+york
          | new\s+york\s+state\s*\(
          | from\s+across\s+new\s+york
          | statewide
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_LOCAL_RESCUE.search(haystack) or _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return False
    return True


def _queensbury_ny_rescue(haystack: str) -> bool:
    """True when Queensbury copy still carries Cap Region / Warren County cues."""
    return bool(
        re.search(
            r"""
            (?:
                queensbury\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
              | \#queensbury(?:ny|_ny)\b
              | \#warrencountyny\b
              | aviation\s+mall\b
              | \bglens\s+falls\b
              | \#glensfalls\b
              | warren\s+county\b
            )
            """,
            haystack,
            flags=re.IGNORECASE | re.VERBOSE,
        )
    )


def _queensbury_rules_conflict(haystack: str) -> bool:
    """True when Queensbury refers to boxing Queensbury/Queensberry rules."""
    if not re.search(r'\bqueensbury\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r'queensbury\s+rules\b|marquess\s+of\s+queensberr',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if _queensbury_ny_rescue(haystack):
        return False
    return True


def _queensbury_uk_conflict(haystack: str) -> bool:
    """True when Queensbury refers to the West Yorkshire town, not Warren County NY."""
    if not re.search(r'\bqueensbury\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r'west\s+yorkshire|queensbury\s+tunnel|\bhalifax\b|\byorkshire\b|'
        r'black\s+dyke\s+band\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if _queensbury_ny_rescue(haystack):
        return False
    return True


def _ct_capital_district_conflict(haystack: str) -> bool:
    """True when 'capital district' refers to CT bank territory, not NY."""
    if not _CT_CAPITAL_DISTRICT.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _ct_capital_region_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when 'capital region' refers to CT CRCOG / Capitol Planning Region."""
    if _ny_capital_region_context(haystack):
        return False
    if _CT_CAPITAL_REGION.search(haystack):
        return True
    handle = (author_handle or '').strip().lower()
    if re.search(r'citizenptnewsct\b', handle) and re.search(
        r'capital\s+region\b', haystack, flags=re.IGNORECASE
    ):
        return True
    return False


def _green_island_other_conflict(haystack: str) -> bool:
    """True when Green Island refers to LI sangha / Adelphi, not the village."""
    if not re.search(r'green\s+island', haystack, flags=re.IGNORECASE):
        return False
    if not _GREEN_ISLAND_OTHER.search(haystack):
        return False
    if re.search(
        r'green\s+island\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|village\s+of\s+green\s+island',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _brunswick_schools_other_conflict(haystack: str) -> bool:
    """True when Brunswick Schools refers to OH + NYC events, not Brunswick NY."""
    if not re.search(r'\bbrunswick\b', haystack, flags=re.IGNORECASE):
        return False
    if not _BRUNSWICK_SCHOOLS_OTHER.search(haystack):
        return False
    if re.search(
        r'brunswick\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|town\s+of\s+brunswick',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _egg_kansas_city_conflict(haystack: str) -> bool:
    """True when 'The Egg' refers to an off-region venue/festival, not Albany."""
    if not re.search(
        r'\bthe\s+egg\b|\begg\s+and\s+art\s+garden\b|\begg\s+festival\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if re.search(
        r'(?:the\s+egg|egg)\s*,?\s*(?:albany|ny|n\.y\.)|'
        r'\balbany\b[\s\S]{0,80}\bthe\s+egg\b|'
        r'\bthe\s+egg\b[\s\S]{0,80}\balbany\b|'
        r'\#albanyny\b|empire\s+state\s+plaza',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return _EGG_KANSAS_CITY.search(haystack) is not None


def _saratoga_stakes_away_conflict(haystack: str) -> bool:
    """True when Saratoga stakes titles are prior-form copy at Keeneland."""
    if not _SARATOGA_STAKES_AWAY.search(haystack):
        return False
    if not _KEENELAND_AWAY.search(haystack):
        return False
    # Cap Region race-day / press cues keep (including The Saratoga Special).
    if re.search(
        r'\bat\s+saratoga\b|'
        r'saratoga\s+(?:springs|race\s+course|meet)\b|'
        r'(?:the\s+|grade\s+[12]\s+)?saratoga\s+special\b|'
        r'\#saratogaracing\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _finland_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Helsinki / Finland, not NY."""
    if not _FI_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _denmark_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Copenhagen / Denmark, not NY."""
    if not _DK_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _alberta_capital_region_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when 'capital region' refers to Alberta / Edmonton metro, not NY."""
    if _ny_capital_region_context(haystack):
        return False
    if _AB_CAPITAL_REGION.search(haystack):
        return True
    # Handles like barbh-ab.bsky.social often omit "Alberta" in the body.
    handle = (author_handle or '').strip().lower()
    if re.search(r'(?:^|[.-])ab(?:[.-]|$)', handle) and re.search(
        r'capital\s+region\b', haystack, flags=re.IGNORECASE
    ):
        return True
    # CTV Edmonton / edmonton.* handles omit Alberta on short capital-region cards.
    if re.search(r'edmonton|ctvnewsedmonton', handle) and re.search(
        r'capital\s+region\b', haystack, flags=re.IGNORECASE
    ):
        return True
    return False


def _bulgaria_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Sofia / Bulgaria, not NY."""
    if not _BG_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _japan_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Tokyo metro / Japan, not NY."""
    if not _JP_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _michigan_capital_region_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when 'capital region' refers to Lansing MI airport metro, not NY."""
    if _ny_capital_region_context(haystack):
        return False
    if _MI_CAPITAL_REGION.search(haystack):
        return True
    handle = (author_handle or '').strip().lower()
    # NWS Grand Rapids bots (grr.nws-bot.us) often omit Lansing in short text.
    if re.search(r'(?<![a-z0-9])grr(?:\.|nws|-)', handle) and re.search(
        r'capital\s+region\b', haystack, flags=re.IGNORECASE
    ):
        return True
    return False


def _australia_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Canberra / ACT, not NY."""
    if not _AU_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _georgia_atlanta_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region' refers to Atlanta / Georgia, not NY."""
    if not _GA_ATLANTA_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _japan_capital_district_conflict(haystack: str) -> bool:
    """True when 'capital district' is Japanese poetry/translation, not NY."""
    if not re.search(r'capital\s+district\b', haystack, flags=re.IGNORECASE):
        return False
    if not _JP_CAPITAL_DISTRICT.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _burnt_hills_descriptive_conflict(haystack: str) -> bool:
    """True when 'burnt hills' describes drought/wildfire terrain, not the town."""
    if not re.search(r'burnt\s+hills', haystack, flags=re.IGNORECASE):
        return False
    if not _BURNT_HILLS_DESCRIPTIVE.search(haystack):
        return False
    if re.search(
        r'burnt\s+hills\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|'
        r'town\s+of\s+burnt\s+hills|burnt\s+hills-ballston',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return not _ny_capital_region_context(haystack)


def _burnt_hills_multi_school_roster_conflict(haystack: str) -> bool:
    """True when Burnt Hills is only one school on a statewide sports gallery list.

    SBLive-style photo galleries list Cap Region Burnt Hills-Ballston Lake beside
    Brockport, Canandaigua, Cicero-North Syracuse, Fairport, and other Western /
    Central NY schools under ``featuring schools:``. That is a statewide roster
    dump, not Cap Region place news. Local host / win copy without the multi-school
    roster still keeps.
    """
    if not re.search(r'burnt\s+hills', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'featuring\s+schools\s*:', haystack, flags=re.IGNORECASE):
        return False
    remote_metros = (
        r'\bbrockport\b',
        r'\bcanandaigua\b',
        r'\bchautauqua\b',
        r'\bcicero\b',
        r'\bfairport\b',
        r'\bfalconer\b',
        r'\bdansville\b',
        r'east\s+rochester\b',
        r'\balexander\b',
        r'\bgroton\b',
        r'\bwebster\b',
        r'\bpittsford\b',
        r'\birondequoit\b',
        r'\bgreece\b',
        r'\bhilton\b',
        r'\bspencerport\b',
        r'\bauburn\b',
        r'\bithaca\b',
        r'\belmira\b',
        r'\bjamestown\b',
        r'\bbuffalo\b',
        r'\bsyracuse\b',
        r'\brochester\b',
    )
    remote_hits = sum(
        1 for pattern in remote_metros if re.search(pattern, haystack, flags=re.IGNORECASE)
    )
    if remote_hits < 3:
        return False
    if re.search(
        r"""
        (?:
            capital\s+(?:region|district)\b
          | \#albanyny\b
          | burnt\s+hills[\s\S]{0,80}\b(?:hosts?|hosting|welcomes?)\b
          | \b(?:hosts?|hosting|welcomes?)\b[\s\S]{0,80}burnt\s+hills
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _usps_multi_state_conflict(haystack: str) -> bool:
    """True when a Cap Region place NY ZIP appears in a multi-state USPS dump."""
    if not re.search(_CAP_REGION_USPS_PLACE, haystack, flags=re.IGNORECASE):
        return False
    return _USPS_MULTI_STATE.search(haystack) is not None


def _burnt_hills_multi_state_conflict(haystack: str) -> bool:
    """Backward-compatible alias for Burnt Hills USPS multi-state dumps."""
    if not re.search(r'burnt\s+hills', haystack, flags=re.IGNORECASE):
        return False
    return _usps_multi_state_conflict(haystack)


def _rensselaer_roblox_conflict(haystack: str) -> bool:
    """True when Rensselaer County refers to a Roblox map, not NY locality."""
    if not re.search(r'rensselaer\s+county', haystack, flags=re.IGNORECASE):
        return False
    if not _RENSSELAER_ROBLOX.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _disney_saratoga_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Saratoga Springs refers to Disney World, not NY."""
    if not re.search(r'\bsaratoga\b', haystack, flags=re.IGNORECASE):
        return False
    if _ny_capital_region_context(haystack):
        return False
    if _DISNEY_SARATOGA.search(haystack):
        return True
    handle = (author_handle or '').strip().lower()
    return bool(re.search(r'wdwmagic|\bdisney', handle))


def _louisiana_capital_region_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when 'capital region' refers to Baton Rouge / LA, not NY."""
    if _ny_capital_region_context(haystack):
        return False
    if _LA_CAPITAL_REGION.search(haystack):
        return True
    # WBRZ / Indivisible BR mirrors often omit "Baton Rouge" in short copy.
    handle = (author_handle or '').strip().lower()
    if re.search(r'(?<![a-z0-9])(?:wbrz|batonrouge|indivisiblebr)', handle) and re.search(
        r'capital\s+region\b', haystack, flags=re.IGNORECASE
    ):
        return True
    return False


def _pennsylvania_capital_region_conflict(haystack: str) -> bool:
    """True when 'capital region/district' refers to Harrisburg / PA, not NY."""
    if not _PA_CAPITAL_REGION.search(haystack):
        return False
    return not _ny_capital_region_context(haystack)


def _malta_europe_conflict(haystack: str) -> bool:
    """True when Malta/Rotterdam refer to the EU island / AIS shipping, not NY.

    Do not use bare Troy / New York as NY anchors here: film titles ("Troy") and
    firm bylines ("ODA New York") collide with Cap Region tokens while describing
    Gozo shoots or Rotterdam architecture.
    """
    if not re.search(r'\bmalta\b|\brotterdam\b', haystack, flags=re.IGNORECASE):
        return False
    if not _MALTA_EUROPE.search(haystack):
        return False
    if re.search(
        r'(?:malta|rotterdam)\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|'
        r'town\s+of\s+(?:malta|rotterdam)',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _wi_troy_waterford_conflict(haystack: str, distinct: set[str]) -> bool:
    """True when Troy+Waterford (etc.) are Wisconsin East Troy weather, not NY."""
    if not ({'troy', 'waterford'} & distinct):
        return False
    if not _WI_TROY_WATERFORD.search(haystack):
        return False
    if _NY_CONTEXT.search(haystack) or _STRONG_POSITIVE.search(haystack):
        return False
    return True


def _galway_ireland_conflict(haystack: str) -> bool:
    """True when Galway refers to Ireland, not the Town of Galway NY."""
    if not re.search(r'\bgalway\b', haystack, flags=re.IGNORECASE):
        return False
    if not _GALWAY_IRELAND.search(haystack):
        return False
    if re.search(
        r'galway\s*,?\s*(?:ny|n\.y\.)\b|town\s+of\s+galway',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _scotia_montreal_conflict(haystack: str) -> bool:
    """True when Scotia refers to Montreal banking / Stena ships, not NY."""
    if not re.search(r'\bscotia\b', haystack, flags=re.IGNORECASE):
        return False
    if not _SCOTIA_MONTREAL.search(haystack):
        return False
    if re.search(
        r'scotia\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|town\s+of\s+scotia|'
        r'village\s+of\s+scotia|scotia[-\s]?glenville',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _watervliet_mi_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Watervliet refers to Michigan, not the city in NY."""
    if not re.search(r'\bwatervliet\b', haystack, flags=re.IGNORECASE):
        return False
    handle = (author_handle or '').strip().lower()
    # Michigan DOT traffic-cam bots often omit MI / I-94 from short captions.
    handle_hit = bool(re.search(r'mitrafficcams|michigan\.gov|mdot', handle))
    if not (_WATERVLIET_MI.search(haystack) or handle_hit):
        return False
    if re.search(
        r'watervliet\s*,?\s*(?:ny|n\.y\.|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _mechanicville_rva_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Mechanicville refers to Richmond VA's turnpike, not the NY city."""
    if not re.search(r'\bmechanicville\b', haystack, flags=re.IGNORECASE):
        return False
    handle = (author_handle or '').strip().lower()
    # Richmond scanner bots often stamp #rva / RPD without spelling Richmond.
    handle_hit = bool(re.search(r'\brva[-_]|richmond|rpd[-_]', handle))
    if not (_MECHANICVILLE_RVA.search(haystack) or handle_hit):
        return False
    if re.search(
        r'mechanicville\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|\#mechanicvilleny\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if _ny_capital_region_context(haystack):
        return False
    return True


def _loudonville_oh_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Loudonville refers to Ohio, not the hamlet near Albany."""
    if not re.search(r'\bloudonville\b', haystack, flags=re.IGNORECASE):
        return False
    handle = (author_handle or '').strip().lower()
    # Waynedale HS accounts often omit Ohio / Waynedale from the body.
    handle_hit = bool(re.search(r'waynedale', handle))
    if not (_LOUDONVILLE_OH.search(haystack) or handle_hit):
        return False
    if re.search(
        r'loudonville\s*,?\s*(?:ny|n\.y\.|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return not _ny_capital_region_context(haystack)


# Photo-credit "/Times Union/Getty" (and AP/Reuters) — not Albany Times Union reporting.
_TIMES_UNION_PHOTO_CREDIT = re.compile(
    r"""
    (?:
        times\s+union\s*/\s*(?:getty|ap\b|reuters)
      | /\s*times\s+union\s*/\s*(?:getty|ap\b|reuters)
      | \(\s*[^)]{0,80}times\s+union\s*/\s*(?:getty|ap\b|reuters)[^)]{0,40}\)
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

_TIMES_UNION_TOKEN = re.compile(
    r'(?<!york\s)(?<!seattle\s)(?<![\w-])times\s+union\b',
    re.IGNORECASE,
)


def _times_union_photo_credit_conflict(haystack: str) -> bool:
    """True when Times Union appears only as a wire photo credit."""
    if not _TIMES_UNION_PHOTO_CREDIT.search(haystack):
        return False
    scrubbed = _TIMES_UNION_PHOTO_CREDIT.sub(' ', haystack)
    # Real Times Union reporting keeps a masthead / byline mention after scrubbing.
    if _TIMES_UNION_TOKEN.search(scrubbed):
        return False
    return True


# Mid-Hudson / HV counties and cities — not Cap Region place news.
# Prefer county forms; bare Kingston collides with Ontario / UK.
_MID_HUDSON_PLACE = re.compile(
    r"""
    (?:
        dutchess\s+county\b
      | ulster\s+county\b
      | orange\s+county\b
      | putnam\s+county\b
      | mid-?\s*hudson\b
      | \bpoughkeepsie\b
      | \bnewburgh\b
      | \bbeacon\b
      | hudson\s+valley\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Cap Region anchors that justify a Times Union citation beyond the masthead.
# Do not treat bare "New York" / "Hudson Valley" as rescue (statewide / Mid-Hudson).
_TIMES_UNION_CAP_REGION_RESCUE = re.compile(
    r"""
    (?:
        capital\s+(?:region|district)\b
      | \#capital(?:region|district)(?:ny|_ny)?\b
      | \#albanyny\b
      | albany\s*,?\s*(?:ny|n\.y\.)\b
      | albany\s+common\s+council\b
      | albany\s+mayor\b
      | albany\s+county\b
      | empire\s+state\s+plaza
      | \blark\s+street\b
      | \btroy\b
      | \bschenectady\b
      | \bsaratoga\b
      | \bglens\s+falls\b
      | \#glensfalls\b
      | \bcolonie\b
      | \bqueensbury\b
      | \#queensbury(?:ny|_ny)\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _times_union_mid_hudson_conflict(haystack: str) -> bool:
    """True when Times Union is only citing Mid-Hudson news, not Cap Region.

    Third-party cards often append a bare ``Times Union`` source line under a
    Dutchess / Ulster / Hudson Valley body. Cap Region place / civic anchors
    still rescue (including capital-region phrasing with a Times Union alt).
    """
    if not _TIMES_UNION_TOKEN.search(haystack):
        return False
    if not _MID_HUDSON_PLACE.search(haystack):
        return False
    scrubbed = _TIMES_UNION_TOKEN.sub(' ', haystack)
    if _TIMES_UNION_CAP_REGION_RESCUE.search(scrubbed):
        return False
    if _ALBANY_LOCAL_RESCUE.search(scrubbed) or _ALBANY_WIRE_LOCAL_RESCUE.search(scrubbed):
        return False
    return True


# Aggregator ``Source: Times Union`` lines (NewsBreak / similar) under statewide
# or non-local bodies. Cap Region place / civic anchors still rescue.
_TIMES_UNION_SOURCE = re.compile(
    r'source:\s*times\s+union\b[^\n]*',
    re.IGNORECASE,
)


def _times_union_aggregator_source_conflict(haystack: str) -> bool:
    """True when Times Union is only a Source: line without Cap Region body.

    NewsBreak-style cards append ``Source: Times Union`` under statewide NY
    electricity / policy copy with no Cap Region place news. Cap Region
    anchors and other strong positives after scrubbing still rescue. Bare
    Times Union masthead mentions without a Source: prefix are unchanged.
    """
    if not _TIMES_UNION_SOURCE.search(haystack):
        return False
    scrubbed = _TIMES_UNION_SOURCE.sub(' ', haystack)
    scrubbed = _TIMES_UNION_TOKEN.sub(' ', scrubbed)
    if _TIMES_UNION_CAP_REGION_RESCUE.search(scrubbed):
        return False
    if _ALBANY_LOCAL_RESCUE.search(scrubbed) or _ALBANY_WIRE_LOCAL_RESCUE.search(scrubbed):
        return False
    if _STRONG_POSITIVE.search(scrubbed):
        return False
    if _COLONIE_LOCAL.search(scrubbed):
        return False
    return True


# North Country / NY-21 desk copy that only names Times Union as the reporter
# being insulted — not Cap Region place news.
_TIMES_UNION_NORTH_COUNTRY = re.compile(
    r"""
    (?:
        north\s+country\b
      | \#ny21\b
      | \bny[\s\-]?21\b
      | \bconstantino\b
      | \bwwny\b
      | \bwcax\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _times_union_north_country_conflict(haystack: str) -> bool:
    """True when Times Union is only cited on North Country / NY-21 copy.

    Constantino / WCAX / WWNY cards keep via bare ``Times Union`` (or
    ``Albany Times Union``) when the body is North Country politics with no
    Cap Region place news. Scrub the masthead; Cap Region anchors still rescue.
    """
    if not _TIMES_UNION_TOKEN.search(haystack):
        return False
    if not _TIMES_UNION_NORTH_COUNTRY.search(haystack):
        return False
    scrubbed = _TIMES_UNION_TOKEN.sub(' ', haystack)
    if _TIMES_UNION_CAP_REGION_RESCUE.search(scrubbed):
        return False
    if _ALBANY_LOCAL_RESCUE.search(scrubbed) or _ALBANY_WIRE_LOCAL_RESCUE.search(scrubbed):
        return False
    return True


# Aggregator ``Albany's ABC affiliate reports:`` under Rochester / Monroe /
# Lake Ontario copy — not Cap Region place news.
_ALBANY_ABC_AFFILIATE = re.compile(
    r"albany['\u2019]?s?\s+abc\s+affiliate\b",
    re.IGNORECASE,
)

_ALBANY_ABC_REMOTE = re.compile(
    r"""
    (?:
        monroe\s+county\b
      | \brochester\b
      | lake\s+ontario\b
      | lake\s+america\b
      | western\s+new\s+york\b
      | \bwny\b
      | \bbuffalo\b
      | \bsyracuse\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _albany_abc_affiliate_remote_conflict(haystack: str) -> bool:
    """True when Albany is only an ABC-affiliate attribution on remote NY news.

    Cards say ``Albany's ABC affiliate reports:`` under Monroe County /
    Rochester / Lake Ontario lawsuits. Cap Region body anchors still rescue.
    """
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not _ALBANY_ABC_AFFILIATE.search(haystack):
        return False
    if not _ALBANY_ABC_REMOTE.search(haystack):
        return False
    scrubbed = _ALBANY_ABC_AFFILIATE.sub(' ', haystack)
    if _TIMES_UNION_CAP_REGION_RESCUE.search(scrubbed):
        return False
    if _ALBANY_LOCAL_RESCUE.search(scrubbed) or _ALBANY_WIRE_LOCAL_RESCUE.search(scrubbed):
        return False
    return True


# Mid-Hudson stations / counties that list bare Albany as an HV stop.
# Do not use bare "Hudson Valley" alone — Cap Region tourism often pairs it.
_MID_HUDSON_ALBANY_REMOTE = re.compile(
    r"""
    (?:
        \bpoughkeepsie\b
      | \brhinecliff\b
      | \bnewburgh\b
      | \bbeacon\b
      | dutchess\s+county\b
      | ulster\s+county\b
      | orange\s+county\b
      | putnam\s+county\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _albany_mid_hudson_conflict(haystack: str) -> bool:
    """True when bare Albany is only a Mid-Hudson station / county stop.

    Transport cards list Albany beside Rhinecliff / Poughkeepsie without Cap
    Region place news. Formal ``Albany, NY`` / Capital Region / Troy /
    Schenectady / civic rescues still keep. Bare ``Albany and the Hudson
    Valley`` tourism without those Mid-Hudson cities stays eligible.
    """
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not _MID_HUDSON_ALBANY_REMOTE.search(haystack):
        return False
    if _TIMES_UNION_CAP_REGION_RESCUE.search(haystack):
        return False
    if _ALBANY_LOCAL_RESCUE.search(haystack) or _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return False
    return True


# Aggregator ``Source: WNYT`` / ``Source: NEWS10 ABC`` (optionally ``… Albany, NY``)
# under national chamber-control copy. Cap Region body anchors still rescue.
# Consume the rest of the source line so scrubbing does not leave a bare
# ``Albany, NY`` strong-positive fragment behind.
_LOCAL_TV_ALBANY_SOURCE = re.compile(
    r"""
    source:\s*
    (?:
        wnyt
      | wrgb
      | wten
      | wxxa
      | news\s*10
      | newschannel\s*13
      | cbs\s*6
    )
    \b[^\n]*
    """,
    re.IGNORECASE | re.VERBOSE,
)

_NATIONAL_CHAMBER_CONTROL = re.compile(
    r"""
    (?:
        (?:win(?:s|ning)?|won|takes?|flips?|control(?:s|led)?)\s+
        (?:control\s+of\s+)?(?:the\s+)?(?:senate|house)\b
      | control\s+of\s+(?:the\s+)?(?:senate|house)\b
      | \bnbc\s+projects?\b
      | \bap\s+projects?\b
      | associated\s+press\s+projects?\b
        # Statewide / USDOT cards under Source: NEWS10 (Hochul × Duffy /
        # nationwide ground stop) are not Cap Region place news.
      | \bhochul\b[\s\S]{0,160}\b(?:
            resign(?:s|ed|ing)?|ground\s+stop|nationwide|
            duffy|transportation\s+secretary|faa\b
        )\b
      | \b(?:
            resign(?:s|ed|ing)?|ground\s+stop|nationwide|
            duffy|transportation\s+secretary|faa\b
        )\b[\s\S]{0,160}\bhochul\b
      | \bnationwide\s+ground\s+stop\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Statewide professional-licensing / multi-state policy wires that only cite
# Cap Region TV via ``Source: WRGB`` (or siblings) are not place news.
_LOCAL_TV_STATEWIDE_POLICY = re.compile(
    r"""
    (?:
        joins?\s+\d+\s+other\s+states\b
      | dental\s+hygienists?\b[\s\S]{0,160}\bblock\s+anesthesia\b
      | block\s+anesthesia\b[\s\S]{0,160}\bdental\s+hygienists?\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

_URL_OR_BARE_SHARE = re.compile(
    r'https?://\S+|share\.google/\S+',
    re.IGNORECASE,
)


def _local_tv_albany_national_source_conflict(haystack: str) -> bool:
    """True when Cap Region TV is only a Source: line under national/statewide copy.

    NewsBreak-style cards append ``Source: WNYT NewsChannel 13 Albany, NY`` (or
    WRGB / WTEN / News10 / CBS 6) under Senate/House control projection copy,
    Hochul × nationwide ground-stop / Duffy resign cards, or statewide
    multi-state licensing wires (``NY joins 40 other states`` / dental hygienist
    block anesthesia). Source: plus bare URL with no other Cap Region body also
    drops. Local crash / Lark Street / Rogerson bodies still rescue after the
    source line is scrubbed. Wire bylines like ``MALTA, N.Y. (WNYT)`` are not
    Source: forms.
    """
    if not _LOCAL_TV_ALBANY_SOURCE.search(haystack):
        return False
    scrubbed = _LOCAL_TV_ALBANY_SOURCE.sub(' ', haystack)
    if _TIMES_UNION_CAP_REGION_RESCUE.search(scrubbed):
        return False
    if _ALBANY_LOCAL_RESCUE.search(scrubbed) or _ALBANY_WIRE_LOCAL_RESCUE.search(scrubbed):
        return False
    if _STRONG_POSITIVE.search(scrubbed):
        return False
    if _NATIONAL_CHAMBER_CONTROL.search(haystack):
        return True
    if _LOCAL_TV_STATEWIDE_POLICY.search(haystack):
        return True
    # Aggregator cards that are only ``Source: NEWS10`` + a short link.
    remainder = _URL_OR_BARE_SHARE.sub(' ', scrubbed)
    remainder = re.sub(r'\W+', ' ', remainder).strip()
    return not remainder


# Maryland Route 787 (Takoma Park / Flower Avenue) — not Interstate 787 Albany.
_ROUTE_787_MD = re.compile(
    r"""
    (?:
        \#?takoma\s*park\b
      | \btakomapark\b
      | montgomery\s+county
      | montgomerycountymd
      | maryland\s+state\s+route
      | flower\s+ave(?:nue)?\b
      | \bride\s*on\b
      | \#md(?:wx|politics|gov|news)?\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _route_787_md_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Route 787 refers to Maryland MD 787, not Albany I-787."""
    del author_handle
    # Only gate "route 787" — I-787 / interstate 787 / NY 787 stay Cap Region.
    if not re.search(r'\broute\s+787\b', haystack, flags=re.IGNORECASE):
        return False
    if re.search(r'\b(?:i-?787|interstate\s+787|ny\s+787)\b', haystack, flags=re.IGNORECASE):
        return False
    if not _ROUTE_787_MD.search(haystack):
        return False
    if re.search(
        r'(?:\bi-?787\b|interstate\s+787|albany|schenectady|troy\s*,?\s*ny)',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return not _ny_capital_region_context(haystack)


def _brunswick_records_conflict(haystack: str) -> bool:
    """True when Brunswick refers to the record label, not Town of Brunswick NY."""
    if not re.search(r'\bbrunswick\b', haystack, flags=re.IGNORECASE):
        return False
    if not _BRUNSWICK_RECORDS.search(haystack):
        return False
    if re.search(
        r'brunswick\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|town\s+of\s+brunswick',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _brunswick_nb_conflict(haystack: str) -> bool:
    """True when Brunswick refers to Nouveau-Brunswick / New Brunswick CA, not NY."""
    if not re.search(r'\bbrunswick\b', haystack, flags=re.IGNORECASE):
        return False
    if not _BRUNSWICK_NB.search(haystack):
        return False
    if re.search(
        r'brunswick\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|town\s+of\s+brunswick',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _brunswick_ok_conflict(haystack: str) -> bool:
    """True when Brunswick refers to Tulsa OK / corp jobs, not Town of Brunswick NY."""
    if not re.search(r'\bbrunswick\b', haystack, flags=re.IGNORECASE):
        return False
    if not _BRUNSWICK_OK.search(haystack):
        return False
    if re.search(
        r'brunswick\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|town\s+of\s+brunswick',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _brunswick_corp_conflict(haystack: str) -> bool:
    """True when Brunswick refers to the boat/engine corporation, not Town NY."""
    if not re.search(r'\bbrunswick\b', haystack, flags=re.IGNORECASE):
        return False
    if not _BRUNSWICK_CORP.search(haystack):
        return False
    if re.search(
        r'brunswick\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|town\s+of\s+brunswick',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _brunswick_far_rockaway_conflict(haystack: str) -> bool:
    """True when Brunswick is Far Rockaway / Queens Ave, not Town of Brunswick NY."""
    if not re.search(r'\bbrunswick\b', haystack, flags=re.IGNORECASE):
        return False
    if not _BRUNSWICK_FAR_ROCKAWAY.search(haystack):
        return False
    if re.search(
        r'brunswick\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|town\s+of\s+brunswick|'
        r'brunswick\s+(?:center|school|fire|highway)',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _rensselaer_troy_mo_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Cap Region county names are glued onto Troy MO / Lincoln County MO.

    Citizen-portal cards for Troy / Lincoln County, Missouri sometimes paste
    Rensselaer County or Saratoga County (NY) animal-shelter / budget copy onto
    Missouri Troy. Require a Cap Region county token plus Troy MO cues.
    """
    if not re.search(r'\b(?:rensselaer|saratoga)\b', haystack, flags=re.IGNORECASE):
        return False
    handle = (author_handle or '').strip().lower()
    mo_text = _RENSSELAER_TROY_MO.search(haystack) is not None
    mo_handle = re.search(r'citizenptnewsmo\b', handle) is not None
    if not mo_text and not mo_handle:
        return False
    if not re.search(r'\btroy\b', haystack, flags=re.IGNORECASE):
        return False
    # Real Cap Region Troy / Rensselaer or Saratoga County NY.
    if re.search(
        r"""
        (?:
            troy\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|
            city\s+of\s+troy|
            \#troyny\b|
            rensselaer\s+county\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|
            saratoga\s+county\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|
            \#saratogacounty\b|
            ballston\s+spa\b|
            capital\s+(?:region|district)|
            \#albanyny\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _saratoga_park_ca_conflict(haystack: str) -> bool:
    """True when Saratoga Park refers to Montclair CA, not Saratoga Springs NY."""
    if not re.search(r'\bsaratoga\b', haystack, flags=re.IGNORECASE):
        return False
    if not _SARATOGA_PARK_CA.search(haystack):
        return False
    if re.search(
        r'saratoga(?:\s+springs)?\s*,?\s*(?:ny|n\.y\.|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return not _ny_capital_region_context(haystack)


def _gta_albany_conflict(haystack: str) -> bool:
    """True when Albany refers to a GTA / Liberty City vehicle, not Albany NY."""
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not _GTA_ALBANY.search(haystack):
        return False
    if re.search(
        r'albany\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|#albanyny\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _bethlehem_pa_conflict(haystack: str) -> bool:
    """True when Bethlehem refers to PA, MD, or NH, not Town of Bethlehem NY."""
    if not re.search(r'\bbethlehem\b', haystack, flags=re.IGNORECASE):
        return False
    if not _BETHLEHEM_PA.search(haystack):
        return False
    if re.search(
        r'bethlehem\s*,?\s*(?:ny|n\.y\.)\b|town\s+of\s+bethlehem',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _bethlehem_person_name_conflict(haystack: str) -> bool:
    """True when Bethlehem is a person surname, not Town of Bethlehem NY."""
    if not re.search(r'\bbethlehem\b', haystack, flags=re.IGNORECASE):
        return False
    if not _BETHLEHEM_PERSON_NAME.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            bethlehem\s*,?\s*(?:ny|n\.y\.|new\s+york|pa|pennsylvania)\b
          | town\s+of\s+bethlehem
          | city\s+of\s+bethlehem
          | town\s+board[\s\S]{0,120}\bbethlehem\b
          | \bbethlehem\b[\s\S]{0,120}town\s+board
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _bethlehem_star_of_conflict(haystack: str) -> bool:
    """True when Bethlehem is the flower / botanical copy, not Town of Bethlehem NY."""
    if not re.search(r'\bbethlehem\b', haystack, flags=re.IGNORECASE):
        return False
    if not _BETHLEHEM_STAR_OF.search(haystack):
        return False
    # Do not rescue on bare "New York" — floral copy often cites the New York
    # Botanical Garden. Require explicit Cap Region civic / NY town cues.
    if re.search(
        r"""
        (?:
            bethlehem\s*,?\s*(?:ny|n\.y\.)\b
          | town\s+of\s+bethlehem
          | bethlehem\s+(?:town\s+)?(?:board|council|public\s+library)
          | bethlehem\s+(?:town\s+)?planning\s+board\b
          | town\s+board[\s\S]{0,120}\bbethlehem\b
          | \bbethlehem\b[\s\S]{0,120}town\s+board
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _bethlehem_holy_land_conflict(haystack: str) -> bool:
    """True when Bethlehem is the biblical/West Bank city or carol, not NY."""
    if not re.search(r'\bbethlehem\b', haystack, flags=re.IGNORECASE):
        return False
    if not _BETHLEHEM_HOLY_LAND.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            bethlehem\s*,?\s*(?:ny|n\.y\.)\b
          | (?<!little\s)town\s+of\s+bethlehem
          | bethlehem\s+(?:town\s+)?(?:board|council|public\s+library)
          | bethlehem\s+(?:town\s+)?planning\s+board\b
          | town\s+board[\s\S]{0,120}\bbethlehem\b
          | \bbethlehem\b[\s\S]{0,120}town\s+board
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _bethlehem_other_city_conflict(haystack: str) -> bool:
    """True when Bethlehem is an NYC-borough church/place name, not Town of Bethlehem."""
    if not re.search(r'\bbethlehem\b', haystack, flags=re.IGNORECASE):
        return False
    if not _BETHLEHEM_OTHER_CITY.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            bethlehem\s*,?\s*(?:ny|n\.y\.)\b
          | (?<!little\s)town\s+of\s+bethlehem
          | bethlehem\s+(?:town\s+)?(?:board|council|public\s+library)
          | bethlehem\s+(?:town\s+)?planning\s+board\b
          | town\s+board[\s\S]{0,120}\bbethlehem\b
          | \bbethlehem\b[\s\S]{0,120}town\s+board
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _cdta_algeria_conflict(haystack: str) -> bool:
    """True when CDTA refers to Algeria's tech center, not Cap Region transit."""
    if not re.search(r'\bcdta\b', haystack, flags=re.IGNORECASE):
        return False
    if not _CDTA_ALGERIA.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            \bcdta\b[\s\S]{0,80}(?:
                albany|troy|schenectady|capital\s+(?:region|district)|\#albanyny\b
              )
          | (?:
                albany|troy|schenectady|capital\s+(?:region|district)|\#albanyny\b
              )[\s\S]{0,80}\bcdta\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _cdta_spanish_recipe_conflict(haystack: str) -> bool:
    """True when cdta is a Spanish teaspoon measure, not Cap Region transit."""
    if not re.search(r'\bcdta\b', haystack, flags=re.IGNORECASE):
        return False
    if not _CDTA_SPANISH_RECIPE.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            \bcdta\b[\s\S]{0,80}(?:
                albany|troy|schenectady|capital\s+(?:region|district)|\#albanyny\b|
                \bbus\b|\broute\b|\bschedule\b|transit|stuyvesant\s+plaza
              )
          | (?:
                albany|troy|schenectady|capital\s+(?:region|district)|\#albanyny\b|
                \bbus\b|\broute\b|\bschedule\b|transit|stuyvesant\s+plaza
              )[\s\S]{0,80}\bcdta\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _spa_city_hot_springs_conflict(haystack: str) -> bool:
    """True when Spa City refers to Hot Springs AR, not Saratoga Springs."""
    if not re.search(r'\bspa\s+city\b', haystack, flags=re.IGNORECASE):
        return False
    if not _SPA_CITY_HOT_SPRINGS.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            \bsaratoga\b|\#saratoga\b|\#thespa\b|
            spa\s+city\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|
            capital\s+(?:region|district)|\#albanyny\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _troy_hills_nj_conflict(haystack: str) -> bool:
    """True when Troy is Parsippany-Troy Hills NJ, not City of Troy NY."""
    if not re.search(r'\btroy\b', haystack, flags=re.IGNORECASE):
        return False
    if not _TROY_HILLS_NJ.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            troy\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|city\s+of\s+troy|
            troy\s+(?:music\s+hall|savings\s+bank)|\#troyny\b|
            capital\s+(?:region|district)|\#albanyny\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _albany_street_cny_conflict(haystack: str) -> bool:
    """True when Albany is a CNY street address (e.g. Cazenovia), not City of Albany."""
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not _ALBANY_STREET_CNY.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            albany\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|city\s+of\s+albany|
            \#albanyny\b|capital\s+(?:region|district)|
            albany\s+(?:county|city\s+hall|city\s+school)
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _latham_person_name_conflict(haystack: str) -> bool:
    """True when Latham is an academic/author surname, not Town of Latham NY."""
    if not re.search(r'\blatham\b', haystack, flags=re.IGNORECASE):
        return False
    if not _LATHAM_PERSON_NAME.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            latham\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
          | town\s+of\s+latham
          | (?:in|near|from|@)\s+latham\b
          | tipsy\s+taco[\s\S]{0,40}\blatham\b
          | \blatham\b[\s\S]{0,40}tipsy\s+taco
          | (?:office|hq)\s+in\s+latham\b
          | \blatham\s+(?:circle|farms)\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _schenectady_avenue_conflict(haystack: str) -> bool:
    """True when Schenectady is a street name (Brooklyn), not the city."""
    if not re.search(
        r'\bschenectady\s+(?:ave(?:nue)?|av|st(?:reet)?)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if re.search(
        r"""
        (?:
            schenectady\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
          | schenectady\s+county\b
          | city\s+of\s+schenectady
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _schenectady_style_conflict(haystack: str) -> bool:
    """True when Schenectady is a cuisine adjective (…-style), not the city."""
    return bool(_SCHENECTADY_STYLE.search(haystack))


_SCHENECTADY_REMOTE_HASHTAGS = re.compile(
    r"""
    \#(?:
        maryland|wisconsin|louisiana|arkansas|oshkosh|frederick|
        portland|maine|palo-?alto|bossier(?:-city)?|camarilla|
        pittsburg|creek|south-sanfrancisco|north-littlerock|davis
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _schenectady_hashtag_spam_conflict(haystack: str) -> bool:
    """True when Schenectady appears in multi-state hashtag stuffing, not local copy."""
    if not re.search(r'\#schenectady\b|\bschenectady\b', haystack, flags=re.IGNORECASE):
        return False
    remote = {m.group(0).lower() for m in _SCHENECTADY_REMOTE_HASHTAGS.finditer(haystack)}
    if len(remote) < 2:
        return False
    if re.search(
        r"""
        (?:
            schenectady\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
          | schenectady\s+county\b
          | \bproctors\b
          | \#albanyny\b
          | capital\s+(?:region|district)\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _albany_bandscan_conflict(haystack: str) -> bool:
    """True when bare Albany is an FM DX / bandscan market list unlocked by NYC."""
    if not re.search(
        r'\#fmdx\b|bandscan|fm\s+dx\b|fm\s+band\s*scan',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if re.search(
        r"""
        (?:
            albany\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
          | \#albanyny\b
          | capital\s+(?:region|district)\b
          | \bschenectady\b
          | \btroy\s*,?\s*(?:ny|n\.y\.)\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _troy_nyc_animal_conflict(haystack: str) -> bool:
    """True when Troy is an ACCNYC pet name, not City of Troy NY."""
    if not re.search(r'\btroy\b', haystack, flags=re.IGNORECASE):
        return False
    if not _TROY_NYC_ANIMAL.search(haystack):
        return False
    # Real place mentions still keep (Troy Record coverage of shelters is local).
    if re.search(
        r"""
        (?:
            \btroy\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
          | (?<!ancient\s)city\s+of\s+troy
          | troy\s+(?:street|avenue|ave|record|police|pd)\b
          | \balbany\s+and\s+troy\b
          | downtown\s+troy\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _troy_person_name_conflict(haystack: str) -> bool:
    """True when Troy is a person name / Westchester vocative, not the city."""
    if not _TROY_PERSON_NAME.search(haystack):
        return False
    # Real place mentions still keep. Bare "in Troy" is too loose for film titles
    # like "Brad Pitt in Troy (2004)". Do not rescue archaeological "city of Troy".
    if re.search(
        r"""
        (?:
            \btroy\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
          | (?<!ancient\s)city\s+of\s+troy
          | troy\s+(?:street|avenue|ave)\b
          | \balbany\s+and\s+troy\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        # Ancient / Turkey archaeology still conflicts even when "city of Troy" appears.
        if _troy_ancient_conflict(haystack):
            return True
        return False
    return True


def _troy_ancient_conflict(haystack: str) -> bool:
    """True when Troy is Anatolian archaeology or Tartarian myth, not City of Troy NY."""
    if not re.search(r'\btroy\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r"""
        (?:
            ancient\s+city\s+of\s+troy\b
          | tartarian\s+city\s+of\s+troy\b
          | \btartarian\b[\s\S]{0,120}\btroy\b
          | \btroy\b[\s\S]{0,120}\btartarian\b
          | \bodin\b[\s\S]{0,160}\bcity\s+of\s+troy\b
          | city\s+of\s+troy\b[\s\S]{0,160}(?:
                \bodin\b|germanic\s+tribes?|northern\s+europe|distributism
              )
          | archaeological[\s\S]{0,100}\btroy\b
          | \btroy\b[\s\S]{0,100}archaeological
          # Heinrich Schliemann / Hisarlik dig cards often say "city of Troy"
          # or "site of Troy" without "ancient" / Turkey tokens.
          | \bschliemann\b
          | site\s+of\s+troy\b[\s\S]{0,160}(?:
                dig(?:ging|s)?|excavati|arte?facts?|architectural\s+remains
              )
          | (?:
                dig(?:ging|s)?|excavati|arte?facts?|architectural\s+remains
              )[\s\S]{0,160}site\s+of\s+troy\b
          | \btroy\b[\s\S]{0,140}(?:
                \bturkey\b|\bt[uü]rkiye\b|\bçanakkale\b|\bcanakkale\b|
                turkish\s+ministry|2[\s,]*800[- ]year
              )
          | (?:
                \bturkey\b|\bt[uü]rkiye\b|\bçanakkale\b|\bcanakkale\b|
                turkish\s+ministry
              )[\s\S]{0,140}\btroy\b
          | northwestern\s+turkey[\s\S]{0,80}\btroy\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if re.search(
        r'troy\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|troy\s+(?:music\s+hall|savings\s+bank)',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _troy_pa_conflict(haystack: str) -> bool:
    """True when Troy refers to Bradford County PA, not City of Troy NY."""
    if not re.search(r'\btroy\b', haystack, flags=re.IGNORECASE):
        return False
    if not _TROY_PA.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            \btroy\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
          | city\s+of\s+troy
          | \bin\s+troy,\s*n
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _troy_road_ithaca_conflict(haystack: str) -> bool:
    """True when Troy Road is an Ithaca/Tompkins street, not City of Troy NY."""
    if not re.search(r'troy\s+road\b', haystack, flags=re.IGNORECASE):
        return False
    if not _TROY_ROAD_ITHACA.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            \btroy\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
          | city\s+of\s+troy
          | \bin\s+troy\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


_ALBANY_WIRE_REMOTE = re.compile(
    r"""
    (?:
        \balbuquerque\b
      | \bnew\s+mexico\b
      | \bphoenix\b
      | \barizona\b
      | \bdenver\b
      | \bcolorado\b
      | \bhouston\b
      | \bdallas\b
      | \bsan\s+francisco\b
      | \blos\s+angeles\b
      | \bseattle\b
      | \bmiami\b
      | \batlanta\b
      | \bminneapolis\b
      | \bdetroit\b
      # NYC borough / hospital wires under an Albany HQ dateline (not Cap Region).
      # ``\bqueens\b`` does not match Queensbury (Warren County).
      | \bqueens\b
      | \bbrooklyn\b
      | \bbronx\b
      | \bmanhattan\b
      | staten\s+island\b
      | elmhurst\s+hospital\b
      # Southern-Tier campus wires under an Albany HQ / Hochul dateline.
      | \bbinghamton\b
      | suny\s+binghamton\b
      | binghamton\s+university\b
      # WNY / CNY local-TV wires under an Albany HQ / News10 dateline.
      | \bbuffalo\b
      | \bsyracuse\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

_ALBANY_WIRE_LOCAL_RESCUE = re.compile(
    r"""
    (?:
        empire\s+state\s+plaza
      | lark\s+(?:street|hall)\b
      | \bualbany\b
      | \balbany\.edu\b
      | university\s+at\s+albany
      | capital\s+(?:region|district)\b
      | \bschenectady\b
      | \btroy\s*,?\s*(?:ny|n\.y\.)\b
      | city\s+of\s+(?:albany|troy)\b
      | albany\s+med(?:ical)?\b
      | mvp\s+arena
      | \bproctors\b
      | empire\s+underground\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _albany_wire_remote_conflict(haystack: str) -> bool:
    """True when an Albany, N.Y. wire dateline fronts a remote-city story.

    Press wires often open with the HQ dateline (ALBANY, N.Y.) while the body
    is about an Albuquerque / Phoenix / Queens / etc. facility. Keep Cap Region
    body cues as rescue so local Albany copy is not dropped.
    """
    if not re.search(
        r'\balbany,?\s*(?:n\.?\s*y\.?|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if not _ALBANY_WIRE_REMOTE.search(haystack):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return False
    return True


_ALBANY_WIRE_STATEWIDE_HOSPITALS = re.compile(
    r"""
    (?:
        (?:eight\s+)?new\s+york\s+hospitals?\b
      | hospitals?\s+across\s+(?:new\s+york|nys|the\s+state)\b
      | empire\s+building\s+challenge\b
      | \bnyserda\b[\s\S]{0,100}hospitals?\b
      | hospitals?\b[\s\S]{0,100}\bnyserda\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _albany_wire_statewide_hospitals_conflict(haystack: str) -> bool:
    """True when an Albany dateline fronts statewide hospital-award copy.

    NYSERDA / Empire Building Challenge hospital wires stamp ALBANY, N.Y. even
    when the awards are statewide (or the card photo is a NYC hospital). Cap
    Region hospital / plaza rescues still keep.
    """
    if not re.search(
        r'\balbany,?\s*(?:n\.?\s*y\.?|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if not _ALBANY_WIRE_STATEWIDE_HOSPITALS.search(haystack):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return False
    return True


_ALBANY_WIRE_STATEWIDE_PRISONS = re.compile(
    r"""
    (?:
        \bhalt\s+act\b
      | solitary\s+confinement\b
      | new\s+york\s+state\s+prisons?\b
      | (?:prisons?|jails?)\s+(?:across|throughout)\s+(?:new\s+york|nys|the\s+state)\b
      | cardozo\s+civil\s+rights\s+clinic\b[\s\S]{0,160}\b(?:prisons?|jails?|halt)\b
      | (?:prisons?|jails?|halt)\b[\s\S]{0,160}cardozo\s+civil\s+rights\s+clinic\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _albany_wire_statewide_prisons_conflict(haystack: str) -> bool:
    """True when an Albany dateline fronts statewide prison / HALT Act copy.

    Local-TV / wire cards stamp ALBANY, N.Y. (WTEN) on statewide solitary /
    HALT Act reports without Cap Region facility news. Cap Region civic /
    plaza rescues still keep.
    """
    if not re.search(
        r'\balbany,?\s*(?:n\.?\s*y\.?|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if not _ALBANY_WIRE_STATEWIDE_PRISONS.search(haystack):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    return True


def _albany_hochul_binghamton_conflict(haystack: str) -> bool:
    """True when Hochul+Albany press copy is about a Binghamton campus launch.

    Governor wires often open ``ALBANY -`` (no ``N.Y.``) while the body is a
    SUNY Binghamton / Binghamton University announcement. Cap Region civic /
    plaza rescues still keep.
    """
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'\bhochul\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r'\b(?:suny\s+)?binghamton\b|\bbinghamton\s+university\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    return True


def _delveinsight_albany_conflict(haystack: str) -> bool:
    """True when DelveInsight market-research wires stamp an Albany dateline.

    DelveInsight press releases open with ``(Albany, New York)`` regardless of
    topic (pharma market size, epidemiology). Not Cap Region news.
    """
    if not re.search(r'\bdelveinsight\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r'\balbany,?\s*(?:n\.?\s*y\.?|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return False
    return True


def _albany_ithaca_contrast_conflict(haystack: str) -> bool:
    """True when Albany is only a contrast to Ithaca/Tompkins, not Cap Region news."""
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'\b(?:ithaca|tompkins(?:\s+county)?)\b', haystack, flags=re.IGNORECASE):
        return False
    # Explicit Cap Region anchors (beyond bare Albany + New York) keep.
    if re.search(
        r"""
        (?:
            albany\s*,?\s*(?:ny|n\.y\.)\b
          | \bualbany\b
          | \balbany\.edu\b
          | university\s+at\s+albany
          | capital\s+(?:region|district)\b
          | \bschenectady\b
          | empire\s+state\s+plaza
          | new\s+york\s+state\s+capitol
          | state\s+capitol\s+in\s+albany
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _albany_nyc_search_foil_conflict(haystack: str) -> bool:
    """True when Albany is only the wrong NYC/New York travel-search result.

    Travel-app rants say a good ``New York`` / ``NYC`` search must not
    ``suggest Albany as the first result``. That is NYC product critique, not
    Cap Region place news. ``Albany, NY`` / Capital Region / plaza / Common
    Council rescues still keep real Cap Region travel copy.
    """
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r"""
        (?:
            doesn['\u2019]?t\s+suggest\s+albany\b
          | suggest(?:s|ed)?\s+albany\s+as\s+(?:the\s+)?first\s+result\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    if re.search(r'albany\s*,?\s*(?:ny|n\.y\.)\b', haystack, flags=re.IGNORECASE):
        return False
    return True


def _albany_governors_mansion_vacate_conflict(haystack: str) -> bool:
    """True when Albany + governor's mansion is only a statewide vacate metonym.

    Cuomo / refuse-to-vacate the Executive Mansion analogies use Albany as the
    statehouse residence without Cap Region place news. Local crime / downtown /
    Eagle Street / near-the-mansion rescues still keep neighborhood copy.
    """
    if not re.search(r"governor['\u2019]?s\s+mansion", haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r"""
        (?:
            refus(?:e|ed|ing|es)\b[\s\S]{0,80}vacat
          | vacat(?:e|ed|ing|es)\b[\s\S]{0,80}governor
          | wouldn['\u2019]?t\s+leave\b[\s\S]{0,60}governor
          | \bcuomo\b[\s\S]{0,120}governor['\u2019]?s\s+mansion
          | governor['\u2019]?s\s+mansion[\s\S]{0,120}\bcuomo\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            \bshot\b
          | shoot(?:ing|er)
          | \bcrime\b
          | \bpolice\b
          | downtown
          | eagle\s+st
          | madison\s+ave
          | \#albanyny\b
          | near\s+the\s+governor
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


_ALBANY_LOCAL_RESCUE = re.compile(
    r"""
    (?:
        albany\s*,?\s*(?:ny|n\.y\.)\b
      | \bualbany\b
      | \balbany\.edu\b
      | university\s+at\s+albany
      | capital\s+(?:region|district)\b
      | \bschenectady\b
      | empire\s+state\s+plaza
      | albany\s+common\s+council\b
      | albany['\u2019]?s\s+common\s+council\b
      | \balbany\b[\s\S]{0,80}common\s+council\b
      | common\s+council[\s\S]{0,80}\balbany\b
      | albany\s+mayor\b
      | albany\s+county\b
      | albany\s+med(?:ical)?\b
      | city\s+of\s+albany\b
      | \#albanyny\b
      | \#albany_ny\b
      | new\s+york\s+state\s+capitol
      | state\s+capitol\s+in\s+albany
      | dove\s*(?:&|and)\s*hudson\b
      )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _albany_operative_conflict(haystack: str) -> bool:
    """True when 'Albany operative(s)' is statewide political jargon, not Cap Region news.

    Lobbyist / political-class copy uses the capital as a metonym. Cap Region
    anchors (#AlbanyNY / Capital Region / Common Council / …) still rescue.
    """
    if not re.search(r'\balbany\s+operatives?\b', haystack, flags=re.IGNORECASE):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    return True


def _albany_statehouse_metonym_conflict(haystack: str) -> bool:
    """True when Albany is state-government metonym, not Cap Region city news.

    Statewide chamber / Senate copy ("dysfunctional Albany"), legislature-as-actor
    phrasing ("Albany sent rebate checks"), "the rest of Albany" as the capital
    audience, statewide campaign shorthand ("out of Albany", "leadership to
    Albany"), "Albany bill" for legislation-as-capital (often Mid-Hudson /
    Rochester public-power wires), "Albany politician(s)" as the state
    political class, statewide campaign copy that bets "anger at Albany" or
    blames Democrats "who run Albany", "Albany democrats" used as the
    statewide party (can't vote in DC / didn't assess tariffs), election-night
    "history made/continues in Albany", "headed/return to Albany" for
    lawmakers / Lt. Governor / governor, "legislature in Albany",
    "representation in Albany" for statewide DSA / chamber seat counts,
    "from DC to Albany", election-night "hold on Albany" / "party's hold on
    Albany", statewide policy verdicts ("Albany was right/wrong to …"),
    legislature-as-actor ("Albany passed A.1755"), career-in-capital
    shorthand ("Albany years"), "in the New York capital" statehouse locale
    copy, "voice(s) in Albany" for statewide seats, "represent … in Albany"
    for Long Island / East End legislators, "moved up to Albany" Tammany /
    capital-machine copy, "Albany has a … revenue/budget surplus"
    statehouse-coffers copy, chamber "Albany Dems' … supermajority" wires,
    bare "Albany supermajority/ies" chamber-control shorthand (national and
    Albany supermajorities + Hochul tax copy), statewide "Green Wave to
    Albany" lawmaker copy, "Albany … (NY) state politics" / "followers of
    Albany" statehouse-watcher copy, YIMBY / housing "Bargain Comes to
    Albany" / "comes to Albany" + state legislature cards, "Albany Fixed"
    legislature-as-actor statewide policy copy (renter tax credit / similar),
    and "Albany bribe" / Speaker Heastie Assembly-suite wires use the capital
    as metonym without Cap Region place news, "Albany Services Settlement" /
    Alba Services AG settlement cards stamp New York + Albany without Cap
    Region place news, journalese "Two Albany Charges" / "Brings …
    Albany Charges" cards for Bronx / real-estate-broker license filings use
    Albany as the capital court venue without Cap Region place news,
    "culture of Albany" governor / chamber-culture copy (Hochul×Albany strong
    cue otherwise), antipoverty "Call on Albany to …" statewide SNAP /
    benefits cards, "leaving Albany behind" capital-as-departure copy for
    Manhattan / Carnegie Hall inauguration fundraisers, statewide nonprofit
    "holding Albany accountable" newsroom taglines (NYS Focus cards),
    "Third Department in Albany" / Appellate Division capital-court venue
    copy for remote / upstate ethics wires, out-of-market "broke barriers in
    Albany" career-in-capital obituaries, "legislative conference in Albany"
    statewide leadership copy, "Senate chamber in Albany" capital-venue
    photo captions, legislator "bring with us to Albany" chamber-voice
    copy (Staten Island / remote mourning cards), "divided Albany"
    chamber-unity / Senate-remade retrospectives (NYS Focus Stewart-Cousins
    cards), "Albany lawmakers" statewide legislature-as-actor copy
    (medical-freedom / adult-mandate advocacy cards), "takes the fight …
    to Albany" capital-lobbying destination copy, dual-city "in NYC &
    Albany" / "in NYC and Albany" statewide campaign-launch copy (child-care
    / legislative Act cards), "flex new muscle in Albany" statewide DSA /
    Mamdani chamber-power copy, "Albany court" capital-venue cards for
    Riverhead / Long Island / Nassau / Suffolk cannabis or zoning challenges,
    and Hochul "school Albany's educrats" statewide education-bureaucracy
    metonym use the capital as the state actor without Cap Region place news,
    lobbyist "provide Albany updates" on New York Statewide reform calls,
    statewide city-list shorthand ("Albany, Buffalo, Rochester, Syracuse")
    for budgets / deficits use the capital as one of several upstate metros
    without Cap Region place news, Siena / statewide poll copy that asks
    what should be "on the agenda in Albany" use the capital as the
    legislature without Cap Region place news, Mamdani / mayoral "pressure
    Albany" / "pressure on Albany" tax-the-rich lobbying copy uses the capital
    as the legislature without Cap Region place news, "Albany-based Court
    of Appeals" / "Court of Appeals … in Albany" capital-court venue copy for
    Buffalo / remote liability wires uses the high court seat without Cap
    Region place news, legislator "our/my/the Albany office" capital-office
    metonym copy (Equal Rights Amendment / New York State / Assembly /
    Senate) uses the statehouse suite without Cap Region place news, and
    "U.S. Attorney's Offices in Albany and Las Vegas" / acting US attorney
    appointment wires use Albany as the NDNY federal seat without Cap Region
    place news, and "Albany's hottest controversies" / "hottest controversy
    in Albany" cards about public campaign finance / publicly funded elections
    use the capital as the statewide politics beat without Cap Region place
    news, and "bills in Albany" / "bill in Albany" capital-lobbying destination
    copy (AI transparency / creative-labor coalitions writing Hochul) uses the
    legislature without Cap Region place news, "left for Albany to accomplish" /
    "Albany Year-End Roundup" legislature to-do cards use the capital as the
    statehouse without Cap Region place news, and "State Senate podium in
    Albany" capital-venue photo captions on statewide surcharge / chamber
    wires use the capital as venue without Cap Region place news, "shake up
    Albany" / "shaking up Albany" Assembly / lawmaker capital-reform copy, and
    "lobbying Albany" capital-lobbying destination copy (robotaxi / statewide
    legalization cards) use the capital as the legislature without Cap Region
    place news, and "Today in Albany" / "bills introduced" legislature-tally
    cards (#NYleg / Statehouse Sunshine) use the capital as the chamber without
    Cap Region place news.
    Local party organs ("join Albany Democrats at … rally") and civic anchors
    still rescue.
    "Rest of Albany County" and bare travel ("headed to Albany this weekend")
    are Cap Region and do not match. Do not bare-match "comes to Albany" —
    Phish / TAB concert cards keep via venue cues. Do not bare-match
    "Albany police announce charges" (city-as-actor) without the numbered /
    "brings" / remote-broker patterns below.
    """
    if not re.search(
        r'\bdysfunctional\s+albany\b|\balbany\s+sent\b|'
        r'\brest\s+of\s+albany(?!\s+county)\b|'
        r'\bout\s+of\s+albany\b|\bleadership\s+to\s+albany\b|'
        r'\balbany\s+bill\b|\balbany\s+politicians?\b|'
        r'\banger\s+at\s+albany\b|\bwho\s+runs?\s+albany\b|'
        r'\bhistory\s+(?:made|continues)\s+in\s+albany\b|'
        r'\b(?:state\s+)?legislature\s+in\s+albany\b|'
        # Statewide seat-count / chamber shorthand ("doubled its representation
        # in Albany") — Cap Region civic rescues still keep.
        r'\brepresentation\s+in\s+albany\b|'
        r'\bfrom\s+d\.?c\.?\s+to\s+albany\b|'
        # Election-night chamber control ("party's hold on Albany").
        r'\bhold\s+on\s+albany\b|'
        # Statewide policy actor ("Albany was right to bar …"; tolerate typoed
        # "right right to").
        r'\balbany\s+was\s+(?:(?:right\s+)+|wrong\s+)to\b|'
        # Legislature-as-actor ("In June, Albany passed A.1755 / S.8026").
        r'\balbany\s+passed\b|'
        # Legislature-as-actor ("Albany Fixed Half of New York's Renter Tax Credit").
        r'\balbany\s+fixed\b|'
        # Career-in-capital shorthand ("Jeffries' Albany years" / House leadership).
        r'\balbany\s+years\b|'
        # Statehouse locale metonym ("style in the New York capital").
        r'\bin\s+the\s+new\s+york\s+capital\b|'
        # Capital-as-destination shorthand for the legislature / statewide slate.
        # Cap Region civic rescues (Lark Street / Empire State Plaza / …) still keep.
        r'\b(?:head(?:ed|ing)|returns?|returning|returned)\s+to\s+albany\b|'
        # Statewide seat / chamber voice ("one more voice in Albany for …").
        r'\bvoices?\s+in\s+albany\b|'
        # Legislator destination ("represent the East End in Albany").
        r'\brepresent(?:s|ed|ing)?\b[\s\S]{0,100}\bin\s+albany\b|'
        # Capital-machine shorthand ("Tammany Hall … moved up to Albany").
        r'\bmoved\s+up\s+to\s+albany\b|'
        # Statehouse coffers ("Albany has a substantial revenue surplus").
        r'\balbany\s+has\b[\s\S]{0,100}\b(?:revenue|budget)\s+surplus\b|'
        r'\b(?:revenue|budget)\s+surplus\b[\s\S]{0,100}\balbany\b|'
        # Chamber control shorthand ("Albany Dems' New Supermajority" /
        # "national and Albany supermajorities" + Hochul tax wires).
        r'\balbany\s+dem(?:ocrat)?s?\b[\s\S]{0,80}\bsupermajorit(?:y|ies)\b|'
        r'\bsupermajorit(?:y|ies)\b[\s\S]{0,80}\balbany\s+dem(?:ocrat)?s?\b|'
        r'\balbany\s+supermajorit(?:y|ies)\b|'
        # Statewide lawmaker destination ("Green Wave to Albany" / "‘Green Wave’ to Albany").
        r'\b(?:green\s+)?wave[\'\u2019\"]?\s+to\s+albany\b|'
        # Statehouse-watcher metonym ("followers of Albany and NY state politics").
        r'\bfollowers?\s+of\s+albany\b|'
        r'\balbany\s+and\s+(?:ny|n\.y\.|new\s+york)\s+state\s+politics\b|'
        r'\balbany\b[\s\S]{0,40}\b(?:ny|n\.y\.|new\s+york)\s+state\s+politics\b|'
        # YIMBY / housing statehouse destination ("Bargain Comes to Albany").
        r'\b(?:yimby\s+)?bargain\s+comes\s+to\s+albany\b|'
        r'\bcomes\s+to\s+albany\b[\s\S]{0,160}\b(?:'
        r'yimby|state\s+legislature|state\s+legislators?|land-?use|'
        r'housing\s+supply|new\s+york\s+state\s+legislature'
        r')\b|'
        r'\b(?:'
        r'yimby|state\s+legislature|state\s+legislators?|land-?use|'
        r'housing\s+supply|new\s+york\s+state\s+legislature'
        r')\b[\s\S]{0,160}\bcomes\s+to\s+albany\b|'
        # Statewide Assembly corruption wires ("ALBANY BRIBE" / Heastie suites).
        r'\balbany\s+bribe\b|'
        r'\bheastie\b[\s\S]{0,160}\balbany\b|'
        r'\balbany\b[\s\S]{0,160}\bheastie\b|'
        # AG / statewide "Albany Services Settlement" / Alba Services cards.
        r'\balbany\s+services\s+settlement\b|'
        r'\balba\s+services\b[\s\S]{0,220}\balbany\b|'
        r'\balbany\b[\s\S]{0,220}\balba\s+services\b|'
        r'\balba\s+settlement\b[\s\S]{0,220}\balbany\b|'
        r'\balbany\b[\s\S]{0,220}\balba\s+settlement\b|'
        # Capital-court venue journalese ("Two Albany Charges" / "Brings …
        # Albany Charges") for remote broker / borough defendants.
        r'\b(?:\d+|two|three|four|five|several)\s+albany\s+charges?\b|'
        r'\bbrings?\b[\s\S]{0,60}\balbany\s+charges?\b|'
        r'\balbany\s+charges?\b[\s\S]{0,220}\b(?:'
        r'bronx|brooklyn|queens|manhattan|staten\s+island|'
        r'real\s+estate\s+broker|broker\s+license'
        r')\b|'
        r'\b(?:'
        r'bronx|brooklyn|queens|manhattan|staten\s+island|'
        r'real\s+estate\s+broker|broker\s+license'
        r')\b[\s\S]{0,220}\balbany\s+charges?\b|'
        r'\balbany\s+democrats?\s+(?:did(?:n[\u2019\']t|\s+not)|'
        r'can(?:[\u2019\']t|not)|could(?:n[\u2019\']t|\s+not))\b|'
        r'\balbany\s+democrats?\b[\s\S]{0,100}\b(?:'
        r'tariffs?|vote\s+in\s+d\.?c\.?|war\s+with\s+iran|blunt\s+a\s+trump'
        r')\b|'
        # Governor / chamber-culture metonym ("change the culture of Albany").
        r'\bculture\s+of\s+albany\b|'
        # Statewide advocacy destination ("Call on Albany to replace SNAP…").
        r'\bcall(?:s|ed|ing)?\s+on\s+albany\b|'
        # Capital-as-departure metonym ("leaving Albany behind" for Manhattan /
        # Carnegie Hall inauguration fundraising — not Cap Region place news).
        r'\bleaving\s+albany\s+behind\b|'
        # Statewide newsroom tagline ("holding Albany accountable" / NYS Focus).
        r'\bholding\s+albany\s+accountable\b|'
        # Capital-court venue ("Appellate Division, Third Department in Albany")
        # for remote / upstate ethics wires — Cap Region civic rescues still keep.
        r'\bthird\s+department\s+in\s+albany\b|'
        r'\bappellate\s+division\b[\s\S]{0,80}\bin\s+albany\b|'
        # Out-of-market / statewide career-in-capital obituaries.
        r'\bbroke\s+barriers\s+in\s+albany\b|'
        # Statewide chamber leadership locale ("legislative conference in Albany").
        r'\blegislative\s+conference\s+in\s+albany\b|'
        # Capital-venue photo captions ("Senate chamber in Albany").
        r'\bsenate\s+chamber\s+in\s+albany\b|'
        # Legislator chamber-voice metonym ("perspectives we bring with us to Albany").
        r'\bbring\s+with\s+us\s+to\s+albany\b|'
        # Chamber-unity / capital-as-faction shorthand ("united Democrats in a
        # divided Albany") on statewide Senate retrospectives.
        r'\bdivided\s+albany\b|'
        # Statewide legislature-as-actor ("Will Albany Lawmakers Target Adults").
        # Cap Region civic rescues (Lark Street / Common Council / plaza) still keep.
        r'\balbany\s+lawmakers?\b|'
        # Capital-lobbying destination ("takes the fight against … to Albany").
        r'\btakes?\s+the\s+fight\b[\s\S]{0,120}\bto\s+albany\b|'
        r'\bbring(?:s|ing)?\s+the\s+fight\s+to\s+albany\b|'
        r'\bthe\s+fight\s+against\b[\s\S]{0,140}\bto\s+albany\b|'
        # Dual-city statewide campaign launches ("launched … in NYC & Albany" /
        # "in NYC and Albany" + Act / bill / providers advocacy).
        r'\blaunched\b[\s\S]{0,140}\bin\s+nyc\s*(?:&|and)\s*albany\b|'
        r'\bin\s+nyc\s*(?:&|and)\s*albany\b[\s\S]{0,180}\b(?:'
        r'act\b|bill\b|legislation|providers?|lobby|statewide|must\s+pass'
        r')\b|'
        # Statewide DSA / Mamdani chamber-power ("flex new muscle in Albany").
        r'\bflex(?:es|ed|ing)?\s+(?:(?:their|its|his|her|our)\s+)?'
        r'(?:new\s+)?muscle\s+in\s+albany\b|'
        r'\bmuscle\s+in\s+albany\b[\s\S]{0,100}\b(?:'
        r'democratic\s+socialists?|\bdsa\b|\bmamdani\b'
        r')\b|'
        r'\b(?:democratic\s+socialists?|\bdsa\b|\bmamdani\b)\b'
        r'[\s\S]{0,100}\bmuscle\s+in\s+albany\b|'
        # Capital-court venue for Long Island / East End town challenges
        # ("Albany court dismisses … Riverhead … cannabis").
        r'\balbany\s+court\b[\s\S]{0,240}\b(?:'
        r'riverhead|long\s+island|nassau|suffolk|east\s+end|'
        r'(?:the\s+)?hamptons?'
        r')\b|'
        r'\b(?:'
        r'riverhead|long\s+island|nassau|suffolk|east\s+end|'
        r'(?:the\s+)?hamptons?'
        r')\b[\s\S]{0,240}\balbany\s+court\b|'
        # Statewide education-bureaucracy metonym ("school Albany's educrats"
        # / Hochul×Albany strong cue on Empire Report-style opinion copy).
        r'\bschool\s+albany(?:[\u2019\']s)?\b|'
        r'\balbany(?:[\u2019\']s)?\s+educrats?\b|'
        # Statewide lobbyist / advocacy "Albany updates" (capital briefings).
        r'\b(?:provide|provides|providing|provided)\s+albany\s+updates?\b|'
        r'\balbany\s+updates?\b[\s\S]{0,180}\b(?:'
        r'statewide|across\s+the\s+state|lobbyists?'
        r')\b|'
        r'\b(?:statewide|across\s+the\s+state|lobbyists?)\b'
        r'[\s\S]{0,180}\balbany\s+updates?\b|'
        # Statewide upstate city list ("Albany, Buffalo, Rochester, Syracuse").
        r'\balbany\s*,\s*buffalo\s*,\s*rochester(?:\s*,\s*syracuse)?\b|'
        # Statewide poll / legislative-agenda metonym ("on the agenda in Albany").
        r'\bon\s+the\s+agenda\s+in\s+albany\b|'
        r'\bagenda\s+in\s+albany\b|'
        # Mayoral / statewide lobbying destination ("pressure Albany" /
        # "to pressure Albany" / "pressure on Albany" tax-the-rich cards).
        r'\b(?:to\s+)?pressure\s+albany\b|'
        r'\bpressure\s+on\s+albany\b|'
        # Capital high-court venue ("Albany-based Court of Appeals" /
        # "Court of Appeals … in Albany") for Buffalo / remote liability wires.
        r'\balbany[- ]based\s+court\s+of\s+appeals\b|'
        r'\bcourt\s+of\s+appeals\b[\s\S]{0,80}\bin\s+albany\b|'
        # Legislator capital-office metonym ("our Albany office" + ERA /
        # New York State / Assembly / Senate). Cap Region civic rescues keep
        # real Albany office addresses (Lark Street / Common Council / plaza).
        r'\b(?:our|my|the)\s+albany\s+office\b[\s\S]{0,220}\b(?:'
        r'equal\s+rights\s+amendment|new\s+york\s+state(?:[\u2019\']s)?|'
        r'assembly(?:member|woman|man)?|state\s+senators?|legislature|'
        r'championed'
        r')\b|'
        r'\b(?:'
        r'equal\s+rights\s+amendment|new\s+york\s+state(?:[\u2019\']s)?|'
        r'assembly(?:member|woman|man)?|state\s+senators?|legislature|'
        r'championed'
        r')\b[\s\S]{0,220}\b(?:our|my|the)\s+albany\s+office\b|'
        # Federal venue dual-office wires ("U.S. Attorney's Offices in Albany
        # and Las Vegas" / acting US attorney appointments) use Albany as the
        # NDNY seat without Cap Region place news.
        r'\bu\.?\s*s\.?\s+attorney(?:[\u2019\']s)?\s+offices?\b[\s\S]{0,80}'
        r'\bin\s+albany\b|'
        r'\boffices?\s+in\s+albany\s+and\s+las\s+vegas\b|'
        r'\bacting\s+u\.?\s*s\.?\s+attorneys?\b[\s\S]{0,160}\balbany\b|'
        r'\balbany\b[\s\S]{0,160}\bacting\s+u\.?\s*s\.?\s+attorneys?\b|'
        # Statewide politics beat ("Albany's hottest controversies" / public
        # campaign finance / publicly funded elections) — Cap Region civic
        # rescues still keep.
        r'\balbany(?:[\u2019\']s)?\s+hottest\s+controvers(?:y|ies)\b|'
        r'\bhottest\s+controvers(?:y|ies)\s+in\s+albany\b|'
        r'\balbany\b[\s\S]{0,160}\b(?:'
        r'public\s+campaign\s+finance|publicly\s+funded\s+elections?'
        r')\b|'
        r'\b(?:'
        r'public\s+campaign\s+finance|publicly\s+funded\s+elections?'
        r')\b[\s\S]{0,160}\balbany\b|'
        # Capital-lobbying destination ("AI transparency bills in Albany").
        r'\bbills?\s+in\s+albany\b|'
        # Legislature year-end / to-do metonym ("What's left for Albany to
        # accomplish" / "Albany Year-End Roundup" WNYC cards).
        r'\balbany\s+to\s+accomplish\b|'
        r'\bleft\s+for\s+albany\b|'
        r'\balbany\s+year[-\s]?end\b|'
        r'\byear[-\s]?end\s+roundup\b[\s\S]{0,100}\balbany\b|'
        r'\balbany\b[\s\S]{0,100}\byear[-\s]?end\s+roundup\b|'
        # Capital-venue photo captions ("State Senate podium in Albany").
        r'\b(?:state\s+)?senate\s+podium\s+in\s+albany\b|'
        r'\bpodium\s+in\s+albany\b|'
        # Capital-as-legislature shorthand ("shake up Albany" / "shaking up
        # Albany" for statewide Assembly / Brooklyn lawmaker cards).
        r'\bshake(?:s|ing)?\s+up\s+albany\b|'
        # Capital-lobbying destination ("lobbying Albany to legalize …").
        r'\blobbying\s+albany\b|'
        # Legislature-tally / chamber digest ("Today in Albany … 103 bills
        # introduced" / #NYleg / Statehouse Sunshine cards).
        r'\btoday\s+in\s+albany\b[\s\S]{0,220}\bbills?\s+introduced\b|'
        r'\bbills?\s+introduced\b[\s\S]{0,220}\btoday\s+in\s+albany\b|'
        r'\btoday\s+in\s+albany\b[\s\S]{0,160}\b(?:'
        r'\#?nyleg\b|\#?nypol\b|statehouse\s+sunshine'
        r')\b|'
        r'\b(?:\#?nyleg\b|\#?nypol\b|statehouse\s+sunshine)\b'
        r'[\s\S]{0,160}\btoday\s+in\s+albany\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    return True


def _albany_capitol_file_photo_stock_caption(haystack: str) -> bool:
    """True when Albany appears only via a State Capitol stock / file photo caption."""
    return bool(
        re.search(
            r"""
            (?:
                file\s+photo[\s\S]{0,160}(?:new\s+york\s+)?state\s+capitol[\s\S]{0,60}\balbany\b
              | (?:new\s+york\s+)?state\s+capitol\s*,\s*albany\b
              | (?:new\s+york\s+)?state\s+capitol\s+in\s+albany\b
              # Statewide Medicaid / agency wires caption State Street government
              # buildings instead of the Capitol dome.
              | file\s+photo[\s\S]{0,160}(?:state\s+)?government\s+buildings?
                [\s\S]{0,80}state\s+street[\s\S]{0,40}\balbany\b
              | (?:state\s+)?government\s+buildings?\s+on\s+state\s+street\s+in\s+albany\b
            )
            """,
            haystack,
            flags=re.IGNORECASE | re.VERBOSE,
        )
    )


def _albany_capitol_file_photo_local_rescue(haystack: str) -> bool:
    """True when Cap Region civic anchors rescue a Capitol file-photo wire."""
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return True
    return bool(
        re.search(
            r"""
            (?:
                albany\s+common\s+council\b
              | albany['\u2019]?s\s+common\s+council\b
              | common\s+council[\s\S]{0,80}\balbany\b
              | \balbany\b[\s\S]{0,80}common\s+council\b
              | albany\s+mayor\b
              | city\s+of\s+albany\b
              | \#albanyny\b
              | \#albany_ny\b
              | albany\s+county\b
            )
            """,
            haystack,
            flags=re.IGNORECASE | re.VERBOSE,
        )
    )


def _hochul_albany_capitol_file_photo_conflict(haystack: str) -> bool:
    """True when Hochul×Albany is only a State Capitol file photo on a statewide bill.

    Pharmacy / PBM / "push Hochul to sign bill" wires, rural suicide-
    prevention / post-veto budget cards, statewide vaccine-provider
    liability cards, statewide online-platform search-warrant deadline
    cards, and Traveling With Dignity / adult-changing-table signing cards
    caption ``File photo: New York State Capitol, Albany`` without Cap
    Region place news. The bare ``hochul … albany`` strong cue otherwise keeps.
    Plaza / Common Council / wire-local rescues still keep — do not treat the
    Capitol stock caption itself as a rescue.
    """
    if not re.search(r'\bhochul\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not _albany_capitol_file_photo_stock_caption(haystack):
        return False
    if not re.search(
        r"""
        (?:
            \bpharmac(?:y|ies)\b
          | prescription\s+drug
          | drug\s+(?:middleman|benefits?)
          | \bpbm\b
          | push(?:es|ing)?\s+hochul\s+to\s+sign
          | sign\s+bill
          | waiting\s+on\s+gov(?:ernor)?\b
          | patient\s+access\s+to\s+pharmacy
          | suicide\s+prevention
          | rural\s+suicide
          | vetoed\s+a\s+bill
          | \bvaccin(?:e|ates?|ating|ation)\b
          | liability\s+protections?
          | providers?\s+who\s+vaccinat
          | search\s+warrants?
          | online\s+platforms?
          | 72[-\s]?hour\s+deadline
          | covered\s+online\s+platforms?
          | traveling\s+with\s+dignity\b
          | dignity\s+act\b
          | adult[-\s]?sized\s+changing\s+tables?\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return not _albany_capitol_file_photo_local_rescue(haystack)


def _albany_capitol_file_photo_medicaid_conflict(haystack: str) -> bool:
    """True when Albany is only a Capitol file photo on a statewide Medicaid wire.

    CDPAP / managed-care / Health Department / social adult day care payment
    cards caption ``File photo: The New York State Capitol in Albany`` or
    State Street government buildings without Cap Region place news.
    ``albany_with_ny_context`` otherwise keeps via New York + Capitol.
    Plaza / Common Council / wire-local rescues still keep.
    """
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not _albany_capitol_file_photo_stock_caption(haystack):
        return False
    if not re.search(
        r"""
        (?:
            \bcdpap\b
          | consumer\s+directed\s+personal\s+assistance
          | \bmedicaid\b
          | health\s+department
          | managed\s+care
          | fiscal\s+intermediaries?
          | social\s+adult\s+day\s+care\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return not _albany_capitol_file_photo_local_rescue(haystack)


def _albany_capitol_file_photo_law_enforcement_conflict(haystack: str) -> bool:
    """True when Albany is only a Capitol file photo on statewide LE grant wires.

    DCJS / technology-grant cards caption ``File photo: The New York State
    Capitol in Albany`` on statewide awards to local law enforcement agencies
    outside New York City without Cap Region place news. Plaza / Common
    Council / wire-local rescues still keep.
    """
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not _albany_capitol_file_photo_stock_caption(haystack):
        return False
    if not re.search(
        r"""
        (?:
            law\s+enforcement\s+agencies?\b
          | law\s+enforcement\s+technology\b
          | local\s+law\s+enforcement\b
          | awards?\s+\$[\d.,]+\s+million\b[\s\S]{0,120}\blaw\s+enforcement\b
          | \blaw\s+enforcement\b[\s\S]{0,120}awards?\s+\$[\d.,]+\s+million\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return not _albany_capitol_file_photo_local_rescue(haystack)


def _albany_capitol_file_photo_senate_leadership_conflict(haystack: str) -> bool:
    """True when a Capitol-in-Albany photo captions statewide Senate politics.

    NYC / DSA chamber-leadership cards stamp ``New York State Capitol in
    Albany`` under Salazar / Mayer / Mamdani State Senate leadership copy
    without Cap Region place news. Plaza / Common Council / wire-local
    rescues still keep.
    """
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not _albany_capitol_file_photo_stock_caption(haystack):
        return False
    if not re.search(
        r"""
        (?:
            senate\s+majority\s+leader\b
          | state\s+senate\s+leadership\b
          | elevate\b[\s\S]{0,120}\b(?:state\s+)?senat(?:e|or)\b
          | \b(?:state\s+)?senat(?:e|or)\b[\s\S]{0,120}\belevate\b
          | \bmamdani\b[\s\S]{0,200}\b(?:
                \bdsa\b|democratic\s+socialists?|state\s+senat
              )\b
          | \b(?:\bdsa\b|democratic\s+socialists?)\b[\s\S]{0,200}\bmamdani\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return not _albany_capitol_file_photo_local_rescue(haystack)


def _hochul_albany_signature_season_conflict(haystack: str) -> bool:
    """True when Hochul×Albany is only statewide bill-signing / PFAS lobbying.

    Riverkeeper / advocacy cards stamp ``signature season in #Albany`` with
    Hochul deadlines on statewide PFAS / drinking-water bills without Cap
    Region place news. The bare ``hochul … albany`` strong cue otherwise keeps.
    Plaza / Common Council / wire-local rescues still keep.
    """
    if not re.search(r'\bhochul\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r"""
        (?:
            signature\s+season\b
          | \bpfas\b
          | forever\s+chemicals?\b
          | protect\s+ny(?:['\u2019]?s)?\s+(?:drinking\s+)?water\b
          | drinking\s+water\b[\s\S]{0,80}\bpfas\b
          | \bpfas\b[\s\S]{0,80}drinking\s+water\b
          | has\s+until\s+\w+\s+\d{1,2}\s+to\s+sign\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            albany\s+common\s+council\b
          | albany['\u2019]?s\s+common\s+council\b
          | common\s+council[\s\S]{0,80}\balbany\b
          | \balbany\b[\s\S]{0,80}common\s+council\b
          | albany\s+mayor\b
          | city\s+of\s+albany\b
          | \#albanyny\b
          | \#albany_ny\b
          | albany\s+county\b
          | madison\s+theat(?:re|er)\b
          | empire\s+state\s+plaza\b
          | \blark\s+street\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _rensselaer_county_remote_conflict(haystack: str) -> bool:
    """True when Rensselaer County tagging wraps remote LI/NYC crime copy.

    EventMonitor / syndication cards stamp ``#RensselaerCountyNY`` on Nassau /
    Manhattan crime blotters without Cap Region place news. Real Rensselaer
    County local copy still keeps.
    """
    if not re.search(
        r'\#rensselaercountyny\b|rensselaer\s+county',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if not re.search(r'\bnassau\b', haystack, flags=re.IGNORECASE):
        return False
    # Require a remote LI/NYC marker so Town of Nassau (Rensselaer County)
    # blotters are not gated by the bare place name alone.
    if not re.search(
        r"""
        (?:
            \bmanhattan\b
          | \blong\s+island\b
          | \bsuffolk\b
          | nassau\s+county\b
          | zelle\s+scam\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if re.search(
        r"""
        (?:
            \btroy\b
          | \balbany\b
          | capital\s+(?:region|district)\b
          | east\s+greenbush\b
          | \bhoosick\b
          | \bschaghticoke\b
          | \bnassau\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
          | town\s+of\s+nassau\b
          | \#albanyny\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _albany_wire_statewide_energy_conflict(haystack: str) -> bool:
    """True when an Albany dateline fronts statewide energy / gas-rule copy.

    Advocacy cards stamp ``ALBANY, NY —`` on the statewide 100-foot rule /
    utility natural-gas expansion / energy-bill savings wires without Cap
    Region place news. Plaza / Common Council / wire-local rescues still keep.
    """
    if not re.search(
        r'\balbany,?\s*(?:n\.?\s*y\.?|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if not re.search(
        r"""
        (?:
            100[-\s]?foot\s+rule\b
          | hundred[-\s]?foot\s+rule\b
          | natural\s+gas\s+(?:system|pipelines?|customers?)\b
          | utility\s+natural\s+gas\b
          | gas\s+customers?\b[\s\S]{0,120}\b(?:energy\s+bills?|million)\b
          | energy\s+bills?\b[\s\S]{0,120}\b(?:gas\s+customers?|million)\b
          | expansion\s+of\s+(?:the\s+)?(?:utility\s+)?(?:natural\s+)?gas\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    # Wire-local rescues only — ``_ALBANY_LOCAL_RESCUE`` includes the Albany, NY
    # dateline itself and would never let this gate fire.
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return False
    return True


def _albany_wire_statewide_hochul_policy_conflict(haystack: str) -> bool:
    """True when an Albany dateline fronts statewide Hochul policy copy.

    Cards stamp ``ALBANY, N.Y.`` / ``ALBANY, NEW YORK`` / ``ALBANY –`` on One
    Fair Price Act vetoes, statewide data-center energy op-eds, veterans
    home-care bill signings, Hochul×AOC/Schumer endorsement wires, stalking /
    domestic-violence protection packages, and statewide period-product mandates
    without Cap Region place news. Plaza / Lark Street / wire-local rescues
    still keep — do not use ``_ALBANY_LOCAL_RESCUE`` (it matches the dateline).
    Malta / GlobalFoundries / Clifton Park anchors keep real Cap Region
    data-center copy.
    """
    if not re.search(
        r"""
        (?:
            \balbany,?\s*(?:n\.?\s*y\.?|new\s+york)\b
          | \balbany\s*[–—\-:]\s*(?:gov(?:ernor)?\s+)?(?:kathy\s+)?hochul\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if not re.search(r'\bhochul\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r"""
        (?:
            one\s+fair\s+price\b
          | fair\s+price\s+act\b
          | data\s+centers?\b
          | veterans?['\u2019]?\s+home\s+care\b
          | department\s+of\s+veterans?\b
          | endors(?:es|ed|ing)\b[\s\S]{0,160}\b(?:
                \baoc\b|ocasio[-\s]?cortez|schumer
            )\b
          | \b(?:\baoc\b|ocasio[-\s]?cortez|schumer)\b[\s\S]{0,160}
            endors(?:es|ed|ing)\b
          | \bstalking\b
          | domestic\s+violence\b
          | period\s+products?\b
          | menstrual\s+products?\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            \bmalta\b
          | clifton\s+park\b
          | \bglobalfoundries\b
          | \blark\s+street\b
          | empire\s+state\s+plaza
          | albany\s+common\s+council\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _albany_wire_statewide_measles_conflict(haystack: str) -> bool:
    """True when Albany is only an HQ dateline for statewide measles wires.

    Aggregator cards stamp ``Albany, Dec …`` / ``ALBANY, N.Y.`` on New York
    measles outbreak / state-health case counts without Cap Region place news.
    Capital Region measles dashboard copy and civic / plaza rescues still keep.
    """
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'\bmeasles\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r"""
        (?:
            measles\s+outbreak\b
          | measles\s+cases?\b
          | state\s+health\s+department\b[\s\S]{0,120}\bmeasles\b
          | \bmeasles\b[\s\S]{0,120}state\s+health\s+department\b
          | new\s+york['\u2019]?s?\s+measles\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            capital\s+(?:region|district)\b
          | \#albanyny\b
          | albany\s+common\s+council\b
          | empire\s+state\s+plaza
          | \blark\s+street\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _albany_wire_statewide_pardon_conflict(haystack: str) -> bool:
    """True when Albany is only an HQ dateline for statewide Hochul pardon wires.

    Aggregator cards stamp ``Albany, Dec …`` / ``ALBANY, N.Y.`` on New York
    governor / Hochul celebrity or statewide pardon copy without Cap Region
    place news. The bare ``albany … hochul`` strong cue otherwise keeps.
    Plaza / Lark Street / wire-local / Common Council rescues still keep.
    """
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'\bpardon(?:s|ed|ing)?\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r"""
        (?:
            \bhochul\b
          | (?:new\s+york\s+)?governor\s+pardons?\b
          | governor\s+(?:kathy\s+)?hochul\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            capital\s+(?:region|district)\b
          | \#albanyny\b
          | albany\s+common\s+council\b
          | empire\s+state\s+plaza
          | \blark\s+street\b
          | albany\s+county\b
          | city\s+of\s+albany\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _albany_wire_statewide_journalism_tax_conflict(haystack: str) -> bool:
    """True when an Albany dateline fronts statewide journalism tax-credit copy.

    Coalition / Empire Report cards stamp ``ALBANY, N.Y.`` on New York's
    journalism / local-news tax credit without Cap Region place news. Plaza /
    Lark Street / wire-local rescues still keep.
    """
    if not re.search(
        r'\balbany,?\s*(?:n\.?\s*y\.?|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if not re.search(
        r"""
        (?:
            journalism\s+tax\s+credit\b
          | local\s+news\s+tax\s+credit\b
          | local\s+news\s+organizations?\b[\s\S]{0,120}tax\s+credit\b
          | tax\s+credit\b[\s\S]{0,120}local\s+(?:news|journalism)\b
          | empire\s+state\s+local\s+news\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            \blark\s+street\b
          | empire\s+state\s+plaza
          | albany\s+common\s+council\b
          | capital\s+(?:region|district)\b
          | \#albanyny\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _albany_wire_statewide_fishing_conflict(haystack: str) -> bool:
    """True when an Albany dateline fronts statewide DEC fishing-rule wires.

    Aggregator cards stamp ``ALBANY, N.Y.`` (often with a Troy Record masthead)
    on statewide walleye / northern-pike / freshwater fishing regulations
    without Cap Region place news. Plaza / downtown Troy / wire-local rescues
    still keep.
    """
    if not re.search(
        r'\balbany,?\s*(?:n\.?\s*y\.?|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if not re.search(
        r"""
        (?:
            freshwater\s+fishing\b
          | fishing\s+rules?\b
          | fishing\s+regulations?\b
          | \bwalleye\b
          | northern\s+pike\b
          | department\s+of\s+environmental\s+conservation\b
          | \bdec\b[\s\S]{0,80}(?:fishing|walleye|pike)\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            downtown\s+troy\b
          | \btroy\s*,?\s*(?:ny|n\.y\.)\b
          | \blark\s+street\b
          | empire\s+state\s+plaza
          | albany\s+common\s+council\b
          | capital\s+(?:region|district)\b
          | \#albanyny\b
          | \#troyny\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _times_union_statewide_upstate_conflict(haystack: str) -> bool:
    """True when Times Union is only cited on statewide upstate refugee copy.

    Advocacy cards keep via bare ``Times Union`` when the body is statewide
    refugee resettlement / upstate-cities population growth with no Cap Region
    place news. Scrub the masthead; Cap Region anchors still rescue.
    """
    if not _TIMES_UNION_TOKEN.search(haystack):
        return False
    if not re.search(
        r"""
        (?:
            refugees?\b[\s\S]{0,120}upstate\b
          | upstate\b[\s\S]{0,120}refugees?\b
          | refugees?\b[\s\S]{0,80}(?:upstate\s+)?(?:cities|counties)\b
          | population\s+growth\b[\s\S]{0,80}upstate\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    scrubbed = _TIMES_UNION_TOKEN.sub(' ', haystack)
    if _TIMES_UNION_CAP_REGION_RESCUE.search(scrubbed):
        return False
    if _ALBANY_LOCAL_RESCUE.search(scrubbed) or _ALBANY_WIRE_LOCAL_RESCUE.search(scrubbed):
        return False
    return True


# WRGB / CBS 6 AppView cards append a station "about" blurb that stamps
# ``Albany, New York and nearby towns`` under statewide wires.
_WRGB_ABOUT_BOILERPLATE = re.compile(
    r"""
    wrgb\s+cbs\s*6\s+provides\s+local\s+news
    [\s\S]{0,320}?
    albany,\s*new\s+york\s+and\s+nearby\s+towns
    """,
    re.IGNORECASE | re.VERBOSE,
)

_CBS6_ALBANY_URL = re.compile(
    r'(?:https?://\S*)?cbs6albany\.com\S*',
    re.IGNORECASE,
)


def _wrgb_about_boilerplate_only_albany_conflict(haystack: str) -> bool:
    """True when Albany is only WRGB station boilerplate under a statewide wire.

    Senate / Hinchey search-warrant cards link ``cbs6albany.com`` and inherit
    the WRGB about-blurb ``… for Albany, New York and nearby towns``, which
    otherwise fires the ``Albany, New York`` strong cue. After scrubbing the
    blurb and cbs6albany URLs, Cap Region civic / strong anchors still keep.
    """
    if not _WRGB_ABOUT_BOILERPLATE.search(haystack):
        return False
    scrubbed = _WRGB_ABOUT_BOILERPLATE.sub(' ', haystack)
    scrubbed = _CBS6_ALBANY_URL.sub(' ', scrubbed)
    if _TIMES_UNION_CAP_REGION_RESCUE.search(scrubbed):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(scrubbed) or _ALBANY_LOCAL_RESCUE.search(scrubbed):
        return False
    if _STRONG_POSITIVE.search(scrubbed):
        return False
    return True


def _albany_officials_statewide_energy_conflict(haystack: str) -> bool:
    """True when ``Albany officials`` fronts statewide energy / NYISO copy.

    Advocacy cards stamp ``Albany officials`` on NYISO / Energy Crossroads /
    State Senate and Assembly electric-cost wires without Cap Region place
    news. ``albany_with_ny_context`` otherwise keeps via New York + Albany.
    Plaza / Common Council / wire-local rescues still keep — City of Albany
    utility copy with those anchors is Cap Region.
    """
    if not re.search(r'\balbany\s+officials?\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r"""
        (?:
            \bnyiso\b
          | energy\s+crossroads\b
          | (?:new\s+york\s+)?state\s+senate\s+and\s+assembly\b
          | fossil\s+fuels?\b[\s\S]{0,160}\b(?:
                timeline|transition|statewide|lawmakers?
              )\b
          | lawmakers?\b[\s\S]{0,160}\bfossil\s+fuels?\b
          | electric\s+(?:costs?|bills?)\b[\s\S]{0,200}\b(?:
                (?:new\s+york\s+)?state\s+senate
              | assembly\b
              | \bnyiso\b
              | fossil\s+fuels?
              | mid[-\s]?term\s+elections?
            )\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    return True


# Aggregator ``Troy Times Tribune`` masthead — not Cap Region place news.
_TROY_TIMES_TRIBUNE = re.compile(
    r'\btroy\s+times\s+tribune\b',
    re.IGNORECASE,
)

_TROY_TIMES_TRIBUNE_RESCUE = re.compile(
    r"""
    (?:
        \btroy\b
      | \brensselaer\b
      | capital\s+(?:region|district)\b
      | \#troy(?:ny|_ny)?\b
      | \#rensselaer(?:ny|_ny)?\b
      | empire\s+state\s+plaza
      | \blark\s+street\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _troy_times_tribune_attribution_conflict(haystack: str) -> bool:
    """True when Troy appears only as a ``Troy Times Tribune`` masthead.

    Phishing / wire aggregators attribute statewide ``New York man`` cards to
    a ``Troy Times Tribune`` byline without Cap Region place news. Scrub the
    masthead; other Troy / Rensselaer / Capital Region anchors still rescue.
    """
    if not _TROY_TIMES_TRIBUNE.search(haystack):
        return False
    scrubbed = _TROY_TIMES_TRIBUNE.sub(' ', haystack)
    if _TROY_TIMES_TRIBUNE_RESCUE.search(scrubbed):
        return False
    if _STRONG_POSITIVE.search(scrubbed):
        return False
    return True


def _albany_wire_statewide_bridges_conflict(haystack: str) -> bool:
    """True when Albany is only an HQ dateline for statewide bridge rankings.

    Rebuild New York Now / "bridge conditions" cards stamp ``ALBANY, N.Y.`` on
    statewide infrastructure rankings without Cap Region place news. Local
    bridge closures and civic / plaza rescues still keep.
    """
    if not re.search(
        r'\balbany,?\s*(?:n\.?\s*y\.?|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if not re.search(
        r"""
        (?:
            bridge\s+conditions?\b
          | ranks?\s+among\s+the\s+worst\b[\s\S]{0,100}\bbridges?\b
          | bridges?\b[\s\S]{0,100}ranks?\s+among\s+the\s+worst\b
          | rebuild\s+new\s+york\s+now\b
          | region-by-region\s+analysis\b[\s\S]{0,120}\bbridges?\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    # Cap Region local bridge incident / closure copy still keeps.
    if re.search(
        r"""
        (?:
            \b(?:route|rt\.?|i-?)\s*\d+\b[\s\S]{0,80}\bbridge\b
          | bridge\s+(?:closed|closure|repair|reopens?)\b
          | \b(?:troy|watervliet|cohoes|green\s+island|castleton)\b
            [\s\S]{0,80}\bbridge\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _hochul_albany_statewide_conflict(haystack: str) -> bool:
    """True when Hochul×Albany is only a statewide emergency / measles HQ wire.

    Daily Gazette / wire cards stamp ``ALBANY — Gov. Kathy Hochul`` on statewide
    measles / emergency-order extensions without Cap Region place news. Capital
    Region measles dashboard copy and civic / plaza rescues still keep.
    """
    if not re.search(r'\bhochul\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r"""
        (?:
            statewide\s+emergency\s+order\b
          | extends?\s+(?:a\s+)?statewide\s+emergency\b
          | measles\s+emergency\s+order\b
          | emergency\s+order\b[\s\S]{0,100}\bmeasles\b
          | \bmeasles\b[\s\S]{0,100}emergency\s+order\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    return True


def _albany_wire_stewart_cousins_conflict(haystack: str) -> bool:
    """True when Albany is only capital venue for Stewart-Cousins death wires.

    Out-of-market / AP cards stamp ALBANY, N.Y. (or bare Albany) on statewide
    Senate Majority Leader obituaries without Cap Region place news. Times
    Union / NEWS10 / plaza / Lark Street rescues still keep local coverage.
    """
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'\bstewart-?cousins\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r'\b(?:dies?|died|dead|death|obituar|mourn(?:s|ed|ing|ers)?|'
        r'rest\s+in\s+(?:power|peace)|rip)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            times\s+union\b
          | \bnews10\b
          | \bwten\b
          | \bwrgb\b
          | capital\s+(?:region|district)\b
          | \#albanyny\b
          | albany\s+common\s+council\b
          | albany\s+mayor\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _albany_oregon_public_library_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Albany Public Library refers to Oregon's Albany, not Cap Region.

    Cap Region APL event copy often omits ``, NY``, so the strong positive stays.
    Oregon civic handles (``*oregon*`` / Linn County Dems) and Oregon place /
    domain cues drop the Oregon namesake without weakening NY APL keeps.
    """
    if not re.search(r'albany\s+public\s+library\b', haystack, flags=re.IGNORECASE):
        return False
    # Explicit Cap Region / NY rescue (street, city qualifier, Cap Region cues).
    if re.search(
        r"""
        (?:
            albany\s+public\s+library[\s\S]{0,40},\s*(?:ny|n\.y\.)\b
          | albany\s+public\s+library[\s\S]{0,80}(?:
                washington\s+ave|pine\s+hills|delaware\s+ave|\#albanyny\b|
                capital\s+(?:region|district)\b
              )
          | (?:
                washington\s+ave|pine\s+hills|delaware\s+ave|\#albanyny\b|
                capital\s+(?:region|district)\b|albany,\s*ny\b
              )[\s\S]{0,80}albany\s+public\s+library
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    handle = (author_handle or '').strip().lower()
    if re.search(r'oregon|linnco|linncounty|\.or\b', handle):
        return True
    if re.search(
        r"""
        (?:
            \boregon\b|\#oregon\b|\#or\b|\(\s*or\s*\)|
            albany\s*,\s*or\b|albany\s+oregon\b|
            linn\s+county|linncodems|\.oregonlive\.|
            mid[- ]?willamette|corvallis|greater\s+albany
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return True
    return False


def _price_chopper_offregion_conflict(haystack: str) -> bool:
    """True when Price Chopper / Market 32 news is an off-Cap-Region store.

    Golub HQ / circular wires keep via the bare grocery strong positive, but
    Utica / Syracuse / Buffalo / Rochester store blotters are Central /
    Western NY, Kansas City (KC area / #believeinKC / Cosentino's) Price
    Chopper petition and gift-card blotters are Midwest, and Phillipsburg NJ
    corridor traffic posts are off-region. Cap Region place rescues still keep
    multi-store or HQ cards.
    """
    if not re.search(
        r'(?<!vincent\s)price\s+chopper\b|\bmarket\s*32\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if not re.search(
        r"""
        (?:
            \b(?:
                utica|syracuse|rochester|buffalo|binghamton|watertown|
                ithaca|elmira|oswego|jamestown|auburn|
                kansas\s+city|kc\s+area|phillipsburg
            )\b
          | \#believeinkc\b
          | \bcosentino
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            capital\s+(?:region|district)\b
          | \bschenectady\b
          | \bcolonie\b
          | \bguilderland\b
          | \bniskayuna\b
          | \blatham\b
          | \bcohoes\b
          | \bwatervliet\b
          | \btroy\b
          | clifton\s+park\b
          | \bmalta\b
          | \brotterdam\b
          | east\s+greenbush\b
          | \bdelmar\b
          | \#albanyny\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _tonko_seec_national_conflict(haystack: str) -> bool:
    """True when Tonko is only a national SEEC co-chair roster name-drop.

    House Sustainable Energy and Environment Coalition press releases list
    Paul Tonko among co-chairs under a Washington, D.C. dateline while the
    card is about another member or national legislation. Cap Region place /
    civic rescues still keep local Tonko appearances.
    """
    if not re.search(r'\b(?:paul\s+)?tonko\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r'\bseec\b|sustainable\s+energy\s+and\s+environment\s+coalition\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if not re.search(
        r"""
        (?:
            washington,?\s*d\.?c\.?
          | co-?chairs?\s+reps?\.?
          | house\s+sustainable\s+energy
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            \bschenectady\b
          | \btroy\b
          | capital\s+(?:region|district)\b
          | \#albanyny\b
          | albany\s+common\s+council\b
          | empire\s+state\s+plaza
          | \bamsterdam\b
          | \bscotia\b
          | \brotterdam\b
          | \bniskayuna\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _albany_buffalo_to_albany_remote_conflict(haystack: str) -> bool:
    """True when 'Buffalo to Albany' is a statewide span about WNY/CNY news.

    Syracuse / Western NY ICE and similar cards use "Democrats from Buffalo to
    Albany" as a statewide political span while the story is off Cap Region.
    Cap Region destination travel and civic rescues still keep; the opposite
    direction ("from Albany to Buffalo" Erie Canal) does not match.
    """
    if not re.search(r'(?:from\s+)?buffalo\s+to\s+albany\b', haystack, flags=re.IGNORECASE):
        return False
    political_span = re.search(
        r'\b(?:democrats?|republicans?|voters?|lawmakers?|officials?|'
        r'new\s+yorkers?)\s+from\s+buffalo\s+to\s+albany\b',
        haystack,
        flags=re.IGNORECASE,
    )
    remote = re.search(
        r'\bsyracuse\b|\bwestern\s+ny\b|\brochester\b|\bniagara\b|\bcanisius\b',
        haystack,
        flags=re.IGNORECASE,
    )
    if not political_span and not remote:
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    return True


def _hochul_albany_nyc_mta_conflict(haystack: str) -> bool:
    """True when Hochul×Albany co-occurrence is NYC MTA / mayoral / Manhattan copy.

    Bare ``hochul … albany`` is a strong Cap Region civic cue, but Streetsblog
    / MTA / Mamdani cards that mention an Albany watchdog while covering NYC
    bus budgets must drop. Carnegie Hall / Manhattan inauguration fundraisers
    that only mention leaving Albany behind are likewise NYC-metro. Cap Region
    civic rescues still keep.
    """
    if not re.search(r'\bhochul\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r"""
        (?:
            \bmta\b
          | \bmamdani\b
          | streetsblog\s+new\s+york
          | bus\s+operating\s+funds?\b
          | holding\s+(?:the\s+)?(?:\$?\d|\bmta\b)
          | carnegie\s+hall\b
          | inauguration\b[\s\S]{0,100}\bmanhattan\b
          | \bmanhattan\b[\s\S]{0,100}inauguration\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    return True


def _christian_brothers_wny_conflict(haystack: str) -> bool:
    """True when Christian Brothers Academy is Monsignor Martin / WNY sports.

    Cap Region CBA (Section 2) is a strong local token, but Buffalo Monsignor Martin
    league copy about Canisius vs CBA is Western NY. Albany / Colonie / Section 2 /
    Capital Region anchors still rescue.
    """
    if not re.search(r'christian\s+brothers\s+academy\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'monsignor\s+martin\b', haystack, flags=re.IGNORECASE):
        return False
    if re.search(
        r'(?:'
        r'christian\s+brothers\s+academy\s*,?\s*(?:albany|ny|n\.y\.)\b|'
        r'\balbany\b|\bcolonie\b|\bsection\s+2\b|'
        r'capital\s+(?:region|district)\b|\#albanyny\b'
        r')',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _albany_statewide_multi_metro_hiring_conflict(haystack: str) -> bool:
    """True when Albany is only one stop on a statewide multi-metro hiring list.

    Statewide DOH / workforce cards list nurses or open positions in Syracuse,
    Albany, Central Islip, New Rochelle, and New York City (or similar remote
    metros) without Cap Region place news. ``albany_with_ny_context`` otherwise
    keeps via New York-licensed + Albany. Plaza / Lark Street / Common Council /
    Capital Region rescues still keep real Cap Region hiring copy.
    """
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    remote_metros = (
        r'syracuse',
        r'rochester',
        r'buffalo',
        r'central\s+islip',
        r'new\s+rochelle',
        r'new\s+york\s+city',
        r'\bnyc\b',
        r'binghamton',
        r'\butica\b',
        r'watertown',
    )
    remote_hits = sum(
        1 for pattern in remote_metros if re.search(pattern, haystack, flags=re.IGNORECASE)
    )
    if remote_hits < 2:
        return False
    if not re.search(
        r"""
        (?:
            nurses?
          | nursing\s+home\s+surveyors?
          | complaint\s+investigators?
          | open\s+positions?
          | looking\s+for\b[\s\S]{0,120}\b(?:nurses?|rns?|positions?)
          | hiring\b
          | workforce\b
          | licensed\s+registered\s+nurses?
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            albany\s+common\s+council\b
          | albany['\u2019]?s\s+common\s+council\b
          | albany\s+county\b
          | city\s+of\s+albany\b
          | \#albanyny\b
          | empire\s+state\s+plaza
          | \blark\s+street\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _albany_statewide_multi_metro_events_conflict(haystack: str) -> bool:
    """True when Albany is only one stop on a statewide NYE / fireworks roundup.

    Democrat and Chronicle-style ``events near you`` cards list NYC, Buffalo,
    Rochester, Syracuse, and Albany fireworks / ball drops without Cap Region
    place news. ``albany_with_ny_context`` otherwise keeps via New York + Albany.
    First Night / Empire State Plaza / Capital Region rescues still keep.
    """
    if not re.search(r'\balbany\b', haystack, flags=re.IGNORECASE):
        return False
    remote_metros = (
        r'syracuse',
        r'rochester',
        r'buffalo',
        r'new\s+york\s+city',
        r'\bnyc\b',
        r'binghamton',
        r'\butica\b',
        r'watertown',
        r'central\s+islip',
        r'new\s+rochelle',
    )
    remote_hits = sum(
        1 for pattern in remote_metros if re.search(pattern, haystack, flags=re.IGNORECASE)
    )
    if remote_hits < 2:
        return False
    if not re.search(
        r"""
        (?:
            new\s+year['\u2019]?s?\s+eve\b
          | \bnye\b
          | fireworks?
          | ball\s+drops?
          | events\s+near\s+you\b
          | celebrations?\s+in\b[\s\S]{0,120}\balbany\b
          | where\s+to\s+celebrate\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return False
    if re.search(
        r"""
        (?:
            albany\s+common\s+council\b
          | albany['\u2019]?s\s+common\s+council\b
          | albany\s+county\b
          | city\s+of\s+albany\b
          | \#albanyny\b
          | empire\s+state\s+plaza
          | first\s+night[\s\S]{0,40}\balbany\b
          | albany[\s\S]{0,40}first\s+night\b
          | capital\s+(?:region|district)\b
          | \blark\s+street\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _schenectady_nyc_borough_crime_conflict(haystack: str) -> bool:
    """True when Schenectady is only the catch spot for NYC-borough crime copy.

    National crime blogs lead on Queens / Brooklyn shootings and mention
    Schenectady solely as where the suspect was later caught. Entity-local
    Schenectady would otherwise keep. Real Schenectady PD / victim / Cap Region
    crime copy still keeps.
    """
    if not re.search(r'\bschenectady\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r'\b(?:queens|brooklyn|manhattan|bronx|staten\s+island)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if not re.search(
        r"""
        (?:
            shooting
          | murder
          | homicide
          | stabbing
          | fatal\s+(?:attack|shooting|stabbing)
          | christmas\s+morning\s+(?:attack|shooting)
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    catch_frame = re.search(
        r"""
        (?:
            (?:caught|arrest(?:ed)?|apprehended|captured)
            [\s\S]{0,60}\bschenectady\b
          | \bschenectady\b[\s\S]{0,60}
            (?:caught|arrest(?:ed)?|apprehended|captured)
          | arrest\s+in\s+fatal\s+queens
          | new\s+york\s+city\s+police[\s\S]{0,120}\bschenectady\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    )
    if catch_frame is None:
        return False
    if re.search(
        r"""
        (?:
            schenectady\s*,?\s*(?:ny|n\.y\.|new\s+york)\b
          | schenectady\s+county\b
          | city\s+of\s+schenectady\b
          | schenectady\s+(?:police|pd|detectives?)\b
          | \#schenectadyny\b
          | capital\s+(?:region|district)\b
          | \#albanyny\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return True


def _albany_hashtag_only(haystack: str) -> bool:
    """True when Albany appears only as ``#albany``, not as a word or ``#albanyny``."""
    if not re.search(r'\#albany\b', haystack, flags=re.IGNORECASE):
        return False
    # Strip bare ``#albany`` (not ``#albanyny`` / ``#albany_ny``) and see if any
    # Albany token remains.
    stripped = re.sub(r'\#albany\b', ' ', haystack, flags=re.IGNORECASE)
    leftover = re.search(
        r'\balbany\b|\#albanyny\b|\#albany_ny\b',
        stripped,
        flags=re.IGNORECASE,
    )
    return leftover is None


def _albany_usny_imprint_conflict(haystack: str) -> bool:
    """True when Albany is only a bibliographic imprint, not Cap Region news.

    Library / plate cards stamp ``Albany, University of the State of New York,
    1918`` (publisher place) under statewide flora / archive copy. Cap Region
    civic / place rescues still keep real Albany news.
    """
    if not re.search(
        r'\balbany\s*[,:]\s*university\s+of\s+the\s+state\s+of\s+new\s+york\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    scrubbed = re.sub(
        r'\balbany\s*[,:]\s*university\s+of\s+the\s+state\s+of\s+new\s+york\b'
        r'(?:\s*,?\s*\d{4})?',
        ' ',
        haystack,
        flags=re.IGNORECASE,
    )
    if _ALBANY_LOCAL_RESCUE.search(scrubbed) or _ALBANY_WIRE_LOCAL_RESCUE.search(scrubbed):
        return False
    if _TIMES_UNION_CAP_REGION_RESCUE.search(scrubbed):
        return False
    if _STRONG_POSITIVE.search(scrubbed):
        return False
    return True


def _columbia_county_albany_rensselaer_conflict(haystack: str) -> bool:
    """True when Columbia County cards only cite Albany-Rensselaer as a stop.

    Mid-Hudson Hudson / Columbia County Amtrak station bots list trains ``to
    Albany-Rensselaer``; the hyphenated station name unlocks multi_local via
    albany + rensselaer without Cap Region place news. Cap Region rescues
    beyond the station destination still keep.
    """
    if not re.search(r'\bcolumbia\s+county\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'\balbany[\s\-–—]+rensselaer\b', haystack, flags=re.IGNORECASE):
        return False
    scrubbed = re.sub(
        r'\balbany[\s\-–—]+rensselaer\b',
        ' ',
        haystack,
        flags=re.IGNORECASE,
    )
    if _ALBANY_LOCAL_RESCUE.search(scrubbed) or _ALBANY_WIRE_LOCAL_RESCUE.search(scrubbed):
        return False
    if _TIMES_UNION_CAP_REGION_RESCUE.search(scrubbed):
        return False
    if _STRONG_POSITIVE.search(scrubbed):
        return False
    return True


def _albany_international_equity_conflict(haystack: str) -> bool:
    """True when Albany International is the AIN materials ticker, not ALB airport.

    Equity-research cards ("Albany International price target raised … at
    Truist" / TheFly) match the bare ``albany international`` airport cue.
    Aviation copy (airport / KALB / flight / runway / terminal) still keeps.
    """
    if not re.search(r'\balbany\s+international\b', haystack, flags=re.IGNORECASE):
        return False
    if re.search(
        r"""
        (?:
            albany\s+international\s+airport\b
          | \bkalb\b
          | \b(?:flight|flights|runway|terminal|taxiway|depart(?:ure|ing|ed)?|
                land(?:ing|ed)?|touched\s+down|gate\s+[a-z]?\d+)\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return (
        re.search(
            r"""
            (?:
                price\s+target
              | analyst\s+(?:raises?|cuts?|upgrades?|downgrades?)
              | (?:raises?|cuts?|upgrades?|downgrades?)\s+(?:.*\s)?price\s+target
              | \bthefly\b
              | \btruist\b
              | \bequity\s+research\b
              | \b(?:nyse|nasdaq)\b[\s:]*ain\b
              | \bain\b[\s:]*(?:nyse|nasdaq)\b
              | \$ain\b
              | shares?\s+outstanding
              | earnings\s+(?:call|report|beat|miss)
            )
            """,
            haystack,
            flags=re.IGNORECASE | re.VERBOSE,
        )
        is not None
    )


def _albany_hashtag_geotag_conflict(haystack: str) -> bool:
    """True when ``#albany`` is SEO/geotag spam unlocked only by bare NY context.

    Cards like New York StateWide Senior Action Council Medicare warnings pair
    ``#USA #Albany`` without Cap Region substance. Strong / local rescues keep.
    """
    if not _albany_hashtag_only(haystack):
        return False
    if _STRONG_POSITIVE.search(haystack) or _ALBANY_LOCAL_RESCUE.search(haystack):
        return False
    if _ALBANY_WIRE_LOCAL_RESCUE.search(haystack):
        return False
    return True


def _schaghticoke_ct_conflict(haystack: str) -> bool:
    """True when Schaghticoke is a Kent CT road, not the Town of Schaghticoke NY."""
    if not re.search(r'\bschaghticoke\b', haystack, flags=re.IGNORECASE):
        return False
    if not _SCHAGHTICOKE_CT.search(haystack):
        return False
    if re.search(
        r'schaghticoke\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|town\s+of\s+schaghticoke',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _waterford_ct_conflict(haystack: str) -> bool:
    """True when Waterford refers to Connecticut, not Waterford NY."""
    if not re.search(r'\bwaterford\b', haystack, flags=re.IGNORECASE):
        return False
    if not _WATERFORD_CT.search(haystack):
        return False
    if re.search(
        r'waterford\s*,?\s*(?:ny|n\.y\.)\b|town\s+of\s+waterford',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _waterford_crystal_conflict(haystack: str) -> bool:
    """True when Waterford refers to the Irish crystal brand, not Waterford NY."""
    if not re.search(r'\bwaterford\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(r'waterford\s+(?:crystal|wedgwood)\b', haystack, flags=re.IGNORECASE):
        return False
    if re.search(
        r'waterford\s*,?\s*(?:ny|n\.y\.)\b|town\s+of\s+waterford',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _rensselaer_indiana_conflict(haystack: str) -> bool:
    """True when Rensselaer refers to Indiana, not the city in NY."""
    if not re.search(r'\brensselaer\b', haystack, flags=re.IGNORECASE):
        return False
    if not re.search(
        r'rensselaer\s*,?\s*(?:in|indiana)\b|'
        r'rensselaer[\s\S]{0,80}\bindiana\b|'
        r'\bindiana\b[\s\S]{0,80}rensselaer',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if re.search(
        r'rensselaer\s*,?\s*(?:ny|n\.y\.|new\s+york)\b|'
        r'city\s+of\s+rensselaer|rensselaer\s+polytechnic|'
        r'rensselaer\s+county',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _clifton_park_uk_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Clifton Park refers to York/Rotherham/Bristol (England), not NY."""
    if not re.search(r'clifton\s+park', haystack, flags=re.IGNORECASE):
        return False
    if re.search(
        r'clifton\s+park\s*,?\s*(?:ny|n\.y\.|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if _NY_CONTEXT.search(haystack):
        return False
    if _CLIFTON_PARK_UK.search(haystack):
        return True
    # Council accounts often omit "Rotherham" in Watersplash / park promo copy.
    # Bristol UK bus bots omit "Bristol" when the handle already says bristol.
    handle = (author_handle or '').strip().lower()
    if re.search(r'rotherham|bristol', handle):
        return True
    return False


def _proctors_academic_conflict(haystack: str) -> bool:
    """True when Proctors means exam proctors, not the Schenectady theatre."""
    if not re.search(r'\bproctors\b', haystack, flags=re.IGNORECASE):
        return False
    # Theatre / show cues keep.
    if re.search(
        r"""
        (?:
            \bat\s+proctors\b
          | proctors\s+(?:theatre|theater|collaborative|presents)
          | \bproctors\b[\s\S]{0,48}\b(?:tickets?|doors|sold\s+out|comedy|concert|show)\b
          | \b(?:tickets?|doors|sold\s+out|comedy|concert|show)\b[\s\S]{0,48}\bproctors\b
        )
        """,
        haystack,
        flags=re.IGNORECASE | re.VERBOSE,
    ):
        return False
    return bool(_PROCTORS_ACADEMIC.search(haystack))


def _clifton_park_md_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Clifton Park refers to Baltimore/Catonsville MD, not NY."""
    if not re.search(r'clifton\s+park', haystack, flags=re.IGNORECASE):
        return False
    if re.search(
        r'clifton\s+park\s*,?\s*(?:ny|n\.y\.|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if _ny_capital_region_context(haystack):
        return False
    if _CLIFTON_PARK_MD.search(haystack):
        return True
    handle = (author_handle or '').strip().lower()
    if re.search(r'wmar|baltimore|catonsville|maryland', handle):
        return True
    return False


def _clifton_park_oh_conflict(haystack: str, author_handle: str | None = None) -> bool:
    """True when Clifton Park refers to Lakewood/Cleveland OH, not NY."""
    if not re.search(r'clifton\s+park', haystack, flags=re.IGNORECASE):
        return False
    if re.search(
        r'clifton\s+park\s*,?\s*(?:ny|n\.y\.|new\s+york)\b',
        haystack,
        flags=re.IGNORECASE,
    ):
        return False
    if _ny_capital_region_context(haystack):
        return False
    if _CLIFTON_PARK_OH.search(haystack):
        return True
    handle = (author_handle or '').strip().lower()
    if re.search(r'cleveland|lakewood|\.oh\b|ohio', handle):
        return True
    return False


def _haystack_without_handles(haystack: str) -> str:
    """Strip @mentions so handle tokens cannot supply place/NY context."""
    return _HANDLE_MENTION.sub(' ', haystack)


def _lang_non_local_colonie(haystack: str, langs: list[str]) -> MatchResult | None:
    """Drop French *colonie* when langs say fr and there is no NY/local cue."""
    if not _has_lang_prefix(langs, 'fr'):
        return None
    # Bilingual posts that also declare English keep the regex path.
    if _has_lang_prefix(langs, 'en'):
        return None
    if not re.search(r'\bcolonie\b', haystack, flags=re.IGNORECASE):
        return None
    if (
        _COLONIE_LOCAL.search(haystack)
        or _NY_CONTEXT.search(haystack)
        or _STRONG_POSITIVE.search(haystack)
    ):
        return None
    return MatchResult(False, 'lang_non_local:fr')


def _soft_prior_ambiguous(
    author_did: str | None,
    soft_prior_dids: set[str],
    term: str,
) -> MatchResult | None:
    """Keep bare ambiguous places for authors with an earned soft prior."""
    if author_did and author_did in soft_prior_dids:
        return MatchResult(True, f'soft_prior_ambiguous:{term}')
    return None


# Ticket guides: "Planning SPAC … lawn picnics to pavilion" without Saratoga.
_SPAC_LAWN_PAVILION = re.compile(
    r"""
    (?:
        \#?spac\b[\s\S]{0,160}\b(?:lawn|pavilion)\b
      | \b(?:lawn|pavilion)\b[\s\S]{0,160}\#?spac\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _spac_lawn_pavilion(haystack: str) -> bool:
    """True when SPAC co-occurs with lawn/pavilion (Saratoga amphitheater copy)."""
    return _SPAC_LAWN_PAVILION.search(haystack) is not None


def _has_local_event_venue(haystack: str) -> bool:
    """True when a Cap Region venue token is present and not an off-region collision."""
    if _spac_lawn_pavilion(haystack):
        return True
    match = _LOCAL_EVENT_VENUE.search(haystack)
    if not match:
        return False
    venue = match.group(0).lower()
    if 'egg' in venue and _egg_kansas_city_conflict(haystack):
        return False
    if 'proctor' in venue and _proctors_academic_conflict(haystack):
        return False
    return True


def _match_local_event(haystack: str) -> MatchResult | None:
    """Keep regional events when a local venue appears with event phrasing."""
    if not _EVENT_CUE.search(haystack):
        return None
    if _spac_lawn_pavilion(haystack):
        return MatchResult(True, 'event_local_venue:spac')
    match = _LOCAL_EVENT_VENUE.search(haystack)
    if not match:
        return None
    venue = re.sub(r'\s+', ' ', match.group(0).lower())
    # Kansas City's Egg and Art Garden must not unlock Albany's The Egg.
    if 'egg' in venue and _egg_kansas_city_conflict(haystack):
        return None
    # Academic "email proctors" / "proctor exam" must not unlock Proctors theatre.
    if 'proctor' in venue and _proctors_academic_conflict(haystack):
        return None
    return MatchResult(True, f'event_local_venue:{venue}')


def _classifier_keep(
    haystack: str,
    *,
    term: str | None,
    model: ClassifierModel | None,
) -> MatchResult | None:
    """Second-stage keep for ambiguous / event-near-miss leftovers."""
    decision = classify_candidate(
        haystack,
        term=term,
        has_event_cue=bool(_EVENT_CUE.search(haystack)),
        has_local_venue=_has_local_event_venue(haystack),
        model=model,
    )
    if decision is None:
        return None
    return MatchResult(True, decision.reason)


_RESIDENT_EXACT_REASONS = frozenset({'empty', 'no_match', 'bare_albany', 'bare_colonie'})


def resident_eligible(reason: str) -> bool:
    """True when a floor drop may be reopened for a resident-tier decider pass.

    Hard negatives, other-region entities, and language gates stay closed.
    """
    if reason in _RESIDENT_EXACT_REASONS:
        return True
    return reason.startswith('ambiguous_no_context:')


def _content_filter(
    haystack: str,
    provisional: MatchResult,
    *,
    decider: DecisionBackend | None,
    embed: object | None = None,
    author_did: str | None = None,
    prompt: str = PROMPT_MENTION,
) -> MatchResult:
    """Score a regex-floor keep. Non-candidates and a disabled decider pass through.

    Image posts also send feed thumbnails. A thumbnail that cannot be fetched
    declines the candidate. Posts with no images stay text-only, and no
    thumbnail HTTP call is made when the decider is off. ``prompt`` selects
    the mention question or the resident local-life question.
    """
    if not provisional.matched:
        return provisional
    if decider is None:
        return provisional
    images = load_thumbnails(author_did, embed)
    if images is None:
        return MatchResult(False, f'{DECISION_UNSCORED_PREFIX}{provisional.reason}')
    decision = decider.decide(haystack, images=images, prompt=prompt)
    if decision is None:
        return MatchResult(False, f'{DECISION_UNSCORED_PREFIX}{provisional.reason}')
    if decision.keep:
        return MatchResult(
            True,
            f'{DECISION_KEEP_PREFIX}{provisional.reason}:{decision.score:.3f}',
        )
    return MatchResult(
        False,
        f'{DECISION_REJECT_PREFIX}{provisional.reason}:{decision.score:.3f}',
    )


def _resolve_decider(
    decider: DecisionBackend | None,
    use_default_decider: bool,
) -> DecisionBackend | None:
    """Explicit ``decider`` wins; otherwise the process default when requested."""
    if decider is not None:
        return decider
    if not use_default_decider:
        return None
    from server.decider import get_default_decider

    return get_default_decider()


def match_post(
    text: str,
    *,
    alt_text: str = '',
    langs: Iterable[str] | None = None,
    author_did: str | None = None,
    author_handle: str | None = None,
    allowlist_dids: set[str] | None = None,
    allowlist_handles: set[str] | None = None,
    soft_prior_dids: set[str] | None = None,
    resident_dids: set[str] | None = None,
    classifier_model: ClassifierModel | None = None,
    gazetteer: Gazetteer | None = None,
    decider: DecisionBackend | None = None,
    use_default_decider: bool = False,
    embed: object | None = None,
) -> MatchResult:
    """Return whether a post belongs in the Capital Region feed.

    The regex floor proposes candidates (allowlist, strong local text,
    ambiguous-with-context, event/venue, soft-prior bare names, classifier).
    Blocklist handling is outside this function. Hard negatives, empty text,
    and bare ambiguous terms with no context and no soft prior are not
    candidates, unless the author is in ``resident_dids`` and a decider is
    available: those no-placename drops are reopened for the resident prompt.
    Hard negatives stay closed. When ``decider`` is omitted and
    ``use_default_decider`` is false, the provisional floor result stands,
    including resident drops. An explicit decider, or the process default when
    requested, keep/rejects only candidates.
    """
    provisional = _propose_candidate(
        text,
        alt_text=alt_text,
        langs=langs,
        author_did=author_did,
        author_handle=author_handle,
        allowlist_dids=allowlist_dids,
        allowlist_handles=allowlist_handles,
        soft_prior_dids=soft_prior_dids,
        classifier_model=classifier_model,
        gazetteer=gazetteer,
    )
    resolved = _resolve_decider(decider, use_default_decider)
    prompt = PROMPT_MENTION
    if (
        not provisional.matched
        and resolved is not None
        and author_did
        and author_did in (resident_dids or set())
        and resident_eligible(provisional.reason)
    ):
        provisional = MatchResult(True, 'resident')
        prompt = PROMPT_RESIDENT
    haystack = combine_text(text, alt_text=alt_text, langs=langs)
    return _content_filter(
        haystack,
        provisional,
        decider=resolved,
        embed=embed,
        author_did=author_did,
        prompt=prompt,
    )


def _propose_candidate(
    text: str,
    *,
    alt_text: str = '',
    langs: Iterable[str] | None = None,
    author_did: str | None = None,
    author_handle: str | None = None,
    allowlist_dids: set[str] | None = None,
    allowlist_handles: set[str] | None = None,
    soft_prior_dids: set[str] | None = None,
    classifier_model: ClassifierModel | None = None,
    gazetteer: Gazetteer | None = None,
) -> MatchResult:
    """Regex-floor candidate. Positive results are provisional until the decider.

    Decision order: allowlist → language gate → gazetteer other-region → hard
    negative / gazetteer local / strong regex floor → soft prior →
    ambiguous-case classifier → drop. ``classifier_model`` / ``gazetteer`` are
    for tests; production uses checked-in weights and ``data/gazetteer/``.
    """
    allowlist_dids = allowlist_dids or set()
    allowlist_handles = {h.lower() for h in (allowlist_handles or set())}
    soft_prior_dids = soft_prior_dids or set()
    places = gazetteer if gazetteer is not None else default_gazetteer()
    lang_tags = _normalize_langs(langs)

    if author_did and author_did in allowlist_dids:
        return MatchResult(True, 'allowlist_did')
    if author_handle and author_handle.lower() in allowlist_handles:
        return MatchResult(True, 'allowlist_handle')

    haystack = combine_text(text, alt_text=alt_text, langs=lang_tags)
    if not haystack:
        return MatchResult(False, 'empty')

    lang_drop = _lang_non_local_colonie(haystack, lang_tags)
    if lang_drop is not None:
        return lang_drop

    entity = places.lookup(haystack)
    if entity is not None and entity.region == 'other':
        return MatchResult(False, f'entity_other:{entity.entity_id}')

    if _HARD_NEGATIVE.search(haystack):
        # Strong NY phrasing can still win over a hard negative only when it is
        # clearly local (e.g. quoting "New Albany" while talking about Albany, NY).
        # Albany County WY must not be rescued by the bare "Albany County" token.
        if _albany_county_wy_conflict(haystack, author_handle):
            return MatchResult(False, 'entity_other:albany_county_wy')
        if _STRONG_POSITIVE.search(haystack) and not _HARD_NEGATIVE_BLOCKS_STRONG.search(haystack):
            return MatchResult(True, 'strong_positive_over_negative')
        return MatchResult(False, 'hard_negative')

    if entity is not None and entity.region == 'capital_ny':
        if entity.entity_id == 'albany_county_ny' and _albany_county_wy_conflict(
            haystack, author_handle
        ):
            return MatchResult(False, 'entity_other:albany_county_wy')
        if entity.entity_id == 'watervliet_ny' and _watervliet_mi_conflict(haystack, author_handle):
            return MatchResult(False, 'entity_other:watervliet_mi')
        if entity.entity_id == 'mechanicville_ny' and _mechanicville_rva_conflict(
            haystack, author_handle
        ):
            return MatchResult(False, 'hard_negative:mechanicville_rva')
        if entity.entity_id == 'rensselaer_county_ny' and _rensselaer_roblox_conflict(haystack):
            return MatchResult(False, 'hard_negative:rensselaer_roblox')
        if entity.entity_id == 'rensselaer_county_ny' and _rensselaer_troy_mo_conflict(
            haystack, author_handle
        ):
            return MatchResult(False, 'hard_negative:rensselaer_troy_mo')
        if entity.entity_id == 'saratoga_county_ny' and _rensselaer_troy_mo_conflict(
            haystack, author_handle
        ):
            return MatchResult(False, 'hard_negative:rensselaer_troy_mo')
        if entity.entity_id == 'rensselaer_county_ny' and _rensselaer_county_remote_conflict(
            haystack
        ):
            return MatchResult(False, 'hard_negative:rensselaer_county_remote')
        if entity.entity_id == 'schenectady_ny' and _schenectady_style_conflict(haystack):
            return MatchResult(False, 'hard_negative:schenectady_style')
        if entity.entity_id == 'schenectady_ny' and _schenectady_hashtag_spam_conflict(haystack):
            return MatchResult(False, 'hard_negative:schenectady_hashtag_spam')
        if entity.entity_id == 'schenectady_ny' and _schenectady_avenue_conflict(haystack):
            return MatchResult(False, 'hard_negative:schenectady_avenue')
        if entity.entity_id == 'schenectady_ny' and _schenectady_nyc_borough_crime_conflict(
            haystack
        ):
            return MatchResult(False, 'hard_negative:schenectady_nyc_borough_crime')
        return MatchResult(True, f'entity_local:{entity.entity_id}')

    if _STRONG_POSITIVE.search(haystack):
        # Bare "Albany County" is also a strong token; still drop WY-tagged posts.
        if _albany_county_wy_conflict(haystack, author_handle):
            return MatchResult(False, 'entity_other:albany_county_wy')
        if _watervliet_mi_conflict(haystack, author_handle):
            return MatchResult(False, 'entity_other:watervliet_mi')
        if _mechanicville_rva_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:mechanicville_rva')
        if _rensselaer_roblox_conflict(haystack):
            return MatchResult(False, 'hard_negative:rensselaer_roblox')
        if _rensselaer_troy_mo_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:rensselaer_troy_mo')
        if _rensselaer_county_remote_conflict(haystack):
            return MatchResult(False, 'hard_negative:rensselaer_county_remote')
        if _schenectady_style_conflict(haystack):
            return MatchResult(False, 'hard_negative:schenectady_style')
        if _schenectady_hashtag_spam_conflict(haystack):
            return MatchResult(False, 'hard_negative:schenectady_hashtag_spam')
        if _schenectady_avenue_conflict(haystack):
            return MatchResult(False, 'hard_negative:schenectady_avenue')
        if _schenectady_nyc_borough_crime_conflict(haystack):
            return MatchResult(False, 'hard_negative:schenectady_nyc_borough_crime')
        if _canadian_capital_region_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:canadian_capital_region')
        if _md_dc_capital_region_conflict(haystack, author_handle, author_did):
            return MatchResult(False, 'hard_negative:md_dc_capital_region')
        if _louisiana_capital_region_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:louisiana_capital_region')
        if _pennsylvania_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:pennsylvania_capital_region')
        if _california_capital_region_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:california_capital_region')
        if _korea_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:korea_capital_region')
        if _ukraine_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:ukraine_capital_region')
        if _russia_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:russia_capital_region')
        if _sudan_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:sudan_capital_region')
        if _iceland_capital_region_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:iceland_capital_region')
        if _france_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:france_capital_region')
        if _belgium_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:belgium_capital_region')
        if _poland_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:poland_capital_region')
        if _india_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:india_capital_region')
        if _uk_wales_capital_region_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:uk_wales_capital_region')
        if _ireland_capital_region_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:ireland_capital_region')
        if _philippines_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:philippines_capital_region')
        if _florida_crtpa_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:florida_crtpa_capital_region')
        if _venezuela_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:venezuela_capital_region')
        if _peru_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:peru_capital_region')
        if _finland_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:finland_capital_region')
        if _denmark_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:denmark_capital_region')
        if _alberta_capital_region_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:alberta_capital_region')
        if _bulgaria_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:bulgaria_capital_region')
        if _japan_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:japan_capital_region')
        if _michigan_capital_region_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:michigan_capital_region')
        if _australia_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:australia_capital_region')
        if _georgia_atlanta_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:georgia_atlanta_capital_region')
        if _virginia_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:virginia_capital_region')
        if _virginia_capital_district_conflict(haystack):
            return MatchResult(False, 'hard_negative:virginia_capital_district')
        if _germany_capital_region_conflict(haystack):
            return MatchResult(False, 'hard_negative:germany_capital_region')
        if _colombia_capital_district_conflict(haystack):
            return MatchResult(False, 'hard_negative:colombia_capital_district')
        if _png_capital_district_conflict(haystack):
            return MatchResult(False, 'hard_negative:png_capital_district')
        if _japan_capital_district_conflict(haystack):
            return MatchResult(False, 'hard_negative:japan_capital_district')
        if _burnt_hills_descriptive_conflict(haystack):
            return MatchResult(False, 'hard_negative:burnt_hills_descriptive')
        if _burnt_hills_multi_school_roster_conflict(haystack):
            return MatchResult(False, 'hard_negative:burnt_hills_multi_school_roster')
        if _usps_multi_state_conflict(haystack):
            return MatchResult(False, 'hard_negative:usps_multi_state')
        if _loudonville_oh_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:loudonville_oh')
        if _times_union_photo_credit_conflict(haystack):
            return MatchResult(False, 'hard_negative:times_union_photo_credit')
        if _times_union_mid_hudson_conflict(haystack):
            return MatchResult(False, 'hard_negative:times_union_mid_hudson')
        if _times_union_aggregator_source_conflict(haystack):
            return MatchResult(False, 'hard_negative:times_union_aggregator_source')
        if _times_union_north_country_conflict(haystack):
            return MatchResult(False, 'hard_negative:times_union_north_country')
        if _times_union_statewide_upstate_conflict(haystack):
            return MatchResult(False, 'hard_negative:times_union_statewide_upstate')
        if _albany_mid_hudson_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_mid_hudson')
        if _albany_abc_affiliate_remote_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_abc_affiliate_remote')
        if _local_tv_albany_national_source_conflict(haystack):
            return MatchResult(False, 'hard_negative:local_tv_albany_national_source')
        if _route_787_md_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:route_787_md')
        if _clifton_park_uk_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:clifton_park_uk')
        if _clifton_park_md_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:clifton_park_md')
        if _clifton_park_oh_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:clifton_park_oh')
        if _newtonville_ma_conflict(haystack):
            return MatchResult(False, 'hard_negative:newtonville_ma')
        if _wamc_western_mass_conflict(haystack):
            return MatchResult(False, 'hard_negative:wamc_western_mass')
        if _wamc_bard_college_conflict(haystack):
            return MatchResult(False, 'hard_negative:wamc_bard_college')
        if _wamc_statewide_wildlife_conflict(haystack):
            return MatchResult(False, 'hard_negative:wamc_statewide_wildlife')
        if _wamc_north_country_conflict(haystack):
            return MatchResult(False, 'hard_negative:wamc_north_country')
        if _ct_capital_district_conflict(haystack):
            return MatchResult(False, 'hard_negative:ct_capital_district')
        if _ct_capital_region_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:ct_capital_region')
        if _schaghticoke_ct_conflict(haystack):
            return MatchResult(False, 'hard_negative:schaghticoke_ct')
        if _albany_wire_remote_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_wire_remote')
        if _albany_wire_statewide_hospitals_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_wire_statewide_hospitals')
        if _albany_wire_statewide_prisons_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_wire_statewide_prisons')
        if _albany_wire_statewide_bridges_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_wire_statewide_bridges')
        if _albany_wire_statewide_energy_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_wire_statewide_energy')
        if _albany_wire_statewide_hochul_policy_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_wire_statewide_hochul_policy')
        if _albany_wire_statewide_measles_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_wire_statewide_measles')
        if _albany_wire_statewide_pardon_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_wire_statewide_pardon')
        if _albany_wire_statewide_journalism_tax_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_wire_statewide_journalism_tax')
        if _albany_wire_statewide_fishing_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_wire_statewide_fishing')
        if _albany_officials_statewide_energy_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_officials_statewide_energy')
        if _albany_wire_stewart_cousins_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_wire_stewart_cousins')
        if _albany_hochul_binghamton_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_hochul_binghamton')
        if _hochul_albany_statewide_conflict(haystack):
            return MatchResult(False, 'hard_negative:hochul_albany_statewide')
        if _hochul_albany_capitol_file_photo_conflict(haystack):
            return MatchResult(False, 'hard_negative:hochul_albany_capitol_file_photo')
        if _albany_capitol_file_photo_medicaid_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_capitol_file_photo_medicaid')
        if _albany_capitol_file_photo_law_enforcement_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_capitol_file_photo_law_enforcement')
        if _albany_capitol_file_photo_senate_leadership_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_capitol_file_photo_senate_leadership')
        if _hochul_albany_signature_season_conflict(haystack):
            return MatchResult(False, 'hard_negative:hochul_albany_signature_season')
        if _wrgb_about_boilerplate_only_albany_conflict(haystack):
            return MatchResult(False, 'hard_negative:wrgb_about_boilerplate')
        if _delveinsight_albany_conflict(haystack):
            return MatchResult(False, 'hard_negative:delveinsight_albany')
        if _bethlehem_holy_land_conflict(haystack):
            return MatchResult(False, 'hard_negative:bethlehem_holy_land')
        if _bethlehem_other_city_conflict(haystack):
            return MatchResult(False, 'hard_negative:bethlehem_other_city')
        if _bethlehem_pa_conflict(haystack):
            return MatchResult(False, 'hard_negative:bethlehem_pa')
        if _cdta_algeria_conflict(haystack):
            return MatchResult(False, 'hard_negative:cdta_algeria')
        if _cdta_spanish_recipe_conflict(haystack):
            return MatchResult(False, 'hard_negative:cdta_spanish_recipe')
        if _spa_city_hot_springs_conflict(haystack):
            return MatchResult(False, 'hard_negative:spa_city_hot_springs')
        if _troy_times_tribune_attribution_conflict(haystack):
            return MatchResult(False, 'hard_negative:troy_times_tribune')
        if _troy_ancient_conflict(haystack):
            return MatchResult(False, 'hard_negative:troy_ancient')
        if _troy_michigan_conflict(haystack):
            return MatchResult(False, 'hard_negative:troy_michigan')
        if _troy_hills_nj_conflict(haystack):
            return MatchResult(False, 'hard_negative:troy_hills_nj')
        if _troy_person_name_conflict(haystack):
            return MatchResult(False, 'hard_negative:troy_person_name')
        if _disney_saratoga_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:disney_saratoga')
        if _saratoga_springs_utah_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:saratoga_springs_utah')
        if _queensbury_uk_conflict(haystack):
            return MatchResult(False, 'hard_negative:queensbury_uk')
        if _queensbury_rules_conflict(haystack):
            return MatchResult(False, 'hard_negative:queensbury_rules')
        if _christian_brothers_wny_conflict(haystack):
            return MatchResult(False, 'hard_negative:christian_brothers_wny')
        if _albany_statehouse_metonym_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_statehouse_metonym')
        if _albany_buffalo_to_albany_remote_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_buffalo_to_albany_remote')
        if _hochul_albany_nyc_mta_conflict(haystack):
            return MatchResult(False, 'hard_negative:hochul_albany_nyc_mta')
        if _albany_international_equity_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_international_equity')
        if _tonko_seec_national_conflict(haystack):
            return MatchResult(False, 'hard_negative:tonko_seec_national')
        if _albany_usny_imprint_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_usny_imprint')
        if _albany_statewide_multi_metro_hiring_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_statewide_multi_metro_hiring')
        if _albany_statewide_multi_metro_events_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_statewide_multi_metro_events')
        if _albany_governors_mansion_vacate_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_governors_mansion_vacate')
        if _columbia_county_albany_rensselaer_conflict(haystack):
            return MatchResult(False, 'hard_negative:columbia_county_albany_rensselaer')
        if _price_chopper_offregion_conflict(haystack):
            return MatchResult(False, 'hard_negative:price_chopper_offregion')
        if _egg_kansas_city_conflict(haystack):
            return MatchResult(False, 'hard_negative:egg_off_region')
        if _saratoga_stakes_away_conflict(haystack):
            return MatchResult(False, 'hard_negative:saratoga_stakes_away')
        if _albany_oregon_public_library_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:albany_oregon_public_library')
        return MatchResult(True, 'strong_positive')

    if _COLONIE_LOCAL.search(haystack):
        return MatchResult(True, 'colonie_local')

    event_match = _match_local_event(haystack)
    if event_match is not None:
        return event_match

    # Place / NY-context from body text only — not @handle tokens.
    place_haystack = _haystack_without_handles(haystack)
    ambiguous_hits = _AMBIGUOUS_PLACE.findall(place_haystack)
    if ambiguous_hits:
        # Normalize to compare distinct place tokens (e.g. Albany + Troy).
        distinct = {re.sub(r'\s+', ' ', h.lower()) for h in ambiguous_hits}
        # Ireland Galway (+ Waterford FC scorelines) must not unlock multi-local.
        if _galway_ireland_conflict(haystack) and distinct <= {'galway', 'waterford'}:
            return MatchResult(False, 'hard_negative:galway_ireland')
        # Montreal Banque Scotia / Osheaga must not unlock Village of Scotia NY.
        if _scotia_montreal_conflict(haystack) and distinct <= {'scotia'}:
            return MatchResult(False, 'hard_negative:scotia_montreal')
        # European Malta AIS / Rotterdam shipping must not unlock multi-local.
        if _malta_europe_conflict(haystack) and distinct <= {'malta', 'rotterdam'}:
            return MatchResult(False, 'hard_negative:malta_europe')
        # Disney's Saratoga Springs Resort must not unlock Cap Region Saratoga.
        if _disney_saratoga_conflict(haystack, author_handle) and distinct <= {
            'saratoga',
            'saratoga springs',
        }:
            return MatchResult(False, 'hard_negative:disney_saratoga')
        # Utah Saratoga Springs must not unlock Cap Region Spa City.
        if _saratoga_springs_utah_conflict(haystack, author_handle) and distinct <= {
            'saratoga',
            'saratoga springs',
        }:
            return MatchResult(False, 'hard_negative:saratoga_springs_utah')
        multi_eligible = {name for name in distinct if name not in _MULTI_LOCAL_EXCLUDED}
        # Collapse nested tokens ("saratoga" ⊂ "saratoga springs") so a hyphenated
        # URL path cannot unlock multi_local from a single place name.
        multi_eligible = {
            name
            for name in multi_eligible
            if not any(name != other and name in other for other in multi_eligible)
        }
        if len(multi_eligible) >= 2:
            if _wi_troy_waterford_conflict(haystack, multi_eligible):
                return MatchResult(False, 'hard_negative:wi_troy_waterford')
            if _indiana_albany_saratoga_conflict(haystack, multi_eligible):
                return MatchResult(False, 'hard_negative:indiana_albany_saratoga')
            if _malta_europe_conflict(haystack) and ({'malta', 'rotterdam'} & multi_eligible):
                return MatchResult(False, 'hard_negative:malta_europe')
            if _scotia_montreal_conflict(haystack) and 'scotia' in multi_eligible:
                return MatchResult(False, 'hard_negative:scotia_montreal')
            if _disney_saratoga_conflict(haystack, author_handle) and (
                {'saratoga', 'saratoga springs'} & multi_eligible
            ):
                return MatchResult(False, 'hard_negative:disney_saratoga')
            if _saratoga_springs_utah_conflict(haystack, author_handle) and (
                {'saratoga', 'saratoga springs'} & multi_eligible
            ):
                return MatchResult(False, 'hard_negative:saratoga_springs_utah')
            if _albany_bay_area_conflict(haystack) and (
                {'albany', 'saratoga', 'saratoga springs'} & multi_eligible
            ):
                return MatchResult(False, 'hard_negative:albany_bay_area')
            if _troy_michigan_conflict(haystack) and 'troy' in multi_eligible:
                return MatchResult(False, 'hard_negative:troy_michigan')
            if _troy_sc_conflict(haystack, author_handle) and 'troy' in multi_eligible:
                return MatchResult(False, 'hard_negative:troy_sc')
            if _troy_hills_nj_conflict(haystack) and 'troy' in multi_eligible:
                return MatchResult(False, 'hard_negative:troy_hills_nj')
            if _troy_nyc_animal_conflict(haystack) and 'troy' in multi_eligible:
                return MatchResult(False, 'hard_negative:troy_nyc_animal')
            if _troy_person_name_conflict(haystack) and 'troy' in multi_eligible:
                return MatchResult(False, 'hard_negative:troy_person_name')
            if _troy_pa_conflict(haystack) and 'troy' in multi_eligible:
                return MatchResult(False, 'hard_negative:troy_pa')
            if _troy_road_ithaca_conflict(haystack) and 'troy' in multi_eligible:
                return MatchResult(False, 'hard_negative:troy_road_ithaca')
            if _bethlehem_person_name_conflict(haystack) and 'bethlehem' in multi_eligible:
                return MatchResult(False, 'hard_negative:bethlehem_person_name')
            if _bethlehem_star_of_conflict(haystack) and 'bethlehem' in multi_eligible:
                return MatchResult(False, 'hard_negative:bethlehem_star_of')
            if _bethlehem_holy_land_conflict(haystack) and 'bethlehem' in multi_eligible:
                return MatchResult(False, 'hard_negative:bethlehem_holy_land')
            if _bethlehem_other_city_conflict(haystack) and 'bethlehem' in multi_eligible:
                return MatchResult(False, 'hard_negative:bethlehem_other_city')
            if _latham_person_name_conflict(haystack) and 'latham' in multi_eligible:
                return MatchResult(False, 'hard_negative:latham_person_name')
            if _columbia_county_albany_rensselaer_conflict(haystack):
                return MatchResult(False, 'hard_negative:columbia_county_albany_rensselaer')
            return MatchResult(True, 'multi_local_places')

        # Prefer a non-collision, more-specific token when several ambiguous names
        # appear but multi-local did not fire (e.g. Saratoga + DelMar racing tags,
        # or nested "saratoga" ⊂ "saratoga springs").
        candidates = multi_eligible if multi_eligible else distinct
        term = sorted(
            candidates,
            key=lambda name: (name in _MULTI_LOCAL_EXCLUDED, -len(name), name),
        )[0]
        # Bare "albany" is the noisiest token; require NY/local context.
        if term == 'albany':
            if _albany_bay_area_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_bay_area')
            if _gta_albany_conflict(haystack):
                return MatchResult(False, 'hard_negative:gta_albany')
            if _albany_ithaca_contrast_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_ithaca_contrast')
            if _albany_nyc_search_foil_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_nyc_search_foil')
            if _albany_wire_remote_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_wire_remote')
            if _albany_wire_statewide_hospitals_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_wire_statewide_hospitals')
            if _albany_wire_statewide_prisons_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_wire_statewide_prisons')
            if _albany_wire_statewide_bridges_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_wire_statewide_bridges')
            if _albany_wire_statewide_energy_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_wire_statewide_energy')
            if _albany_wire_statewide_hochul_policy_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_wire_statewide_hochul_policy')
            if _albany_wire_statewide_measles_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_wire_statewide_measles')
            if _albany_wire_statewide_pardon_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_wire_statewide_pardon')
            if _albany_wire_statewide_journalism_tax_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_wire_statewide_journalism_tax')
            if _albany_wire_statewide_fishing_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_wire_statewide_fishing')
            if _albany_officials_statewide_energy_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_officials_statewide_energy')
            if _albany_wire_stewart_cousins_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_wire_stewart_cousins')
            if _albany_hochul_binghamton_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_hochul_binghamton')
            if _hochul_albany_statewide_conflict(haystack):
                return MatchResult(False, 'hard_negative:hochul_albany_statewide')
            if _hochul_albany_capitol_file_photo_conflict(haystack):
                return MatchResult(False, 'hard_negative:hochul_albany_capitol_file_photo')
            if _albany_capitol_file_photo_medicaid_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_capitol_file_photo_medicaid')
            if _albany_capitol_file_photo_law_enforcement_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_capitol_file_photo_law_enforcement')
            if _albany_capitol_file_photo_senate_leadership_conflict(haystack):
                return MatchResult(
                    False, 'hard_negative:albany_capitol_file_photo_senate_leadership'
                )
            if _hochul_albany_signature_season_conflict(haystack):
                return MatchResult(False, 'hard_negative:hochul_albany_signature_season')
            if _wrgb_about_boilerplate_only_albany_conflict(haystack):
                return MatchResult(False, 'hard_negative:wrgb_about_boilerplate')
            if _albany_bandscan_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_bandscan')
            if _albany_street_cny_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_street_cny')
            if _albany_operative_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_operative')
            if _albany_statehouse_metonym_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_statehouse_metonym')
            if _albany_buffalo_to_albany_remote_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_buffalo_to_albany_remote')
            if _hochul_albany_nyc_mta_conflict(haystack):
                return MatchResult(False, 'hard_negative:hochul_albany_nyc_mta')
            if _albany_mid_hudson_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_mid_hudson')
            if _albany_abc_affiliate_remote_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_abc_affiliate_remote')
            if _albany_suny_roster_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_suny_roster')
            if _albany_statewide_multi_metro_hiring_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_statewide_multi_metro_hiring')
            if _albany_statewide_multi_metro_events_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_statewide_multi_metro_events')
            if _albany_hashtag_geotag_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_hashtag_geotag')
            if _albany_international_equity_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_international_equity')
            if _albany_usny_imprint_conflict(haystack):
                return MatchResult(False, 'hard_negative:albany_usny_imprint')
            if _columbia_county_albany_rensselaer_conflict(haystack):
                return MatchResult(False, 'hard_negative:columbia_county_albany_rensselaer')
            if _NY_CONTEXT.search(place_haystack):
                return MatchResult(True, 'albany_with_ny_context')

            if _STRONG_POSITIVE.search(haystack):
                return MatchResult(True, 'albany_with_local_cue')
            prior = _soft_prior_ambiguous(author_did, soft_prior_dids, term)
            if prior:
                return prior
            clf = _classifier_keep(haystack, term=term, model=classifier_model)
            return clf if clf else MatchResult(False, 'bare_albany')

        if term == 'colonie':
            # Avoid French "colonie" without local cues (handled above / hard neg).
            if _NY_CONTEXT.search(place_haystack) or _COLONIE_LOCAL.search(haystack):
                return MatchResult(True, 'colonie_with_context')
            prior = _soft_prior_ambiguous(author_did, soft_prior_dids, term)
            if prior:
                return prior
            clf = _classifier_keep(haystack, term=term, model=classifier_model)
            return clf if clf else MatchResult(False, 'bare_colonie')

        if term == 'galway' and _galway_ireland_conflict(haystack):
            return MatchResult(False, 'hard_negative:galway_ireland')

        if term == 'queensbury' and _queensbury_rules_conflict(haystack):
            return MatchResult(False, 'hard_negative:queensbury_rules')
        if term == 'queensbury' and _queensbury_uk_conflict(haystack):
            return MatchResult(False, 'hard_negative:queensbury_uk')

        if term == 'scotia' and _scotia_montreal_conflict(haystack):
            return MatchResult(False, 'hard_negative:scotia_montreal')

        if term == 'bethlehem' and _bethlehem_pa_conflict(haystack):
            return MatchResult(False, 'hard_negative:bethlehem_pa')

        if term == 'bethlehem' and _bethlehem_person_name_conflict(haystack):
            return MatchResult(False, 'hard_negative:bethlehem_person_name')

        if term == 'bethlehem' and _bethlehem_star_of_conflict(haystack):
            return MatchResult(False, 'hard_negative:bethlehem_star_of')

        if term == 'bethlehem' and _bethlehem_holy_land_conflict(haystack):
            return MatchResult(False, 'hard_negative:bethlehem_holy_land')

        if term == 'bethlehem' and _bethlehem_other_city_conflict(haystack):
            return MatchResult(False, 'hard_negative:bethlehem_other_city')

        if term == 'latham' and _latham_person_name_conflict(haystack):
            return MatchResult(False, 'hard_negative:latham_person_name')

        if term == 'brunswick' and _brunswick_records_conflict(haystack):
            return MatchResult(False, 'hard_negative:brunswick_records')

        if term == 'brunswick' and _brunswick_nb_conflict(haystack):
            return MatchResult(False, 'hard_negative:brunswick_nb')

        if term == 'brunswick' and _brunswick_ok_conflict(haystack):
            return MatchResult(False, 'hard_negative:brunswick_ok')

        if term == 'brunswick' and _brunswick_corp_conflict(haystack):
            return MatchResult(False, 'hard_negative:brunswick_corp')

        if term == 'brunswick' and _brunswick_far_rockaway_conflict(haystack):
            return MatchResult(False, 'hard_negative:brunswick_far_rockaway')

        if term == 'brunswick' and _brunswick_schools_other_conflict(haystack):
            return MatchResult(False, 'hard_negative:brunswick_schools_other')

        if term == 'green island' and _green_island_other_conflict(haystack):
            return MatchResult(False, 'hard_negative:green_island_other')

        if term == 'waterford' and _waterford_ct_conflict(haystack):
            return MatchResult(False, 'hard_negative:waterford_ct')

        if term == 'waterford' and _waterford_crystal_conflict(haystack):
            return MatchResult(False, 'hard_negative:waterford_crystal')

        if term == 'rensselaer' and _rensselaer_indiana_conflict(haystack):
            return MatchResult(False, 'hard_negative:rensselaer_indiana')

        if term == 'rensselaer' and _rensselaer_troy_mo_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:rensselaer_troy_mo')

        if term in {'malta', 'rotterdam'} and _malta_europe_conflict(haystack):
            return MatchResult(False, 'hard_negative:malta_europe')

        if term in {'saratoga', 'saratoga springs'} and _disney_saratoga_conflict(
            haystack, author_handle
        ):
            return MatchResult(False, 'hard_negative:disney_saratoga')

        if term in {'saratoga', 'saratoga springs'} and _saratoga_springs_utah_conflict(
            haystack, author_handle
        ):
            return MatchResult(False, 'hard_negative:saratoga_springs_utah')

        if term in {'saratoga', 'saratoga springs'} and _saratoga_park_ca_conflict(haystack):
            return MatchResult(False, 'hard_negative:saratoga_park_ca')

        if term in {'saratoga', 'saratoga springs'} and _albany_bay_area_conflict(haystack):
            return MatchResult(False, 'hard_negative:albany_bay_area')

        if term == 'stillwater' and _stillwater_film_conflict(haystack):
            return MatchResult(False, 'hard_negative:stillwater_film')

        if term == 'stillwater' and _stillwater_road_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:stillwater_road')

        if term == 'stillwater' and _stillwater_ok_conflict(haystack):
            return MatchResult(False, 'hard_negative:stillwater_ok')

        if term == 'stillwater' and _stillwater_nj_conflict(haystack):
            return MatchResult(False, 'hard_negative:stillwater_nj')

        if term == 'stillwater' and _stillwater_adirondack_conflict(haystack):
            return MatchResult(False, 'hard_negative:stillwater_adirondack')

        if term == 'troy' and _troy_michigan_conflict(haystack):
            return MatchResult(False, 'hard_negative:troy_michigan')

        if term == 'troy' and _troy_sc_conflict(haystack, author_handle):
            return MatchResult(False, 'hard_negative:troy_sc')

        if term == 'troy' and _troy_hills_nj_conflict(haystack):
            return MatchResult(False, 'hard_negative:troy_hills_nj')

        if term == 'troy' and _troy_nyc_animal_conflict(haystack):
            return MatchResult(False, 'hard_negative:troy_nyc_animal')

        if term == 'troy' and _troy_person_name_conflict(haystack):
            return MatchResult(False, 'hard_negative:troy_person_name')

        if term == 'troy' and _troy_ancient_conflict(haystack):
            return MatchResult(False, 'hard_negative:troy_ancient')

        if term == 'troy' and _troy_pa_conflict(haystack):
            return MatchResult(False, 'hard_negative:troy_pa')

        if term == 'troy' and _troy_road_ithaca_conflict(haystack):
            return MatchResult(False, 'hard_negative:troy_road_ithaca')

        if term == 'troy' and _troy_times_tribune_attribution_conflict(haystack):
            return MatchResult(False, 'hard_negative:troy_times_tribune')

        if _NY_CONTEXT.search(place_haystack) or _STRONG_POSITIVE.search(haystack):
            return MatchResult(True, f'ambiguous_with_context:{term}')
        prior = _soft_prior_ambiguous(author_did, soft_prior_dids, term)
        if prior:
            return prior
        clf = _classifier_keep(haystack, term=term, model=classifier_model)
        return clf if clf else MatchResult(False, f'ambiguous_no_context:{term}')

    clf = _classifier_keep(haystack, term=None, model=classifier_model)
    return clf if clf else MatchResult(False, 'no_match')
