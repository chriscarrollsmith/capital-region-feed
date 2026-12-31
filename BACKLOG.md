# Matcher & feed quality backlog

Living backlog for improving Capital Region feed quality beyond the current
precision-first regex gate in `server/matcher.py`.

## Product goals

- **Balance false negatives and false positives.** Precision remains important
  (SkyFeed-style off-region noise is unacceptable), but recall is now a first-class
  goal: local posts should not need to say “Albany” to appear.
- **Include local voices without placenames.** Posts from Capital Region
  businesses, clubs, nonprofits, and influencers should be eligible even when the
  text never mentions location.
- **Surface upcoming regional events.** Event announcements and “this weekend in
  …” style posts should match when they are about the Capital Region, including
  cases where the venue/org implies locality more than the placename does.
- **Measure generalization.** Eval should reflect live traffic and silent misses,
  not only the curated SkyFeed false-positive set.

## Priority legend

| Priority | Meaning |
| -------- | ------- |
| P0 | Foundation / unblocker for later work |
| P1 | High impact on stated product goals |
| P2 | Valuable next stage after P0/P1 |
| P3 | Later / optional |

Status: `todo` · `in progress` · `done` · `blocked`

---

## P0 — Eval dataset & measurement

### B-001 — Expand eval beyond keyword-biased samples
- **Status:** done ([#8](https://github.com/chriscarrollsmith/capital-region-feed/pull/8))
- **Why:** Current `data/eval_cases.json` is small and skewed toward known SkyFeed
  FPs. Perfect scores there do not prove recall for local posts without placenames.
- **Work:**
  - Add labeled cases from: global/Jetstream negatives, known-local accounts,
    event announcements, and posts that *should* match with no place words.
  - Track stratified metrics (by reason bucket, by signal type: text / author /
    event).
  - Keep a holdout split so matcher changes are not fitted only to the full set.
- **Done when:** Eval suite includes explicit FN-focused cases (local org, no
  placename; regional event) and reports precision/recall with stratification,
  not only aggregate F1.

### B-002 — Improve sampling tooling for labeling
- **Status:** done ([#9](https://github.com/chriscarrollsmith/capital-region-feed/pull/9))
- **Depends on:** —
- **Work:**
  - Extend `scripts/collect_eval_sample.py` (or add siblings) to pull:
    - posts from candidate local DIDs/handles
    - firehose/near-miss negatives (ambiguous place names that should drop)
    - event-like posts (date/time/venue cues)
  - Make it easy to append hand labels into `data/eval_cases.json`.
- **Done when:** A documented loop can grow the dataset without only sampling
  from an existing place-name feed.

### B-003 — Rebalance product policy in docs/eval
- **Status:** done ([#10](https://github.com/chriscarrollsmith/capital-region-feed/pull/10))
- **Work:** Update README matching notes and eval expectations so “precision over
  recall for bare Albany” is no longer the sole policy; document the dual FN/FP
  goal and the author/event recall targets.
- **Done when:** Docs and eval commentary match the product goals above.

---

## P1 — Author & identity signals (recall without placenames)

### B-010 — Wire allowlists into the live indexer path
- **Status:** done ([#11](https://github.com/chriscarrollsmith/capital-region-feed/pull/11))
- **Why:** `allowlist_handles.txt` is evaluated in `match_post`, but Jetstream
  ingest typically supplies DIDs only; handle allowlisting is ineffective unless
  handles are resolved or DIDs are listed.
- **Work:**
  - Resolve DID → handle (cache) and/or populate `allowlist_dids.txt`.
  - Ensure allowlisted authors’ non-reply posts are indexed even with no local
    text cues.
  - Align eval harness with production (load real allowlist files).
- **Done when:** A post from an allowlisted local media/org account with no
  placename text is kept in production and covered by eval.

### B-011 — Curate Capital Region account lists
- **Status:** done ([#12](https://github.com/chriscarrollsmith/capital-region-feed/pull/12))
- **Depends on:** B-010 (or can start as data collection in parallel)
- **Quality bar:** Always-keep allowlisting is for **high signal/noise** Cap
  Region voices. Exclude accounts whose feeds are firehose-volume (tens to
  hundreds of posts/day), mostly non-human / templated, or generic
  business-slop. Prefer media, civic/elected, institutions, venues, and local
  orgs/creators with human-written, regionally relevant posts. Selection is an
  agent curation pass (`scripts/screen_allowlist_candidates.py` + feed skim);
  human feedback can reinforce later, but is not required to land candidates.
- **Work:**
  - Grow allowlists beyond local TV/newspaper handles to businesses, clubs,
    nonprofits, venues, municipal accounts, and relevant influencers.
  - Prefer starter packs / community lists where available; store as data files
    under `data/` with clear provenance comments.
  - Define tiers if needed (always-keep vs soft-prior).
  - Re-screen periodically; drop accounts that drift into volume/slop.
- **Done when:** A non-trivial curated set of local orgs/creators is checked in
  and exercised by eval cases that have empty/non-local-looking text.

### B-012 — Soft author priors for ambiguous posts
- **Status:** done ([#13](https://github.com/chriscarrollsmith/capital-region-feed/pull/13))
- **Depends on:** B-010, B-001
- **Work:** For authors with repeated strong local matches, allow weaker text
  (or no placename) to keep. Start rule-based; leave room for learned weights.
  v1 unlocks bare ambiguous places only (not hard negatives / not every
  no-placename post); durable counts live in `AuthorLocalStats`.
- **Done when:** Eval shows recall gains on local-author posts without a
  measurable spike in off-region FPs.

---

## P1 — Regional events

### B-020 — Event-oriented matching cues
- **Status:** done ([#14](https://github.com/chriscarrollsmith/capital-region-feed/pull/14))
- **Depends on:** B-001 (event FN cases)
- **Work:**
  - Identify patterns/signals for upcoming local events: venue names, “at [local
    place]”, ticket/link domains, ISO/date phrasing + local org author, etc.
  - Decide whether event detection is regex heuristics first or part of the
    ambiguous-case classifier (B-030).
  - Add dedicated eval cases for true events and off-region event lookalikes.
- **Done when:** Representative Capital Region event posts match even when the
  only locality signal is venue/org/author, and off-region events still drop.
- **Notes:** v1 is regex heuristics (`_EVENT_CUE` + `_LOCAL_EVENT_VENUE` →
  `event_local_venue:*`). Ticket/link domains deferred until ingest exposes URL
  fields beyond text/alt. Classifier routing left for B-030.

---

## P2 — Staged classifier (after rules + data)

### B-030 — Hybrid pipeline: regex floor + ambiguous-case classifier
- **Status:** done ([#15](https://github.com/chriscarrollsmith/capital-region-feed/pull/15))
- **Depends on:** B-001, B-010
- **Work:**
  - Keep strong positives / hard negatives as a high-precision regex floor.
  - Route ambiguous / author-prior / event-near-miss cases to a second stage
    (embedding + linear model, or similar small in-process classifier).
  - Preserve `MatchResult.reason` for debugging (“strong_positive”,
    “allowlist”, “classifier”, …).
- **Done when:** Ambiguous-bucket recall improves on holdout without regressing
  hard-negative precision.
- **Notes:** v1 is an in-process linear scorer (`server/classifier.py`) with
  checked-in weights at `data/models/ambiguous_clf_v1.json`. Soft priors still
  hard-keep before the classifier; classifier reasons are not strong-match
  priors. Eval bucket `ambiguous_classifier` covers neighborhood/micro + event
  keeps and precision anchors.

### B-031 — Bootstrap labels with an LLM judge (offline only)
- **Status:** done
- **Depends on:** B-002
- **Work:** Use an LLM offline to propose labels/rationales for unlabeled
  samples; humans confirm before cases enter the scored eval set. Do not require
  a live LLM in the feed path.
- **Done when:** Labeling throughput improves and the human-confirmed set grows
  materially.
- **Notes:** `scripts/llm_label_judge.py` proposes JSONL labels via DeepSeek by default (`DEEPSEEK_API_KEY`, `deepseek-v4-pro`, `https://api.deepseek.com/v1/chat/completions`; OpenAI fallback). Output always sets `needs_human_confirm`; `append_eval_cases.py` remains the only path into `eval_cases.json`. Live DeepSeek pass added 25 human-confirmed cases (3 bare-Albany recall gaps marked `regression: false`).

### B-032 — Entity / gazetteer disambiguation (optional track)
- **Status:** done
- **Work:** Resolve place strings to geo entities; keep Capital Region hits,
  drop Albany Park / New Albany / etc. more systematically than negative regex.
- **Done when:** Homograph FPs are covered by entity identity rather than
  one-off patterns—or the approach is rejected with notes.
- **Notes:** Checked-in gazetteer at `data/gazetteer/places.json` with longest surface match; reasons `entity_other:*` / `entity_local:*`. Hard-negative regex remains as a safety floor. Bare `albany` stays on the ambiguous path.

---

## P3 — Ranking & feed UX (post-matching)

### B-040 — Engagement / recency ranking among matches
- **Status:** done
- **Why:** Orthogonal to match quality, but useful once recall rises.
- **Work:** Optional ranking among indexed posts (likes/reposts/recency);
  muted keywords; per-user preferences later if needed.
- **Notes:** `RANKING_MODE=indexed|created|engagement`. Jetstream also subscribes to like/repost commits and increments counts for indexed URIs. Built-in ACAB mutes + optional `MUTED_KEYWORDS` drop matching posts at index time; `data/blocklist_*.txt` drops curated authors. Per-user prefs deferred.

### B-041 — Language-aware heuristics
- **Status:** done
- **Work:** Use Jetstream `langs` (already reserved in matcher) and simple
  language cues to reduce non-local FPs (e.g. French *colonie*) without harming
  English local recall.
- **Notes:** `langs` threaded through indexer / `match_post` / eval. French-only `colonie` without NY cues → `lang_non_local:fr`; bilingual `en`+`fr` and Colonie NY keeps stay on the regex/entity path.

---

## P1 — Bare-Albany recall (post-backlog)

### B-050 — Close bare-Albany recall gaps without loosening precision gates
- **Status:** done ([#17](https://github.com/chriscarrollsmith/capital-region-feed/pull/17))
- **Why:** After B-031 labeling, three live/human-confirmed keeps still miss as
  `bare_albany` (`regression: false`): Alive at 5 After Party, Albany+NYC
  politics contrast, and Eufuria in Albany. Generic “Albany this weekend”
  / Veterans Day parade cases must stay dropped.
- **Work:**
  - Treat distinctive Cap Region named events (`Eufuria`, `Black Pawrade`,
    `Alive at 5 After Party`) as strong positives.
  - Treat `\bnyc\b` as NY context for bare Albany (same role as `NY` / `New York`).
  - Flip the outdated `fp-albany-unspecified-event` Eufuria precision-gate case
    to a true positive under the dual FN/FP policy.
  - Promote the three `regression: false` bare-Albany cases to regression once
    they keep; leave `gap-local-org-unknown-handle-no-place` for allowlist work.
- **Done when:** Eval keeps those bare-Albany event/local cases with precision
  still 1.000 on `precision_gate` / `skyfeed_fp` (including Veterans Day parade).

### B-051 — Grow venue/org allowlist coverage for no-placename local posts
- **Status:** done ([#18](https://github.com/chriscarrollsmith/capital-region-feed/pull/18))
- **Depends on:** B-011, B-050 (remaining tracked FN)
- **Why:** After B-050, the only scored recall gap was
  `gap-local-org-unknown-handle-no-place` — generic venue posts with no
  placename stay allowlist-only by design. Cap Region theatre, radio, film
  clubs, bookstores, and beat journalists still underrepresented on the list.
- **Work:**
  - Screen follow-graph candidates from existing local media/org seeds
    (`scripts/screen_allowlist_candidates.py`); keep high signal/noise only.
  - Add venue/arts/community orgs and Cap Region beat journalists/hosts;
    sync DIDs via `scripts/resolve_allowlist_dids.py`.
  - Replace the synthetic unlisted-venue gap with regression cases for real
    allowlisted venues (handle + DID paths).
- **Done when:** Eval recall is 1.000 with no `regression: false` gaps; new
  venue/org no-placename cases keep; precision stays 1.000 on
  `precision_gate` / `skyfeed_fp`.

---

## P2 — Indexed feed hygiene

### B-052 — Audit & purge posts that no longer match
- **Status:** done ([#21](https://github.com/chriscarrollsmith/capital-region-feed/pull/21))
- **Why:** SQLite stores URI metadata only; matcher/gazetteer/allowlist changes do
  not revisit indexed rows. Stale keeps (e.g. Troy Jackson + “New York Times”
  masthead before #20, Albany GA listings, off-region “capital region” copy)
  keep appearing in `getFeedSkeleton` until the 7-day prune.
- **Work:**
  - Add `scripts/audit_indexed_feed.py` to hydrate AppView `getFeed` / DB URIs,
    rematch with production allowlists (+ optional soft priors), and optionally
    `--purge` would-drop rows.
  - Run against the Fly volume DB and delete stale URIs.
  - Add eval anchors for live stale FPs caught in the audit.
- **Done when:** Tooling is documented; prod index has no rematch would-drops
  from the audit pass; eval covers the FP shapes that were lingering.
- **Notes:** First pass purged 12/186 prod rows (9 Troy Jackson masthead FPs,
  Albany GA listing, Madrid/`Hauptstadtregion`, 1 not_found). Follow-up: rematch
  alone misses active FPs — demoted collision micro-toponyms (delmar/ravena/
  altamont/sand lake/green island) to ambiguous, hard-negative spaced Del Mar,
  and capped embed description/quote text; re-purged prod after that fix.

---

### B-053 — Daily feed audit: collision micros, #518, New Scotland, Upstate NY, Albany County WY
- **Status:** done ([#23](https://github.com/chriscarrollsmith/capital-region-feed/pull/23))
- **Why:** 2026-07-26 live feed still kept off-region posts after #22: Metra `#518`,
  "a new Scotland" / New Scotland Shirt, bare Upstate NY (Syracuse), Central Ave /
  Lincoln Park / 14th→4th Street classifier micros, and Albany County WY near-misses.
- **Work:**
  - Narrow strong positives (`#518ny`/`#518area`, New Scotland + NY/town; drop bare
    `upstate ny` as strong).
  - Gate collision micros on Cap Region hints; fix `4th Street` digit lookbehind;
    require `doors at/open` for event cues.
  - Gazetteer + matcher conflict for Albany County Wyoming.
  - Grow eval with today's FP/TP anchors.
- **Done when:** Today's audited FPs drop; eval precision/recall stay 1.000; unit
  tests cover the new gates.

### B-054 — Daily feed audit: Center Square wire, capital regional, Canadian CR, handle NYC
- **Status:** done ([#24](https://github.com/chriscarrollsmith/capital-region-feed/pull/24))
- **Why:** 2026-07-27 live feed (39 UTC posts) kept off-region noise after #23:
  Illinois House syndication via `(The Center Square)` + November event cue
  (`classifier:local_micro`), Spanish `capital regional` matching `capital region`,
  Ottawa/Canada “capital region” + `#CanadianInnovation`, and national share posts
  where `@…albany…` + `@….nyc` unlocked `albany_with_ny_context`.
- **Work:**
  - Scrub Center Square news-wire bylines from classifier micro hits.
  - Word-boundary `capital region|district`; Canadian capital-region conflict helper.
  - Strip `@handle` mentions (not email local-parts) before ambiguous place / NYC context.
  - Grow eval with 2026-07-27 FP/TP anchors (+12 cases).
- **Done when:** Today's audited FPs drop; eval precision/recall stay 1.000; unit
  tests cover the new gates.

### B-055 — Daily feed audit: BC/Denmark/MS capital region, Brunswick/Scotia, WI Troy, Washington Park AZ, Saratoga venues
- **Status:** done ([#25](https://github.com/chriscarrollsmith/capital-region-feed/pull/25))
- **Why:** 2026-07-28 audit of last-24h feed (~142 posts) found active FPs after #24:
  Victoria BC CFAX “capital region” (`#yyj`/`#BCpoli`), Copenhagen “Capital Region Of
  Denmark” jobs, Mississippi “Capital Region Bureau”, New Brunswick/Nova Scotia
  `multi_local_places` via Brunswick+Scotia, Wisconsin East Troy+Waterford `#wiwx`,
  bare Washington Park AZ (`classifier:local_micro`), and University of Galway cards
  with a New York world mention. Rematch also dropped true Saratoga Race Course /
  SPAC tourism posts (`ambiguous_no_context:saratoga`).
- **Work:**
  - Expand Canadian capital-region conflict to BC cues; hard-negative Denmark /
    Mississippi bureau phrases.
  - Lookbehind so Nova Scotia / New Brunswick do not unlock Scotia/Brunswick.
  - Gate WI East Troy+Waterford multi-local; Galway Ireland conflict.
  - Move bare Washington Park to collision micros; keep farmers-market distinctive.
  - Strong-positive Saratoga Race Course / SPAC / Oklahoma Training Track; allowlist
    Saratoga tourism handles.
  - Grow eval with 2026-07-28 FP/TP anchors (+14 cases).
- **Done when:** Audited FPs drop; Saratoga venue FNs keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-056 — Daily feed audit: Bethlehem PA, Galway United, Albany County WY bracket, Clark/Lark, Proctor
- **Status:** done ([#26](https://github.com/chriscarrollsmith/capital-region-feed/pull/26))
- **Why:** 2026-07-29 audit of last-24h feed (63 posts) found active FPs after #25:
  Bethlehem PA tour dates unlocked by NYC context, League of Ireland
  `Galway United` + Waterford scorelines via `multi_local_places`, Cheyenne NWS
  Albany County alerts tagged `[WY]` / Laramie (prior WY gate missed brackets),
  Chicago Clark Street via `lark street` substring micro, and Dr. Sian Proctor
  matching `\bproctors?\b` venue. Rematch also surfaced `#SPAC` + Saratoga as a
  recall gap versus full “Saratoga Performing Arts Center” phrasing.
- **Work:**
  - Bethlehem PA conflict helper; expand Galway Ireland to United/FC + Waterford.
  - Albany County WY conflict accepts `[WY]` and Laramie.
  - Word-boundary `\blark street`; require `\bproctors\b` (theatre), not surname.
  - Strong-positive `#spac` co-occurring with Saratoga.
  - Grow eval with 2026-07-29 FP/TP anchors.
- **Done when:** Audited FPs drop; `#SPAC`+Saratoga keeps; eval P/R stay 1.000;
  unit tests cover the new gates.


### B-057 — Daily feed audit: troy weight, MD capital region, SPAC Springs, Museum of Racing, New Albany bus
- **Status:** done ([#28](https://github.com/chriscarrollsmith/capital-region-feed/pull/28))
- **Why:** 2026-07-30 audit of last-day feed (34 posts; feed quiet after ~11:00 UTC) found active FPs after #26:
  antique "10.8 troy" + NYC kept as Troy NY, and Maryland "capital region" listings for
  Montgomery / Prince George's counties via bare `capital region` strong positive. Rematch
  also dropped true Cap Region posts: Saratoga Springs Performing Arts Center, National
  Museum of Racing, racing "debut at Saratoga", and Empire State Plaza coverage blocked by
  hard-negative `New Albany Bus Station`.
- **Work:**
  - Exclude troy weight (`troy oz` / digit-bounded `troy`) from ambiguous Troy place hits.
  - MD/DC capital-region conflict helper (Prince George's / Maryland / DMV cues).
  - Strong-positive SPAC with optional Springs; Museum of Racing; debut at Saratoga.
  - `new albany` hard-negative exception for bus station/terminal/depot.
  - Grow eval with 2026-07-30 FP/TP anchors.
- **Done when:** Audited FPs drop; Saratoga/Empire State Plaza FNs keep; eval P/R stay 1.000;
  unit tests cover the new gates.

---

### B-059 — Daily feed audit: Victoria CRD, Clifton Park UK, Galway tourism, N.Y./NYS, troy-
- **Status:** done ([#32](https://github.com/chriscarrollsmith/capital-region-feed/pull/32))
- **Why:** 2026-08-01 audit of last-24h AppView feed (~126 posts) found active FPs and
  wire-dateline recall gaps after #28:
  Greater Victoria / Livable CRD "capital region" via Times Colonist cards; Yorkshire/Durham
  cricket at Clifton Park (England); Ireland tourism itineraries (Dingle/Galway/Kinsale)
  unlocked by NYC; hyphenated `troy-` artist domains with "New York" art titles; and
  `N.Y.` / `NYS` failing to supply NY context so `SARATOGA SPRINGS, N.Y.` / bare Albany+NYS
  dropped.
- **Work:**
  - Expand Canadian capital-region geo cues (Greater Victoria, Livable CRD, timescolonist).
  - Clifton Park UK cricket conflict helper (Yorkshire / Durham / cricket).
  - Broaden Galway Ireland cues (Ireland, VisitIreland, Wild Atlantic Way, Dingle, Kinsale).
  - Treat `N.Y.` and `NYS` as NY context; wire dateline strong positives for Albany/Saratoga/Troy.
  - Ignore hyphenated `troy-` names/domains in ambiguous Troy matching.
  - Grow eval with 2026-08-01 FP/TP anchors.
- **Done when:** Audited FPs drop; `N.Y.`/`NYS` Cap Region posts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-060 — Daily feed audit: Malta/Rotterdam AIS, LA/PA capital region
- **Status:** done ([#33](https://github.com/chriscarrollsmith/capital-region-feed/pull/33))
- **Why:** 2026-08-02 audit of last-24h AppView feed (~102 posts) found active FPs after #32:
  European AIS `Flag: Malta` + `Dest.: ROTTERDAM` unlocked `multi_local_places` (Town of
  Malta/Rotterdam NY collisions); WBRZ Baton Rouge weather kept on bare `Capital Region`
  (often with no LA cue in the body); Harrisburg `Capital Region Water` /
  `Pennsylvania Capital Region` also kept. Rematch already dropped stale Malta/Troy MI /
  Jacksonville Brunswick rows from prior gates. No new Cap Region FNs in the window
  (search misses were replies, MD/Canadian capital-region drops, or Proctor surname).
- **Work:**
  - Malta/Europe AIS conflict helper (MMSI / VesselAlert / Flag: Malta / LMML / Portugal).
  - Louisiana capital-region conflict (Baton Rouge / WBRZ handle gate).
  - Pennsylvania capital-region conflict + hard-negative `Capital Region Water`.
  - Grow eval with 2026-08-02 FP/TP anchors.
- **Done when:** Audited FPs drop; Malta/Rotterdam NY counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-061 — Daily feed audit: Sacramento/Korea capital region, Rotherham Clifton Park, Snowbirds, Caffe Lena
- **Status:** done ([#34](https://github.com/chriscarrollsmith/capital-region-feed/pull/34))
- **Why:** 2026-08-04 audit of last-24h AppView feed (~171 posts since 2026-08-03T09:00Z)
  found active FPs after #32/#33: Sacramento Bee / Seoul–Gyeonggi "capital
  region"; Times Colonist Snowbirds / Parkland Secondary cards; Rotherham Show at Clifton
  Park (England) beyond the cricket-only UK gate. Also restored recall for Caffe Lena and
  High Rock Park Pavilions in Saratoga Springs without `, NY`. WBRZ Baton Rouge remains
  covered by the B-060 Louisiana gate.
- **Work:**
  - California capital-region conflict (Sacramento / SacBee handle).
  - Korea capital-region conflict (Seoul / Gyeonggi / Greater Seoul).
  - Expand Clifton Park UK cues (Rotherham / .gov.uk / South Yorkshire).
  - Expand Canadian capital-region cues (Snowbirds, Parkland Secondary, timescolonist handle).
  - Strong positives for `Caffe Lena` and High Rock Park + Saratoga.
  - Grow eval with 2026-08-04 FP/TP anchors.
- **Done when:** Audited FPs drop; Saratoga venue FNs keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-062 — Daily feed audit: Ukrainian capital region, Montreal Scotia, Watervliet MI, The Egg
- **Status:** done ([#35](https://github.com/chriscarrollsmith/capital-region-feed/pull/35))
- **Why:** 2026-08-05 audit of last-24h AppView feed (~190 posts since 2026-08-04T09:00Z)
  found active FPs after #32/#33/#34: AP/wire "Ukrainian capital
  region" / Kyiv mirrors (~10 keeps); Osheaga Scotia Forest Stage and Cinéma Banque Scotia
  Montréal + New York plot unlocked Village of Scotia; Galway tourism with "Irish" (not
  "Ireland") + New York; Watervliet, MI hospital jobs via bare `watervliet` entity/strong.
  FN: The Egg + Albany tour footnotes without an explicit NY token.
- **Work:**
  - Ukraine capital-region conflict + hard-negative `ukrainian capital region`.
  - Scotia Montreal conflict (Banque Scotia / Osheaga / Parc Jean-Drapeau).
  - Expand Galway Ireland cues (`irish`, day-tripping from Galway).
  - Gazetteer `watervliet_mi` + MI conflict helper / hard-negative block.
  - Strong positive for The Egg co-occurring with Albany.
  - Grow eval with 2026-08-05 FP/TP anchors.
- **Done when:** Audited FPs drop; Scotia/Watervliet/Egg Cap Region counterparts keep;
  eval P/R stay 1.000; unit tests cover the new gates.

### B-063 — Daily feed audit: Rotherham Watersplash, LA Ascension/WBRZnews2, Sudan, Schenectady hashtags, River Street
- **Status:** done ([#36](https://github.com/chriscarrollsmith/capital-region-feed/pull/36))
- **Why:** 2026-08-06 audit of last-24h AppView feed (~234 posts since 2026-08-05T09:00Z)
  found active FPs after #32/#33/#34/#35: Rotherham council
  Clifton Park Watersplash (handle omitted "Rotherham" in body); Ascension Parish /
  Prairieville–Sorrento–St. Amant "Capital Region" storage ads; `wbrznews2` Capital Region
  race qualifying (prior `\bwbrz\b` handle gate missed the prefix); Sudan/Khartoum
  "capital region" UNEP cards; `#schenectadyparkcleanup` hashtag stuffing via bare
  `schenectady` substring; Canadian River Street / Quill & Quire Instagram via distinctive
  `river street` micro. Also closed hyphenated `Brussels-Capital Region`. No new Cap Region
  FNs in the window (search misses were off-region capital-region drops or non-local).
- **Work:**
  - Expand Clifton Park UK cues (`watersplash`) + `rotherham` author_handle gate.
  - Expand Louisiana capital-region cues (Ascension / Prairieville / Sorrento / St. Amant)
    and WBRZ handle prefix (`wbrznews2`).
  - Sudan/Khartoum capital-region conflict + hard-negative phrases.
  - Word-boundary `schenectady` / `guilderland` / `niskayuna` / `watervliet` strong positives.
  - Scrub Canadian River Street / Quill & Quire cues from classifier micros.
  - Hyphen-aware `Brussels-Capital Region` hard negative.
  - Grow eval with 2026-08-06 FP/TP anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-064 — Daily feed audit: Bogotá Capital District, MD Banner, CFAX, Virginia, Disney Saratoga
- **Status:** done ([#37](https://github.com/chriscarrollsmith/capital-region-feed/pull/37))
- **Why:** 2026-08-07 audit of last-24h AppView feed (~276 posts since 2026-08-06T09:00Z)
  found active FPs after #32/#33/#34/#35/#36: Bogotá Capital District
  flight trackers; Maryland Banner MoCo/PG County "capital region" weekend guides (Olney /
  National Harbor; handle omitted Maryland); CFAX Victoria BC capital-region call-ins with
  `#yyj` beyond the prior 160-char window; Virginia Spanberger/Dominion "Capital region";
  Disney Saratoga Springs / Treehouse Villas via hyphenated WDW URLs unlocking
  `multi_local_places` from nested `saratoga` ⊂ `saratoga springs`. No new matcher FNs
  (The Egg + Albany search hit was an indexing gap; matcher already keeps).
- **Work:**
  - Colombia Capital District conflict + hard-negative phrases.
  - Expand MD/DC cues (Olney Theatre, National Harbor) + `bannermoco` /
    `bannerpgcounty` author_handle gates.
  - Widen Canadian capital-region window to 240 + `cfax` handle gate.
  - Virginia capital-region conflict (Spanberger / Dominion / Richmond).
  - Disney Saratoga Springs conflict + collapse nested ambiguous tokens for multi_local.
  - Grow eval with 2026-08-07 FP/TP anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-065 — Daily feed audit: Center Square wire/Hollywood, Ottawa Citizen, Albany GA, Waterford CT, Donna Troy, Loudonville OH, Reinvent Albany
- **Status:** done ([#38](https://github.com/chriscarrollsmith/capital-region-feed/pull/38))
- **Why:** 2026-08-08 audit of last-24h AppView feed (~185 posts since 2026-08-07T09:03Z)
  found active FPs after #37: Illinois "The Center Square" dash bylines + Hollywood Squares /
  Paul Lynde "center square" classifier keeps; Ottawa Citizen "capital region" (handle/domain
  omitted from prior Canadian gate); Nielsen `Albany GA` + Brunswick `multi_local_places`
  (gazetteer lacked comma-less `albany ga`); Waterford CT beach + New London unlocked via
  Long Island NY context; Donna Troy comic + New York; Loudonville, OH HVAC via bare
  `loudonville` strong positive; Reinvent Albany NYC advocacy via `albany_with_ny_context`.
  No new matcher FNs in Cap Region search (non-reply) for the window.
- **Work:**
  - Expand Center Square wire scrub (dash bylines) + Hollywood Squares / Paul Lynde scrub.
  - Ottawa Citizen domain + `ottawacitizen` author_handle Canadian capital-region gate.
  - Gazetteer `albany ga` (and peer no-comma state surfaces) + hard-negative `albany ga`.
  - Waterford CT conflict (New London / Hartford Tpke / Connecticut).
  - Exclude `Donna Troy` from troy ambiguous place matching.
  - Hard-negative `loudonville, OH` and `reinvent albany` / `reinventalbany`.
  - Grow eval with 2026-08-08 FP/TP anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-066 — Daily feed audit: Iceland/Japan capital region, drought burnt hills, Roblox Rensselaer, rowonebrand, E Greenbush
- **Status:** done ([#39](https://github.com/chriscarrollsmith/capital-region-feed/pull/39))
- **Why:** 2026-08-09 audit of last-24h AppView feed (~176 posts since 2026-08-08T09:00Z)
  found active FPs after #38: Iceland Reykjavik "capital region" / Capital Region Police
  (`mbl.is`); Japanese senryu "capital district"; image alt `drought/burnt hills` unlocking
  Burnt Hills strong positive; Roblox `Rensselaer County` game maps; rowonebrand Albany
  city-list spam via `albany_with_ny_context`. FN: NWS `E Greenbush` / `N Greenbush`
  abbreviations missed `east|north greenbush` strong positives.
- **Work:**
  - Iceland capital-region conflict + hard-negative phrases.
  - Japan capital-district conflict (senryu / banzai / CJK window).
  - Burnt Hills descriptive (drought/wildfire) conflict.
  - Rensselaer County + Roblox conflict (entity + strong paths).
  - Hard-negative `rowonebrand`.
  - Strong-positive aliases `E.? Greenbush` / `N.? Greenbush`.
  - Grow eval with 2026-08-09 FP/TP anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-067 — Daily feed audit: Finland/Australia/Atlanta capital region, Malta Gozo film, Rotterdam NL, LOI, Loudonville OH hashtags, Aging journal, Delmar Ave
- **Status:** done ([#40](https://github.com/chriscarrollsmith/capital-region-feed/pull/40))
- **Why:** 2026-08-10 audit of last-24h AppView feed (~159 posts since 2026-08-09T09:00Z)
  found active FPs after #39: Helsinki HSL "capital region"; Canberra Rise Above Capital
  Region Cancer Relief; Atlanta ICE "capital region"; Malta/Gozo film tourism unlocking
  `multi_local` via the film title Troy; Rotterdam NL ArchDaily + ODA New York;
  League of Ireland Galway+Waterford fixture lists; `#Ohio`+`#Loudonville` strong
  positives; PubMed `Aging (Albany NY)` journal; USPS `DELMAR AVE` street + unrelated NY.
  Cap Region search found no new matcher FNs in the window (non-reply).
- **Work:**
  - Finland / Australia / Georgia-Atlanta capital-region conflicts + hard-negative phrases.
  - Expand Malta/Europe cues (Gozo / Netherlands / ArchDaily); stop bare Troy/New York
    from canceling the Europe conflict.
  - Expand Galway Ireland cues for LOI club lists (Derry City, Dundalk, Shels, Bohs).
  - Loudonville + `#Ohio` conflict; hard-negative `Aging (Albany NY)` and `Delmar Ave`.
  - Deduplicate accidental redefinitions of LA–Sudan capital-region regexes.
  - Grow eval with 2026-08-10 FP/TP anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-068 — Daily feed audit: DC Snipers capital region, PNG National Capital District, Troy Avenue, Bay Area Albany
- **Status:** done ([#41](https://github.com/chriscarrollsmith/capital-region-feed/pull/41))
- **Why:** 2026-08-11 audit of last-24h AppView feed (~181 posts since 2026-08-10T09:00Z)
  found active FPs after cherry-picking #40: Montgomery County MD `mymcmedia` DC Snipers
  "capital region" exhibit; Papua New Guinea `National Capital District` / Port Moresby
  health-authority wire (substring of Cap District strong positive); Brooklyn Troy Avenue
  + East New York / Crown Heights unlocking `ambiguous_with_context:troy`; Bay Area Albany
  (Piedmont/Atherton) + "new york city" consolidation talk → `albany_with_ny_context`.
  Cap Region search found no new matcher FNs in the window (non-reply). Intentional keeps
  include ROTTERDAM, NY (WRGB) republished on europesays.nl and Albany N.Y. Uganda wire.
- **Work:**
  - Expand MD/DC capital-region cues (`DC Snipers`, National Law Enforcement Museum) +
    `mymcmedia` handle gate.
  - Gazetteer + hard-negative `national capital district` / PNG conflict helper.
  - Hard-negative `Troy Avenue` / `Troy Street` (mirror Delmar Ave).
  - Bay Area Albany conflict before `albany_with_ny_context`.
  - Grow eval with 2026-08-11 FP/TP anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-199 — Daily feed audit: Troy MO Saratoga / statewide NYE / Queens–Schenectady FPs; keep ALY extends
- **Status:** done ([#182](https://github.com/chriscarrollsmith/capital-region-feed/pull/182))
- **Why:** 2026-12-31 audit of last-24h AppView feed (~65 posts) found matcher
  FPs: Troy MO / Lincoln County citizen-portal card glued onto Saratoga County
  Animal Shelter; Democrat and Chronicle statewide NYE fireworks roundup listing
  Albany among NYC / Buffalo / Rochester / Syracuse; Queens Christmas shooting
  blog with Schenectady only as catch location. Planned FN AppView slate (8)
  found 0 Cap Region floor misses (``#Saratoga`` blocked). Opportunistic
  ``Schroon River`` search surfaced NWS Albany ``ALY extends`` IEMbot flood
  lines the floor dropped. Not counted: allowlisted Times Union / NEWS10 / WNYT;
  intentional NWS Albany CWA; Banner MoCo MD capital-region residual already
  hard-negatived; Cap Region TPs (Mechanicville derailment, Yaddo, UAlbany,
  East Greenbush Garelick, Collar City / Red Front). Folds unmerged #181 onto tip.
- **Work:**
  - Extend `_rensselaer_troy_mo_conflict` to Saratoga County glue; apply on
    ``saratoga_county_ny`` entity path.
  - Add `_albany_statewide_multi_metro_events_conflict` and
    `_schenectady_nyc_borough_crime_conflict`.
  - Strong positives: ``ALY extends|issues|expires|continues|updates``; Schroon River.
  - Grow eval + fn_search log/strategies; fold #181.
- **Done when:** Audited FPs drop; ALY extends / Schroon River FNs keep; Ballston
  Spa shelter / First Night Plaza / Schenectady PD counterparts keep; eval P/R
  stay 1.000; unit tests cover the gates.

### B-198 — Daily feed audit: Burnt Hills multi-school / mansion vacate FPs; keep Washington Co / Lake George
- **Status:** done ([#181](https://github.com/chriscarrollsmith/capital-region-feed/pull/181))
- **Why:** 2026-12-30 audit of last-24h AppView feed (~67 posts) found matcher
  FPs: SBLive statewide girls-wrestling gallery listing Burnt Hills-Ballston Lake
  beside Brockport / Canandaigua / Cicero-North Syracuse / Fairport under
  ``featuring schools:``; Cuomo refuse-to-vacate governor's mansion metonym kept
  via Albany + mansion strong positive. Planned FN AppView slate (8) found 0 Cap
  Region floor misses (three hashtag queries blocked; Price Chopper hits already
  kept). Opportunistic ``Washington County NY`` / ``Fort Edward`` / ``Lake George``
  / ``Cairo NY`` / ``Greenwich NY`` searches surfaced Cap Region floor misses
  (Washington Co LSR cluster; Great Escape / Fort William Henry; Cairo tourism;
  NWS Albany ``ALY cancels`` Windham VT CWA). Also gated Yorkshire Black Dyke Band
  Queensbury unlocked by ``New York Staff Band``. Not counted: allowlisted Times
  Union / NEWS10; intentional NWS Albany / Cap Region TPs (Northern Lights Clifton
  Park, Yaddo, Siena, Schuylerville, UAlbany). Folds unmerged #180 onto tip.
- **Work:**
  - Add `_burnt_hills_multi_school_roster_conflict` and
    `_albany_governors_mansion_vacate_conflict`.
  - Strong positives: Washington Co NY / Fort Edward / Fort Ann; Lake George NY /
    Fort William Henry / Great Escape; ``ALY cancels``; Greene County / Cairo NY.
  - Extend `_queensbury_uk_conflict` for Black Dyke Band.
  - Grow eval + fn_search log/strategies; fold #180.
- **Done when:** Audited FPs drop; Washington Co / Lake George / Cairo / ALY
  cancels FNs keep; BH host and mansion-crime counterparts keep; Lake George NB
  stays out; eval P/R stay 1.000; unit tests cover the gates.

### B-197 — Daily feed audit: WRGB statewide dental FP; keep Tomhannock / Old Saratoga
- **Status:** done ([#180](https://github.com/chriscarrollsmith/capital-region-feed/pull/180))
- **Why:** 2026-12-29 audit of last-24h AppView feed (~63 posts) found matcher
  FP: NewsBreak statewide dental hygienist / ``joins 40 other states`` wire kept
  solely via ``Source: WRGB`` strong positive. Planned FN AppView slate (8)
  found 0 Cap Region floor misses (three hashtag queries blocked). Opportunistic
  ``Tomhannock`` / ``Old Saratoga`` searches surfaced Cap Region floor misses
  (Rensselaer County reservoir photo; Knox campaign / ``#SaratogaCounty``).
  Not counted: allowlisted Times Union / NEWS10; NWS Albany intentional CWA;
  soft-prior Herkimer / Philip Schuyler author residuals; Cap Region TPs
  (Garelick Farms East Greenbush, Verdile's Lansingburgh, Canfield Casino,
  Guilderland / Westmere protests, Caffé Lena). Folds unmerged #179 onto tip.
- **Work:**
  - Extend `_local_tv_albany_national_source_conflict` for statewide
    multi-state / dental hygienist block-anesthesia wires under Source: local TV.
  - Strong positives: Tomhannock Reservoir; Old Saratoga; ``#SaratogaCounty``.
  - Grow eval + fn_search log/strategies; fold #179.
- **Done when:** Audited WRGB statewide dental FP drops; Tomhannock / Old
  Saratoga FNs keep; Lark Street / Troy Source: WRGB counterparts keep; Bronx
  Melrose stays out; eval P/R stay 1.000; unit tests cover the gates.

### B-196 — Daily feed audit: Albany NYC travel-search foil FP; keep Schoharie/Esperance
- **Status:** done ([#179](https://github.com/chriscarrollsmith/capital-region-feed/pull/179))
- **Why:** 2026-12-28 audit of last-24h AppView feed (~62 posts) found matcher
  FP: travel-app rant that a good ``New York`` / ``NYC`` search must not
  ``suggest Albany as the first result`` kept via ``albany_with_ny_context``.
  Planned FN AppView slate (8) found 0 Cap Region floor misses
  (`#CapitalRegion` blocked). Opportunistic ``Esperance NY`` / ``Schoharie
  Creek`` / ``Schoharie`` searches surfaced Cap Region floor misses (trail
  card + Schoharie County weather alerts in the NWS Albany CWA). Not counted:
  allowlisted Times Union / NEWS10; NWS Albany intentional CWA; Capitol×Salazar
  and Times Union×Constantino residuals already gated on folded #178 tip;
  soft-prior Speculator; Cap Region TPs (Lark Hall, Proctors, William Kennedy,
  Price Chopper, Schenectady Hollywood, Waterford). Folds unmerged #178 onto tip.
- **Work:**
  - Add `_albany_nyc_search_foil_conflict` before ``albany_with_ny_context``.
  - Strong positives: Schoharie County / Schoharie Creek / Esperance, NY.
  - Grow eval + fn_search log; fold #178.
- **Done when:** Audited travel-search foil FP drops; Schoharie/Esperance FNs
  keep; NYC→Albany / plaza counterparts keep; French espérance stays out;
  eval P/R stay 1.000; unit tests cover the gates.

### B-195 — Daily feed audit: Schliemann site-of-Troy FP; keep Fort Miller
- **Status:** done ([#178](https://github.com/chriscarrollsmith/capital-region-feed/pull/178))
- **Why:** 2026-12-27 audit of last-24h AppView feed (~69 posts) found matcher
  FP: Heinrich Schliemann / ``site of Troy`` archaeology card kept via bare
  ``city of Troy`` strong positive (ancient Troy gate required Turkey /
  ``ancient city`` tokens). Planned FN AppView slate (8) found 0 Cap Region
  floor misses (`#TroyNY` blocked). Opportunistic ``Fort Miller`` search
  surfaced 1 Cap Region floor miss (Knox diary / William Duer house). Not
  counted: allowlisted Times Union / NEWS10; NWS Albany intentional CWA;
  Capitol×Salazar leadership residual already gated on folded #177 tip;
  soft-prior Speculator. Folds unmerged #177 onto tip.
- **Work:**
  - Extend `_troy_ancient_conflict` / Troy person-name ancient cues for
    Schliemann and site-of-Troy dig / artefact windows.
  - Strong positive: Fort Miller (Washington County).
  - Grow eval + fn_search log; fold #177.
- **Done when:** Audited Schliemann FP drops; Fort Miller FN keeps; City of
  Troy NY counterparts keep; eval P/R stay 1.000; unit tests cover the gates.

### B-194 — Daily feed audit: bare Northshire VT FP; keep SPAC 2004 / Troy Rewind / Hudson alt
- **Status:** done ([#177](https://github.com/chriscarrollsmith/capital-region-feed/pull/177))
- **Why:** 2026-12-26 audit of last-24h AppView feed (~66 posts) found matcher
  FP: bare `Northshire Bookstore` hometown card (Manchester VT / no Cap Region
  co-context) kept via `\bnorthshire\b` strong positive. Planned FN AppView
  slate (8) found 1 Cap Region floor miss (`SPAC 2004` jam reminiscence; year
  cue only matched two-digit seasons). Soft-prior residuals with clear text
  cues: `Troy Rewind` holiday hours and Troy + Hudson river photo alt. Not
  counted: allowlisted Times Union / NEWS10 / Casey Seiler / Paul Tonko; NWS
  Albany intentional CWA keeps; Cap Region TPs (Green Island CPR, Legionnaires
  Latham, Santa Speedo, Albany Pine Bush, Niskayuna schools). `#TroyNY`
  blocked (searchPosts 400). Folds unmerged #176 onto tip.
- **Work:**
  - Narrow Northshire to Saratoga / Broadway / Cap Region co-context.
  - Extend SPAC season years to four digits; jam-band co-occurrence cue.
  - Strong positives: Troy Rewind; Troy ↔ Hudson river window.
  - Grow eval + fn_search log; fold #176.
- **Done when:** Audited FP drops; SPAC 2004 / Troy Rewind / Hudson-alt FNs
  keep; Saratoga Northshire counterparts keep; eval P/R stay 1.000; unit tests
  cover the new gates.

### B-193 — Daily feed audit: multi-metro nursing hire FP; keep if-not KALB ACARS
- **Status:** done ([#176](https://github.com/chriscarrollsmith/capital-region-feed/pull/176))
- **Why:** 2026-12-25 audit of last-24h AppView feed (~91 posts) found matcher
  FP: statewide DOH nursing-home surveyor hire listing Syracuse / Albany /
  Central Islip / New Rochelle / NYC kept via `albany_with_ny_context`. Planned
  FN AppView slate (8) found 2 Cap Region floor misses (ACARS `if not KALB` /
  Air to Ground alternate cards; `#CapitalRegion` blocked; Victorian Stroll hit
  was SF travel). Not counted: allowlisted Times Union / NEWS10 / Casey Seiler;
  NWS Albany intentional; soft-prior residuals (Herkimer / Eagle Bay); live-index
  Albany-dateline data-center moratorium gated on #175 tip. Folds unmerged #175
  onto tip.
- **Work:**
  - Statewide multi-metro hiring conflict; extend KALB ACARS `if not` / Air to
    Ground strong cues; grow eval + fn_search log; fold #175.
- **Done when:** Audited FP drops; Albany County / Lark Street hire rescues and
  KALB ACARS keep; eval P/R stay 1.000; unit tests cover the new gates.

### B-192 — Daily feed audit: Albany dateline Hochul pardon / Today-in-Albany bills metonym
- **Status:** done ([#175](https://github.com/chriscarrollsmith/capital-region-feed/pull/175))
- **Why:** 2026-12-24 audit of last-24h AppView feed (~88 posts) found matcher
  FPs: `Albany, Dec …` SocialNews dateline on statewide Hochul celebrity pardon
  (50 Cent); `Today in Albany` + bills introduced / `#NYleg` Statehouse Sunshine
  legislature-tally metonym. Planned FN AppView slate (8) found 0 Cap Region
  floor misses (`#CapitalRegion` / `#TroyNY` / `#Saratoga` blocked; Grafton Lakes
  hit was NH flood warning; others empty). Not counted: allowlisted Times Union /
  NEWS10 / Casey Seiler; NWS Albany intentional; Cap Region TPs (William Kennedy;
  Schenectady missing-person listing; Empire State Plaza; Stewart’s Shops).
  Folds unmerged #173 onto tip.
- **Work:**
  - Albany wire statewide pardon gate; Today-in-Albany + bills / `#NYleg`
    statehouse-metonym patterns; grow eval + fn_search log; fold #173.
- **Done when:** Audited FPs drop; Plaza / Lark Street / Common Council rescues
  keep; eval P/R stay 1.000; unit tests cover the new gates.

### B-191 — Daily feed audit: measles / stalking / period products / journalism tax / DEC fishing / TU upstate; keep from Saratoga Springs
- **Status:** done ([#173](https://github.com/chriscarrollsmith/capital-region-feed/pull/173))
- **Why:** 2026-12-23 audit of last-24h AppView feed (~54 posts) found matcher
  FPs: Albany dateline on statewide measles outbreak; `ALBANY, N.Y.` / `ALBANY –`
  Hochul stalking/DV and period-products packages; `ALBANY, N.Y.` journalism tax
  credit; `ALBANY, N.Y.` + Troy Record masthead on statewide DEC fishing rules;
  bare Times Union on statewide upstate refugee copy. Planned FN AppView slate
  (8) found 1 Cap Region floor miss (`from Saratoga Springs` travel;
  `#CapitalRegion` blocked; Palace Theatre / KALB / others off-region or empty).
  Salazar Capitol / Waymo lobbying Albany already gated on #172 tip. Soft-prior
  residuals (Empire Report Albany to-do; CREEP Act) not counted. Folds unmerged
  #172 onto tip.
- **Work:**
  - Albany dateline measles / journalism-tax / DEC-fishing gates; Hochul policy
    topics for stalking / period products; Times Union upstate-refugee gate.
  - Strong cue `from Saratoga Springs`; grow eval + fn_search log; fold #172.
- **Done when:** Audited FPs drop; Plaza / Lark Street / Capital Region measles
  rescues keep; eval P/R stay 1.000; unit tests cover the new gates.

### B-190 — Daily feed audit: Capitol Dignity / dateline Hochul policy / WRGB / metonym
- **Status:** done ([#172](https://github.com/chriscarrollsmith/capital-region-feed/pull/172))
- **Why:** 2026-12-22 audit of last-24h AppView feed (~67 posts) found matcher
  FPs: Hochul×Capitol file photo on Traveling With Dignity Act; State Street
  government-buildings file photo on Medicaid social adult day care; Capitol
  file photo on statewide LE technology grants; Capitol-in-Albany photo on
  Mamdani/Salazar Senate leadership; `shake up Albany` / `lobbying Albany`
  statehouse metonyms; `ALBANY, N.Y.` / `ALBANY, NEW YORK` datelines on One
  Fair Price veto, data-center op-ed, veterans home-care signing, and
  Hochul×AOC endorsement; WRGB about-boilerplate `Albany, New York` under a
  statewide search-warrant card. Planned FN AppView slate (8) found 0 Cap
  Region floor misses (`#TroyNY` blocked; Saratoga Springs / GlobalFoundries /
  Price Chopper / KALB off-region or already kept). Soft-prior residuals
  (Cooperstown; Almanack wood frog) not counted. Folds unmerged #171 onto tip.
- **Work:**
  - Extend Capitol file-photo topics / captions; LE-grant and Senate-leadership gates.
  - Albany dateline × Hochul statewide policy gate; WRGB boilerplate scrub gate.
  - Statehouse metonym: shake up / lobbying Albany; grow eval + fn_search log.
- **Done when:** Audited FPs drop; Plaza / Lark Street / City of Albany rescues
  keep; eval P/R stay 1.000; unit tests cover the new gates.

### B-189 — Daily feed audit: Capitol search warrants / Troy Tribune / Albany officials energy
- **Status:** done ([#171](https://github.com/chriscarrollsmith/capital-region-feed/pull/171))
- **Why:** 2026-12-21 audit of last-24h AppView feed (~39 posts) found matcher
  FPs: Hochul×Capitol file photo on statewide online-platform search-warrant
  deadline; `Troy Times Tribune` masthead on phishing aggregator card
  (`ambiguous_with_context:troy`); `Albany officials` + NYISO / State Senate
  Energy Crossroads statewide metonym (`albany_with_ny_context`). Planned FN
  AppView slate (8) found 0 Cap Region floor misses (`#CapitalRegion` blocked;
  Saratoga Springs / upstateny / Caroline Street / KALB off-region or empty).
  Soft-prior residuals (Essex Almanack; Town of Russia; troyrewind Krampus)
  not counted as new matcher FPs. Folds unmerged #170 onto tip.
- **Work:**
  - Extend Hochul×Capitol file-photo topics for search warrants / online platforms.
  - Troy Times Tribune masthead attribution gate with Cap Region rescues.
  - Albany officials × statewide energy / NYISO gate with civic rescues.
  - Grow eval + fn_search log; fold #170 onto tip.
- **Done when:** Audited FPs drop; Plaza / downtown Troy / Lark Street rescues
  keep; eval P/R stay 1.000; unit tests cover the new gates.

### B-188 — Daily feed audit: Albany ABC Rochester / TU Constantino; Caffe Lena + Broadway Deli
- **Status:** done ([#170](https://github.com/chriscarrollsmith/capital-region-feed/pull/170))
- **Why:** 2026-12-20 audit of last-24h AppView feed (~41 posts) found matcher
  FPs: `Albany's ABC affiliate reports` attribution under Rochester / Monroe /
  Lake Ontario suit (`albany_with_ny_context`); bare `Times Union` /
  `Albany Times Union` masthead on North Country Constantino cards. Planned FN
  AppView slate (8) found 2 Cap Region floor misses on `Saratoga Springs`
  (`@caffelena` compact handle; Broadway Deli arcade alt); three hashtag queries
  blocked. Soft-prior residuals (Town of Webb; Bushwick Daily podium already
  gated in #169) not counted as new matcher FPs. Folds unmerged #169 onto tip.
- **Work:**
  - Albany ABC-affiliate remote gate for Rochester / Monroe / Lake Ontario.
  - Times Union × North Country / Constantino gate with Cap Region rescues.
  - Compact `caffelena` / `in Saratoga Springs at` / Broadway Deli strong cues.
  - Grow eval + fn_search log; fold #169 onto tip.
- **Done when:** Audited FPs drop; Troy / Plaza / Lark Street rescues keep;
  Caffe Lena + Broadway Deli keep; eval P/R stay 1.000; unit tests cover the
  new gates.

### B-187 — Daily feed audit: Capitol vaccine / Senate podium / year-end / 100-foot rule
- **Status:** done ([#169](https://github.com/chriscarrollsmith/capital-region-feed/pull/169))
- **Why:** 2026-12-19 audit of last-24h AppView feed (~48 posts) found matcher
  FPs: statewide vaccine-provider liability wire via Capitol file photo + Hochul;
  Bushwick Daily statewide surcharge with `State Senate podium in Albany` alt;
  WNYC `left for Albany to accomplish` / Albany Year-End Roundup legislature
  metonym; Renewable Heat Now `ALBANY, NY` dateline on statewide 100-foot rule /
  natural-gas energy copy. Planned FN AppView slate (8) found no Cap Region
  floor misses (`#TroyNY` blocked; Glenville/North Broadway/KALB off-region).
  Folds unmerged #168 onto tip.
- **Work:**
  - Extend Hochul×Capitol file-photo topics for vaccine / liability protections.
  - Statehouse metonym for year-end / to-accomplish and Senate podium captions.
  - Albany wire statewide energy gate for 100-foot rule / utility gas datelines.
  - Grow eval + fn_search log; fold #168 onto tip.
- **Done when:** Audited FPs drop; plaza / Common Council / Lark Street rescues
  keep; eval P/R stay 1.000; unit tests cover the new gates.

### B-186 — Daily feed audit: Banner MoCo DID capital-region; Grafton Lakes hashtag
- **Status:** done ([#168](https://github.com/chriscarrollsmith/capital-region-feed/pull/168))
- **Why:** 2026-12-18 audit of last-24h AppView feed (~39 posts) found a matcher
  FP: Maryland Banner MoCo `Things to do in the capital region` kept via bare
  `capital region` strong positive because Jetstream is DID-only and the existing
  `bannermoco` handle gate never fires at ingest. Floor also missed
  `#GraftonLakesStatePark` compact hashtag (spaced `Grafton Lakes` already
  folded from #166/#167). Planned FN AppView slate (8) found no Cap Region floor
  misses (`#Saratoga` blocked; Queensbury/KALB off-region). Exploratory
  `Grafton Lakes` confirmed the park FN. Folds unmerged #167 onto tip.
- **Work:**
  - DID set for Banner MoCo / PG / MyMCMedia on capital-region conflict.
  - Strong positive compact `#GraftonLakesStatePark` / `#GraftonLakes`.
  - Grow eval + fn_search log; fold #167 onto tip.
- **Done when:** Audited FP drops on DID-only path; Grafton Lakes hashtag keeps;
  Grafton County NH stays out; eval P/R stay 1.000; unit tests cover the gates.

### B-185 — Daily feed audit: Oregon South Albany basketball / Capitol suicide veto / bills in Albany
- **Status:** done ([#167](https://github.com/chriscarrollsmith/capital-region-feed/pull/167))
- **Why:** 2026-12-17 audit of last-24h AppView feed (~71 posts) found matcher
  FPs: Oregon Democrat-Herald `South Albany girl's basketball` / RedHawks via
  bare `south albany` strong; statewide rural suicide-prevention veto wire via
  Capitol file photo + Hochul; ArchPaper `AI transparency bills in Albany`
  capital-lobbying metonym via `albany_with_ny_context`. Planned FN AppView
  slate (8) found no Cap Region floor misses (`SPAC` 403; `#CapitalRegion` /
  `#TroyNY` blocked). Folds unmerged #166 onto tip.
- **Work:**
  - Widen Oregon South Albany gate for windowed RedHawks / girls basketball.
  - Extend Hochul×Capitol file-photo topics for suicide prevention / veto.
  - Statehouse metonym for `bills in Albany`.
  - Grow eval + fn_search log; fold #166 onto tip.
- **Done when:** Audited FPs drop; South Albany airport / plaza / Common Council
  rescues keep; eval P/R stay 1.000; unit tests cover the new gates.

### B-184 — Daily feed audit: RVA Mechanicville TPKE / Capitol CDPAP; Grafton Lakes + mounted unit
- **Status:** done ([#166](https://github.com/chriscarrollsmith/capital-region-feed/pull/166))
- **Why:** 2026-12-16 audit of last-24h AppView feed (~60 posts) found matcher
  FPs: Richmond VA `MECHANICVILLE TPKE` / `#rva` scanner bots kept via bare
  `mechanicville` strong positive; statewide CDPAP / Medicaid managed-care wire
  kept via Capitol file-photo `albany_with_ny_context`. Planned FN AppView
  slate (8) surfaced one Cap Region floor miss on `Saratoga Springs` (police
  mounted unit); `#Saratoga` blocked. Exploratory `Grafton Lakes` and
  `Green Island bridge` confirmed park / bridge floor misses. Folds unmerged
  #165 onto tip.
- **Work:**
  - Mechanicville RVA gate: TPKE / `#rva` / RPD / Richmond / scanner handles.
  - Capitol file-photo Medicaid / CDPAP / Health Department statewide gate.
  - Strong positives: Grafton Lakes State Park; Green Island bridge;
    Saratoga Springs police mounted unit.
  - Grow eval + fn_search log/strategies; fold #165 onto tip.
- **Done when:** Audited FPs drop; Grafton Lakes / Green Island bridge /
  mounted-unit FNs keep; Mechanicville NY and civic rescues keep; eval P/R
  stay 1.000; unit tests cover the new gates.

### B-183 — Daily feed audit: ALB UUA PIREPs / Latham gym / Holiday on the Avenue
- **Status:** done ([#165](https://github.com/chriscarrollsmith/capital-region-feed/pull/165))
- **Why:** 2026-12-15 audit of last-24h AppView feed (~47 posts) found no new
  matcher FPs (allowlisted Times Union / NEWS10 / NWS / Cap Region TPs). Planned
  FN AppView slate (8) surfaced one Cap Region floor miss on `KALB` (ZBW
  `ALB UUA` PIREP with RY 19 KALB); `#CapitalRegion` blocked. Exploratory
  `ALB UUA`, `Girl Flight Fitness`, `New Loudon Road`, and `Holiday on the
  Avenue` confirmed additional floor misses served only via allowlist. Folds
  unmerged #164 onto tip.
- **Work:**
  - Strong positives: `ALB UUA` / ALB×RY19 / RY 19 KALB / KALB×LLWS|UUA PIREPs.
  - Strong positives: gym/fitness/kickboxing in Latham; New Loudon Road.
  - Strong positive: Holiday on the Avenue (Scotia).
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FNs keep; KALB-TV / Latham & Watkins / generic avenue
  shopping stay out; eval P/R stay 1.000; unit tests cover the new cues.

### B-182 — Daily feed audit: Newtonville Cooper Center / Albany campaign-finance; Spa State Park + Proctors Wurlitzer
- **Status:** done ([#164](https://github.com/chriscarrollsmith/capital-region-feed/pull/164))
- **Why:** 2026-12-14 audit of last-24h AppView feed (~38 posts) found matcher
  FPs: Newton MA Cooper Center / Walnut Street Newtonville LGBTQ social and
  trivia cards kept via bare `newtonville` strong positive; The Hill “Albany's
  hottest controversies” public campaign finance / publicly funded elections
  card kept via `albany_with_ny_context`. Planned FN AppView slate (8) surfaced
  two Cap Region floor misses on `Saratoga Springs` (Spa State Park reservation
  history; Saratoga Springs mineral springs / Mohawk spa lore); `#TroyNY`
  blocked. Exploratory `Proctors` surfaced Proctors' Mighty Wurlitzer / organ
  Goldie as a floor miss. Folds unmerged #163 onto tip.
- **Work:**
  - Newtonville MA gate: Cooper Center for Active Living / Walnut Street.
  - Statehouse metonym: Albany hottest controversies / public campaign finance.
  - Strong positives: Saratoga Spa State Park; mineral springs × Spa City;
    Proctors Mighty Wurlitzer / organ Goldie.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FPs drop; Spa State Park / mineral springs / Proctors
  Wurlitzer FNs keep; Colonie Newtonville and civic rescues keep; eval P/R
  stay 1.000; unit tests cover the new gates.

### B-181 — Daily feed audit: Common Roots Brewery / Madison Theatre span / Albany for All
- **Status:** done ([#163](https://github.com/chriscarrollsmith/capital-region-feed/pull/163))
- **Why:** 2026-12-13 audit of last-24h AppView feed (~44 posts) found no new
  matcher FPs (allowlisted / NWS / Constantino×Times Union intentional keeps;
  Cap Region TPs). Planned FN AppView slate (8) had no Cap Region floor misses
  (`#TroyNY` blocked; KALB hits were German Kalb / Bess Kalb). Exploratory
  searches surfaced Common Roots Brewery / Big Gay Market Albany vendor cards
  and Albany for All grant cards as `bare_albany`, plus a Madison Theatre
  GoFundMe card where Albany and the venue sat beyond the 160-char window.
  Folds unmerged #162 onto tip.
- **Work:**
  - Strong positives: Common Roots Brewery/Brewing; market at Common Roots;
    Common Roots×Albany.
  - Strong positive: Albany for All municipal grant program.
  - Widen Madison Theatre×Albany co-occurrence window to 320 chars.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FNs keep; geological common-roots and bare Madison
  Theatre stay out; eval P/R stay 1.000; unit tests cover the new cues.

### B-180 — Daily feed audit: USAO Albany+Vegas / Rensselaer Nassau wrap / Hochul PFAS; Madison Theatre
- **Status:** done ([#162](https://github.com/chriscarrollsmith/capital-region-feed/pull/162))
- **Why:** 2026-12-12 audit of last-24h AppView feed (~59 posts) found matcher
  FPs: CBS Sacramento “U.S. Attorney's Offices in Albany and Las Vegas” acting
  US attorney wire; EventMonitor `#RensselaerCountyNY` wrap of Nassau/Manhattan
  Zelle scam; Riverkeeper Hochul “signature season in #Albany” PFAS lobbying.
  Planned FN AppView slate (8) had no Cap Region floor misses (`#Saratoga`
  blocked); exploratory `Madison Theater` surfaced Albany Pine Hills Madison
  Theatre vandalism as `bare_albany`. Folds unmerged #161 onto tip.
- **Work:**
  - Statehouse metonym: U.S. Attorney's Offices in Albany (+ Las Vegas / acting).
  - Rensselaer County remote Nassau/Manhattan crime gate.
  - Hochul×Albany signature-season / PFAS statewide bill-signing gate.
  - Strong positive: Madison Theatre/Theater × Albany.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FPs drop; Madison Theatre FN keeps; civic rescues keep;
  eval P/R stay 1.000; unit tests cover the new gates.

### B-179 — Daily feed audit: Albany & Suffolk SEO / Albany office metonym; City of Albany + Tin & Lint
- **Status:** done ([#161](https://github.com/chriscarrollsmith/capital-region-feed/pull/161))
- **Why:** 2026-12-11 audit of last-24h AppView feed (~60 posts) found matcher
  FPs: Long Island elder-law “Albany & Suffolk” SEO kept via `#AlbanyNY`;
  legislator “our Albany office” + Equal Rights Amendment statehouse metonym.
  Planned FN AppView slate (8) surfaced Tin and Lint / American Pie lore as
  `ambiguous_no_context:saratoga springs` (`#TroyNY` blocked); exploratory
  `City of Albany` / `Tin and Lint` / `Tin & Lint` confirmed municipal overtime
  bare_albany and the same Tin & Lint miss. Folds unmerged #160 onto tip.
- **Work:**
  - Hard-negative: Albany & Suffolk dual-market SEO (blocks `#AlbanyNY`).
  - Statehouse metonym: our/my/the Albany office + ERA / NYS / Assembly.
  - Strong positives: City of Albany; Tin & Lint / Tin and Lint.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FPs drop; City of Albany / Tin & Lint FNs keep;
  civic rescues keep; Oregon/GA City of Albany stay dropped; eval P/R stay
  1.000; unit tests cover the new gates.

### B-178 — Daily feed audit: pressure-Albany / Court of Appeals / Capitol file photo; Albany Symphony
- **Status:** done ([#160](https://github.com/chriscarrollsmith/capital-region-feed/pull/160))
- **Why:** 2026-12-10 audit of last-24h AppView feed (~50 posts) found matcher
  FPs: Mamdani “pressure Albany” tax lobbying; Albany-based Court of Appeals
  Buffalo liability wire; Hochul×State Capitol file photo on statewide
  pharmacy/PBM bill. Planned FN AppView slate (8) had no Cap Region floor
  misses (`#Saratoga` blocked); exploratory `Albany Symphony` /
  `Albany and Brooklyn Shows` surfaced soft-prior bare_albany keeps. Folds
  unmerged #159 onto tip.
- **Work:**
  - Statehouse metonym: pressure Albany; Albany-based Court of Appeals.
  - Hochul×Capitol file-photo statewide pharmacy bill gate.
  - Strong positives: Albany Symphony; Albany and Brooklyn Shows.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FPs drop; Albany Symphony / dual-city tour FNs keep;
  civic rescues keep; eval P/R stay 1.000; unit tests cover the new gates.

### B-177 — Daily feed audit: agenda-in-Albany poll metonym; Golden Leaf Books
- **Status:** done ([#159](https://github.com/chriscarrollsmith/capital-region-feed/pull/159))
- **Why:** 2026-12-09 audit of last-24h AppView feed (~68 posts) found matcher
  FP: Siena statewide poll “on the agenda in Albany” kept via
  `albany_with_ny_context`. Planned FN AppView slate (8) had no Cap Region
  floor misses (`#Saratoga` blocked); exploratory `Golden Leaf Books`
  surfaced Waterford indie-bookstore rescue event that was
  `ambiguous_no_context:waterford` (served via soft prior). Folds unmerged
  #158 onto tip.
- **Work:**
  - Statehouse metonym: agenda in Albany / on the agenda in Albany.
  - Strong positive: Golden Leaf Books.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FP drops; Golden Leaf Books FN keeps; plaza rescue /
  bare Waterford counterparts keep; eval P/R stay 1.000; unit tests cover
  the new gates.

### B-176 — Daily feed audit: Watervliet MI I-94 / Albany updates / bridge wire; Putnam Place + Anderon
- **Status:** done ([#158](https://github.com/chriscarrollsmith/capital-region-feed/pull/158))
- **Why:** 2026-12-08 audit of last-24h AppView feed (~73 posts) found matcher
  FPs: MDOT `I-94 @ Watervliet RA` traffic cams (Michigan lon / rest area);
  statewide lobbyist “provide Albany updates”; `Albany, Buffalo, Rochester,
  Syracuse` deficit city-list + Hochul; Albany dateline statewide bridge
  conditions. Planned FN AppView slate (8) had no Cap Region floor misses
  (`#TroyNY` blocked); exploratory `Putnam Place` / `Anderon` surfaced Spa
  City venue and Albany quantum-foundry floor misses.
- **Work:**
  - Watervliet MI: I-94 / RA / western longitude / mitrafficcams handle.
  - Statehouse metonym: Albany updates; Albany-Buffalo-Rochester city lists.
  - Wire: Albany dateline statewide bridge rankings.
  - Strong positives: Putnam Place + Saratoga; bare Anderon.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FPs drop; Putnam Place / Anderon FNs keep; Watervliet
  NY / Albany civic counterparts keep; eval P/R stay 1.000; unit tests cover
  the new gates.

### B-175 — Daily feed audit: Albany,NYPD / Stillwater Webb fire tower; Troy Victorian Stroll
- **Status:** done ([#157](https://github.com/chriscarrollsmith/capital-region-feed/pull/157))
- **Why:** 2026-12-07 audit of last-24h AppView feed (~44 posts) found matcher
  FPs: Amsterdam News “what's next in Albany, NYPD …” kept because
  `albany … ny` strong positive matched the `NY` prefix of `NYPD`; Adirondack
  “Stillwater Fire Tower Webb, NY” kept via ambiguous Stillwater + bare NY
  context from Town of Webb. Planned FN AppView slate (8) had no Cap Region
  floor misses; exploratory `Victorian Stroll` surfaced Troy Victorian Stroll
  cards that were `ambiguous_no_context:troy`. Folded unmerged
  #156/#155/#154/#153/#152/#151 onto tip.
- **Work:**
  - Strong positive / NY-context: require word boundary after `ny` so
    `Albany, NYPD` / similar prefixes do not count as `Albany, NY`.
  - Stillwater Adirondack conflict: fire tower / Webb / reservoir / Old Forge.
  - Strong positive: Troy Victorian Stroll co-occurrence cues.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FPs drop; Victorian Stroll FNs keep; Town of Stillwater
  / Albany, NY counterparts keep; eval P/R stay 1.000; unit tests cover the new
  gates.

### B-174 — Daily feed audit: school-Albany educrats FP; Shaker Outpost / Albany Afghan FNs
- **Status:** done ([#156](https://github.com/chriscarrollsmith/capital-region-feed/pull/156))
- **Why:** 2026-12-06 audit of last-24h AppView feed (~56 posts) found a matcher
  FP: Empire Report “school Albany’s educrats” Hochul×Albany statewide
  education-bureaucracy metonym kept via `hochul … albany` strong cue. Planned
  FN AppView slate (8) had no Cap Region floor misses; exploratory
  `Shaker Outpost` / `Albany Afghan` surfaced Cap Region floor misses (Chatham
  gallery/NYT cards were `no_match`; Afghan community feature was
  `bare_albany`). Price Chopper planned search also surfaced KC
  `#believeinKC` / Cosentino’s and Phillipsburg corridor keeps. Folded
  unmerged #155/#154/#153/#152/#151 onto tip.
- **Work:**
  - Statehouse metonym: school Albany / Albany educrats (Lark Street rescue).
  - Strong positives: Shaker Outpost; Albany Afghan community cues.
  - Price Chopper off-region: `#believeinKC` / Cosentino’s / Phillipsburg.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FP drops; Shaker Outpost / Afghan FNs keep; Cap Region
  Price Chopper keeps; eval P/R stay 1.000; unit tests cover the new cues.

### B-173 — Daily feed audit: DSA muscle / Albany-court LI / Buffalo dateline / measles HQ; Moreau Lake
- **Status:** done ([#155](https://github.com/chriscarrollsmith/capital-region-feed/pull/155))
- **Why:** 2026-12-05 audit of last-24h AppView feed (~45 posts) found matcher
  FPs: Politico “flex new muscle in Albany” DSA/Mamdani chamber-power card and
  RiverheadLocal “Albany court” capital-venue cannabis challenge kept via
  `albany_with_ny_context`; localsyr Buffalo AR-15 card kept via `ALBANY, N.Y.`
  strong dateline; Daily Gazette Hochul×Albany statewide measles emergency
  kept via `albany … hochul` strong cue. FN AppView slate had no Cap Region
  floor misses; exploratory `Moreau Lake` / `Moreau Lake State Park` surfaced
  a Cap Region photo card that was `no_match`. Folded unmerged #154/#153/#152/#151
  onto tip.
- **Work:**
  - Statehouse metonym: flex new muscle in Albany; Albany court × Riverhead /
    Long Island / Nassau / Suffolk (Lark Street / Common Council rescues).
  - Wire remote: Buffalo / Syracuse under Albany HQ datelines (MVP Arena rescue).
  - Hochul×Albany statewide measles / emergency-order conflict (Capital Region
    measles dashboard rescue).
  - Strong positive: Moreau Lake / Moreau Lake State Park.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FPs drop; Moreau Lake FN keeps; civic / plaza rescues
  keep; eval P/R stay 1.000; unit tests cover the new cues.

### B-172 — Daily feed audit: fight-to-Albany / NYC&Albany launch; Dove & Hudson + peppermint pig
- **Status:** done ([#154](https://github.com/chriscarrollsmith/capital-region-feed/pull/154))
- **Why:** 2026-12-04 audit of last-24h AppView feed (~55 posts) found matcher
  FPs: Haaretz “takes the fight … to Albany” lobbying card and nychange
  `#PayOurProviders` “in NYC & Albany” dual-city statewide launch kept via
  `albany_with_ny_context`. FN AppView slate plus exploratory `peppermint pig`
  / `Dove and Hudson` / `Albany bookshop` surfaced Cap Region floor misses:
  Spa City peppermint-pig Christmas tradition cards
  (`ambiguous_no_context:saratoga springs`) and Dove & Hudson Albany bookstore
  visit/treasure cards (`bare_albany`). Folded unmerged #153/#152/#151 onto tip.
- **Work:**
  - Statehouse metonym: takes/brings the fight to Albany; launched / Act-cue
    dual-city NYC & Albany (Lark Street / Common Council / Dove & Hudson rescues).
  - Strong positives: Dove & Hudson; peppermint pig × Saratoga (Utah/Disney retained).
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FPs drop; bookstore / peppermint-pig FNs keep; Disney/Utah
  counterparts drop; eval P/R stay 1.000; unit tests cover the new cues.

### B-171 — Daily feed audit: Albany lawmakers metonym; Spa City housing complex
- **Status:** done ([#153](https://github.com/chriscarrollsmith/capital-region-feed/pull/153))
- **Why:** 2026-12-03 audit of last-24h AppView feed (~59 posts) found a
  matcher FP: medical-freedom advocacy card “Will Albany Lawmakers Target
  Adults in 2027?” kept via `albany_with_ny_context`. FN AppView slate plus
  exploratory `Saratoga apartments` / `affordable housing Saratoga` surfaced
  a Cap Region floor miss: bizjournals 50-unit complex / Saratoga apartments
  CRE card dropped as `ambiguous_no_context:saratoga springs` (Utah/Disney
  gates retained). Folded unmerged #152/#151 onto tip.
- **Work:**
  - Statehouse metonym `Albany lawmakers` (Lark Street / Common Council rescues).
  - Strong positives: unit/housing complex in Saratoga Springs; Saratoga apartments;
    affordable housing × Saratoga.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FP drops; Spa City housing FN keeps; Disney/Utah
  counterparts drop; eval P/R stay 1.000; unit tests cover the new cues.

### B-170 — Daily feed audit: Albany NanoTech / NanoFab Reflection FN (fold #151)
- **Status:** done ([#152](https://github.com/chriscarrollsmith/capital-region-feed/pull/152))
- **Why:** 2026-12-02 audit of last-24h AppView feed (~60 posts) confirmed the
  still-open 2026-12-01 divided-Albany Stewart-Cousins FP on `main` (folded
  from #151) and found a Cap Region floor miss: bizjournals Albany NanoTech /
  NanoFab Reflection first-light card kept only via soft prior / index lag
  while `match_post` returned `bare_albany`. Planned FN slate (8) had 0 Cap
  Region FNs; exploratory `Albany NanoTech` / `NanoFab Reflection` surfaced
  the miss. Not counted: allowlisted NEWS10 / Times Union; NWS/IEM climate;
  Louisiana Capitol Region already gated; bare Troy office card still
  ambiguous without NY.
- **Work:**
  - Fold #151 divided-Albany / a-new-Albany fixes onto tip.
  - Strong positives: `albany nanotech`, `albany nanofab`, `nanofab reflection`.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FP drops; NanoTech FN keeps; bare Albany counterpart
  drops; eval P/R stay 1.000; unit tests cover the new cues.

### B-169 — Daily feed audit: divided Albany Senate metonym; a-new-Albany NY Creates
- **Status:** done ([#152](https://github.com/chriscarrollsmith/capital-region-feed/pull/152))
- **Why:** 2026-12-01 audit of last-24h AppView feed (~63 posts) found a
  matcher FP: NYS Focus Stewart-Cousins remade-Senate card (“united Democrats
  in a divided Albany”) kept via `albany_with_ny_context`. FN exploratory
  `NY Creates Albany` / `High NA EUV` surfaced “a new Albany research tool”
  wrongly gated as New Albany IN/MS. Planned slate had 0 Cap Region FNs.
- **Work:**
  - Statehouse metonym `divided Albany` (plaza / Common Council rescues).
  - `(?<!\ba\s)` lookbehind on New Albany hard-negative + gazetteer surface.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FP drops; NY Creates FN keeps; true New Albany drops;
  eval P/R stay 1.000; unit tests cover the new cues.

### B-168 — Daily feed audit: SPAC opening-for + Spa City mineral-water FNs
- **Status:** done ([#150](https://github.com/chriscarrollsmith/capital-region-feed/pull/150))
- **Why:** 2026-11-30 audit of last-24h AppView feed (~34 posts) found no
  matcher false positives among rematch-keeps (allowlisted Times Union /
  NEWS10 / officials, NWS Albany CWA / IEM climate bots, and soft-prior
  no-placename residuals not counted). FN AppView slate (8) plus exploratory
  `SPAC` / `SPAC opening` surfaced Cap Region misses: concert lore "SPAC
  opening for Santana" / "show was SPAC" without a Saratoga token, and a
  Saratoga Springs mineral-water / Belgian springs etymology reply without
  `, NY`. Hashtags `#518` / `#upstateny` recorded blocked. Disney Saratoga
  Springs + Epcot stay correctly dropped; blank-check SPAC / IPO "SPAC
  opening" and Utah mineral-spa copy stay out.
- **Work:**
  - Strong / venue cues: `SPAC opening for` and `show was SPAC`.
  - Strong positives: Saratoga Springs ↔ mineral water / soda fountain /
    Belgian springs.
  - Grow eval + fn_search log/strategies (fold unmerged #149 / #148 / #147 /
    #146).
- **Done when:** Audited FNs keep; precision counterparts drop; eval P/R stay
  1.000; unit tests cover the new cues.

### B-167 — Daily feed audit: bring-with-us Albany mourn FP; Scranton/Bucknell Spa City + KALB ACARS FNs
- **Status:** done ([#149](https://github.com/chriscarrollsmith/capital-region-feed/pull/149))
- **Why:** 2026-11-29 audit of last-24h AppView feed (~47 posts) found a matcher
  FP among rematch-keeps: Staten Island Stewart-Cousins mourn card kept via
  `albany_with_ny_context` because "mourn" was outside the death-wire pattern
  and "bring with us to Albany" was not in the statehouse metonym list. FN
  AppView slate (8) surfaced Cap Region misses: Scranton / Bucknell–Lewisburg
  EV corridors naming Saratoga Springs without `, NY`, and ACARS "going up to
  kalb" turbulence cards with FL / Airbus cues (no Albany token). Hashtags
  `#518` / `#upstateny` recorded blocked. Not counted: allowlisted Times Union
  / NEWS10 / officials; NWS Albany CWA / IEM climate bots; soft-prior
  residuals (no-placename photo cards); Islands magazine Boston–Spa City
  travelogue about Northfield MA.
- **Work:**
  - Statehouse metonym: `bring with us to Albany`; Cap Region Lark Street
    rescues retained.
  - Stewart-Cousins wire conflict: mourn / mourners; Empire State Plaza
    rescues retained.
  - Strong positives: Scranton / Bucknell / Lewisburg ↔ Saratoga Springs;
    ACARS `going up to kalb` + FL / Airbus / air-to-ground.
  - Grow eval + fn_search log (fold unmerged #148 / #147 / #146).
- **Done when:** Audited FPs drop; FNs keep; eval P/R stay 1.000; unit tests
  cover the new gates.

### B-166 — Daily feed audit: Stewart-Cousins capital-venue / Price Chopper KC FPs
- **Status:** done ([#148](https://github.com/chriscarrollsmith/capital-region-feed/pull/148))
- **Why:** 2026-11-28 audit of last-24h AppView feed (~61 posts) found matcher
  FPs among rematch-keeps: out-of-market AP/syndication cards using
  "broke barriers in Albany", "legislative conference in Albany", and
  "Senate chamber in Albany" capital-venue phrasing on Andrea Stewart-Cousins
  death wires (Oklahoma City / South Bend / Gothamist / similar), plus Albany
  dateline obituaries without Cap Region place rescue. FN AppView slate (8)
  found no Cap Region false negatives (hashtags `#upstateny` / `#518`
  recorded blocked). Price Chopper `(KC area)` gift-card blotter surfaced in
  search as an off-region keep bug and is gated with the grocery off-region
  list. Not counted: allowlisted Times Union / NEWS10 / officials; NWS Albany
  CWA; Times Union masthead Stewart-Cousins shares; soft-prior residuals
  (Traveling Tails adoption card with no placename).
- **Work:**
  - Statehouse metonym: broke barriers / legislative conference / Senate
    chamber in Albany; Cap Region Lark Street / plaza rescues retained.
  - Albany wire Stewart-Cousins death conflict; Times Union / NEWS10 / plaza
    rescues retained.
  - Price Chopper off-region: Kansas City / KC area.
  - Grow eval + fn_search log (fold unmerged #147 / #146).
- **Done when:** Audited FPs drop; eval P/R stay 1.000; unit tests cover the
  new gates.

### B-165 — Daily feed audit: Oregon Albany Public Library / beige center-square FPs; SPAC U+2018 year FN
- **Status:** done ([#147](https://github.com/chriscarrollsmith/capital-region-feed/pull/147))
- **Why:** 2026-11-27 audit of last-24h AppView feed (~60 posts) found matcher
  FPs among rematch-keeps: Linn County Oregon Dems "Albany public library"
  meeting via the Cap Region APL strong positive (handle ``*oregon*`` /
  linncodems.org), and MCLA Freel Library (North Adams) holiday card kept via
  decorative alt text "light beige center square" unlocking
  ``classifier:local_micro``. Soft-prior / search Cap Region FN: Grateful Dead
  "SPAC ‘85" year card using U+2018 left single quote (ASCII / U+2019 already
  kept). Planned ``fn_search.py`` slate (8) all OK; SpaceX / Samsung / Polish
  spać noise ignored. Not counted: allowlisted Times Union / NEWS10 /
  officials; NWS Albany CWA; Capital Region lobbying / DiNapoli Capital Region
  funds cards; soft-prior residuals.
- **Work:**
  - Oregon Albany Public Library conflict (handle / Linn County / Oregon cues);
    Cap Region APL and Washington Ave rescues retained.
  - Scrub decorative beige/frame "center square" alt text in classifier micros;
    Center Square Porchfest keeps.
  - Accept U+2018 in ``SPAC ‘YY`` year cues; blank-check SPAC still drops.
  - Grow eval + fn_search log (fold unmerged #146).
- **Done when:** Audited FPs drop and FN keeps; eval P/R stay 1.000; unit tests
  cover the new gates/cues.

### B-164 — Daily feed audit: holding-Albany-accountable / Third Department FPs; Galleria 7 / Dotty Lou / Saratoga Comic Con FNs
- **Status:** done ([#146](https://github.com/chriscarrollsmith/capital-region-feed/pull/146))
- **Why:** 2026-11-26 audit of last-24h AppView feed (~54 posts) found matcher
  FPs among rematch-keeps: NYS Focus "holding Albany accountable" statewide
  newsroom tagline (bare nysfocus.com link and statewide AI-in-schools event)
  via ``albany_with_ny_context``, and Raw Story Sarcone ethics wire kept via
  "Appellate Division, Third Department in Albany" capital-court venue + NY
  context. Already-fixed index residuals (Hochul leaving Albany behind) not
  re-counted. Soft-prior / search Cap Region FNs: Dotty Lou's BBQ / Galleria 7
  Latham restaurant card (ambiguous Latham), and Saratoga Comic Con guest cards
  omitting Springs / ``, NY``. Planned ``fn_search.py`` slate (8) all OK
  (hashtags returned results today); exploratory Galleria 7 / Dotty Lou's BBQ /
  Latham restaurant / Saratoga Comic Con remembered.
- **Work:**
  - Statehouse ``holding Albany accountable`` + Third Department / Appellate
    Division capital-court venue gate; Lark Street civic rescues retained.
  - Strong Galleria 7, Dotty Lou's BBQ, Latham restaurant/shop-open, and
    Saratoga Comic Con cues; Latham & Watkins hard-negative retained.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FPs drop and FNs keep; eval P/R stay 1.000; unit tests
  cover the new gates/cues.

### B-163 — Daily feed audit: Edmonton capital region / Hochul×Carnegie / HALT dateline FPs; Saratoga National Park / SUNY Empire / Latham / South Broadway FNs
- **Status:** done ([#145](https://github.com/chriscarrollsmith/capital-region-feed/pull/145))
- **Why:** 2026-11-25 audit of last-24h AppView feed (~52 posts) found matcher
  FPs among rematch-keeps: CTV Edmonton "capital region" River City Weld Off
  card (handle omitted Alberta), Hochul "leaving Albany behind" Carnegie Hall
  Manhattan inauguration via Hochul×Albany strong cue, and NEWS10 Albany, N.Y.
  dateline on statewide HALT Act / solitary confinement wire. Soft-prior /
  search Cap Region FNs: Saratoga National Park short form (without Historical),
  SUNY Empire Saratoga Springs food pantry, Latham office building CRE, and
  South Broadway Saratoga apartment CRE. Planned ``fn_search.py`` slate (8):
  six OK, ``#518`` / ``#upstateny`` blocked (hashtag 400); exploratory Saratoga
  National Park / SUNY Empire / South Broadway Saratoga / Latham office
  remembered. Fold unmerged #144 (and prior #134–#143 stack) onto tip.
- **Work:**
  - Alberta capital-region conflict: Edmonton / ``ctvnewsedmonton`` handle +
    River City Weld Off cue; NY Capital Region welding rescues retained.
  - Statehouse ``leaving Albany behind`` + Hochul×Carnegie Hall / Manhattan
    inauguration gate; Lark Street civic rescues retained.
  - Albany dateline statewide prisons / HALT Act conflict; Empire State Plaza
    rescues retained.
  - Strong Saratoga National Park short form, SUNY Empire, Latham office
    building, South Broadway × Saratoga apartment cues; Utah gate retained.
  - Grow eval + fn_search log/strategies; fold #144 onto tip.
- **Done when:** Audited FPs drop and FNs keep; eval P/R stay 1.000; unit tests
  cover the new gates/cues.

### B-162 — Daily feed audit: Utica/Vincent Price Chopper / culture-of-Albany / Call-on-Albany FPs; Hangar on the Hudson FN
- **Status:** done ([#144](https://github.com/chriscarrollsmith/capital-region-feed/pull/144))
- **Why:** 2026-11-24 audit of last-24h AppView feed (~52 posts) found matcher
  FPs among rematch-keeps: WKTV South Utica Price Chopper store blotter and a
  Vincent Price Chopper comedy card kept via bare Price Chopper; Hochul
  "culture of Albany" City & State card via Hochul×Albany strong cue; and
  "Call on Albany" statewide SNAP advocacy via ``albany_with_ny_context``.
  Soft-prior / search Cap Region FN: Hangar on the Hudson Troy venue embed
  cards omitting Troy / ``, NY``. Planned ``fn_search.py`` slate (8): six OK,
  ``#518`` / ``#upstateny`` blocked (hashtag 400); exploratory Hangar on the
  Hudson remembered. Fold unmerged #143 (and prior #134–#142 stack) onto tip.
- **Work:**
  - ``(?<!vincent\s)price\s+chopper`` + off-region store conflict (Utica /
    Syracuse / …); Cap Region store / circular rescues retained.
  - Statehouse metonym: ``culture of Albany`` / ``Call on Albany``; Lark Street
    / Common Council rescues retained.
  - Strong Hangar on the Hudson venue cue.
  - Grow eval + fn_search log/strategies; fold #143 onto tip.
- **Done when:** Audited FPs drop and Hangar FN keeps; eval P/R stay 1.000;
  unit tests cover the new gates/cues.

### B-161 — Daily feed audit: Fingerpaint / Saratoga Cosplay / Rensselaer waterfront / Anglers Queensbury FNs
- **Status:** done ([#143](https://github.com/chriscarrollsmith/capital-region-feed/pull/143))
- **Why:** 2026-11-23 audit of last-24h AppView feed (~50 posts) found no clear
  matcher FPs among rematch-keeps (allowlisted News10 / Times Union / Casey
  Seiler and NWS/IEMBOT ALY climate were intentional). Soft-prior / search
  Cap Region FNs: Fingerpaint marketing agency founded in Saratoga Springs,
  Saratoga Cosplay Events / Cosplay Night Out, City of Rensselaer waterfront
  mill apartments, and The Anglers × Queensbury — all omitting ``, NY``.
  Planned ``fn_search.py`` slate (8) all ran OK; exploratory Fingerpaint /
  Saratoga Cosplay / Rensselaer waterfront / Anglers Queensbury / Cosplay Night
  Out / Superfan Health remembered. Fold unmerged #142 (and prior #134–#141
  stack) onto tip.
- **Work:**
  - Strong Fingerpaint / agency-founded × Saratoga Springs cues; Utah gate
    retained; bare fingerpaint art stays out.
  - Strong Saratoga Cosplay / Cosplay Night Out cues.
  - Strong Rensselaer waterfront / mill / apartments cues; Indiana gate retained.
  - Strong The Anglers × Queensbury cue; West Yorkshire Queensbury UK gate.
  - Grow eval + fn_search log/strategies; fold #142 onto tip.
- **Done when:** Audited FNs keep; off-region counterparts drop; eval P/R stay
  1.000; unit tests cover the new cues.

### B-160 — Daily feed audit: USNY imprint / Columbia County Amtrak FPs; Saratoga Springs farmers market / filming FNs
- **Status:** done ([#142](https://github.com/chriscarrollsmith/capital-region-feed/pull/142))
- **Why:** 2026-11-22 audit of last-24h AppView feed (~46 posts) found matcher
  FPs among rematch-keeps: Biodiversity Pics ``Albany, University of the State
  of New York, 1918`` flora-plate imprint kept via ``albany_with_ny_context``,
  and a Hudson / Columbia County Amtrak station bot listing trains ``to
  Albany-Rensselaer`` unlocking ``multi_local_places`` via albany+rensselaer.
  Planned ``fn_search.py`` slate (8) all ran OK; Cap Region FNs from
  ``Saratoga Springs`` / exploratory farmers-market queries: Spa City
  farmers' market and filming-in-Saratoga-Springs cards without ``, NY``.
  Soft-prior residual (Velan Bounce Arcade / Marilyn Merrill cats) and
  allowlisted News10 / Times Union / Casey Seiler were not counted as matcher
  FPs/FNs. Fold unmerged #141 (and prior #134–#140 stack) onto tip.
- **Work:**
  - Gate bibliographic ``Albany, University of the State of New York`` imprint;
    Cap Region civic rescues retained.
  - Gate Columbia County × Albany-Rensselaer destination-only cards; bare
    Albany-Rensselaer station keeps retained.
  - Strong ``Saratoga Springs farmers' market`` / filming / movie-theater cues;
    Utah Saratoga Springs gate retained.
  - Grow eval + fn_search log/strategies; fold #141 onto tip.
- **Done when:** Audited FPs drop and FNs keep; eval P/R stay 1.000; unit tests
  cover the new gates.

### B-159 — Daily feed audit: Albany Charges Bronx broker / Tonko SEEC national FPs
- **Status:** done ([#141](https://github.com/chriscarrollsmith/capital-region-feed/pull/141))
- **Why:** 2026-11-21 audit of last-24h AppView feed (~69 posts) found matcher
  FPs among rematch-keeps: Mohawk Valley Voice ``Two Albany Charges`` /
  Bronx real-estate-broker license card kept via ``albany_with_ny_context``,
  and a national SEEC co-chair roster name-drop for Paul Tonko under a
  Washington, D.C. dateline kept via bare Tonko strong positive (surfaced
  during the Paul Tonko ``fn_search`` query; not Cap Region news). Planned
  ``fn_search.py`` slate (8) all ran OK with no Cap Region FNs. Soft-prior /
  residual floor drops (rescue dog card, Almanack Ulster trail, St. John's
  eNews) were not counted as matcher FNs. Fold unmerged #140 (and prior
  #134–#139 stack) onto tip.
- **Work:**
  - Extend Albany statehouse metonym for numbered / ``Brings … Albany Charges``
    capital-court journalese and Bronx/broker pairings; Cap Region civic
    rescues retained.
  - Gate Tonko×SEEC×Washington D.C. / co-chair roster cards without Cap Region
    rescue; bare Tonko reelect and Schenectady Tonko appearances retained.
  - Grow eval + fn_search log; fold #140 onto tip.
- **Done when:** Audited FPs drop; Cap Region Tonko / Lark Street charges
  rescues keep; eval P/R stay 1.000; unit tests cover the new gates.

### B-158 — Daily feed audit: Source: Times Union statewide FP; Central Ave Albany / Colonie company FNs
- **Status:** done ([#140](https://github.com/chriscarrollsmith/capital-region-feed/pull/140))
- **Why:** 2026-11-20 audit of last-24h AppView feed (~53 posts) found a matcher
  FP among rematch-keeps: NewsBreak ``Source: Times Union`` under statewide NY
  electricity shortage copy (bare Times Union strong positive with no Cap Region
  body). Soft-prior / residual floor drops on Cap Region cards: ``Central Ave in
  Albany`` road diet (``bare_albany``) and ABR ``Colonie company`` / ``Colonie
  CEO`` business wire (``bare_colonie``). Planned ``fn_search.py`` slate (8) all
  ran OK with no Cap Region FNs. Exploratory Central Ave Albany / Colonie
  company confirmed the two FNs. Fold unmerged #139 (Buffalo-to-Albany / Albany
  Services / Saratoga coworking / Wolf Road; already includes #134–#138).
- **Work:**
  - Gate aggregator ``Source: Times Union`` without Cap Region rescue.
  - Strong ``Central Ave``/``Central Avenue``↔Albany; ``Colonie company`` /
    ``Colonie CEO`` in ``_COLONIE_LOCAL``.
  - Grow eval + fn_search log/strategies; fold #139 onto tip.
- **Done when:** Audited FP drops and FNs keep; bare Times Union masthead and
  Lark Street Source: rescues retained; bare Central Avenue without Albany
  still drops; eval P/R stay 1.000; unit tests cover the new gates/cues.

### B-157 — Daily feed audit: Buffalo-to-Albany / Albany Services Settlement FPs; Saratoga coworking / Wolf Road Colonie FNs
- **Status:** done ([#139](https://github.com/chriscarrollsmith/capital-region-feed/pull/139))
- **Why:** 2026-11-19 audit of last-24h AppView feed (~61 posts) found matcher
  FPs among rematch-keeps: Syracuse.com ICE card kept via ``albany_with_ny_context``
  on ``Democrats from Buffalo to Albany`` + Western NY, and an AG
  ``Albany Services Settlement`` / Alba Services card kept via New York + Albany.
  Soft-prior / residual floor drops on Cap Region cards: Albany Business Review
  ``Palette … Saratoga coworking`` (ambiguous bare Saratoga) and
  DiningAndCooking ``Wolf Road`` + ``COLONIE`` restaurant copy (``bare_colonie``).
  Planned ``fn_search.py`` slate (8) all ran OK with no Cap Region FNs.
  Exploratory Saratoga coworking / Palette Saratoga / Wolf Road confirmed the
  two FNs. Fold unmerged #138 (Bethlehem PA / Unity House / capital-region URL;
  already includes #134–#137).
- **Work:**
  - Gate ``Buffalo to Albany`` political/WNY-CNY spans; gate ``Albany Services
    Settlement`` / Alba Services×Albany as statehouse metonym.
  - Strong ``Saratoga coworking``; ``Wolf Road``↔Colonie in ``_COLONIE_LOCAL``.
  - Grow eval + fn_search log/strategies; fold #138 onto tip.
- **Done when:** Audited FPs drop and FNs keep; Erie Canal Albany→Buffalo and
  Empire State Plaza rescues retained; Utah Saratoga Springs still drops; eval
  P/R stay 1.000; unit tests cover the new gates/cues.

### B-156 — Daily feed audit: Bethlehem PA Planning Commission FP; Unity House / capital-region URL FNs
- **Status:** done ([#138](https://github.com/chriscarrollsmith/capital-region-feed/pull/138))
- **Why:** 2026-11-18 audit of last-24h AppView feed (~57 posts) found a matcher
  FP among rematch-keeps: WFMZ Lehigh Valley ``Bethlehem Planning Commission``
  data-center copy kept via bare ``bethlehem … planning`` strong civic cue
  (PA city commission; NY town uses Planning Board; PA markers lived only in
  the link path, not embed title/description). Soft-prior / residual floor
  drops on Cap Region cards: ``Unity House in Troy`` / ``A Nun and Two Friars``
  teaching-kitchen debut, and a WNYT ``…/capital-region/`` Thanksgiving URL
  slug with no spaced ``Capital Region`` body text. Planned ``fn_search.py``
  slate (8) all ran OK with no Cap Region FNs. Exploratory Unity House /
  A Nun and Two Friars / capital-region confirmed the FNs. Fold unmerged
  #137 (WAMC Springfield / Albany Fixed / Hochul×MTA; already includes
  #134–#136).
- **Work:**
  - Narrow Bethlehem civic strong cue to board/council/planning board; extend
    ``_BETHLEHEM_PA`` for planning commission / WFMZ / Lehigh County; apply
    PA conflict on the strong path.
  - Strong ``Unity House``↔Troy / ``A Nun and Two Friars``; fold
    ``capital-region`` / ``capital_region`` URL slugs in ``_normalize``.
  - Grow eval + fn_search log/strategies; fold #137 onto tip.
- **Done when:** Audited FP drops and FNs keep; Town of Bethlehem NY Planning
  Board / library retained; eval P/R stay 1.000; unit tests cover the new
  gates/cues.

### B-155 — Daily feed audit: WAMC Springfield / Albany Fixed / Hochul×MTA FPs; Knickerbocker / Troy Music Hall / Wotkyns FNs
- **Status:** done ([#137](https://github.com/chriscarrollsmith/capital-region-feed/pull/137))
- **Why:** 2026-11-17 audit of last-24h AppView feed (~67 posts) found matcher
  FPs among rematch-keeps: WAMC ``Springfield City Hall`` / ``Springfield City
  Council`` Western Mass civic cards kept on bare ``wamc``; City Limits
  ``Albany Fixed`` statewide renter-tax copy kept via ``albany_with_ny_context``;
  Streetsblog Hochul×MTA×``Albany watchdog`` kept via ``hochul…albany`` strong
  co-occurrence with embed title. Soft-prior / residual floor drops on Cap
  Region cards: Jerry Garcia Band at ``The Knick`` / ``Knickerbocker Arena``,
  American Pie at ``Troy Savings Bank Music Hall`` without month/event cue, and
  Troy ``Wotkyns' Blocks`` history. Planned ``fn_search.py`` slate (8) all ran
  OK with no Cap Region FNs. Exploratory Knickerbocker / The Knick Albany /
  Troy Savings Bank Music Hall / Wotkyns confirmed the three FNs. Fold
  unmerged #136 (Prospect Park / Buy Nothing / Veterans Miracle Center;
  already includes #134–#135).
- **Work:**
  - Extend ``_WAMC_WESTERN_MASS`` for Springfield City Hall / Council.
  - Gate ``Albany Fixed`` as statehouse metonym; gate Hochul×Albany×MTA /
    Mamdani / Streetsblog NYC without Cap Region rescue.
  - Strong ``knickerbocker arena`` / ``the knick``↔Albany; ``troy (savings
    bank )?music hall``; ``wotkyns``.
  - Grow eval + fn_search log/strategies; fold #136 onto tip.
- **Done when:** Audited FPs drop and FNs keep; Cap Region WAMC / Hochul
  rescues retained; bare The Knick TV stays out; eval P/R stay 1.000; unit
  tests cover the new gates/cues.

### B-154 — Daily feed audit: Prospect Park Troy / Albany Buy Nothing / Veterans Miracle Center FNs
- **Status:** done ([#136](https://github.com/chriscarrollsmith/capital-region-feed/pull/136))
- **Why:** 2026-11-16 audit of last-24h AppView feed (~38 posts) found no new
  matcher FPs among rematch-keeps (allowlisted News10 / Times Union non-local,
  NWS Albany / Glens Falls, and Cap Region GlobalFoundries / Knickerbocker /
  UAlbany cards remain intentional). Soft-prior / residual floor drops on three
  Cap Region posts the live feed already served: Troy ``Prospect Park`` disc
  golf (Brooklyn Prospect Park must stay out), bare ``Albany Buy Nothing``
  group copy, and ``Veterans Miracle Center`` / ``Interstate Ave. Albany``
  FreshConnect outreach. Planned ``fn_search.py`` slate (8) all ran OK with no
  Cap Region FNs (SPAC SpaceX/spać noise, KALB German / Arabic, empties).
  Exploratory ``Prospect Park Troy`` / ``Buy Nothing Albany`` /
  ``Veterans Miracle Center`` confirmed the three FNs. Fold unmerged #135
  (supermajorities / NEWS10 ground-stop; already includes #134).
- **Work:**
  - Strong ``Prospect Park``↔Troy co-occurrence (bare / Brooklyn Prospect Park
    stay out).
  - Strong ``Albany Buy Nothing`` / Buy Nothing group↔Albany; ``Veterans
    Miracle Center``; ``Interstate Ave. Albany`` address cue.
  - Grow eval + fn_search log/strategies; fold #135 onto tip.
- **Done when:** Audited FNs keep; Brooklyn / Oakland counterparts drop;
  folded #135 gates hold; eval P/R stay 1.000; unit tests cover the new cues.

### B-153 — Daily feed audit: Albany supermajorities / Source: NEWS10 Hochul ground-stop FPs
- **Status:** done ([#135](https://github.com/chriscarrollsmith/capital-region-feed/pull/135))
- **Why:** 2026-11-15 audit of last-24h AppView feed (~66 posts) found matcher
  FPs among rematch-keeps: Briefly.co ``Democrats' national and Albany
  supermajorities`` + Hochul tax copy (chamber metonym without a ``Dems``
  token), and aggregator ``Source: NEWS10 ABC`` under Hochul × Sean Duffy /
  nationwide ground-stop cards (also Source: + bare short-link with no Cap
  Region body). Planned ``fn_search.py`` slate (8) all ran OK with no Cap
  Region FNs (KALB German noise, Helderberg ZA, Halfmoon decorative, empties).
  Folded unmerged #134 (AIN equity / Walk2Connect). Residual allowlisted
  News10 / Times Union non-local, NWS Albany / Glens Falls, and soft-prior /
  resident keeps remain intentional.
- **Work:**
  - Extend ``_albany_statehouse_metonym_conflict`` for bare ``Albany
    supermajority/ies`` (Common Council rescue retained).
  - Broaden ``_local_tv_albany_national_source_conflict`` for Hochul ×
    nationwide ground-stop / Duffy resign under Source: TV lines, and for
    Source: + URL-only cards with no Cap Region body (Lark Street / Rogerson
    rescues retained).
  - Fold #134 onto tip; grow eval + fn_search log.
- **Done when:** Audited FPs drop; folded AIN / Walk2Connect hold; eval P/R
  stay 1.000; unit tests cover the new gates.

### B-152 — Daily feed audit: Albany International AIN equity FP; Saratoga Springs Walk2Connect FN
- **Status:** done ([#134](https://github.com/chriscarrollsmith/capital-region-feed/pull/134))
- **Why:** 2026-11-14 audit of last-24h AppView feed (~89 posts) found one new
  matcher FP among rematch-keeps: Blueresearch ``Albany International price
  target`` / Truist / TheFly equity card matched the bare ``albany
  international`` airport cue (AIN materials ticker, not ALB). Yesterday's
  YIMBY / Heastie / Mid-Hudson FPs rematch-drop under #133. Planned
  ``fn_search.py`` slate (8) all ran OK; ``Saratoga Springs`` surfaced an
  America Walks ``#Walk2Connect`` workshop FN (intervening hashtag broke the
  ``Saratoga Springs workshop`` strong cue). Exploratory ``Walk2Connect``
  confirmed the same URI. Residual allowlisted News10 / Times Union
  non-local, NWS Albany / Glens Falls, and ``#capitalregionny`` rescue keeps
  remain intentional.
- **Work:**
  - Gate ``_albany_international_equity_conflict`` for price-target / Truist /
    TheFly / AIN ticker cards (airport / KALB / flight rescues retained).
  - Allow short hashtag / handle runs between ``Saratoga Springs`` and
    workshop/summit/meetup/expo nouns; Utah Saratoga Springs still drops.
  - Grow eval + fn_search log; remember ``Walk2Connect`` strategy.
- **Done when:** Audited FP drops; Walk2Connect FN keeps; airport / KALB
  counterparts hold; eval P/R stay 1.000; unit tests cover the new cues.

### B-151 — Daily feed audit: YIMBY Comes-to-Albany / Heastie bribe / Mid-Hudson station FPs; Palace Theatre / TAB FNs
- **Status:** done ([#133](https://github.com/chriscarrollsmith/capital-region-feed/pull/133))
- **Why:** 2026-11-13 audit of last-24h AppView feed (~77 posts) found matcher
  FPs among rematch-keeps: Manhattan Institute ``Bargain Comes to Albany`` /
  YIMBY housing statehouse card, ``ALBANY BRIBE`` / Speaker Heastie Assembly
  suites wire, and Mid-Hudson Rhinecliff/Poughkeepsie station-pickup copy
  listing bare Albany. Planned ``fn_search.py`` slate (8) all ran OK with no
  Cap Region FNs (KALB / Caroline Street / North Broadway noise, empties).
  Exploratory ``Palace Theatre Albany`` / ``TAB Albany`` surfaced Palace
  Theatre + Albany jamband and ``#TAB`` / ``@trey.com`` setlist FNs.
  Residual allowlisted News10 / Times Union non-local, NWS Albany / Glens
  Falls, and soft-prior / ``#capitaldistrictny`` keeps remain intentional.
- **Work:**
  - Extend ``_albany_statehouse_metonym_conflict`` for YIMBY / Bargain Comes
    to Albany (+ state legislature) and Albany bribe / Heastie (civic / Plaza
    rescues retained; do not bare-match ``comes to Albany``).
  - Gate ``_albany_mid_hudson_conflict`` for Rhinecliff / Poughkeepsie /
    Mid-Hudson county + bare Albany (``Albany, NY`` / Cap Region rescue keep;
    bare Albany + Hudson Valley tourism without those cities still keeps).
  - Strong Palace Theatre↔Albany co-occurrence; ``#TAB`` / ``@trey.com`` /
    Trey Anastasio ↔ Albany (LA Palace Theatre stays out).
  - Fold unmerged #132 onto tip; grow eval + fn_search log/strategies.
- **Done when:** Audited FPs drop; Palace / TAB FNs keep; folded prior audit
  FPs/FNs hold; eval P/R stay 1.000; unit tests cover the new cues.

### B-150 — Daily feed audit: Albany Dems supermajority / Green Wave / state-politics FPs; Law Review / Stratton / Rowing FNs
- **Status:** done ([#132](https://github.com/chriscarrollsmith/capital-region-feed/pull/132))
- **Why:** 2026-11-12 audit of last-24h AppView feed (~67 posts) found matcher
  FPs among rematch-keeps: Empire Report ``Albany Dems' New Supermajority`` +
  Hochul chamber wire, ColinReports ``Green Wave' to Albany`` statewide
  lawmaker card, and ``followers of Albany and NY state politics`` three-men-
  in-a-room copy. Folded unmerged #131 already drops the live-feed surplus
  revenue card. Planned ``fn_search.py`` slate (8) all ran OK with no Cap
  Region FNs (KALB noise / empties). Exploratory ``Albany Law School``
  surfaced an ``Albany Law Review`` SSRN FN; Stratton VA / Albany Rowing
  Center cues were grown so non-allowlisted authors keep. Residual
  allowlisted News10 / Times Union non-local, NWS Albany / Glens Falls, and
  soft-prior / ``#capitalregion`` magazine keeps remain intentional.
- **Work:**
  - Extend ``_albany_statehouse_metonym_conflict`` for Dems+supermajority,
    Green Wave to Albany (curly-quote tolerant), and Albany / NY state
    politics / followers-of-Albany (civic / Plaza / Capitol rescues retained).
  - Strong ``Albany Law Review``, ``Albany Stratton`` / ``Stratton VA``,
    ``Albany Rowing Center`` (do not bare-match Albany lawmakers).
  - Fold unmerged #131 onto tip; grow eval + fn_search log.
- **Done when:** Audited FPs drop; Law Review / Stratton / Rowing FNs keep;
  folded prior audit FPs/FNs hold; eval P/R stay 1.000; unit tests cover the
  new cues.

### B-149 — Daily feed audit: Albany surplus/voice/represent/moved FPs; Law/Colonie-based/Price Chopper FNs
- **Status:** done ([#131](https://github.com/chriscarrollsmith/capital-region-feed/pull/131))
- **Why:** 2026-11-11 audit of last-24h AppView feed (~61 posts) found active
  matcher FPs among rematch-keeps: NYPost/earhart ``Albany has a … revenue
  surplus`` Hochul budget card, ``voice in Albany`` statewide seat copy,
  Long Island ``represent … in Albany``, Tammany ``moved up to Albany`` +
  Hochul, and ``ALBANY -`` / ``ALBANY, N.Y.`` Hochul wires launching SUNY
  Binghamton AI research. Planned ``fn_search.py`` slate (8) all ran OK with
  no Cap Region FNs (KALB noise, Halfmoon homographs, empties). Exploratory
  ``Albany Law School``, ``Colonie``, and ``Price Chopper`` surfaced
  institution / Colonie-based business FNs the floor dropped
  (``bare_albany`` / ``bare_colonie`` / ``no_match``). Residual allowlisted
  News10 / Times Union non-local, NWS Albany / Glens Falls climate bots,
  WAMC bare strong, and soft-prior / resident noise remain intentional.
- **Work:**
  - Extend ``_albany_statehouse_metonym_conflict`` for surplus / voice /
    represent-in-Albany / moved-up-to-Albany (Common Council / Lark Street /
    Cap Region / Plaza rescues retained).
  - Gate Hochul+Albany+Binghamton campus wires; add Binghamton to
    ``_ALBANY_WIRE_REMOTE`` (Siena hosts Binghamton / Plaza rescue keep).
  - Strong ``Albany Law School``, ``Colonie-based``, Price Chopper / Market 32.
  - Fold unmerged #130/#129/#128/#127 onto tip.
  - Grow eval + fn_search log/strategies.
- **Done when:** Audited FPs drop; Law / Colonie-based / Price Chopper FNs
  keep; folded prior audit FPs/FNs hold; eval P/R stay 1.000; unit tests
  cover the new cues.

### B-148 — Daily feed audit: Albany→Queens hospital wire FP; Canestrari / ACPHS / GF NY fabs FNs
- **Status:** done ([#130](https://github.com/chriscarrollsmith/capital-region-feed/pull/130))
- **Why:** 2026-11-10 audit of last-24h AppView feed (~56 posts) found one new
  matcher FP among rematch-keeps: ``ALBANY, N.Y.`` dateline on statewide
  NYSERDA hospital energy awards featuring Elmhurst Hospital in Queens
  (``strong_positive`` via the wire dateline). Folded unmerged #129 already
  drops Albany-passed / Albany-years metonyms still visible in the live feed.
  Planned ``fn_search.py`` slate (8) all ran OK with no Cap Region FNs (Utah
  Saratoga Springs, KALB noise, empties). Exploratory ``Canestrari``,
  ``Albany College of Pharmacy``, and ``GlobalFoundries`` surfaced tributes
  and institution wires the floor dropped (``no_match`` / ``bare_albany``).
  Residual allowlisted News10 / Times Union non-local, NWS Albany / Glens
  Falls climate bots, Saratoga Race Course career copy, and soft-prior noise
  remain intentional.
- **Work:**
  - Extend ``_albany_wire_remote_conflict`` for Queens / Brooklyn / Bronx /
    Manhattan / Staten Island / Elmhurst Hospital (Queensbury stays local;
    Albany Med / Empire State Plaza rescues retained).
  - Gate Albany dateline + statewide New York hospitals / NYSERDA /
    Empire Building Challenge award copy (survives embed-description clip).
  - Strong ``(Ron|Ronald) Canestrari``, Albany College of Pharmacy /
    Albany Pharmacy, and GlobalFoundries↔fabs in New York cues (bare GF
    stock tickers stay out).
  - Fold #129 Albany-passed / Nipper / Lark Street (+ #128 / #127).
  - Grow eval + fn_search log/strategies.
- **Done when:** Albany→Queens hospital wire FP drops; Canestrari / ACPHS /
  GF NY fab FNs keep; folded #129 FPs/FNs hold; eval P/R stay 1.000; unit
  tests cover the new cues.

### B-147 — Daily feed audit: Albany-passed / Albany-years FPs; Nipper / Lark Street FNs
- **Status:** done ([#129](https://github.com/chriscarrollsmith/capital-region-feed/pull/129))
- **Why:** 2026-11-09 audit of last-24h AppView feed (~44 posts) found active
  matcher FPs among rematch-keeps: NYC Bar ``Albany passed`` statewide WiFi
  shelter bill and Politico ``Albany years`` / ``in the New York capital``
  Jeffries House-leadership card. Folded unmerged #128 already drops
  hold-on-Albany (nysfocus). Planned ``fn_search.py`` slate (8) all ran OK
  with no Cap Region FNs (Queensbury Rules, KALB noise, empties). Exploratory
  ``Nipper statue`` surfaced a 991 Broadway landmark card the floor dropped
  as ``no_match`` (compound ``#AlbanyCityAlbanyCounty`` alone did not unlock
  Albany). Lark Street corridor copy also needed a strong cue. Residual
  allowlisted News10 / Times Union non-local, NWS Albany / Glens Falls
  climate bots, and soft-prior noise remain intentional.
- **Work:**
  - Extend Albany statehouse metonym for ``Albany passed``, ``Albany years``,
    and ``in the New York capital`` (Common Council / Lark Street / Capital
    Region rescues retained).
  - Strong Nipper / 991 Broadway, ``#AlbanyCityAlbanyCounty``, and Lark Street
    cues (Clark Street stays out).
  - Fold #128 Siena hosts / Franciscan Albany + #127 metonym/Lansingburgh.
  - Grow eval + fn_search log/strategies.
- **Done when:** Albany-passed / Albany-years FPs drop; Nipper / Lark Street
  FNs keep; folded #128 FPs/FNs hold; eval P/R stay 1.000; unit tests cover
  the new cues.

### B-146 — Daily feed audit: Siena hosts / Franciscan Albany FNs (fold #127)
- **Status:** done ([#128](https://github.com/chriscarrollsmith/capital-region-feed/pull/128))
- **Why:** 2026-11-08 audit of last-24h AppView feed (~49 posts) found no new
  matcher FPs after folding unmerged #127 (hold-on-Albany / Albany-was-right).
  Planned ``fn_search.py`` slate (8) all ran OK with no Cap Region FNs (Utah
  Saratoga Springs noise, KALB German/food, empties). Exploratory ``Siena hosts``
  / ``friars Siena`` / ``Franciscan college Albany`` surfaced Cap Region Siena
  basketball and Loudonville Franciscan alumni posts the floor dropped as
  ``no_match`` / ``bare_albany``. Residual allowlisted News10 / Times Union
  non-local, NWS Albany / Glens Falls climate bots, and soft-prior noise remain
  intentional.
- **Work:**
  - Strong Siena sports host/vs/coming-off cues; Franciscan college↔Albany and
    friars-at-Siena alumni recall (Italian Siena / Times/Siena poll shorthand
    stay out).
  - Fold #127 statehouse metonym + Lansingburgh changes.
  - Grow eval + fn_search log/strategies.
- **Done when:** Siena hosts / Franciscan Albany FNs keep; folded #127 FPs drop;
  eval P/R stay 1.000; unit tests cover the new cues.

### B-145 — Daily feed audit: hold-on-Albany / Albany-was-right FPs; Lansingburgh FN
- **Status:** done ([#127](https://github.com/chriscarrollsmith/capital-region-feed/pull/127))
- **Why:** 2026-11-07 audit of last-24h AppView feed (~65 posts) found active
  matcher FPs among rematch-keeps: Mid-Hudson ``party's hold on Albany``
  statewide chamber card and NYCLU ``Albany was right to`` 287(g) policy
  metonym kept via albany_with_ny_context. Planned ``fn_search.py`` slate (8)
  all ran OK with no Cap Region FNs (SPAC aerospace noise, Glenville OH/IE,
  UK Queensbury, KALB German/DeKalb). Exploratory ``LansingburghNY`` surfaced
  a Troy-neighborhood photo the floor dropped as ``no_match`` (soft-prior had
  kept it live). Residual allowlisted News10 / Times Union non-local,
  NWS Albany climate bots, soft-prior rescue/animal posts, and Pelham AG plea
  via Albany County Court venue remain intentional / borderline-keep.
- **Work:**
  - Extend Albany statehouse metonym for ``hold on Albany`` and
    ``Albany was right/wrong to`` (Common Council / Lark Street / Capital
    Region rescues retained).
  - Strong ``Lansingburgh`` / ``#LansingburghNY``.
  - Grow eval + fn_search log/strategies.
- **Done when:** hold-on-Albany / Albany-was-right FPs drop; Lansingburgh FN
  keeps; eval P/R stay 1.000; unit tests cover the new cues.

### B-144 — Daily feed audit: representation-in-Albany FP; Caroline Street / Saratoga Lake FNs
- **Status:** done ([#126](https://github.com/chriscarrollsmith/capital-region-feed/pull/126))
- **Why:** 2026-11-06 audit of last-24h AppView feed (~62 posts) found an active
  matcher FP among rematch-keeps: NYC blue-wave card with statewide DSA
  ``representation in Albany`` seat-count metonym kept via albany_with_ny_context
  from the New York City link card. Folded unmerged #123/#124/#125. Planned
  ``fn_search.py`` slate (8) all ran OK; Cap Region FNs via Saratoga Springs
  (Caroline Street nightlife) plus exploratory Caroline Street / Saratoga Lake
  (shoreline home sale). Residual allowlisted News10 / Times Union non-local,
  NWS Albany / Glens Falls, soft-prior recipe/bar posts, and Jerry Garcia Band
  Albany 1991 concert-title keeps remain intentional.
- **Work:**
  - Extend Albany statehouse metonym for ``representation in Albany`` (Common
    Council / Capital Region rescues retained).
  - Strong Caroline Street↔Saratoga Springs and Saratoga Lake (UK Caroline Street
    / Utah Saratoga Springs retained).
  - Grow eval + fn_search log/strategies.
- **Done when:** representation-in-Albany FP drops; Caroline Street / Saratoga
  Lake FNs keep; eval P/R stay 1.000; unit tests cover the new cues.

### B-143 — Daily feed audit: headed/history-in-Albany + WY sheriff FPs; Saratoga summit / NEWS10 / rensco / Tonko FNs
- **Status:** done ([#125](https://github.com/chriscarrollsmith/capital-region-feed/pull/125))
- **Why:** 2026-11-05 audit of last-24h AppView feed (~66 posts) found active
  matcher FPs among rematch-keeps: statewide ``History continues/made in Albany``
  / ``headed to Albany`` (Lt. Governor, lawmakers, Jews headed to Albany) /
  ``return to Albany`` / ``legislature in Albany`` / ``From DC to Albany`` kept
  via Hochul↔Albany strong or albany_with_ny_context; Cowboy State Daily
  ``Albany County Sheriff`` Wyoming card kept as ``albany_county_ny``. Folded
  unmerged #123/#124. Planned ``fn_search.py`` slate (8) all ran OK; Cap Region
  FNs via Saratoga Springs Veterans Summit plus exploratory Sarah Rogerson
  (Source: NEWS10), Chloe Pierce (rensco), Paul Tonko. Residual allowlisted
  News10 / Times Union non-local, NWS Albany / Glens Falls, and bare
  ``Source: Times Union`` statewide AG cards remain intentional.
- **Work:**
  - Extend Albany statehouse metonym for headed/return/history/legislature/DC
    patterns (Lark Street / Albany Med / Cap Region rescues retained).
  - Gate Cowboy State Daily Albany County WY; broaden local-TV Source: scrub so
    national chamber-control cards still drop when Source: NEWS10 is strong.
  - Strong summit-in-Saratoga Springs; Source: NEWS10/WNYT…; Rogerson / Tedisco /
    Tonko / rensco (Utah Saratoga Springs / national Source: chamber retained).
  - Grow eval + fn_search log/strategies.
- **Done when:** statewide headed/history Albany and WY sheriff FPs drop; Saratoga
  summit / NEWS10 Rogerson / rensco / Tonko FNs keep; eval P/R stay 1.000; unit
  tests cover the new cues.

### B-142 — Daily feed audit: WNYT Albany national Source: FP; Albany art institute / NY21 Queensbury FNs
- **Status:** done ([#124](https://github.com/chriscarrollsmith/capital-region-feed/pull/124))
- **Why:** 2026-11-04 audit of last-24h AppView feed (~57 posts) found an active
  matcher FP among rematch-keeps: NewsBreak ``Source: WNYT NewsChannel 13
  Albany, NY`` under national Senate/House control projection copy kept via
  strong ``Albany, NY``. Folded unmerged #123 (Albany-democrats / Troy Listening
  Room / North Broadway). Planned ``fn_search.py`` slate (8) all ran OK with no
  Cap Region FNs; exploratory ``Albany Institute`` / ``Queensbury`` surfaced
  colloquial Albany art institute + NNRC and compact ``NY21`` + Queensbury race
  cards. Residual allowlisted News10 / Times Union non-local and NWS Albany /
  Glens Falls climate remain intentional.
- **Work:**
  - Gate local-TV Albany ``Source:`` lines under national chamber-control copy
    (Lark Street / Malta wire byline rescues retained).
  - Strong ``Albany art institute`` / New Netherland Institute / NNRC↔Albany;
    unlock ambiguous Queensbury via compact ``NY21`` (hashtag ``#NY21`` already
    did; Utah Saratoga Springs / bare Queensbury retained).
  - Grow eval + fn_search log/strategies.
- **Done when:** WNYT national Source: FP drops; Albany art institute and
  NY21+Queensbury FNs keep; eval P/R stay 1.000; unit tests cover the new cues.

### B-141 — Daily feed audit: Albany democrats metonym FP; Troy Listening Room / North Broadway Saratoga FNs
- **Status:** done ([#123](https://github.com/chriscarrollsmith/capital-region-feed/pull/123))
- **Why:** 2026-11-03 audit of last-24h AppView feed (~80 posts) found an active
  matcher FP among rematch-keeps: statewide ``Albany democrats didn't assess
  tariffs`` / ``can't vote in DC`` blame copy kept via strong
  ``albany democrats``. Stale index still served already-gated anger-at-Albany /
  Times Union Mid-Hudson / downtown-in rows plus soft-prior / resident /
  allowlist intentional keeps (Utica Phoenix, Mid-Hudson music, NWS Albany).
  Planned ``fn_search.py`` slate (8) all ran OK; Cap Region FN via
  ``Saratoga Springs`` (North Broadway condo) plus exploratory ``Troy Listening
  Room`` / ``North Broadway``.
- **Work:**
  - Extend Albany statehouse metonym for ``Albany democrats`` + didn't/can't /
    tariffs / DC framing (Hochul rally / Common Council rescue retained).
  - Strong ``Troy Listening Room``; ``North Broadway`` + Saratoga Springs (bare
    Broadway and Utah Saratoga Springs retained).
  - Grow eval + fn_search log/strategies.
- **Done when:** Albany-democrats metonym FP drops; Troy Listening Room and
  North Broadway + Saratoga Springs FNs keep; eval P/R stay 1.000; unit tests
  cover the new cues.

### B-140 — Daily feed audit: anger-at-Albany / who-run-Albany FPs; Saratoga Polo FN (fold #121)
- **Status:** done ([#121](https://github.com/chriscarrollsmith/capital-region-feed/pull/121))
- **Why:** 2026-11-02 audit of last-24h AppView feed (~53 posts) found active
  matcher FPs among rematch-keeps: POLITICO ``anger at Albany`` / ``who run
  Albany`` statewide campaign copy (title-only ``albany_with_ny_context`` and
  ``ALBANY, New York`` dateline ``strong_positive`` spam mirrors). Stale index
  still served already-gated downtown-in / Times Union Mid-Hudson rows (rematch
  drops after folding #121). Residual allowlisted News10 / Times Union
  non-local and NWS Albany climate remain intentional. Planned ``fn_search.py``
  slate (8) all ran OK with no Cap Region FNs; exploratory ``Saratoga Polo``
  surfaced the Polo Club redevelopment FN (was ``ambiguous_no_context:saratoga``).
  Folds unmerged #119/#120/#121.
- **Work:**
  - Extend Albany statehouse metonym for ``anger at Albany`` / ``who run(s) Albany``.
  - Strong ``Saratoga Polo`` / ``Saratoga Polo Club`` (Utah Saratoga Springs retained).
  - Grow eval + fn_search log/strategies; supersede #121.
- **Done when:** Anger-at-Albany / who-run-Albany FPs drop; Saratoga Polo FN
  keeps; Common Council / Capital Region rescues and Utah Saratoga Springs stay
  correct; eval P/R stay 1.000; unit tests cover the new cues.

### B-139 — Daily feed audit: Times Union Mid-Hudson / Albany politicians FPs; Queensbury Supervisor / Skidmore handle / Proctors Theatre FNs (fold #120)
- **Status:** done ([#121](https://github.com/chriscarrollsmith/capital-region-feed/pull/121))
- **Why:** 2026-11-01 audit of last-24h AppView feed (~40 posts) found active
  matcher FPs among rematch-keeps: third-party Dutchess County Flock wire kept
  solely via a bare ``Times Union`` source line; and satirical ``Albany
  politicians`` + ``ALBANY, NEW YORK`` Hochul AI-chatbot legislation spam kept
  via strong ``albany, new york``. Stale index still served already-gated
  downtown-in / Oregon South Albany / MD-DC / Clifton Park UK / Albany-bill
  rows (rematch drops after folding #120). Residual allowlisted News10 /
  Times Union non-local and NWS Albany / Glens Falls climate remain
  intentional. Planned ``fn_search.py`` slate (8) all ran OK; Cap Region FNs:
  Queensbury Supervisor at Large, ``@skidmorecollege`` + Saratoga Springs, and
  exploratory ``@atproctorstheatre`` Scream screening. Folds unmerged #119/#120.
- **Work:**
  - Gate Times Union + Mid-Hudson place without Cap Region rescue.
  - Extend Albany statehouse metonym for ``Albany politician(s)``.
  - Strong Queensbury Supervisor; ``skidmorecollege`` handle; Proctor's /
    Proctors Theatre / ``@atproctorstheatre`` (exam proctors retained as drop).
  - Grow eval + fn_search log/strategies; supersede #120.
- **Done when:** Mid-Hudson Times Union and Albany-politicians FPs drop;
  Queensbury Supervisor / Skidmore handle / Proctors Theatre FNs keep; boxing
  Queensbury Rules and SOM / exam proctors stay out; eval P/R stay 1.000;
  unit tests cover the new cues.

### B-138 — Daily feed audit: downtown-in (?x) `#?` FP; Gabler Realty / Latham→Glenville FNs (fold #119)
- **Status:** done ([#120](https://github.com/chriscarrollsmith/capital-region-feed/pull/120))
- **Why:** 2026-10-31 audit of last-24h AppView feed (~65 posts) found an active
  matcher FP: Halloween downtown costume copy kept via `strong_positive`
  because `(?x)` treated unescaped `#?saratoga` as a comment, leaving
  `downtown/side street in` as the whole alternative. Stale index still served
  already-gated MD-DC capital region (and soft-prior Delmar/Latham biz wires
  rematch-clean without soft priors until strong cues land). Residual
  allowlisted News10 / Times Union non-local and NWS Albany / Glens Falls
  climate remain intentional. Planned `fn_search.py` slate (8) all ran OK with
  no Cap Region FNs; exploratory Gabler Realty / Glenville / ScotlandShop
  searches surfaced Delmar realty and Latham→Glenville HQ FNs. Folds unmerged
  #119 (Oregon South/West Albany / Albany bill / Troy Night Out).
- **Work:**
  - Escape `#?saratoga` as `\#?saratoga` in the downtown/side-street strong cue.
  - Strong Gabler Realty / realty in Delmar; Latham→Glenville HQ / Town of
    Glenville (bare Ohio Glenville retained as drop).
  - Grow eval + fn_search log/strategies; supersede #119.
- **Done when:** bare downtown/side-street-in FPs drop; `#Saratoga Springs` /
  Saratoga Springs street cards, Gabler Realty, and Latham→Glenville HQ keep;
  Ohio Glenville stays out; eval P/R stay 1.000; unit tests cover the new cues.

### B-137 — Daily feed audit: Oregon South/West Albany RedHawks; Albany bill; Troy Night Out / Whitney / Queensbury board FNs
- **Status:** done ([#119](https://github.com/chriscarrollsmith/capital-region-feed/pull/119))
- **Why:** 2026-10-30 audit of last-24h AppView feed (~75 posts) found active
  matcher FPs among rematch-keeps: Oregon `South Albany RedHawks` /
  `West Albany Bulldogs` volleyball cards matching bare `south albany` strong
  without High School/Oregon tokens; and `Albany bill` + Central Hudson /
  Hudson Valley / Rochester Beacon public-power wires kept via
  `albany_with_ny_context`. Stale index still served already-gated Clifton Park
  UK / MD-DC capital region / WAMC NY-21 posts (rematch drops). Residual
  allowlisted News10 / Times Union non-local and NWS Albany / Glens Falls
  climate remain intentional. Planned `fn_search.py` slate (8) all ran OK;
  Cap Region FNs: Queensbury Town Board / board ethics and Marylou Whitney /
  Saratoga Springs estate. Exploratory Troy Night Out / Marylou Whitney
  searches confirmed those FNs.
- **Work:**
  - Gate Oregon South/West Albany mascots and dual-school co-occurrence.
  - Extend Albany statehouse metonym for `Albany bill` (Common Council rescue).
  - Strong Troy Night Out; Marylou Whitney / Cady Hill+Saratoga; Queensbury
    Town Board / board (UK tunnel retained).
  - Grow eval + fn_search log/strategies.
- **Done when:** Oregon RedHawks/Bulldogs and Albany-bill FPs drop; Troy Night
  Out / Whitney / Queensbury board FNs keep; UK Queensbury Tunnel and South
  Albany Airport TPs unchanged; eval P/R stay 1.000; unit tests cover the new
  cues.

### B-136 — Daily feed audit: WAMC NY-21 FP; Ethan Allen / Halfmoon / Saratoga street FNs (fold #116)
- **Status:** done ([#117](https://github.com/chriscarrollsmith/capital-region-feed/pull/117))
- **Why:** 2026-10-29 audit of last-24h AppView feed (~99 posts) found one new
  active matcher FP among rematch-keeps: bare `wamc` keeping a NY-21 / North
  Country deepfake-candidate wire with no Cap Region place news. Residual
  allowlisted News10 / Times Union non-local and NWS Albany / Glens Falls
  climate remain intentional. Planned `fn_search.py` slate (8) all ran OK;
  Cap Region FNs: Saratoga Springs side-street photo and Amtrak Ethan Allen
  Express delay without a station name. Exploratory Halfmoon search also
  surfaced a Town of Halfmoon property-purchase wire omitted `, NY`.
- **Work:**
  - Gate bare `wamc` + NY-21 / North Country (Cap Region / NY-20 rescue).
  - Strong `ethan allen express`; Halfmoon property/purchase cues; Saratoga
    Springs side-street / downtown cues (Utah crash gate retained).
  - Grow eval + fn_search log; supersede #116.
- **Done when:** WAMC NY-21 FP drops; Ethan Allen / Halfmoon / Saratoga street
  FNs keep; Utah Saratoga Springs still drops; eval P/R stay 1.000; unit tests
  cover the new cues.

### B-135 — Daily feed audit: Capitol Region / Albany Comic Con / SPAC lawn FNs (fold #115)
- **Status:** done ([#116](https://github.com/chriscarrollsmith/capital-region-feed/pull/116))
- **Why:** 2026-10-28 audit of last-24h AppView feed (~69 posts) found no new
  active matcher FPs among rematch-keeps after folding unmerged #115 (WAMC
  statewide wildlife / SUNY roster gates + Queensbury cues). Residual
  allowlisted News10 / Times Union non-local and NWS Albany / Glens Falls
  climate remain intentional. Planned `fn_search.py` slate (8) all ran OK with
  no Cap Region FNs in the 24h window. Events/near-miss review surfaced durable
  recall gaps: `Capitol Region` misspelling (vs `Capital Region`), bare
  `Albany Comic Con`, and SPAC ticket guides that pair lawn/pavilion without a
  Saratoga token.
- **Work:**
  - Fold `capitol region/district` to `capital …` in `_normalize` so strong
    positives and off-region conflict gates share one spelling; keep CT
    `Capitol Planning Region` untouched.
  - Strong `albany comic con`; SPAC↔lawn/pavilion event-venue co-occurrence;
    grow eval + fn_search log; supersede #115.
- **Done when:** Capitol Region / Albany Comic Con / SPAC lawn-pavilion FNs keep;
  MD/DC capitol misspellings and blank-check SPAC still drop; eval P/R stay
  1.000; unit tests cover the new cues.

### B-134 — Daily feed audit: WAMC statewide wildlife / SUNY roster FPs; Queensbury FNs
- **Status:** done ([#115](https://github.com/chriscarrollsmith/capital-region-feed/pull/115))
- **Why:** 2026-10-27 audit of last-24h AppView feed (~55 posts) found two new
  active matcher FPs among rematch-keeps: bare `wamc` keeping a statewide NYS
  Wildlife Action Plan wire with no Cap Region place news, and Albany named only
  as one SUNY campus in a UUP statewide roster (Fredonia / Cobleskill / Buffalo /
  Brockport). Residual allowlisted News10 / Times Union non-local and NWS Albany /
  Glens Falls climate remain intentional. Planned `fn_search.py` slate (8) all
  ran OK with no Cap Region FNs; ad-hoc `Queensbury` / `Queensbury NY` /
  `Aviation Mall` surfaced Queensbury NY tourism and `#glensfalls` /
  `#warrencountyny` civic FNs. Not counted: KALB / De Kalb / German kalb noise;
  Queensbury Rules boxing; allowlisted non-local; Local 518 AFM keep.
- **Work:**
  - Add `_wamc_statewide_wildlife_conflict` and `_albany_suny_roster_conflict`;
    strong `#glensfalls` / Queensbury NY / Aviation Mall / `#warrencountyny`
    cues with Queensbury-rules gate; grow eval + fn_search log/strategies.
- **Done when:** Audited FPs drop; Queensbury / Glens Falls hashtag FNs keep;
  boxing Queensbury rules and Cap Region WAMC/UAlbany counterparts stay correct;
  eval P/R stay 1.000; unit tests cover the new gates.

### B-133 — Daily feed audit: WAMC Bard College FP; Phish/Saratoga/SPAC/Albany FNs (fold #112)
- **Status:** done ([#114](https://github.com/chriscarrollsmith/capital-region-feed/pull/114))
- **Why:** 2026-10-26 audit of last-24h AppView feed (~49 posts) found one new
  active matcher FP among rematch-keeps: Mid-Hudson Bard College / Botstein
  wires kept solely by a bare `wamc` strong positive. Residual allowlisted
  News10 / Times Union non-local and NWS Albany / Glens Falls climate remain
  intentional. Planned `fn_search.py` slate (8) all ran OK; Cap Region FNs:
  Phish at Saratoga Springs, Albany pre-show / Phish dinner, SPAC '85 / spac 25
  year cards (ad-hoc `Phish Albany` / `SPAC` also hit). Not counted: KALB /
  De Kalb / goldenes Kalb; Polish spać / SpaceX / blank-check SPAC noise;
  corporate SPAC mergers. Also folds unmerged 2026-10-24/25 fixes from #111 /
  #112 onto main.
- **Work:**
  - Add `_wamc_bard_college_conflict` for Bard/Botstein/Annandale without Cap
    Region rescue; strong Phish↔Saratoga Springs / concert, Albany↔Phish /
    pre-show, and SPAC year / Phish cues; grow eval + fn_search log/strategies;
    include #111/#112 matcher gates.
- **Done when:** Audited Bard/WAMC FP drops; Phish/Saratoga/SPAC/Albany FNs
  keep; Disney/Utah and corporate SPAC counterparts stay correct; eval P/R stay
  1.000; unit tests cover the new gates.

### B-132 — Daily feed audit: out-of-Albany / leadership-to-Albany / N. Albany St FPs; Gideon Putnam / Amtrak SAR / Saratoga vote FNs (fold #111)
- **Status:** done ([#112](https://github.com/chriscarrollsmith/capital-region-feed/pull/112))
- **Why:** 2026-10-25 audit of last-24h AppView feed (~63 posts) found three new
  active matcher FPs among rematch-keeps: statewide "Keep Blakeman out of
  Albany" unlocked by the Albany↔Hochul strong window; "leadership to Albany"
  campaign metonym with bare NY context; and Groton / `#NY19` "N. Albany St."
  street-address cards. Residual MD/DC Banner capital-region listicles
  rematch-drop via existing gates. Planned `fn_search.py` slate (8) all ran OK;
  Cap Region FNs: Gideon Putnam hotel, Amtrak south of Saratoga Springs (SAR),
  Saratoga Springs early-voting copy (ad-hoc `Gideon Putnam` /
  `Ethan Allen Express` also hit). Not counted: fictionalized Saratoga Springs
  novel setting; KALB / De Kalb / goldenes Kalb homographs; allowlisted News10 /
  Times Union non-local; NWS Albany / Glens Falls climate intentional. Also
  folds unmerged 2026-10-24 fixes from #111 onto main.
- **Work:**
  - Extend `_albany_statehouse_metonym_conflict` for `out of Albany` /
    `leadership to Albany` and apply it on the strong-positive path; expand
    Albany St. CNY/Finger Lakes/`#NY19` street gate; strong Gideon Putnam /
    Saratoga Springs (SAR) / south-of / vote cues; grow eval + fn_search
    log/strategies; include #111 matcher gates.
- **Done when:** Audited FPs drop; Saratoga venue/rail/vote FNs keep;
  Disney/Utah and Cap Region street counterparts stay correct; eval P/R stay
  1.000; unit tests cover the new gates.

### B-131 — Daily feed audit: rest-of-Albany / CBA Monsignor Martin FPs; Saratoga show FNs
- **Status:** done ([#111](https://github.com/chriscarrollsmith/capital-region-feed/pull/111))
- **Why:** 2026-10-24 audit of last-24h AppView feed (~74 posts) found two new
  active matcher FPs among rematch-keeps: off-region NY Senate District 27
  write-in using "the rest of Albany" as statehouse audience
  (`albany_with_ny_context`), and Buffalo News Monsignor Martin / Canisius copy
  unlocked by bare `Christian Brothers Academy` strong token. Residual served
  MD/DC Banner "capital region" listicles and prior Albany-sent / Albany
  operative posts rematch-drop via existing gates. Planned `fn_search.py` slate
  (8) all ran OK; Cap Region FNs: "show in Saratoga Springs" /
  "Saratoga Springs show" (ad-hoc `show Saratoga Springs` /
  `tonight Saratoga Springs` also hit). Not counted: Saratoga Springs housing
  bots without NY disambiguation; Jon Kalb / De Kalb / goldenes Kalb under
  `KALB`; allowlisted News10 / Times Union non-local; NWS Albany / Glens Falls
  climate intentional.
- **Work:**
  - Extend `_albany_statehouse_metonym_conflict` for `rest of Albany` (not
    County); Monsignor Martin CBA WNY gate; strong `show in/at` /
    `Saratoga Springs show`; grow eval + fn_search log/strategies.
- **Done when:** Audited FPs drop; Saratoga show FNs keep; Disney/Utah and
  Section 2 CBA counterparts stay correct; eval P/R stay 1.000; unit tests
  cover the new gates.

### B-130 — Daily feed audit: KALB ICAO route-card FNs (fold #109)
- **Status:** done ([#110](https://github.com/chriscarrollsmith/capital-region-feed/pull/110))
- **Why:** 2026-10-23 audit of last-24h AppView feed (~64 posts) found no new
  active matcher FPs among rematch-keeps. Residual served MD/DC Banner
  "capital region" listicles rematch-drop via existing handle gates after
  folding #109. Planned `fn_search.py` slate (8) all ran OK with no Cap Region
  FNs. Ad-hoc `KALB` surfaced CelebPlanes ADS-B hero cards (`KALB → KELM` /
  `CYUL → KALB`) that omit the Albany token and previously required
  Albany↔KALB proximity. Not counted: bare `#UpstateNY` photo bots, Lake George
  / Queensbury tourism (outside core Cap Region / O'Keeffe gate), HVCC clock
  spam, CBS6 Albany YouTube national clips. Also folds unmerged 2026-10-18..22
  fixes from #104 / #106 / #107 / #108 / #109 onto main.
- **Work:**
  - Strong `KALB →` / `→ KALB` uppercase ICAO route cards (US K*** / Canadian
    C*** peers); grow eval + fn_search log/strategies; include #109 matcher
    gates.
- **Done when:** Audited residual FPs stay dropped; KALB route-card FNs keep;
  KALB-TV LA / surname Kalb / `NEWS → KALB` still drop; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-129 — Daily feed audit: Albany-sent statehouse FP; live from Saratoga / KALB window / Rensselear FNs (fold #108)
- **Status:** done ([#109](https://github.com/chriscarrollsmith/capital-region-feed/pull/109))
- **Why:** 2026-10-22 audit of last-24h AppView feed (~69 posts) found one new
  active matcher FP among rematch-keeps: off-region NY-17 politics using
  "Albany sent rebate checks" as legislature metonym (`albany_with_ny_context`).
  Allowlisted News10 / Times Union and NWS Albany / Glens Falls climate remain
  intentional. Rematch already drops 2026-10-21 Albany operative / dysfunctional
  / `#Albany` geotag FPs after folding #108. Planned `fn_search.py` slate (8)
  all ran OK; Cap Region FNs: "live from Saratoga Springs", Albany↔KALB ADS-B
  window (~42 chars), and "Rensselear" Amtrak typo. Ad-hoc confirmations for
  those queries. Also folds unmerged 2026-10-18..21 fixes from #104 / #106 /
  #107 / #108 onto main.
- **Work:**
  - Extend statehouse metonym for `albany sent`; `live from saratoga springs`;
    widen Albany↔KALB window; strong `rensselear`; grow eval + fn_search
    log/strategies; include #108 matcher gates.
- **Done when:** Audited FP drops; FNs keep; Disney Saratoga / KALB-TV LA
  counterparts still drop; eval P/R stay 1.000; unit tests cover the new gates.

### B-128 — Daily feed audit: Albany operative / statehouse / #Albany geotag FPs; Ballston Lake FN (fold #107)
- **Status:** done ([#108](https://github.com/chriscarrollsmith/capital-region-feed/pull/108))
- **Why:** 2026-10-21 audit of last-24h AppView feed (~67 posts) found active FPs
  among rematch-keeps: statewide "Albany operative" PAC cards, "dysfunctional
  Albany" NY Senate metonym, and `#Albany` Medicare geotag unlocked by New York
  StateWide Senior Action Council cards. Allowlisted News10 / Times Union and
  NWS Albany / Glens Falls climate remain intentional. Planned `fn_search.py`
  slate (8) all ran OK; Cap Region FN: Saratoga Springs childhood copy with
  Ballston Lake (`ambiguous_no_context`). Ad-hoc `Ballston Lake` confirmed the
  same URI. Also folds unmerged 2026-10-18..20 fixes from #104 / #106 / #107
  onto main.
- **Work:**
  - Strong `ballston lake`; gate `albany operative(s)`, `dysfunctional albany`,
    and hashtag-only `#albany` geotags (local / Capital Region rescues retained);
    grow eval + fn_search log/strategies; include #107 matcher gates.
- **Done when:** Audited FPs drop; Ballston Lake FN keeps; Disney Saratoga
  counterpart still drops; eval P/R stay 1.000; unit tests cover the new gates.

### B-127 — Daily feed audit: concert in Saratoga Springs / Albany Common Council FNs (fold #107)
- **Status:** done ([#107](https://github.com/chriscarrollsmith/capital-region-feed/pull/107))
- **Why:** 2026-10-20 audit of last-24h AppView feed (~66 posts) found no new active
  matcher FPs among rematch-keeps (allowlisted News10 / Times Union statewide,
  NWS Albany, Waterford NY vessel alerts intentional). Rematch already drops
  prior Malta EU / Troy OH / Victoria Oak Bay / East Brunswick / Newtonville
  Books noise until purge. Planned `fn_search.py` slate (8) all ran OK; 2 Cap
  Region FNs: "this concert in Saratoga Springs" (`ambiguous_no_context`) and
  Albany Common Council / Capital commuter-tax card (`bare_albany`). Ad-hoc
  `concert Saratoga Springs` confirmed the concert FN. Also folds unmerged
  2026-10-18/19 fixes from #104 / #106 onto main.
- **Work:**
  - Strong `concert in/at saratoga springs` (Utah/Disney retained);
    `albany('s) common council` + windowed pairing; grow eval + fn_search
    log/strategies; include #106 matcher gates (builds on #106 / B-126).
- **Done when:** Audited FNs keep; Utah/Disney counterparts drop; eval P/R stay
  1.000; unit tests cover the new gates.

### B-126 — Daily feed audit: I'm in Saratoga Springs / Saratoga Music Hall / Home Made Theater FNs (fold #104 FPs)
- **Status:** done ([#106](https://github.com/chriscarrollsmith/capital-region-feed/pull/106))
- **Why:** 2026-10-19 audit of last-24h AppView feed (~80 posts) found no new active
  matcher FPs among rematch-keeps (allowlisted News10 / Times Union statewide,
  NWS Albany, Waterford NY vessel alerts intentional). Rematch already drops
  prior Malta EU / Troy OH / Waterford Ireland / Newtonville Books noise until
  purge. Planned `fn_search.py` slate (8) all ran OK; 2 Cap Region FNs from
  Saratoga Springs plus ad-hoc venue queries: first-person "I'm in Saratoga
  Springs this weekend" and Home Made Theater at Saratoga Music Hall / "Saratoga
  Springs theater company" card (`ambiguous_no_context`). Also folds unmerged
  2026-10-18 FP fixes from #104 onto main.
- **Work:**
  - Strong `i'm/i am in saratoga springs`, `saratoga music hall`,
    `home made theater`, `saratoga springs theater` (Utah/Disney conflicts
    retained); grow eval + fn_search log/strategies; include #104 matcher
    gates (builds on #104 / B-125).
- **Done when:** Audited FNs keep; Utah counterpart drops; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-125 — Daily feed audit: Victoria Oak Bay/Saanich CR / East Brunswick NJ / Bethlehem NH / Tartarian Troy / Newtonville Books; Live in Saratoga Springs FN
- **Status:** done ([#104](https://github.com/chriscarrollsmith/capital-region-feed/pull/104))
- **Why:** 2026-10-18 audit of last-24h AppView feed (~131 posts) found active FPs:
  Greater Victoria capital-region post listing Oak Bay / Saanich without "BC";
  East Brunswick NJ USPS dump unlocked by an off-region NY ZIP; Bethlehem NH USPS
  dump unlocked by Yonkers NY; Tartarian myth "city of Troy" via municipal strong;
  `@newtonvillebooks` Boston launch matching `newtonville` strong prefix. FN:
  Genesis "Live in Saratoga Springs" 1978 SPAC bootleg (`ambiguous_no_context`).
  Planned `fn_search.py` slate (8) all ran OK; 1 Cap Region FN. Residual: allowlisted
  News10 / Times Union statewide; NWS Albany / Waterford NY vessel alerts intentional;
  Dutch AD Rotterdam / Malta EU rematch-drops until purge.
- **Work:**
  - Add Oak Bay / Saanich to Canadian capital-region cues; `east brunswick` hard
    negative; Bethlehem NH in Bethlehem other-state gate; Tartarian/Odin Troy
    ancient conflict; `\bnewtonville\b` strong + newtonvillebooks handle cues;
    `live in/at saratoga springs` strong (Utah/Disney conflicts retained); grow
    eval + fn_search log (builds on #102 / B-124).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-124 — Daily feed audit: Chicago South Albany Ave / Troy MO Rensselaer / Far Rockaway Brunswick / WAMC Springfield; mansion + Leandra FNs
- **Status:** done ([#102](https://github.com/chriscarrollsmith/capital-region-feed/pull/102))
- **Why:** 2026-10-17 audit of last-24h AppView feed (~116 posts) found active FPs:
  Chicago Kedzie Pink Line housing map kept via `south albany` strong overriding
  Albany Avenue / Troy Street hard-negatives; Troy MO Lincoln County citizen-portal
  card kept via hallucinated Rensselaer County entity; Far Rockaway Brunswick Ave
  showroom kept via Brunswick + NY context; WAMC Springfield MA / Healey / WMass
  east-west rail kept via bare `wamc`. FNs: Albany + governor's mansion (bare_albany);
  Amsterdam/Milton/Rotterdam DWI with Leandra's Law (rotterdam ambiguous_no_context).
  Planned `fn_search.py` slate (8) all ran OK; 2 Cap Region FNs from ad-hoc civic
  queries. Rematch already drops Dutch AD Rotterdam / Malta EU from prior audits
  (PR #101 still open). Residual: allowlisted News10 / Times Union statewide;
  University at Albany bylines / NWS Albany / Waterford NY vessel alerts intentional.
- **Work:**
  - Narrow `south albany` away from Avenue/Street; block Albany Ave / Troy Street over
    strong; Troy MO / `citizenptnewsmo` Rensselaer gate; Far Rockaway Brunswick Ave
    conflict; extend WAMC Western Mass to Springfield/Healey/WMass; governor's mansion
    strong pairing; Leandra's Law in `_NY_CONTEXT`; grow eval + fn_search log
    (builds on #101 / B-123).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-123 — Daily feed audit: fungal Empire Underground / Iceland Capital Region Police / Galway Bay RTÉ; #NY21 FN
- **Status:** done ([#101](https://github.com/chriscarrollsmith/capital-region-feed/pull/101))
- **Why:** 2026-10-16 audit of last-24h AppView feed (~88 posts) found active FPs:
  Mycelium Empire / Capra Solutions card kept via case-insensitive `empire underground`
  (fungal empire underground); Bytes Europe Reykjavik Capital Region Police VPN warning
  kept via bare `capital region` without Iceland tokens; RTÉ Galway Bay Murders /
  Connemara card kept via Galway + New York detective. FN: Broadway in Saratoga Springs
  + `#NY21` dropped (`#ny\b` does not match `#NY21`; hyphenated `NY-21` already unlocked).
  Planned `fn_search.py` slate (8) all ran OK; 1 Cap Region FN. Rematch already drops Dutch
  AD Rotterdam / Malta EU / Waterford Ireland / Troy OH from prior audits (PR #100 still
  open). Residual: allowlisted News10 / Times Union statewide; Freeman's Farm 1777 board
  game / WAMC USA Today quote / Revolutionary War victory at Saratoga intentional.
- **Work:**
  - Case-sensitive `Empire Underground` + `#empireunderground`; Iceland kennitala /
    byteseu handle gate; Galway Connemara / Galway Bay / RTÉ cues; `#ny\d{1,2}` in
    `_NY_CONTEXT`; grow eval + fn_search log (builds on #100 / B-122).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-122 — Daily feed audit: Spanish cdta / 🇨🇦 capital region / Hot Springs Spa City / Troy Hills NJ / Cazenovia Albany Street
- **Status:** done ([#100](https://github.com/chriscarrollsmith/capital-region-feed/pull/100))
- **Why:** 2026-10-15 audit of last-24h AppView feed (~153 posts since 2026-10-14T09:00Z)
  found active FPs: Spanish vegan recipe `4 cdta` (cucharadita) kept via `\bcdta\b` transit
  token; bare `capital region` + 🇨🇦 kept without Canadian geo cues; Hot Springs AR
  Documentary Film Festival `Spa City` kept via Saratoga nickname; Parsippany-Troy Hills,
  NJ internship card kept via Troy + NYC context glue; Cazenovia Public Library
  `100 Albany Street Cazenovia, NY` kept via albany+NY context. Planned `fn_search.py`
  slate (8) all ran OK with no Cap Region false negatives (Oswego/Finger Lakes
  `#UpstateNY` not counted). Rematch already drops Dutch AD Rotterdam / Malta EU /
  Waterford CT golf from prior audits (PR #99 still open). Residual: allowlisted News10 /
  Times Union statewide; Siena College Texas poll / WAMC statewide ICE / Albany Funny Bone
  tour stop / MiniVAN Troy NY leaderboard intentional.
- **Work:**
  - `_cdta_spanish_recipe_conflict`; 🇨🇦 in `_CANADIAN_GEO_CUE`; `_spa_city_hot_springs_conflict`;
    `_troy_hills_nj_conflict`; `_albany_street_cny_conflict`; grow eval + fn_search log
    (builds on #99 / B-121).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-121 — Daily feed audit: WAMC Westfield MA / Horseshoe Indy Saratoga PP; accented Caffè Lena FN
- **Status:** done ([#99](https://github.com/chriscarrollsmith/capital-region-feed/pull/99))
- **Why:** 2026-10-14 audit of last-24h AppView feed (~138 posts since 2026-10-13T09:00Z)
  found active FPs: WAMC `@wamc.org` Westfield Planning Board / Servistar / UMass Amherst
  data-center wires kept solely via `\bwamc\b` strong positive (WAMC also covers Western
  Mass); Horseshoe Indy handicapping card kept via `won … at Saratoga` window that crossed
  intervening `won at this track` to a past-performance `run at Saratoga`. FN: accented
  `Caffè Lena` + Saratoga Springs missed ASCII-only `caffe\s+lena`. Rematch already drops
  Dutch AD Rotterdam / Malta EU / Brunswick ME / Troy MI from prior audits (PR #98 still
  open). Residual: allowlisted News10 / Times Union statewide; Siena College Texas poll /
  Times Union fellowship / Skidmore co-author cards intentional.
- **Work:**
  - `_wamc_western_mass_conflict`; tighten win/at-Saratoga to skip intervening `at <other>`;
    accent-aware `caff[eèé]\s+lena`; grow eval + fn_search log (builds on #98 / B-120).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-120 — Daily feed audit: blue-collar hyphen / idiomatic larkfest; #capitalregionny / #AlbanyCounty / #WaterfordNY FNs
- **Status:** done ([#98](https://github.com/chriscarrollsmith/capital-region-feed/pull/98))
- **Why:** 2026-10-13 audit of last-24h AppView feed (~146 posts since 2026-10-12T09:00Z)
  found active FPs: GQ Mike Ditka `blue-collar city` kept as `strong_positive` (hyphen
  bypassed the existing `blue collar` lookbehind for Troy’s Collar City nickname);
  British idiomatic `larkfest` (Kynaston book post) kept via case-insensitive
  `\blarkfest\b` for Cap Region LarkFest. FNs: `#capitalregionny` / `#CapitalRegionNY`
  failed the `#capital(?:region|district)\b` hashtag (trailing `ny`); `#AlbanyCounty`
  and `#WaterfordNY` had no strong-positive hashtag forms. Rematch already drops Dutch
  AD Rotterdam / Malta EU / Brunswick ME / Troy MI / Freeman Farm Rd / CT CRCOG from
  prior audits (PR #97 still open). Residual: allowlisted News10 / Times Union
  statewide; Hochul “back to Albany” / LASNNY / KALB flight cards intentional.
- **Work:**
  - Hyphen lookbehind for Collar City; case-sensitive LarkFest / Lark Fest + `#larkfest`;
    `#capital(?:region|district)(?:ny|_ny)?`, `#albanycounty`, `#waterford(?:ny|_ny)`;
    grow eval + fn_search log (builds on #97 / B-119).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-119 — Daily feed audit: CT CRCOG / Cape Town Helderberg Strand / Sacramento window / egg farm / Freeman Farm Rd; Roosevelt Baths / Van Rensselaer Square FNs
- **Status:** done ([#97](https://github.com/chriscarrollsmith/capital-region-feed/pull/97))
- **Why:** 2026-10-12 audit of last-24h AppView feed (~89 posts since 2026-10-11T09:00Z)
  found active FPs: CT Citizen Portal `Capital Region Council of Governments` /
  Capitol Planning Region kept as `strong_positive`; Cape Town `Strand`→`Helderberg
  Industrial` municipal alert kept as `strong_positive` (strand-before gap in
  hard-negative window); Sacramento arts `capital region` card beyond the prior
  160-char CA cue window; PETA `at the egg farm` kept as `event_local_venue:at the
  egg`; Tesla `Freeman Farm Rd` (Duncan SC) kept via optional-`s` Freeman’s Farm
  battlefield token. FNs: Saratoga Springs Roosevelt Baths / mineral-bath spa
  weekend without `, NY`; Van Rensselaer Square job card without `, NY`. Rematch
  already drops Dutch AD Rotterdam / Malta EU / Brunswick NC / Tallahassee Albany
  / Troy MI jobs from prior audits. Residual: allowlisted News10 / Times Union
  statewide; Autumn Glow Festival bare keep intentional.
- **Work:**
  - CT capital-region CRCOG / Capitol Planning Region conflict; bidirectional
    Strand/Lwandle Helderberg Cape Town cues; widen CA capital-region window +
    `#ca` / citizenptnewsca; egg-farm venue lookahead; require possessive on
    Freeman’s Farm; Roosevelt Baths / mineral-bath and Van Rensselaer Square
    strong positives; grow eval + fn_search log.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-118 — Daily feed audit: Parting Glass song/film, Greater Albany OR school district; Saratoga Springs crime/finance / Assembly #Rotterdam FNs
- **Status:** done ([#96](https://github.com/chriscarrollsmith/capital-region-feed/pull/96))
- **Why:** 2026-10-11 audit of last-24h AppView feed (~93 posts since 2026-10-10T09:00Z)
  found active FPs: bare `The Parting Glass` (Ted Lasso / FFXIV / Amazon film / Ontario
  blog) kept as `strong_positive`; Greater Albany School District student `(OR)` kept as
  `strong_positive` despite existing public-schools OR gate. FNs: Saratoga Springs crime
  and finance/tax wire cards without `, NY` dropped as `ambiguous_no_context:saratoga
  springs`; Assemblymember Angelo Santabarbara `#Rotterdam` Columbus Day dinner dropped
  as `ambiguous_no_context:rotterdam` (Dutch homograph gate correctly strict). Rematch
  already drops Dutch AD Rotterdam / Malta EU / Brunswick NC / Tallahassee Albany from
  prior audits. Residual: allowlisted News10 / Times Union statewide; USPS multi-state
  Albany NY dump intentional; Yaddo culture roundup intentional.
- **Work:**
  - Require Saratoga cues for Parting Glass venue strong positive; expand Greater Albany
    OR school-district / `(OR)` paren cues; Saratoga Springs crime/finance/tax strong
    positives; allowlist `angelosantabarbara.bsky.social`; grow eval + fn_search log
    (builds on #95 / B-117).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-117 — Daily feed audit: Victoria BC Capital Region, Utah Saratoga Springs City Council, exam proctors; Saratoga Springs healthcare / Spa City / Albany Academy FNs
- **Status:** done ([#95](https://github.com/chriscarrollsmith/capital-region-feed/pull/95))
- **Why:** 2026-10-10 audit of last-24h AppView feed (~149 posts since 2026-10-09T09:00Z)
  found active FPs: `victoria.ca` municipal GOTV "Capital Region" kept as `strong_positive`;
  Citizen Portal UT `Saratoga Springs City Council` + Redwood Road / `#UT` kept as
  `strong_positive`; Tone Glow "teachers and proctors" / exam copy kept as
  `event_local_venue:proctors`. FN: Albany Business Review Saratoga Springs healthcare
  staffing shutdown dropped as `ambiguous_no_context:saratoga springs`. Near-miss recall:
  bare Spa City nickname and Albany Academy sports wires. Rematch already drops Dutch AD
  Rotterdam / Troy AL / Malta / Tallahassee Albany weather. Residual: allowlisted News10 /
  Times Union statewide; Amtrak Empire ALB; intentional Eufuria / Stewart's / Burnt Hills.
- **Work:**
  - Gate Victoria BC via `victoria.ca` domain/handle on Canadian capital-region conflict;
    Utah Saratoga Springs conflict (`#UT`, Redwood Road, citizenptnewsut); expand academic
    proctors cues; strong positives for Saratoga Springs healthcare/staffing, Spa City,
    Albany Academy; grow eval + fn_search log (builds on #92 / B-116).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-116 — Daily feed audit: Richmond Capital Region Airport Commission, KLAN Lansing flights, DelveInsight Albany dateline, Bedford UK River Street; Saint Rose / KALB / Saratoga Springs / Rensselaer I-90 FNs
- **Status:** done ([#92](https://github.com/chriscarrollsmith/capital-region-feed/pull/92))
- **Why:** 2026-10-09 audit of last-24h AppView feed (~129 posts since 2026-10-08T09:00Z)
  found active FPs after unmerged #91 lineage: Henrico Citizen Capital Region Airport
  Commission + Sandston kept as `strong_positive`; celebplanes `KLAN (Capital Region)` /
  `Capital Region→Pittsburgh` Lansing MI flights kept as `strong_positive`; rheumnow
  DelveInsight `(Albany, New York)` market-research dateline kept as `strong_positive`;
  UK `#Bedford` River Street street-works kept as `classifier:local_micro`. FNs: College
  of Saint Rose campus bare Albany (`bare_albany`); `KALB (Albany)` / Albany International
  flight cards (`bare_albany`); Eric Idle / George Crum potato chip / historic homes
  Saratoga Springs without `, NY`; I-90 bridge in Rensselaer. Rematch already drops
  Dutch AD Rotterdam / Malta / Troy AL weather from #91. Residual: bare Albany remote-job
  spam; allowlisted non-local (News10 Hudson Valley / Times Union statewide); USPS
  Saratoga multi-state dumps intentional; WAMC / Siena intentional.
- **Work:**
  - Expand VA capital-region cues (`Capital Region Airport Commission`, Sandston,
    Henrico); MI capital-region ICAO `KLAN` + Capital Region→Pittsburgh; DelveInsight
    Albany dateline conflict; Bedford UK River Street classifier scrub; Saint Rose /
    KALB / Albany International / Saratoga Springs civic-history / I-90 Rensselaer
    strong positives; grow eval with 2026-10-09 FP/TP/FN anchors (builds on #91 /
    B-115).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-115 — Daily feed audit: Troy Reeder Jets, Dutch LuxorTheater Rotterdam, Newtonville MA jobs, Surfliner/Via Rail, center-squares bake; Saratoga Springs civic / #TroyNY / SPAC / Oktoberfest FNs
- **Status:** done ([#91](https://github.com/chriscarrollsmith/capital-region-feed/pull/91))
- **Why:** 2026-10-08 audit of last-24h AppView feed (~188 posts since 2026-10-07T09:00Z)
  found active FPs after unmerged #90 lineage: NFL scouting cards naming linebacker
  Troy Reeder + New York Jets kept as `ambiguous_with_context:troy`; Dutch
  LuxorTheater / Cats premiere + Winter Garden NYC kept as
  `ambiguous_with_context:rotterdam`; educativ `MA - Newtonville` job kept as
  `strong_positive`; Amtrak Pacific Surfliner / Via Rail alerts kept as
  `multi_local_places` via stale Albany-Rensselaer image alt; sourdough bake alt
  "four center squares" kept as `classifier:local_micro`. FNs: bare Saratoga Springs
  civic/tourism (parade, freezes hires, Homebase Clubhouse, Uncommon Grounds) and
  NYT-bestseller + Saratoga Springs store blocked by whole-post `New York Times`
  hard negative; `#TroyNY` hashtag; SPAC lodging without Saratoga token; NEWS10
  Oktoberfest Capital Region listing gated by Germany capital-region conflict.
  Rematch already drops ~51 stale NL Rotterdam / Brunswick / Malta index rows.
  Residual: bare Albany remote-job spam; allowlisted non-local (News10 Hudson Valley);
  USPS Delmar multi-state dumps intentional; WAMC / Siena intentional.
- **Work:**
  - Expand Troy person-name NFL/Jets cues; LuxorTheater Dutch musical cues on
    `_MALTA_EUROPE`; `MA - Newtonville` on `_NEWTONVILLE_MA`; Pacific Surfliner /
    Via Rail hard negatives; bake "center squares" classifier scrub; narrow NYT
    hard negative to guild `New York Times Union`; Saratoga Springs civic/tourism
    + `#TroyNY` + SPAC lodging strong positives; Oktoberfest exception on Germany
    capital-region conflict; grow eval with 2026-10-08 FP/TP/FN anchors (builds on
    #90 / B-114).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-114 — Daily feed audit: Dutch de Kooning/Rijksmuseum Rotterdam, Newtonville Books MA, Milford CT River Street; Saratoga Rte 50 / Skidmore / Stewart's / PIP FNs
- **Status:** done ([#90](https://github.com/chriscarrollsmith/capital-region-feed/pull/90))
- **Why:** 2026-10-07 audit of last-24h AppView feed (~133 posts since 2026-10-06T09:00Z)
  found active FPs after unmerged #89 lineage: `news-flows-nl` Dutch Telegraaf /
  Rijksmuseum de Kooning wire kept as `ambiguous_with_context:rotterdam` via New York;
  `akashicbooks` Newtonville Books / Newton, MA event kept as `strong_positive` (comma
  form `Newton, MA` missed `newton ma` conflict); `milfordphoto` Milford CT camera-shop
  event kept as `classifier:local_micro` via River Street. FNs: educativ Saratoga
  Springs Rte 50 job (`ambiguous_no_context:saratoga springs`); nystatemusic Skidmore
  College residency (`no_match`); Stewart's Shops recall without dateline (`no_match`);
  PIP Global Safety Latham product wire (`ambiguous_no_context:latham`). Rematch already
  drops Troy Trojans / Saratoga CA / Malta / NL Rotterdam stale index rows. Residual:
  bare Albany job spam; allowlisted non-local (Times Union Buffalo / News10 Poughkeepsie);
  WAMC western Mass intentional; NYC Mamdani “changes in Albany” capital-politics soft
  keeps; USPS Albany multi-state dumps intentional.
- **Work:**
  - Expand `_MALTA_EUROPE` Dutch art/Telegraaf cues; widen `_NEWTONVILLE_MA` for
    `Newton, MA` / Newtonville Books; gate Milford CT River Street in classifier;
    strong positives for Saratoga Springs Rte 50, Skidmore College, Stewart's Shops,
    PIP Global Safety; grow eval with 2026-10-07 FP/TP/FN anchors (builds on #89 /
    B-113).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-113 — Daily feed audit: Care Bears cup, Troy MI council, Troy Sowell Greece NY, Quebec National-Capital / CHEK / Lima Peru; Saratoga Springs with / Albany community FNs
- **Status:** done ([#89](https://github.com/chriscarrollsmith/capital-region-feed/pull/89))
- **Why:** 2026-10-06 audit of last-24h AppView feed (~166 posts since 2026-10-05T09:08Z)
  found active FPs after unmerged #88 lineage: `pedersen74` Care Bears cup kept as
  `strong_positive` via optional-apostrophe `bear's cup`; Citizen Portal
  `#TroyCityOaklandCounty` / `#MI` Troy City Council kept as `strong_positive` (Michigan
  conflict not applied on the strong path); `byteseu` Greece, N.Y. crime wire naming
  `Troy Sowell, 36` kept as `ambiguous_with_context:troy`; Quebec `National-Capital`
  hyphen + Montreal/PQ capital-region politics; `cheknews.ca` Victoria BC capital region;
  Lima Peru municipal “capital region” Pravda card. FNs: conversational
  `In Saratoga Springs with …` (`ambiguous_no_context:saratoga springs`);
  `Albany community … Hudson Ave` (`bare_albany`). Rematch already drops Malta /
  Rotterdam NL / Troy Carter / Brunswick MO stale index rows (~54). Residual: bare
  Albany job spam; allowlisted non-local; WAMC / Siena intentional; ~54 rematch-drops
  until purge.
- **Work:**
  - Require apostrophe on Bear's Cup; expand Troy Michigan Oakland County / #MI cues and
    apply on strong path; Troy person age-tag / Greece N.Y. cues; hyphen
    `National-Capital region` hard-negative; Quebec/Montreal/PQ Canadian cues;
    `cheknews` handle gate; Peru/Lima capital-region conflict; strong positives for
    `in Saratoga Springs with` and `Albany community`; grow eval with 2026-10-06
    FP/TP/FN anchors (builds on #88 / B-112).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-112 — Daily feed audit: Winter Park Playhouse, Center Square NASA wire, Dutch Rotterdam-Zuid fashion week, Bethlehem MD USPS; Rotterdam Elks / Mohawk Hudson FNs
- **Status:** done ([#88](https://github.com/chriscarrollsmith/capital-region-feed/pull/88))
- **Why:** 2026-10-05 audit of last-24h AppView feed (~108 posts since 2026-10-04T09:01Z)
  found active FPs after unmerged #87 lineage: Orlando Sentinel `Winter Park Playhouse`
  kept as `strong_positive` via bare `park playhouse`; `newsarea` NASA Moon-to-Mars card
  kept as `classifier:local_micro` via prose “told The Center Square” / “The Center Square
  asked”; Dutch Trouw `Rotterdam-Zuid` fashion week kept as `ambiguous_with_context:rotterdam`
  via “Na Parijs, Londen en New York”; `every-usps-box` `BETHLEHEM MD` dump unlocked via
  `NEW YORK NY` as `ambiguous_with_context:bethlehem`. FNs: Angelo Santabarbara
  Rotterdam Elks Lodge scholarship dinner (`ambiguous_no_context:rotterdam`); NEWS10
  Mohawk Hudson Humane Society share without placename (`bare_albany`). Rematch already
  drops Malta/Brunswick MO/Troy Trojans/Rotterdam NL stale index rows (~31). Residual:
  bare Albany job spam; allowlisted non-local; WAMC / Siena intentional; Citizen Portal
  MO-path Troy content that is Cap Region text; Albany rename / Belmont press credits;
  ~31 rematch-drops until purge.
- **Work:**
  - Winter Park negative lookbehind on Park Playhouse; Center Square wire prose
    attributions; Dutch Parijs/Londen / Rotterdam-Zuid / fashion week / trouw.nl cues;
    Bethlehem MD (and Maryland) co-occurrence on Bethlehem PA gate; strong positives for
    Rotterdam Elks Lodge and Mohawk Hudson Humane Society; grow eval with 2026-10-05
    FP/TP/FN anchors (builds on #87 / B-111).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-111 — Daily feed audit: Troy ACCNYC pet, USPS Duanesburg/Slingerlands multi-state; Saratoga Springs library/rankings / Thirty Year Farm / Funny Bone / food scene / Cook Park FNs
- **Status:** done ([#87](https://github.com/chriscarrollsmith/capital-region-feed/pull/87))
- **Why:** 2026-10-04 audit of last-24h AppView feed (~90 posts since 2026-10-03T09:02Z)
  found active FPs after unmerged #86 lineage: `mmpvoirdire` ACCNYC Queens urgency card
  named pet `Troy 204602` kept as `ambiguous_with_context:troy` via NYC/Queens; national
  `every-usps-box` dumps listing `DUANESBURG NY` / `SLINGERLANDS NY` beside WI/CO/IA/LA/WV/FL

  ZIPs kept as strong Cap Region places (Burnt Hills gate was too narrow). FNs: Saratoga
  Springs Public Library / America’s best-small-cities ranking cards and Thirty Year Farm
  weanling posts (`ambiguous_no_context:saratoga[ springs]`); singular `Albany Funny Bone`
  / `Albany food scene` (`bare_albany`); Cook Park Colonie Walk for Wildwood
  (`bare_colonie`). Rematch already drops Malta/Brunswick NC/Troy Trojans/Rotterdam NL
  stale index rows (~17). Residual: bare Albany job spam; allowlisted non-local; WAMC /
  Siena intentional; The Saratoga Special@Belmont press credits; Albany rename jokes;
  eBay seller-location Schenectady lists; ~17 rematch-drops until purge.
- **Work:**
  - Troy NYC Animal Care / ACCNYC pet-name gate; expand USPS multi-state dumps from
    Burnt Hills to Duanesburg / Slingerlands; strong positives for Saratoga Springs
    Public Library / rankings / Thirty Year Farm / Troy Record / Funny Bone singular /
    Albany food scene / Stacks Espresso; Colonie Cook Park local cue; grow eval with
    2026-10-04 FP/TP/FN anchors (builds on #86 / B-110).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-110 — Daily feed audit: Brussels The EGG / egg festival, Stena Scotia+Rotterdam, Keeneland Jerkens/Personal Ensign; Junior's Colonie FN
- **Status:** done ([#86](https://github.com/chriscarrollsmith/capital-region-feed/pull/86))
- **Why:** 2026-10-03 audit of last-24h AppView feed (~115 posts since 2026-10-02T09:01Z)
  found active FPs after unmerged #85 lineage: `coordinatef` Europe xTEF card `at The
  EGG in Brussels` and VT `at the egg festival` kept as `event_local_venue:at the egg`;
  Dutch `transportonline` Stena Line Rotterdam–Harwich freight card kept as
  `multi_local_places` via ship name `Stena Scotia`; mlbmania/mlbnews24 Keeneland
  Breeders' Cup workout wires and BloodHorse Keeneland Spinster cards kept via
  strong-positive `H. Allen Jerkens` / `Personal Ensign` prior-form mentions. FN:
  bizjournals `Junior's` / BMT Hospitality opening in Colonie (`bare_colonie` without
  link-card title). Rematch already drops Dutch AD/Malta/Bethlehem NH/Saratoga CA
  stale index rows (~25). Residual: bare Albany job spam; allowlisted non-local;
  WAMC / Siena intentional; The Saratoga Special press credits at Keeneland; Albany
  rename jokes with NYC context; ~25 rematch-drops until purge.
- **Work:**
  - Expand Egg off-region cues (Brussels/Europe/egg festival) + venue lookahead;
    Scotia ship / Stena Line+Rotterdam/Harwich conflict; Keeneland stakes-away gate
    for Jerkens / Personal Ensign; Colonie local Junior's / BMT Hospitality cues;
    grow eval with 2026-10-03 FP/TP/FN anchors (builds on #85 / B-109).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-109 — Daily feed audit: Dutch Rotterdam burgemeester/NYC summit, Fredericton Capital Region, Burnt Hills USPS multi-state; Viaport / Northern Rivers / Parting Glass / Preservation Hall FNs
- **Status:** done ([#85](https://github.com/chriscarrollsmith/capital-region-feed/pull/85))
- **Why:** 2026-10-02 audit of last-24h AppView feed (~110 posts since 2026-10-01T09:02Z)
  found active FPs after unmerged #84 lineage: Dutch AD.nl mirrors (`krimpen-ad` /
  `barendrecht-ad` / `capelle-ad`) about Rotterdam mayor Carola Schouten skipping a
  US mayor summit with NYC's Mamdani for Veteranendag unlocked Town of Rotterdam via
  bare "New York" context (`ambiguous_with_context:rotterdam`); canadasmagic
  `Fredericton Capital Region` concert cards kept as `strong_positive`; national
  `every-usps-box` dumps listing `BURNT HILLS NY` beside PA/TX ZIPs kept as Burnt Hills
  strong. FNs: Assemblymember `Viaport Mall` / `Concerned for the Hungry` food-drive
  post (`ambiguous_no_context:rotterdam`); `Living Resources` / `Northern Rivers` in
  Albany (`bare_albany`); `The Parting Glass` / `Preservation Hall` in Saratoga Springs
  venue cards (`ambiguous_no_context:saratoga springs`). Residual: bare Albany job spam;
  allowlisted non-local; WAMC / Siena intentional; MiniVAN/eBay seller-location lists;
  Lucknow News Flash datelines; ~25 rematch-drops until purge.
- **Work:**
  - Expand malta_europe Dutch mayor/Veteranendag / `in de VS` cues; Fredericton capital-
    region hard-negative + Canadian geo cue; Burnt Hills multi-state USPS conflict;
    strong positives for Viaport Mall / Concerned for the Hungry / Northern Rivers /
    Living Resources+Albany / Parting Glass / Preservation Hall+Saratoga; grow eval with
    2026-10-02 FP/TP/FN anchors (builds on #84 / B-108).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-108 — Daily feed audit: Warsaw Capital Region, Brooklyn Bethlehem church, Rotterdam Glasgow bio, Lucca burnt hills, PA Harrisburg Capital District; United Tenants of Albany FN
- **Status:** done ([#84](https://github.com/chriscarrollsmith/capital-region-feed/pull/84))
- **Why:** 2026-10-01 audit of last-24h AppView feed (~139 posts since 2026-09-30T09:07Z)
  found active FPs after unmerged #83/#82 lineage (incl. 2026-09-26 branch work):
  Polandinsight `Warsaw Capital Region` / PLN GDP cards kept as `strong_positive`;
  Brooklyn `Bethlehem Lutheran Church` unlocked Town of Bethlehem via `NY` context
  (`ambiguous_with_context:bethlehem`); Glasgow/Scotland→Rotterdam artist bios with
  New York City / Cape Cod unlocked Town of Rotterdam; Lucca Italy travel poetry
  `burnt hills, sweet wine, olive cicada` matched Burnt Hills strong; Educativ
  `Capital District - PA-Harrisburg Capitol` jobs kept as Capital District strong.
  FN: Assemblymember award from `United Tenants of Albany` (`bare_albany`). Residual:
  bare Albany job spam; allowlisted non-local; WAMC / Siena intentional; NWS Albany
  CWA; national MiniVAN / eBay seller-location Saratoga Springs lists; Lucknow News
  Flash `(Albany, New York)` wire datelines; ~26 rematch-drops until purge.
- **Work:**
  - Poland/Warsaw capital-region gate; Bethlehem+Brooklyn church conflict; malta_europe
    Glasgow/Scotland/Cape Cod Rotterdam cues; burnt-hills Italy/Lucca descriptive
    gate; PA Capital District+Harrisburg job gate; strong-positive United Tenants of
    Albany; grow eval with 2026-10-01 FP/TP/FN anchors (builds on 2026-09-26 / B-107).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-107 — Daily feed audit: Rotterdam diesel/Dutch landscape, Nouveau-Brunswick, Brunswick recording, Malta UN, CTV Vancouver capital region, Lakewood Clifton Park; Firebirds / Nine Pin / Erie Canal / cidery FNs
- **Status:** done ([#84](https://github.com/chriscarrollsmith/capital-region-feed/pull/84))
- **Why:** 2026-09-26 audit of last-24h AppView feed (~123 posts since 2026-09-25T09:08Z)
  found active FPs after #83: diesel export wires comparing New York futures to
  `prices in Rotterdam` (8 mirror copies) and Dutch West 8 landscape firm cards
  (`offices in Rotterdam and New York City` / Houston Botanic Garden) kept as
  `ambiguous_with_context:rotterdam`; French `Nouveau-Brunswick` + New York
  Islanders hockey cards and jazz `Brunswick recording session` + NYC unlocked
  Town of Brunswick; country-of-Malta UN / Netanyahu walkout cards with NYC
  headquarters photo unlocked Town of Malta; CTV Vancouver municipal-election
  sign cards saying bare `capital region` kept as strong; Cleveland.com
  Lakewood OH `Clifton Park` private-beach listing kept as strong. FNs:
  `Albany Firebirds` arena football (`bare_albany`); venue-less
  `Nine Pin Cider Works` hiring (`bare_albany`); Erie Canal Albany-to-Buffalo
  accessibility ride and Gothamist farm-cidery-in-Albany Canada trade cards
  (`bare_albany`). Residual: bare Albany job spam; allowlisted non-local;
  WAMC / Siena intentional; NWS Albany CWA CT / Poughkeepsie advisories;
  ~33 rematch-drops until purge; bare Albany marches without NY cues.
- **Work:**
  - Expand malta_europe diesel/futures/Dutch-landscape/Houston/UN-Malta cues;
    Brunswick recording session + Nouveau-Brunswick gates; CTV Vancouver handle
    on Canadian capital-region conflict; Lakewood/Cleveland Clifton Park OH
    conflict; strong-positive Albany Firebirds / Nine Pin / Erie Canal+Albany /
    farm cidery+Albany; grow eval with 2026-09-26 FP/TP/FN anchors (builds on
    #83 / B-106).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-106 — Daily feed audit: BWI/Dulles/DCA capital region; Albany International Airport / MVP Arena / downtowntroyny.org FNs
- **Status:** done ([#83](https://github.com/chriscarrollsmith/capital-region-feed/pull/83))
- **Why:** 2026-09-25 audit of last-24h AppView feed (~129 posts since 2026-09-24T09:13Z)
  found active FPs after #82: Baltimore Banner SMART air-traffic cards saying the
  `capital region's three main airports — BWI, Dulles and DCA` kept as
  `strong_positive` because MD/DC geo cues lacked airport codes. FNs from
  synthetic probes (AppView `searchPosts` still 403): bare
  `Albany International Airport` was `bare_albany`; venue-only `MVP Arena`
  without event cues was `no_match`; Downtown Troy BID `downtowntroyny.org`
  Chowderfest cards without "Troy" were `no_match`. Residual: bare Albany job
  spam; allowlisted non-local; WAMC / Siena intentional; NWS Albany CWA CT
  advisories; ~29 rematch-drops until purge (Malta EU / Brunswick NC / Troy OH).
- **Work:**
  - Add BWI / Dulles / DCA / Reagan National to MD/DC capital-region geo cues;
    strong-positive `albany international airport`, `mvp arena`,
    `downtowntroyny.org`; grow eval with 2026-09-25 FP/TP/FN anchors (builds on
    #82 / B-105).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-105 — Daily feed audit: French colonie tech, Aurora/Montgomery IL River Street, ancient Troy, DrupalCon Rotterdam, idiomatic five rivers; Freeman’s Farm / albany.edu FNs
- **Status:** done ([#82](https://github.com/chriscarrollsmith/capital-region-feed/pull/82))
- **Why:** 2026-09-23 audit of last-24h AppView feed (~168 posts since 2026-09-22T09:02Z)
  found active FPs after #81: French `sa colonie tech` / `néocolons` Praxis Uruguay
  cards unlocked Town of Colonie via `New York-based` (`colonie_with_context`);
  Kane County IL Aurora food-truck and Montgomery IL cemetery cards hit classifier
  `River Street` local_micro; Anatolian `ancient city of Troy` / Turkey archaeology
  matched municipal `city of Troy` strong; DrupalCon Rotterdam + NYC photo credit
  unlocked Town of Rotterdam; idiomatic `pee five rivers` matched Five Rivers
  Environmental Education Center strong. FNs: curly-apostrophe `Freeman’s Farm`
  (`bare_albany`); `albany.edu` campus URL without placename (`bare_albany`).
  AppView `searchPosts` still mostly 403. Residual: bare Albany job spam;
  allowlisted non-local; WAMC / Siena intentional; ~33 rematch-drops until purge;
  bare Rotterdam cafe / Rensselaer-woman wires remain fail-closed without NY cues.
- **Work:**
  - Expand French colonie hard negatives; Aurora/Montgomery IL River Street classifier
    gate; ancient/Turkey Troy conflict + `(?<!ancient )city of troy`; DrupalCon
    Rotterdam in malta_europe; narrow five rivers to environmental/Delmar cues;
    curly apostrophe on Freeman’s Farm; `albany.edu` strong; grow eval with
    2026-09-23 FP/TP/FN anchors (builds on #81 / B-104).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-104 — Daily feed audit: Sooke capital region, Times Union Busting, Brunswick boats, Malta Independence, Birmingham River Street; Schuylerville / Central Warehouse FNs
- **Status:** done ([#81](https://github.com/chriscarrollsmith/capital-region-feed/pull/81))
- **Why:** 2026-09-22 audit of last-24h AppView feed (~134 posts since 2026-09-21T09:13Z)
  found active FPs after #80: Victoria BC / Sooke wildfire alt cards saying
  `capital region` (firesmoke.ca / South Island) kept as strong; YouTube
  `current times` + `Union Busting` alt glued into `times union` strong; Irish
  Times `New York-listed boat manufacturer Brunswick` unlocked Town of Brunswick
  via NY context; country-of-Malta `Malta Independence Day` + `New York City`
  appreciation lists; Birmingham UK `River Street` / Secret Space / B5 5SA hit
  classifier local_micro. FNs from rematch drops / bare Albany: Saratoga Town Hall
  in Schuylerville (`ambiguous_no_context:saratoga`); Albany's Central Warehouse
  demolition (`bare_albany`). AppView `searchPosts` still 403. Residual: bare
  Albany job spam; allowlisted non-local; WAMC national wires / Siena College poll
  wires (intentional strong); ~24 rematch-drops until purge.
- **Work:**
  - Expand Canadian capital-region cues (Sooke / South Island / firesmoke.ca);
    `times union(?! busting)`; Brunswick Corporation boat/NYSE conflict; Malta
    Independence / Valletta in malta_europe; Birmingham River Street classifier
    gate; Schuylerville / Saratoga Town Hall / Albany Central Warehouse strong;
    grow eval with 2026-09-22 FP/TP/FN anchors (builds on #80 / B-103).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-103 — Daily feed audit: Bethlehem carol/Palestine, Newtonville Village Day, CDTA Algeria, blue collar city, #DenHaag; Albany Democrats / War Room FNs
- **Status:** done ([#80](https://github.com/chriscarrollsmith/capital-region-feed/pull/80))
- **Why:** 2026-09-21 audit of last-24h AppView feed (~142 posts since 2026-09-20T09:04Z)
  found active FPs after #79: Christmas carol `O Little Town Of Bethlehem` /
  `Oh little town of Bethlehem` matched `town of bethlehem` strong; West Bank
  Bethlehem za'atar copy unlocked via `#nyc`; Newton MA Village Day / Setti Warren /
  Marc Laredo matched bare `newtonville` strong; Algerian `CDTA` chip-fab copy matched
  Cap Region transit strong; generic `blue collar city` substring hit Troy's
  `collar city` nickname; Dutch `#Rotterdam #DenHaag #Curaçao #NewYork` kept because
  hashtag forms lack the space in `den haag`. FNs from rematch drops: Hochul +
  `Albany Democrats` and War Room Tavern lobbyist-bar wire were `bare_albany`.
  AppView `searchPosts` still 403. Residual: bare Albany job spam; allowlisted
  non-local; WAMC national wires / Siena College poll wires (intentional strong);
  ~33 rematch-drops until purge (Malta EU / Rotterdam NL / Troy Trojans / OH Albany).
- **Work:**
  - Exclude `little town of` before Bethlehem strong; holy-land / carol conflict;
    expand Newtonville MA cues; CDTA↔Algeria conflict; `(?<!blue )collar city`;
    `#denhaag` / Curaçao in malta_europe; Albany Democrats / Hochul / War Room Tavern
    strong; grow eval with 2026-09-21 FP/TP/FN anchors (builds on #79 / B-102).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-102 — Daily feed audit: Gio Ponti designer FP; Saratoga NHP / Funny Bones Albany FNs
- **Status:** done ([#79](https://github.com/chriscarrollsmith/capital-region-feed/pull/79))
- **Why:** 2026-09-20 audit of last-24h AppView feed (~99 posts since 2026-09-19T09:02Z)
  found an active FP after #78: Les Echos French design copy naming Italian architect
  `Gio Ponti` matched bare `gio ponti(?:\s+stakes)?` strong meant for the Saratoga
  Gio Ponti Stakes. FNs from rematch / local venue text: `Saratoga National Historical
  Park` / Bemus Heights / Freeman's Farm battlefield tourism (Burgoyne/1777 windows too
  narrow when landmarks carry locality); Funny Bones comedy club in Albany without
  `, NY`. AppView `searchPosts` still 403. Residual: bare Albany job spam; allowlisted
  non-local; Siena sports / Battle of Saratoga history wires (intentional strong);
  ~40 rematch-drops until purge (Malta EU / Rotterdam NL / Troy Trojans / OH Albany).
- **Work:**
  - Gate Gio Ponti to stakes/racing cues; strong positives for Saratoga National
    Historical Park, Bemus/Bemis Heights, Freeman's Farm; Funny Bones↔Albany/Latham/
    Colonie; grow eval with 2026-09-20 FP/TP/FN anchors (builds on #78 / B-101).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-101 — Daily feed audit: Brechin River Street, #thespa Gunma, Ichabod literary, GF wordcloud, Troy Kingston; Frear Park / downtown Troy / Crossings Colonie FNs
- **Status:** done ([#78](https://github.com/chriscarrollsmith/capital-region-feed/pull/78))
- **Why:** 2026-09-19 audit of last-24h AppView feed (~155 posts since 2026-09-18T09:15Z)
  found active FPs after #77: Brechin/Angus Scotland `River Street` unlocked
  `classifier:local_micro`; Japanese J.League `#thespa` (Thespa Gunma) hit bare
  `#thespa` strong; They Might Be Giants / Sleepy Hollow merch bare `Ichabod Crane`;
  trending-word clouds pairing `globalfoundries` + `malta` without campus/NY;
  Amsterdam News `Troy Kingston` person name via `ambiguous_with_context:troy`.
  FNs from allowlist-author / rematch text without allowlist: Frear Park / Oakwood
  Avenue Troy; downtown Troy foreclosure; Crossings of Colonie Harvest Fest; Troy
  city officials crash wire. AppView `searchPosts` still 403. Residual: bare Albany
  job spam; allowlisted non-local; Siena College national-poll wires; ~26 rematch-drops
  until purge (Rotterdam NL / Malta EU / Troy Trojans).
- **Work:**
  - Expand River Street Scotland (Brechin/Angus/Storm Babet) gate; require Saratoga
    near `#thespa`; gate Ichabod Crane to school/Valatie; tighten GlobalFoundries+Malta
    to campus/in-Malta/NY; Troy Kingston person-name; Frear Park / downtown Troy /
    Crossings of Colonie / Troy city officials strong; grow eval with 2026-09-19
    FP/TP/FN anchors (builds on #77 / B-100).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-100 — Daily feed audit: Fife Crossgates, Brantford Grand River Street, Brooklyn Albany Avenue; Curtain Call / Colonie / Bethlehem Town Board FNs
- **Status:** done ([#77](https://github.com/chriscarrollsmith/capital-region-feed/pull/77))
- **Why:** 2026-09-18 audit of last-24h AppView feed (~105 posts since 2026-09-17T09:13Z)
  found active FPs after #76: Scotland `Crossgates, Fife` / Police Scotland unlocked
  `classifier:local_micro` via bare Crossgates; Brantford Ontario `Grand River Street`
  unlocked `river street` micro; NYC Post Crown Heights `Albany Avenue` kept via
  `albany_with_ny_context`. FNs from allowlist-author text without allowlist: Curtain
  Call Theatre (Latham) without Capital District cue; Towers of Colonie / South Colonie
  CSD as `bare_colonie`; Town Board land-use copy `in Bethlehem` wrongly hit
  `bethlehem_person_name` (lookbehind applied before the preposition token). AppView
  `searchPosts` still often 403. Residual: bare Albany job spam; allowlisted non-local;
  WAMC attribution of Massachusetts-primary wires; ~16 rematch-drops until purge
  (Malta / Rotterdam NL / Troy Trojans).
- **Work:**
  - Expand Crossgates Fife/Scotland gate; Grand River Street lookbehind + Brantford
    conflict; Albany Avenue hard-negative; Curtain Call Theatre strong/venue; Towers of /
    South/North Colonie local cues; fix Bethlehem person-name preposition gate + star of
    Bethlehem floral hard-negative; Town Board↔Bethlehem strong; grow eval with
    2026-09-18 FP/TP/FN anchors (builds on #76 / B-099).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-099 — Daily feed audit: Loudonville Mid-Ohio, Ireland MetroLink capital region, Galway Girl, Troy person names, Stillwater NJ, Times Union Getty; corporation counsel / #NewYork FNs
- **Status:** done ([#76](https://github.com/chriscarrollsmith/capital-region-feed/pull/76))
- **Why:** 2026-09-17 audit of last-24h AppView feed (~156 posts since 2026-09-16T09:20Z)
  found active FPs after #75 (still open): Mid-Ohio Loudonville flood/severe wires with
  Ashland/Holmes/Knox/Richland counties but without `, OH` / NWS Cleveland proximity;
  Dublin MetroLink / Irish Government `capital region`; playlist `Galway Girl` unlocked by
  `Leaving New York`; attorney `Troy Nader` and Heisman `Troy Davis` unlocked by NYC;
  Stillwater Township NJ via CBS News New York; UnHerd `(…/Times Union/Getty)` photo credit.
  FNs: Albany corporation counsel / Common Council; `#NewYork`'s Saratoga Sand Plains.
  ~31 stale AppView rematch-drops (Malta / Rotterdam / Cardiff / Troy Meink). AppView
  `searchPosts` still often 403. Residual: bare Albany job spam; allowlisted non-local;
  marketplace Cap Region ship-from towns; national MiniVAN lists mentioning Saratoga Springs.
- **Work:**
  - Expand Loudonville OH Mid-Ohio county/Mansfield window; Ireland capital-region conflict;
    Galway Girl / Ed Sheeran cues; Troy Nader/Davis person-name gates; Stillwater Township NJ;
    Times Union photo-credit scrub; `#newyork` NY-context; Albany corporation counsel strong;
    grow eval with 2026-09-17 FP/TP/FN anchors (builds on #75 / B-098).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-098 — Daily feed audit: Indivisible BR / Allison Hill capital region, Cape Town Soetriver, Greater Albany OR; Palace / Ichabod / Howes Cave / #518 FNs
- **Status:** done ([#75](https://github.com/chriscarrollsmith/capital-region-feed/pull/75))
- **Why:** 2026-09-16 audit of last-24h AppView feed (~158 posts since 2026-09-15T09:03Z)
  found active FPs after #74 (still open): Indivisible Baton Rouge GOTV `Capital Region`
  (handle/URL without parish names); Harrisburg `United Way of the Capital Region` +
  Allison Hill / Wildheart Ministries; Cape Town municipal `Soetriver Street` unlocked
  `classifier:local_micro` via substring `river street`; Greater Albany OR public-school
  pension-bond cards via strong `greater albany` + `#OR`. FNs from allowlist-author
  text without allowlist: Albany's Palace Theatre; Ichabod Crane / Valatie; Howes Cave /
  Iroquois Museum; `#518outdoors` / `#518hoops`; Section 2 + Bethlehem; Shenendehowa.
  ~47 stale AppView rematch-drops (Troy Meink / Malta / Rotterdam / Brunswick). AppView
  `searchPosts` still often 403. Waterford NY / Crossgates Mall remain TP. Residual: bare
  Albany job spam; allowlisted non-local; marketplace Cap Region ship-from towns.
- **Work:**
  - Expand LA capital-region handle/URL cues (batonrouge / indivisiblebr); PA Allison Hill
    / Wildheart Ministries window; `\briver street` word-boundary in classifier; Greater
    Albany OR hard-negative; strong positives for Palace possessive, Ichabod/Valatie,
    Howes Cave / Iroquois Museum, `#518outdoors|hoops|hockey|bowling`, Section 2+Bethlehem,
    Shenendehowa; grow eval with 2026-09-16 FP/TP/FN anchors (builds on #74 / B-097).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-097 — Daily feed audit: Center Square Source byline, email proctors, Bristol Clifton Park; Bethlehem / Universal Preservation Hall / Houston Field House FNs
- **Status:** done ([#74](https://github.com/chriscarrollsmith/capital-region-feed/pull/74))
- **Why:** 2026-09-15 audit of last-24h AppView feed (~161 posts since 2026-09-14T09:02Z)
  found active FPs after #73 (still open): NewsBreak `Source: The Center Square` + August
  month cue unlocked `classifier:local_micro` (paren byline scrub left the Source: form);
  academic `Email proctors` / `Proctor exam` + `3:30 pm` unlocked `event_local_venue:proctors`;
  Bristol UK bus bot `Clifton Park` + Citylines/inbound unlocked bare `clifton park` strong.
  FNs: Town of Bethlehem / Bethlehem Public Library; Universal Preservation Hall (Saratoga
  Springs Wish Benefit card rematch-dropped); Houston Field House; Albany Institute;
  America250+Stillwater; Washington Park farmers market. ~39 stale AppView rematch-drops
  (Malta/Rotterdam/Troy/Brunswick). AppView `searchPosts` still often 403. Waterford NY
  viral video remains TP. Residual: bare Albany job spam; allowlisted non-local;
  marketplace Cap Region ship-from towns.
- **Work:**
  - Expand Center Square wire scrub for `Source:` / NewsBreak bylines; academic Proctors
    conflict for exam-proctor copy; expand Clifton Park UK with Bristol/Citylines/inbound
    + bristol handles; strong positives for Town of Bethlehem / Universal Preservation Hall /
    Houston Field House / Albany Institute / America250+Stillwater / Washington Park farmers
    market; grow eval with 2026-09-15 FP/TP/FN anchors (builds on #73 / B-096).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-096 — Daily feed audit: MS Crossgates Blvd traffic cam, Rotterdam NL oil Börsen; Town of Malta / CDTA / Howe Caverns / local venue FNs
- **Status:** done ([#73](https://github.com/chriscarrollsmith/capital-region-feed/pull/73))
- **Why:** 2026-09-14 audit of last-24h AppView feed (~141 posts since 2026-09-13T09:03Z)
  found active FPs after #72 (still open): Mississippi `Crossgates Blvd` / US 80 traffic
  cam (Jackson coords, CT clock) unlocked `classifier:local_micro` via time-of-day event
  cue; German oil-market wire `Rotterdam in den Niederlanden` + New York / Frankfurt
  Börsen unlocked `ambiguous_with_context:rotterdam`. FNs from synthetic Cap Region
  probes: Town of Malta / GlobalFoundries Malta; CDTA; Howe/Secret Caverns; USS Slater;
  LarkFest / Pearlpalooza; Five Rivers; Indian Ladder / Thacher Park; Collar City;
  Canfield Casino; Vischer Ferry; Hart Cluett / Burden Iron Works; Bombers Burrito;
  WAMC; Siena Saints. ~21 stale AppView rematch-drops (Malta/Troy/Brunswick/Saratoga).
  AppView `searchPosts` still often 403. Waterford NY viral video remains TP. Residual:
  bare Albany job spam; allowlisted non-local; marketplace Cap Region ship-from towns.
- **Work:**
  - Expand Crossgates other-region gate (Blvd / US 80 / Mississippi / CT traffic-cam);
    expand malta-europe with Niederlanden / Börsen / Frankfurt am Main / oil-price cues;
    strong positives for Town of Malta / GlobalFoundries+Malta and distinctive Cap Region
    transit/venues/festivals; grow eval with 2026-09-14 FP/TP/FN anchors (builds on #72 /
    B-095).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-095 — Daily feed audit: Venezuela capital region, Troy Conner/Spartanburg, Bethlehem PA Lehigh Valley; Brook Tavern / Stillwater-Burgoyne / Section 2 / Pine Bush Observatory / Halfmoon FNs
- **Status:** done ([#72](https://github.com/chriscarrollsmith/capital-region-feed/pull/72))
- **Why:** 2026-09-12 audit of last-24h AppView feed (~146 posts since 2026-09-11T09:14Z)
  found active FPs after #71 (still open): CounterPunch `Venezuela’s capital region` /
  La Guaira matched bare `capital region` strong; WSPA `Troy Conner` + bare `Upstate`
  Spartanburg SC tattoo-shop card unlocked `ambiguous_with_context:troy`; Morning Call
  `Bethlehem Area` / Liberty & Freedom HS and `#LehighValley` `#Bethlehem` cards unlocked
  via incidental New York firefighters / 9/11 NYC context. FNs: `Brook Tavern` Saratoga
  dining; Stillwater+Burgoyne/1777 without `#Saratoga250`; Section 2 football Shaker/Colonie
  without Saratoga Springs; Pine Bush Observatory; Town of Halfmoon civic. ~30 stale
  AppView rematch-drops (Malta/Troy/Brunswick/Saratoga CA). AppView `searchPosts` still
  often 403. Waterford NY Hudson vessel traffic remains TP. Residual: bare Albany job
  spam; allowlisted non-local; marketplace Cap Region ship-from towns.
- **Work:**
  - Venezuela capital region conflict (Caracas / La Guaira / CounterPunch); Troy Conner
    person-name + Spartanburg/WSPA Troy SC cues; expand Bethlehem PA with Bethlehem Area /
    Lehigh Valley / Allentown / Easton / Pa07 / mcall / Liberty & Freedom; strong positives
    for Brook Tavern, Stillwater+Burgoyne/1777, Section 2+Shaker/Colonie/Niskayuna/CBA, Pine
    Bush Observatory, Town of Halfmoon; grow eval with 2026-09-12 FP/TP/FN anchors
    (builds on #71 / B-094).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-094 — Daily feed audit: MD Route 787 / Takoma Park; Albany sheriff/library/semiconductor; Saratoga dining FNs
- **Status:** done ([#71](https://github.com/chriscarrollsmith/capital-region-feed/pull/71))
- **Why:** 2026-09-11 audit of last-24h AppView feed (~161 posts since 2026-09-10T09:02Z)
  found an active FP after #70 (still open): Maryland `Route 787` / Takoma Park Flower Ave
  / Montgomery County Ride On matched Cap Region `route 787` strong. Loudonville OH civic
  crime with `#NortheastOhio` still matched bare `loudonville` strong (`#ohio` gate missed
  compound hashtags). FNs: `Albany sheriff` wire and `Albany public library` event dropped
  as bare Albany; Cap Region semiconductor / Albany landlord auction wire dropped; Saratoga
  Springs dining (`Noah's Italian` / `Bear's Cup Bakehouse`) dropped as bare Saratoga.
  ~23 stale AppView rematch-drops (Malta/Troy/Brunswick). AppView `searchPosts` still often
  403. Waterford NY viral video cluster remains TP. Residual: bare Albany job spam;
  allowlisted non-local; marketplace listings with Cap Region ship-from towns.
- **Work:**
  - Route 787 Maryland conflict (Takoma Park / MoCo / Flower Ave / Ride On); expand
    Loudonville OH `#\w*ohio` hashtags; strong positives for Albany sheriff, Albany public
    library, Albany+semiconductor, Noah's Italian / Bear's Cup Bakehouse; grow eval with
    2026-09-11 FP/TP/FN anchors (builds on #70 / B-093).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-093 — Daily feed audit: Monica Latham, Loudonville OH/Ashland, Rotterdam filmmaker; #capitaldistrict / festivals FNs
- **Status:** done ([#70](https://github.com/chriscarrollsmith/capital-region-feed/pull/70))
- **Why:** 2026-09-10 audit of last-24h AppView feed (~173 posts since 2026-09-09T09:03Z)
  found active FPs after #69 (still open): academic `Monica Latham` + `New York: Routledge`
  unlocked `ambiguous_with_context:latham`; NWS Cleveland `Loudonville` / Ashland matched
  bare `loudonville` strong (OH gate required `, OH` / Ohio hashtags); Georgian filmmaker
  `discovered in Rotterdam` + Tribeca/Venice unlocked via incidental New York education.
  FNs: `#capitaldistrict` hashtag (no space); Autumn Glow Festival / Saratoga Pumpkinfest;
  New Scotland Ave / Recovery Sports Grill; Albany Ale & Oyster; Thruway + Rotterdam;
  Scotia-Glenville; Whitney Day at Saratoga; CBA / Saratoga Springs Section 2; Albany /
  Delmar care-facility names. ~36 stale AppView rematch-drops (Malta/Troy/Brunswick bare).
  AppView `searchPosts` still often 403. Waterford NY viral video cluster remains TP.
  Residual: bare Albany job spam; allowlisted non-local; national USPS bot with Wynantskill.
- **Work:**
  - Latham person-name conflict (Routledge/ISBN/academic bylines); expand Loudonville OH
    with NWS Cleveland / Ashland; expand malta-europe with filmmaker / discovered in
    Rotterdam / Venice-Tribeca cues; strong positives for `#capitaldistrict`, festivals,
    New Scotland Ave, Albany Ale & Oyster, Thruway+Rotterdam, Scotia-Glenville, Whitney
    Day, CBA/Section 2, Albany/Delmar care facilities.
  - Grow eval with 2026-09-10 FP/TP/FN anchors (builds on #69 / B-092).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-092 — Daily feed audit: Metro Manila / CRTPA capital region, Clark Hall→Lark Hall, Travers brothers, Stillwater OK, Erasmusbrug Rotterdam; Tipsy Taco Latham FN
- **Status:** done ([#69](https://github.com/chriscarrollsmith/capital-region-feed/pull/69))
- **Why:** 2026-09-09 audit of last-24h AppView feed (~154 posts since 2026-09-08T09:03Z)
  found active FPs after #68 (still open): Straits Times `capital region of Metro Manila`
  matched bare `capital region` strong; Tallahassee `Capital Region Transportation
  Planning Agency` / CRTPA / Orchard Pond / SunTrail matched the same; Fugazi
  `Peter Clark Hall` (Guelph) matched `lark hall` without a leading word boundary;
  Assassin's Creed `the Travers brothers` matched `\bthe travers\b`; ACARS
  `Stillwater, OK` unlocked via incidental `NYC` crew context; Dutch Brabant
  Erasmusbrug/Dommel/Den Bosch Rotterdam wires unlocked via Brooklyn Bridge `New York`.
  FN: bizjournals Tipsy Taco Cantina in Latham without NY token. ~29 stale AppView
  rematch-drops (Malta/Troy/Brunswick bare). AppView `searchPosts` still often 403.
  Waterford NY viral video cluster remains TP.
- **Work:**
  - Philippines / Metro Manila capital-region conflict + of-list phrases; CRTPA /
    Tallahassee capital-region hard-neg + conflict; `\blark hall\b` boundary;
    Travers brothers negative lookahead; Stillwater OK conflict; expand malta-europe
    Erasmusbrug / Den Bosch / Dommel / Brabant cues; Tipsy Taco strong positive.
  - Grow eval with 2026-09-09 FP/TP/FN anchors (builds on #68 / B-091).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-091 — Daily feed audit: Castor Troy/Bethlehem wrestling, Clifton Park MD, Newtonville NJ, Orlando Pine Hills; downtown Albany / Troy Iron / America250 FNs
- **Status:** done ([#68](https://github.com/chriscarrollsmith/capital-region-feed/pull/68))
- **Why:** 2026-09-08 audit of last-24h AppView feed (~169 posts since 2026-09-07T09:03Z)
  found active FPs after #67 (still open): NXT release list `Castor Troy` +
  `Bethlehem Jesusface` unlocked `multi_local_places`; Baltimore/Catonsville
  `Clifton Park` WMAR 9/11 tribute matched bare `clifton park` strong; Newtonville
  NJ MLK Center heritage card matched bare `newtonville` strong; Orlando/Orange
  County `#weshwx` flood with `Pine Hills` unlocked `classifier:local_micro`.
  FNs: bizjournals `downtown Albany` conversions (bare Albany); Troy Iron and Nail
  Factory tourism; historian `Saratoga` + `America250` without county/NY. Named
  Funny Cide / Gio Ponti stakes recall anchors. ~49 stale AppView rematch-drops
  (Malta/Rotterdam/Troy bare). AppView `searchPosts` still often 403. Waterford NY
  viral video cluster remains TP.
- **Work:**
  - Gate `Castor Troy` as troy person-name; Clifton Park MD (Catonsville/WMAR)
    conflict; expand Newtonville other-region with NJ; scrub Orlando Pine Hills
    from classifier micros; strong positives for downtown Albany, Troy Iron and
    Nail Factory, America250↔Saratoga, Funny Cide / Gio Ponti stakes.
  - Grow eval with 2026-09-08 FP/TP/FN anchors (builds on #67 / B-090).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-090 — Daily feed audit: Cardiff/Wales capital region, FAI Cup Waterford/Galway, siege of Troy; Hopeful/worktab Saratoga FNs
- **Status:** done ([#67](https://github.com/chriscarrollsmith/capital-region-feed/pull/67))
- **Why:** 2026-09-07 audit of last-24h AppView feed (~149 posts since 2026-09-06T09:00Z)
  found active FPs after #66 (still open): Nation.Cymru `Cardiff Capital Region` /
  south-east Wales National Wealth Fund cards matched bare `capital region` strong;
  Irish `Waterford/Galway` + `FAI Cup` unlocked `multi_local_places` (LOI United cues
  missed FAI Cup); Venice Film Festival `siege of Troy` + `King of New York` unlocked
  `ambiguous_with_context:troy`. FNs: Horse Racing Nation `Saratoga: … Grade 1 Hopeful
  Stakes` (colon form without `at Saratoga`); BloodHorse `worktab at Saratoga` /
  breezing. ~52 stale AppView rows already rematch-drop (Malta/Brunswick/Troy bare).
  AppView `searchPosts` still often 403. Waterford NY viral video cluster remains TP.
- **Work:**
  - UK/Wales capital-region conflict + Cardiff/Welsh hard-neg phrases + `nation.cymru`
    handle gate; expand Galway Ireland with FAI Cup / Waterford FC / slash finals;
    expand Troy film/myth cues (`siege of Troy`, Greeks/Homer/Iliad, Venice Film);
    strong positives for Hopeful Stakes ↔ Saratoga, Grade N ↔ Saratoga (no `at`), and
    worktab/breezing at Saratoga.
  - Grow eval with 2026-09-07 FP/TP/FN anchors (builds on #66 / B-089).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-089 — Daily feed audit: Dutch Rotterdam/Bethlehem person, Galway+Dublin walks, Schenectady Ave; Opera Saratoga / Massry / Harriman FNs
- **Status:** done ([#66](https://github.com/chriscarrollsmith/capital-region-feed/pull/66))
- **Why:** 2026-09-06 audit of last-24h AppView feed (~198 posts since 2026-09-05T09:03Z)
  found active FPs after #65 (still open): Dutch AD.nl poison wires kept via
  `multi_local_places` when Rotterdam + Den Haag co-occurred with surname
  `Corine Bethlehem`; multi-city walking lists kept Ireland `Galway` via incidental
  `NYC` + `Dublin`; bare `Schenectady Ave.` kept as `entity_local:schenectady_ny`
  (Brooklyn avenue). FNs: Opera Saratoga / `#TheSpa` summer meet / With Anticipation
  stakes; Massry Center, Harriman Campus, Quackenbush Square, Peebles Island,
  Corning Preserve, NYS Museum. Nested `saratoga` ⊂ `saratoga springs` also picked
  bare `saratoga` alphabetically. ~54 stale AppView rows already rematch-drop
  (Malta/Rotterdam/Troy bare). AppView `searchPosts` still often 403. Waterford NY
  viral video cluster was true-positive.
- **Work:**
  - Expand malta-europe Den Haag / Nederland / AD.nl cues; Bethlehem person-name
    conflict; Galway+Dublin / multi-city tourism conflict; Schenectady Ave hard-neg
    + strong-token exclusion; prefer longer nested ambiguous tokens; strong positives
    for Opera Saratoga / TheSpa / With Anticipation / Massry / Harriman / Quackenbush /
    Peebles / Corning Preserve / NYS Museum.
  - Grow eval with 2026-09-06 FP/TP/FN anchors (builds on #65 / B-088).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-088 — Daily feed audit: Brussels/Delhi capital region, PA River Street cams, Schenectady hashtag spam, Albany bandscan; EMPAC / Pine Bush / Proctors sold-out FNs
- **Status:** done ([#65](https://github.com/chriscarrollsmith/capital-region-feed/pull/65))
- **Why:** 2026-09-05 audit of last-24h AppView feed (~198 posts since 2026-09-04T09:00Z)
  found active FPs: Brussels Times "municipality in the Capital Region" / RNP-07L (Belgian
  Capital Region) matched bare `capital region` strong; Delhi IMD flood cards used
  "capital region" in the AppView description; PA traffic cams (`I-81` / `PA 307 RIVER
  STREET`) unlocked `classifier:local_micro` via Troy's River Street micro; multi-state
  hashtag stuffing kept via `entity_local:schenectady_ny`; FM `#fmdx` bandscan city lists
  unlocked bare Albany via the `NYC` token in "No NYC". FNs: EMPAC / Albany Pine Bush
  Preserve without city qualifiers; Proctors "sold out" nights lacked an event cue.
  ~41 stale AppView rows already rematch-drop (Malta/Brunswick/Troy bare). AppView
  `searchPosts` still often 403.
- **Work:**
  - Belgium / India capital-region co-occurrence conflicts; PA River Street traffic-cam
    classifier gate; Schenectady multi-state hashtag spam conflict; Albany FM bandscan
    conflict before `albany_with_ny_context`.
  - Strong positives for EMPAC / Albany Pine Bush Preserve; `sold out` event cue for
    Proctors venue matching.
  - Grow eval with 2026-09-05 FP/TP/FN anchors (builds on #64 / B-087).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-087 — Daily feed audit: Albany wire Albuquerque, Ithaca/Tompkins Albany contrast; Glens Falls / Empire Underground FNs
- **Status:** done ([#64](https://github.com/chriscarrollsmith/capital-region-feed/pull/64))
- **Why:** 2026-09-04 audit of last-24h AppView feed (~204 posts since 2026-09-03T09:02Z)
  found active FPs: GlobeNewswire `ALBANY, N.Y.` dateline for a Curia Albuquerque /
  New Mexico facility ribbon-cutting matched `albany, n.y.` strong; Ithaca/Tompkins
  poet-laureate copy unlocked `albany_with_ny_context` via "New York" while Albany was
  only a bureaucracy contrast. FNs: `GLENS FALLS NY` climate bots and Glens Falls sports
  (no strong token); Empire Underground show/tour copy without a city qualifier. ~49
  stale AppView rows already rematch-drop (Malta/Brunswick/Bethlehem PA weather plus
  Seattle Times Union / MD-DC capital region banners gated earlier). AppView `searchPosts`
  still often 403.
- **Work:**
  - `_albany_wire_remote_conflict` after strong / Albany-with-context; Ithaca/Tompkins
    Albany contrast conflict; `\bglens\s+falls\b` and `empire underground` strong (+ venue).
  - Grow eval with 2026-09-04 FP/TP/FN anchors (builds on #63 / B-086).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-086 — Daily feed audit: New York Times Union, Ithaca Troy Road, NWS near Troy, Troy Achilles film; Yaddo / Rotterdam CC FNs
- **Status:** done ([#63](https://github.com/chriscarrollsmith/capital-region-feed/pull/63))
- **Why:** 2026-09-03 audit of last-24h AppView feed (~203 posts since 2026-09-02T09:01Z)
  found active FPs after #62 (still open): Front Office Sports / Kalshi cards titled
  `New York Times Union Demands…` matched `times union` strong (York lookbehind gap after
  Seattle gate); Ithaca/Tompkins `Troy Road` solar wires unlocked by `#NY`; NWS Binghamton
  `over Springfield, or near Troy` bypassed the `over Troy` Bradford PA gate; YouTube
  `Troy Achilles Speech` / Brad Pitt `Troy (2004)` unlocked by NY politician names. FNs:
  `Yaddo` mansion with bare Saratoga; `@rotterdamcc.bsky.social` concert copy saying only
  "Don't forget, Rotterdam!" (community-center strong requires the full phrase). ~49 stale
  AppView rows already rematch-drop (Malta/Waterford/Troy MI weather). AppView `searchPosts`
  still often 403. Folded onto #62 branch.
- **Work:**
  - `(?<!york\s)` Times Union lookbehind + `new york times(?: union)?` hard-neg;
    Ithaca/Tompkins Troy Road conflict; expand Troy PA `near Troy` / NWS Binghamton cues;
    Troy Achilles / Myrmidons / Brad Pitt / `(2004)` person-film conflict; `\byaddo\b`
    strong; allowlist Rotterdam Community Center handle+DID.
  - Grow eval with 2026-09-03 FP/TP/FN anchors (builds on #62 / B-085).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-085 — Daily feed audit: Seattle Times union, Helderberg #southafrica, Schaghticoke Rd CT, Watervliet MI HS, Troy PA, Rotterdam world cities, Troy Johnson; Riverfront Jazz / Powers Park / Saratoga Derby FNs
- **Status:** done ([#62](https://github.com/chriscarrollsmith/capital-region-feed/pull/62))
- **Why:** 2026-09-02 audit of last-24h AppView feed (~228 posts since 2026-09-01T09:03Z)
  found active FPs after #61 (still open): `Seattle Times union` / `Seattle Times Union`
  matched `times union` strong; Cape/SA `Helderberg` + `#southafrica` (no space) bypassed
  `south africa` hard-neg; Kent CT `Schaghticoke Rd.` matched bare `schaghticoke` strong;
  Bridgman/Buchanan/Red Arrow HS ratings kept `entity_local:watervliet_ny` without MI tokens;
  NWS Binghamton `Bradford County` / `over Troy` unlocked by Binghamton NY; Archinect
  world-city architecture list unlocked NL Rotterdam via NYC; AALBC `Founder, Troy Johnson`
  unlocked by New York City. FNs: Albany Riverfront Jazz / Jennings Landing; Troy Powers
  Park; Saratoga Derby / Saratoga barn; Liberty Park Albany; Burdett Birth Center; Rotterdam
  Community Center. ~53 stale AppView rows already rematch-drop (Malta/Brunswick/Stillwater).
  AppView `searchPosts` still often 403. Folded onto #61 branch.
- **Work:**
  - Seattle Times lookbehind + hard-neg; Helderberg `#southafrica`/`Sweet Paws` gates;
    Schaghticoke CT conflict; Watervliet MI HS cues; Troy PA Bradford conflict; Rotterdam
    world-city/`archinect` malta-europe cues; Troy Johnson / founder person conflict;
    strong positives for Riverfront Jazz, Powers Park, Saratoga Derby/barn, Liberty Park,
    Burdett, Rotterdam Community Center.
  - Grow eval with 2026-09-02 FP/TP/FN anchors (builds on #61 / B-084).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-084 — Daily feed audit: Latham & Watkins office, Oregon Mid-Willamette South/West Albany; LASNNY / Amtrak ALB window / Saratoga Special / 1777 FNs
- **Status:** done ([#61](https://github.com/chriscarrollsmith/capital-region-feed/pull/61))
- **Why:** 2026-09-01 audit of last-24h AppView feed (~180 posts since 2026-08-31T09:01Z)
  found active FPs after #60: law-firm `Latham & Watkins' Hong Kong Office` matched the
  reverse `latham…office|hq` HQ strong; OregonLive Mid-Willamette / South Albany & West
  Albany HS football cards matched `south albany` strong. FNs: `LASNNY` foreclosure
  attorney (bare Albany); Amtrak Empire Service status where `Albany (ALB)` sits >160 chars
  below the `AMTRAK` header (and `NYP->ALB` arrows); DRF `Grade 2 Saratoga Special` without
  leading `the`; America 250 `1777` / Saratoga turning-point posts. ~22 stale AppView rows
  already rematch-drop (Malta / Saratoga CA / Waterford IE). AppView `searchPosts` still 403.
- **Work:**
  - Hard-neg + blocks-strong for Latham & Watkins and Oregon Mid-Willamette / South|West
    Albany HS; narrow Latham HQ strong to `office|hq in Latham` / Latham regional HQ (no
    Watkins); add Latham Circle/Farms; widen Amtrak↔Albany(ALB) window + Empire Service /
    NYP→ALB arrows; `\blasnny\b`; optional `the`/Grade 2 on Saratoga Special; `1777`↔Saratoga.
  - Grow eval with 2026-09-01 FP/TP/FN anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-083 — Daily feed audit: Troy Deeney/Mt Kisco, 99 River Street film, New Brunswick URL/`tartomány` NY; Albany Med / Amtrak ALB / Saratoga breeze / BJ's Rotterdam FNs
- **Status:** done ([#60](https://github.com/chriscarrollsmith/capital-region-feed/pull/60))
- **Why:** 2026-08-31 audit of last-24h AppView feed (~116 posts since 2026-08-30T09:02Z)
  found active FPs after #59 (still open): footballer `Troy Deeney` + vocative
  `Welcome to Mt Kisco, NY, Troy.` unlocked `ambiguous_with_context:troy`; boxing-movie
  podcast `99 River Street` / `#filmnoir` unlocked `classifier:local_micro`; Hungarian
  `New Brunswick` card kept via `new-brunswick-…` URL slug (hyphen bypasses `new `
  lookbehind) plus false `ny` inside `tartomány` unlocking `_NY_CONTEXT`. FNs from
  allowlisted local media without placename: `Albany Medical Center` / `Albany Med Health
  System`; Amtrak Maple Leaf `stopped in Albany (ALB)`; workout `breeze … at Saratoga` /
  `Saratoga immortality`; `BJ's` warehouse in Town of Rotterdam. AppView `searchPosts`
  still 403. Folded onto #59 branch.
- **Work:**
  - Unicode `\w` gates for bare `NY`/`ny`; `new-` lookbehind for Brunswick; Troy Deeney /
    Mt Kisco person conflict; scrub 99 River Street / film-noir micros; strong positives for
    Albany Med, Amtrak ALB, Saratoga breeze/immortality, BJ's Rotterdam.
  - Grow eval with 2026-08-31 FP/TP/FN anchors (builds on #59 / B-082).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-082 — Daily feed audit: Boston River Street, Bethlehem PA steel/UNESCO, person Troy, Schenectady-style, Albany State U; CapitalRep / Travers Day / Saratoga Campaign FNs
- **Status:** done ([#59](https://github.com/chriscarrollsmith/capital-region-feed/pull/59))
- **Why:** 2026-08-30 audit of last-24h AppView feed (~183 posts since 2026-08-29T09:10Z)
  found active FPs after #58: Boston Open Streets `River Street` / Mattapan unlocked
  `classifier:local_micro`; Bethlehem PA CNN steel/UNESCO/Christmas card unlocked by
  "upstate NY"; person-named `Jana and Troy` unlocked by New York State; Wilmington
  `Schenectady-style` food; `Albany State University` (GA) card wrongly saying capital
  city. FNs: `#CapitalRep` / Proctors Collaborative without event cue; `Travers Day` /
  `Travers weekend` / `ahead of the Travers`; bare `Saratoga Campaign`. ~23 stale AppView
  rows already rematch-drop (Malta/Scotia OR/Troy Perry). AppView `searchPosts` still 403.
- **Work:**
  - Scrub Boston/Mattapan/Blue Hill River Street from classifier micros; expand Bethlehem PA
    heritage cues; person-name `and Troy,` conflict; Schenectady-style cuisine gate; gazetteer
    + hard-neg Albany State University; strong positives for CapitalRep / Travers Day|weekend /
    Saratoga Campaign.
  - Grow eval with 2026-08-30 FP/TP/FN anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-081 — Daily feed audit: Sun-Times/Times Union, Newtonville MA, DC Capital district, French/Iceland CR, Green Island Sangha, Center Square reports, CT Capital District, Albany County Library WY, Brunswick Schools; Rensselaer sheriff / Latham–Halfmoon HQ FNs
- **Status:** done ([#58](https://github.com/chriscarrollsmith/capital-region-feed/pull/58))
- **Why:** 2026-08-29 audit of last-24h AppView feed (~204 posts since 2026-08-28T09:00Z)
  found active FPs after #57 (still open): Chicago `Sun-Times union` matched `times union`;
  Boston Newtonville / MBTA Worcester Line matched Colonie `newtonville`; DC
  `Capital district, Washington, D.C.` lacked capital-district coverage in the MD/DC gate;
  Paris `French capital region` YouTube cards; Iceland `Capital Region` + Kringlan/mbl.is
  beyond the prior 160-char window; Long Island `Green Island Sangha` + Adelphi unlocked by
  NY context; classifier micros for prose `The Center Square reports`; CT East Hartford
  bank-job `Capital District`; Wyoming `Albany County Library` (WPM) without WY place tokens;
  Brunswick Schools OH + NYC tournament cards. FNs: bare `Rensselaer sheriff` ICE suit;
  BizJournals Latham regional HQ / Halfmoon HQ without `, NY`. AppView `searchPosts` still 403.
- **Work:**
  - Guard `times union` with hyphen lookbehind; Newtonville MA/MBTA conflict; extend MD/DC
    gate to capital district; French capital-region conflict; widen Iceland window + Kringlan;
    Green Island Sangha/Adelphi/LI hard-neg; scrub `The Center Square reports`; CT Capital
    District conflict; Albany County Library / WPM WY gate; Brunswick Schools+NYC conflict;
    strong positives for Rensselaer sheriff and Latham/Halfmoon HQ copy.
  - Grow eval with 2026-08-29 FP/TP/FN anchors (builds on #57 / B-080).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-080 — Daily feed audit: Woodbine/#saratoga, Center Square Rd NJ, Crossgates Tammany, Chippewa River Street, onça-troy; Forego/Jerkens/Albany Exec FNs
- **Status:** done ([#57](https://github.com/chriscarrollsmith/capital-region-feed/pull/57))
- **Why:** 2026-08-28 audit of last-24h AppView feed (~350 posts since 2026-08-27T09:12Z)
  found active FPs after #56 (still open): multi-track handicap stuffing with `#woodbine` /
  `#charlestownraces` / `#remingtonpark` + `#saratoga` (Parx/SoCal gates missed); classifier
  micros for Gloucester Co `Center Square Rd`, St. Tammany `Crossgates Wastewater` + `#LA`,
  and Chippewa Falls `River Street` + `#Wisconsin`; Portuguese `onça-troy` gold wires unlocked
  by New York Mercantile Exchange. FNs: H. Allen Jerkens / Forego / Grade 1 at Saratoga /
  Skidmore; `Albany/Amsterdam` Legal Aid; `ALBANY EXEC`; South Albany Airport; Corinth +
  Saratoga Springs storm cluster. AppView `searchPosts` still 403.
- **Work:**
  - Extend multi-track `#saratoga` hard-neg with Woodbine/Charlestown/Remington; scrub
    Center Square Rd, Crossgates+Tammany/LA, River Street+Wisconsin from classifier micros;
    guard `onça-troy` / `onza-troy` in `_TROY_PLACE`; strong positives for named stakes /
    Grade 1 at Saratoga / Albany Exec / South Albany / Albany/Amsterdam / Corinth+Springs.
  - Grow eval with 2026-08-28 FP/TP/FN anchors (builds on #56 / B-079).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-079 — Daily feed audit: Helderberg #CapeTown, Burnt hillside, MI hashtag Troy, Saratoga Terrace, Parx/#saratoga, Long Island #albanyny, Travers/Lark Hall/Mayor FNs
- **Status:** done ([#56](https://github.com/chriscarrollsmith/capital-region-feed/pull/56))
- **Why:** 2026-08-27 audit of last-24h AppView feed (~196 posts since 2026-08-26T09:02Z)
  found active FPs after #55 (still open): Cape Town municipal alerts with `Helderberg College`
  + `#CapeTown` (prior SA gate required spaced `cape town` within 100 chars); Huddersfield
  wildfire alt `Burnt hillside` matched strong `burnt hills` without a trailing word boundary;
  Michigan metro hashtag dumps (`#Michigan`…`#Troy`…`#Waterford`) unlocked `multi_local_places`
  beyond the 40-char Troy/MI window; Binghamton `Saratoga Terrace` housing + `#NY`; multi-track
  thoroughbred hashtag stuffing (`#parxracing`/`#thistledown`/`#horseshoeindy` + `#saratoga`)
  without `#socal`; Long Island SEO tags with `#albanyny`. FNs: BloodHorse Travers / "wins at
  Saratoga" / "Saratoga feature"; Lark Hall venue listings; `Albany Mayor` politics. AppView
  `searchPosts` still 403.
- **Work:**
  - Expand Helderberg SA hard-neg (`Helderberg College`, `#capetown`, 280-char window);
    `burnt hills\b` + hillside/gorse descriptive conflict; widen Michigan `#troy` hashtag
    window; hard-neg `Saratoga Terrace` and Parx/Thistledown/Assiniboia `#saratoga` stuffing;
    Long Island `#albany(ny)` hashtag gate; Travers / Saratoga feature / wins-at-Saratoga,
    Lark Hall, Albany Mayor strong positives.
  - Grow eval with 2026-08-27 FP/TP/FN anchors (builds on #55 / B-078).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-078 — Daily feed audit: Berlin-Brandenburg, VA Capital District, LA CRPC, 271NY Malta, Brunswick Pike, Saratoga maiden/CCC FNs
- **Status:** done ([#55](https://github.com/chriscarrollsmith/capital-region-feed/pull/55))
- **Why:** 2026-08-26 audit of last-24h AppView feed (~187 posts since 2026-08-25T09:05Z)
  found active FPs after #54 (still open): Berlin-Brandenburg "capital region" games-funding
  wires; Richmond.com VHSL "Capital District" HS football (Henrico/Hanover); VA/MD
  `#CapitalRegion` sweeps where `#VirginiaNews`/`#MarylandNews` lacked word boundaries and
  geo windows were too tight; Louisiana Gonzales/Ascension "Capital Region Planning
  Commission" (CRPC) with cues >160 chars from the phrase; Wizz Air Malta unlocked by
  aircraft type suffix `A321-271NY`; USPS `Brunswick Pike` NJ dumps unlocked by Far
  Rockaway `NY`. FNs: Maiden Watch / races at Saratoga; CCC battlefield preservation at
  Saratoga. AppView `searchPosts` still 403.
- **Work:**
  - Germany Berlin-Brandenburg capital-region hard-neg + conflict helper; VHSL Capital
    District conflict (NY-aware); expand VA/MD windows + `#virginia*`/`#maryland*` hashtags;
    LA CRPC / `#la` / wider window; reject digit-prefixed `NY` aircraft suffixes; Brunswick
    Pike hard-neg; Wizz Air Malta / `9H-` cues; Saratoga maiden/CCC strong positives.
  - Grow eval with 2026-08-26 FP/TP/FN anchors (builds on #54 / B-077).
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-077 — Daily feed audit: E Greenbush boundary, Brussels slash, Helderberg SA, NBC4, Albany Post Rd, RentRedi spam, 9H-NYC, SoCal #saratoga, Saratoga meet/Schuyler FNs
- **Status:** done ([#54](https://github.com/chriscarrollsmith/capital-region-feed/pull/54))
- **Why:** 2026-08-25 audit of last-24h AppView feed (~183 posts since 2026-08-24T09:01Z)
  found active FPs after #51: Madison "white Greenbush Bakery" via `e Greenbush` substring;
  Cape Town BP Helderberg / Western Cape; Brussels Times `Brussels/Capital Region` slash;
  Malta→Palma flight tracker unlocked by aircraft reg `9H-NYC`; Daily Beast NBC4/Telemundo 44
  DC "capital region" card; Old Albany Post Road (Garrison/Putnam); bare `#rentredi` SEO spam;
  SoCal `#thoroughbreds #delmar #saratoga` hashtag stuffing; Instapundit "document obtained by
  The Center Square" classifier micro. FNs: `Saratoga meet` race wires; Fort Schuyler / Oriskany
  Saratoga campaign posts. ~37 stale AppView rows already rematch-drop (Malta ID weather /
  East Troy Phish / Latham & Watkins).
- **Work:**
  - Word-bound `E`/`N` Greenbush abbreviations; Helderberg+Cape Town hard-neg; Brussels `/`
    capital-region; strip hyphenated aircraft regs from NYC context; NBC4/Telemundo 44 MD/DC cues;
    Albany Post Road hard-neg; RentRedi requires Latham/Albany/CR; SoCal+#saratoga blocks strong;
    Center Square "obtained by" scrub; `Saratoga meet` + Fort Schuyler/Oriskany strong positives.
  - Grow eval with 2026-08-25 FP/TP/FN anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-076 — Daily feed audit: Bulgaria/Japan/Michigan capital region, Albany WY override, around-Lake, Brunswick Tulsa, Saratoga Park CA, GTA Albany, Thacher/harness/SPAC FNs
- **Status:** done ([#51](https://github.com/chriscarrollsmith/capital-region-feed/pull/51))
- **Why:** 2026-08-23 audit of last-24h AppView feed (~166 posts since 2026-08-22T09:01Z)
  found active FPs after cherry-picking #49/#50: Sofia/Bulgaria "capital region" GPS
  jamming wires; Tokyo/Ibaraki "capital region" earthquake cards; Lansing MI Capital
  Region International Airport / NWS Grand Rapids (`grr.nws`) statements; Albany County
  WY flash floods kept via `strong_positive_over_negative` (Albany, WY hard-neg rescued
  by bare `Albany County`); Georgia O'Keeffe "around Lake George" matching ambiguous
  `round lake` (missing leading word boundary); Brunswick Corp Tulsa OK jobs unlocked
  by Ambrook NYC co-listing; Montclair CA Saratoga Park via classifier; GTA IV Liberty
  City car named Albany + New York. FNs: Saratoga Springs Harness Track; Thacher State
  Park / WildPlay Thacher; Philadelphia Orchestra at SPAC (needed `orchestra` event cue).
  AppView `searchPosts` 403'd. Intentional keeps include allowlisted News10/Saratoga
  tourism and Saratoga race cards. Residual: allowlisted non-local; NYC↔Albany
  statehouse; bare-Albany jobs; person-named Troy fiction.
- **Work:**
  - Bulgaria + Japan + Michigan capital-region conflict helpers (`grr` handle gate).
  - Check Albany County WY before `strong_positive_over_negative`; expand `#wywx` /
    Cheyenne cues; block strong override in `_HARD_NEGATIVE_BLOCKS_STRONG`.
  - `\bround\s+lake\b` boundary; Brunswick OK / Saratoga Park CA / GTA Liberty City gates.
  - Strong/event positives: harness track; Thacher / WildPlay; `orchestra`/`philharmonic`
    event cues with `at SPAC`.
  - Grow eval with 2026-08-23 FP/TP/FN anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-075 — Daily feed audit: Denmark/Alberta capital region, NPS outside CR, Victoria Island Peers, Troy Fautanu/Helen/SC, Rotterdam Hotel NY, ValleyCats/Egg/Crossgates FNs
- **Status:** done ([#50](https://github.com/chriscarrollsmith/capital-region-feed/pull/50))
- **Why:** 2026-08-22 audit of last-24h AppView feed (~233 posts since 2026-08-21T09:01Z)
  found active FPs after cherry-picking #49: Danish "Capital Region, Denmark" flight
  trackers and Hovedstaden Letbane (Ishøj/Lundtofte/Gladsaxe) light-rail wires; Alberta
  `#AbPoli` / Glubish data-centre "Capital region" cards; NPS funding copy about
  "national parks outside the capital region"; Victoria BC Peers podcast via concatenated
  `vancouverisland` domain (spaced `vancouver island` cue missed); NFL Troy Fautanu +
  New York; Helen of Troy poetry + New York Times Book Review; Troy SC unlocked because
  bare `\bupstate\b` matched "Upstate South Carolina"; New York Hotel in Rotterdam book
  photos. FNs: Tri-City ValleyCats / Bruno Stadium; `The Egg presents`; Crossgates
  Commons; Park Playhouse; `#Saratoga250` / Burgoyne. AppView `searchPosts` 403'd.
  Intentional keeps include allowlisted News10/Times Union and UAlbany college-fair
  entity hits. Residual: person-named Troy + nyc-suburb alt fiction; allowlisted
  non-local; NYC↔Albany statehouse; bare-Albany jobs.
- **Work:**
  - Denmark + Alberta capital-region conflict helpers (and `-ab.` handle gate).
  - Expand Canadian cues (`vancouverisland` / `peers victoria`); MD/DC
    `national parks outside`.
  - Narrow `_NY_CONTEXT` bare `upstate` away from Carolinas; Troy SC / GSP handle gate.
  - Troy Fautanu lookbehind; Helen of Troy hard-negative; New York Hotel Rotterdam.
  - Strong/event positives: ValleyCats / Bruno Stadium / Crossgates / Park Playhouse /
    The Egg presents / `#Saratoga250` / Burgoyne.
  - Grow eval with 2026-08-22 FP/TP/FN anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-074 — Daily feed audit: Waynedale Loudonville handle, DC go-go capital region, Rotterdam Film Festival, Troy Nyhammer, Brunswick Records, ABR/RentRedi/Saratoga race recall
- **Status:** done ([#49](https://github.com/chriscarrollsmith/capital-region-feed/pull/49))
- **Why:** 2026-08-21 audit of last-24h AppView feed (~349 posts since 2026-08-20T09:01Z)
  found active FPs: Waynedale HS soccer handle vs bare Loudonville (Ohio cues only in
  body text, not handles); DC go-go "capital region" weekend cards (Banner MoCo/PG
  handles already gated; zuriberry.com was not); Rotterdam Film Festival trailers
  unlocked via NYC + ambiguous Rotterdam; Tromsø XI "Troy Nyhammer" matched the
  `troy`+`ny` strong positive without a word boundary after `ny`; Brunswick Records
  discographies `(Brunswick, 1925)` + New York studio dates unlocked Town of Brunswick.
  FNs: bare `Albany Business Review` publisher copy; RentRedi-in-Latham without NY;
  cross-country pick cards `Saratoga – Race 5` (en dash). Stale European Malta /
  Stillwater County MT / Troy University rows rematch-drop. AppView `searchPosts`
  partially 403'd. Intentional keeps include allowlisted News10/Times Union,
  Cohoes/Saratoga County local news, and residual NYC↔Albany statehouse cards.
- **Work:**
  - Gate Loudonville OH via `waynedale` author handles.
  - Add DC go-go cues to MD/DC capital-region conflict.
  - Expand Malta/Europe cues for Rotterdam Film Festival / IFFR.
  - Require `\b` after `ny` in `troy`+`ny` strong positive.
  - Hard-negative Brunswick Records discography patterns.
  - Strong positives: Albany Business Review; RentRedi; `Saratoga – Race N`.
  - Grow eval with 2026-08-21 FP/TP/FN anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-073 — Daily feed audit: I-787 study N, Troy Aikman, Loudonville OH soccer, NL New York Pizza, River Street off-region, Saratoga/Albany recall
- **Status:** done ([#48](https://github.com/chriscarrollsmith/capital-region-feed/pull/48); from [#47](https://github.com/chriscarrollsmith/capital-region-feed/pull/47))
- **Why:** 2026-08-20 audit of last-24h AppView feed (~152 posts since 2026-08-19T09:02Z)
  found active FPs after cherry-picking #43–#46: medical PR "Study on 787 Brain Tumor
  Patients" matched bare `\bon\s+787\b`; Troy Aikman + New York Jets unlocked Troy;
  Waynedale Golden Bears vs Loudonville OH soccer (no Ohio token); Dutch New York Pizza
  bankruptcies in Rotterdam (`rotterdamse` / `failliet` / Rijnmond / dagblad010);
  River Street Writing (Calgary) and Virginia River Street Networks broadband cards via
  classifier micro + month cues. FNs: `race at Saratoga` / `Stakes @ Saratoga` /
  The Saratoga Special / Battles of Saratoga; `Albany region` business copy. AppView
  `searchPosts` returned 403 in this environment (FN search limited to feed drops +
  synthetic probes). Intentional keeps include allowlisted News10/Times Union, Demon
  Hunter lawsuit alt mentioning Albany NY, Excelsior/YWCA Greater Capital Region, and
  residual NYC↔Albany statehouse cards.
- **Work:**
  - Require I-/interstate/route prefix for 787 strong positives.
  - Exclude `Troy Aikman` from ambiguous Troy (mirror Donna Troy).
  - Expand Loudonville OH cues (Waynedale / Golden Bears / OHSAA).
  - Expand Malta/Europe Rotterdam cues for Dutch New York Pizza chain copy.
  - Scrub River Street Writing / Networks / Franklin County VA / citizenportal micros.
  - Strong positives: race at Saratoga; Stakes @ Saratoga; The Saratoga Special;
    Battles of Saratoga; Albany region.
  - Grow eval with 2026-08-20 FP/TP/FN anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-072 — Daily feed audit: Russia capital region, Stillwater Road, Malta JFK tourism, Saratoga Battlefield/racing FNs
- **Status:** done ([#48](https://github.com/chriscarrollsmith/capital-region-feed/pull/48); from [#46](https://github.com/chriscarrollsmith/capital-region-feed/pull/46))
- **Why:** 2026-08-15 audit of last-24h AppView feed (~133 posts since 2026-08-14T09:01Z)
  found active FPs after cherry-picking #43/#44/#45: Russia/Moscow drone wire "capital region"
  (Ukraine-style international gate missing); Lewis Co / Croghan `Stillwater Road` unlocked via
  NY context + Buffalo NWS bots; European Malta Endless Summer / Delta JFK-Malta / Malta Tourism
  cards unlocked via New York JFK. FNs: Saratoga Battlefield tourism without `, NY`; Christophe
  Clement / Glens Falls / `#Saratoga` race cards without "stakes at Saratoga". Stale AppView
  Malta/Saratoga Av/bare-Albany rows already rematch-drop. Intentional keeps include allowlisted
  News10/Times Union non-local, NWS Albany CWA into MA/VT, and residual Gothamist "legislation
  in Albany" statehouse cards.
- **Work:**
  - Russia capital-region conflict helper + hard-negative phrase list.
  - Stillwater Road / Lewis Co / Croghan / `buf.nws` conflict before ambiguous Stillwater keep.
  - Expand Malta Europe cues (JFK-Malta, Malta Tourism, Endless Summer, Delta nonstop, eturbonews).
  - Strong positives: Saratoga Battlefield; Christophe Clement ↔ Saratoga; Glens Falls ↔ Saratoga;
    `#Saratoga` + race/odds cues; `#SaratogaRacing`.
  - Grow eval with 2026-08-15 FP/TP/FN anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-071 — Daily feed audit: Victoria BC island rail, Waterford Crystal, Norwegian Ny+Troy, Rensselaer/Saratoga FNs
- **Status:** done ([#48](https://github.com/chriscarrollsmith/capital-region-feed/pull/48); from [#45](https://github.com/chriscarrollsmith/capital-region-feed/pull/45))
- **Why:** 2026-08-14 audit of last-24h AppView feed (~134 posts since 2026-08-13T09:03Z)
  found active FPs after cherry-picking #43/#44: Vancouver Island `Capital Region` +
  Goldstream→Victoria / `restoreislandrail` (Canadian gate lacked Goldstream / island-rail
  cues and bare Victoria); Waterford Crystal Etsy cards unlocked via Huntington Station NY
  ship-from; Norwegian sentence-initial `Ny` ("New") unlocked person Troy via case-insensitive
  `\bny\b`. FNs: Thoroughbred/OTTB + Fasig-Tipton + stakes-at-Saratoga without `, NY`; City of
  Rensselaer NY civic posts (gazetteer/strong only had `Rensselaer County`). ~30 stale AppView
  rows already rematch-drop (Malta/Rotterdam/bare Albany jobs). Intentional keeps include
  allowlisted News10/Times Union non-local and NWS Albany CWA into VT.
- **Work:**
  - Expand Canadian capital-region cues (`goldstream`, Vancouver Island, restoreislandrail)
    + handle gate.
  - Hard-negative Waterford Crystal / Wedgwood; case-sensitive `NY`/`ny` abbreviation.
  - Ambiguous `rensselaer` + Indiana conflict; strong `rensselaer polytechnic`.
  - Strong positives: thoroughbred/OTTB/aftercare ↔ Saratoga; Fasig-Tipton Saratoga;
    stakes at Saratoga.
  - Grow eval with 2026-08-14 FP/TP/FN anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-070 — Daily feed audit: Iceland Capital District, Egg Art Garden KC, Center Square conjunction, ponies FN
- **Status:** done ([#48](https://github.com/chriscarrollsmith/capital-region-feed/pull/48); from [#44](https://github.com/chriscarrollsmith/capital-region-feed/pull/44))
- **Why:** 2026-08-13 audit of last-24h AppView feed (~150 posts since 2026-08-12T09:17Z)
  found active FPs after cherry-picking #43: Iceland `Capital District Fire and Rescue`
  (mbl.is / `#reykjavik`) still kept via strong `capital district` because the Iceland
  conflict only gated `capital region`; Kansas City `The Egg and Art Garden` unlocked
  `event_local_venue:at the egg`; Washington State Standard **and The Center Square**
  wire conjunction + August month cue unlocked `classifier:local_micro`. FN: Saratoga
  Springs dining + "play the ponies" without `, NY` (`ambiguous_no_context:saratoga springs`).
  Stale AppView Malta/bare-Saratoga rows already rematch-drop. Intentional keeps include
  allowlisted non-local posts and NWS Albany CWA warnings into VT.
- **Work:**
  - Expand Iceland capital-region conflict to `capital district` + Fire and Rescue branding.
  - Hard-negative Egg and Art Garden / Kansas City before The Egg venue keep.
  - Scrub Center Square wire conjunction / reporting-by attributions in classifier micros.
  - Strong positive: `play the ponies` ↔ Saratoga.
  - Grow eval with 2026-08-13 FP/TP/FN anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-069 — Daily feed audit: Stillwater film, Troy MI, van Helderbergh, Bay Area multi_local, Indiana wx, Saratoga FNs
- **Status:** done ([#43](https://github.com/chriscarrollsmith/capital-region-feed/pull/43))
- **Why:** 2026-08-12 audit of last-24h AppView feed (~186 posts since 2026-08-11T09:03Z)
  found active FPs after #41: Matt Damon *Stillwater* + New York Film Festival
  (`ambiguous_with_context:stillwater`); Troy Michigan / Detroit/Troy itineraries unlocked
  via Ithaca NYC context; Belgian sculptor "van Helderbergh" via bare `helderberg` strong
  positive; Bay Area albany+saratoga consolidation lists via `multi_local_places` (prior
  Bay Area gate was albany-only); Indiana `#inwx` Albany+Saratoga+Muncie weather via
  `multi_local_places`; Brooklyn MTA `Saratoga Av` subway + NYPD. FNs: Amtrak / bare SPAC /
  Saratoga Jazz Festival without `, NY`. ~55 stale AppView rows already rematch-drop
  (Malta/Saratoga/Troy MI jobs).
- **Work:**
  - Stillwater film conflict; Troy Michigan hard-negative + conflict; Helderberg word-boundary
    + `van Helderbergh` hard-negative.
  - Expand Bay Area cues (berkeley/cupertino/…) and apply on multi_local albany/saratoga.
  - Indiana Albany+Saratoga weather multi_local conflict (`#inwx` / Muncie / Ball State).
  - Hard-negative `Saratoga Av(enue)` (mirror Troy Avenue).
  - Strong positives: Amtrak+Saratoga Springs, bare SPAC+Saratoga, Saratoga Jazz Festival.
  - Grow eval with 2026-08-12 FP/TP/FN anchors.
- **Done when:** Audited FPs drop; Cap Region counterparts keep; eval P/R stay 1.000;
  unit tests cover the new gates.

### B-058 — Jetstream catch-up keepalive wedge (quiet feed)
- **Status:** done
- **Why:** From ~2026-07-30T16:30Z the Fly machine stayed healthy (`/healthz` 200) while
  Jetstream looped on `keepalive ping timeout` about once a minute. Cursor lagged ~24h
  behind live; AppView served stale SQLite rows. Sync `handle_event` (matcher + Peewee)
  ran on the asyncio loop that also services websocket pings; during catch-up the
  like/repost firehose starved pings. `IGNORE_ARCHIVED_POSTS` used wall-clock age, so a
  ≥24h lag would also drop the backlog as it aged out. Deep replay on one shared CPU
  also starved `did:web` HTTP enough for AppView “could not resolve identity”.
- **Work:**
  - Run `on_event` / cursor persists in a thread executor; raise `ping_timeout`.
  - Pause like/repost handling when stream lag > 2 minutes.
  - Archive check relative to event `time_us` during catch-up.
  - `/healthz` reports `jetstream_lag_s` / `jetstream_ok` (HTTP still 200).
  - Skip cursor to live when lag exceeds 15 minutes (gap beats a wedged consumer).
  - Lengthen Fly HTTP check `grace_period` so deploys do not flap did:web.
- **Done when:** Deployed consumer skips extreme lag to live, stays connected near the
  tip without ping-timeout loops, and did:web / getFeedGenerator stay online.

---

## Suggested sequencing

```text
B-001/B-002/B-003  dataset + policy
        │
        ▼
B-010/B-011/B-012  author signals  ──►  local orgs/influencers without placenames
        │
        ▼
B-020              event cues
        │
        ▼
B-030/B-031        hybrid classifier + label bootstrap
        │
        ▼
B-032/B-040/B-041  optional disambiguation, ranking, langs
        │
        ▼
B-050              bare-Albany named-event / NYC-context recall
        │
        ▼
B-051              venue/org allowlist growth (close remaining author FN)
        │
        ▼
B-052              audit/purge indexed posts after matcher changes
        │
        ▼
B-053              daily feed audit FP gates (micros / #518 / WY)
```

## Out of scope (for now)

- Live LLM classification in the Jetstream hot path
- Mutating the published Bluesky feed record via `publish_feed.py` from agents
- Replacing the entire matcher in one jump without an expanded eval set

## How to add items

Append a new `B-xxx` under the right priority. Include status, why, work bullets,
and a crisp “done when.” Prefer linking related PRs/commits in the status line
as work lands.
