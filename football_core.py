"""
Shared engine for the football betting app — the single place that
fits models, fetches odds, computes edges, and renders UI components.
Both the Streamlit pages and run_all_leagues.py import from here so
there's one implementation, not two.
"""

import io
import time
from datetime import datetime, date, timezone
from zoneinfo import ZoneInfo
import requests
import pandas as pd
import streamlit as st

# Odds API timestamps are UTC; fixtures.csv times are already UK-local.
# Streamlit Cloud's server clock runs in UTC regardless of where you are,
# so ANY bare .astimezone()/datetime.now() silently uses server time, not
# UK time — that's what caused kickoff times to show an hour early during
# BST. Everything below converts explicitly to Europe/London instead of
# relying on the server's local timezone.
UK_TZ = ZoneInfo("Europe/London")

CSV_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; football-betting-app)"}


import json
import urllib.parse
from pathlib import Path

# Stopgap only — see _get_with_retry below for why this exists and its
# real limitations. Not a permanent fix.
_PROXY_PREFIX = "https://api.allorigins.win/raw?url="

# Committed data snapshot, produced by refresh_data.py on a machine whose
# IP isn't blocked. This is the PRIMARY data source — live fetching is
# only a fallback now, because Streamlit Cloud's IPs get blocked by
# football-data.co.uk's anti-bot protection.
DATA_DIR = Path(__file__).parent / "data"


def snapshot_manifest():
    """Returns the snapshot's manifest dict, or None if there's no
    snapshot committed. Used to show the user how fresh the data is."""
    path = DATA_DIR / "manifest.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _read_snapshot(filename: str):
    """Reads a file from the committed snapshot, or None if absent."""
    path = DATA_DIR / filename
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        try:
            return pd.read_csv(path, engine="python", on_bad_lines="skip")
        except Exception:
            return None


def _current_season_code(target_date):
    """football-data labels 2026/27 as '2627'. Seasons start in July."""
    start = target_date.year if target_date.month >= 7 else target_date.year - 1
    return f"{str(start)[-2:]}{str(start + 1)[-2:]}"


def _read_current_season_snapshot(data_code: str, target_date):
    """Current-season results from the snapshot, with _date parsed so it
    matches what the live loader returns."""
    df = _read_snapshot(f"{_current_season_code(target_date)}_{data_code}.csv")
    if df is None or "Date" not in df.columns:
        return None
    df = df.copy()
    df["_date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce").dt.date
    return df


def _get_with_retry(url: str, headers: dict, timeout=20, retries=2):
    """football-data.co.uk occasionally returns a transient 503/502/504
    when its own server is briefly overloaded — nothing wrong with the
    request, just bad timing. A short retry clears most of these rather
    than giving up on the first attempt.

    If direct retries are exhausted, falls back to a public CORS proxy
    as a temporary workaround for the (different, more serious) problem
    of Streamlit Cloud's own server IP being blocked by anti-bot
    protection on the source site — a proxy makes the request from a
    different IP entirely. This is duct tape, not a fix: public proxies
    are themselves unreliable and rate-limited, and this should be
    replaced with a proper non-cloud-IP data pipeline when there's time
    for it (see the conversation this was added in)."""
    last_exc = None
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            if resp.status_code in (502, 503, 504) and attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp
        except requests.exceptions.RequestException as e:
            last_exc = e
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))

    try:
        proxied_url = _PROXY_PREFIX + urllib.parse.quote(url, safe="")
        resp = requests.get(proxied_url, timeout=timeout + 10)
        resp.raise_for_status()
        return resp
    except requests.exceptions.RequestException:
        pass  # proxy failed too — raise the original, more informative error

    raise last_exc


def _fetch_csv(url: str) -> pd.DataFrame:
    """Bare pd.read_csv(url) sends no User-Agent, and football-data.co.uk
    sometimes returns an ambiguous HTTP 300 to requests like that instead
    of the file. Fetching with a normal header fixes that.

    Also handles: an HTML page returned instead of a CSV (usually means
    the file doesn't exist yet), a stray short/blank row mid-file (falls
    back to skipping just that row), and a transient 502/503/504 (retried
    a couple of times before giving up — see _get_with_retry)."""
    resp = _get_with_retry(url, CSV_HEADERS)

    # requests guesses ISO-8859-1 for text/* responses with no explicit
    # charset, which mangles a UTF-8 byte-order-mark into garbage instead
    # of stripping it — silently breaking exact-prefix checks like the
    # header search in _load_fixtures_csv below. Decoding the raw bytes
    # as utf-8-sig fixes that (and is a no-op if there's no BOM at all).
    text = resp.content.decode("utf-8-sig", errors="replace")
    if text.lstrip()[:1] == "<":
        raise ValueError(
            f"server returned a webpage instead of a CSV — this file "
            f"likely doesn't exist yet ({url})"
        )

    try:
        return pd.read_csv(io.StringIO(text))
    except pd.errors.ParserError:
        return pd.read_csv(io.StringIO(text), engine="python",
                            on_bad_lines="skip")

from dixon_coles_sketch import fit_league, score_matrix, derive_markets, apply_level_correction
from league_config import LEAGUES, TEAM_NAME_MAPS, data_url, normalise_name, SEASON
from cross_league import build_profiles, anchored_grid, find_profile
from devig import devig
from plausibility import check_plausibility
from traffic_light import classify
from promoted_seeding import seed_missing_teams
from env_config import require_api_key, ODDS_API_KEY as _ODDS_KEY
from fixtures_source import fetch_events, parse_events, parse_fixture_lines
from team_matching import match_fixture_names, match_team
from football_data_source import load_results as _load_current_season_results
from calibration import calibrate_markets
from shot_goals import build_fit_rows
from club_ratings import load_elo, find_elo, implied_btts, score_grid as elo_score_grid, snapshot_date as elo_snapshot_date

ODDS_BASE_URL = "https://api.the-odds-api.com/v4/sports/{key}/odds/"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"

# Groups used by the Suggested Bets page
ENGLISH_EXCL_EPL = ["EFL Championship", "League One", "League Two", "National League"]
REST_OF_EUROPE = ["Bundesliga", "Serie A", "La Liga", "Ligue 1"]

ACCA_MARKETS = ["1X2", "BTTS", "O/U 2.5"]

# Display names. The tiers measure disagreement with the market, NOT value:
# September 2026 check (239 fixtures) found flagged edges lost ~7-8% ROI.
TIER_NAME = {"green": "strong disagreement", "amber": "disagreement",
             "verify": "check", "red": "in line", "forecast": "forecast",
             "market": "market"}
TIER_ICON = {"green": "🟢", "amber": "🟡", "verify": "🔵", "red": "⚪", "market": "📊"}

# WHICH MARKETS GET A TRAFFIC LIGHT
#
# A green or amber badge reads as "bet this" however the caption is worded,
# and it is the only thing Suggested Bets will build an accumulator from
# (green/amber legs only). So a market earns colours by evidence, and keeps
# them only while the evidence holds. Everything else is pinned to blue
# "check": still shown, still sortable, but never a recommendation and never
# an accumulator leg.
#
# Backtest, 1,244 domestic games, 12 Sep - 15 Dec 2026 (backtest.py):
#
#   1X2      ROI fell as the claimed edge rose, at the BEST price any book
#            offered: -3.6% at any edge (1,865 bets), -9.3% at 3%+,
#            -16.6% at 5%+ (685), -20.1% at 8%+ (328). Betting blind costs
#            -7.6% (the margin), so a flagged 1X2 was about twice as bad as
#            picking at random. The 5% and 8% buckets clear their error bars
#            and the gradient is clean, so this is a signal pointing the
#            wrong way, not noise. Best blend weight against the market: 0.
#
#   O/U 2.5  Flat and near break-even: -0.9% at any edge, -0.1% at 3%+,
#            -5.3% at 5%+, all inside +/-7-10%. Blend weight tuned only on
#            games to 17 Oct then tested untouched on the 808 after beat the
#            market (0.6694 vs 0.6701). The model also edges the market on
#            O/U in League Two, the Premier League and League One. Thin, but
#            it is the only market not demonstrably losing.
#
#   O/U 1.5  Untested against a price — football-data publishes no 1.5 line.
#            Colours allowed because it comes from the same goals model as
#            O/U 2.5, and it beats the base rate (0.5049 vs 0.5083).
#
#   BTTS     0.6804 against 0.6822 for predicting the league average.
#            Marginal at best, and never beat the market-implied figure
#            (0.676). A real price is now fetched (fetch_btts), but for line
#            shopping and CLV, not because the model has a view worth taking.
#
# Re-run backtest.py and move markets in or out as the evidence changes.
TIERED_MARKETS = ("O/U 2.5", "O/U 1.5")

UNTIERED_REASON = {
    "1X2": ("Shown as check, not a tip: across 1,244 backtested games, flagged "
            "1X2 picks lost 16.6% at a 5% edge and 20.1% at 8%, against 7.6% "
            "for betting blind — the bigger the gap, the worse it did."),
    "BTTS": ("Shown as check, not a tip: the model's BTTS has never beaten "
             "predicting the league average. Use the price to decide where to "
             "bet, not whether to."),
}


def market_label(market: str, selection: str) -> str:
    """One combined label per market+selection, e.g. 'Match Winner - Home',
    'BTTS - Yes', 'Over 2.5'. Replaces the old two-dropdown Market +
    Selection filter, which was visually noisy and needed both set
    correctly to isolate one thing."""
    if market == "1X2":
        return f"Match Winner - {selection}"
    if market == "BTTS":
        return f"BTTS - {selection}"
    if market.startswith("O/U"):
        return selection          # already reads "Over 2.5" / "Under 1.5"
    return f"{market} - {selection}"


# Sensible default so the page doesn't open with everything at once.
DEFAULT_MARKET_LABELS = ["Match Winner - Home", "Match Winner - Draw",
                          "Match Winner - Away"]


def market_label_options(rows) -> list[str]:
    """All labels present, ordered sensibly rather than alphabetically."""
    present = set(rows["market_label"].unique())
    preferred = ["Match Winner - Home", "Match Winner - Draw", "Match Winner - Away",
                 "BTTS - Yes", "BTTS - No",
                 "Over 1.5", "Under 1.5", "Over 2.5", "Under 2.5"]
    ordered = [m for m in preferred if m in present]
    return ordered + sorted(present - set(ordered))


# ---------------------------------------------------------------- UI helpers

def setup_page(title: str):
    st.set_page_config(page_title=title, layout="wide")
    st.sidebar.title("⚽ Football Model")


def sidebar_date():
    """Date picker + mode toggle. Returns (date, model_only).

    Model-only mode skips the odds API entirely and forecasts from the
    Dixon-Coles model alone. That unlocks every league (including League
    One/Two) and every market (including BTTS), and costs no API credits —
    but it also removes the only external check on the model. Without a
    de-vigged market price to compare against there is no edge, no
    traffic light, and no closing-line value.
    """
    st.sidebar.markdown("### Date")
    sel = st.sidebar.date_input("Fixtures for:", value=date.today())

    st.sidebar.markdown("### Mode")
    model_only = st.sidebar.toggle(
        "Model-only (ignore odds)",
        value=False,
        help="Forecast from the model alone. All 8 leagues, all markets, "
             "no API credits — but no edge, no traffic light, and no way "
             "to sanity-check the model against the market.",
    )
    if model_only:
        st.sidebar.warning(
            "No market comparison. Probabilities are the model's own "
            "estimate, unchecked against bookmaker pricing."
        )

    if st.sidebar.button("🔄 Refresh (re-fit + re-fetch)"):
        st.cache_data.clear()
        st.rerun()

    # Snapshot freshness — the app reads committed data, so it's only as
    # current as the last refresh_data.py run. Surfacing the age means
    # stale results are obvious rather than silently wrong.
    manifest = snapshot_manifest()
    st.sidebar.markdown("### Data")
    if manifest is None:
        st.sidebar.warning(
            "No local data snapshot — falling back to live fetching, which "
            "Streamlit Cloud's IP is often blocked from. Run "
            "`refresh_data.py` locally and commit the data/ folder."
        )
    else:
        try:
            fetched = datetime.fromisoformat(manifest["fetched_at"])
            age_days = (datetime.now() - fetched).days
            label = f"Updated {fetched:%d %b %H:%M} ({age_days}d ago)"
            if age_days >= 7:
                st.sidebar.warning(
                    f"{label} — stale. Re-run `refresh_data.py` and push.")
            else:
                st.sidebar.caption(label)
        except Exception:
            st.sidebar.caption("Snapshot present (date unreadable)")

    return sel, model_only


def render_pick_card(icon, headline, subline, metrics, reason=None,
                      kickoff=None, started=False):
    """Card layout instead of a table — much easier to read on mobile,
    same approach as the MLB app."""
    with st.container(border=True):
        st.markdown(f"**{icon + ' ' if icon else ''}{headline}**")
        sub = subline
        if kickoff:
            sub = f"{sub} · KO {kickoff}"
        st.caption(sub)
        if started:
            st.warning(
                "⚠️ This match has already kicked off — this prediction was "
                "made before or after kickoff without knowing the live score "
                "or events. Treat it as stale, not a real-time read.",
                icon="⏱️",
            )
        cols = st.columns(len(metrics))
        for col, (label, value) in zip(cols, metrics):
            col.metric(label, value)
        if reason:
            st.caption(reason)


def sort_picker(df, options, key):
    labels = [o[0] for o in options]
    choice = st.selectbox("Sort by:", labels, key=key)
    col, ascending = next((o[1], o[2]) for o in options if o[0] == choice)
    if col in df.columns:
        return df.sort_values(col, ascending=ascending)
    return df


# ------------------------------------------------------------ odds / fixtures

def _event_date(event) -> date:
    """Odds API gives commence_time as ISO UTC — converted to UK time
    explicitly (see UK_TZ note above) rather than server-local."""
    ts = event.get("commence_time")
    if not ts:
        return None
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(UK_TZ).date()


def _event_kickoff(event):
    """Returns (kickoff_local_str, started_bool) from an Odds API event,
    in UK time regardless of what timezone the server itself runs in."""
    ts = event.get("commence_time")
    if not ts:
        return None, False
    dt_uk = datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(UK_TZ)
    started = dt_uk <= datetime.now(UK_TZ)
    return dt_uk.strftime("%H:%M"), started


def _fixture_kickoff(target_date: date, time_str):
    """Returns (kickoff_str, started_bool) for a fixtures.csv row. The
    time itself is already UK-local as published, so it's shown as-is —
    only the 'has this started' comparison needs an explicit UK 'now'."""
    today_uk = datetime.now(UK_TZ).date()
    if target_date < today_uk:
        return time_str, True
    if target_date > today_uk:
        return time_str, False
    if not time_str or not isinstance(time_str, str):
        return time_str, False
    try:
        kt = datetime.strptime(time_str.strip(), "%H:%M").time()
    except ValueError:
        return time_str, False
    return time_str, datetime.now(UK_TZ).time() >= kt


def kickoff_sort_key(kickoff):
    """Sorts 'HH:MM' strings chronologically; missing/unparseable kickoff
    times sort last rather than crashing or sorting as if past midnight."""
    if not kickoff or not isinstance(kickoff, str):
        return (1, 0)
    try:
        h, m = kickoff.split(":")
        return (0, int(h) * 60 + int(m))
    except (ValueError, AttributeError):
        return (1, 0)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_odds(sport_key: str):
    """Cached because one call returns a league's WHOLE upcoming fixture list
    and callers then filter it by date. Logging three days used to make three
    identical paid calls per league and throw most of each away."""
    url = ODDS_BASE_URL.format(key=sport_key)
    # NOTE: "btts" is NOT valid on this bulk endpoint — the Odds API serves
    # Both Teams To Score only via /events/{id}/odds, one call per fixture.
    # fetch_btts() below does that separately.
    params = {"apiKey": require_api_key(), "regions": ODDS_REGIONS,
              "markets": "h2h,totals", "oddsFormat": "decimal"}
    try:
        resp = requests.get(url, params=params, timeout=20)
    except Exception as e:
        return [], f"odds request failed: {e}"
    if resp.status_code != 200:
        return [], f"Odds API {resp.status_code}: {resp.text[:120]}"
    return resp.json(), None


# Both Teams To Score lives on the per-event endpoint only, so it costs one
# call per fixture instead of one per league. Each call is
# [markets] x [regions] = 1 x len(ODDS_REGIONS) credits, so a 50-fixture
# Saturday is ~100 credits at "uk,eu" — fine on a 20k plan, and the 15-minute
# cache below means reloading the page inside that window is free.
#
# Set BTTS_REGIONS = "uk" to halve it. You would lose Pinnacle as the de-vig
# benchmark for BTTS (the UK average is used instead); the best price you are
# shown is a UK book either way.
BTTS_EVENT_URL = "https://api.the-odds-api.com/v4/sports/{key}/events/{eid}/odds/"
BTTS_REGIONS = None        # None = follow ODDS_REGIONS (defined further down)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_btts(sport_key: str, event_ids: tuple):
    """{event_id: event_dict} for the btts market, one request per fixture.

    A fixture no bookmaker prices yet is simply absent from the result —
    that is normal for small leagues and for games days away, and the caller
    falls back to the implied figure. Returns (by_id, notes).
    """
    by_id, failed = {}, []
    for eid in event_ids:
        try:
            resp = requests.get(
                BTTS_EVENT_URL.format(key=sport_key, eid=eid),
                params={"apiKey": require_api_key(),
                        "regions": BTTS_REGIONS or ODDS_REGIONS,
                        "markets": "btts", "oddsFormat": "decimal"},
                timeout=20)
        except Exception:
            failed.append(eid)
            continue
        if resp.status_code != 200:
            failed.append(eid)
            continue
        data = resp.json()
        if data.get("bookmakers"):
            by_id[eid] = data
    notes = []
    if failed:
        notes.append(f"BTTS price unavailable for {len(failed)} fixture(s) — "
                     "those fall back to the implied figure.")
    return by_id, notes


@st.cache_data(ttl=900, show_spinner=False)
def _load_fixtures_csv():
    """One download shared by every league. Previously this file was
    fetched once per league — 8 identical downloads per run, which was
    the main reason model-only mode felt slow.

    Doesn't assume the header is line 1 — football-data.co.uk's combined
    fixtures file has occasionally had stray content before the real
    header row, which pandas would otherwise happily parse as column
    names, silently producing a dataframe with no 'Div' column and no
    error. Searching for the real header line fixes that regardless of
    what (if anything) comes before it.

    Reads the committed snapshot first (see DATA_DIR at the top) since
    Streamlit Cloud's IP is blocked from fetching this directly.
    """
    snap = _read_snapshot("fixtures.csv")
    if snap is not None and "Div" in snap.columns:
        return snap

    resp = _get_with_retry(FIXTURES_URL, CSV_HEADERS)

    text = resp.content.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    header_idx = next(
        (i for i, line in enumerate(lines) if line.startswith("Div,Date")), None)
    if header_idx is None:
        raise ValueError(
            "couldn't find the expected 'Div,Date,...' header row anywhere "
            "in fixtures.csv — the file's format may have changed"
        )

    clean_text = "\n".join(lines[header_idx:])
    try:
        return pd.read_csv(io.StringIO(clean_text))
    except pd.errors.ParserError:
        return pd.read_csv(io.StringIO(clean_text), engine="python",
                            on_bad_lines="skip")


def fetch_upcoming_fixtures(div_code: str, target: date):
    """For leagues without odds (or every league in model-only mode),
    pull the fixture list so their games can still be forecast."""
    try:
        df = _load_fixtures_csv()
    except Exception as e:
        return [], f"couldn't load fixtures.csv: {e}"

    if "Div" not in df.columns:
        return [], (f"fixtures.csv missing expected 'Div' column — "
                     f"found instead: {list(df.columns)[:8]}")

    df = df[df["Div"] == div_code].copy()
    if df.empty:
        return [], None

    try:
        df["_date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce").dt.date
        df = df[df["_date"] == target]
    except Exception:
        return [], "couldn't parse dates in fixtures.csv"

    has_time = "Time" in df.columns
    out = []
    for r in df.itertuples():
        time_str = getattr(r, "Time", None) if has_time else None
        kickoff, started = _fixture_kickoff(target, time_str)
        out.append((r.HomeTeam, r.AwayTeam, kickoff, started))
    return out, None


def fetch_fixtures_for_league(league, cfg, target_date, known_teams):
    """Live fixture list first, the committed fixtures.csv snapshot second.
    Returns (fixtures, notes).

    The snapshot alone is not good enough: football-data's fixtures.csv is
    thin and irregularly updated (a Thursday refresh held just 12 rows),
    and the app can never see it fresher than the last refresh_data.py
    run — so on a matchday the app could say "No fixtures found" while
    games were on. The Odds API's events endpoint is current and works
    from Streamlit Cloud.
    """
    notes = []
    events_key = cfg.get("events_key") or cfg.get("odds_key")

    if events_key and _ODDS_KEY:
        events, err = fetch_events(events_key, _ODDS_KEY)
        if err:
            notes.append(f"{league}: {err} — falling back to fixtures.csv")
        else:
            raw = parse_events(events, target_date)
            if raw:
                matched, unmatched = match_fixture_names(
                    raw, known_teams, TEAM_NAME_MAPS.get(league))
                if unmatched:
                    notes.append(
                        f"{league}: no rating for {', '.join(unmatched)} — shown "
                        "with a provisional rating (⚠️). If one is only a "
                        "spelling variant, add it to TEAM_NAME_MAPS.")
                return matched, notes
            # No events that day — fall through; the CSV might still know better.

    csv_fixtures, err = fetch_upcoming_fixtures(cfg["data_code"], target_date)
    if err:
        notes.append(f"{league}: {err}")
    return csv_fixtures, notes


def _forecast_fixtures(league, model, fixtures):
    """Model-only forecast rows for a list of (home, away, kickoff, started).
    Shared by the automatic path and the manual-entry box."""
    missing = {t for fx in fixtures for t in (fx[0], fx[1])
               if t not in model["attack"]}
    if missing:
        model = seed_missing_teams(model, league, list(missing))
    seed_methods = model.get("seed_method", {})

    rows = []
    for home, away, kickoff, started in fixtures:
        if home not in model["attack"] or away not in model["attack"]:
            continue
        grid = score_matrix(home, away, model)
        markets = calibrate_markets(derive_markets(grid))
        rows.extend(_evaluate(
            f"{home} vs {away}", league, markets, {},
            seed_methods.get(home) or seed_methods.get(away),
            kickoff=kickoff, started=started))
    return rows


# ------------------------------------------------------------------- de-vig

# The benchmark for "what is the true probability" is ONE sharp book, de-vigged
# with Shin's method — not an average of soft books, and not multiplicative
# scaling (see devig.py). Bookmaker "pinnacle" sits in the Odds API's eu region,
# so ODDS_REGIONS asks for both. Each region you add multiplies the credits per
# call; set ODDS_REGIONS = "uk" to go back (the app then falls back to the
# average of the UK books).
ODDS_REGIONS = "uk,eu"
SHARP_BOOK = "pinnacle"
# Betting EXCHANGES are excluded outright. Their quoted price is before
# commission (roughly 2% on the football markets at Smarkets, Betfair and
# Matchbook), so they win a best-price comparison by not charging the margin
# up front, and the figure shown would flatter every card. On the first
# logged sweep — 343 prices, 49 fixtures — exchanges took 76% of the
# best-price slots, which is the distortion, not a coincidence.
EXCHANGES = {"betfair_ex_uk", "matchbook", "smarkets", "betdaq"}

# Traditional UK bookmakers, keys taken from The Odds API's own UK bookmaker
# table rather than guessed. (An earlier hand-written list had "bet365",
# "betuk", "spreadex", "10bet" and "livescorebet_uk", none of which are real
# keys in the uk region, and omitted betfred_uk and betano_uk entirely — so
# those books were silently never shopped.)
BETTABLE_BOOKS = {
    "sport888", "betano_uk", "betfair_sb_uk", "betfred_uk", "betvictor",
    "betway", "boylesports", "casumo", "coral", "grosvenor", "ladbrokes_uk",
    "leovegas", "livescorebet", "paddypower", "skybet", "unibet_uk",
    "virginbet", "williamhill",
}


def _quote(event, market_key, name_map, line=None):
    """One market's prices from every book, reduced to what the app needs.

    Returns None unless the market is priced, else a dict with
      outcome -> best price at a UK book, "_book" (who offers it),
      "_fair" (de-vigged probabilities in name_map order),
      "_bench" ("pinnacle" or "average of UK books").
    """
    order = list(name_map.values())
    books = {}                                   # book key -> {outcome: price}
    for bk in event.get("bookmakers", []):
        got = {}
        for mkt in bk.get("markets", []):
            if mkt["key"] != market_key:
                continue
            for o in mkt["outcomes"]:
                if line is not None and o.get("point") != line:
                    continue
                key = name_map.get(o["name"])
                if key:
                    got[key] = o["price"]
        if all(k in got for k in order):
            books[bk["key"]] = got
    if not books:
        return None

    # Exchanges never count, at any step. Small leagues are often priced by
    # nobody on the UK list, so fall back to any other non-exchange book
    # (its name is shown on the card) rather than showing no price at all.
    no_ex = {k: v for k, v in books.items() if k not in EXCHANGES}
    bettable = {k: v for k, v in no_ex.items()
                if k in BETTABLE_BOOKS and k != SHARP_BOOK}
    if not bettable:
        bettable = {k: v for k, v in no_ex.items() if k != SHARP_BOOK}
    if not bettable:                              # only the sharp book prices it
        bettable = {f"{k} (benchmark only)": v for k, v in no_ex.items()}
    if not bettable:                              # exchanges only — no price
        return None

    if SHARP_BOOK in books:
        fair = devig(*[books[SHARP_BOOK][k] for k in order])
        bench = "pinnacle"
    else:
        per_book = [devig(*[v[k] for k in order]) for v in bettable.values()]
        fair = [sum(p[i] for p in per_book) / len(per_book) for i in range(len(order))]
        bench = "average of UK books"

    out, who = {}, {}
    for k in order:
        book, price = max(((b, v[k]) for b, v in bettable.items()), key=lambda x: x[1])
        out[k], who[k] = price, book
    out["_book"], out["_fair"], out["_bench"] = who, fair, bench
    return out


def _sel_key(market, selection):
    """Row selection label -> the key used inside a _quote() dict."""
    if market == "1X2":
        return {"Home": "home", "Draw": "draw", "Away": "away"}.get(selection)
    if market == "BTTS":
        return selection.lower()          # "Yes"/"No" -> "yes"/"no"
    return "over" if selection.startswith("Over") else "under"


# ------------------------------------------------------------------ pipeline

@st.cache_data(ttl=900, show_spinner=False)
def fit_model_for_league(league_name: str, as_of_date: date = None):
    """Fits on last season in full, plus this season's completed games
    strictly before as_of_date.

    Added after results tracking showed goals running well above what a
    last-season-only fit expected (BTTS/Over picks underconfident, Under
    picks overconfident across most leagues) — this was previously fitting
    on last season ONLY, with no way to pick up this season's actual form
    as it happens, even though the Results page's backtest already did
    this blending. Live picks were silently stuck a full season behind.
    """
    reference_date = as_of_date or datetime.now(UK_TZ).date()
    cfg = LEAGUES[league_name]

    # Snapshot first — see DATA_DIR note at the top of this file.
    df = _read_snapshot(f"{SEASON}_{cfg['data_code']}.csv")
    if df is None:
        df = _fetch_csv(data_url(league_name))

    frames = [df]
    this_season = None
    if as_of_date is not None:
        current = _read_current_season_snapshot(cfg["data_code"], as_of_date)
        if current is None:
            current, _ = _load_current_season_results(cfg["data_code"], as_of_date)
        if current is not None:
            this_season = current[(current["_date"] < as_of_date)
                                  & current["FTHG"].notna() & current["FTAG"].notna()]
            frames.append(this_season)

    # Rows carry age (time-decay) and shot-implied goals — see shot_goals.py.
    fixtures = build_fit_rows(frames, reference_date)

    teams = sorted({t for fx in fixtures for t in (fx[0], fx[1])})
    model = fit_league(fixtures, teams)
    # Scoring level of THIS season (the fit blends in last season's, which lags
    # when scoring changes — see apply_level_correction).
    if this_season is not None and len(this_season):
        model = apply_level_correction(model, list(zip(
            this_season.HomeTeam, this_season.AwayTeam,
            this_season.FTHG.astype(int), this_season.FTAG.astype(int))))
    return model


ELO_FLAG = "Club-Elo model, not backtested"
CROSS_FLAG = "Cross-league model (market-anchored), not backtested"
# Flags that mean "this is a model, just not a tested one" — as opposed to
# the original meaning of `seeded`, which was "this team has a guessed rating".
MODEL_FLAGS = (ELO_FLAG, CROSS_FLAG)


def _evaluate(fixture, league, markets, odds_data, seeded, kickoff=None, started=False):
    """Turns one fixture's model output + market odds into pick rows."""
    rows = []

    def add(market, selection, model_prob, market_prob=None, odds=None, q=None):
        if market_prob is None:
            tier, edge = "forecast", None
            # A guessed rating used to look identical to a fitted one here;
            # the seeded check below only ever ran when odds existed.
            if seeded in MODEL_FLAGS:
                reason = f"{seeded} — no bookmaker price for this market"
            else:
                reason = (f"No odds, and a provisional rating — {seeded}" if seeded
                          else "No odds available — model forecast only")
        else:
            edge = model_prob - market_prob
            status, reason = check_plausibility(model_prob, market_prob, edge)
            if seeded:
                tier = "verify"
                if seeded == CROSS_FLAG and market == "1X2":
                    # The anchored grid is SOLVED to reproduce the market's
                    # home:away split, so a 1X2 "edge" here is only our draw
                    # rate disagreeing — never a view on who wins.
                    reason = (f"{CROSS_FLAG} — who wins is taken FROM the market, "
                              "so only the draw differs")
                elif seeded in MODEL_FLAGS:
                    reason = f"{seeded} — compare with the bookmaker price"
                else:
                    reason = f"Provisionally-seeded team — {seeded}"
            elif market not in TIERED_MARKETS:
                tier = "verify"
                sep = "" if not reason or reason.rstrip()[-1] in ".!?" else "."
                reason = f"{reason.rstrip()}{sep} {UNTIERED_REASON[market]}".strip()
            else:
                band = "O/U 2.5" if market.startswith("O/U") else market
                tier = classify(band, edge) if status == "ok" else "verify"
        rows.append({
            "league": league, "fixture": fixture, "market": market,
            "selection": selection, "model_prob": model_prob,
            "market_prob": market_prob, "odds": odds, "edge": edge,
            "tier": tier, "reason": reason,
            "kickoff": kickoff, "started": started,
            "seeded": bool(seeded), "prob_source": "model",
            "benchmark": q["_bench"] if q else None,
            "book": q["_book"].get(_sel_key(market, selection)) if q else None,
        })

    m = markets["1X2"]
    h2h = odds_data.get("h2h")
    if h2h:
        p = h2h["_fair"]
        add("1X2", "Home", m["home"], p[0], h2h["home"], h2h)
        add("1X2", "Draw", m["draw"], p[1], h2h["draw"], h2h)
        add("1X2", "Away", m["away"], p[2], h2h["away"], h2h)
    else:
        add("1X2", "Home", m["home"])
        add("1X2", "Draw", m["draw"])
        add("1X2", "Away", m["away"])

    for line in (1.5, 2.5):
        key = f"O/U {line}"
        ou = markets[key]
        odds = odds_data.get(f"totals_{line}")
        if odds:
            p = odds["_fair"]
            add(key, f"Over {line}", ou["over"], p[0], odds["over"], odds)
            add(key, f"Under {line}", ou["under"], p[1], odds["under"], odds)
        else:
            add(key, f"Over {line}", ou["over"])
            add(key, f"Under {line}", ou["under"])

    # The bulk odds feed carries no BTTS price (see fetch_odds), but the 1X2
    # and Over 2.5 prices between them pin down both teams' goal rates, so the
    # market's OWN view of BTTS can be solved out of them. That gives the model
    # something to be compared against instead of standing alone.
    #
    # It is a derived number, not a price you can bet at, and on 804 domestic
    # games the implied figure beat the model (log loss 0.676 vs 0.682 — and
    # the model was no better than simply predicting the average). So these
    # rows are never green: the comparison is for information, not a tip.
    b = markets["BTTS"]
    btts_q = odds_data.get("btts")
    t25 = odds_data.get("totals_2.5")
    implied = None
    if h2h and t25:
        try:
            implied = implied_btts(h2h["_fair"][0], h2h["_fair"][1], t25["_fair"][0])
        except Exception:
            implied = None

    if btts_q:
        # A real, bettable price (fetch_btts). The gap is still capped at
        # "check" rather than going green: on 804 backtested games the model's
        # BTTS was no better than predicting the league average, so a big
        # disagreement here is far more likely to be model noise than value.
        # The price earns its credits by showing WHERE to bet and by giving
        # CLV something to measure, not by being a tip.
        # If BTTS ever earns its keep in a backtest, add it to
        # TIERED_MARKETS and the normal traffic lights take over.
        fair = btts_q["_fair"]
        for sel, key, mp, fp in (("Yes", "yes", b["yes"], fair[0]),
                                 ("No", "no", b["no"], fair[1])):
            tier = ("verify" if "BTTS" not in TIERED_MARKETS
                    else classify("BTTS", mp - fp))
            rows.append({
                "league": league, "fixture": fixture, "market": "BTTS",
                "selection": sel, "model_prob": mp, "market_prob": fp,
                "odds": btts_q[key], "edge": mp - fp, "tier": tier,
                "reason": (f"Best BTTS price {btts_q[key]:.2f} at "
                           f"{btts_q['_book'].get(key)}, against the de-vigged "
                           f"{btts_q['_bench']} price. The model's BTTS has not "
                           "beaten the league average in testing, so shop the "
                           "price — don't treat the gap as value."),
                "kickoff": kickoff, "started": started,
                "seeded": bool(seeded), "prob_source": "model",
                "benchmark": btts_q["_bench"], "book": btts_q["_book"].get(key),
            })
    elif implied is not None:
        for sel, mp, ip in (("Yes", b["yes"], implied), ("No", b["no"], 1 - implied)):
            rows.append({
                "league": league, "fixture": fixture, "market": "BTTS",
                "selection": sel, "model_prob": mp, "market_prob": ip,
                "odds": None, "edge": mp - ip, "tier": "verify",
                "reason": ("Model vs the BTTS probability implied by the 1X2 and "
                           "Over 2.5 prices — there is no BTTS price in the feed, "
                           "and on past games the implied figure was the better "
                           "forecast, so treat a gap as a flag to check, not value."),
                "kickoff": kickoff, "started": started,
                "seeded": bool(seeded), "prob_source": "model",
                "benchmark": h2h.get("_bench"), "book": None,
            })
    else:
        add("BTTS", "Yes", b["yes"])
        add("BTTS", "No", b["no"])

    return rows


@st.cache_data(ttl=900, show_spinner=False)
def run_all(target_date: date, model_only: bool = False):
    """Returns (rows_df, notes). One row per selection per fixture.

    model_only=True skips the odds API completely and forecasts every
    league from fixtures.csv — no edges, no tiers, just probabilities.
    """
    all_rows, notes = [], []

    for league, cfg in LEAGUES.items():
        if cfg.get("market_only"):
            if model_only:
                continue      # these need bookmaker prices, which this mode ignores
            m_rows, m_notes = _market_only_league(league, cfg, target_date)
            all_rows.extend(m_rows)
            notes.extend(m_notes)
            continue

        try:
            model = fit_model_for_league(league, target_date)
        except Exception as e:
            notes.append(f"{league}: couldn't fit model ({e})")
            continue

        if cfg["has_odds"] and not model_only:
            events, err = fetch_odds(cfg["odds_key"])
            if err:
                notes.append(f"{league}: {err}")
                continue

            events = [e for e in events if _event_date(e) == target_date]
            if not events:
                continue

            # One extra call per fixture, for the one market the bulk
            # endpoint will not serve. Done after the date filter so we only
            # pay for games actually being shown.
            btts_by_id, btts_notes = fetch_btts(
                cfg["odds_key"], tuple(e["id"] for e in events if e.get("id")))
            notes.extend(f"{league}: {n}" for n in btts_notes)

            missing = set()
            for e in events:
                for side in ("home_team", "away_team"):
                    t = normalise_name(league, e[side])
                    if t not in model["attack"]:
                        missing.add(t)
            if missing:
                model = seed_missing_teams(model, league, list(missing))

            seed_methods = model.get("seed_method", {})
            for e in events:
                home = normalise_name(league, e["home_team"])
                away = normalise_name(league, e["away_team"])
                if home not in model["attack"] or away not in model["attack"]:
                    continue
                seeded = seed_methods.get(home) or seed_methods.get(away)
                kickoff, started = _event_kickoff(e)
                grid = score_matrix(home, away, model)
                markets = calibrate_markets(derive_markets(grid))

                odds_data = {
                    "h2h": _quote(e, "h2h", {
                        e["home_team"]: "home", "Draw": "draw", e["away_team"]: "away"}),
                }
                for line in (1.5, 2.5):
                    odds_data[f"totals_{line}"] = _quote(
                        e, "totals", {"Over": "over", "Under": "under"}, line=line)
                bev = btts_by_id.get(e.get("id"))
                odds_data["btts"] = _quote(
                    bev, "btts", {"Yes": "yes", "No": "no"}) if bev else None

                all_rows.extend(_evaluate(
                    f"{home} vs {away}", league, markets, odds_data, seeded,
                    kickoff=kickoff, started=started))
        else:
            fixtures, fnotes = fetch_fixtures_for_league(
                league, cfg, target_date, set(model["attack"]))
            notes.extend(fnotes)
            if not fixtures:
                continue
            all_rows.extend(_forecast_fixtures(league, model, fixtures))

    return pd.DataFrame(all_rows), notes


# ------------------------------------------------- market-only competitions
#
# UEFA club competitions and the Nations League have no model (see
# league_config.py for why). These rows carry the bookmakers' own de-vigged
# probabilities, tagged prob_source="market" so every page can label them
# honestly instead of calling them "Model %".

def _market_rows(fixture, league, odds_data, kickoff, started):
    rows = []

    def add(market, selection, prob, odds, q=None):
        rows.append({
            "league": league, "fixture": fixture, "market": market,
            "selection": selection,
            "model_prob": prob,          # field reused so ranking/sorting just works
            "market_prob": prob, "odds": odds, "edge": None,
            "tier": "market",
            "reason": "Bookmaker-implied probability — no model for this competition",
            "kickoff": kickoff, "started": started,
            "seeded": False, "prob_source": "market",
            "benchmark": q["_bench"] if q else None,
            "book": q["_book"].get(_sel_key(market, selection)) if q and odds else None,
        })

    h2h = odds_data.get("h2h")
    if h2h:
        p = h2h["_fair"]
        add("1X2", "Home", p[0], h2h["home"], h2h)
        add("1X2", "Draw", p[1], h2h["draw"], h2h)
        add("1X2", "Away", p[2], h2h["away"], h2h)
    for line in (1.5, 2.5):
        t = odds_data.get(f"totals_{line}")
        if t:
            p = t["_fair"]
            add(f"O/U {line}", f"Over {line}", p[0], t["over"], t)
            add(f"O/U {line}", f"Under {line}", p[1], t["under"], t)

    # A real BTTS price when fetch_btts got one, otherwise the figure implied
    # by 1X2 + Over/Under 2.5. Either way there is no model behind these rows,
    # so they stay prob_source="market" with no edge.
    btts_q = odds_data.get("btts")
    if btts_q:
        for sel, key, fp in (("Yes", "yes", btts_q["_fair"][0]),
                             ("No", "no", btts_q["_fair"][1])):
            add("BTTS", sel, fp, btts_q[key], btts_q)
            rows[-1]["reason"] = (
                f"Bookmakers' own BTTS price, de-vigged ({btts_q['_bench']}). "
                f"Best available {btts_q[key]:.2f} at {btts_q['_book'].get(key)}. "
                "No model behind this competition.")
        return rows

    t25 = odds_data.get("totals_2.5")
    if h2h and t25:
        ph, po = h2h["_fair"], t25["_fair"]
        b = implied_btts(ph[0], ph[1], po[0])
        if b is not None:
            for sel, prob in (("Yes", b), ("No", 1 - b)):
                add("BTTS", sel, prob, None)
                rows[-1]["reason"] = ("Implied from the bookmakers' 1X2 and Over/Under "
                                      "2.5 prices — there is no BTTS price, and no model")
    return rows


@st.cache_data(ttl=900, show_spinner=False)
def cross_league_profiles(target_date):
    """Goal-rate profiles for every club the app holds results for — the nine
    modelled leagues plus the reference leagues in league_config. Cached
    because it fits ~20 leagues."""
    return build_profiles(target_date, DATA_DIR, fit_modelled=fit_model_for_league)


def _all_aliases():
    """Every Odds-API -> football-data spelling the app already knows, pooled
    across leagues, so "Paris Saint Germain" finds "Paris SG" in a UEFA game."""
    pooled = {}
    for mapping in TEAM_NAME_MAPS.values():
        pooled.update(mapping)
    return pooled


def _profile_matcher(name, profiles):
    return match_team(name, [k for k, v in profiles.items() if v], _all_aliases())


def _market_only_league(league, cfg, target_date):
    """Returns (rows, notes) for a competition with no model."""
    notes = []

    # The events endpoint is free; the odds endpoint costs credits. Check
    # for games first so a day with none (most days, for UEFA) spends nothing.
    if _ODDS_KEY:
        ev, err = fetch_events(cfg["odds_key"], _ODDS_KEY)
        if not err and not parse_events(ev, target_date):
            return [], notes

    events, err = fetch_odds(cfg["odds_key"])
    if err:
        return [], [f"{league}: {err}"]

    rows = []
    elo_map = load_elo(target_date) if cfg.get("elo_model") else None
    unmatched = set()
    no_profile = set()
    fell_back = 0          # fixtures that got no model at all

    # Cross-league model first (cross_league.py): a real model read built from
    # each club's domestic scoring, anchored on the market's 1X2. Falls through
    # to ClubElo, then to bookmaker prices alone, whenever a club isn't covered.
    profiles = {}
    if cfg.get("cross_league", True):
        try:
            profiles, pnotes = cross_league_profiles(target_date)
            notes.extend(f"{league}: {n}" for n in pnotes if "no data file" not in n)
        except Exception as e:
            notes.append(f"{league}: cross-league profiles unavailable ({type(e).__name__})")
    today_events = [e for e in events if _event_date(e) == target_date]
    btts_by_id, btts_notes = fetch_btts(
        cfg["odds_key"], tuple(e["id"] for e in today_events if e.get("id")))
    notes.extend(f"{league}: {n}" for n in btts_notes)

    for e in today_events:
        kickoff, started = _event_kickoff(e)
        odds_data = {"h2h": _quote(e, "h2h", {
            e["home_team"]: "home", "Draw": "draw", e["away_team"]: "away"})}
        for line in (1.5, 2.5):
            odds_data[f"totals_{line}"] = _quote(
                e, "totals", {"Over": "over", "Under": "under"}, line=line)
        bev = btts_by_id.get(e.get("id"))
        odds_data["btts"] = _quote(
            bev, "btts", {"Yes": "yes", "No": "no"}) if bev else None
        fixture = f"{e['home_team']} vs {e['away_team']}"

        h2h = odds_data.get("h2h")
        if profiles and h2h:
            p_home, _ = find_profile(e["home_team"], profiles, _profile_matcher)
            p_away, _ = find_profile(e["away_team"], profiles, _profile_matcher)
            if p_home and p_away:
                fair = h2h["_fair"]
                grid = anchored_grid(p_home, p_away, fair[0], fair[2])
                if grid is not None:
                    markets = calibrate_markets(derive_markets(grid))
                    rows.extend(_evaluate(fixture, league, markets, odds_data,
                                          CROSS_FLAG, kickoff=kickoff, started=started))
                    continue
            no_profile.update(n for n, v in ((e["home_team"], p_home),
                                             (e["away_team"], p_away)) if v is None)

        if elo_map:
            elo_h, _ = find_elo(e["home_team"], elo_map)
            elo_a, _ = find_elo(e["away_team"], elo_map)
            if elo_h is not None and elo_a is not None:
                grid = elo_score_grid(elo_h, elo_a, cfg.get("avg_goals", 2.8))
                markets = calibrate_markets(derive_markets(grid))
                rows.extend(_evaluate(fixture, league, markets, odds_data,
                                      ELO_FLAG, kickoff=kickoff, started=started))
                continue
            unmatched.update(n for n, v in ((e["home_team"], elo_h),
                                            (e["away_team"], elo_a)) if v is None)
        fell_back += 1
        rows.extend(_market_rows(fixture, league, odds_data, kickoff, started))

    # One short line, not a wall. These are coverage facts, not faults: some
    # countries have no published results file anywhere, so those games will
    # always be market-only. Naming every club every night was noise.
    if fell_back:
        clubs = sorted(no_profile)
        shown = ", ".join(clubs[:3])
        more = f" and {len(clubs) - 3} others" if len(clubs) > 3 else ""
        notes.append(f"{league}: {fell_back} game(s) priced by the bookmakers only — "
                     f"no league data for {shown}{more}.")
        if unmatched:
            notes.append(f"{league}: no rating found for {', '.join(sorted(unmatched))} — "
                         "those games show bookmaker prices only.")
    return rows, notes


# ------------------------------------------------------- manual fixture entry
#
# A guaranteed fallback for when no data source has a game — a division the
# app doesn't know, a fixture list that's late, or a source that's blocked.
# Type the games in and the model forecasts them like any other.

def forecast_manual_fixtures(league, text, target_date):
    """Typed fixtures -> (rows_df, notes). Team names are matched to the
    names the model knows; anything unmatched is kept as typed and gets a
    provisional rating, clearly marked."""
    pairs, bad = parse_fixture_lines(text)
    notes = [f"Couldn't read '{b}' — use the form 'Home v Away'." for b in bad]
    if not pairs:
        return pd.DataFrame(), notes

    try:
        model = fit_model_for_league(league, target_date)
    except Exception as e:
        return pd.DataFrame(), notes + [f"{league}: couldn't fit model ({e})"]

    raw = []
    for home, away, ko in pairs:
        kickoff, started = _fixture_kickoff(target_date, ko)
        raw.append((home, away, kickoff, started))

    matched, unmatched = match_fixture_names(
        raw, set(model["attack"]), TEAM_NAME_MAPS.get(league))
    if unmatched:
        notes.append(
            f"{league}: no rating for {', '.join(unmatched)} — given a "
            "provisional rating (⚠️). Check the spelling if that's a "
            "club the model should already know.")

    rows = _forecast_fixtures(league, model, matched)
    return pd.DataFrame(rows), notes


def add_manual_fixtures(league, text, target_date):
    st.session_state.setdefault("manual_fixtures", []).append(
        {"league": league, "text": text, "date": target_date})


def clear_manual_fixtures(target_date):
    st.session_state["manual_fixtures"] = [
        e for e in st.session_state.get("manual_fixtures", [])
        if e["date"] != target_date]


def manual_rows_for(target_date):
    """Forecasts every fixture entered by hand for this date, across
    leagues. Returns (rows_df, notes)."""
    frames, notes = [], []
    for entry in st.session_state.get("manual_fixtures", []):
        if entry["date"] != target_date:
            continue
        df, n = forecast_manual_fixtures(entry["league"], entry["text"], target_date)
        notes.extend(n)
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame(), notes
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates(
        subset=["league", "fixture", "market", "selection"]), notes


# ------------------------------------------------------------- acca builder

def build_acca(rows: pd.DataFrame, leagues: list[str], market: str,
                min_legs=5, max_legs=6, exclude_fixtures=None,
                allow_forecast=False):
    """Picks the highest-confidence qualifying legs for one market within
    one group of leagues. Never reuses a fixture within the acca, and
    skips any fixture already used by another acca in the same group."""
    exclude_fixtures = exclude_fixtures or set()

    # BTTS has no market price (see fetch_odds), so its rows are tier
    # "forecast". Allow those for BTTS only, clearly flagged downstream as
    # model-confidence picks rather than edge-backed ones.
    # BTTS never has a market price on the bulk endpoint; in model-only mode
    # nothing does. Either way those rows are tier "forecast" — allow them,
    # flagged downstream as model-confidence picks rather than edge-backed.
    allowed_tiers = ["green", "amber"]
    if allow_forecast or market == "BTTS":
        allowed_tiers.append("forecast")

    pool = rows[
        (rows["league"].isin(leagues))
        & (rows["market"] == market)
        & (rows["tier"].isin(allowed_tiers))
        & (~rows["fixture"].isin(exclude_fixtures))
    ].copy()

    if pool.empty:
        return None

    pool = pool.sort_values("model_prob", ascending=False)

    legs, used = [], set()
    for _, r in pool.iterrows():
        if r["fixture"] in used:
            continue
        legs.append(r)
        used.add(r["fixture"])
        if len(legs) == max_legs:
            break

    if len(legs) < min_legs:
        return {"legs": legs, "short": True, "used": used} if legs else None

    combined_odds = 1.0
    combined_prob = 1.0
    have_odds = True
    for r in legs:
        if r["odds"] and pd.notna(r["odds"]):
            combined_odds *= float(r["odds"])
        else:
            have_odds = False
        combined_prob *= float(r["model_prob"])

    return {"legs": legs, "short": False, "used": used,
            "combined_odds": combined_odds if have_odds else None,
            "combined_prob": combined_prob}
