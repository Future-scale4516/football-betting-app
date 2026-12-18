"""
Logs the bookmaker prices the app is showing right now, so they can later be
compared with the closing prices (closing-line value, CLV).

Normally this runs itself: .github/workflows/log-odds.yml fires every three
hours and commits data/odds_log.csv. Run it by hand only to test or backfill:

    python3 log_odds.py            # today + next 2 days
    python3 log_odds.py 4          # today + next 4 days
    python3 log_odds.py 3 --force  # sweep even if the gate says skip

WHY CLV AND NOT ROI: detecting a +3% ROI edge needs roughly 4,300 bets.
Detecting a +1% average CLV needs 60-150, because CLV per bet varies far less
than a win/lose result does. CLV is the only measurement that can tell you
whether this works on a timescale that matters.

TWO SNAPSHOTS PER FIXTURE IS THE POINT. clv_report compares the EARLIEST
logged price against the close, so a fixture needs one early row and one taken
near kickoff. The gate below (should_sweep) spends credits only when one of
those is actually due: it reads kickoff times from the free /events endpoint
first, and exits without a paid call when nothing is needed.

Appends; the same price logged twice in one run is not duplicated.
"""
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import pandas as pd

LOG = Path(__file__).parent / "data" / "odds_log.csv"
COLS = ["logged_at", "match_date", "league", "fixture", "market",
        "selection", "logged_odds", "market_prob", "model_prob", "kickoff",
        "benchmark", "book", "prob_source"]

# Gate settings. A full sweep costs roughly 44 credits for the bulk odds calls
# plus 2 per fixture for BTTS, so ~150 on a busy Saturday. These keep that to
# about two or three sweeps a day instead of eight.
MIN_GAP_HOURS = 5.0        # never sweep twice inside this
CLOSE_WINDOW_HOURS = 4.0   # a kickoff this soon is worth a closing snapshot
DAILY_GAP_HOURS = 20.0     # otherwise sweep about once a day while fixtures exist


def preflight():
    """Free call (costs no credits): is the key accepted and how many credits
    are left? Prints the answer so a failed run says WHY. Returns True to go on."""
    import requests
    from env_config import ODDS_API_KEY
    if not ODDS_API_KEY:
        import os
        if os.getenv("GITHUB_ACTIONS"):
            # Streamlit Cloud's secrets and GitHub Actions' secrets are
            # different stores. Having the key in the app does not put it here.
            print("✗ No Odds API key in this workflow. The repo needs a secret "
                  "named exactly ODDS_API_KEY:\n"
                  "   GitHub → the repo → Settings → Secrets and variables → "
                  "Actions → New repository secret.\n"
                  "   (The key you set in Streamlit Cloud's secrets is a "
                  "separate store and is not visible here.)")
        else:
            print("✗ No Odds API key found. Put ODDS_API_KEY=... in the .env "
                  "file in this folder.")
        return False
    try:
        r = requests.get("https://api.the-odds-api.com/v4/sports/",
                         params={"apiKey": ODDS_API_KEY}, timeout=20)
    except Exception as e:
        print(f"✗ Couldn't reach the Odds API: {e}")
        return False
    left, used = r.headers.get("x-requests-remaining"), r.headers.get("x-requests-used")
    if r.status_code == 401:
        print("✗ The Odds API rejected the key (401). Check .env — is it the NEW key?")
        return False
    if r.status_code == 429 or (left is not None and float(left) <= 0):
        print("✗ Out of Odds API credits (usage limit reached). Credits come back when "
              "your plan renews; or set ODDS_REGIONS = \"uk\" in football_core.py to use half as many.")
        return False
    if r.status_code != 200:
        print(f"✗ Odds API returned {r.status_code}: {r.text[:150]}")
        return False
    print(f"✓ Odds API key OK — {left} credits left ({used} used this period).")
    if left is not None and float(left) < 150:
        print("  ⚠ Fewer than 150 left: one 3-day run can use that many. Try: python3 log_odds.py 1")
    return True


def should_sweep(days, path=LOG, now=None):
    """(bool, reason). Uses only the free /events endpoint, so deciding NOT to
    sweep costs nothing."""
    from datetime import datetime as _dt
    from league_config import LEAGUES
    from fixtures_source import fetch_events
    from env_config import ODDS_API_KEY

    now = now or datetime.now(timezone.utc)
    kickoffs = []
    for cfg in LEAGUES.values():
        key = cfg.get("odds_key") or cfg.get("events_key")
        if not key:
            continue
        events, err = fetch_events(key, ODDS_API_KEY)
        if err or not events:
            continue
        for e in events:
            try:
                ko = _dt.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
            except (KeyError, ValueError):
                continue
            if now <= ko <= now + timedelta(days=days):
                kickoffs.append(ko)

    if not kickoffs:
        return False, "no fixtures in the window"

    last = None
    if path.exists():
        try:
            prev = pd.read_csv(path)
            if len(prev):
                last = pd.to_datetime(prev.logged_at).max()
                last = last.tz_localize(timezone.utc) if last.tzinfo is None else last
        except Exception:
            last = None
    if last is None:
        return True, f"nothing logged yet, {len(kickoffs)} fixture(s) ahead"

    gap = (now - last).total_seconds() / 3600
    if gap < MIN_GAP_HOURS:
        return False, f"last sweep {gap:.1f}h ago (minimum gap {MIN_GAP_HOURS}h)"

    soon = [k for k in kickoffs
            if (k - now).total_seconds() / 3600 <= CLOSE_WINDOW_HOURS]
    if soon:
        return True, f"{len(soon)} fixture(s) kick off within {CLOSE_WINDOW_HOURS}h"
    if gap >= DAILY_GAP_HOURS:
        return True, f"last sweep {gap:.1f}h ago, {len(kickoffs)} fixture(s) ahead"
    return False, (f"last sweep {gap:.1f}h ago, nothing kicking off within "
                   f"{CLOSE_WINDOW_HOURS}h")


def collect(run_all, days):
    seen = set()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    out = []
    for i in range(days):
        d = date.today() + timedelta(days=i)
        rows, notes = run_all(d, model_only=False)
        for n in notes or []:
            if n not in seen:
                seen.add(n)
                print(f"  note ({d}): {n}")
        if rows is None or rows.empty:
            continue
        # Every priced selection, including the market-only UEFA rows — you
        # can bet those too, and prob_source below says which is which.
        r = rows[rows["odds"].notna()]
        for x in r.itertuples():
            out.append([now, d.isoformat(), x.league, x.fixture, x.market,
                        x.selection, x.odds, x.market_prob, x.model_prob,
                        str(x.kickoff) if x.kickoff is not None else "",
                        getattr(x, "benchmark", None), getattr(x, "book", None),
                        getattr(x, "prob_source", None)])
    return pd.DataFrame(out, columns=COLS)


def append(new, path=LOG):
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old, new], ignore_index=True)
        new = new.drop_duplicates(
            ["logged_at", "match_date", "fixture", "market", "selection"])
    new.to_csv(path, index=False)
    return len(new)


if __name__ == "__main__":
    force = "--force" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    days = int(args[0]) if args else 3

    if not preflight():
        raise SystemExit(1)

    go, why = should_sweep(days)
    print(("→ sweeping: " if go else "→ skipping: ") + why)
    if not go and not force:
        raise SystemExit(0)

    from football_core import run_all
    df = collect(run_all, days)
    if df.empty:
        print("No priced selections found — nothing logged. Read the 'note' lines above for why "
              "(no games that day, an API error, or no team ratings).")
    else:
        total = append(df)
        print(f"Logged {len(df)} prices across {df.fixture.nunique()} fixtures "
              f"({total} rows in {LOG}).")
