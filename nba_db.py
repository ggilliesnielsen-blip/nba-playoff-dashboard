#/Users/graysongilliesnielsen/Desktop/code/NBA_Analysis/nba_env/bin/python nba_db.py
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from nba_api.stats.endpoints import LeagueDashTeamStats, LeagueStandingsV3
from sklearn.linear_model import LogisticRegression

CURRENT_SEASON = "2026-27"
PAST_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
CANDIDATE_FEATURES = ["WIN_PCT", "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE", "TS_PCT"]
FULL_SEASON_GAMES = 82.0
TORONTO_TZ = ZoneInfo("America/Toronto")

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / "playoff_probabilities.json"
HIST_CACHE_PATH = BASE_DIR / "historical_seasons.csv"

NBA_HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
}


def fetch_with_retry(fetch_fn, label: str, retries: int = 4, delay: float = 3.0) -> pd.DataFrame:
    """Call an nba_api endpoint factory with retries and backoff."""
    for attempt in range(1, retries + 1):
        try:
            df = fetch_fn().get_data_frames()[0]
            time.sleep(1.0)
            return df
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed fetching {label} after {retries} attempts") from exc
            wait_time = delay * attempt
            print(f"Retry {attempt}/{retries} for {label} ({exc}); waiting {wait_time:.1f}s...", flush=True)
            time.sleep(wait_time)
    raise RuntimeError(f"Unreachable state for {label}")


def fetch_season_data(season: str) -> pd.DataFrame:
    """Fetch advanced team stats and standings for a single regular season."""
    print(f"Fetching {season} stats and standings...", flush=True)

    adv_df = fetch_with_retry(
        lambda: LeagueDashTeamStats(
            league_id_nullable="00",
            season=season,
            season_type_all_star="Regular Season",
            measure_type_detailed_defense="Advanced",
            per_mode_detailed="PerGame",
            headers=NBA_HEADERS,
            timeout=60,
        ),
        label=f"{season} LeagueDashTeamStats",
    )

    standings_df = fetch_with_retry(
        lambda: LeagueStandingsV3(
            league_id="00",
            season=season,
            season_type="Regular Season",
            headers=NBA_HEADERS,
            timeout=60,
        ),
        label=f"{season} LeagueStandingsV3",
    )

    standings_slim = standings_df[
        ["TeamID", "Conference", "PlayoffRank", "TeamCity", "TeamName", "WINS", "LOSSES"]
    ].copy()

    merged = pd.merge(standings_slim, adv_df, left_on="TeamID", right_on="TEAM_ID", how="inner")
    merged["SEASON"] = season
    merged["WINS"] = pd.to_numeric(merged["WINS"], errors="coerce").fillna(0).astype(int)
    merged["LOSSES"] = pd.to_numeric(merged["LOSSES"], errors="coerce").fillna(0).astype(int)
    merged["PlayoffRank"] = pd.to_numeric(merged["PlayoffRank"], errors="coerce").fillna(99).astype(int)

    if "GP" in merged.columns:
        merged["GAMES_PLAYED"] = pd.to_numeric(merged["GP"], errors="coerce").fillna(
            merged["WINS"] + merged["LOSSES"]
        )
    else:
        merged["GAMES_PLAYED"] = merged["WINS"] + merged["LOSSES"]

    total_games = merged["WINS"] + merged["LOSSES"]
    merged["WIN_PCT"] = np.where(total_games > 0, merged["WINS"] / total_games, 0.0)
    merged["MADE_PLAYOFFS"] = (merged["PlayoffRank"] <= 8).astype(int)
    return merged


def load_historical_data() -> pd.DataFrame:
    """Load cached historical season data if available, otherwise fetch and cache it."""
    if HIST_CACHE_PATH.exists():
        print(f"Loading cached historical data from {HIST_CACHE_PATH.name}...", flush=True)
        return pd.read_csv(HIST_CACHE_PATH)

    hist_df = pd.concat([fetch_season_data(s) for s in PAST_SEASONS], ignore_index=True)
    hist_df.to_csv(HIST_CACHE_PATH, index=False)
    print(f"Saved historical cache to {HIST_CACHE_PATH.name}", flush=True)
    return hist_df


def compute_gp_weight(games_played: pd.Series) -> pd.Series:
    """Scale sample-size weight between 0 and 1 relative to an 82-game season."""
    return np.clip(games_played / FULL_SEASON_GAMES, 0.0, 1.0)


def to_adjusted_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    means: pd.Series,
    stds: pd.Series,
    gp_weight: pd.Series,
) -> pd.DataFrame:
    """Standardize features against the 5-season baseline and apply games-played damping."""
    z = (df[feature_cols] - means) / stds
    if "DEF_RATING" in z.columns:
        z["DEF_RATING"] = -z["DEF_RATING"]
    return z.mul(gp_weight, axis=0)


def rank_conference(df: pd.DataFrame, conf_name: str) -> pd.DataFrame:
    """Filter to one conference and rank by live wins/losses."""
    conf_df = df[df["Conference"] == conf_name].copy()
    conf_df = conf_df.sort_values(
        by=["WINS", "LOSSES", "WIN_PCT", "PlayoffRank"],
        ascending=[False, True, False, True],
    ).reset_index(drop=True)
    conf_df["CONF_RANK"] = conf_df.index + 1
    conf_df["TEAM_FULL_NAME"] = conf_df["TeamCity"].str.strip() + " " + conf_df["TeamName"].str.strip()
    conf_df["RECORD"] = conf_df["WINS"].astype(str) + "-" + conf_df["LOSSES"].astype(str)
    return conf_df


def main() -> None:
    hist_df = load_historical_data()
    curr_df = fetch_season_data(CURRENT_SEASON)

    feature_cols = [
        col for col in CANDIDATE_FEATURES if col in hist_df.columns and col in curr_df.columns
    ]
    if not feature_cols:
        raise RuntimeError("No matching feature columns found in fetched data.")

    for col in feature_cols:
        hist_df[col] = pd.to_numeric(hist_df[col], errors="coerce")
        curr_df[col] = pd.to_numeric(curr_df[col], errors="coerce")

    means = hist_df[feature_cols].mean()
    stds = hist_df[feature_cols].std().replace(0, 1)

    hist_weight = compute_gp_weight(hist_df["GAMES_PLAYED"])
    curr_weight = compute_gp_weight(curr_df["GAMES_PLAYED"])

    x_hist_adj = to_adjusted_features(hist_df, feature_cols, means, stds, hist_weight)
    x_curr_adj = to_adjusted_features(curr_df, feature_cols, means, stds, curr_weight)

    model = LogisticRegression(max_iter=1000)
    model.fit(x_hist_adj, hist_df["MADE_PLAYOFFS"])

    curr_df["MAKES_PLAYOFFS_PCT"] = np.round(model.predict_proba(x_curr_adj)[:, 1] * 100, 1)

    east_df = rank_conference(curr_df, "East")
    west_df = rank_conference(curr_df, "West")

    print_cols = ["CONF_RANK", "TEAM_FULL_NAME", "RECORD", "MAKES_PLAYOFFS_PCT"]
    print(f"\n=== {CURRENT_SEASON} EASTERN CONFERENCE (Ranked by W-L) ===", flush=True)
    print(east_df[print_cols].to_string(index=False), flush=True)

    print(f"\n=== {CURRENT_SEASON} WESTERN CONFERENCE (Ranked by W-L) ===", flush=True)
    print(west_df[print_cols].to_string(index=False), flush=True)

    dashboard_fields = [
        "CONF_RANK",
        "TeamID",
        "TEAM_FULL_NAME",
        "WINS",
        "LOSSES",
        "RECORD",
        "MAKES_PLAYOFFS_PCT",
    ]
    updated_toronto = datetime.now(TORONTO_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")

    payload = {
        "season": CURRENT_SEASON,
        "updated_at_toronto": updated_toronto,
        "eastern_conference": east_df[dashboard_fields].to_dict(orient="records"),
        "western_conference": west_df[dashboard_fields].to_dict(orient="records"),
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved {OUTPUT_PATH} (Updated: {updated_toronto})", flush=True)


if __name__ == "__main__":
    main()