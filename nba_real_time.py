"""
NBA Real-Time Game Predictor v5.0
Author: Alex Orr

Fetches today's games and predicts them with the trained, calibrated model.
All feature engineering is delegated to nba_features.py - the SAME code the
model trained on - so there is no train/serve skew and no fabricated
placeholder stats.
"""

import pickle
import sys
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from nba_api.stats.endpoints import leaguegamefinder, scoreboardv3
from nba_api.stats.static import teams

import nba_features as nf

# team_id -> static team record, for resolving names on future games
# (line scores are empty for unplayed games, so we can't rely on them)
_TEAMS_BY_ID = {t["id"]: t for t in teams.get_teams()}


def _team_abbr(team_id):
    return _TEAMS_BY_ID.get(team_id, {}).get("abbreviation", "???")


def _team_name(team_id):
    return _TEAMS_BY_ID.get(team_id, {}).get("nickname", "Unknown")


# ---------------------------------------------------------------------------
# Season helper
# ---------------------------------------------------------------------------
def get_current_season():
    now = datetime.now()
    start_year = now.year - 1 if now.month < 10 else now.year
    return f"{start_year}-{str(start_year + 1)[-2:]}"


# ---------------------------------------------------------------------------
# Schedule: games for a given day offset, with fallback to the next slate
# ---------------------------------------------------------------------------
def get_games_for_offset(day_offset):
    """
    Fetch scheduled games for today + day_offset using ScoreboardV3.
    (ScoreboardV2 returns broken/empty data for 2025-26, so V3 is required.)
    Returns (DataFrame, date) where date is the calendar day queried.
    """
    target_date = (datetime.now() + timedelta(days=day_offset)).date()
    try:
        sb = scoreboardv3.ScoreboardV3(
            game_date=target_date.strftime("%Y-%m-%d"), league_id="00", timeout=30
        )
        data = sb.get_dict()
    except Exception as e:
        print(f"Error: could not get the schedule for {target_date}: {e}")
        return pd.DataFrame(), target_date

    games = []
    for g in data.get("scoreboard", {}).get("games", []):
        home = g.get("homeTeam") or {}
        away = g.get("awayTeam") or {}
        label = " ".join(x for x in (g.get("gameLabel"), g.get("gameSubLabel")) if x)
        games.append({
            "game_id": g.get("gameId"),
            "game_status": g.get("gameStatusText", ""),
            "game_label": (label or g.get("seriesText") or "").strip(),
            "home_team": home.get("teamName") or _team_name(home.get("teamId")),
            "home_abbr": home.get("teamTricode") or _team_abbr(home.get("teamId")),
            "away_team": away.get("teamName") or _team_name(away.get("teamId")),
            "away_abbr": away.get("teamTricode") or _team_abbr(away.get("teamId")),
        })
    return pd.DataFrame(games), target_date


def find_next_game_day(max_days_ahead=14):
    """
    Return (games_df, date) for today's games, or - if none today - the next
    day within max_days_ahead that has games. (None, None) if nothing found.
    """
    for offset in range(max_days_ahead + 1):
        games_df, date = get_games_for_offset(offset)
        if not games_df.empty:
            return games_df, date
    return None, None


# ---------------------------------------------------------------------------
# Recent game log for a team (raw - feature engineering happens in the module)
# ---------------------------------------------------------------------------
def get_team_log(team_abbr, n_games=25):
    """
    Return a team's most recent completed games (raw rows).

    Uses LeagueGameFinder - the SAME endpoint the model trained on - so the
    columns (incl. PLUS_MINUS, which TeamGameLog omits) and their names match
    training exactly. Pulls Regular Season AND Playoffs and keeps whichever
    games are most recent, so 'recent form' reflects a postseason run when
    relevant rather than stale regular-season games.
    """
    matches = [t for t in teams.get_teams() if t["abbreviation"] == team_abbr]
    if not matches:
        print(f"Error: team {team_abbr} not found")
        return None
    team_id = matches[0]["id"]
    season = get_current_season()

    logs = []
    for season_type in ("Regular Season", "Playoffs"):
        time.sleep(0.6)
        try:
            gf = leaguegamefinder.LeagueGameFinder(
                team_id_nullable=team_id,
                season_nullable=season,
                league_id_nullable="00",
                season_type_nullable=season_type,
                timeout=60,
            )
            part = gf.get_data_frames()[0]
            if not part.empty:
                logs.append(part)
        except Exception as e:
            print(f"Error: could not get {season_type} games for {team_abbr}: {e}")

    if not logs:
        print(f"Error: no {season} games found for {team_abbr}")
        return None

    df = pd.concat(logs, ignore_index=True)
    df["TEAM_ABBREVIATION"] = team_abbr
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    if "GAME_ID" in df.columns:
        df = df.drop_duplicates(subset="GAME_ID")
    return df.sort_values("GAME_DATE").tail(n_games)


# ---------------------------------------------------------------------------
# Build the model input for one matchup
# ---------------------------------------------------------------------------
def build_game_vector(home_abbr, away_abbr, feature_names, game_date=None):
    """
    Returns (X_row, missing) where X_row is a one-row DataFrame aligned to
    feature_names, and missing is the list of selected features that could
    not be computed (helps diagnose silent degradation).
    """
    game_date = pd.to_datetime(game_date) if game_date else datetime.now()

    home_log = get_team_log(home_abbr)
    away_log = get_team_log(away_abbr)
    if home_log is None or away_log is None:
        return None, None

    home_feats = nf.upcoming_team_features(home_log, home_abbr, game_date,
                                           is_home=True, opponent_abbr=away_abbr)
    away_feats = nf.upcoming_team_features(away_log, away_abbr, game_date,
                                           is_home=False, opponent_abbr=home_abbr)

    matchup = nf.build_matchup_features(home_feats, away_feats)

    missing = [f for f in feature_names if f not in matchup or pd.isna(matchup.get(f))]
    X_row = pd.DataFrame([[_clean(matchup.get(f)) for f in feature_names]],
                         columns=feature_names)
    return X_row, missing


def _clean(v):
    return 0.0 if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


# ---------------------------------------------------------------------------
# Predict today's games
# ---------------------------------------------------------------------------
def predict_todays_games(model, feature_names):
    games_df, game_date = find_next_game_day()
    if games_df is None or games_df.empty:
        print("No games found in the next two weeks.")
        return None

    print(f"Predictions for {game_date:%A, %B %d, %Y}")

    predictions = []
    for _, game in games_df.iterrows():
        name = f"{game['away_team']} @ {game['home_team']}"
        X_row, missing = build_game_vector(
            game["home_abbr"], game["away_abbr"], feature_names, game_date=game_date
        )
        if X_row is None:
            print(f"\n{name}\n  Error: skipped, no team data")
            continue
        # Too many missing features (e.g. early season) means the prediction
        # would be mostly zeros, so skip it.
        if len(missing) > len(feature_names) * 0.4:
            print(f"\n{name}\n  Error: skipped, not enough recent games")
            continue

        home_p = float(model.predict_proba(X_row)[0][1])
        away_p = 1.0 - home_p
        winner = game["home_team"] if home_p >= 0.5 else game["away_team"]
        conf = max(home_p, away_p)

        print(f"\n{name}\n  Winner: {winner} ({conf:.1%})")
        if missing:
            print("  Warning: may be unreliable, some recent stats are missing")

        predictions.append({
            "home_team": game["home_team"], "away_team": game["away_team"],
            "predicted_winner": winner, "home_win_prob": round(home_p, 4),
            "away_win_prob": round(away_p, 4), "confidence": round(conf, 4),
        })

    return pd.DataFrame(predictions)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    with open("nba_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)

    preds = predict_todays_games(model, feature_names)
    if preds is not None and not preds.empty:
        preds.to_csv(f"predictions_{datetime.now():%Y%m%d_%H%M%S}.csv", index=False)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError:
        sys.exit("Error: model files not found. Run nba_game_predictor.py first.")
    except Exception as e:
        sys.exit(f"Error: {e}")
