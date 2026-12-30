"""
NBA Real-Time Game Predictor v5.0
Author: Alex Orr

Fetches today's games and predicts them with the trained, calibrated model.
All feature engineering is delegated to nba_features.py - the SAME code the
model trained on - so there is no train/serve skew and no fabricated
placeholder stats.
"""

import copy
import gzip
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from nba_api.stats.endpoints import scoreboardv3
from nba_api.stats.static import teams

import nba_defense
import nba_features as nf
import nba_injuries
import nba_lineups
import nba_results
from nba_game_predictor import fetch_games_for_season, fetch_players_for_season

# Below this confidence a game is labelled a toss-up. In testing, picks at or
# above it were right about 72% of the time, against 66% for all games.
TOSS_UP_BELOW = 0.60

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
def get_season_year(date):
    """Start year of the season a date falls in (2026 for 2026-27)."""
    return date.year - 1 if date.month < 10 else date.year


def season_name(start_year):
    return f"{start_year}-{str(start_year + 1)[-2:]}"


# ---------------------------------------------------------------------------
# Schedule: games for a given day offset, with fallback to the next slate
# ---------------------------------------------------------------------------
def get_games_on(target_date):
    """
    Fetch one day's games using ScoreboardV3.
    (ScoreboardV2 returns broken/empty data for 2025-26, so V3 is required.)
    """
    try:
        sb = scoreboardv3.ScoreboardV3(
            game_date=target_date.strftime("%Y-%m-%d"), league_id="00", timeout=30
        )
        data = sb.get_dict()
    except Exception as e:
        print(f"Error: could not get the schedule for {target_date}: {e}")
        return pd.DataFrame()

    games = []
    for g in data.get("scoreboard", {}).get("games", []):
        home = g.get("homeTeam") or {}
        away = g.get("awayTeam") or {}
        label = " ".join(x for x in (g.get("gameLabel"), g.get("gameSubLabel")) if x)
        games.append({
            "game_id": g.get("gameId"),
            "game_state": g.get("gameStatus"),  # 1 scheduled, 2 live, 3 final
            "tip_off": g.get("gameTimeUTC"),
            "game_status": g.get("gameStatusText", ""),
            "game_label": (label or g.get("seriesText") or "").strip(),
            "home_team": home.get("teamName") or _team_name(home.get("teamId")),
            "home_abbr": home.get("teamTricode") or _team_abbr(home.get("teamId")),
            "home_score": home.get("score"),
            "away_team": away.get("teamName") or _team_name(away.get("teamId")),
            "away_abbr": away.get("teamTricode") or _team_abbr(away.get("teamId")),
            "away_score": away.get("score"),
        })
    return pd.DataFrame(games)


def has_started(game):
    if game["game_state"] != 1:
        return True
    tip_off = pd.to_datetime(game["tip_off"], utc=True, errors="coerce")
    return pd.notna(tip_off) and tip_off <= datetime.now(timezone.utc)


def find_next_game_day(max_days_ahead=14):
    """
    Return (games_df, date) for today's games, or - if none today - the next
    day within max_days_ahead that has games. (None, None) if nothing found.
    """
    for offset in range(max_days_ahead + 1):
        date = (datetime.now() + timedelta(days=offset)).date()
        games_df = get_games_on(date)
        if not games_df.empty:
            return games_df, date
    return None, None


# ---------------------------------------------------------------------------
# This season's completed games, and team strength going into game_date
# ---------------------------------------------------------------------------
def get_league_games(game_date):
    """
    Every completed game this season before game_date (one row per team).

    Includes playoffs so 'recent form' reflects a postseason run. Games on
    game_date itself are left out, so a finished or in-progress game can never
    be used to predict itself.
    """
    season = season_name(get_season_year(game_date))
    parts = [fetch_games_for_season(season, t) for t in ("Regular Season", "Playoffs")]
    parts = [p for p in parts if not p.empty]
    if not parts:
        raise RuntimeError(f"no {season} games found")

    df = pd.concat(parts, ignore_index=True)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    done = df["WL"].notna() & (df["GAME_DATE"] < pd.to_datetime(game_date))
    return df[done].drop_duplicates(["GAME_ID", "TEAM_ID"]).reset_index(drop=True)


def get_team_strength(ratings, league_games, game_date):
    """
    Start from the saved ratings of the last season before this one, then
    replay the games since, using the same code as training.
    """
    current = get_season_year(game_date)
    saved = [year for year in ratings if year < current]
    if not saved:
        raise RuntimeError("team ratings are missing. Run nba_game_predictor.py first.")

    strength = copy.deepcopy(ratings[max(saved)])
    for year in range(max(saved) + 1, current):  # seasons since the last training
        games = fetch_games_for_season(season_name(year))
        games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
        nf.add_strength_features(games, strength)
    nf.add_strength_features(league_games, strength)
    strength.advance_to(game_date)
    return strength


def get_players(saved_ratings, league_games, game_date):
    """
    Returns (tracker, ratings): each team's regulars and every player's rating
    going into game_date. Ratings start from the last saved season. Two past
    seasons are replayed for the averages, as a player who was injured for most
    of last season still has games from the one before among their latest 20.
    """
    current = get_season_year(game_date)
    season = season_name(current)
    saved = [year for year in saved_ratings if year < current]
    if not saved:
        raise RuntimeError("player ratings are missing. Run nba_game_predictor.py first.")
    ratings = copy.deepcopy(saved_ratings[max(saved)])
    past = range(min(max(saved) + 1, current - 2), current)

    with ThreadPoolExecutor(3) as pool:
        regular = pool.submit(fetch_players_for_season, season, "Regular Season")
        playoffs = pool.submit(fetch_players_for_season, season, "Playoffs")
        old = dict(zip(past, pool.map(fetch_players_for_season, map(season_name, past))))
        parts = [p for p in (regular.result(), playoffs.result()) if not p.empty]

    this = pd.concat(parts, ignore_index=True)
    this = this[this["GAME_ID"].isin(league_games["GAME_ID"])]
    tracker = nf.PlayerTracker()
    for year, players in old.items():
        if year <= max(saved):
            nf.replay_players(players, tracker)  # already in the saved ratings
        else:  # since the last training
            nf.replay_players(players, tracker, ratings,
                              nba_lineups.season_stints(year, players, use_archive=True))
    nf.replay_players(this, tracker, ratings,
                      nba_lineups.season_stints(current, this, use_archive=False))
    ratings.advance_to(pd.Timestamp(game_date))
    return tracker, ratings


def get_injury_report(game_date):
    """The latest injury report, or None (with a message) if there isn't one."""
    try:
        report = nba_injuries.fetch_latest_report(game_date)
    except Exception as e:
        print(f"Error: could not get the injury report: {e}")
        return None
    if report is None:
        print("Warning: no injury report for this date yet")
    return report


def get_team_log(league_games, team_abbr, n_games=25):
    """Return a team's most recent completed games (raw rows)."""
    matches = [t for t in teams.get_teams() if t["abbreviation"] == team_abbr]
    if not matches:
        print(f"Error: team {team_abbr} not found")
        return None
    df = league_games[league_games["TEAM_ID"] == matches[0]["id"]].copy()
    if df.empty:
        print(f"Error: no games found this season for {team_abbr}")
        return None
    df["TEAM_ABBREVIATION"] = team_abbr
    return df.sort_values("GAME_DATE").tail(n_games)


# ---------------------------------------------------------------------------
# Build the model input for one matchup
# ---------------------------------------------------------------------------
def build_game_vector(home_abbr, away_abbr, feature_names, game_date,
                      league_games, strength, absences):
    """
    absences: {team abbreviation: that team's ABSENCE_COLS}
    Returns (X_row, missing) where X_row is a one-row DataFrame aligned to
    feature_names, and missing is the list of selected features that could
    not be computed (helps diagnose silent degradation).
    """
    home_log = get_team_log(league_games, home_abbr)
    away_log = get_team_log(league_games, away_abbr)
    if home_log is None or away_log is None:
        return None, None

    home_feats = nf.upcoming_team_features(home_log, home_abbr, game_date,
                                           is_home=True, opponent_abbr=away_abbr)
    away_feats = nf.upcoming_team_features(away_log, away_abbr, game_date,
                                           is_home=False, opponent_abbr=home_abbr)

    home_feats.update(strength.features(home_log["TEAM_ID"].iloc[0]))
    away_feats.update(strength.features(away_log["TEAM_ID"].iloc[0]))

    home_feats.update(absences[home_abbr])
    away_feats.update(absences[away_abbr])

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
def predict_todays_games(model, feature_names, ratings, player_ratings):
    games_df, game_date = find_next_game_day()
    if games_df is None or games_df.empty:
        print("No games found in the next two weeks.")
        return None

    league_games = get_league_games(game_date)
    strength = get_team_strength(ratings, league_games, game_date)
    tracker, rated = get_players(player_ratings, league_games, game_date)

    # After get_players, which has already downloaded the newest games
    league_games = nba_defense.add_defense(league_games, nba_defense.season_defense(
        get_season_year(game_date), league_games["GAME_ID"], use_archive=False))

    print(f"Predictions for {game_date:%A, %B %d, %Y}")
    report = get_injury_report(game_date)

    predictions, picks = [], []
    for _, game in games_df.iterrows():
        name = f"{game['away_team']} @ {game['home_team']}"
        absences, notes = {}, []
        for side in ("away", "home"):
            abbr, team = game[f"{side}_abbr"], game[f"{side}_team"]
            chances, statuses = nba_injuries.chances_out(report, tracker, abbr)
            absences[abbr] = tracker.absence_features(
                nba_injuries.team_id(abbr), chances, rated)
            if statuses is None:
                if report is not None:
                    notes.append(f"  Warning: no injury report from the {team} yet")
                continue
            for status in ("out", "doubtful", "questionable"):
                names = [n for n, s in statuses.items() if s == status]
                if names:
                    notes.append(f"  {team} {status}: {', '.join(names)}")

        X_row, missing = build_game_vector(
            game["home_abbr"], game["away_abbr"], feature_names, game_date,
            league_games, strength, absences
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
        confidence = max(home_p, away_p)

        label = "Toss-up, leaning" if confidence < TOSS_UP_BELOW else "Winner:"
        print(f"\n{name}\n  {label} {winner} ({confidence:.1%})")
        for note in notes:
            print(note)
        if missing:
            print("  Warning: may be unreliable, some recent stats are missing")

        predictions.append({
            "home_team": game["home_team"], "away_team": game["away_team"],
            "predicted_winner": winner, "home_win_prob": round(home_p, 4),
            "away_win_prob": round(away_p, 4), "confidence": round(confidence, 4),
        })
        if has_started(game):
            print("  Warning: game already started, pick not added to your record")
        else:
            picks.append({
                "game_id": game["game_id"], "game_date": str(game_date),
                "picked_at": f"{datetime.now():%Y-%m-%d %H:%M}",
                "home_team": game["home_team"], "away_team": game["away_team"],
                "predicted_winner": winner, "confidence": round(confidence, 4),
            })

    nba_results.record_picks(picks)
    return pd.DataFrame(predictions)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    with open("nba_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)
    with open("team_ratings.pkl", "rb") as f:
        ratings = pickle.load(f)
    with gzip.open("player_ratings.pkl.gz", "rb") as f:
        player_ratings = pickle.load(f)

    preds = predict_todays_games(model, feature_names, ratings, player_ratings)
    if preds is not None and not preds.empty:
        preds.to_csv(f"predictions_{datetime.now():%Y%m%d_%H%M%S}.csv", index=False)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError:
        sys.exit("Error: model files not found. Run nba_game_predictor.py first.")
    except Exception as e:
        sys.exit(f"Error: {e}")
