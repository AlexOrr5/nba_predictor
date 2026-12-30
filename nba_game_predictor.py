"""
NBA Game Predictor v5.0 - leakage-free, train/serve aligned.
Author: Alex Orr

Key changes from v4.0:
  * Removed season-level advanced-stat merge. Merging season-final
    OFF/DEF/NET ratings onto every game leaked future information (a
    November game "knew" the April rating). PLUS_MINUS rolled per-game is a
    legitimate, leak-free net-rating proxy and is kept.
  * All feature engineering now lives in nba_features.py and is shared with
    the live predictor, eliminating train/serve skew.
  * Matchups are oriented home vs away (not arbitrary iloc[0]/iloc[1]), so the
    model learns the true home-court base rate.
  * Probabilities are calibrated (sigmoid) so the confidence buckets in the
    live predictor mean what they say.
"""

import copy
import gzip
import pickle
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

from nba_api.stats.endpoints import leaguegamefinder, leaguegamelog

import nba_defense
import nba_features as nf
import nba_lineups

warnings.filterwarnings("ignore", category=FutureWarning)

FIRST_SEASON = "2014-15"
LAST_SEASON = "2025-26"

API_FETCH_TIMEOUT = 60
API_FETCH_RETRIES = 4
API_FETCH_BACKOFF = 5


# ---------------------------------------------------------------------------
# 1. FETCH
# ---------------------------------------------------------------------------
def _fetch(season, call):
    """Run one download, retrying if it fails."""
    time.sleep(1)
    for attempt in range(1, API_FETCH_RETRIES + 1):
        try:
            return call().get_data_frames()[0]
        except Exception as e:
            if attempt < API_FETCH_RETRIES:
                time.sleep(API_FETCH_BACKOFF * attempt)
                continue
            raise RuntimeError(f"could not download the {season} season: {e}") from e


def fetch_games_for_season(season, season_type="Regular Season"):
    """Fetch all team-game rows for a season (one row per team per game)."""
    df = _fetch(season, lambda: leaguegamefinder.LeagueGameFinder(
        season_nullable=season,
        league_id_nullable="00",          # NBA only (excludes G-League etc.)
        season_type_nullable=season_type,
        timeout=API_FETCH_TIMEOUT,
    ))
    df["SEASON"] = season
    return df


def fetch_players_for_season(season, season_type="Regular Season"):
    """Fetch every player's box scores for a season (one row per game)."""
    return _fetch(season, lambda: leaguegamelog.LeagueGameLog(
        season=season,
        league_id="00",
        player_or_team_abbreviation="P",
        season_type_all_star=season_type,
        timeout=API_FETCH_TIMEOUT,
    ))


def generate_season_list(start, end):
    s, e = int(start[:4]), int(end[:4])
    return [f"{y}-{str(y + 1)[-2:]}" for y in range(s, e + 1)]


# ---------------------------------------------------------------------------
# 2. BUILD MATCHUP DATASET (home vs away, leak-free)
# ---------------------------------------------------------------------------
def build_matchup_dataset(start=FIRST_SEASON, end=LAST_SEASON):
    """
    Returns (matchups, ratings, player_ratings). The last two map each season's
    start year to the team strength and player ratings at its end, so the live
    predictor can pick up from there.
    """
    strength = nf.TeamStrength()
    tracker = nf.PlayerTracker()
    rated = nba_lineups.PlayerRatings()
    ratings, player_ratings = {}, {}
    all_games = []
    for season in generate_season_list(start, end):
        with ThreadPoolExecutor(2) as pool:
            players = pool.submit(fetch_players_for_season, season)
            games = fetch_games_for_season(season)
            players = players.result()
        if games.empty or players.empty:
            raise RuntimeError(f"no games returned for the {season} season")
        year = int(season[:4])
        stints = nba_lineups.season_stints(year, players, use_archive=True)
        games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
        defense = nba_defense.season_defense(year, games["GAME_ID"], use_archive=True)
        games = nba_defense.add_defense(games, defense)
        games = nf.add_rolling_features(games)
        games = nf.add_strength_features(games, strength)
        games = nf.add_absence_features(games, players, tracker, rated, stints)
        games["SEASON_NUM"] = year
        ratings[year] = copy.deepcopy(strength)
        player_ratings[year] = copy.deepcopy(rated)
        player_ratings.pop(year - 2, None)  # large, and only two are saved
        all_games.append(games)

    df = pd.concat(all_games, ignore_index=True)

    matchup_rows = []
    for _, group in df.groupby("GAME_ID"):
        if len(group) != 2:
            continue

        # Orient by who is actually home (do NOT rely on row order).
        home = group[group["is_home"] == 1]
        away = group[group["is_home"] == 0]
        if len(home) != 1 or len(away) != 1:
            continue
        home, away = home.iloc[0], away.iloc[0]

        row = {
            "SEASON": home["SEASON"],
            "SEASON_NUM": home["SEASON_NUM"],
            "GAME_DATE": home["GAME_DATE"],
            "HOME": home["TEAM_ABBREVIATION"],
            "AWAY": away["TEAM_ABBREVIATION"],
            "home_win": 1 if home["WL"] == "W" else 0,
        }
        row.update(nf.build_matchup_features(home, away))
        matchup_rows.append(row)

    matchups = pd.DataFrame(matchup_rows).sort_values("GAME_DATE").reset_index(drop=True)
    return matchups, ratings, player_ratings


# ---------------------------------------------------------------------------
# 3. FEATURE SELECTION
# ---------------------------------------------------------------------------
def select_features(X_train, y_train, threshold=0.0008):
    sel_model = XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss")
    sel_model.fit(X_train, y_train)
    selector = SelectFromModel(sel_model, threshold=threshold, prefit=True)
    return X_train.columns[selector.get_support()].tolist()


# ---------------------------------------------------------------------------
# 4. TRAIN (time split, calibrated)
# ---------------------------------------------------------------------------
def fit_model(df):
    """
    Fit on every season in df except the latest, then calibrate the
    probabilities on the latest. Returns (model, selected_feature_names).
    """
    X = df[nf.matchup_feature_columns()].fillna(0)
    y = df["home_win"]
    cal_mask = df["SEASON_NUM"] == df["SEASON_NUM"].max()

    selected = select_features(X[~cal_mask], y[~cal_mask])
    base = XGBClassifier(
        n_estimators=350, learning_rate=0.02, max_depth=4, min_child_weight=10,
        subsample=0.7, colsample_bytree=0.6, gamma=1, reg_alpha=0.1,
        reg_lambda=1.0, random_state=42, eval_metric="logloss", tree_method="hist",
    )
    base.fit(X.loc[~cal_mask, selected], y[~cal_mask])
    model = _calibrate(base, X.loc[cal_mask, selected], y[cal_mask])
    return model, selected


def evaluate(df):
    """
    Test on the latest season using a model that never saw it.
    Returns (accuracy, accuracy of always picking the home team).
    """
    test_mask = df["SEASON_NUM"] == df["SEASON_NUM"].max()
    model, selected = fit_model(df[~test_mask])
    test = df[test_mask]
    pred = model.predict_proba(test[selected].fillna(0))[:, 1] >= 0.5
    return accuracy_score(test["home_win"], pred), test["home_win"].mean()


def _calibrate(base, X_cal, y_cal):
    """
    Calibrate an already-fitted model, across sklearn versions. Sigmoid is
    smooth; isotonic moved in steps and could claim a game was 100% certain.
    """
    try:  # sklearn >= 1.6
        from sklearn.frozen import FrozenEstimator
        model = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
        model.fit(X_cal, y_cal)
        return model
    except Exception:  # sklearn < 1.6
        model = CalibratedClassifierCV(base, method="sigmoid", cv="prefit")
        model.fit(X_cal, y_cal)
        return model


# ---------------------------------------------------------------------------
# 5. MAIN
# ---------------------------------------------------------------------------
def main():
    dataset, ratings, player_ratings = build_matchup_dataset()
    accuracy, home_rate = evaluate(dataset)

    # The saved model is refit with every season, including the test season.
    model, selected_features = fit_model(dataset)
    with open("nba_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("feature_names.pkl", "wb") as f:
        pickle.dump(selected_features, f)
    # Two seasons are enough: live predictions start from the one before theirs.
    with open("team_ratings.pkl", "wb") as f:
        pickle.dump({year: ratings[year] for year in sorted(ratings)[-2:]}, f)
    with gzip.open("player_ratings.pkl.gz", "wb") as f:
        pickle.dump(player_ratings, f)

    print(f"Trained on {FIRST_SEASON} to {LAST_SEASON} ({len(dataset)} games)")
    print(f"Test accuracy on {LAST_SEASON}: {accuracy:.1%}")
    print(f"Always picking the home team: {home_rate:.1%}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        sys.exit(f"Error: {e}")
