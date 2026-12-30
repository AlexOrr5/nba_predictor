"""
Checks the whole training pipeline for data leakage: a game's features must
not change when its own result, or any later result, changes. No network needed.
"""

import numpy as np
import pandas as pd

import nba_defense
import nba_features as nf
import nba_game_predictor as gp
import nba_lineups

SEASONS = ("2023-24", "2024-25")
TEAMS = {1: "BOS", 2: "LAL", 3: "NYK", 4: "MIA"}
ROUNDS = [((1, 2), (3, 4)), ((3, 1), (4, 2)), ((1, 4), (2, 3))]
DAYS = 30
PLAYER_STATS = ["PTS", "FGM", "FGA", "FTA", "FTM", "OREB", "DREB", "STL",
                "AST", "BLK", "PF", "TOV"]


def make_season(season):
    """(team rows, player rows) for four teams that all play every other day."""
    rng = np.random.default_rng(int(season[:4]))
    games, players = [], []
    for day in range(DAYS):
        date = pd.Timestamp(f"{season[:4]}-11-01") + pd.Timedelta(days=2 * day)
        for n, (home, away) in enumerate(ROUNDS[day % 3]):
            game_id = f"{season}-{day:02d}-{n}"
            home_pts, away_pts = rng.choice(np.arange(80, 140), 2, replace=False)
            for team, other, sign, pts, against in (
                    (home, away, "vs.", home_pts, away_pts),
                    (away, home, "@", away_pts, home_pts)):
                games.append({
                    "GAME_ID": game_id, "GAME_DATE": date, "TEAM_ID": team,
                    "TEAM_ABBREVIATION": TEAMS[team], "SEASON": season,
                    "MATCHUP": f"{TEAMS[team]} {sign} {TEAMS[other]}",
                    "WL": "W" if pts > against else "L",
                    **{c: rng.uniform(1, 100) for c in nf.BASE_NUM_COLS},
                    "PTS": float(pts), "PLUS_MINUS": float(pts - against)})
                sitting = rng.integers(5)
                players += [{
                    "GAME_ID": game_id, "GAME_DATE": date, "TEAM_ID": team,
                    "PLAYER_ID": team * 10 + p, "PLAYER_NAME": f"P{team}{p}", "MIN": 30,
                    **{c: rng.uniform(1, 10) for c in PLAYER_STATS}}
                    for p in range(5) if p != sitting]
    return pd.DataFrame(games), pd.DataFrame(players)


def rewrite_results_from(date, games, players):
    """Replace every score and stat on or after date. Who played is kept."""
    rng = np.random.default_rng(99)
    late = games["GAME_DATE"] >= date
    games.loc[late, "WL"] = games.loc[late, "WL"].map({"W": "L", "L": "W"})
    # Reversing the margin keeps the scores consistent with the flipped winner.
    games.loc[late, "PTS"] = 220 - games.loc[late, "PTS"]
    games.loc[late, "PLUS_MINUS"] *= -1
    for col in set(nf.BASE_NUM_COLS) - {"PTS", "PLUS_MINUS"}:
        games.loc[late, col] = rng.uniform(200, 300, late.sum())
    late = players["GAME_DATE"] >= date
    for col in PLAYER_STATS:
        players.loc[late, col] = rng.uniform(20, 30, late.sum())


def make_stints(games, players):
    """One stint a game: whoever played, and the final margin."""
    played = players.groupby(["GAME_ID", "TEAM_ID"])["PLAYER_ID"].agg(tuple)
    home = games[games["MATCHUP"].str.contains("vs")]
    away = games[~games["MATCHUP"].str.contains("vs")].set_index("GAME_ID")["TEAM_ID"]
    return {g.GAME_ID: [nba_lineups.Stint(played[g.GAME_ID, g.TEAM_ID],
                                          played[g.GAME_ID, away[g.GAME_ID]],
                                          2880, g.PLUS_MINUS)]
            for g in home.itertuples()}


def make_defense(games):
    """Defensive stats that depend on each game's result."""
    return {game: {g.TEAM_ID: {c: g.PLUS_MINUS + n for n, c in enumerate(nf.DEFENSE_COLS)}
                   for g in rows.itertuples()} for game, rows in games.groupby("GAME_ID")}


def build(monkeypatch, changed_from=None):
    data = {s: make_season(s) for s in SEASONS}
    if changed_from is not None:
        for games, players in data.values():
            rewrite_results_from(changed_from, games, players)
    monkeypatch.setattr(gp, "fetch_games_for_season", lambda s: data[s][0].copy())
    monkeypatch.setattr(gp, "fetch_players_for_season", lambda s: data[s][1].copy())
    stints = {int(s[:4]): make_stints(*data[s]) for s in SEASONS}
    monkeypatch.setattr(nba_lineups, "season_stints",
                        lambda year, players, use_archive: stints[year])
    defense = {int(s[:4]): make_defense(data[s][0]) for s in SEASONS}
    monkeypatch.setattr(nba_defense, "season_defense",
                        lambda year, game_ids, use_archive: defense[year])
    matchups, *_ = gp.build_matchup_dataset(*SEASONS)
    return matchups.sort_values(["GAME_DATE", "HOME"]).reset_index(drop=True)


def test_no_feature_sees_its_own_or_a_later_result(monkeypatch):
    date = pd.Timestamp("2024-11-01") + pd.Timedelta(days=30)  # mid second season
    before, after = build(monkeypatch), build(monkeypatch, changed_from=date)
    cols = nf.matchup_feature_columns()

    known = before["GAME_DATE"] <= date  # includes the games played on `date`
    pd.testing.assert_frame_equal(before.loc[known, cols], after.loc[known, cols])

    # The change was real: those games flipped, and later features moved.
    same_day = before["GAME_DATE"] == date
    assert (before.loc[same_day, "home_win"] != after.loc[same_day, "home_win"]).all()
    later = before["GAME_DATE"] > date
    for col in ("diff_elo", "diff_season_margin", "diff_rating_short",
                "diff_rating_long", "diff_PTS_roll5", "diff_missing_now",
                "diff_available_talent", "diff_DEF_RTG_roll10",
                "diff_missing_defense"):
        assert not np.allclose(before.loc[later, col], after.loc[later, col]), col
