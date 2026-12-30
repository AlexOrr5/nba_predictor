"""Tests for nba_features.py. No network needed. Run with: python -m pytest"""

import copy

import numpy as np
import pandas as pd
import pytest

import nba_features as nf
import nba_lineups


def make_log(results, abbr="BOS", team_id=1):
    """One team's game log, a game every two days, alternating home and away."""
    n = len(results)
    rng = np.random.default_rng(0)
    log = pd.DataFrame({
        "TEAM_ID": team_id,
        "TEAM_ABBREVIATION": abbr,
        "GAME_DATE": pd.date_range("2025-11-01", periods=n, freq="2D"),
        "MATCHUP": [f"{abbr} vs. LAL" if i % 2 == 0 else f"{abbr} @ LAL"
                    for i in range(n)],
        "WL": list(results),
    })
    for col in nf.BASE_NUM_COLS + nf.DEFENSE_COLS:
        log[col] = rng.uniform(1, 100, n)
    return log


def test_features_use_only_past_games():
    log = make_log("WL" * 15)
    changed = log.copy()
    changed.loc[20:, nf.BASE_NUM_COLS + nf.DEFENSE_COLS] = 9999.0
    changed.loc[20:, "WL"] = "W"

    cols = nf.per_team_feature_columns()
    before = nf.add_rolling_features(log)[cols]
    after = nf.add_rolling_features(changed)[cols]

    # Game 20 itself must not see its own result, only games 0-19.
    pd.testing.assert_frame_equal(before.loc[:20], after.loc[:20])
    # The next game should see the change.
    for col in ("PTS_roll5", "DEF_RTG_roll10"):
        assert after.loc[21, col] != before.loc[21, col]


def test_rolling_average_is_the_previous_five_games():
    log = make_log("W" * 10)
    feats = nf.add_rolling_features(log)
    assert feats.loc[7, "PTS_roll5"] == pytest.approx(log.loc[2:6, "PTS"].mean())


def test_teams_do_not_mix():
    bos, nyk = make_log("W" * 12), make_log("L" * 12, abbr="NYK", team_id=2)
    feats = nf.add_rolling_features(pd.concat([bos, nyk], ignore_index=True))
    last = feats.groupby("TEAM_ABBREVIATION").tail(1).set_index("TEAM_ABBREVIATION")
    assert last.loc["BOS", "WIN_PCT_roll10"] == 1.0
    assert last.loc["NYK", "WIN_PCT_roll10"] == 0.0


def test_live_features_match_training_features():
    log = make_log("WWLWL" * 5)
    trained = nf.add_rolling_features(log).iloc[-1]
    game = log.iloc[-1]
    live = nf.upcoming_team_features(
        log.iloc[:-1], "BOS", game["GAME_DATE"],
        is_home="vs." in game["MATCHUP"], opponent_abbr="LAL")
    for col in nf.per_team_feature_columns():
        assert live[col] == pytest.approx(trained[col]), col


def test_matchup_is_home_minus_away():
    home = {"PTS_roll5": 120.0, "rest_days": 3, "travel_distance": 0.0}
    away = {"PTS_roll5": 100.0, "rest_days": 1, "travel_distance": 500.0, "is_b2b": 1}
    feats = nf.build_matchup_features(home, away)
    assert feats["diff_PTS_roll5"] == 20.0
    assert feats["rest_advantage"] == 2.0
    assert feats["travel_fatigue_diff"] == -500.0


def test_only_the_away_team_travels():
    assert nf.travel_distance("BOS", "LAL", is_home=True) == 0.0
    assert nf.travel_distance("BOS", "LAL", is_home=False) == pytest.approx(2600, abs=50)


@pytest.mark.parametrize("win_pct, expected", [
    (0.0, 0.0),        # winless is a real 0%, not average
    (0.7, 0.7),
    (np.nan, 0.5),     # too few games to know: neutral
])
def test_home_form(win_pct, expected):
    feats = nf.build_matchup_features({"WIN_PCT_roll10": win_pct}, {})
    assert feats["home_form"] == expected


def make_season(scores, start="2025-11-01"):
    """League games from (home_id, away_id, home_pts, away_pts), one per day."""
    rows = []
    for i, (home, away, home_pts, away_pts) in enumerate(scores):
        date = pd.Timestamp(start) + pd.Timedelta(days=i)
        rows.append((f"{start}-{i}", date, away, "A @ H", away_pts))
        rows.append((f"{start}-{i}", date, home, "H vs. A", home_pts))
    return pd.DataFrame(rows, columns=["GAME_ID", "GAME_DATE", "TEAM_ID", "MATCHUP", "PTS"])


def test_elo_rewards_winning_and_harder_opponents():
    def gain(opponent_elo):
        s = nf.TeamStrength({1: 1500.0, 2: opponent_elo})
        s.record_game(1, 2, 110, 100)
        assert s.elo[1] + s.elo[2] == pytest.approx(1500.0 + opponent_elo)
        return s.elo[1] - 1500.0

    assert gain(1700.0) > gain(1500.0) > gain(1300.0) > 0


def test_strength_uses_only_past_games():
    season = make_season([(1, 2, 110, 100), (2, 1, 95, 100), (1, 2, 90, 120)])
    changed = season.copy()
    changed.loc[changed["GAME_ID"].str.endswith("-2"), "PTS"] = [50, 150]

    before = nf.add_strength_features(season, nf.TeamStrength())
    after = nf.add_strength_features(changed, nf.TeamStrength())
    pd.testing.assert_frame_equal(before[nf.STRENGTH_COLS], after[nf.STRENGTH_COLS])

    # Team 1 enters game 3 having won by 10 and by 5.
    third = before[(before["TEAM_ID"] == 1)].iloc[2]
    assert third["season_margin"] == pytest.approx(15 / (2 + nf.MARGIN_PRIOR_GAMES))


def test_new_season_resets_margin_and_shrinks_elo():
    s = nf.TeamStrength()
    s.record_game(1, 2, 130, 100)
    old = s.elo[1]
    s.start_season()
    assert s.features(1)["season_margin"] == 0.0
    assert nf.ELO_SEASON_MEAN < s.elo[1] < old


def test_live_ratings_from_saved_file_match_training():
    first = make_season([(1, 2, 110, 100), (2, 1, 95, 100)], start="2024-11-01")
    second = make_season([(1, 2, 90, 120), (2, 1, 101, 99), (1, 2, 105, 104)])
    trained = nf.TeamStrength()
    nf.add_strength_features(first, trained)
    saved = copy.deepcopy(trained)
    rows = nf.add_strength_features(second, trained)

    live = copy.deepcopy(saved)
    nf.add_strength_features(second.iloc[:-2], live)  # everything before the last game
    live.advance_to(second["GAME_DATE"].iloc[-1])
    for _, row in rows.iloc[-2:].iterrows():
        feats = live.features(row["TEAM_ID"])
        for col in nf.STRENGTH_COLS:
            assert feats[col] == pytest.approx(row[col])


def test_neutral_site_games_are_skipped():
    season = make_season([(1, 2, 110, 100), (1, 2, 140, 90), (1, 2, 105, 100)])
    neutral = season["GAME_ID"].str.endswith("-1")
    season.loc[neutral, "MATCHUP"] = "A @ H"
    rows = nf.add_strength_features(season, nf.TeamStrength())
    assert rows.loc[neutral, nf.STRENGTH_COLS].isna().all().all()

    third = rows[rows["TEAM_ID"] == 1].iloc[2]
    assert third["season_margin"] == pytest.approx(10 / (1 + nf.MARGIN_PRIOR_GAMES))


def test_opponent_adjusted_ratings_reward_a_harder_schedule():
    # 1 and 2 both win by 5, but 1 beat the strong team and 2 beat the weak one.
    ratings = nf.OpponentAdjustedRatings(half_life=150)
    day = pd.Timestamp("2025-11-01")
    ratings.advance_to(day)
    for _ in range(5):
        ratings.record_game("strong", "weak", 20)
    ratings.record_game(1, "strong", 5)
    ratings.record_game(2, "weak", 5)
    ratings.advance_to(day + pd.Timedelta(days=1))
    assert ratings.rating("strong") > 0 > ratings.rating("weak")
    assert ratings.rating(1) > ratings.rating(2)


def box(*players):
    """(player_id, minutes, game score) -> tracker rows."""
    return [(pid, f"Player {pid}", minutes, score) for pid, minutes, score in players]


def test_missing_regular_is_counted_but_bench_player_is_not():
    t = nf.PlayerTracker()
    t.record_game("A", box((1, 35, 20.0), (2, 30, 10.0), (3, 5, 2.0)), {1: 4.0, 2: 1.0})
    assert t.regulars("A") == {1: 20.0, 2: 10.0}
    t.record_game("A", box((2, 30, 10.0)))
    assert t.missed["A"][-1] == (20.0, 4.0)
    assert t.missed_last_game("A") == {1}
    assert t.missing_recent("A") == (10.0, 2.0)  # 0 then 20, and 0 then 4


def test_traded_player_is_not_missing():
    t = nf.PlayerTracker()
    t.record_game("A", box((1, 35, 20.0), (2, 30, 10.0)))
    t.record_game("B", box((1, 35, 20.0)))
    assert t.regulars("A") == {2: 10.0}


def test_missing_recent_does_not_see_the_current_game():
    stats = ["PTS", "FGM", "FGA", "FTA", "FTM", "OREB", "DREB", "STL", "AST", "BLK", "PF", "TOV"]
    rows = [("g1", "2025-11-01", 1), ("g1", "2025-11-01", 2),
            ("g2", "2025-11-03", 2), ("g3", "2025-11-05", 2)]
    players = pd.DataFrame(rows, columns=["GAME_ID", "GAME_DATE", "PLAYER_ID"])
    players = players.assign(TEAM_ID=7, PLAYER_NAME="x", MIN=30, **{c: 0 for c in stats})
    players["PTS"] = 10
    found = nf.replay_players(players, nf.PlayerTracker(), nba_lineups.PlayerRatings())
    missing = {game: (f["missing_now"], f["missing_recent"]) for (game, _), f in found.items()}
    assert missing == {"g1": (0.0, 0.0), "g2": (10.0, 0.0), "g3": (10.0, 5.0)}


class FixedRatings:
    def __init__(self, ratings):
        self.rating = ratings.get


def test_available_talent_counts_who_can_play():
    t = nf.PlayerTracker()
    t.record_game("A", box((1, 36, 20.0), (2, 24, 10.0), (3, 24, 5.0)))
    ratings = FixedRatings({1: 6.0, 2: 0.0, 3: -5.0})  # 3 is below replacement
    everyone = t.absence_features("A", {}, ratings)
    assert everyone["available_talent"] == pytest.approx(8.0 * 0.75 + 2.0 * 0.5)
    doubt = t.absence_features("A", {1: 0.5}, ratings)
    assert doubt["available_talent"] == pytest.approx(4.0 * 0.75 + 2.0 * 0.5)
    assert doubt["missing_now"] == pytest.approx(10.0)


def test_missing_defense_counts_a_defender_who_scores_little():
    t = nf.PlayerTracker()
    t.record_game("A", box((1, 30, 5.0), (2, 30, 20.0)), {1: 6.0, 2: 0.5})
    out = t.absence_features("A", {1: 1.0}, FixedRatings({1: 0.0, 2: 0.0}))
    assert (out["missing_now"], out["missing_defense"]) == (5.0, 6.0)


def test_star_returning_from_a_long_injury_adds_talent():
    t, ratings = nf.PlayerTracker(), FixedRatings({1: 6.0, 2: 0.0})
    t.record_game("A", box((1, 36, 20.0), (2, 24, 10.0)))
    for _ in range(nf.TEAM_GAMES + 5):
        t.record_game("A", box((2, 24, 10.0)))
    assert t.long_absent("A") == {1}
    back = t.absence_features("A", {}, ratings)
    still_out = t.absence_features("A", {1: 1.0}, ratings)
    assert back["available_talent"] == pytest.approx(8.0 * 0.75 + 2.0 * 0.5)
    assert still_out["available_talent"] == pytest.approx(2.0 * 0.5)
    assert still_out["missing_now"] == 0.0  # recent form already shows it
