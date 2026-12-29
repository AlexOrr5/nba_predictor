"""Tests for nba_features.py. No network needed. Run with: python -m pytest"""

import numpy as np
import pandas as pd
import pytest

import nba_features as nf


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
    for col in nf.BASE_NUM_COLS:
        log[col] = rng.uniform(1, 100, n)
    return log


def test_features_use_only_past_games():
    log = make_log("WL" * 15)
    changed = log.copy()
    changed.loc[20:, nf.BASE_NUM_COLS] = 9999.0
    changed.loc[20:, "WL"] = "W"

    cols = nf.per_team_feature_columns()
    before = nf.add_rolling_features(log)[cols]
    after = nf.add_rolling_features(changed)[cols]

    # Game 20 itself must not see its own result, only games 0-19.
    pd.testing.assert_frame_equal(before.loc[:20], after.loc[:20])
    # The next game should see the change.
    assert after.loc[21, "PTS_roll5"] != before.loc[21, "PTS_roll5"]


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
    saved = dict(trained.elo)
    rows = nf.add_strength_features(second, trained)

    live = nf.TeamStrength(saved)
    nf.add_strength_features(second.iloc[:-2], live)  # everything before the last game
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
