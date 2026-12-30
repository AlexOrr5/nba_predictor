"""Tests for nba_defense.py. No network needed. Run with: python -m pytest"""

import numpy as np
import pandas as pd
import pytest

import nba_defense as nd

A, B = 100, 200


def play(team, kind, text="", sub="", x=0, y=0, period=1, by_team=False):
    """by_team: a rebound or turnover that belongs to no player."""
    return {"teamId": 0 if by_team else team, "personId": team if by_team else team + 1,
            "actionType": kind, "subType": sub, "description": text, "period": period,
            "xLegacy": x, "yLegacy": y}


def count(*plays):
    events = pd.DataFrame(plays)
    events["actionId"] = range(1, len(events) + 1)
    return nd._count(events, [A, B])


LAYUP = dict(kind="Made Shot", text="Layup (2 PTS)", x=5, y=10)


def test_points_off_a_turnover_end_with_the_possession():
    c = count(play(B, "Turnover"), play(B, np.nan, "x"), play(A, **LAYUP),
              play(B, "Missed Shot"), play(A, "Rebound"), play(A, **LAYUP))
    assert (c[A]["PTS"], c[A]["OFF_TOV"], c[A]["2ND_CHANCE"]) == (4, 2, 0)


def test_and_one_after_a_turnover_counts():
    c = count(play(B, "Turnover", by_team=True), play(A, **LAYUP),
              play(A, "Free Throw", "x (3 PTS)", "Free Throw 1 of 1"))
    assert c[A]["OFF_TOV"] == 3


def test_second_chance_points_need_an_offensive_rebound():
    c = count(play(A, "Missed Shot"), play(A, "Rebound"), play(A, **LAYUP),
              play(B, "Missed Shot"), play(A, "Rebound"), play(A, **LAYUP))
    assert (c[A]["2ND_CHANCE"], c[A]["OREB"]) == (2, 1)


def test_miss_between_free_throws_is_not_a_rebound_chance():
    c = count(play(A, "Free Throw", "MISS x", "Free Throw 1 of 2"),
              play(A, "Rebound", by_team=True),
              play(A, "Free Throw", "x (1 PTS)", "Free Throw 2 of 2"))
    assert (c[A]["PTS"], c[A]["2ND_CHANCE"]) == (1, 0)


def test_technical_free_throw_does_not_end_a_possession():
    c = count(play(B, "Turnover"), play(B, "Free Throw", "x (1 PTS)", "Free Throw Technical"),
              play(A, **LAYUP))
    assert (c[B]["PTS"], c[B]["OFF_TOV"], c[A]["OFF_TOV"]) == (1, 0, 2)


@pytest.mark.parametrize("x, y, points", [(0, 0, 2), (80, 138, 2), (81, 0, 0), (0, 139, 0)])
def test_paint(x, y, points):
    c = count(play(A, "Made Shot", "2 PTS", x=x, y=y), play(B, "Missed Shot"))
    assert c[A]["PAINT"] == points


def test_defense_is_what_the_opponent_did():
    events = pd.DataFrame([
        play(A, "Made Shot", "3PT (3 PTS)", y=250), play(B, "Missed Shot"),
        play(A, np.nan, "x BLOCK (1 BLK)"), play(A, "Rebound"),
        play(A, "Turnover"), play(B, np.nan, "x STEAL (1 STL)"), play(B, **LAYUP)])
    events["actionId"] = range(1, len(events) + 1)
    found = nd.game_defense(events)  # two possessions each
    assert found[A]["DEF_RTG"] == 100 and found[B]["DEF_RTG"] == 150
    assert found[A]["BLK_PCT"] == 50 and found[B]["STL_PCT"] == 50
    assert found[A]["OPP_PTS_OFF_TOV"] == found[A]["OPP_PTS_PAINT"] == 100


def test_games_without_play_by_play_are_unknown():
    games = pd.DataFrame({"GAME_ID": ["g1", "g2"], "TEAM_ID": [A, A]})
    known = {"g1": {A: dict.fromkeys(nd.DEFENSE_COLS, 1.0)}}
    found = nd.add_defense(games, known)
    assert found["DEF_RTG"].iloc[0] == 1.0 and np.isnan(found["DEF_RTG"].iloc[1])
