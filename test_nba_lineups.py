"""Tests for nba_lineups.py. No network needed. Run with: python -m pytest"""

import pandas as pd
import pytest

import nba_lineups as nl

HOME, AWAY = 100, 200
NAMES = {1: "Stephen Curry", 2: "Seth Curry", 3: "Jabari Smith Jr.", 4: "Luka Dončić",
         5: "Al Horford", 6: "Karl-Anthony Towns"}


def play(clock, kind, player=0, period=1, home="", away="", text="", sub=""):
    team = 0 if player == 0 else HOME if player < 50 else AWAY
    return {"clock": clock, "period": period, "teamId": team, "personId": player,
            "actionType": kind, "subType": sub, "description": text,
            "scoreHome": home, "scoreAway": away,
            "location": {0: "", HOME: "h", AWAY: "v"}[team]}


def make_game(plays, minutes):
    events = pd.DataFrame(plays)
    events["actionId"] = range(1, len(events) + 1)
    box = pd.DataFrame([
        {"PLAYER_ID": p, "PLAYER_NAME": NAMES.get(p, f"Away Player{p}"),
         "TEAM_ID": HOME if p < 50 else AWAY, "MIN": m} for p, m in minutes.items()])
    return events, box


def one_period():
    """Players 1-5 start; 6 replaces 5 between free throws. 5 never touches the ball."""
    away = {p: 12 for p in range(51, 56)}
    plays = [play("PT12M00.00S", "period", home="0", away="0")]
    plays += [play("PT11M00.00S", "Rebound", p) for p in [1, 2, 3, 4, *away]]
    plays += [
        play("PT06M00.00S", "Free Throw", 1, home="1", away="0"),
        play("PT06M00.00S", "Substitution", 5, text="SUB: Towns FOR Horford"),
        play("PT06M00.00S", "Free Throw", 1, home="2", away="0"),
        play("PT02M00.00S", "Made Shot", 51, home="2", away="3"),
    ]
    return make_game(plays, {1: 12, 2: 12, 3: 12, 4: 12, 5: 6, 6: 6, **away})


def test_stints_follow_substitutions():
    first, second = nl.game_stints(*one_period())
    assert first.home == (1, 2, 3, 4, 5) and second.home == (1, 2, 3, 4, 6)
    assert first.seconds == second.seconds == 360
    assert first.margin == 2  # both free throws, though 6 came in between them
    assert second.margin == -3


def test_silent_starter_is_found_from_minutes():
    plays = [play("PT12M00.00S", "period", home="0", away="0")]
    plays += [play("PT05M00.00S", "Rebound", p) for p in [1, 2, 3, 4, *range(51, 56)]]
    minutes = {1: 12, 2: 12, 3: 12, 4: 12, 5: 12, 6: 1, **{p: 12 for p in range(51, 56)}}
    stints = nl.game_stints(*make_game(plays, minutes))
    assert [s.home for s in stints] == [(1, 2, 3, 4, 5)]


def test_zero_scores_do_not_reset_the_lead():
    events, box = one_period()
    events["scoreHome"] = events["scoreHome"].replace("", "0")  # how 2014-17 looks
    events["scoreAway"] = events["scoreAway"].replace("", "0")
    assert [s.margin for s in nl.game_stints(events, box)] == [2, -3]


@pytest.mark.parametrize("short, player", [
    ("Smith Jr.", 3), ("Smith", 3), ("Doncic", 4), ("Towns", 6), ("Ste. Curry", 1),
    ("Se. Curry", 2), ("Curry", None), ("Nobody", None)])
def test_finds_player_from_short_name(short, player):
    assert nl._find_player(short, NAMES, set()) == player


def ratings_after(games):
    ratings = nl.PlayerRatings(shrink=1.0)
    day = pd.Timestamp("2025-11-01")
    for stints in games:
        ratings.advance_to(day)
        on = {p for s in stints for p in s.home + s.away}
        ratings.record_game(stints, [(p, "x", 24, 10.0) for p in on])
        day += pd.Timedelta(days=1)
    return ratings, day


def test_credit_goes_to_the_player_who_makes_the_difference():
    away = tuple(range(51, 56))
    game = [nl.Stint((1, 2, 3, 4, 5), away, 1440, 10), nl.Stint((2, 3, 4, 5, 6), away, 1440, -10)]
    ratings, day = ratings_after([game] * 10)
    before = ratings.rating(1)
    ratings.advance_to(day)
    assert ratings.rating(1) > 2 > -2 > ratings.rating(6)
    assert abs(ratings.rating(2)) < 1
    assert before != ratings.rating(1)  # a date's games count only once it has passed


def test_long_gone_players_are_dropped():
    ratings, day = ratings_after([[nl.Stint((1, 2, 3, 4, 5), (51, 52, 53, 54, 55), 2880, 5)]])
    ratings.advance_to(day + pd.Timedelta(days=nl.INACTIVE_DAYS + 5))
    assert ratings.index == {} and ratings.rating(1) == 0.0
