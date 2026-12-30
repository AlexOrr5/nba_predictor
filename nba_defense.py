"""
nba_defense.py - How well each team defended, worked out from play-by-play.

Box scores say little about defense, so this follows who had the ball and how
they got it. Everything is per 100 possessions, so that fast teams do not look
like bad defenses, apart from blocks (share of the other team's two-pointers).
"""

import os
import pickle
import re
from collections import Counter

import pandas as pd

import nba_lineups

DEFENSE_COLS = ["DEF_RTG", "OPP_PTS_OFF_TOV", "OPP_PTS_2ND_CHANCE",
                "OPP_PTS_PAINT", "STL_PCT", "BLK_PCT"]

FREE_THROW = re.compile(r"(\d) of (\d)")
# The key, in tenths of a foot from the basket
PAINT_HALF_WIDTH = 80
PAINT_DEPTH = 138


def _in_paint(event):
    return abs(event.xLegacy) <= PAINT_HALF_WIDTH and event.yLegacy <= PAINT_DEPTH


def _count(events, teams):
    """
    {team: Counter} of what each team did with the ball, plus its steals and
    blocks. A team's points count as off a turnover, or second chance, until
    the other team next has the ball.
    """
    other = {teams[0]: teams[1], teams[1]: teams[0]}
    counts = {t: Counter() for t in teams}
    off_turnover = second_chance = None  # the team on such a possession
    missed = None                        # the team whose miss is up for grabs
    period = None

    for e in events.sort_values("actionId").itertuples():
        if e.period != period:
            period, off_turnover, second_chance, missed = e.period, None, None, None
        # A team's own rebounds and turnovers have its id in place of a player's
        team = int(e.teamId) or int(e.personId or 0)
        if team not in other:
            continue
        kind, sub, text = e.actionType, str(e.subType), str(e.description)
        count, points, by_team = counts[team], 0, not int(e.teamId)
        shot = kind in ("Made Shot", "Missed Shot")
        technical = kind == "Free Throw" and "Technical" in sub

        rebound = kind == "Rebound" and missed is not None
        if shot or kind == "Turnover" or (kind == "Free Throw" and not technical) or (
                rebound and missed != team):
            # This team has the ball, so the other team's possession is over
            off_turnover = None if off_turnover == other[team] else off_turnover
            second_chance = None if second_chance == other[team] else second_chance

        if shot:
            three = "3PT" in text
            count["FGA"] += 1
            count["FG2A"] += not three
            missed = team
            if kind == "Made Shot":
                points, missed = 3 if three else 2, None
                count["PAINT"] += 2 * (not three and _in_paint(e))
        elif kind == "Free Throw":
            count["FTA"] += 1
            points = int(not text.startswith("MISS"))
            if not technical:
                # Only a miss on the last one can be rebounded
                number = FREE_THROW.search(sub)
                last = number is None or number[1] == number[2]
                keeps_ball = "Flagrant" in sub or "Clear Path" in sub
                missed = team if not points and last and not keeps_ball else None
        elif rebound:
            if missed == team:
                second_chance = team
                count["OREB"] += not by_team
            missed = None
        elif kind == "Turnover":
            count["TOV"] += 1
            off_turnover, missed = other[team], None
            second_chance = None if second_chance == team else second_chance
        elif not isinstance(kind, str) or not kind:  # steals and blocks have no type
            count["STL"] += "STEAL" in text
            count["BLK"] += "BLOCK" in text

        count["PTS"] += points
        if not technical:
            count["OFF_TOV"] += points * (off_turnover == team)
            count["2ND_CHANCE"] += points * (second_chance == team)
    return counts


def game_defense(events):
    """{team_id: its DEFENSE_COLS} for one game of play-by-play."""
    teams = [int(t) for t in events.loc[events["teamId"] != 0, "teamId"].unique()]
    if len(teams) != 2:
        raise ValueError("play-by-play does not have two teams")
    counts = _count(events, teams)
    # Both teams have the ball equally often, so average the two estimates
    possessions = sum(c["FGA"] - c["OREB"] + c["TOV"] + 0.44 * c["FTA"]
                      for c in counts.values()) / 2
    result = {}
    for team, opponent in (teams, teams[::-1]):
        own, opp = counts[team], counts[opponent]
        result[team] = {
            "DEF_RTG": 100 * opp["PTS"] / possessions,
            "OPP_PTS_OFF_TOV": 100 * opp["OFF_TOV"] / possessions,
            "OPP_PTS_2ND_CHANCE": 100 * opp["2ND_CHANCE"] / possessions,
            "OPP_PTS_PAINT": 100 * opp["PAINT"] / possessions,
            "STL_PCT": 100 * own["STL"] / possessions,
            "BLK_PCT": 100 * own["BLK"] / max(opp["FG2A"], 1),
        }
    return result


def season_defense(year, game_ids, use_archive):
    """
    {GAME_ID: {team_id: DEFENSE_COLS}} for a season's games. Saved next to the
    lineups, so each game is only ever worked out once.
    """
    path = os.path.join(nba_lineups.CACHE_DIR, f"defense_{year}.pkl")
    found = {}
    if os.path.exists(path):
        with open(path, "rb") as f:
            found = pickle.load(f)
    wanted = [game for game in dict.fromkeys(game_ids) if game not in found]
    if not wanted:
        return found

    plays = nba_lineups.get_plays(year, wanted, use_archive)
    failed = 0
    for game in wanted:
        try:
            found[game] = game_defense(plays[game])
        except Exception:  # not downloaded, or not in the usual format
            failed += 1
    if failed:
        print(f"Warning: no defensive stats for {failed} games")
    nba_lineups.save_cache(path, found)
    return found


def add_defense(games, defense):
    """Add DEFENSE_COLS to a season of team games. Unknown games are NaN."""
    games = games.copy()
    unknown = dict.fromkeys(DEFENSE_COLS, float("nan"))
    rows = [defense.get(game, {}).get(team, unknown)
            for game, team in zip(games["GAME_ID"], games["TEAM_ID"])]
    games[DEFENSE_COLS] = pd.DataFrame(
        rows, columns=DEFENSE_COLS).to_numpy(dtype=float)
    return games
