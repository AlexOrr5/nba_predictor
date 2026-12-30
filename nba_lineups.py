"""
nba_lineups.py - Rates players by how their team does while they play.

Works out who was on the court from play-by-play, then rates each player from it.

A game becomes a list of stints: stretches where the same ten players were on
the court, with how long it lasted and how much the home team won it by.

Play-by-play has two gaps, both filled in here with the box score:
  * substitutions name the player coming in only by surname
  * nobody says who starts the 2nd, 3rd and 4th quarters or overtime
"""

import io
import os
import pickle
import re
import tarfile
import unicodedata
from collections import defaultdict, namedtuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from nba_api.stats.endpoints import playbyplayv3

# Whole seasons in one file each: https://github.com/shufinskiy/nba_data
ARCHIVE_URL = ("https://github.com/shufinskiy/nba_data/raw/main/datasets/"
               "nbastatsv3_{}.tar.xz")
CACHE_DIR = "lineup_cache"

Stint = namedtuple("Stint", "home away seconds margin")  # margin: home - away

SUBSTITUTION = re.compile(r"SUB:\s*(.*?)\s+FOR\s")
# Things a player can do, or be charged with, from the bench
BENCH_ACTIONS = {"Ejection", "Timeout", "Instant Replay", "Violation", "period"}


def _plain(name):
    """Lower case, without accents or punctuation, so spellings match."""
    name = unicodedata.normalize("NFKD", str(name))
    name = "".join(c for c in name if not unicodedata.combining(c))
    return re.sub(r"[^a-z ]", "", name.lower().replace("-", " ")).split()


def _find_player(short, names, exclude):
    """
    The player a substitution means by "Curry", "S. Curry" or "Smith Jr.".
    names: {player_id: full name}. None if nobody, or more than one, fits.
    """
    want = _plain(short)
    found = []
    for player, full in names.items():
        if player in exclude or not want:
            continue
        have = _plain(full)
        if have[-len(want):] == want:
            found.append((2, player))
        elif len(want) > 1 and have[0].startswith(want[0]) and \
                have[-len(want) + 1:] == want[1:]:
            found.append((2, player))
        # "Smith" for "Jabari Smith Jr", or the reverse
        elif _no_suffix(have)[-1:] == _no_suffix(want)[-1:] and (
                len(_no_suffix(want)) == 1 or have[0].startswith(want[0])):
            found.append((1, player))
    best = [p for rank, p in found if rank == max(found)[0]]
    return best[0] if len(best) == 1 else None


def _no_suffix(words):
    return [w for w in words if w not in ("jr", "sr", "ii", "iii", "iv")] or words


def _seconds_left(clock):
    minutes, seconds = re.match(r"PT(\d+)M([\d.]+)S", clock).groups()
    return 60 * int(minutes) + float(seconds)


def _parse(events, teams, names):
    """
    Returns {period: [(seconds left, kind, team, player, player in, home lead)]}
    where kind is "sub", "act" (proof the player is on the court) or "score".
    """
    periods, lead, total = defaultdict(list), 0, 0
    team_of = {p: t for t in teams for p in names[t]}
    for e in events.sort_values("actionId").itertuples():
        try:  # the score is blank, or 0-0, on plays that did not change it
            home_pts, away_pts = int(float(e.scoreHome)), int(float(e.scoreAway))
            if home_pts + away_pts > total:
                lead, total = home_pts - away_pts, home_pts + away_pts
        except (TypeError, ValueError):
            pass
        left, player = _seconds_left(e.clock), int(e.personId or 0)
        team, kind, new = team_of.get(player), "score", None
        if team is not None:
            if e.actionType == "Substitution":
                kind = "sub"
                match = SUBSTITUTION.match(str(e.description))
                new = _find_player(match.group(1), names[team], {player}) if match else None
            elif e.actionType not in BENCH_ACTIONS and "Technical" not in str(e.subType):
                kind = "act"
        periods[int(e.period)].append((left, kind, team, player, new, lead))
    return periods


def _known_starters(plays, teams):
    """Players who must have started the period: they act before being subbed in."""
    starters, entered = {t: [] for t in teams}, set()
    for _, kind, team, player, new, _ in plays:
        if kind == "score":
            continue
        if player not in entered and player not in starters[team] and len(starters[team]) < 5:
            starters[team].append(player)
        if kind == "sub" and new is not None:
            entered.add(new)
    return starters


def _walk(plays, starters, length, start_lead):
    """Yield (on court, seconds, change in home lead) between substitutions."""
    court = {t: set(s) for t, s in starters.items()}
    since, lead_then, lead = length, start_lead, start_lead
    # Free throws belong to the players on court for the foul, so anyone subbed
    # in between shots comes in after them.
    plays = sorted(plays, key=lambda p: (-p[0], p[1] == "sub"))
    for left, kind, team, player, new, now in plays:
        if kind == "sub":
            if left < since or lead != lead_then:
                yield court, since - left, lead - lead_then
                since, lead_then = left, lead
            court = {t: set(s) for t, s in court.items()}
            court[team].discard(player)
            if new is not None:
                court[team].add(new)
        else:
            lead = now
    yield court, since, lead - lead_then


def game_stints(events, box):
    """
    Returns the game's Stints.

    events: one game of play-by-play (playbyplayv3 columns).
    box:    the same game's player box scores.
    Stretches where either side can't be pinned down to five are left out.
    """
    # Not from the box score, which calls both teams away at a neutral site.
    sides = events[events["teamId"] != 0].groupby("location")["teamId"].first()
    teams = home_id, away_id = int(sides["h"]), int(sides["v"])
    box = box[box["MIN"].fillna(0) > 0]
    names = {t: dict(zip(b["PLAYER_ID"], b["PLAYER_NAME"]))
             for t, b in ((t, box[box["TEAM_ID"] == t]) for t in teams)}
    owed = {p: 60.0 * m for p, m in zip(box["PLAYER_ID"], box["MIN"])}

    periods, lead = [], 0
    for number, plays in sorted(_parse(events, teams, names).items()):
        length = 720 if number <= 4 else 300
        starters = _known_starters(plays, teams)
        periods.append((plays, starters, length, lead))
        lead = plays[-1][-1]
        for court, seconds, _ in _walk(plays, starters, length, 0):
            for player in court[home_id] | court[away_id]:
                owed[player] -= seconds

    # A starter with no plays all period: whoever is most short of their minutes.
    stints = []
    for plays, starters, length, start_lead in periods:
        subbed_in = {new for *_, new, _ in plays if new is not None}
        for team in teams:
            while len(starters[team]) < 5:
                spare = [p for p in names[team]
                         if p not in starters[team] and p not in subbed_in]
                if not spare:
                    break
                player = max(spare, key=owed.get)
                starters[team].append(player)
                owed[player] -= length
        for court, seconds, change in _walk(plays, starters, length, start_lead):
            home, away = court[home_id], court[away_id]
            if len(home) == len(away) == 5 and (seconds > 0 or change):
                stints.append(Stint(tuple(sorted(home)), tuple(sorted(away)),
                                    seconds, change))
    return stints


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def _download_archive(year):
    """{game id: play-by-play} for a finished season. Empty if there is no file."""
    response = requests.get(ARCHIVE_URL.format(year), timeout=120)
    if response.status_code == 404:
        return {}
    response.raise_for_status()
    with tarfile.open(fileobj=io.BytesIO(response.content)) as tar:
        table = next(m for m in tar if m.name.endswith(".csv"))
        plays = pd.read_csv(tar.extractfile(table), low_memory=False)
    plays["actionType"] = plays["actionType"].str.strip()  # padded in old seasons
    return {f"{game:010d}": g for game, g in plays.groupby("gameId")}


def _download_game(game_id):
    """One game's play-by-play, or None if it can't be downloaded."""
    for _ in range(3):
        try:
            return playbyplayv3.PlayByPlayV3(
                game_id=game_id, timeout=30).get_data_frames()[0]
        except Exception:
            continue
    return None


_held = {}  # {year: {game id: play-by-play}}, the last season downloaded


def get_plays(year, game_ids, use_archive):
    """
    {game id: play-by-play}, None for games that can't be downloaded. Keeps the
    latest season, as lineups and defense both need the same games.
    """
    if year not in _held:
        _held.clear()
        _held[year] = _download_archive(year) if use_archive else {}
    plays = _held[year]
    wanted = [game for game in game_ids if plays.get(game) is None]
    if wanted:
        print(f"Downloading play-by-play for {len(wanted)} games...")
        with ThreadPoolExecutor(3) as pool:
            plays.update(zip(wanted, pool.map(_download_game, wanted)))
    return plays


def save_cache(path, data):
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(data, f)
    os.replace(path + ".tmp", path)


def season_stints(year, players, use_archive):
    """
    {GAME_ID: stints} for every game in `players`, a season of box scores.
    Games are saved in CACHE_DIR, so each is only ever downloaded once.
    """
    path = os.path.join(CACHE_DIR, f"stints_{year}.pkl")
    stints = {}
    if os.path.exists(path):
        with open(path, "rb") as f:
            stints = pickle.load(f)

    boxes = {game: box for game, box in players.groupby("GAME_ID") if game not in stints}
    if not boxes:
        return stints
    plays = get_plays(year, list(boxes), use_archive)

    failed = 0
    for game, box in boxes.items():
        try:
            stints[game] = game_stints(plays[game], box)
        except Exception:  # not downloaded, or not in the usual format
            failed += 1
    if failed:
        print(f"Warning: no lineups for {failed} games, using their box scores only")
    save_cache(path, stints)
    return stints


# ---------------------------------------------------------------------------
# Player ratings
# ---------------------------------------------------------------------------
RATING_HALF_LIFE = 300     # days until a game counts half as much
RATING_SHRINK = 30.0       # pulls players with few minutes toward their prior
BOX_WEIGHT = 0.4           # points per 48 minutes for each point of game score
BOX_PRIOR_MINUTES = 300    # pulls players with few minutes toward average
MAX_GAP_DAYS = 45          # the summer break fades old games by at most this
INACTIVE_DAYS = 400        # players unseen for this long are dropped


class PlayerRatings:
    """
    Points per 48 minutes each player adds compared with an average one.

    Every stint says: home players - away players + home edge = margin. Solving
    all of them together (ridge regression, recent games counting more) splits
    the credit between teammates. Players who always play together can't be told
    apart that way, so everyone starts from a guess based on their box scores.

    Call advance_to() a date, read rating(), then record the date's games.
    """

    def __init__(self, half_life=RATING_HALF_LIFE, shrink=RATING_SHRINK,
                 box_weight=BOX_WEIGHT):
        self.half_life, self.shrink, self.box_weight = half_life, shrink, box_weight
        self.index = {}  # player_id -> row; row 0 is the home edge
        self.lhs = np.zeros((1, 1))
        self.rhs = np.zeros(1)
        self.box = np.zeros((1, 2))  # game score, minutes
        self.seen = [None]           # date each player last played
        self.solved = {}
        self.date = None

    def _add_players(self, players):
        new = [p for p in players if p not in self.index]
        if new:
            grow = (0, len(new))
            self.lhs = np.pad(self.lhs, (grow, grow))
            self.rhs = np.pad(self.rhs, grow)
            self.box = np.pad(self.box, (grow, (0, 0)))
            for p in new:
                self.index[p] = len(self.index) + 1
                self.seen.append(self.date)

    def _drop_inactive(self):
        keep = [p for p, i in self.index.items()
                if (self.date - self.seen[i]).days <= INACTIVE_DAYS]
        if len(keep) < len(self.index):
            rows = [0] + [self.index[p] for p in keep]
            self.lhs = self.lhs[np.ix_(rows, rows)]
            self.rhs, self.box = self.rhs[rows], self.box[rows]
            self.seen = [self.seen[i] for i in rows]
            self.index = {p: n for n, p in enumerate(keep, 1)}

    def advance_to(self, date):
        """Solve using games before `date`."""
        if self.date is not None:
            if date == self.date:
                return
            days = min((date - self.date).days, MAX_GAP_DAYS)
            fade = 0.5 ** (days / self.half_life)
            self.lhs *= fade
            self.rhs *= fade
            self.box *= fade
        self.date = date
        self._drop_inactive()

        score, minutes = self.box.T
        average = score.sum() / max(minutes.sum(), 1.0)
        prior = self.box_weight * 48 * (score - average * minutes) / (
            minutes + BOX_PRIOR_MINUTES)
        prior[0] = 0.0
        found = prior + np.linalg.solve(
            self.lhs + self.shrink * np.eye(len(prior)), self.rhs - self.lhs @ prior)
        self.solved = {p: float(found[i]) for p, i in self.index.items()}

    def rating(self, player):
        return self.solved.get(player, 0.0)

    def record_game(self, stints, players):
        """players: (player_id, name, minutes, game score) for all who played."""
        self._add_players([p[0] for p in players])
        for player, _, minutes, score in players:
            self.box[self.index[player]] += score, minutes
            self.seen[self.index[player]] = self.date
        if not stints:
            return
        on = np.zeros((len(stints), len(self.rhs)))
        on[:, 0] = 1
        for n, s in enumerate(stints):
            on[n, [self.index[p] for p in s.home]] = 1
            on[n, [self.index[p] for p in s.away]] = -1
        used = np.flatnonzero(np.abs(on).sum(axis=0))
        on = on[:, used]
        length = np.array([s.seconds for s in stints]) / 2880
        self.lhs[np.ix_(used, used)] += on.T @ (on * length[:, None])
        self.rhs[used] += on.T @ np.array([float(s.margin) for s in stints])
