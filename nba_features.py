"""
nba_features.py - Single source of truth for NBA feature engineering.

Both the trainer (nba_game_predictor.py) and the live predictor
(nba_real_time.py) import from here. This is deliberate: the #1 cause of a
model that tests well but predicts badly is train/serve skew - the features
computed at prediction time not matching the ones the model trained on.
By routing both paths through the SAME functions, they cannot diverge.

Design rules that keep this honest:
  * Every feature is LAGGED (shift(1)): a row only ever sees games that
    finished BEFORE it. No future information leaks in.
  * Every feature is reproducible at serve time from completed games: either
    a team's own game log, or (for team strength) the league's results
    replayed in date order. Nothing is faked with placeholders.
  * Matchups are always oriented as team1 = HOME, team2 = AWAY, so the model
    can learn the real home-court base rate and so train == serve.
"""

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from nba_defense import DEFENSE_COLS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ROLL_WINDOWS = (5, 10, 20)

# Per-game box-score columns that LeagueGameFinder / TeamGameLog both return,
# so they are computable identically at train and serve time.
BASE_NUM_COLS = ["PTS", "REB", "AST", "FG_PCT", "FG3_PCT", "PLUS_MINUS", "TOV"]

# Columns we take a rolling standard deviation of (consistency signal).
STD_COLS = ["PTS", "PLUS_MINUS"]
STD_WINDOW = 10

# Defense is steadier than form, so the shortest window is skipped.
DEFENSE_WINDOWS = (10, 20)


def _min_periods(window):
    """Require at least half a window (>=3) before emitting a rolling value."""
    return max(3, window // 2)


# ---------------------------------------------------------------------------
# Travel distance (known before tip-off, so no leakage)
# ---------------------------------------------------------------------------
TEAM_LOCATIONS = {
    'ATL': (33.76, -84.39), 'BOS': (42.36, -71.06), 'BRK': (40.68, -73.97),
    'CHA': (35.23, -80.84), 'CHI': (41.88, -87.63), 'CLE': (41.50, -81.69),
    'DAL': (32.79, -96.81), 'DEN': (39.75, -105.01), 'DET': (42.34, -83.05),
    'GSW': (37.77, -122.39), 'HOU': (29.75, -95.36), 'IND': (39.76, -86.16),
    'LAC': (34.04, -118.27), 'LAL': (34.04, -118.27), 'MEM': (35.13, -90.05),
    'MIA': (25.78, -80.19), 'MIL': (43.04, -87.92), 'MIN': (44.98, -93.27),
    'NOP': (29.95, -90.08), 'NYK': (40.75, -73.99), 'OKC': (35.46, -97.52),
    'ORL': (28.54, -81.38), 'PHI': (39.90, -75.17), 'PHX': (33.45, -112.07),
    'POR': (45.53, -122.66), 'SAC': (38.58, -121.50), 'SAS': (29.43, -98.44),
    'TOR': (43.64, -79.38), 'UTA': (40.77, -111.89), 'WAS': (38.90, -77.02),
    # Legacy / alternate abbreviations
    'BKN': (40.68, -73.97), 'NJN': (40.73, -74.17), 'NOH': (29.95, -90.08),
    'SEA': (47.62, -122.35), 'VAN': (49.28, -123.11), 'CHH': (35.23, -80.84),
    'NOK': (29.95, -90.08), 'PHO': (33.45, -112.07),
}


def haversine_distance(lat1, lon1, lat2, lon2):
    """Great-circle distance between two lat/lon points, in miles."""
    R = 3959
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def travel_distance(team_abbr, opponent_abbr, is_home):
    """Miles the team travels to play this game (0 when at home)."""
    if is_home:
        return 0.0
    a = TEAM_LOCATIONS.get(team_abbr)
    b = TEAM_LOCATIONS.get(opponent_abbr)
    if a and b:
        return float(haversine_distance(a[0], a[1], b[0], b[1]))
    return 0.0


def _opponent_abbr_from_matchup(matchup):
    """'GSW vs. LAL' or 'GSW @ LAL' -> 'LAL'. Returns None if unparseable."""
    if not isinstance(matchup, str) or not matchup.strip():
        return None
    return matchup.split()[-1]


# ---------------------------------------------------------------------------
# Core: per-team lagged rolling features
# ---------------------------------------------------------------------------
def add_rolling_features(df):
    """
    Add lagged rolling features to a game log.

    Works for any number of teams: features are computed per TEAM_ID, so the
    same function serves both the full multi-season training log and a single
    team's recent log at prediction time.

    Expects columns: TEAM_ID, GAME_DATE (datetime), WL, MATCHUP,
    TEAM_ABBREVIATION, and the BASE_NUM_COLS. Rows with NaN box-score values
    (e.g. an appended 'upcoming game' stub) are tolerated - their features are
    computed purely from prior games, which is exactly what we want at serve.
    """
    df = df.sort_values(["TEAM_ID", "GAME_DATE"]).copy()

    grp = df.groupby("TEAM_ID")

    # Rolling means
    for window in ROLL_WINDOWS:
        mp = _min_periods(window)
        for col in BASE_NUM_COLS:
            if col in df.columns:
                df[f"{col}_roll{window}"] = grp[col].transform(
                    lambda s, w=window, m=mp: s.shift(1).rolling(w, min_periods=m).mean()
                )

    for window in DEFENSE_WINDOWS:
        mp = _min_periods(window)
        for col in DEFENSE_COLS:
            if col in df.columns:
                df[f"{col}_roll{window}"] = grp[col].transform(
                    lambda s, w=window, m=mp: s.shift(1).rolling(w, min_periods=m).mean()
                )

    # Rolling std (consistency) on a single window
    mp = _min_periods(STD_WINDOW)
    for col in STD_COLS:
        if col in df.columns:
            df[f"{col}_std{STD_WINDOW}"] = grp[col].transform(
                lambda s, m=mp: s.shift(1).rolling(STD_WINDOW, min_periods=m).std()
            )

    # Win indicator + lagged win percentage
    df["WIN_BINARY"] = (df["WL"] == "W").astype("float")
    grp = df.groupby("TEAM_ID")  # regroup now that WIN_BINARY exists
    for window in ROLL_WINDOWS:
        mp = _min_periods(window)
        df[f"WIN_PCT_roll{window}"] = grp["WIN_BINARY"].transform(
            lambda s, w=window, m=mp: s.shift(1).rolling(w, min_periods=m).mean()
        )

    # Recent momentum (last 3 games, lagged)
    df["momentum_3game"] = grp["WIN_BINARY"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )

    # Win streak going INTO each game (capped at 10). No leakage: the current
    # game's result is added only after that game's value is recorded.
    streak_col = np.zeros(len(df))
    pos = {idx: i for i, idx in enumerate(df.index)}
    for _, team_df in df.groupby("TEAM_ID"):
        streak = 0
        for idx, win in zip(team_df.index, team_df["WIN_BINARY"]):
            streak_col[pos[idx]] = min(streak, 10)
            if win == 1:
                streak += 1
            elif win == 0:
                streak = 0
            # NaN (stub row) leaves streak unchanged
    df["win_streak"] = streak_col

    # Rest days = gap since previous game (clipped); back-to-back flag
    df["rest_days"] = grp["GAME_DATE"].transform(lambda s: s.diff().dt.days)
    df["rest_days"] = df["rest_days"].fillna(3).clip(0, 7)
    df["is_b2b"] = (df["rest_days"] <= 1).astype(int)

    # Home indicator (known pre-game)
    df["is_home"] = df["MATCHUP"].fillna("").str.contains("vs").astype(int)

    # Travel distance for this game (known pre-game)
    travel = []
    for _, row in df.iterrows():
        opp = _opponent_abbr_from_matchup(row.get("MATCHUP", ""))
        travel.append(travel_distance(row.get("TEAM_ABBREVIATION"), opp, bool(row["is_home"])))
    df["travel_distance"] = travel

    return df


# The per-team feature columns produced above that we diff between the two
# teams. Anything not listed here is metadata, not a feature.
def per_team_feature_columns():
    cols = []
    for window in ROLL_WINDOWS:
        for col in BASE_NUM_COLS:
            cols.append(f"{col}_roll{window}")
        cols.append(f"WIN_PCT_roll{window}")
    cols += [f"{col}_roll{window}" for window in DEFENSE_WINDOWS for col in DEFENSE_COLS]
    for col in STD_COLS:
        cols.append(f"{col}_std{STD_WINDOW}")
    cols += ["win_streak", "rest_days", "is_b2b", "momentum_3game",
             "travel_distance"]
    return cols


# ---------------------------------------------------------------------------
# Team strength: Elo, season-long point margin, opponent-adjusted ratings
# ---------------------------------------------------------------------------
STRENGTH_COLS = ["elo", "season_margin", "rating_short", "rating_long"]

ELO_START = 1500.0
ELO_K = 20.0              # how fast ratings move
ELO_HOME_ADVANTAGE = 100.0
ELO_CARRYOVER = 0.75      # share of a rating kept between seasons
ELO_SEASON_MEAN = 1505.0
MARGIN_PRIOR_GAMES = 10   # pulls early-season margins toward 0

# Days until a game counts half as much in the opponent-adjusted ratings
RATING_HALF_LIVES = {"rating_short": 40, "rating_long": 150}
RATING_SHRINK = 4.0       # pulls ratings toward 0 when there are few games
RATING_MAX_MARGIN = 25    # blowouts beyond this add nothing
RATING_MAX_GAP_DAYS = 45  # the summer break fades old games by at most this
MAX_TEAMS = 40


class OpponentAdjustedRatings:
    """
    Points better than an average team, given who each team has played.

    Every game says: home rating - away rating + home edge = margin. Solving
    all of those equations together (weighted least squares, recent games
    counting more) gives the ratings.
    """

    def __init__(self, half_life):
        self.half_life = half_life
        self.index = {}  # team_id -> row; row 0 is the home edge
        self.lhs = np.zeros((MAX_TEAMS + 1, MAX_TEAMS + 1))
        self.rhs = np.zeros(MAX_TEAMS + 1)
        self.solved = np.zeros(MAX_TEAMS + 1)
        self.date = None

    def _row(self, team_id):
        return self.index.setdefault(team_id, len(self.index) + 1)

    def advance_to(self, date):
        """Solve using games before `date`. Call before reading rating()."""
        if self.date is not None:
            if date == self.date:
                return
            days = min((date - self.date).days, RATING_MAX_GAP_DAYS)
            fade = 0.5 ** (days / self.half_life)
            self.lhs *= fade
            self.rhs *= fade
        self.date = date
        self.solved = np.linalg.solve(
            self.lhs + RATING_SHRINK * np.eye(len(self.rhs)), self.rhs)

    def rating(self, team_id):
        return float(self.solved[self._row(team_id)])

    def record_game(self, home_id, away_id, margin):
        game = np.zeros(len(self.rhs))
        game[0], game[self._row(home_id)], game[self._row(away_id)] = 1, 1, -1
        self.lhs += np.outer(game, game)
        self.rhs += game * np.clip(margin, -RATING_MAX_MARGIN, RATING_MAX_MARGIN)


class TeamStrength:
    """
    Running team ratings. For each game: advance_to() its date, read
    features(), then record it.
    """

    def __init__(self, elo=None):
        self.elo = dict(elo or {})
        self.margins = {}  # team_id -> (total point margin, games)
        self.adjusted = {name: OpponentAdjustedRatings(half_life)
                         for name, half_life in RATING_HALF_LIVES.items()}

    def start_season(self):
        """Pull ratings part way back to average and reset season margins."""
        self.elo = {t: ELO_CARRYOVER * e + (1 - ELO_CARRYOVER) * ELO_SEASON_MEAN
                    for t, e in self.elo.items()}
        self.margins = {}

    def advance_to(self, date):
        for ratings in self.adjusted.values():
            ratings.advance_to(pd.Timestamp(date))

    def features(self, team_id):
        total, games = self.margins.get(team_id, (0.0, 0))
        feats = {"elo": self.elo.get(team_id, ELO_START),
                 "season_margin": total / (games + MARGIN_PRIOR_GAMES)}
        feats.update({name: ratings.rating(team_id)
                      for name, ratings in self.adjusted.items()})
        return feats

    def record_game(self, home_id, away_id, home_pts, away_pts):
        home_elo = self.elo.get(home_id, ELO_START)
        away_elo = self.elo.get(away_id, ELO_START)
        margin = float(home_pts - away_pts)
        home_won = margin > 0

        edge = home_elo + ELO_HOME_ADVANTAGE - away_elo
        expected = 1 / (1 + 10 ** (-edge / 400))
        # Bigger wins count more, but less so when the favorite wins.
        winner_edge = edge if home_won else -edge
        size = (abs(margin) + 3) ** 0.8 / (7.5 + 0.006 * winner_edge)
        change = ELO_K * size * (home_won - expected)
        self.elo[home_id] = home_elo + change
        self.elo[away_id] = away_elo - change

        for team_id, m in ((home_id, margin), (away_id, -margin)):
            total, games = self.margins.get(team_id, (0.0, 0))
            self.margins[team_id] = (total + m, games + 1)
        for ratings in self.adjusted.values():
            ratings.record_game(home_id, away_id, margin)


def add_strength_features(games, strength):
    """
    Add each team's PRE-GAME strength to one season of league games, updating
    `strength` as it goes. Seasons must be passed in order.
    """
    strength.start_season()
    games = games.copy()
    for col in STRENGTH_COLS:
        games[col] = np.nan

    is_home = games["MATCHUP"].str.contains("vs")
    cols = ["GAME_ID", "GAME_DATE", "TEAM_ID", "PTS"]
    home = games.loc[is_home, cols].rename_axis("row").reset_index()
    away = games.loc[~is_home, cols].rename_axis("row").reset_index()
    # Neutral-site games list both teams as away; training skips them, so do we.
    away = away[~away["GAME_ID"].duplicated(keep=False)]
    pairs = home.merge(away, on="GAME_ID", suffixes=("_h", "_a"), validate="1:1")

    rows, values = [], []
    for g in pairs.sort_values(["GAME_DATE_h", "GAME_ID"]).itertuples():
        strength.advance_to(g.GAME_DATE_h)
        for row, team_id in ((g.row_h, g.TEAM_ID_h), (g.row_a, g.TEAM_ID_a)):
            rows.append(row)
            values.append(strength.features(team_id))
        strength.record_game(g.TEAM_ID_h, g.TEAM_ID_a, g.PTS_h, g.PTS_a)

    if rows:
        games.loc[rows, STRENGTH_COLS] = pd.DataFrame(values)[STRENGTH_COLS].to_numpy()
    return games


# ---------------------------------------------------------------------------
# Missing players
# ---------------------------------------------------------------------------
ABSENCE_COLS = ["missing_now", "missing_recent", "missing_defense",
                "missing_defense_recent", "available_talent"]

REGULAR_MIN_MINUTES = 15  # average minutes that make a player a regular
PLAYER_GAMES = 20         # games used for a player's averages
TEAM_GAMES = 10           # a regular has played in one of these
RETURN_GAMES = 41         # a regular out for longer than that may still return
REPLACEMENT_RATING = -2.0  # rating of a player any team could sign


def game_score(p):
    """Hollinger game score: one number for a player's box score."""
    return (p["PTS"] + 0.4 * p["FGM"] - 0.7 * p["FGA"] - 0.4 * (p["FTA"] - p["FTM"])
            + 0.7 * p["OREB"] + 0.3 * p["DREB"] + p["STL"] + 0.7 * p["AST"]
            + 0.7 * p["BLK"] - 0.4 * p["PF"] - p["TOV"])


def defense_score(p):
    """The defensive part of the game score."""
    return p["STL"] + 0.7 * p["BLK"] + 0.3 * p["DREB"] - 0.4 * p["PF"]


class PlayerTracker:
    """Who each team's regulars are, going into its next game."""

    def __init__(self):
        self.names = {}
        self.team = {}  # player_id -> team last played for
        # player_id -> (minutes, game score, defense score) of each game
        self.recent = defaultdict(lambda: deque(maxlen=PLAYER_GAMES))
        self.start_season()

    def start_season(self):
        self.lineups = defaultdict(lambda: deque(maxlen=RETURN_GAMES))
        self.missed = defaultdict(lambda: deque(maxlen=TEAM_GAMES))

    def _averages(self, team_id, games):
        """
        {player_id: average (minutes, game score, defense score)} for regulars
        who played in one of the team's last `games`.
        """
        found = {}
        for player in set().union(*list(self.lineups[team_id])[-games:]):
            if self.team[player] != team_id:
                continue  # traded away
            minutes, score, defense = np.mean(self.recent[player], axis=0)
            if minutes >= REGULAR_MIN_MINUTES:
                found[player] = (float(minutes), max(float(score), 0.0),
                                 max(float(defense), 0.0))
        return found

    def regulars(self, team_id):
        """{player_id: average game score} for the team's current regulars."""
        return {p: score for p, (_, score, _) in
                self._averages(team_id, TEAM_GAMES).items()}

    def long_absent(self, team_id):
        """Regulars out for so long that the team's recent form is without them."""
        return set(self._averages(team_id, RETURN_GAMES)) - set(self.regulars(team_id))

    def missed_last_game(self, team_id):
        lineups = self.lineups[team_id]
        return set(self.regulars(team_id)) - lineups[-1] if lineups else set()

    def missing_recent(self, team_id):
        """Average (game score, defense score) missing over recent games."""
        missed = self.missed[team_id]
        return tuple(np.mean(missed, axis=0).tolist()) if missed else (0.0, 0.0)

    def absence_features(self, team_id, chance_out, ratings):
        """
        ABSENCE_COLS going into a game. chance_out: {player_id: 0 to 1}, for
        regulars, or long absent players, who may miss it. ratings: an
        nba_lineups.PlayerRatings.

        A long absent player is not missing, as the team's form already shows
        life without them, but does add talent when they return.
        """
        current = self.regulars(team_id)
        missing = missing_defense = talent = 0.0
        for player, (minutes, score, defense) in self._averages(
                team_id, RETURN_GAMES).items():
            out = chance_out.get(player, 0.0)
            value = max(ratings.rating(player) - REPLACEMENT_RATING, 0.0)
            talent += (1 - out) * value * minutes / 48
            if player in current:
                missing += out * score
                missing_defense += out * defense
        recent, recent_defense = self.missing_recent(team_id)
        return {"missing_now": float(missing), "missing_recent": recent,
                "missing_defense": float(missing_defense),
                "missing_defense_recent": recent_defense,
                "available_talent": float(talent)}

    def record_game(self, team_id, players, defense=None):
        """
        players: (player_id, name, minutes, game score) for all who played.
        defense: {player_id: defense score}.
        """
        played = {p[0] for p in players}
        absent = [(score, d) for p, (_, score, d) in
                  self._averages(team_id, TEAM_GAMES).items() if p not in played]
        self.missed[team_id].append((sum(s for s, _ in absent), sum(d for _, d in absent)))
        self.lineups[team_id].append(played)
        for player, name, minutes, score in players:
            self.names[player] = name
            self.team[player] = team_id
            self.recent[player].append((minutes, score, (defense or {}).get(player, 0.0)))


def replay_players(players, tracker, ratings=None, stints=None):
    """
    Run one season of player box scores through the tracker, in date order.
    With ratings, updates those too and returns {(GAME_ID, TEAM_ID): that
    team's ABSENCE_COLS}, counting regulars who did not play as missing.
    stints: {GAME_ID: stints} from nba_lineups.
    """
    tracker.start_season()
    players = players[players["MIN"].fillna(0) > 0].copy()
    players["SCORE"] = game_score(players)
    players["DEFENSE"] = defense_score(players)
    result = {}
    for date, day in players.groupby("GAME_DATE"):
        if ratings is not None:
            ratings.advance_to(pd.Timestamp(date))
        for game_id, game in day.groupby("GAME_ID"):
            everyone = []
            for team_id, box in game.groupby("TEAM_ID"):
                rows = list(zip(box["PLAYER_ID"], box["PLAYER_NAME"], box["MIN"], box["SCORE"]))
                if ratings is not None:
                    played = {r[0] for r in rows}
                    known = set(tracker.regulars(team_id)) | tracker.long_absent(team_id)
                    out = {p: 1.0 for p in known if p not in played}
                    result[(game_id, team_id)] = tracker.absence_features(
                        team_id, out, ratings)
                tracker.record_game(team_id, rows,
                                    dict(zip(box["PLAYER_ID"], box["DEFENSE"])))
                everyone += rows
            if ratings is not None:
                ratings.record_game((stints or {}).get(game_id, []), everyone)
    return result


def add_absence_features(games, players, tracker, ratings, stints):
    """Add ABSENCE_COLS to one season of league games."""
    found = replay_players(players, tracker, ratings, stints)
    games = games.copy()
    unknown = dict.fromkeys(ABSENCE_COLS, np.nan)
    values = [found.get(key, unknown) for key in zip(games["GAME_ID"], games["TEAM_ID"])]
    games[ABSENCE_COLS] = pd.DataFrame(values)[ABSENCE_COLS].to_numpy(dtype=float)
    return games


# ---------------------------------------------------------------------------
# Matchup-level features (team1 = HOME, team2 = AWAY)
# ---------------------------------------------------------------------------
def build_matchup_features(home_feats, away_feats):
    """
    Combine two per-team feature dicts/Series into one matchup feature dict,
    always oriented home - away. Identical at train and serve time.
    """
    feats = {}
    for col in per_team_feature_columns() + STRENGTH_COLS + ABSENCE_COLS:
        h = home_feats.get(col, np.nan)
        a = away_feats.get(col, np.nan)
        if pd.notna(h) and pd.notna(a):
            feats[f"diff_{col}"] = float(h) - float(a)

    # Interaction terms
    # Unknown form (too few games) is neutral; a real 0.0 must stay 0.0.
    home_form = home_feats.get("WIN_PCT_roll10", np.nan)
    feats["home_form"] = float(home_form) if pd.notna(home_form) else 0.5
    feats["rest_advantage"] = float(home_feats.get("rest_days", 3)) - \
                              float(away_feats.get("rest_days", 3))

    # Only the away team travels; weight harder on a back-to-back.
    away_fatigue = float(away_feats.get("travel_distance", 0)) * \
        (1.0 if away_feats.get("is_b2b", 0) else 0.5)
    feats["travel_fatigue_diff"] = -away_fatigue  # negative = disadvantage to away

    return feats


def matchup_feature_columns():
    """Full ordered list of matchup feature names (pre feature-selection)."""
    cols = [f"diff_{c}" for c in per_team_feature_columns() + STRENGTH_COLS + ABSENCE_COLS]
    cols += ["home_form", "rest_advantage", "travel_fatigue_diff"]
    return cols


# ---------------------------------------------------------------------------
# Serve-time helper: features for an UPCOMING (unplayed) game
# ---------------------------------------------------------------------------
def upcoming_team_features(team_log, team_abbr, upcoming_date, is_home, opponent_abbr):
    """
    Compute a team's features going INTO an unplayed game, using the EXACT
    same code path as training.

    team_log : DataFrame of that team's recent COMPLETED games (the columns
               LeagueGameFinder/TeamGameLog return).
    Returns  : dict of that team's per-team features for the upcoming game.

    Trick: append a stub row for the upcoming game (NaN stats), run
    add_rolling_features, and read the stub row back. Because every feature is
    shift(1)-lagged, the stub's features are built from all completed games -
    precisely matching how a historical row is built during training.
    """
    log = team_log.copy()
    log["GAME_DATE"] = pd.to_datetime(log["GAME_DATE"])

    matchup_str = f"{team_abbr} vs. {opponent_abbr}" if is_home else f"{team_abbr} @ {opponent_abbr}"
    stub = {
        "TEAM_ID": log["TEAM_ID"].iloc[0],
        "TEAM_ABBREVIATION": team_abbr,
        "GAME_DATE": pd.to_datetime(upcoming_date),
        "MATCHUP": matchup_str,
        "WL": np.nan,
    }
    for col in BASE_NUM_COLS + DEFENSE_COLS:
        stub[col] = np.nan

    ext = pd.concat([log, pd.DataFrame([stub])], ignore_index=True)
    ext = add_rolling_features(ext)

    last = ext.sort_values("GAME_DATE").iloc[-1]
    return {col: last.get(col) for col in per_team_feature_columns() + ["is_b2b", "is_home"]}