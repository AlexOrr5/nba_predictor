"""
nba_injuries.py - Reads the NBA's official injury report.

The league posts a PDF every 15 minutes listing each player who may miss a
game. This finds the latest one and works out how likely each regular is to
sit out.
"""

import re
import unicodedata
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pypdfium2
import requests
from nba_api.stats.static import teams

REPORT_URL = ("https://ak-static.cms.nba.com/referee/injury/"
              "Injury-Report_{:%Y-%m-%d_%I_%M%p}.pdf")
REPORT_LOOKBACK = 24  # how many 15-minute slots to look back through

# How likely each status is to mean the player sits out
CHANCE_OUT = {"out": 1.0, "doubtful": 0.75, "questionable": 0.5,
              "probable": 0.1, "available": 0.0}
# With no report, a regular who missed the last game probably misses this one
CHANCE_STILL_OUT = 0.75

_TEAMS = {t["abbreviation"]: t for t in teams.get_teams()}


def team_id(abbr):
    return _TEAMS.get(abbr, {}).get("id")


def _simplify(text):
    """Lowercase with no accents, spaces or punctuation, except commas."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[\s.'\-]", "", text).lower()


class InjuryReport:
    """One day's section of a report."""

    def __init__(self, text):
        self.text = _simplify(text)

    def has_team(self, abbr):
        """True if the team is on the schedule and has sent in its list."""
        a = abbr.lower()
        if f"{a}@" not in self.text and f"@{a}" not in self.text:
            return False
        name = _TEAMS[abbr]["full_name"].replace("Los Angeles Clippers", "LA Clippers")
        return _simplify(name) + "notyetsubmitted" not in self.text

    def status(self, player_name):
        """The player's listed status, or None if they are not listed."""
        words = [_simplify(w) for w in player_name.split()]
        for i in range(1, len(words)):  # reports use "Last Jr., First"
            listed = "".join(words[i:]) + "," + "".join(words[:i])
            match = re.search(re.escape(listed) + f"({'|'.join(CHANCE_OUT)})", self.text)
            if match:
                return match[1]
        return None


def parse_report(text, game_date):
    """Pick out game_date's section. None if the report does not cover it."""
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"InjuryReport:\d\d/\d\d/\d\d\d\d:\d\d[AP]M", "", text)
    text = re.sub(r"Page\d+of\d+", "", text)
    text = text.replace("GameDateGameTimeMatchupTeamPlayerNameCurrentStatusReason", "")
    _, found, section = text.partition(f"{game_date:%m/%d/%Y}")
    if not found:
        return None
    return InjuryReport(re.split(r"\d\d/\d\d/20\d\d", section)[0])


def read_pdf(data):
    pdf = pypdfium2.PdfDocument(data)
    try:
        return "".join(page.get_textpage().get_text_range() for page in pdf)
    finally:
        pdf.close()


def fetch_latest_report(game_date):
    """The newest published report's section for game_date, or None."""
    now = datetime.now(ZoneInfo("America/New_York"))
    slot = now.replace(minute=now.minute // 15 * 15)
    for _ in range(REPORT_LOOKBACK):
        response = requests.get(REPORT_URL.format(slot), timeout=20,
                                headers={"User-Agent": "Mozilla/5.0"})
        if response.status_code == 200:
            return parse_report(read_pdf(response.content), game_date)
        if response.status_code not in (403, 404):  # those mean not published
            response.raise_for_status()
        slot -= timedelta(minutes=15)
    return None


def chances_out(report, tracker, abbr):
    """
    Returns ({player_id: chance of missing the game}, {player name: status})
    for a team's regulars. Without a report for the team, statuses is None and
    the chances come from who missed the last game.

    Long absent players count as out unless the report says they may play. Not
    being listed is no sign of a return: they may have been waived or benched.
    """
    team = team_id(abbr)
    chances = dict.fromkeys(tracker.long_absent(team), 1.0)
    if report is None or not report.has_team(abbr):
        chances.update(dict.fromkeys(tracker.missed_last_game(team), CHANCE_STILL_OUT))
        return chances, None

    statuses = {}
    for player in chances:
        status = report.status(tracker.names[player])
        if status and status != "out":
            chances[player] = CHANCE_OUT[status]
            statuses[tracker.names[player]] = status
    for player in tracker.regulars(team):
        status = report.status(tracker.names[player])
        if status:
            chances[player] = CHANCE_OUT[status]
            statuses[tracker.names[player]] = status
    return chances, statuses
