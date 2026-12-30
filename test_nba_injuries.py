"""Tests for nba_injuries.py. No network needed. Run with: python -m pytest"""

from datetime import date

import nba_features as nf
import nba_injuries as ni

REPORT = """Injury Report: 12/28/26 05:00 PM Page 1 of 5
Game Date Game Time Matchup Team Player Name Current Status Reason
12/28/2026 07:30 (ET) DAL@LAC Dallas Mavericks Dončić, Luka Out Injury/Illness - Left Calf
Hardaway Jr., Tim Questionable Injury/Illness - Back
LA Clippers NOT YET SUBMITTED
12/29/2026 08:00 (ET) BOS@NYK Boston Celtics Tatum, Jayson Doubtful Rest
"""


def test_reads_statuses_for_the_right_day():
    report = ni.parse_report(REPORT, date(2026, 12, 28))
    assert report.status("Luka Doncic") == "out"
    assert report.status("Tim Hardaway Jr.") == "questionable"
    assert report.status("Kyrie Irving") is None
    assert report.status("Jayson Tatum") is None  # listed for the next day
    assert ni.parse_report(REPORT, date(2026, 12, 29)).status("Jayson Tatum") == "doubtful"


def test_knows_which_teams_have_reported():
    report = ni.parse_report(REPORT, date(2026, 12, 28))
    assert report.has_team("DAL")
    assert not report.has_team("LAC")  # not yet submitted
    assert not report.has_team("BOS")  # not playing that day


def test_date_not_covered():
    assert ni.parse_report(REPORT, date(2027, 1, 5)) is None


def test_chances_out():
    dal, tracker = ni.team_id("DAL"), nf.PlayerTracker()
    luka, tim, kyrie = (1, "Luka Dončić", 35, 30.0), (2, "Tim Hardaway Jr.", 30, 10.0), \
        (3, "Kyrie Irving", 35, 20.0)
    tracker.record_game(dal, [luka, tim, kyrie])
    tracker.record_game(dal, [luka, tim])

    report = ni.parse_report(REPORT, date(2026, 12, 28))
    chances, statuses = ni.chances_out(report, tracker, "DAL")
    assert chances == {1: 1.0, 2: 0.5}
    assert statuses == {"Luka Dončić": "out", "Tim Hardaway Jr.": "questionable"}

    # No report: fall back to who missed the last game.
    chances, statuses = ni.chances_out(None, tracker, "DAL")
    assert chances == {3: 0.75}
    assert statuses is None


def test_long_absent_player_is_out_unless_the_report_says_otherwise():
    dal, tracker = ni.team_id("DAL"), nf.PlayerTracker()
    tim, kyrie, other = (2, "Tim Hardaway Jr.", 30, 10.0), (3, "Kyrie Irving", 35, 20.0), \
        (4, "Someone Else", 30, 10.0)
    tracker.record_game(dal, [tim, kyrie, other])
    for _ in range(nf.TEAM_GAMES):
        tracker.record_game(dal, [other])

    report = ni.parse_report(REPORT, date(2026, 12, 28))
    chances, statuses = ni.chances_out(report, tracker, "DAL")
    assert chances == {2: 0.5, 3: 1.0}  # Kyrie is not listed, which proves nothing
    assert statuses == {"Tim Hardaway Jr.": "questionable"}
    assert ni.chances_out(None, tracker, "DAL") == ({2: 1.0, 3: 1.0}, None)
