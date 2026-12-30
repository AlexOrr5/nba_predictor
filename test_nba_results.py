"""Tests for nba_results.py. No network needed. Run with: python -m pytest"""

import pandas as pd

import nba_results as nr


def pick(game_id, winner, confidence, day="2026-01-05"):
    return {"game_id": game_id, "game_date": day, "picked_at": "2026-01-05 18:00",
            "home_team": "Hawks", "away_team": "Bulls",
            "predicted_winner": winner, "confidence": confidence}


def test_newer_pick_replaces_older_one(tmp_path):
    path = tmp_path / "picks.csv"
    nr.record_picks([pick("0022600001", "Hawks", 0.7), pick("0022600002", "Hawks", 0.7)], path)
    nr.record_picks([pick("0022600001", "Bulls", 0.55)], path)
    picks = nr.load_picks(path).set_index("game_id")
    assert len(picks) == 2
    assert picks.loc["0022600001", "predicted_winner"] == "Bulls"


def test_winners_and_summary(tmp_path):
    path = tmp_path / "picks.csv"
    nr.record_picks([pick("1", "Hawks", 0.7), pick("2", "Hawks", 0.55),
                     pick("3", "Hawks", 0.8)], path)

    def games_on(day):
        rows = [("1", 3, 110, 100), ("2", 3, 90, 100), ("3", 2, 50, 40)]
        games = pd.DataFrame(rows, columns=["game_id", "game_state", "home_score", "away_score"])
        return games.assign(home_team="Hawks", away_team="Bulls")

    picks = nr.fill_in_winners(nr.load_picks(path), games_on)
    assert nr.summary(picks, 0.60).splitlines() == [
        "All games: 1 of 2 correct (50.0%)",
        "60%+ confidence: 1 of 1 correct (100.0%)",
        "Waiting on results: 1",
    ]
