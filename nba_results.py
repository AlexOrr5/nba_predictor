"""
nba_results.py - Keeps a record of picks and how they turned out.

nba_real_time.py adds each pick before tip-off. Run this file afterward to
fill in the winners and print the running accuracy.
"""

import os
import sys
from datetime import date

import pandas as pd

PICKS_FILE = "picks.csv"
COLUMNS = ["game_id", "game_date", "picked_at", "home_team", "away_team",
           "predicted_winner", "confidence", "winner"]


def load_picks(path=PICKS_FILE):
    if not os.path.exists(path):
        return pd.DataFrame(columns=COLUMNS)
    text = {c: str for c in COLUMNS if c != "confidence"}
    return pd.read_csv(path, dtype=text)


def record_picks(new, path=PICKS_FILE):
    """Add picks. A newer pick for the same game replaces the earlier one."""
    if not new:
        return
    old = load_picks(path)
    new = pd.DataFrame(new).reindex(columns=COLUMNS)
    old = old[~old["game_id"].isin(new["game_id"])]
    picks = pd.concat([old, new], ignore_index=True) if len(old) else new
    picks.to_csv(path, index=False)


def fill_in_winners(picks, get_games_on):
    """Look up every finished game that has no winner yet."""
    picks = picks.copy()
    picks["winner"] = picks["winner"].astype(object)
    waiting = picks["winner"].isna() & (picks["game_date"] <= str(date.today()))
    for day in picks.loc[waiting, "game_date"].unique():
        games = get_games_on(date.fromisoformat(day))
        for _, g in games.iterrows():
            if g["game_state"] == 3 and g["home_score"] != g["away_score"]:
                winner = g["home_team"] if g["home_score"] > g["away_score"] else g["away_team"]
                picks.loc[waiting & (picks["game_id"] == g["game_id"]), "winner"] = winner
    return picks


def summary(picks, toss_up_below):
    done = picks[picks["winner"].notna()]
    sure = done[done["confidence"] >= toss_up_below]
    lines = []
    for label, group in (("All games", done), (f"{toss_up_below:.0%}+ confidence", sure)):
        if len(group):
            right = int((group["predicted_winner"] == group["winner"]).sum())
            lines.append(f"{label}: {right} of {len(group)} correct ({right / len(group):.1%})")
        else:
            lines.append(f"{label}: no finished games yet")
    if len(done) < len(picks):
        lines.append(f"Waiting on results: {len(picks) - len(done)}")
    return "\n".join(lines)


def main():
    from nba_real_time import TOSS_UP_BELOW, get_games_on

    picks = load_picks()
    if picks.empty:
        print("No picks recorded yet. Run nba_real_time.py before games start.")
        return
    picks = fill_in_winners(picks, get_games_on)
    picks.to_csv(PICKS_FILE, index=False)
    print(summary(picks, TOSS_UP_BELOW))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        sys.exit(f"Error: {e}")
