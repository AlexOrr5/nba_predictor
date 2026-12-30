# NBA Game Predictor

Predicts the winner of NBA games, and how confident to be in each pick. It uses `nba_api` for box scores, play-by-play to rate players, the NBA's official injury report for who is out, and an XGBoost decision tree model.

| Tested on five seasons (2021-22 to 2025-26) | Accuracy |
|---|---|
| Always picking the home team | 55.3% |
| Always picking the team with the better record | 63.1% |
| All games | **67.1%** |
| Picks at 60% confidence or higher (68% of games) | **72.4%** |
| Picks at 75% confidence or higher (22% of games) | **82.4%** |

Each season was predicted by a model trained only on earlier seasons, using injury reports published before tip-off.

The better record is each team's win % that season going into the game. Ties, including opening night, go to the home team.

**Contents:** [Quick start](#quick-start) · [Statistics used](#statistics-used) · [Trial runs](#trial-runs) · [How it fits together](#how-it-fits-together) · [Limits](#limits)

## Quick start

```bash
pip install numpy pandas scikit-learn xgboost nba_api pypdfium2 pytest
```

| Command | What it does |
|---|---|
| `python nba_real_time.py` | Predicts today's games. Run it close to tip-off, when injury news is final. |
| `python nba_results.py` | Run it the next day to fill in winners and print your accuracy. |
| `python nba_game_predictor.py` | Retrains the model. |
| `python -m pytest` | Runs the tests. |

## Statistics used

Every statistic uses only games played before the one being predicted. Most are compared as **home team minus away team**, so a positive number means the home team's is higher. The model uses 53 of these comparisons.

### Team strength

These matter most: together they carry about 40% of the model's weight.

| Statistic | What it means | How to read it |
|---|---|---|
| Elo rating | Goes up with wins and down with losses. Beating a strong team, or winning big, moves it more. Three quarters of it carries over to the next season. | About 1500 is average |
| Season point margin | Average points won or lost by this season, pulled toward 0 early on. | +5 is strong, -5 is weak |
| Opponent-adjusted rating, short and long | Point margin corrected for who the team played. Older games count less: half as much after 40 days (short) or 150 days (long). | Points better or worse than an average team |

### Recent form

Each is averaged over the last **5, 10 and 20 games**.

| Statistic | What it means |
|---|---|
| Points | Points scored per game |
| Rebounds | Total rebounds per game |
| Assists | Assists per game |
| Turnovers | Turnovers per game |
| Field goal % and three-point % | Shooting accuracy |
| Point margin | Average points won or lost by |
| Win % | Share of games won |

Four more describe how a team is trending:

| Statistic | What it means |
|---|---|
| Consistency | How much points and point margin swing over the last 10 games |
| Momentum | Win % over the last 3 games |
| Win streak | Wins in a row, counted up to 10 |
| Home form | The home team's win % over its last 10 games |

### Defense

Worked out from play-by-play and averaged over the last **10 and 20 games**. All but blocks are per 100 possessions, so fast teams don't look like bad defenses.

| Statistic | What it means |
|---|---|
| Defensive rating | Points allowed |
| Opponent points off turnovers | Points allowed right after losing the ball |
| Opponent second-chance points | Points allowed after an offensive rebound |
| Opponent points in the paint | Points allowed on shots from inside the key |
| Steal % | Steals |
| Block % | Share of the opponent's two-point shots blocked |

### Missing players

A regular is anyone averaging 15 or more minutes. Each one's value is their average [game score](https://en.wikipedia.org/wiki/Game_score), which sums up a box score in one number.

| Statistic | What it means |
|---|---|
| Missing now | Total value of the regulars expected to miss this game |
| Missing recently | Average value missing over the last 10 games, so the model knows whether the team is used to it |
| Missing defense, now and recently | The same two, counting only steals, blocks, defensive rebounds and fouls |

The injury report decides how much of a player's value counts as missing: Out 100%, Doubtful 75%, Questionable 50%, Probable 10%.

A regular who has missed more than 10 games no longer counts as missing, since the team's recent form already shows life without them. If they return within 41 games, their talent counts again. Until the injury report says they may play, they are assumed out.

### Available talent

One statistic adds up how good the regulars expected to play are, using a rating for each player.

| Step | How it works |
|---|---|
| Who was on the court | Play-by-play is split into stretches with the same ten players, and the score change in each |
| Player rating | Points per 48 minutes a player adds compared with an average one. It starts from their box scores, then moves toward how their team does with them on the court, given who else is out there. Games count half as much after 300 days. |
| Available talent | Each regular's rating above a replacement player (-2), times their share of the game, times their chance of playing |

Tested on the same five seasons with and without this statistic:

| | Without | With |
|---|---|---|
| Accuracy | 66.8% | 67.1% |
| Log loss (how good the percentages are, lower is better) | 0.613 | 0.606 |

The better percentages are a clear gain. The extra accuracy is small enough to be luck. Rating players by box scores alone gave a little over half of the log loss gain.

### Schedule

| Statistic | What it means |
|---|---|
| Rest days | Days since the last game, up to 7 |
| Back-to-back | Whether the team also played the day before |
| Travel | Miles from the away team's home city, counted at half unless it is on a back-to-back |

### Did the defense statistics help?

Tested on the same five seasons, with and without the defense, missing defense and returning player changes. Both columns use who actually sat out instead of the injury report, so they can't be compared with the table at the top.

| | Without | With |
|---|---|---|
| Accuracy | 67.2% | 67.5% |
| Log loss (lower is better) | 0.6057 | 0.6042 |

The better percentages are a small but real gain. The extra accuracy is small enough to be luck. Opponent shooting, free throw rate, forced turnovers, defensive rebound % and separate offensive and defensive ratings adjusted for opponent were also tried, and did not clearly help.

## Trial runs

These were run before available talent and the defense statistics were added, so the current model's percentages will differ.

The saved model was run on every game from December 26 to 28, 2026, using the injury report from about 30 minutes before each tip-off. It was not trained on any games from this season.

### Predictions for one night

```
Predictions for Monday, December 28, 2026

Pelicans @ Raptors
  Winner: Raptors (64.7%)
  Raptors out: Scottie Barnes, Tyreke Key

Cavaliers @ Celtics
  Winner: Celtics (83.6%)
  Cavaliers out: Jaylon Tyson

Warriors @ Suns
  Winner: Suns (69.6%)
  Warriors out: De'Anthony Melton, Stephen Curry, Draymond Green, Al Horford
  Suns out: Dillon Brooks

Timberwolves @ Nuggets
  Toss-up, leaning Nuggets (57.1%)
  Timberwolves out: Bones Hyland, Jaylen Clark, Terrence Shannon Jr, Jonathan Kuminga, Joan Beringer
  Nuggets out: Rui Hachimura, DeMar DeRozan, Spencer Jones, Trevon Brazile
```

Picks under 60% confidence are labelled a toss-up. The first three were right; the Timberwolves won the toss-up 113-101.

### The numbers behind three picks

**1. A clear favorite: Celtics, 83.6%. Right, they won 134-120.** The Celtics lead in every strength number and had won 10 straight.

| | Cavaliers (away) | Celtics (home) |
|---|---|---|
| Elo rating | 1514 | **1720** |
| Season point margin | -0.7 | **+7.8** |
| Adjusted rating, short / long | +0.4 / +2.5 | **+6.9 / +6.8** |
| Win %, last 10 | 50% | **100%** |
| Point margin, last 10 | -2.5 | **+14.7** |
| Rebounds, last 10 | 40.8 | **46.5** |
| Missing now | 4.9 | **0.0** |
| Rest days | 1 | **3** |

**2. Injuries in a close matchup: Suns, 69.6%. Right, they won 110-107.** The teams are rated almost evenly, but the Warriors were without Curry, Green, Horford and Melton.

| | Warriors (away) | Suns (home) |
|---|---|---|
| Elo rating | 1463 | **1503** |
| Season point margin | **-0.5** | -1.3 |
| Adjusted rating, short / long | -1.6 / 0.0 | **-0.3 / +0.4** |
| Win %, last 10 | 40% | **50%** |
| Point margin, last 10 | **-0.4** | -2.8 |
| Rebounds, last 10 | **41.6** | 39.4 |
| Missing now | 40.6 | **10.6** |
| Rest days | 1 | **2** |

**3. A confident miss: Rockets, 81.8%. Wrong, the Thunder won 119-102.** The Thunder were missing five regulars, including Shai Gilgeous-Alexander, and won anyway. At 82% confidence, about one pick in five still loses.

| | Thunder (away) | Rockets (home) |
|---|---|---|
| Elo rating | 1589 | **1668** |
| Season point margin | +1.9 | **+6.9** |
| Adjusted rating, short / long | +2.2 / **+6.2** | **+6.1** / +4.7 |
| Win %, last 10 | 60% | **70%** |
| Point margin, last 10 | +2.9 | **+8.4** |
| Rebounds, last 10 | 43.2 | **44.3** |
| Missing now | 57.7 | **0.0** |
| Rest days | 2 | **4** |

Bold marks the better number.

### All 24 games

<details>
<summary>Show every pick and result</summary>

| Date | Game | Pick | Confidence | Score (away-home) | Result |
|---|---|---|---|---|---|
| Dec 26 | Trail Blazers @ Wizards | Trail Blazers | 76.4% | 113-123 | Wrong |
| Dec 26 | Hornets @ Hawks | Hawks | 72.4% | 111-107 | Wrong |
| Dec 26 | Pacers @ Jazz | Pacers | 64.2% | 118-114 | Right |
| Dec 26 | Pelicans @ Nets | Nets | 61.2% | 110-113 | Right |
| Dec 26 | Raptors @ Magic | Magic | 63.8% | 84-94 | Right |
| Dec 26 | Pistons @ Bulls | Pistons | 59.6% | 115-106 | Right |
| Dec 26 | Suns @ Mavericks | Mavericks | 61.9% | 109-117 | Right |
| Dec 26 | Grizzlies @ Clippers | Grizzlies | 68.9% | 122-100 | Right |
| Dec 27 | Thunder @ Rockets | Rockets | 81.8% | 119-102 | Wrong |
| Dec 27 | Wizards @ Cavaliers | Cavaliers | 85.3% | 104-123 | Right |
| Dec 27 | Hornets @ Heat | Heat | 74.1% | 129-123 | Wrong |
| Dec 27 | Nets @ Knicks | Knicks | 83.1% | 106-115 | Right |
| Dec 27 | Bucks @ Magic | Magic | 86.5% | 92-113 | Right |
| Dec 27 | Jazz @ Kings | Jazz | 59.0% | 122-117 | Right |
| Dec 27 | Trail Blazers @ Pistons | Pistons | 59.4% | 97-104 | Right |
| Dec 27 | Hawks @ Spurs | Spurs | 72.9% | 96-132 | Right |
| Dec 27 | Pacers @ Nuggets | Nuggets | 74.1% | 102-125 | Right |
| Dec 27 | Timberwolves @ Warriors | Warriors | 61.7% | 104-105 | Right |
| Dec 27 | 76ers @ Clippers | 76ers | 69.5% | 119-117 | Right |
| Dec 27 | Grizzlies @ Lakers | Lakers | 62.2% | 98-110 | Right |
| Dec 28 | Pelicans @ Raptors | Raptors | 64.7% | 95-108 | Right |
| Dec 28 | Cavaliers @ Celtics | Celtics | 83.6% | 120-134 | Right |
| Dec 28 | Warriors @ Suns | Suns | 69.6% | 107-110 | Right |
| Dec 28 | Timberwolves @ Nuggets | Nuggets | 57.1% | 113-101 | Wrong |

</details>

| Night | Correct |
|---|---|
| December 26 | 6 of 8 |
| December 27 | 10 of 12 |
| December 28 | 3 of 4 |
| **Total** | **19 of 24 (79.2%)** |
| Picks at 60%+ confidence | 16 of 20 (80.0%) |

This was a good three days. Over 24 games luck plays a large part, so expect the five-season figures at the top over time.

## How it fits together

```mermaid
flowchart TD
    API[(nba_api)] --> train["nba_game_predictor.py<br/>(train)"]
    API --> predict["nba_real_time.py<br/>(predict)"]
    pbp[(Play-by-play)] --> lineups["nba_lineups.py<br/>(rate players)"]
    lineups --> train
    lineups --> predict
    pbp --> defense["nba_defense.py<br/>(team defense)"]
    defense --> train
    defense --> predict
    report[(NBA injury report)] --> injuries["nba_injuries.py<br/>(who is out)"]
    injuries --> predict
    features["nba_features.py<br/>(shared statistics)"] --> train
    features --> predict
    train --> model["nba_model.pkl<br/>feature_names.pkl<br/>team_ratings.pkl<br/>player_ratings.pkl.gz"]
    model --> predict
    predict --> csv["predictions_*.csv"]
    predict --> picks["picks.csv"]
    picks <--> results["nba_results.py<br/>(track accuracy)"]
```

| File | What it does |
|---|---|
| `nba_features.py` | Calculates every statistic above. Training and prediction share it, so their numbers can't drift apart. |
| `nba_game_predictor.py` | Downloads the 2014-15 to 2025-26 regular seasons, trains the model and saves it. |
| `nba_real_time.py` | Predicts today's games, or the next day that has any, and saves the picks. |
| `nba_lineups.py` | Works out who was on the court and rates players. Past seasons come from [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data), this season from `nba_api`. |
| `nba_defense.py` | Works out how each team defended, from the same play-by-play. |
| `nba_injuries.py` | Reads the NBA's latest injury report. If a team has not reported yet, it goes by who missed the last game. |
| `nba_results.py` | Fills in winners in `picks.csv` and prints the running accuracy. Only picks made before tip-off are recorded. |

### Training

The model is trained twice: once to measure accuracy on a season it hasn't seen, then again with every season for the saved version.

| Step | Learn from | Set the percentages | Test |
|---|---|---|---|
| Measure accuracy | 2014-15 to 2023-24 | 2024-25 | 2025-26 |
| Saved model | 2014-15 to 2024-25 | 2025-26 | None |

```
Trained on 2014-15 to 2025-26 (14429 games)
Test accuracy on 2025-26: 69.5%
Always picking the home team: 55.4%
```

This runs higher than live accuracy should. It is a single season, and training uses who actually sat out instead of the injury report.

## Limits

- **Playoffs:** the model learned from regular season games only.
- **Early season:** games are skipped, or marked with a warning, until teams have played enough.
- **First run is slower:** each game's play-by-play is downloaded once, then kept in `lineup_cache/`.
- **Late news:** a player ruled out after you run it is not counted. Run it again before tip-off to update the picks.
