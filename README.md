NBA Game Predictor

- Using the nba_api for data, and XGBoost for decision tree modeling, helps predict the outcomes of nba games based on certain statistics
    - Both rolling and static stats
 

## Running it

```bash
pip install numpy pandas scikit-learn xgboost nba_api pypdfium2 pytest

python nba_real_time.py       # predict today's games, close to tip-off
python nba_results.py         # afterward: fill in winners, print accuracy
python nba_game_predictor.py  # retrain the model
python -m pytest              # run the tests
```

## How it fits together

```mermaid
flowchart TD
    API[(nba_api)] --> train["nba_game_predictor.py<br/>(train)"]
    API --> predict["nba_real_time.py<br/>(predict)"]
    report[(NBA injury report)] --> injuries["nba_injuries.py<br/>(who is out)"]
    injuries --> predict
    features["nba_features.py<br/>(shared feature engineering)"] --> train
    features --> predict
    train --> model["nba_model.pkl<br/>feature_names.pkl<br/>team_ratings.pkl"]
    model --> predict
    predict --> csv["predictions_*.csv"]
    predict --> picks["picks.csv"]
    picks <--> results["nba_results.py<br/>(track accuracy)"]
```

### `nba_features.py`

Holds all the feature engineering. Training and prediction both use it, so their features can't drift apart.

- **Per team:** computes 5, 10 and 20-game rolling stats, streak, rest and travel, using only earlier games.
- **Team strength:** an Elo rating, which rises and falls with each result depending on the opponent and the margin, the average point margin for the season so far, and opponent-adjusted ratings that weigh recent games more.
- **Missing players:** the usual production of regulars who are out, now and over recent games.
- **Per matchup:** most features are the home team's value minus the away team's.

### `nba_game_predictor.py`

Downloads the 2014-15 to 2025-26 regular seasons, trains the model and saves it to `nba_model.pkl` and `feature_names.pkl`. It also saves the team ratings at the end of the last two seasons to `team_ratings.pkl`, which the live predictor starts from. It trains twice: once to measure accuracy on a season the model hasn't seen, then again with every season for the saved model.

| Step | Fit XGBoost | Calibrate probabilities | Test |
|---|---|---|---|
| Measure accuracy | 2014-15 to 2023-24 | 2024-25 | 2025-26 |
| Saved model | 2014-15 to 2024-25 | 2025-26 | None |

In training, missing players are the regulars who did not play. Live predictions use the injury report instead, so live accuracy should be slightly lower than the printed test accuracy.

### `nba_injuries.py`

Reads the NBA's latest official injury report and estimates how much of each team's usual production will be missing. If a team has not reported yet, it goes by who missed the last game.

### `nba_results.py`

Fills in the winners for the picks saved in `picks.csv` and prints the running accuracy, for all games and for picks at 60% confidence or higher. Only picks made before tip-off are recorded.
