NBA Game Predictor

- Using the nba_api for data, and XGBoost for decision tree modeling, helps predict the outcomes of nba games based on certain statistics
    - Both rolling and static stats
 

## How it fits together

```mermaid
flowchart TD
    API[(nba_api)] --> train["nba_game_predictor.py<br/>(train)"]
    API --> predict["nba_real_time.py<br/>(predict)"]
    features["nba_features.py<br/>(shared feature engineering)"] --> train
    features --> predict
    train --> model["nba_model.pkl<br/>feature_names.pkl<br/>team_ratings.pkl"]
    model --> predict
    predict --> csv["predictions_*.csv"]
```

### `nba_features.py`

Holds all the feature engineering. Training and prediction both use it, so their features can't drift apart.

- **Per team:** computes 5, 10 and 20-game rolling stats, streak, rest and travel, using only earlier games.
- **Team strength:** an Elo rating, which rises and falls with each result depending on the opponent and the margin, and the average point margin for the season so far.
- **Per matchup:** most features are the home team's value minus the away team's.

### `nba_game_predictor.py`

Downloads the 2014-15 to 2025-26 regular seasons, trains the model and saves it to `nba_model.pkl` and `feature_names.pkl`. It also saves each season's final Elo ratings to `team_ratings.pkl`, which the live predictor starts from. It trains twice: once to measure accuracy on a season the model hasn't seen, then again with every season for the saved model.

| Step | Fit XGBoost | Calibrate probabilities | Test |
|---|---|---|---|
| Measure accuracy | 2014-15 to 2023-24 | 2024-25 | 2025-26 |
| Saved model | 2014-15 to 2024-25 | 2025-26 | None |
