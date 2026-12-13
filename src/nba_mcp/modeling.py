"""The notebook's model, unchanged.

Differences from the notebook: `games` and `features` are arguments instead of globals,
`scale_features` also returns the fitted mean and std, and `fit_network` also returns the
epoch history.
"""

from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch import nn

GAME_COLUMNS = ["game_id", "game_date", "season", "home_win"]
PREGAME_FEATURES = [
    "diff_win_pct_l10", "diff_margin_l10", "diff_win_pct_season", "diff_margin_season",
    "home_games_season", "away_games_season", "away_rest_days", "home_b2b", "away_b2b",
    "home_win_pct_l10", "away_win_pct_l10", "home_pts_l10", "away_pts_l10", "home_opp_pts_l10",
    "away_opp_pts_l10", "away_net_rtg_l10", "home_pace_l10", "away_pace_l10", "away_fg_pct_l10",
    "home_fg3_pct_l10", "away_fg3_pct_l10", "home_ft_pct_l10", "away_ft_pct_l10",
    "home_efg_pct_l10", "away_efg_pct_l10", "home_ts_pct_l10", "home_fg3a_rate_l10",
    "away_fg3a_rate_l10", "home_ft_rate_l10", "away_ft_rate_l10", "home_opp_efg_pct_l10",
    "away_opp_efg_pct_l10", "home_oreb_pct_l10", "away_oreb_pct_l10", "home_dreb_pct_l10",
    "away_dreb_pct_l10", "home_reb_l10", "away_reb_l10", "home_ast_l10", "away_ast_l10",
    "home_ast_ratio_l10", "away_ast_ratio_l10", "home_stl_l10", "away_stl_l10", "home_blk_l10",
    "home_tov_l10", "away_tov_l10", "home_tov_rate_l10", "away_tov_rate_l10",
    "home_opp_tov_rate_l10", "away_opp_tov_rate_l10", "home_pf_l10", "away_pf_l10",
    "home_rotation_minutes_l10", "away_rotation_minutes_l10", "home_rotation_pts_l10",
    "away_rotation_pts_l10", "home_rotation_oreb_l10", "away_rotation_oreb_l10",
    "home_rotation_dreb_l10", "away_rotation_dreb_l10", "home_rotation_ast_l10",
    "home_rotation_stl_l10", "away_rotation_stl_l10", "home_rotation_blk_l10",
    "away_rotation_blk_l10", "home_rotation_tov_l10", "away_rotation_tov_l10",
    "home_rotation_pf_l10", "away_rotation_pf_l10", "home_rotation_plus_minus_l10",
    "away_rotation_plus_minus_l10", "home_rotation_fg_pct_l10", "away_rotation_fg_pct_l10",
    "home_rotation_fg3_pct_l10", "away_rotation_fg3_pct_l10", "home_rotation_ft_pct_l10",
    "away_rotation_ft_pct_l10", "home_rotation_ts_pct_l10", "away_rotation_ts_pct_l10",
    "home_rotation_minutes_share_l10", "away_rotation_minutes_share_l10",
    "home_top_scorer_pts_l10", "away_top_scorer_pts_l10", "home_rotation_health",
    "away_rotation_health", "home_rotation_health_low", "away_rotation_health_low",
    "home_health_report_available", "away_health_report_available", "diff_elo",
    "home_strategy_pace_and_space", "away_strategy_pace_and_space",
    "home_strategy_three_point_heavy", "away_strategy_three_point_heavy",
    "home_strategy_paint_attack", "away_strategy_paint_attack",
    "home_strategy_crash_the_glass", "away_strategy_crash_the_glass",
    "home_strategy_grind_it_out", "away_strategy_grind_it_out",
    "home_strategy_ball_movement", "away_strategy_ball_movement",
    "home_strategy_available", "away_strategy_available",
]

SEED = 0
BATCH_SIZE = 200
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01
VALIDATION_FRACTION = 0.15
PATIENCE = 10
MAX_EPOCHS = 300
torch.set_num_threads(1)


def prepare_games(raw_games):
    games = raw_games.loc[:, GAME_COLUMNS + PREGAME_FEATURES].copy()

    games["game_date"] = pd.to_datetime(games["game_date"])
    games = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    if games["game_id"].duplicated().any():
        raise ValueError("Duplicate game IDs found.")

    if not np.isfinite(games[PREGAME_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Pregame features contain missing or infinite values.")
    return games


def build_model(input_count):
    torch.manual_seed(SEED)
    return nn.Sequential(
        nn.Linear(input_count, 32), nn.ReLU(),
        nn.Linear(32, 16), nn.ReLU(),
        nn.Linear(16, 1),
    )


def predict(model, inputs):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(inputs).squeeze(1)).numpy().astype(float)


def metrics(actual, probability):
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    loss = -np.mean(actual * np.log(p) + (1 - actual) * np.log(1 - p))
    accuracy = np.mean((probability >= 0.5) == actual)
    return float(loss), float(accuracy)


def split_season(games, season):
    """The notebook's split: train on every earlier season, hold out the named one."""
    training = games[(games.season >= "2015-16") & (games.season < season)]
    held_out = games[games.season == season].copy()
    validation_count = round(len(training) * VALIDATION_FRACTION)
    if not 0 < validation_count < len(training):
        raise ValueError(f"Too few training games before {season} for a validation split.")
    first_validation_date = training.game_date.iloc[-validation_count]
    fit = training[training.game_date < first_validation_date]
    validation = training[training.game_date >= first_validation_date]
    if fit.empty:
        raise ValueError("The training period must contain distinct fit and validation dates.")
    print(f"{len(fit):,} fit games · {len(validation):,} validation games · {len(held_out):,} held-out games")
    print(f"Validation dates: {first_validation_date.date()} through {validation.game_date.max().date()}")
    return {"fit": fit, "validation": validation, "held_out": held_out}


def scale_features(splits):
    fit_values = splits["fit"][PREGAME_FEATURES].to_numpy(float)
    binary = np.all((fit_values == 0) | (fit_values == 1), axis=0)
    mean = fit_values.mean(axis=0)
    std = fit_values.std(axis=0)
    constant = std < 10 * np.finfo(float).eps * np.maximum(1, np.abs(mean))
    mean = np.where(binary, 0.0, mean)
    std = np.where(binary | constant, 1.0, std)

    inputs = {}
    for name, frame in splits.items():
        values = frame[PREGAME_FEATURES].to_numpy(float)
        inputs[name] = torch.from_numpy(((values - mean) / std).astype(np.float32))
    return inputs, mean, std


def fit_network(model, inputs, splits):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()
    fit_inputs = inputs["fit"]
    fit_y = splits["fit"].home_win.to_numpy(int)
    validation_y = splits["validation"].home_win.to_numpy(int)
    targets = torch.from_numpy(fit_y.astype(np.float32))
    shuffle = torch.Generator().manual_seed(SEED)
    best_loss, best_epoch, best_weights = np.inf, 0, None
    history = []
    print("Epoch   Train loss   Train accuracy   Val loss   Val accuracy", flush=True)

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        shuffled_indices = torch.randperm(len(fit_y), generator=shuffle)
        for batch in shuffled_indices.split(BATCH_SIZE):
            optimizer.zero_grad()
            logits = model(fit_inputs[batch]).squeeze(1)
            loss = criterion(logits, targets[batch])
            loss.backward()
            optimizer.step()

        train_loss, train_acc = metrics(fit_y, predict(model, fit_inputs))
        val_loss, val_acc = metrics(validation_y, predict(model, inputs["validation"]))
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                        "val_loss": val_loss, "val_accuracy": val_acc})
        print(f"{epoch:5d}   {train_loss:10.4f}   {train_acc:14.2%}   "
              f"{val_loss:8.4f}   {val_acc:12.2%}", flush=True)

        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch = val_loss, epoch
            best_weights = deepcopy(model.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_weights)
    print(f"Restored epoch {best_epoch} of {epoch} · validation loss {best_loss:.4f}")
    return history, best_epoch


def evaluate_season(season, model, inputs, splits):
    fit_y = splits["fit"].home_win.to_numpy(int)
    val_y = splits["validation"].home_win.to_numpy(int)
    train_y = np.concatenate([fit_y, val_y])
    test = splits["held_out"].copy()
    test_y = test.home_win.to_numpy(int)
    fit_p = predict(model, inputs["fit"])
    val_p = predict(model, inputs["validation"])
    test["p_home_network"] = predict(model, inputs["held_out"])
    test["p_home_baseline"] = train_y.mean()

    rows = []
    for label, training_p, validation_p, season_column in [
        ("Home court baseline", np.full(len(train_y), train_y.mean()),
         np.full(len(val_y), fit_y.mean()), "p_home_baseline"),
        ("PyTorch", np.concatenate([fit_p, val_p]), val_p, "p_home_network"),
    ]:
        row = {
            "Season": season, "Model": label,
            "Full training accuracy": metrics(train_y, training_p)[1],
            "Validation accuracy": metrics(val_y, validation_p)[1],
            "Held-out games": len(test), "Correct": None,
            "Held-out season accuracy": None, "Season log loss": None, "Season Brier": None,
        }
        if len(test):
            season_p = test[season_column].to_numpy(float)
            row["Season log loss"], row["Held-out season accuracy"] = metrics(test_y, season_p)
            row["Correct"] = int(np.sum((season_p >= 0.5) == test_y))
            row["Season Brier"] = np.mean((season_p - test_y) ** 2)
        rows.append(row)
    return rows, test
