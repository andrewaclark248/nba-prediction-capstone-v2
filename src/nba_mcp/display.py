"""Draw saved results on the Season predictions page. Nothing here makes a request."""

from datetime import date

import pandas as pd
import streamlit as st

from nba_mcp.teams import TEAMS


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def number(value):
    return "—" if value is None else f"{value:.4f}"


def count(value):
    return "—" if value is None else f"{value:,}"


GROUP_LABELS = {"training": "Training", "evaluation": "Regular-season evaluation"}


def show_matrix_and_classes(matrix, classes, label):
    """One group's confusion matrix and per-class precision, recall, F1 and support."""
    st.write(f"**{label}: confusion matrix** (rows: actual outcome, columns: predicted outcome)")
    st.table(pd.DataFrame(
        matrix["counts"],
        index=[f"{matrix['rows']}: {name}" for name in matrix["labels"]],
        columns=[f"{matrix['columns']}: {name}" for name in matrix["labels"]],
    ))
    st.write(f"**{label}: classification report**")
    st.table(pd.DataFrame([
        {"Class": r["class"], "Precision": number(r["precision"]), "Recall": number(r["recall"]),
         "F1": number(r["f1"]), "Support": r["support"]}
        for r in classes
    ]).set_index("Class"))


def show_groups(report):
    """The two groups: every training game, and the season's regular-season games."""
    groups = {name: report["splits"][name] for name in GROUP_LABELS if name in report["splits"]}
    st.write("**Training and regular-season evaluation**")
    st.table(pd.DataFrame([
        {"Group": GROUP_LABELS[name], "Dates": f"{g['first_game_date']} to {g['latest_game_date']}"
         if g["games"] else "—", "Games": count(g["games"]), "Correct": count(g["correct"]),
         "Accuracy": percent(g["accuracy"]), "Always pick home": percent(g.get("home_win_rate")),
         "Log loss": number(g["log_loss"]), "Brier score": number(g["brier"])}
        for name, g in groups.items()
    ]).set_index("Group"))
    source = report.get("source") or {}
    epochs = source.get("epochs")
    st.caption("The model trains on every eligible regular-season game of earlier seasons"
               + (f", for a fixed {epochs} epochs chosen before this season" if epochs else "")
               + ". No game of the evaluated season is used in training or in choosing the epochs.")
    for name, g in groups.items():
        if g["games"]:
            show_matrix_and_classes(g["confusion_matrix"], g["classification_report"], GROUP_LABELS[name])


def show_report(report, predictions, headline):
    """One saved report. Every number comes from the report or the recorded predictions."""
    training, baseline = report["training"], report["baseline"]
    source = report.get("source")
    if source:
        epochs = f"{source['epochs']} epochs" if "epochs" in source else f"epoch {source.get('best_epoch')}"
        st.caption(f"From {source['notebook']} · run {report['run_id']} · {source['feature_count']} features "
                   f"· trained through {report['training_cutoff']} · {epochs}")
    else:
        st.caption(f"Model {report['model_version']} · trained through {report['training_cutoff']} "
                   f"· run {report['run_id']}")
    if report["status"] != "available":
        st.metric("Training accuracy", percent(training["full_training_accuracy"]))
        st.warning(f"{headline} is unavailable. {report['unavailable_reason']}")
        return

    if report.get("latest_game_date"):
        st.write(f"**Dates covered:** {report['first_game_date']} through {report['latest_game_date']} "
                 f"({report['games_scored']:,} completed regular-season games)")
    columns = st.columns(4)
    columns[0].metric(headline, percent(report["accuracy"]))
    columns[1].metric("Correct picks", f"{report['correct']:,}")
    columns[2].metric("Games scored", f"{report['games_scored']:,}")
    columns[3].metric("Always-pick-home baseline", percent(baseline["accuracy"]))

    st.write("**Evaluation games: model compared with always picking the home team**")
    st.table(pd.DataFrame([
        {"Model": name, "Games": report["games_scored"], "Correct": r["correct"],
         "Accuracy": percent(r["accuracy"]), "Log loss": number(r["log_loss"]),
         "Brier score": number(r["brier"])}
        for name, r in (("PyTorch network", report), ("Always pick home", baseline))
    ]).set_index("Model"))

    if report.get("splits"):
        show_groups(report)
    else:  # a report saved without groups: only the evaluation matrix
        st.metric("Training accuracy", percent(training["full_training_accuracy"]))
        show_matrix_and_classes(report["confusion_matrix"], report["classification_report"],
                                "Regular-season evaluation")
    st.write("**Game predictions** (evaluation games)")
    st.dataframe(pd.DataFrame(predictions["rows"], columns=predictions["columns"]), hide_index=True)


def show_cross_validation(report, season):
    st.write(f"**Sliding-window validation (seasons before {season})**")
    results = report.get("cross_validation")
    if results is None:
        st.info("Not loaded yet: run the sliding_window notebooks in notebooks/, then "
                "`uv run python -m nba_mcp.jobs.load_cross_validation`.")
        return
    st.table(pd.DataFrame([
        {"Method": method, "Folds": row["folds"],
         "Mean accuracy ± std": f"{row['accuracy']['mean']:.2%} ± {row['accuracy']['std']:.2%}",
         "Mean log loss": number(row["log_loss"]["mean"]), "Mean Brier": number(row["brier"]["mean"])}
        for method, row in (("Sliding window (last 3 seasons)", results["summary"]["sliding"]),
                            ("All prior seasons (current method)", results["summary"]["all_prior"]))
    ]).set_index("Method"))
    folds = {(fold["scheme"], fold["validation_season"]): fold for fold in results["folds"]}
    st.table(pd.DataFrame([
        {"Validation season": s, "Sliding": percent(folds["sliding", s]["accuracy"]),
         "All prior": percent(folds["all_prior", s]["accuracy"]),
         "Home-court baseline": percent(folds["all_prior", s]["home_court_baseline_accuracy"])}
        for s in sorted({s for _, s in folds})
    ]).set_index("Validation season"))
    st.caption("Each fold trains only on seasons before its validation season. The report season is never used.")


def show_section(section, season, headline):
    if section["report"] is None:
        st.warning(f"The {season} report is unavailable. {section['reason']}")
    else:
        show_report(section["report"], section["predictions"], headline)
        show_cross_validation(section["report"], season)


def show_2025_26(result):
    st.subheader("2025–26 season report")
    st.caption("Every 2025–26 regular-season game, scored by a model trained on earlier seasons.")
    show_section(result["held_out"], "2025–26", "2025–26 regular-season accuracy")


def show_2026_27(result):
    st.subheader("2026–27 season report")
    st.caption("Season to date: completed 2026–27 regular-season games, scored by a model trained on "
               "earlier seasons.")
    show_section(result["backtest"], "2026–27", "2026–27 season-to-date accuracy")


def show_matchup(game):
    home, away = TEAMS[game["home_team"]], TEAMS[game["away_team"]]
    st.subheader(f"{away} at {home}")
    st.write(f"**Date:** {game['game_date']}")
    st.write(f"**Home:** {home}  \n**Away:** {away}")
    p = game["home_win_probability"]
    left, right = st.columns(2)
    left.metric(f"{home} (home) win probability", f"{p:.0%}")
    right.metric(f"{away} (away) win probability", f"{1 - p:.0%}")
    st.caption(f"Model {game['model_version']} · injury reports are not used")
    last = game["last_data_date"]
    if (date.fromisoformat(game["game_date"]) - date.fromisoformat(last)).days > 7:
        st.warning(f"Team form is based on games through {last}. "
                   "Refresh all_combined for an up-to-date prediction.")


def show_answer(answer):
    st.subheader("Answer")
    st.markdown(answer)


def show_result(kind, value):
    """Draw the saved result of the last button click."""
    {"report_2025": show_2025_26, "report_2026": show_2026_27, "matchup": show_matchup,
     "answer": show_answer, "error": st.error}[kind](value)
