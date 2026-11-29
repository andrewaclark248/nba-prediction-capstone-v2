"""Draw saved results on the Season predictions page. Nothing here makes a request."""

from datetime import date

import pandas as pd
import streamlit as st

from nba_mcp.teams import TEAMS


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def number(value):
    return "—" if value is None else f"{value:.4f}"


def show_report(report, predictions, season_label):
    """One saved report. Every number comes from the report or the recorded predictions."""
    training, baseline = report["training"], report["baseline"]
    left, right = st.columns(2)
    left.metric("Full training accuracy", percent(training["full_training_accuracy"]))
    right.metric("Internal validation accuracy", percent(training["validation_accuracy"]))
    st.caption(f"Model {report['model_version']} · trained through {report['training_cutoff']} "
               f"· run {report['run_id']}")
    if report["status"] != "available":
        st.warning(f"{season_label} accuracy is unavailable. {report['unavailable_reason']}")
        return

    left, right = st.columns(2)
    left.metric(f"{season_label} accuracy", percent(report["accuracy"]))
    right.metric(f"{season_label} correct picks", f"{report['correct']} / {report['games_scored']}")
    st.write("**Compared with the home court baseline**")
    st.table(pd.DataFrame([
        {"Model": name, "Accuracy": percent(r["accuracy"]), "Correct": r["correct"],
         "Log loss": number(r["log_loss"]), "Brier score": number(r["brier"]),
         "Full training accuracy": percent(t["full_training_accuracy"]),
         "Validation accuracy": percent(t["validation_accuracy"])}
        for name, r, t in (("PyTorch", report, training),
                           ("Home court baseline", baseline, baseline["training"]))
    ]).set_index("Model"))

    st.write("**Classification report**")
    st.table(pd.DataFrame([
        {"Class": r["class"], "Precision": number(r["precision"]), "Recall": number(r["recall"]),
         "F1": number(r["f1"]), "Support": r["support"]}
        for r in report["classification_report"]
    ]).set_index("Class"))

    matrix = report["confusion_matrix"]
    st.write("**Confusion matrix** (rows: actual outcome, columns: predicted outcome)")
    st.table(pd.DataFrame(
        matrix["counts"],
        index=[f"{matrix['rows']}: {label}" for label in matrix["labels"]],
        columns=[f"{matrix['columns']}: {label}" for label in matrix["labels"]],
    ))
    st.write("**Game predictions**")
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


def show_section(section, season, season_label):
    if section["report"] is None:
        st.warning(f"The {season} {season_label.lower()} report is unavailable. {section['reason']}")
    else:
        show_report(section["report"], section["predictions"], season_label)
        show_cross_validation(section["report"], season)


def show_2025_26(result):
    st.subheader("2025–26 season report")
    show_section(result["held_out"], "2025–26", "Held-out season")


def show_2026_27(result):
    st.subheader("2026–27 season report")
    st.caption("Backtest: finished games, scored after they were played by the preseason model.")
    show_section(result["backtest"], "2026–27", "Backtest")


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
