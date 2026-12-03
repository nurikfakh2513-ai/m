"""MLDA CW1 - Streamlit app (Phase 11).

Six pages that expose the actual analysis from MLDA_CW1_refurbishment.ipynb:
Overview, Data Exploration, Preprocessing, Model Training, Model Evaluation and
Consumer Intention Prediction.

The app never retrains anything. It loads the frozen pipelines and result tables
that the notebook saved in outputs/, and it reuses the notebook's own code in
src/ (loading, feature engineering, metrics), so every number shown here is
exactly the number in the notebook.

Run locally:  python3 -m uv run streamlit run app.py
"""
import json
import re

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_curve

from src import config
from src.data import load_codebook, load_raw
from src.features import (ALL_FEATURES, COUNTRY_LABELS, FEATURE_GROUPS, INCOME_BANDS, INCOME_COLS,
                          NOMINAL_FEATURES, NUMERIC_FEATURES, OCCUPATION_LABELS, RESIDENCE_LABELS,
                          TARGET, engineer_features)
from src.modeling import classification_metrics

st.set_page_config(page_title="Refurbished-product intentions | MLDA CW1", layout="wide")

MODEL_NAMES = ["Dummy (majority)", "Logistic Regression", "KNN", "Decision Tree", "Random Forest", "XGBoost"]
REAL_MODELS = MODEL_NAMES[1:]
GROUP_LABELS = {
    "demographics": "Demographics & household", "behaviour": "Current behaviour & ownership",
    "knowledge": "Knowledge", "attitudes": "Attitudes & beliefs", "barriers": "Barriers",
    "social_influence": "Social influence", "motivations": "Motivations",
    "current_refurb": "Current refurbished purchasing",
}
COUNTRIES = ["Germany", "Italy", "India", "South Africa"]
CLASS_LABELS = {1: "would consider more", 0: "would not consider"}
GREEN, BLUE, ORANGE, GREY = "#2e7d5b", "#4c78a8", "#e67e22", "#9e9e9e"
COLUMN_NAMES = {
    "cv_macro_f1": "CV macro-F1", "cv_macro_f1_sd": "± SD", "cv_balanced_accuracy": "CV balanced accuracy",
    "cv_roc_auc": "CV ROC-AUC", "cv_accuracy": "CV accuracy", "train_macro_f1": "Training macro-F1",
    "overfit_gap": "Overfitting gap", "macro_f1": "Macro-F1", "balanced_accuracy": "Balanced accuracy",
    "roc_auc": "ROC-AUC", "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "specificity": "Specificity", "f1": "F1 (class 1)", "average_precision": "Average precision",
    "threshold": "Threshold", "combinations tried": "Combinations tried", "search": "Search",
    "best_params": "Best hyperparameters", "untuned_cv_macro_f1": "Untuned CV macro-F1",
    "gain_from_tuning": "Gain from tuning", "standard_error": "Standard error",
    "oof_macro_f1_at_0.5": "Macro-F1 at 0.50", "oof_macro_f1_at_threshold": "Macro-F1 at chosen threshold",
    "oof_balanced_accuracy": "Balanced accuracy", "oof_recall_class_1": "Recall (class 1)",
    "oof_specificity": "Specificity", "oof_roc_auc": "ROC-AUC",
}
MODEL_CARDS = {
    "Logistic Regression": ("Adds up weighted answers and turns the sum into a probability with the logistic function.",
                            "Fast, stable, interpretable (odds ratios); L1 penalty removes redundant items.",
                            "Assumes effects are linear and additive; misses interactions."),
    "KNN": ("Looks at the k most similar respondents and takes a vote.",
            "No training; captures local patterns.",
            "Distances lose meaning in 80 dimensions; slow to predict; sensitive to scaling."),
    "Decision Tree": ("Asks a sequence of yes/no questions that split respondents into purer groups.",
                      "Easy to visualise; captures interactions; no scaling needed.",
                      "High variance: a deep tree memorises the training data."),
    "Random Forest": ("Averages 300 trees, each grown on a bootstrap sample with random feature subsets.",
                      "Low variance, robust, handles mixed feature types; best ranking (ROC-AUC).",
                      "Less transparent; larger file; probabilities are not well calibrated."),
    "XGBoost": ("Adds small trees one at a time, each correcting the errors of the ensemble so far.",
                "Usually the most accurate on tabular data; regularised.",
                "Many hyperparameters; overfits if untuned; least transparent."),
}
CAVEAT = ("Predictions estimate a **self-reported intention** from a 2024 survey. They are not forecasts of "
          "actual purchases and must not be used to make decisions about individual people.")


# ---------------------------------------------------------------- helpers and cached loading
def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def pretty(table):
    """Readable column names and three decimals for display."""
    return table.rename(columns=COLUMN_NAMES).round(3)


@st.cache_data
def load_features():
    """Engineered features of all respondents plus their partition (respondent ids are never displayed)."""
    features = engineer_features(load_raw())
    split = pd.read_csv(config.DATA_PROCESSED / "split_ids.csv")
    return features.merge(split, on="id", how="left")


@st.cache_data
def load_table(name, index_col=None):
    return pd.read_csv(config.TABLES_DIR / name, index_col=index_col)


@st.cache_data
def load_json(path):
    with open(path) as handle:
        return json.load(handle)


@st.cache_resource
def load_models():
    """The frozen pipelines exactly as saved in Phase 07."""
    return {name: joblib.load(config.MODELS_DIR / f"{slug(name)}.joblib") for name in MODEL_NAMES}


@st.cache_data
def test_probabilities():
    """Predicted probability of class 1 for every test respondent and every frozen model."""
    data = load_features()
    test = data[data["partition"] == "test"]
    models = load_models()
    proba = pd.DataFrame({name: models[name].predict_proba(test[ALL_FEATURES])[:, 1] for name in MODEL_NAMES},
                         index=test.index)
    return test[["country", TARGET]].join(proba)


@st.cache_data
def live_test_metrics():
    """Test metrics recomputed from the frozen models (unrounded, identical to notebook Phase 08)."""
    predictions = test_probabilities()
    rows = {name: classification_metrics(predictions[TARGET], predictions[name], THRESHOLDS[name]) for name in MODEL_NAMES}
    table = pd.DataFrame(rows).T
    table.insert(0, "threshold", [THRESHOLDS[name] for name in table.index])
    return table


@st.cache_data
def question_texts():
    dictionary = load_table("p04_feature_dictionary.csv").set_index("feature")
    return dictionary["question"].fillna("").to_dict()


@st.cache_data
def income_labels():
    """Answer labels of the four country-specific income questions, read from the official codebook."""
    codebook = load_codebook().set_index("variable")
    labels = {}
    for code, column in INCOME_COLS.items():
        values = str(codebook.loc[column, "values"])
        labels[COUNTRY_LABELS[code]] = [label.strip(" ,") for label in re.findall(r"([^\[\],]+)\[\d+\]", values)]
    return labels


METADATA = load_json(config.MODELS_DIR / "model_metadata.json")
SELECTED = METADATA["selected_model"]
THRESHOLDS = METADATA["thresholds"]


def short_question(feature, limit=150):
    text = re.sub(r"^\d+[.)]?\s*", "", question_texts().get(feature, ""))
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def sidebar_info():
    with st.sidebar:
        st.caption(f"**Selected model:** {SELECTED}  \n**Decision threshold:** {THRESHOLDS[SELECTED]:.2f}  \n"
                   "**Data:** CircoMod survey, N = 4,216 (CC BY 4.0)  \n**Student ID:** 00017610")


# ---------------------------------------------------------------- page 1: overview
def page_overview():
    st.title("Who would buy more refurbished products?")
    st.markdown("##### Predicting consumer intentions with machine learning across Germany, Italy, India and South Africa")
    st.markdown(
        "> **Research question:** to what extent can psychological motivations, economic barriers, social influences "
        "and existing consumer behaviours classify consumers' willingness to purchase more refurbished products, "
        "and how reliably do these predictions generalise across countries?")

    metrics = live_test_metrics()
    selected, baseline = metrics.loc[SELECTED], metrics.loc["Dummy (majority)"]
    st.subheader(f"{SELECTED} on 844 unseen test respondents")
    cols = st.columns(4)
    for col, (metric, label) in zip(cols, [("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy"),
                                           ("roc_auc", "ROC-AUC"), ("accuracy", "Accuracy")]):
        with col.container(border=True):
            st.metric(label, f"{selected[metric]:.3f}", f"{selected[metric] - baseline[metric]:+.3f} vs baseline")
    st.caption("Baseline = always predicting the majority class. Accuracy improves only +0.04 because 74.5% of "
               "respondents are class 1, which is why macro-F1 is the primary metric.")

    st.subheader("Key findings")
    findings = st.columns(2)
    texts = [
        ("Habit is the strongest signal", "People who already buy refurbished products are far more likely to "
         "want to buy more: only 24% of never-buyers vs 89% of always-buyers would consider it."),
        ("Drivers add real information", "Demographics alone reach ROC-AUC 0.63; current behaviour, attitudes and "
         "motivations raise it to 0.76, and current purchasing to 0.83."),
        ("Two barriers matter most", "Believing refurbished goods have a lower social value and doubting their "
         "environmental benefit lower the odds of wanting to buy more."),
        ("Transfers across countries", "Trained on three countries, the model ranks the fourth almost as well "
         "(ROC-AUC 0.74–0.86); India and South Africa are hardest to classify."),
    ]
    for i, (title, text) in enumerate(texts):
        with findings[i % 2].container(border=True):
            st.markdown(f"**{title}**")
            st.write(text)

    st.subheader("All models on the test set")
    plot = metrics.rename_axis("model").reset_index().melt(id_vars="model", value_vars=["macro_f1", "roc_auc"], var_name="metric")
    plot["value"] = plot["value"].astype(float)
    plot["metric"] = plot["metric"].map({"macro_f1": "Macro-F1", "roc_auc": "ROC-AUC"})
    chart = alt.Chart(plot).mark_bar().encode(
        y=alt.Y("model:N", sort=MODEL_NAMES, title=None), x=alt.X("value:Q", scale=alt.Scale(domain=[0, 1]), title=None),
        color=alt.Color("metric:N", scale=alt.Scale(range=[GREEN, BLUE]), title=None), yOffset="metric:N",
        tooltip=["model", "metric", alt.Tooltip("value:Q", format=".3f")]).properties(height=280)
    st.altair_chart(chart, width="stretch")

    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**The data**")
        st.markdown(
            "- CircoMod consumer circular-economy survey, NTNU (Bashir, Senft and Klöckner)\n"
            "- 4,216 adults, collected March–April 2024; online quota panel\n"
            "- [Zenodo 10.5281/zenodo.18163306](https://doi.org/10.5281/zenodo.18163306), CC BY 4.0\n"
            "- **Target:** *\"I purchase refurbished products\"*, future: 1 = would consider doing it more "
            "(74.5%), 0 = would not consider doing it (25.5%)")
    with right.container(border=True):
        st.markdown("**How to use this app**")
        st.markdown(
            "- **Data Exploration**: filter countries and compare any answer with the target\n"
            "- **Preprocessing**: every cleaning decision and the pipeline\n"
            "- **Model Training**: five models, tuning and the selection rule\n"
            "- **Model Evaluation**: test results, thresholds, countries, importance\n"
            "- **Consumer Intention Prediction**: try your own consumer profile")
    st.info(CAVEAT)


# ---------------------------------------------------------------- page 2: data exploration
def page_exploration():
    st.title("Data exploration")
    st.caption("Aggregated views only: no individual answers or respondent ids are displayed.")
    data = load_features()
    with st.sidebar:
        st.markdown("### Filters")
        countries = st.multiselect("Countries", COUNTRIES, default=COUNTRIES)
        partition = st.radio("Respondents", ["development set (used for EDA)", "all respondents"])
    view = data[data["country"].isin(countries)]
    if partition.startswith("development"):
        view = view[view["partition"] == "development"]
    if view.empty:
        st.warning("Select at least one country.")
        return

    cols = st.columns(3)
    cols[0].metric("Respondents selected", f"{len(view):,}")
    cols[1].metric("Would consider buying more", f"{view[TARGET].mean():.1%}")
    cols[2].metric("Countries", len(countries))

    tab_target, tab_feature, tab_corr, tab_figures = st.tabs(
        ["Target by country", "One feature vs target", "Correlations", "Notebook figures"])
    with tab_target:
        rate = (view.groupby("country")[TARGET].agg(["mean", "size"]).reset_index()
                .rename(columns={"mean": "share", "size": "respondents"}))
        bars = alt.Chart(rate).mark_bar(color=GREEN).encode(
            x=alt.X("country:N", sort=COUNTRIES, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("share:Q", title="would consider buying more", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            tooltip=["country", alt.Tooltip("share:Q", format=".1%"), "respondents"])
        labels = bars.mark_text(dy=-8).encode(text=alt.Text("share:Q", format=".1%"))
        st.altair_chart(bars + labels, width="stretch")
        st.caption("Differences are significant (χ² = 39.1, p < 0.001) but modest (Cramér's V = 0.11).")

    with tab_feature:
        c1, c2 = st.columns(2)
        group = c1.selectbox("Feature group", list(FEATURE_GROUPS), format_func=GROUP_LABELS.get)
        feature = c2.selectbox("Feature", FEATURE_GROUPS[group])
        st.caption(short_question(feature, 300))
        frame = view[[feature, TARGET]].dropna().copy()
        frame["target"] = frame[TARGET].map(CLASS_LABELS)
        if feature in NUMERIC_FEATURES:
            chart = alt.Chart(frame).mark_bar(opacity=0.6).encode(
                x=alt.X(f"{feature}:Q", bin=alt.Bin(maxbins=30), title=feature),
                y=alt.Y("count():Q", stack=None, title="respondents"),
                color=alt.Color("target:N", scale=alt.Scale(range=[GREEN, ORANGE]), title=None))
            st.altair_chart(chart, width="stretch")
            st.dataframe(frame.groupby("target")[feature].describe().round(2))
        else:
            by_level = (frame.groupby(feature)[TARGET].agg(["mean", "size"]).reset_index()
                        .rename(columns={"mean": "share", "size": "respondents"}))
            by_level[feature] = by_level[feature].astype(str)
            chart = alt.Chart(by_level).mark_bar(color=BLUE).encode(
                x=alt.X(f"{feature}:N", title="answer", sort=None),
                y=alt.Y("share:Q", title="would consider buying more", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                tooltip=[feature, alt.Tooltip("share:Q", format=".1%"), "respondents"])
            st.altair_chart(chart, width="stretch")
            st.caption("Bar = share of respondents giving that answer who would consider buying more; hover for counts.")

    with tab_corr:
        corr_group = st.selectbox("Group", [g for g in FEATURE_GROUPS if len(FEATURE_GROUPS[g]) > 2],
                                  index=3, format_func=GROUP_LABELS.get)
        columns = [f for f in FEATURE_GROUPS[corr_group] if f not in NOMINAL_FEATURES]
        corr = view[columns].corr(method="spearman").reset_index().melt(id_vars="index", var_name="other", value_name="rho")
        heat = alt.Chart(corr).mark_rect().encode(
            x=alt.X("other:N", sort=columns, title=None), y=alt.Y("index:N", sort=columns, title=None),
            color=alt.Color("rho:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1], reverse=True), title="Spearman"),
            tooltip=["index", "other", alt.Tooltip("rho:Q", format=".2f")]).properties(height=420)
        st.altair_chart(heat, width="stretch")
        st.caption("Items of the same scale correlate (multicollinearity), which is why the models use regularisation "
                   "and why importance is also measured per group.")

    with tab_figures:
        for name, caption in [("p03_target_distribution.png", "Target distribution"),
                              ("p03_country_profiles.png", "Country profiles"),
                              ("p03_cramers_v.png", "Strongest associations with the target")]:
            st.image(str(config.FIGURES_DIR / name), caption=caption)


# ---------------------------------------------------------------- page 3: preprocessing
def page_preprocessing():
    st.title("Preprocessing")
    validation = load_table("p01_validation_summary.csv")
    cols = st.columns(4)
    cols[0].metric("Rows × columns", "4,216 × 127")
    cols[1].metric("Missing cells (all routing)", "59,587")
    cols[2].metric("Impossible values corrected", "7")
    cols[3].metric("Model features", f"{len(ALL_FEATURES)}")

    tab_check, tab_decisions, tab_clean, tab_pipe = st.tabs(
        ["1 Validation", "2 Variable decisions", "3 Cleaning & features", "4 Pipeline & protocol"])
    with tab_check:
        st.dataframe(validation, hide_index=True)
        st.markdown("All three files match Zenodo's MD5 checksums. Every missing value is explained by a "
                    "questionnaire routing rule, so `dropna()` was never used.")
    with tab_decisions:
        decisions = load_table("p02_variable_decisions.csv")
        counts = decisions["decision"].value_counts()
        c = st.columns(4)
        for col, key in zip(c, ["use", "engineer", "exclude", "target"]):
            col.metric(key, int(counts.get(key, 0)))
        chosen = st.multiselect("Show decisions", ["use", "engineer", "exclude", "target"], default=["exclude"])
        st.dataframe(decisions[decisions["decision"].isin(chosen)], hide_index=True)
        st.caption("Leakage rule: anything measuring the same future intention as the target is excluded.")
    with tab_clean:
        rules = pd.DataFrame([
            ("Children/teenagers blank for one-person households", "→ 0 (question not asked)", "603"),
            ("% unused furniture above 100", "→ missing, median-imputed in the pipeline", "2"),
            ("Furniture lifespan above 100 years (e.g. 2030)", "→ missing, median-imputed in the pipeline", "5"),
            ("Lifespan beliefs (skewed)", "→ log(1 + years)", "all"),
            ("Four country versions of education", "→ one 5-level feature", "all"),
            ("Income bands in four currencies", "→ relative band position (0–1)", "all"),
            ("Familiarity scales (1 = very familiar)", "→ reversed: higher = more familiar", "5 items"),
            ("Repair habit (7 answers)", "→ 0 buy new / 1 repair if not too old / 2 always repair", "2 items"),
            ("Ownership bands (15 items)", "→ estimated furniture and electronics counts", "2 features"),
        ], columns=["problem or variable", "rule", "affected"])
        st.dataframe(rules, hide_index=True)
        dictionary = load_table("p04_feature_dictionary.csv")
        group = st.selectbox("Feature dictionary", ["all"] + list(FEATURE_GROUPS),
                             format_func=lambda g: "All 67 features" if g == "all" else GROUP_LABELS[g])
        st.dataframe(dictionary if group == "all" else dictionary[dictionary["group"] == group], hide_index=True)
    with tab_pipe:
        preprocess = load_models()[SELECTED].named_steps["preprocess"]
        steps = pd.DataFrame([
            {"feature type": name, "input features": len(columns),
             "steps": " → ".join(type(step).__name__ for _, step in getattr(transformer, "steps", [(None, transformer)]))}
            for name, transformer, columns in preprocess.transformers_ if name != "remainder"])
        st.dataframe(steps, hide_index=True)
        st.write(f"67 input features become **{len(preprocess.get_feature_names_out())} model columns** after one-hot "
                 "encoding. Imputation, scaling and encoding sit inside the pipeline, so in cross-validation they are "
                 "learned from the training folds only (no leakage).")
        with st.expander("Pre-specified validation protocol (written before any model was trained)"):
            st.json(load_json(config.TABLES_DIR / "p05_protocol.json"))


# ---------------------------------------------------------------- page 4: model training
def page_training():
    st.title("Model training")
    st.caption("All results are 5-fold cross-validation on the 3,372 development respondents; the test set was not used here.")
    tuning = load_table("p07_tuning_results.csv", index_col="model")
    experiment_a = load_table("p07_experiment_a.csv", index_col="model")
    initial = load_table("p06_initial_cv.csv", index_col="model")

    cols = st.columns(4)
    cols[0].metric("Models compared", "5 + 2 baselines")
    cols[1].metric("Hyperparameter combinations", int(tuning["combinations tried"].sum()))
    cols[2].metric(f"Best CV macro-F1 ({SELECTED})", f"{tuning.loc[SELECTED, 'cv_macro_f1']:.3f}",
                   f"{tuning.loc[SELECTED, 'cv_macro_f1'] - initial.loc['Dummy (majority)', 'cv_macro_f1']:+.3f} vs baseline")
    cols[3].metric("Chosen threshold", f"{THRESHOLDS[SELECTED]:.2f}")

    tab_models, tab_initial, tab_tuning, tab_threshold, tab_b = st.tabs(
        ["1 The five models", "2 Untuned baseline", "3 Tuning & selection", "4 Thresholds", "5 Experiment B"])

    with tab_models:
        columns = st.columns(3)
        for i, (name, (how, strengths, limits)) in enumerate(MODEL_CARDS.items()):
            with columns[i % 3].container(border=True):
                st.markdown(f"**{name}**" + ("  ⭐ selected" if name == SELECTED else ""))
                st.write(how)
                st.markdown(f"➕ {strengths}  \n➖ {limits}")
                st.caption(f"Tuned CV macro-F1 {tuning.loc[name, 'cv_macro_f1']:.3f} · best settings: {tuning.loc[name, 'best_params']}")

    with tab_initial:
        plot = initial.loc[["Dummy (majority)", "Dummy (stratified)"] + REAL_MODELS,
                           ["train_macro_f1", "cv_macro_f1"]].reset_index()
        plot = plot.melt(id_vars="model", var_name="data", value_name="macro-F1")
        plot["data"] = plot["data"].map({"train_macro_f1": "training folds", "cv_macro_f1": "validation folds"})
        chart = alt.Chart(plot).mark_bar().encode(
            y=alt.Y("model:N", sort=None, title=None), x=alt.X("macro-F1:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("data:N", scale=alt.Scale(range=[GREY, BLUE]), title=None), yOffset="data:N",
            tooltip=["model", "data", alt.Tooltip("macro-F1:Q", format=".3f")]).properties(height=330)
        st.altair_chart(chart, width="stretch")
        st.markdown("Untuned trees and ensembles score **1.000 on their training folds** but about 0.65–0.71 on "
                    "validation: they memorise. Logistic regression's gap is only 0.03.")
        st.dataframe(pretty(initial[["cv_macro_f1", "cv_macro_f1_sd", "cv_balanced_accuracy", "cv_roc_auc",
                                     "train_macro_f1", "overfit_gap"]]))

    with tab_tuning:
        best = experiment_a["cv_macro_f1"].idxmax()
        cutoff = experiment_a.loc[best, "cv_macro_f1"] - experiment_a.loc[best, "standard_error"]
        plot = experiment_a.reset_index()
        plot["low"], plot["high"] = plot["cv_macro_f1"] - plot["cv_macro_f1_sd"], plot["cv_macro_f1"] + plot["cv_macro_f1_sd"]
        plot["status"] = np.where(plot["model"] == SELECTED, "selected", "other")
        base = alt.Chart(plot).encode(y=alt.Y("model:N", sort="-x", title=None))
        untuned = base.mark_point(shape="circle", color=GREY, size=80).encode(x="untuned_cv_macro_f1:Q")
        tuned = base.mark_point(filled=True, size=140).encode(
            x=alt.X("cv_macro_f1:Q", scale=alt.Scale(domain=[0.6, 0.78]), title="cross-validated macro-F1"),
            color=alt.Color("status:N", scale=alt.Scale(domain=["selected", "other"], range=[ORANGE, BLUE]), legend=None),
            tooltip=["model", alt.Tooltip("cv_macro_f1:Q", format=".3f"), alt.Tooltip("untuned_cv_macro_f1:Q", format=".3f")])
        error = base.mark_errorbar().encode(x="low:Q", x2="high:Q")
        rule = alt.Chart(pd.DataFrame({"x": [cutoff]})).mark_rule(strokeDash=[5, 4], color="black").encode(x="x:Q")
        st.altair_chart((error + untuned + tuned + rule).properties(height=260), width="stretch")
        st.caption("Grey circle = untuned, coloured dot = tuned (± SD), dashed line = one-standard-error cut-off.")
        with st.container(border=True):
            st.markdown(
                f"**Selection rule, fixed before training:** the highest mean CV macro-F1 is **{best} "
                f"({experiment_a.loc[best, 'cv_macro_f1']:.3f})**; any simpler model within one standard error "
                f"(≥ {cutoff:.3f}) is preferred. **{SELECTED} ({experiment_a.loc[SELECTED, 'cv_macro_f1']:.3f})** is "
                "within the band and simpler, more stable (smaller SD) and has the best ROC-AUC, so it is selected.")
        st.dataframe(pretty(tuning[["search", "combinations tried", "cv_macro_f1", "cv_macro_f1_sd",
                                    "cv_balanced_accuracy", "cv_roc_auc", "train_macro_f1", "best_params"]]))
        c1, c2 = st.columns([1, 2])
        model = c1.selectbox("Best 10 combinations tried for", REAL_MODELS, index=REAL_MODELS.index(SELECTED))
        results = load_table(f"p07_cv_results_{slug(model)}.csv").sort_values("rank_test_macro_f1")
        st.dataframe(results[["params", "mean_test_macro_f1", "std_test_macro_f1", "mean_test_roc_auc",
                              "mean_train_macro_f1"]].head(10).round(3), hide_index=True)
        with st.expander("Search spaces"):
            st.json(load_json(config.TABLES_DIR / "p07_search_spaces.json"))

    with tab_threshold:
        st.markdown("A model outputs a probability; the **threshold** turns it into yes/no. Each model's threshold was "
                    "chosen to maximise macro-F1 on **out-of-fold development predictions**, never on the test set.")
        st.dataframe(pretty(load_table("p07_thresholds.csv", index_col="model")))
        st.image(str(config.FIGURES_DIR / "p07_threshold_curves.png"), width=700)

    with tab_b:
        experiment = load_table("p07_experiment_b.csv")
        c1, c2 = st.columns(2)
        design = c1.radio("Design", ["ladder", "single block"], horizontal=True,
                          format_func=lambda d: "Cumulative ladder" if d == "ladder" else "Demographics + one block")
        metric = c2.radio("Metric", ["cv_roc_auc", "cv_macro_f1"], horizontal=True,
                          format_func=lambda m: "ROC-AUC" if m == "cv_roc_auc" else "Macro-F1")
        part = experiment[experiment["design"] == design]
        chart = alt.Chart(part).mark_bar().encode(
            y=alt.Y("feature set:N", sort=None, title=None), x=alt.X(f"{metric}:Q", scale=alt.Scale(domain=[0.5, 0.86]),
                                                                    title=COLUMN_NAMES[metric]),
            color=alt.Color("model:N", scale=alt.Scale(range=[BLUE, GREEN])), yOffset="model:N",
            tooltip=["feature set", "model", "features", alt.Tooltip(f"{metric}:Q", format=".3f")]).properties(height=380)
        st.altair_chart(chart, width="stretch")
        st.success("Demographics alone: ROC-AUC 0.61–0.63. Current behaviour adds the most (+0.10), then attitudes and "
                   "motivations. All drivers together reach 0.74–0.76; current refurbished purchasing adds another +0.07.")


# ---------------------------------------------------------------- page 5: model evaluation
def page_evaluation():
    st.title("Model evaluation")
    st.caption("Independent test set: 844 respondents used once, after every choice was frozen.")
    metrics = live_test_metrics()
    ci = load_table("p08_bootstrap_ci.csv", index_col=0)
    cols = st.columns(3)
    for col, key, label in zip(cols, ["macro_f1", "balanced_accuracy", "roc_auc"], ["Macro-F1", "Balanced accuracy", "ROC-AUC"]):
        col.metric(f"{label} ({SELECTED})", f"{metrics.loc[SELECTED, key]:.3f}",
                   help=f"95% bootstrap interval {ci.loc[key, 'ci_low']:.3f}–{ci.loc[key, 'ci_high']:.3f}")

    tab_results, tab_explore, tab_country, tab_importance = st.tabs(
        ["Test results", "Explore threshold & countries", "Across countries (Experiment C)", "What the model uses"])

    with tab_results:
        table = metrics.drop(columns=["tn", "fp", "fn", "tp"]).astype(float)
        st.dataframe(pretty(table).style.highlight_max(axis=0, subset=["Macro-F1", "Balanced accuracy", "ROC-AUC"],
                                                       color="#d4edda").format(precision=3))
        st.markdown(f"Logistic regression ({metrics.loc['Logistic Regression', 'macro_f1']:.3f}) and {SELECTED} "
                    f"({metrics.loc[SELECTED, 'macro_f1']:.3f}) are practically tied on macro-F1 — the "
                    "difference is far inside the confidence interval. The frozen choice was not changed, because "
                    "picking a model on test results would be leakage.")
        st.image(str(config.FIGURES_DIR / "p08_test_curves.png"), caption="Confusion matrix, ROC and precision-recall curves (notebook, Phase 08)")
        c1, c2 = st.columns([1, 1])
        c1.image(str(config.FIGURES_DIR / "p08_calibration.png"), width=380)
        c2.markdown("**Calibration.** Points above the diagonal mean the predicted probabilities are too low — the "
                    "expected side effect of class weighting. The scores rank respondents well (high ROC-AUC) but "
                    "should be read as a ranking, not as exact probabilities. Brier score 0.149 vs 0.190 for "
                    "predicting the base rate.")

    with tab_explore:
        st.caption("For exploration only: the reported results use the threshold fixed on development data.")
        predictions = test_probabilities()
        left, right = st.columns([1, 2])
        with left:
            model = st.selectbox("Model", REAL_MODELS, index=REAL_MODELS.index(SELECTED))
            threshold = st.slider("Decision threshold", 0.05, 0.95, float(THRESHOLDS[model]), 0.01)
            countries = st.multiselect("Countries", COUNTRIES, default=COUNTRIES, key="eval_countries")
        subset = predictions[predictions["country"].isin(countries)]
        if subset.empty or subset[TARGET].nunique() < 2:
            right.warning("Select countries that contain both classes.")
        else:
            result = classification_metrics(subset[TARGET], subset[model], threshold)
            with right:
                c = st.columns(4)
                for col, key, label in zip(c, ["macro_f1", "balanced_accuracy", "recall", "specificity"],
                                           ["Macro-F1", "Balanced acc.", "Recall (1)", "Specificity (0)"]):
                    col.metric(label, f"{result[key]:.3f}")
                matrix = pd.DataFrame([["true negative", "would not", "would not", result["tn"]],
                                       ["false positive", "would not", "would consider", result["fp"]],
                                       ["false negative", "would consider", "would not", result["fn"]],
                                       ["true positive", "would consider", "would consider", result["tp"]]],
                                      columns=["cell", "actual", "predicted", "respondents"])
                heat = alt.Chart(matrix).mark_rect().encode(
                    x=alt.X("predicted:N", sort=["would not", "would consider"]),
                    y=alt.Y("actual:N", sort=["would not", "would consider"]),
                    color=alt.Color("respondents:Q", scale=alt.Scale(scheme="greens"), legend=None))
                text = heat.mark_text(fontSize=16).encode(text="respondents:Q", color=alt.value("black"))
                st.altair_chart((heat + text).properties(height=220), width="stretch")
                st.caption(f"{len(subset)} test respondents · ROC-AUC {result['roc_auc']:.3f}. A lower threshold finds "
                           "more would-be buyers (fewer false negatives) but targets more non-buyers (more false positives).")
            curves = []
            for name in REAL_MODELS:
                fpr, tpr, _ = roc_curve(subset[TARGET], subset[name])
                curves.append(pd.DataFrame({"false positive rate": fpr, "true positive rate": tpr, "model": name}))
            roc = alt.Chart(pd.concat(curves)).mark_line().encode(x="false positive rate:Q", y="true positive rate:Q", color="model:N")
            diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color=GREY).encode(x="x", y="y")
            st.altair_chart((roc + diagonal).properties(height=330, title="ROC curves for the selected countries"), width="stretch")

    with tab_country:
        loco = load_table("p09_leave_one_country_out.csv")
        model = st.radio("Model", ["Logistic Regression", SELECTED], horizontal=True)
        part = loco[loco["model"] == model]
        chart = alt.Chart(part).mark_bar().encode(
            x=alt.X("country:N", sort=COUNTRIES, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("roc_auc:Q", scale=alt.Scale(domain=[0.5, 0.9]), title="ROC-AUC"),
            color=alt.Color("setting:N", scale=alt.Scale(range=[ORANGE, BLUE]), title=None), xOffset="setting:N",
            tooltip=["country", "setting", alt.Tooltip("roc_auc:Q", format=".3f"), alt.Tooltip("macro_f1:Q", format=".3f"),
                     alt.Tooltip("specificity:Q", format=".3f")]).properties(height=320)
        st.altair_chart(chart, width="stretch")
        st.markdown("**Leave-one-country-out** = trained on the other three countries; **pooled CV** = the country was "
                    "seen in training. The small gap (mean ROC-AUC loss 0.004–0.018) means the patterns are largely "
                    "shared across countries; India and South Africa are harder to classify in both settings.")
        st.dataframe(pretty(part.drop(columns="model")), hide_index=True)

    with tab_importance:
        left, right = st.columns(2)
        groups = load_table("p10_group_importance.csv")
        groups["group"] = groups["group"].map(GROUP_LABELS)
        left.altair_chart(alt.Chart(groups).mark_bar(color=GREEN).encode(
            y=alt.Y("group:N", sort="-x", title=None),
            x=alt.X("auc_drop_mean:Q", title="drop in ROC-AUC when the group is shuffled"),
            tooltip=["group", "features", alt.Tooltip("auc_drop_mean:Q", format=".4f")]).properties(
            height=300, title="Feature groups (permutation, test set)"), width="stretch")
        coefficients = load_table("p10_logistic_coefficients.csv", index_col=0).rename_axis("column").reset_index()
        top = coefficients.reindex(coefficients["coefficient"].abs().sort_values(ascending=False).index).head(15)
        top["direction"] = np.where(top["coefficient"] > 0, "more likely", "less likely")
        right.altair_chart(alt.Chart(top).mark_bar().encode(
            y=alt.Y("column:N", sort="-x", title=None), x=alt.X("coefficient:Q", title="log-odds per SD"),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["more likely", "less likely"], range=[GREEN, ORANGE]), title=None),
            tooltip=["column", alt.Tooltip("coefficient:Q", format=".3f")]).properties(
            height=300, title="Largest logistic regression effects"), width="stretch")
        st.caption("Importance shows what the models use, not what causes intentions.")
        errors = load_table("p10_errors_by_current_refurb.csv")
        st.markdown("**Where the model is wrong** (test set, by current refurbished purchasing)")
        st.dataframe(errors.round(3), hide_index=True)


# ---------------------------------------------------------------- page 6: prediction
LIKERT_AGREE = {1: "strongly disagree", 2: "disagree", 3: "neutral", 4: "agree", 5: "strongly agree"}
FREQUENCY = {1: "never", 2: "rarely", 3: "sometimes", 4: "always"}
INFLUENCE = {1: "not at all", 2: "slightly", 3: "moderately", 4: "very", 5: "extremely"}
IMPORTANCE = {1: "not important", 2: "slightly", 3: "moderately", 4: "very", 5: "extremely"}
FAMILIARITY = {1: "not familiar at all", 2: "not very", 3: "somewhat", 4: "familiar", 5: "very familiar"}
REPAIR_DEGREE = {1: "repair nothing", 2: "up to 30%", 3: "up to 60%", 4: "almost all"}
REPAIR_HABIT = {0: "buy a new product right away", 1: "repair only if not too old", 2: "always repair first"}
EDUCATION = {1: "no education", 2: "primary school", 3: "secondary or vocational", 4: "bachelor", 5: "master or higher"}
SPACE = {1: "up to 30 m²", 2: "31-60 m²", 3: "61-90 m²", 4: "91-120 m²", 5: "121-150 m²", 6: "151 m² or more"}
PRESETS = {
    "Typical respondent": {},
    "Committed circular consumer": {"26.4present_refurb": 4, "26.5present_share": 4, "26.2present_reuse": 4,
                                    "28.implement": 5, "63.6mot_values": 5, "63.7mot_att": 5, "62.8barr_val": 1,
                                    "62.7barr_sust": 1, "ce_familiarity": 5},
    "Occasional buyer, undecided": {"26.4present_refurb": 2, "26.5present_share": 2, "28.implement": 3,
                                    "63.6mot_values": 3, "62.8barr_val": 3, "62.7barr_sust": 3},
    "Sceptical non-buyer": {"26.4present_refurb": 1, "26.5present_share": 1, "26.2present_reuse": 1, "28.implement": 2,
                            "63.6mot_values": 2, "63.7mot_att": 2, "62.8barr_val": 5, "62.7barr_sust": 5,
                            "ce_familiarity": 2},
}


def scale_for(feature):
    if feature.startswith("26."):
        return FREQUENCY
    if feature.startswith(("38.", "39.")):
        return REPAIR_DEGREE
    if feature.startswith("61."):
        return INFLUENCE
    if feature == "28.implement":
        return IMPORTANCE
    if feature.startswith(("ce_familiarity", "know_")):
        return FAMILIARITY
    if feature.startswith("repair_habit"):
        return REPAIR_HABIT
    return LIKERT_AGREE


@st.cache_data
def typical_answers():
    """Starting values: development-set median (numbers, scales) or most common answer (categories)."""
    dev = load_features()
    dev = dev[dev["partition"] == "development"]
    return {f: (dev[f].mode().iloc[0] if f in NOMINAL_FEATURES else float(dev[f].median())) for f in ALL_FEATURES}


def page_prediction():
    st.title("Consumer intention prediction")
    st.info(CAVEAT)
    preset = st.radio("Start from a profile", list(PRESETS), horizontal=True,
                      help="Each profile pre-fills the answers; you can still change any of them below.")
    defaults = {**typical_answers(), **PRESETS[preset]}
    profile = dict(defaults)
    key = slug(preset)  # new widget keys per profile, so switching profile resets the answers

    form, result_col = st.columns([3, 2], gap="large")
    with form:
        st.markdown("#### Key answers")
        c1, c2, c3 = st.columns(3)
        profile["country"] = c1.selectbox("Country", COUNTRIES, index=COUNTRIES.index(defaults["country"]), key=f"{key}_country")
        profile["age"] = c2.number_input("Age", 18, 90, int(defaults["age"]), key=f"{key}_age")
        profile["female"] = float(c3.radio("Gender", ["male", "female"], index=int(defaults["female"]),
                                           horizontal=True, key=f"{key}_gender") == "female")
        for feature, label, scale in [
                ("26.4present_refurb", "How often do you currently purchase refurbished products?", FREQUENCY),
                ("28.implement", "How important is it to you to implement circular behaviours?", IMPORTANCE),
                ("62.8barr_val", "Repaired/refurbished goods have a lower value (barrier)", LIKERT_AGREE),
                ("62.7barr_sust", "I doubt that circular products help sustainability (barrier)", LIKERT_AGREE)]:
            profile[feature] = st.select_slider(label, options=list(scale), value=int(defaults[feature]),
                                                format_func=scale.get, key=f"{key}_{feature}")

        with st.expander("Household and socio-economic details"):
            c1, c2, c3 = st.columns(3)
            profile["education"] = float(c1.selectbox("Highest education", list(EDUCATION), index=int(defaults["education"]) - 1,
                                                      format_func=EDUCATION.get, key=f"{key}_education"))
            bands = income_labels()[profile["country"]]
            band = c2.selectbox(f"Household income after tax ({profile['country']})", range(1, len(bands) + 1),
                                index=len(bands) // 2, format_func=lambda b: bands[b - 1], key=f"{key}_income_{profile['country']}")
            country_code = [k for k, v in COUNTRY_LABELS.items() if v == profile["country"]][0]
            profile["income_rel"] = (band - 1) / (INCOME_BANDS[country_code] - 1)
            occupations, residences = list(OCCUPATION_LABELS.values()), list(RESIDENCE_LABELS.values())
            profile["occupation"] = c3.selectbox("Occupation", occupations, index=occupations.index(defaults["occupation"]),
                                                 format_func=lambda s: s.replace("_", " "), key=f"{key}_occupation")
            c1, c2, c3 = st.columns(3)
            profile["residence"] = c1.selectbox("Residence", residences, index=residences.index(defaults["residence"]),
                                                format_func=lambda s: s.replace("_", " "), key=f"{key}_residence")
            profile["living_space"] = float(c2.selectbox("Living space", list(SPACE), index=int(defaults["living_space"]) - 1,
                                                         format_func=SPACE.get, key=f"{key}_space"))
            profile["household_size"] = float(c3.number_input("People in household", 1, 15, int(defaults["household_size"]),
                                                              key=f"{key}_household"))
            c1, c2 = st.columns(2)
            profile["kids_0_12"] = float(c1.number_input("Children aged 0-12", 0, 10, 0, key=f"{key}_kids"))
            profile["teens_13_17"] = float(c2.number_input("Teenagers aged 13-17", 0, 10, 0, key=f"{key}_teens"))
            if profile["kids_0_12"] + profile["teens_13_17"] > profile["household_size"] - 1:
                st.warning("Children plus teenagers cannot exceed the household size minus the respondent.")

        shown = {"26.4present_refurb", "28.implement", "62.8barr_val", "62.7barr_sust"}
        for group in ["behaviour", "knowledge", "attitudes", "barriers", "social_influence", "motivations"]:
            with st.expander(GROUP_LABELS[group]):
                for feature in (f for f in FEATURE_GROUPS[group] if f not in shown):
                    label = f"{short_question(feature, 120)}"
                    if feature in ("32.elec_new", "33.furn_new", "34.elec_unused", "35.furn_unused"):
                        profile[feature] = float(st.slider(label + " (%)", 0, 100, int(defaults[feature]), key=f"{key}_{feature}"))
                    elif feature in ("furniture_items", "electronics_items"):
                        profile[feature] = float(st.number_input(label + " (estimated count)", 0.0, 100.0, float(defaults[feature]),
                                                                 key=f"{key}_{feature}"))
                    elif feature in ("years_ext_furn_log", "years_ext_elec_log"):
                        years = st.number_input(label + " (extra years)", 0, 100, int(round(np.expm1(defaults[feature]))),
                                                key=f"{key}_{feature}")
                        profile[feature] = float(np.log1p(years))
                    else:
                        scale = scale_for(feature)
                        start = int(round(defaults[feature]))
                        profile[feature] = float(st.select_slider(label, options=list(scale),
                                                                  value=start if start in scale else list(scale)[0],
                                                                  format_func=scale.get, key=f"{key}_{feature}"))

    row = pd.DataFrame([profile])[ALL_FEATURES]
    models = load_models()
    scores = {name: float(models[name].predict_proba(row)[:, 1][0]) for name in ["Random Forest", "Logistic Regression", "XGBoost"]}
    with result_col:
        st.markdown("#### Prediction")
        score, threshold = scores[SELECTED], THRESHOLDS[SELECTED]
        with st.container(border=True):
            if score >= threshold:
                st.success("**Would consider purchasing refurbished products more**")
            else:
                st.warning("**Would not consider purchasing refurbished products more**")
            st.metric(f"{SELECTED} score", f"{score:.2f}", f"{score - threshold:+.2f} vs threshold {threshold:.2f}")
            st.progress(min(max(score, 0.0), 1.0))
        agreement = pd.DataFrame([{"model": name, "score": round(s, 3), "threshold": THRESHOLDS[name],
                                   "prediction": "yes" if s >= THRESHOLDS[name] else "no"} for name, s in scores.items()])
        st.dataframe(agreement, hide_index=True)

        st.markdown("#### What if current purchasing changed?")
        what_if = []
        for level, label in FREQUENCY.items():
            changed = row.copy()
            changed["26.4present_refurb"] = float(level)
            what_if.append({"current refurbished purchasing": label,
                            "score": float(models[SELECTED].predict_proba(changed)[:, 1][0])})
        what_if = pd.DataFrame(what_if)
        line = alt.Chart(what_if).mark_line(point=True, color=GREEN).encode(
            x=alt.X("current refurbished purchasing:N", sort=list(FREQUENCY.values())),
            y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1])), tooltip=[alt.Tooltip("score:Q", format=".2f")])
        rule = alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(strokeDash=[5, 4], color=ORANGE).encode(y="y:Q")
        st.altair_chart((line + rule).properties(height=230), width="stretch")
        st.caption("Same profile, only current purchasing changed; dashed line = decision threshold. "
                   "This shows what the model uses, not a causal effect.")
        st.caption("Scores rank profiles well (test ROC-AUC 0.83) but tend to be lower than true probabilities. "
                   "Errors are most common for people who rarely buy refurbished products and in South Africa.")


# ---------------------------------------------------------------- navigation
def main():
    pages = [
        st.Page(page_overview, title="Overview", icon=":material/home:", default=True),
        st.Page(page_exploration, title="Data Exploration", icon=":material/bar_chart:", url_path="exploration"),
        st.Page(page_preprocessing, title="Preprocessing", icon=":material/tune:", url_path="preprocessing"),
        st.Page(page_training, title="Model Training", icon=":material/model_training:", url_path="training"),
        st.Page(page_evaluation, title="Model Evaluation", icon=":material/fact_check:", url_path="evaluation"),
        st.Page(page_prediction, title="Consumer Intention Prediction", icon=":material/person_search:", url_path="prediction"),
    ]
    page = st.navigation(pages)
    sidebar_info()
    page.run()


if __name__ == "__main__":
    main()
