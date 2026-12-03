"""Basic tests that the project's parts fit together: data, features, saved models and app.

Run from the project folder:  python3 -m uv run pytest -q
"""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import load_codebook, load_raw, md5_checksum
from src.features import ALL_FEATURES, FEATURE_GROUPS, TARGET, engineer_features

ZENODO_MD5 = {
    config.RAW_CSV: "7b260c8ee25dd370689320349cc95510",
    config.CODEBOOK_XLSX: "6f20fe451ada0f08a9d07996add3fc32",
    config.QUESTIONNAIRE_PDF: "62db9c01bcd14494401c1015af505e69",
}
MODELS = ["dummy_majority", "logistic_regression", "knn", "decision_tree", "random_forest", "xgboost"]


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def features(raw):
    return engineer_features(raw)


def test_raw_files_identical_to_zenodo():
    for path, expected in ZENODO_MD5.items():
        assert path.exists(), f"missing {path.name}"
        assert md5_checksum(path) == expected, f"{path.name} differs from the Zenodo original"


def test_raw_data_shape_and_codebook(raw):
    assert raw.shape == (4216, 127)
    assert raw["id"].is_unique
    assert list(load_codebook()["variable"]) == list(raw.columns)


def test_feature_engineering(features):
    assert len(ALL_FEATURES) == 67
    assert sum(len(group) for group in FEATURE_GROUPS.values()) == 67
    assert set(ALL_FEATURES) <= set(features.columns)
    # only the 7 impossible answers set to missing in Phase 04 remain missing
    assert int(features[ALL_FEATURES].isna().sum().sum()) == 7
    assert features["kids_0_12"].notna().all() and features["teens_13_17"].notna().all()
    assert features["income_rel"].between(0, 1).all()
    assert features["education"].between(1, 5).all()
    assert features[TARGET].isin([0, 1]).all()


def test_split_ids_cover_every_respondent_once(raw):
    split = pd.read_csv(config.DATA_PROCESSED / "split_ids.csv")
    assert split["id"].is_unique and set(split["id"]) == set(raw["id"])
    assert split["partition"].value_counts().to_dict() == {"development": 3372, "test": 844}


def test_metadata_matches_features():
    with open(config.MODELS_DIR / "model_metadata.json") as handle:
        metadata = json.load(handle)
    assert metadata["features"] == ALL_FEATURES
    assert metadata["target"] == TARGET
    assert metadata["selected_model"] in metadata["thresholds"]


@pytest.mark.parametrize("name", MODELS)
def test_saved_models_predict_probabilities(name, features):
    model = joblib.load(config.MODELS_DIR / f"{name}.joblib")
    proba = model.predict_proba(features[ALL_FEATURES].head(50))[:, 1]
    assert proba.shape == (50,)
    assert np.all((proba >= 0) & (proba <= 1))


def test_selected_model_reproduces_test_result(features):
    split = pd.read_csv(config.DATA_PROCESSED / "split_ids.csv")
    test = features[features["id"].isin(split.loc[split["partition"] == "test", "id"])]
    with open(config.MODELS_DIR / "model_metadata.json") as handle:
        metadata = json.load(handle)
    model = joblib.load(config.MODELS_DIR / "random_forest.joblib")
    from src.modeling import classification_metrics
    result = classification_metrics(test[TARGET], model.predict_proba(test[ALL_FEATURES])[:, 1],
                                     metadata["thresholds"]["Random Forest"])
    assert abs(result["macro_f1"] - 0.723) < 0.01
    assert abs(result["roc_auc"] - 0.827) < 0.01


def test_app_imports_and_pages_exist():
    import app
    for page in ["page_overview", "page_exploration", "page_preprocessing",
                 "page_training", "page_evaluation", "page_prediction"]:
        assert callable(getattr(app, page))
