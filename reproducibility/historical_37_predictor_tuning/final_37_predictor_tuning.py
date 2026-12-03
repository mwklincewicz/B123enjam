"""Final 37-feature SEO Top-5 model."""


from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, ParameterSampler, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


# =============================================================================
# SETTINGS
# =============================================================================

DATA_PATH = Path("data/RAT_Search_Results_Trends_SEO_2025.csv")
OUTPUT_DIR = Path("outputs/final_37_tuned_model")

QUERY = "query"
ENGINE = "searchengine"
POSITION = "position"
TARGET = "high_ranking"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLDS = 5
THRESHOLD = 0.50
PERMUTATION_REPEATS = 3
RF_RANDOM_CANDIDATES = 19       # + previous best = 20 candidates
XGB_RANDOM_CANDIDATES = 24      # + previous best = 25 candidates

EXPECTED = {
    "usable_rows": 85_872,
    "usable_queries": 1_519,
    "training_rows": 68_667,
    "test_rows": 17_205,
    "training_queries": 1_215,
    "test_queries": 304,
}

SOCIAL_DOMAINS = {
    "instagram.com", "facebook.com", "tiktok.com", "youtube.com", "youtu.be",
    "twitter.com", "x.com", "linkedin.com", "pinterest.com", "reddit.com",
}

LOG_SOURCES = [
    "external_link_count",
    "internal_link_count",
    "nofollow",
    "loading_time",
    "url_length",
]

FEATURE_GROUPS = {
    "technical_binary": [
        "https", "robots_txt", "sitemap", "viewport", "wordpress",
        "h1_present", "canonical_present",
    ],
    "links_performance": [
        "log_external_link_count", "log_internal_link_count", "log_nofollow",
        "log_loading_time", "log_url_length",
    ],
    "retained_scores": [
        "content_length_score", "link_quality_score", "navigation_score",
    ],
    "technology_tools": [
        "analytics_tool_count", "ads_tool_count", "seo_tool_count",
    ],
    "structured_data": [
        "micros_count", "has_json_ld", "has_schema_org", "has_rel_license",
    ],
    "url_structure": [
        "url_path_depth", "url_parameter_count", "url_digit_count",
        "url_slug_length", "url_is_homepage", "is_social_platform",
    ],
    "title_description": ["page_title_length", "meta_description_length"],
    "keywords": [
        "keyword_in_url", "keyword_in_title", "keyword_in_description",
        "keyword_in_headers",
    ],
    "social_metadata": ["og_tag_count", "twitter_tag_count"],
    "searchengine_context": [ENGINE],
}

FEATURES = [feature for group in FEATURE_GROUPS.values() for feature in group]

PROHIBITED = {
    POSITION, QUERY, "result", "main", "ip", "created_at", "seo_score",
    "seo_classification", "analysis_explanation", "category_content_quality",
    "category_meta_elements", "category_technical_seo",
    "category_user_experience", "content_type", "exclusion_reason",
    "external_links", "internal_links", "description_score", "title_score",
    "social_tags_score", "keyword_optimization_score", "og",
    "heading_structure_score", "image_optimization_score",
}

RF_REFERENCE = {
    "n_estimators": 500,
    "max_depth": 60,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "max_features": 0.3,
    "max_samples": None,
    "class_weight": "balanced",
}

XGB_REFERENCE = {
    "n_estimators": 500,
    "max_depth": 9,
    "learning_rate": 0.04,
    "min_child_weight": 2,
    "gamma": 0.1,
    "subsample": 0.85,
    "colsample_bytree": 0.90,
    "reg_alpha": 0.1,
    "reg_lambda": 20.0,
    "scale_pos_weight": 3.0,
}

RF_SPACE = {
    "n_estimators": [400, 500, 700, 900],
    "max_depth": [None, 30, 45, 60, 80],
    "min_samples_split": [2, 5, 10, 15],
    "min_samples_leaf": [1, 2, 3, 5],
    "max_features": ["sqrt", 0.20, 0.30, 0.40, 0.50],
    "max_samples": [None, 0.80, 0.90],
    "class_weight": ["balanced", "balanced_subsample"],
}

XGB_SPACE = {
    "n_estimators": [300, 500, 700, 900],
    "max_depth": [4, 6, 8, 9, 10],
    "learning_rate": [0.02, 0.04, 0.06, 0.08],
    "min_child_weight": [1, 2, 5, 10],
    "gamma": [0.0, 0.1, 0.3],
    "subsample": [0.75, 0.85, 1.0],
    "colsample_bytree": [0.70, 0.85, 0.90, 1.0],
    "reg_alpha": [0.0, 0.1, 0.5, 1.0],
    "reg_lambda": [5.0, 10.0, 20.0, 40.0],
    "scale_pos_weight": [1.0, 2.0, 3.0, 4.0],
}


# =============================================================================
# BASIC HELPERS
# =============================================================================

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.astype(str).str.strip().str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
    )
    return df


def missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower() in {"", "nan", "none", "null"}


def parse_jsonish(value: Any, default: Any) -> Any:
    if missing(value):
        return default
    if isinstance(value, (list, dict)):
        return value
    text = str(value).strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return default


def parse_list(value: Any) -> list[str]:
    parsed = parse_jsonish(value, [])
    if not isinstance(parsed, list):
        return []
    return [re.sub(r"\s+", " ", str(x).strip()) for x in parsed if not missing(x)]


def parse_dict(value: Any) -> dict[str, Any]:
    parsed = parse_jsonish(value, {})
    return parsed if isinstance(parsed, dict) else {}


def numeric_with_boole(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    mapped = series.astype("string").str.strip().str.lower().map(
        {"true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0}
    )
    return numeric.fillna(mapped)


def domain_from_url(value: Any) -> str:
    if missing(value):
        return ""
    try:
        domain = urlparse(str(value)).netloc.lower()
    except ValueError:
        return ""
    if domain.startswith("www."):
        domain = domain[4:]
    return domain.split(":")[0]


def social_domain(domain: str) -> int:
    return int(bool(domain) and any(domain == d or domain.endswith("." + d) for d in SOCIAL_DOMAINS))


def contains(items: list[str], expected: str) -> int:
    return int(expected.lower() in {x.lower() for x in items})


def contains_fragment(items: list[str], fragment: str) -> int:
    return int(any(fragment.lower() in x.lower() for x in items))


def feature_group(feature: str) -> str:
    for group, members in FEATURE_GROUPS.items():
        if feature in members:
            return group
    return "unassigned"


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if pd.isna(value):
        return None
    return value


# =============================================================================
# DATA AND FEATURES
# =============================================================================

def load_and_clean(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")

    df = normalize_columns(pd.read_csv(path, low_memory=False))
    required = {
        QUERY, ENGINE, POSITION, "seo_score", "url", "title_text",
        "description_text", "tools_ads", "tools_analytics", "tools_seo",
        "micros", "keyword_optimization_reasons", "social_tags", "https",
        "robots_txt", "sitemap", "viewport", "wordpress", "h1", "canonical",
        *LOG_SOURCES, "content_length_score", "link_quality_score",
        "navigation_score",
    }
    absent = sorted(required - set(df.columns))
    if absent:
        raise KeyError("Missing required columns: " + ", ".join(absent))

    rows_raw = len(df)
    df[QUERY] = df[QUERY].astype("string").str.strip()
    df[ENGINE] = df[ENGINE].astype("string").str.strip()
    df[POSITION] = pd.to_numeric(df[POSITION], errors="coerce")

    status = df["seo_score"].astype("string").str.strip().str.lower()
    check_cols = [
        "content_length_score", "link_quality_score", "navigation_score",
        *LOG_SOURCES,
    ]
    all_measurements_missing = df[check_cols].apply(pd.to_numeric, errors="coerce").isna().all(axis=1)
    unusable = status.isin({"excluded", "error"}) | all_measurements_missing

    summary = {
        "rows_raw": rows_raw,
        "rows_status_excluded": int(status.eq("excluded").sum()),
        "rows_status_error": int(status.eq("error").sum()),
        "rows_removed_unusable": int(unusable.sum()),
    }
    df = df.loc[~unusable].copy()
    df = df.dropna(subset=[QUERY, ENGINE, POSITION])
    df = df[df[QUERY].ne("") & df[ENGINE].ne("") & df[POSITION].between(1, 20)].copy()

    for col in ["https", "robots_txt", "sitemap", "viewport", "wordpress"]:
        df[col] = numeric_with_boole(df[col])
    for col in [
        "h1", "canonical", *LOG_SOURCES,
        "content_length_score", "link_quality_score", "navigation_score",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[df["loading_time"] < 0, "loading_time"] = np.nan
    df.loc[~df["robots_txt"].isin([0, 1]), "robots_txt"] = np.nan
    for col in ["h1", "canonical", "external_link_count", "internal_link_count", "nofollow", "url_length"]:
        df.loc[df[col] < 0, col] = np.nan

    df[TARGET] = (df[POSITION] <= 5).astype(int)
    df = df.reset_index(drop=True)
    summary.update(
        rows_usable=len(df),
        queries_usable=int(df[QUERY].nunique()),
        top5_prevalence=float(df[TARGET].mean()),
    )
    return df, summary


def grouped_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    training_idx, test_idx = next(splitter.split(df, y=df[TARGET], groups=df[QUERY]))
    training, test = df.iloc[training_idx].copy(), df.iloc[test_idx].copy()
    if set(training[QUERY]) & set(test[QUERY]):
        raise RuntimeError("Query leakage detected.")
    return training, test


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["h1_present"] = np.where(df["h1"].notna(), (df["h1"] > 0).astype(float), np.nan)
    df["canonical_present"] = np.where(df["canonical"].notna(), (df["canonical"] > 0).astype(float), np.nan)

    for col in LOG_SOURCES:
        df[f"log_{col}"] = np.log1p(df[col])

    df["analytics_tool_count"] = df["tools_analytics"].map(lambda x: len(set(parse_list(x))))
    df["ads_tool_count"] = df["tools_ads"].map(lambda x: len(set(parse_list(x))))
    df["seo_tool_count"] = df["tools_seo"].map(lambda x: len(set(parse_list(x))))

    micros = df["micros"].map(parse_list)
    df["micros_count"] = micros.map(lambda x: len(set(x)))
    df["has_json_ld"] = micros.map(lambda x: contains_fragment(x, "json-ld"))
    df["has_schema_org"] = micros.map(lambda x: contains_fragment(x, "schema.org"))
    df["has_rel_license"] = micros.map(lambda x: contains(x, "rel-license"))

    url_rows = []
    for value in df["url"]:
        if missing(value):
            url_rows.append({
                "url_path_depth": np.nan, "url_parameter_count": np.nan,
                "url_digit_count": np.nan, "url_slug_length": np.nan,
                "url_is_homepage": np.nan, "is_social_platform": np.nan,
            })
            continue
        text = str(value)
        try:
            parsed = urlparse(text)
        except ValueError:
            parsed = urlparse("")
        parts = [part for part in parsed.path.split("/") if part]
        domain = domain_from_url(text)
        url_rows.append({
            "url_path_depth": float(len(parts)),
            "url_parameter_count": float(len(parse_qsl(parsed.query, keep_blank_values=True))),
            "url_digit_count": float(sum(ch.isdigit() for ch in text)),
            "url_slug_length": float(len(parts[-1]) if parts else 0),
            "url_is_homepage": float(len(parts) == 0),
            "is_social_platform": float(social_domain(domain)),
        })
    df = pd.concat([df, pd.DataFrame(url_rows, index=df.index)], axis=1)

    df["page_title_length"] = df["title_text"].fillna("").astype(str).str.len().astype(float)
    df["meta_description_length"] = df["description_text"].fillna("").astype(str).str.len().astype(float)

    reasons = df["keyword_optimization_reasons"].map(parse_list)
    df["keyword_in_url"] = reasons.map(lambda x: contains(x, "Keyword in URL"))
    df["keyword_in_title"] = reasons.map(lambda x: contains(x, "Keyword in title"))
    df["keyword_in_description"] = reasons.map(lambda x: contains(x, "Keyword in description"))
    df["keyword_in_headers"] = reasons.map(lambda x: contains(x, "Keyword in headers"))

    social = df["social_tags"].map(parse_dict)
    def tags(value: dict[str, Any], key: str) -> list[str]:
        result = value.get(key, []) if isinstance(value, dict) else []
        return result if isinstance(result, list) else []
    df["og_tag_count"] = social.map(lambda x: len({str(v).strip() for v in tags(x, "og_tags") if not missing(v)}))
    df["twitter_tag_count"] = social.map(lambda x: len({str(v).strip() for v in tags(x, "twitter_tags") if not missing(v)}))

    if len(FEATURES) != 37:
        raise AssertionError(f"Expected 37 features, found {len(FEATURES)}.")
    if len(set(FEATURES)) != 37:
        raise AssertionError("Duplicate features detected.")
    forbidden = sorted(set(FEATURES) & PROHIBITED)
    if forbidden:
        raise AssertionError("Prohibited predictors: " + ", ".join(forbidden))
    absent = sorted(set(FEATURES) - set(df.columns))
    if absent:
        raise KeyError("Engineered features missing: " + ", ".join(absent))
    return df


# =============================================================================
# MODELS, CV AND TUNING
# =============================================================================

def preprocessor(scale: bool, drop_first: bool) -> ColumnTransformer:
    numeric = [feature for feature in FEATURES if feature != ENGINE]
    numeric_steps: list[tuple[str, BaseEstimator]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric),
            (
                "searchengine",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("one_hot", OneHotEncoder(handle_unknown="ignore", drop="first" if drop_first else None)),
                ]),
                [ENGINE],
            ),
        ],
        remainder="drop",
    )


def model_pipeline(model: str, params: dict[str, Any] | None = None) -> Pipeline:
    params = {} if params is None else dict(params)
    if model == "dummy":
        estimator: BaseEstimator = DummyClassifier(strategy="prior")
        scale, drop_first = False, False
    elif model == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=3_000, class_weight="balanced", solver="liblinear",
            random_state=RANDOM_STATE,
        )
        scale, drop_first = True, True
    elif model == "random_forest":
        config = {**RF_REFERENCE, **params}
        estimator = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **config)
        scale, drop_first = False, False
    elif model == "xgboost":
        if XGBClassifier is None:
            raise ImportError("Install xgboost first: pip install xgboost")
        config = {**XGB_REFERENCE, **params}
        estimator = XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            random_state=RANDOM_STATE, n_jobs=-1, **config,
        )
        scale, drop_first = False, False
    else:
        raise ValueError(f"Unknown model: {model}")
    return Pipeline([("preprocess", preprocessor(scale, drop_first)), ("model", estimator)])


def metrics(y_true: pd.Series | np.ndarray, probability: np.ndarray) -> dict[str, float]:
    prediction = (probability >= THRESHOLD).astype(int)
    return {
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
    }


def cv_evaluate(
    model: str,
    params: dict[str, Any],
    training: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    candidate_id: str,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    rows = []
    for fold_no, (train_idx, valid_idx) in enumerate(folds, start=1):
        train, valid = training.iloc[train_idx], training.iloc[valid_idx]
        pipe = model_pipeline(model, params)
        pipe.fit(train[FEATURES], train[TARGET])
        probability = pipe.predict_proba(valid[FEATURES])[:, 1]
        row = {
            "model": model, "candidate_id": candidate_id, "fold": fold_no,
            "rows_train": len(train), "rows_valid": len(valid),
            "queries_train": int(train[QUERY].nunique()),
            "queries_valid": int(valid[QUERY].nunique()),
            **metrics(valid[TARGET], probability),
        }
        rows.append(row)
        if verbose:
            print(f"  fold {fold_no}/{N_FOLDS} | PR-AUC={row['pr_auc']:.4f} | ROC-AUC={row['roc_auc']:.4f}")
    return rows


def summarize(model: str, candidate_id: str, params: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    result: dict[str, Any] = {
        "model": model,
        "candidate_id": candidate_id,
        "parameters": json.dumps(json_safe(params), sort_keys=True),
    }
    for metric in ["precision", "recall", "f1", "balanced_accuracy", "roc_auc", "pr_auc"]:
        result[f"{metric}_mean"] = float(frame[metric].mean())
        result[f"{metric}_std"] = float(frame[metric].std(ddof=1))
    return result


def candidates(space: dict[str, list[Any]], n_random: int, reference: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    sampled = [dict(x) for x in ParameterSampler(space, n_iter=n_random, random_state=seed)]
    unique, seen = [], set()
    for candidate in [dict(reference), *sampled]:
        key = json.dumps(json_safe(candidate), sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def tune(
    model: str,
    candidate_list: list[dict[str, Any]],
    training: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    summaries, fold_rows = [], []
    best = -np.inf
    print(f"\nTARGETED TUNING: {model}\n" + "=" * 80)
    for i, params in enumerate(candidate_list, start=1):
        candidate_id = f"{model}_{i:02d}"
        rows = cv_evaluate(model, params, training, folds, candidate_id)
        summary = summarize(model, candidate_id, params, rows)
        summaries.append(summary)
        fold_rows.extend(rows)
        best = max(best, summary["pr_auc_mean"])
        print(
            f"[{i:>2}/{len(candidate_list)}] PR-AUC={summary['pr_auc_mean']:.4f} "
            f"± {summary['pr_auc_std']:.4f} | best={best:.4f}"
        )
    summary_df = pd.DataFrame(summaries).sort_values(["pr_auc_mean", "roc_auc_mean"], ascending=False)
    fold_df = pd.DataFrame(fold_rows)
    best_row = summary_df.iloc[0]
    best_params = json.loads(best_row["parameters"])
    print(f"\nBest {model}: {best_row['pr_auc_mean']:.4f} ± {best_row['pr_auc_std']:.4f}")
    for key, value in best_params.items():
        print(f"- {key}: {value}")
    return summary_df, fold_df, best_params


# =============================================================================
# IMPORTANCE AND OUTPUTS
# =============================================================================

def cv_permutation_importance(
    model: str,
    params: dict[str, Any],
    training: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    arrays, detail = [], []
    print("\nCROSS-VALIDATED PERMUTATION IMPORTANCE\n" + "=" * 80)
    for fold_no, (train_idx, valid_idx) in enumerate(folds, start=1):
        train, valid = training.iloc[train_idx], training.iloc[valid_idx]
        pipe = model_pipeline(model, params)
        pipe.fit(train[FEATURES], train[TARGET])
        result = permutation_importance(
            pipe, valid[FEATURES], valid[TARGET], scoring="average_precision",
            n_repeats=PERMUTATION_REPEATS, random_state=RANDOM_STATE + fold_no, n_jobs=1,
        )
        arrays.append(result.importances)
        for feature_no, feature in enumerate(FEATURES):
            for repeat_no, value in enumerate(result.importances[feature_no], start=1):
                detail.append({
                    "fold": fold_no, "repeat": repeat_no, "feature": feature,
                    "group": feature_group(feature), "importance": float(value),
                })
        print(f"- fold {fold_no}/{N_FOLDS} completed")

    combined = np.concatenate(arrays, axis=1)
    importance = pd.DataFrame({
        "feature": FEATURES,
        "group": [feature_group(x) for x in FEATURES],
        "importance_mean": combined.mean(axis=1),
        "importance_std": combined.std(axis=1, ddof=1),
        "importance_min": combined.min(axis=1),
        "importance_max": combined.max(axis=1),
    }).sort_values("importance_mean", ascending=False)
    importance["rank"] = np.arange(1, len(importance) + 1)
    group_importance = (
        importance.groupby("group", as_index=False)
        .agg(
            n_features=("feature", "size"),
            importance_sum=("importance_mean", "sum"),
            importance_mean=("importance_mean", "mean"),
        )
        .sort_values("importance_sum", ascending=False)
    )
    return importance, group_importance, pd.DataFrame(detail)


def by_engine(test: pd.DataFrame, probability: np.ndarray) -> pd.DataFrame:
    frame = test[[ENGINE, TARGET]].copy()
    frame["probability"] = probability
    rows = []
    for engine, group in frame.groupby(ENGINE, dropna=False):
        rows.append({
            ENGINE: str(engine), "rows": len(group),
            "top5_prevalence": float(group[TARGET].mean()),
            **metrics(group[TARGET], group["probability"].to_numpy()),
        })
    return pd.DataFrame(rows).sort_values(ENGINE)


def save_feature_files() -> None:
    pd.DataFrame([
        {
            "feature": feature,
            "group": feature_group(feature),
            "representation": "categorical" if feature == ENGINE else "log1p" if feature.startswith("log_") else "absolute",
        }
        for feature in FEATURES
    ]).to_csv(OUTPUT_DIR / "final_feature_list.csv", index=False)
    (OUTPUT_DIR / "feature_groups.json").write_text(json.dumps(FEATURE_GROUPS, indent=2), encoding="utf-8")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    if XGBClassifier is None:
        raise ImportError("xgboost is required: pip install xgboost")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data, cleaning = load_and_clean(DATA_PATH)
    training_raw, test_raw = grouped_split(data)
    training, test = engineer(training_raw), engineer(test_raw)

    split = {
        **cleaning,
        "rows_training": len(training),
        "rows_test": len(test),
        "queries_training": int(training[QUERY].nunique()),
        "queries_test": int(test[QUERY].nunique()),
        "query_overlap_count": len(set(training[QUERY]) & set(test[QUERY])),
        "top5_prevalence_training": float(training[TARGET].mean()),
        "top5_prevalence_test": float(test[TARGET].mean()),
        "conceptual_feature_count": len(FEATURES),
    }
    print("\nDATA AND SPLIT\n" + "=" * 80)
    for key, value in split.items():
        print(f"- {key}: {value:.4f}" if isinstance(value, float) else f"- {key}: {value:,}" if isinstance(value, int) else f"- {key}: {value}")

    checks = {
        "rows_usable": EXPECTED["usable_rows"],
        "queries_usable": EXPECTED["usable_queries"],
        "rows_training": EXPECTED["training_rows"],
        "rows_test": EXPECTED["test_rows"],
        "queries_training": EXPECTED["training_queries"],
        "queries_test": EXPECTED["test_queries"],
    }
    for key, expected in checks.items():
        if split[key] != expected:
            print(f"WARNING: expected {key}={expected:,}, observed {split[key]:,}")
    if split["query_overlap_count"] != 0:
        raise RuntimeError("Query overlap must be zero.")

    save_feature_files()
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(cv.split(training, y=training[TARGET], groups=training[QUERY]))

    baseline_summaries, baseline_folds = [], []
    print("\nBASELINE MODELS\n" + "=" * 80)
    for model in ["dummy", "logistic_regression"]:
        print(f"\nMODEL: {model}")
        rows = cv_evaluate(model, {}, training, folds, f"{model}_fixed", verbose=True)
        baseline_folds.extend(rows)
        baseline_summaries.append(summarize(model, f"{model}_fixed", {}, rows))

    rf_results, rf_folds, rf_params = tune(
        "random_forest",
        candidates(RF_SPACE, RF_RANDOM_CANDIDATES, RF_REFERENCE, RANDOM_STATE),
        training, folds,
    )
    xgb_results, xgb_folds, xgb_params = tune(
        "xgboost",
        candidates(XGB_SPACE, XGB_RANDOM_CANDIDATES, XGB_REFERENCE, RANDOM_STATE + 1),
        training, folds,
    )

    pd.DataFrame(baseline_summaries).to_csv(OUTPUT_DIR / "baseline_cv_results.csv", index=False)
    pd.DataFrame(baseline_folds).to_csv(OUTPUT_DIR / "baseline_cv_folds.csv", index=False)
    rf_results.to_csv(OUTPUT_DIR / "rf_tuning_results.csv", index=False)
    rf_folds.to_csv(OUTPUT_DIR / "rf_tuning_folds.csv", index=False)
    xgb_results.to_csv(OUTPUT_DIR / "xgb_tuning_results.csv", index=False)
    xgb_folds.to_csv(OUTPUT_DIR / "xgb_tuning_folds.csv", index=False)

    comparison = pd.DataFrame([
        *baseline_summaries,
        rf_results.iloc[0].to_dict(),
        xgb_results.iloc[0].to_dict(),
    ]).sort_values(["pr_auc_mean", "roc_auc_mean"], ascending=False)
    comparison.to_csv(OUTPUT_DIR / "final_model_comparison.csv", index=False)

    print("\nFINAL TRAINING COMPARISON\n" + "=" * 80)
    cols = [
        "model", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "f1_mean",
        "balanced_accuracy_mean", "precision_mean", "recall_mean",
    ]
    print(comparison[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    tree_rows = comparison[comparison["model"].isin(["random_forest", "xgboost"])]
    selected = tree_rows.sort_values(["pr_auc_mean", "roc_auc_mean"], ascending=False).iloc[0]
    selected_model = str(selected["model"])
    selected_params = rf_params if selected_model == "random_forest" else xgb_params

    print("\nFINAL TREE MODEL\n" + "=" * 80)
    print(f"- selected model: {selected_model}")
    print(f"- training PR-AUC: {selected['pr_auc_mean']:.4f} ± {selected['pr_auc_std']:.4f}")
    for key, value in selected_params.items():
        print(f"- {key}: {value}")

    (OUTPUT_DIR / "best_parameters.json").write_text(
        json.dumps({
            "random_forest": json_safe(rf_params),
            "xgboost": json_safe(xgb_params),
            "selected_model": selected_model,
            "selected_parameters": json_safe(selected_params),
        }, indent=2),
        encoding="utf-8",
    )

    importance, group_importance, importance_detail = cv_permutation_importance(
        selected_model, selected_params, training, folds
    )
    importance.to_csv(OUTPUT_DIR / "training_permutation_importance.csv", index=False)
    group_importance.to_csv(OUTPUT_DIR / "training_group_importance.csv", index=False)
    importance_detail.to_csv(OUTPUT_DIR / "training_permutation_importance_detail.csv", index=False)

    print("\nTOP 15 TRAINING PERMUTATION IMPORTANCES\n" + "=" * 80)
    print(
        importance[["rank", "feature", "group", "importance_mean", "importance_std"]]
        .head(15).to_string(index=False, float_format=lambda x: f"{x:.5f}")
    )

    final_model = model_pipeline(selected_model, selected_params)
    final_model.fit(training[FEATURES], training[TARGET])
    test_probability = final_model.predict_proba(test[FEATURES])[:, 1]
    test_prediction = (test_probability >= THRESHOLD).astype(int)
    test_metrics = {**metrics(test[TARGET], test_probability), "naive_pr_auc": float(test[TARGET].mean())}

    confusion = pd.DataFrame(
        confusion_matrix(test[TARGET], test_prediction),
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    )
    confusion.to_csv(OUTPUT_DIR / "test_confusion_matrix.csv")

    print("\nTEST DATA RESULTS\n" + "=" * 80)
    for key, value in test_metrics.items():
        print(f"- {key}: {value:.4f}")
    print("\nConfusion matrix")
    print(confusion.to_string())

    engine_results = by_engine(test, test_probability)
    engine_results.to_csv(OUTPUT_DIR / "test_metrics_by_searchengine.csv", index=False)
    print("\nTEST RESULTS BY SEARCH ENGINE\n" + "=" * 80)
    print(engine_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    output_cols = [c for c in ["result", QUERY, ENGINE, "url", POSITION, TARGET] if c in test.columns]
    predictions = test[output_cols].copy()
    predictions["predicted_probability"] = test_probability
    predictions["predicted_class"] = test_prediction
    predictions.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    transformed_names = final_model.named_steps["preprocess"].get_feature_names_out()
    pd.DataFrame({"transformed_feature": transformed_names}).to_csv(
        OUTPUT_DIR / "transformed_feature_names.csv", index=False
    )
    joblib.dump(final_model, OUTPUT_DIR / "final_model.joblib")

    summary = {
        "split": split,
        "conceptual_feature_count": len(FEATURES),
        "transformed_feature_count": len(transformed_names),
        "features": FEATURES,
        "feature_groups": FEATURE_GROUPS,
        "removed_before_tuning": ["heading_structure_score", "image_optimization_score"],
        "models_compared": comparison["model"].tolist(),
        "selected_model": selected_model,
        "selected_parameters": selected_params,
        "selected_model_cv_metrics": selected.to_dict(),
        "test_metrics": test_metrics,
        "classification_threshold": THRESHOLD,
        "test_set_evaluated": True,
    }
    (OUTPUT_DIR / "final_summary.json").write_text(
        json.dumps(json_safe(summary), indent=2), encoding="utf-8"
    )

    print("\nFILES SAVED\n" + "=" * 80)
    print(f"Output folder: {OUTPUT_DIR.resolve()}")
    for name in [
        "final_feature_list.csv", "feature_groups.json", "baseline_cv_results.csv",
        "baseline_cv_folds.csv", "rf_tuning_results.csv", "rf_tuning_folds.csv",
        "xgb_tuning_results.csv", "xgb_tuning_folds.csv",
        "final_model_comparison.csv", "best_parameters.json",
        "training_permutation_importance.csv", "training_group_importance.csv",
        "training_permutation_importance_detail.csv", "test_confusion_matrix.csv",
        "test_metrics_by_searchengine.csv", "test_predictions.csv",
        "transformed_feature_names.csv", "final_model.joblib", "final_summary.json",
    ]:
        print(f"- {name}")

    print("\nFINAL NOTE\n" + "=" * 80)
    print("Tuning and final model selection used grouped training CV only.")


if __name__ == "__main__":
    main()
