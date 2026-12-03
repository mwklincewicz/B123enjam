"""Export thesis tables and figures from locked results, without fitting models.

Run with the project's existing Python environment: python thesis_outputs.py
Only outputs/thesis/ is written; repeated runs refresh these presentation exports.
Raw data are used only for descriptive EDA whose final features were not saved.
No split, tuning, prediction, imputation fitting, or importance computation runs.
LaTeX requires booktabs, longtable, array and graphicx. See audit.txt and captions.tex.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "outputs" / "thesis"
ENGINES = ["Google_DE", "Bing_DE", "DuckDuckGo_DE"]
MODELS = ["dummy", "logistic_regression", "random_forest", "xgboost"]
METRICS = {
    "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "f1": "F1",
    "balanced_accuracy": "Balanced accuracy", "precision": "Precision", "recall": "Recall",
}
GROUP_LABELS = {
    "technical_binary": "Technical indicators", "links_performance": "Links and performance",
    "retained_scores": "Retained SEO scores", "technology_tools": "Technology tools",
    "structured_data": "Structured data", "url_structure": "URL structure",
    "title_description": "Title and description", "keywords": "Keyword locations",
    "social_metadata": "Social metadata", "searchengine_context": "Search-engine context",
}
MODEL_LABELS = {
    "dummy": "Dummy", "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest", "xgboost": "XGBoost",
}
# Definitions checked against main.py:clean_data, engineer_features, build_preprocessor.
# Membership, order, group and representation always come from final_feature_list.csv.
FEATURE_INFO = {
    "https": ("HTTPS", "Binary", "As supplied", "HTTPS indicator supplied by the SEO analysis."),
    "robots_txt": ("robots.txt", "Binary", "Invalid values to missing", "Valid robots.txt indicator; values outside 0/1 are missing."),
    "sitemap": ("Sitemap", "Binary", "As supplied", "Sitemap indicator supplied by the SEO analysis."),
    "viewport": ("Viewport", "Binary", "As supplied", "Viewport metadata indicator."),
    "wordpress": ("WordPress", "Binary", "As supplied", "WordPress detection indicator."),
    "h1_present": ("H1 present", "Binary", "1 if h1 > 0", "Presence of an H1 heading; missing source remains missing."),
    "canonical_present": ("Canonical present", "Binary", "1 if canonical > 0", "Presence of a canonical element; missing source remains missing."),
    "log_external_link_count": ("External links (log)", "Continuous", "ln(1 + count)", "External link count; negative source values are missing."),
    "log_internal_link_count": ("Internal links (log)", "Continuous", "ln(1 + count)", "Internal link count; negative source values are missing."),
    "log_nofollow": ("Nofollow links (log)", "Continuous", "ln(1 + count)", "Nofollow count; negative source values are missing."),
    "log_loading_time": ("Loading time (log)", "Continuous", "ln(1 + time)", "Recorded loading time; negative values are missing. Units are undocumented."),
    "log_url_length": ("URL length (log)", "Continuous", "ln(1 + length)", "Recorded URL length; negative source values are missing."),
    "content_length_score": ("Content-length score", "Numeric score", "As supplied", "Dataset-provided content-length score; scoring formula is not recorded here."),
    "link_quality_score": ("Link-quality score", "Numeric score", "As supplied", "Dataset-provided link-quality score; scoring formula is not recorded here."),
    "navigation_score": ("Navigation score", "Numeric score", "As supplied", "Dataset-provided navigation score; scoring formula is not recorded here."),
    "analytics_tool_count": ("Analytics tools", "Count", "Count unique parsed items", "Number of distinct tools in tools_analytics; absent/invalid lists become empty."),
    "ads_tool_count": ("Advertising tools", "Count", "Count unique parsed items", "Number of distinct tools in tools_ads; absent/invalid lists become empty."),
    "seo_tool_count": ("SEO tools", "Count", "Count unique parsed items", "Number of distinct tools in tools_seo; absent/invalid lists become empty."),
    "micros_count": ("Structured-data items", "Count", "Count unique parsed items", "Number of distinct annotations in micros; absent/invalid lists become empty."),
    "has_json_ld": ("JSON-LD present", "Binary", "Case-insensitive substring", "Any parsed micros item contains json-ld."),
    "has_schema_org": ("Schema.org present", "Binary", "Case-insensitive substring", "Any parsed micros item contains schema.org."),
    "has_rel_license": ("License relation present", "Binary", "Case-insensitive exact match", "Parsed micros contains rel-license."),
    "url_path_depth": ("URL path depth", "Count", "Parse URL path", "Number of nonempty slash-separated path segments."),
    "url_parameter_count": ("URL parameters", "Count", "Parse query pairs", "Number of URL query pairs, retaining blank values and repeated keys."),
    "url_digit_count": ("URL digits", "Count", "Count digit characters", "Number of digit characters across the full URL string."),
    "url_slug_length": ("URL slug length", "Count", "Length of final path segment", "Character count of the last nonempty path segment; zero for an empty path."),
    "url_is_homepage": ("Homepage URL", "Binary", "1 if path has no segments", "URL has no nonempty path segments, irrespective of query parameters."),
    "is_social_platform": ("Social-platform domain", "Binary", "Match fixed domain list", "Domain or subdomain matches Instagram, Facebook, TikTok, YouTube/youtu.be, Twitter/X, LinkedIn, Pinterest or Reddit."),
    "page_title_length": ("Page-title length", "Count", "Character count; missing to empty", "Length of title_text; a missing value yields zero."),
    "meta_description_length": ("Meta-description length", "Count", "Character count; missing to empty", "Length of description_text; a missing value yields zero."),
    "keyword_in_url": ("Keyword in URL", "Binary", "Parsed exact label match", "Keyword in URL label in keyword_optimization_reasons, ignoring case."),
    "keyword_in_title": ("Keyword in title", "Binary", "Parsed exact label match", "Keyword in title label in keyword_optimization_reasons, ignoring case."),
    "keyword_in_description": ("Keyword in description", "Binary", "Parsed exact label match", "Keyword in description label in keyword_optimization_reasons, ignoring case."),
    "keyword_in_headers": ("Keyword in headers", "Binary", "Parsed exact label match", "Keyword in headers label in keyword_optimization_reasons, ignoring case."),
    "og_tag_count": ("Open Graph tags", "Count", "Count unique stripped strings", "Distinct nonmissing items in social_tags.og_tags; absent/invalid lists become empty."),
    "twitter_tag_count": ("Twitter tags", "Count", "Count unique stripped strings", "Distinct nonmissing items in social_tags.twitter_tags; absent/invalid lists become empty."),
    "searchengine": ("Search engine", "Categorical", "One-hot encoding", "Google_DE, Bing_DE or DuckDuckGo_DE; three indicators in the final Random Forest."),
}
CATEGORY_LABELS = {
    "category_content_quality": "Content quality", "category_meta_elements": "Meta elements",
    "category_technical_seo": "Technical SEO", "category_user_experience": "User experience",
}
BLUE, GRAY = "#346582", "#b4b9bf"


def label(feature: str) -> str:
    return FEATURE_INFO[feature][0]


def latex_escape(value: Any) -> str:
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                    "±": r"$\pm$", "–": "--", ">": r"$>$"}
    return "".join(replacements.get(c, c) for c in str(value))


class Exporter:
    """Keep provenance, exact plotted values and validation alongside the exports."""

    def __init__(self) -> None:
        self.sources: dict[str, str] = {}
        self.products: dict[str, dict[str, Any]] = {}
        self.checks: list[str] = []
        self.notes: list[str] = []
        for folder in ("tables", "figures", "appendices"):
            (DEST / folder).mkdir(parents=True, exist_ok=True)

    def track(self, path: Path) -> Path:
        with path.open("rb") as handle:
            self.sources[str(path.relative_to(ROOT))] = hashlib.file_digest(handle, "sha256").hexdigest()
        return path

    def csv(self, relative: str, **kwargs: Any) -> pd.DataFrame:
        return pd.read_csv(self.track(ROOT / relative), float_precision="round_trip", **kwargs)

    def json(self, relative: str) -> dict:
        return json.loads(self.track(ROOT / relative).read_text(encoding="utf-8"))

    def check(self, condition: Any, message: str) -> None:
        if not bool(condition):
            raise ValueError(f"Source verification failed: {message}")
        self.checks.append(message)

    def close(self, actual: Any, expected: Any, message: str) -> None:
        self.check(np.allclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=True), message)

    def table(self, frame: pd.DataFrame, name: str, caption: str, sources: list[str],
              appendix: bool = False, widths: list[float] | None = None) -> None:
        """Export a readable booktabs table plus its formatted CSV, without vertical rules."""
        folder = "appendices" if appendix else "tables"
        stem = DEST / folder / name
        frame.to_csv(stem.with_suffix(".csv"), index=False)
        if widths:
            column_format = "@{}" + "".join(
                rf">{{\raggedright\arraybackslash}}p{{{width:.2f}\textwidth}}" for width in widths
            ) + "@{}"
        else:
            column_format = "@{}l" + "r" * (len(frame.columns) - 1) + "@{}"
        # Render directly: pandas.to_latex would add an otherwise unnecessary Jinja2 dependency.
        header = " & ".join(latex_escape(c) for c in frame.columns) + r" \\" + "\n"
        body = "".join(" & ".join(latex_escape(v) for v in row) + r" \\" + "\n"
                       for row in frame.itertuples(index=False, name=None))
        if appendix:
            tex = (rf"\begin{{longtable}}{{{column_format}}}" + "\n"
                   + rf"\caption{{{latex_escape(caption)}}}\label{{tab:{name}}} \\" + "\n"
                   + "\\toprule\n" + header + "\\midrule\n\\endfirsthead\n"
                   + "\\toprule\n" + header + "\\midrule\n\\endhead\n"
                   + "\\midrule\n" + rf"\multicolumn{{{len(frame.columns)}}}{{r}}{{Continued on next page}} \\" + "\n"
                   + "\\endfoot\n\\bottomrule\n\\endlastfoot\n" + body + "\\end{longtable}\n")
        else:
            tex = (rf"\begin{{tabular}}{{{column_format}}}" + "\n\\toprule\n" + header
                   + "\\midrule\n" + body + "\\bottomrule\n\\end{tabular}\n")
        tex = tex.replace("±", r"$\pm$")
        if appendix:
            tex = "{\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n" + tex + "}\n"
        else:
            tex = ("\\begin{table}[tbp]\n\\centering\n\\small\n"
                   + rf"\caption{{{latex_escape(caption)}}}\label{{tab:{name}}}" + "\n"
                   + "\\resizebox{\\textwidth}{!}{%\n" + tex
                   + "}\n\\end{table}\n")
        stem.with_suffix(".tex").write_text(tex, encoding="utf-8")
        reread = pd.read_csv(stem.with_suffix(".csv"), dtype=str, keep_default_na=False)
        self.check(reread.equals(frame.astype(str)), f"{name}: formatted CSV round-trip")
        self.check("\\toprule" in tex and "\\bottomrule" in tex and "|" not in column_format,
                   f"{name}: booktabs without vertical rules")
        self.products[f"{folder}/{name}"] = {"caption": caption, "sources": sources, "kind": "table"}

    def figure(self, fig: Any, name: str, data: pd.DataFrame, caption: str,
               sources: list[str]) -> None:
        stem = DEST / "figures" / name
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
        data.to_csv(stem.with_suffix(".csv"), index=False)
        pd.testing.assert_frame_equal(pd.read_csv(stem.with_suffix(".csv"), float_precision="round_trip"),
                                      data.reset_index(drop=True), check_dtype=False, check_names=False,
                                      check_exact=True)
        self.checks.append(f"{name}: exact plotted data CSV round-trip")
        plt.close(fig)
        self.products[f"figures/{name}"] = {"caption": caption, "sources": sources, "kind": "figure"}


def load_sources(out: Exporter) -> dict[str, Any]:
    """Read frozen result files explicitly; never run the analysis scripts."""
    sources = {
        "summary": out.json("outputs/final_model/final_summary.json"),
        "parameters": out.json("outputs/final_model/locked_parameters.json"),
        "groups": out.json("outputs/final_model/feature_groups.json"),
        "features": out.csv("outputs/final_model/final_feature_list.csv"),
        "transformed": out.csv("outputs/final_model/transformed_feature_names.csv"),
        "comparison": out.csv("outputs/final_model/model_comparison_cv.csv"),
        "comparison_folds": out.csv("outputs/final_model/model_comparison_cv_folds.csv"),
        "cm": out.csv("outputs/final_model/test_confusion_matrix.csv", index_col=0),
        "test_engines": out.csv("outputs/final_model/test_metrics_by_searchengine.csv"),
        "predictions": out.csv("outputs/final_model/test_predictions.csv"),
        "eda_inventory": out.csv("eda/tables/dataset_overview.csv"),
    }
    for key in ("rq1_category_performance", "rq1_category_importance", "rq2_predictive_performance",
                "rq3_model_comparison", "rq4_feature_importance", "rq4_feature_group_importance",
                "rq4_searchengine_prevalence", "rq5_performance_by_engine", "rq5_feature_importance_by_engine"):
        sources[key] = out.csv(f"outputs/research_questions/{key}.csv")
    for model, short in (("random_forest", "rf"), ("xgboost", "xgb")):
        sources[f"{model}_tuning"] = out.csv(f"outputs/final_model/tuning/{short}_tuning_results.csv")
    return sources


def verify_sources(out: Exporter, s: dict[str, Any]) -> pd.DataFrame:
    """Cross-check redundant frozen outputs, fold summaries and test predictions."""
    summary, features = s["summary"], s["features"]
    split = summary["split"]
    names = features.feature.tolist()
    out.check(len(names) == len(set(names)) == summary["conceptual_feature_count"] == 37,
              "Exactly 37 distinct conceptual predictors")
    out.check(names == summary["features"] and set(names) == set(FEATURE_INFO),
              "Authoritative feature list matches summary and documented definitions")
    out.check(not any("percentile" in f.lower() or "serp" in f.lower() for f in names),
              "No SERP-percentile predictors in the final list")
    out.check(s["groups"] == summary["feature_groups"] and len(s["groups"]) == 10,
              "Ten groups agree across locked JSON sources")
    out.check({f: g for g, fs in s["groups"].items() for f in fs} == dict(zip(names, features.group)),
              "All predictor groups match the authoritative CSV")
    expected = [f"numeric__{f}" for f in names if f != "searchengine"] + [
        f"searchengine__searchengine_{e}" for e in sorted(ENGINES)]
    out.check(s["transformed"].transformed_feature.tolist() == expected
              and len(expected) == summary["transformed_feature_count"] == 39,
              "36 numeric predictors plus three engine indicators = 39 transformed inputs")
    out.check(split["rows_raw"] - split["rows_removed_unusable"] == split["rows_usable"]
              == split["rows_training"] + split["rows_test"], "Locked observation counts reconcile")
    out.check(split["queries_training"] + split["queries_test"] == split["queries_usable"]
              and split["query_overlap_count"] == 0, "Locked query counts and zero overlap reconcile")
    pd.testing.assert_frame_equal(s["comparison"], s["rq3_model_comparison"], check_exact=False,
                                  rtol=1e-10, atol=1e-12)
    out.checks.append("RQ3 duplicate agrees with final model comparison")
    for model, row in s["comparison"].set_index("model").iterrows():
        folds = s["comparison_folds"].query("model == @model")
        out.check(len(folds) == folds.fold.nunique() == 5, f"{model}: five distinct stored CV folds")
        for metric in METRICS:
            out.close([row[f"{metric}_mean"], row[f"{metric}_std"]],
                      [folds[metric].mean(), folds[metric].std(ddof=1)], f"{model}/{metric}: stored CV mean and SD")
    rf = s["comparison"].set_index("model").loc["random_forest"]
    rq2 = s["rq2_predictive_performance"].set_index("evaluation")
    for metric in METRICS:
        out.close(rf[f"{metric}_mean"], summary["locked_model_cv_metrics"][f"{metric}_mean"],
                  f"RF/{metric}: summary CV mean")
        out.close(rf[f"{metric}_std"], summary["locked_model_cv_metrics"][f"{metric}_std"],
                  f"RF/{metric}: summary CV SD")
        out.close(rq2.loc["training_grouped_cv", metric], rf[f"{metric}_mean"], f"RQ2/{metric}: CV")
        out.close(rq2.loc["test_data", metric], summary["test_metrics"][metric], f"RQ2/{metric}: test data")
    out.close(rq2.loc["training_grouped_cv", "pr_auc_std"], rf.pr_auc_std, "RQ2: stored PR-AUC SD")
    for model in ("random_forest", "xgboost"):
        out.check(s["parameters"][model] == summary[f"{model}_parameters"], f"{model}: locked parameters agree")
        candidates = s[f"{model}_tuning"]
        matched = candidates[candidates.parameters.map(json.loads).map(lambda p: p == s["parameters"][model])]
        out.check(len(matched) == 1, f"{model}: selected parameters occur once in tuning records")
        for metric in METRICS:
            for stat in ("mean", "std"):
                column = f"{metric}_{stat}"
                out.close(matched.iloc[0][column], s["comparison"].set_index("model").loc[model, column],
                          f"{model}/{column}: selected tuning record agrees")
    # Reaggregation verifies existing importances; it does not calculate new importances.
    for key, group_cols in (("rq1_category_importance", ["feature", "category"]),
                            ("rq4_feature_importance", ["feature", "group"]),
                            ("rq4_feature_group_importance", ["group"]),
                            ("rq5_feature_importance_by_engine", ["searchengine", "feature", "group"])):
        detail = out.csv(f"outputs/research_questions/{key}_detail.csv")
        aggregate = detail.groupby(group_cols).importance.agg(["mean", "std"])
        stored = s[key].set_index(group_cols).sort_index()
        aggregate = aggregate.reindex(stored.index)
        out.close(stored[["importance_mean", "importance_std"]], aggregate[["mean", "std"]],
                  f"{key}: stored importance means and SDs agree with fold/repeat records")
        out.check(detail.fold.nunique() == 5 and detail.groupby(group_cols).size().nunique() == 1,
                  f"{key}: five folds with equal repeat counts per item")
    out.check(set(s["rq4_feature_importance"].feature) == set(names), "RQ4 importance covers final predictors only")
    out.check(set(s["rq4_feature_group_importance"].group) == set(s["groups"]), "RQ4 importance covers all ten groups")
    out.check(set(s["rq1_category_importance"].feature) == set(CATEGORY_LABELS), "RQ1 covers four broad categories")
    out.check(set(s["rq1_category_performance"].specification) ==
              {"all_four_categories", *(f"only_{f}" for f in CATEGORY_LABELS)}, "RQ1 has four separate and one combined specification")
    for engine in ENGINES:
        engine_features = s["rq5_feature_importance_by_engine"].query("searchengine == @engine").feature
        out.check(len(engine_features) == 36 and set(engine_features) == set(names) - {"searchengine"},
                  f"{engine}: importance contains all 36 varying final predictors")
    engine_folds = out.csv("outputs/research_questions/rq5_performance_by_engine_folds.csv")
    for engine, group in engine_folds.groupby("searchengine"):
        row = s["rq5_performance_by_engine"].set_index("searchengine").loc[engine]
        out.check(len(group) == group.fold.nunique() == 5, f"{engine}: five grouped CV folds")
        for metric in METRICS:
            out.close([row[f"{metric}_mean"], row[f"{metric}_std"]],
                      [group[metric].mean(), group[metric].std(ddof=1)], f"{engine}/{metric}: CV mean and SD")
    training = s["rq4_searchengine_prevalence"].set_index("searchengine")
    test = s["test_engines"].set_index("searchengine")
    for engine in ENGINES:
        folds = engine_folds.query("searchengine == @engine")
        out.close(folds.rows.sum(), training.loc[engine, "rows"], f"{engine}: training counts from stored folds")
        out.close((folds.rows * folds.top5_prevalence).sum() / folds.rows.sum(),
                  training.loc[engine, "top5_prevalence"], f"{engine}: training prevalence")
    engine_rows = []
    for engine in ENGINES:
        n = int(training.loc[engine, "rows"] + test.loc[engine, "rows"])
        positive = training.loc[engine, "rows"] * training.loc[engine, "top5_prevalence"] + test.loc[engine, "rows"] * test.loc[engine, "top5_prevalence"]
        out.close(positive, round(positive), f"{engine}: integer Top-5 count recovered from stored prevalence")
        engine_rows.append({"searchengine": engine, "rows": n, "top5_n": round(positive),
                            "non_top5_n": n - round(positive), "top5_prevalence": round(positive) / n})
    engines = pd.DataFrame(engine_rows)
    out.check(engines.rows.sum() == split["rows_usable"], "Engine counts sum to final cleaned sample")
    out.close(engines.top5_n.sum() / engines.rows.sum(), split["top5_prevalence"], "Engine counts recover final Top-5 prevalence")
    pred = s["predictions"]
    out.check(len(pred) == split["rows_test"] and pred["query"].nunique() == split["queries_test"], "Stored predictions match test sample size")
    out.check(pred.result.is_unique and pred.high_ranking.isin([0, 1]).all()
              and pred.predicted_class.isin([0, 1]).all(), "Prediction IDs unique and labels binary")
    out.check(np.array_equal(pred.predicted_class, (pred.predicted_probability >= summary["classification_threshold"]).astype(int)),
              "Stored test classes match stored probabilities and threshold")
    cm = pd.crosstab(pred.high_ranking, pred.predicted_class).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    out.check(np.array_equal(cm.to_numpy(), s["cm"].to_numpy()), "Stored test confusion matrix matches saved predictions")
    from sklearn.metrics import average_precision_score, roc_auc_score
    for engine in [None, *ENGINES]:
        part = pred if engine is None else pred.loc[pred.searchengine.eq(engine)]
        metrics = summary["test_metrics"] if engine is None else test.loc[engine]
        tn, fp, fn, tp = pd.crosstab(part.high_ranking, part.predicted_class).reindex(index=[0, 1], columns=[0, 1], fill_value=0).to_numpy().ravel()
        actual = {"precision": tp / (tp + fp), "recall": tp / (tp + fn),
                  "f1": 2 * tp / (2 * tp + fp + fn),
                  "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
                  "pr_auc": average_precision_score(part.high_ranking, part.predicted_probability),
                  "roc_auc": roc_auc_score(part.high_ranking, part.predicted_probability)}
        for metric in METRICS:
            out.close(actual[metric], metrics[metric], f"{engine or 'overall'}/{metric}: verify saved test metrics against saved predictions")
        if engine:
            out.close([len(part), part.high_ranking.mean()], [test.loc[engine, "rows"], test.loc[engine, "top5_prevalence"]],
                      f"{engine}: test count and prevalence")
    out.notes.extend([
        "RQ1 performance fold-level results are not saved: its mean/SD values are used as stored; they cannot be independently reaggregated.",
        "No complete tuning-grid definition found. Evaluated candidate records are not treated as a Cartesian search grid.",
        "Raw loading-time units and the detailed formulas for retained supplied SEO scores are undocumented in the inspected files.",
    ])
    return engines


def load_descriptive_data(out: Exporter, s: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reuse only existing pure cleaning/extraction functions; never prepare_data()."""
    from . import model as locked

    out.track(ROOT / "main.py")
    out.track(ROOT / "src" / "eda.py")
    out.track(ROOT / "rq_analysis.py")
    raw = locked.load_raw_data(out.track(ROOT / "data" / "RAT_Search_Results_Trends_SEO_2025.csv"))
    cleaned, cleaning_summary = locked.clean_data(raw)
    for key, value in cleaning_summary.items():
        out.close(value, s["summary"]["split"][key], f"Unchanged existing cleaning reproduces {key}")
    out.check(locked.FINAL_FEATURES == s["features"].feature.tolist(), "Existing feature extraction agrees with authoritative final list")
    final = locked.engineer_features(cleaned)
    out.check(len(final) == len(cleaned), "Descriptive feature extraction preserves final rows")
    return raw, final


def configure_style() -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
                         "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})


def make_tables(out: Exporter, s: dict[str, Any], raw: pd.DataFrame, final: pd.DataFrame) -> None:
    summary, split = s["summary"], s["summary"]["split"]
    overview = []
    for name, n, queries, prevalence in (
        ("Original", split["rows_raw"], raw["query"].astype("string").str.strip().nunique(), (pd.to_numeric(raw.position) <= 5).mean()),
        ("Final cleaned", split["rows_usable"], split["queries_usable"], split["top5_prevalence"]),
        ("Training data", split["rows_training"], split["queries_training"], split["top5_prevalence_training"]),
        ("Test data", split["rows_test"], split["queries_test"], split["top5_prevalence_test"]),
        ("Excluded/unusable", split["rows_removed_unusable"], None, None),
    ):
        overview.append({"Sample": name, "Observations": f"{n:,}", "Unique queries": "--" if queries is None else f"{queries:,}",
                         "Top-5 prevalence": "--" if prevalence is None else f"{prevalence:.4f}"})
    out.table(pd.DataFrame(overview), "ch4_dataset_overview",
              f"Dataset and locked query-grouped split. Unusable observations comprise {split['rows_status_excluded']:,} excluded and {split['rows_status_error']:,} error records; training/test query overlap is zero. Prevalence is a proportion.",
              ["outputs/final_model/final_summary.json", "data/RAT_Search_Results_Trends_SEO_2025.csv"])

    rows = []
    for row in s["features"].itertuples(index=False):
        _, kind, transformation, description = FEATURE_INFO[row.feature]
        rows.append({"Predictor": row.feature, "Group": GROUP_LABELS[row.group],
                     "Representation": f"{row.representation}; {kind.lower()}",
                     "Transformation": transformation, "Description": description})
    out.table(pd.DataFrame(rows), "appendix_a_predictors",
              "All 37 conceptual predictors in authoritative order. The final RF uses 39 inputs: 36 numeric variables and three search-engine indicators. Numeric missing values are median-imputed within training folds; engine missing values use the training mode. RF inputs are not standardized. No SERP-percentile features are included.",
              ["outputs/final_model/final_feature_list.csv", "main.py", "outputs/final_model/transformed_feature_names.csv"],
              appendix=True, widths=[0.22, 0.12, 0.13, 0.16, 0.30])
    rows = []
    for model in ("random_forest", "xgboost"):
        for parameter, value in s["parameters"][model].items():
            rows.append({"Model": MODEL_LABELS[model], "Parameter": parameter,
                         "Selected value": "None" if value is None else str(value)})
    out.table(pd.DataFrame(rows), "appendix_b_hyperparameters",
              "Final selected hyperparameters from locked parameters. None for max_samples means all training observations are available to bootstrap sampling. Saved tuning candidates do not establish a complete grid; no grid is inferred.",
              ["outputs/final_model/locked_parameters.json", "outputs/final_model/tuning/rf_tuning_results.csv", "outputs/final_model/tuning/xgb_tuning_results.csv"],
              appendix=True, widths=[0.22, 0.34, 0.32])

    def cv_row(name: str, row: pd.Series) -> dict[str, str]:
        return {"Model": name, **{title: f"{row[f'{metric}_mean']:.4f} ± {row[f'{metric}_std']:.4f}" for metric, title in METRICS.items()}}

    comparison = s["comparison"].set_index("model")
    out.table(pd.DataFrame([cv_row(MODEL_LABELS[m], comparison.loc[m]) for m in MODELS]), "rq2_rq3_model_comparison",
              "Model comparison: training-data query-grouped five-fold CV, mean ± sample SD. PR-AUC denotes average precision. Classification metrics use threshold 0.5.",
              ["outputs/final_model/model_comparison_cv.csv"])
    cv = cv_row("Training data (grouped CV)", comparison.loc["random_forest"])
    test = {"Model": "Test data", **{title: f"{summary['test_metrics'][metric]:.4f}" for metric, title in METRICS.items()}}
    out.table(pd.DataFrame([cv, test]).rename(columns={"Model": "Evaluation"}), "rq2_rf_training_vs_test",
               "Random Forest training-data CV (mean ± SD) and test-data metrics (single evaluation; no CV SD).",
              ["outputs/final_model/model_comparison_cv.csv", "outputs/final_model/final_summary.json"])
    rows = []
    for engine in ENGINES:
        cv = cv_row(engine.replace("_DE", ""), s["rq5_performance_by_engine"].set_index("searchengine").loc[engine])
        cv["Evaluation"] = "Training data (CV)"
        test = {"Model": engine.replace("_DE", ""), **{title: f"{s['test_engines'].set_index('searchengine').loc[engine, metric]:.4f}" for metric, title in METRICS.items()}, "Evaluation": "Test data"}
        rows.extend([cv, test])
    columns = ["Model", "Evaluation", *METRICS.values()]
    out.table(pd.DataFrame(rows)[columns].rename(columns={"Model": "Engine"}), "rq5_engine_performance",
               "The pooled locked Random Forest evaluated within each engine: training-data query-grouped CV (mean ± SD) and separately labelled test-data metrics. Engine-specific models were not fitted.",
              ["outputs/research_questions/rq5_performance_by_engine.csv", "outputs/final_model/test_metrics_by_searchengine.csv"])


def importance_figure(out: Exporter, data: pd.DataFrame, key: str, name: str,
                      title: str, sources: list[str], context: str) -> None:
    data = data.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    labels = [GROUP_LABELS[v] if key == "group" else CATEGORY_LABELS[v] if v in CATEGORY_LABELS else label(v) for v in data[key]]
    fig, ax = plt.subplots(figsize=(7.2, max(3.2, len(data) * 0.34 + 1.2)), layout="constrained")
    ax.barh(labels, data.importance_mean, xerr=data.importance_std, color=BLUE,
            capsize=3, error_kw={"elinewidth": 0.9})
    ax.invert_yaxis()
    ax.axvline(0, color="0.4", linewidth=0.7)
    ax.set(xlabel="Decrease in PR-AUC (average precision)", title=title)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    out.close([patch.get_width() for patch in ax.patches], data.importance_mean, f"{name}: bars equal stored importance means")
    out.figure(fig, name, data, context + " Error bars are stored sample SDs across validation-fold/permutation-repeat values, not confidence intervals. Permutation importance describes predictive contribution, not causality. All importances use training-data validation folds.", sources)


def make_results_figures(out: Exporter, s: dict[str, Any]) -> None:
    data = s["rq1_category_performance"].copy()
    order = [f"only_{f}" for f in CATEGORY_LABELS] + ["all_four_categories"]
    data = data.set_index("specification").loc[order].reset_index()
    labels = [CATEGORY_LABELS[f].replace(" ", "\n", 1) for f in CATEGORY_LABELS] + ["All four\ncategories"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    ax.bar(labels, data.pr_auc_mean, yerr=data.pr_auc_std, capsize=3, color=[BLUE] * 4 + ["#243c50"])
    ax.set(ylabel="PR-AUC (average precision)", title="RQ1: Broad SEO category specifications", ylim=(0, 0.43))
    out.close([patch.get_height() for patch in ax.patches], data.pr_auc_mean, "RQ1 performance bars equal stored means")
    out.figure(fig, "rq1_category_performance", data,
               "Random Forest category-only specifications: four separate category models and their combined specification. Bars show training-data grouped five-fold CV mean PR-AUC; error bars are the stored fold SDs. These broad category scores are separate from the final 37-predictor model.",
               ["outputs/research_questions/rq1_category_performance.csv"])
    importance_figure(out, s["rq1_category_importance"], "feature", "rq1_category_importance",
                      "RQ1: Importance of broad SEO categories", ["outputs/research_questions/rq1_category_importance.csv"],
                      "Permutation importance in the combined four-category model, separate from the final predictor set.")
    top15 = s["rq4_feature_importance"].nlargest(15, "importance_mean")
    importance_figure(out, top15, "feature", "rq4_top15_features", "RQ4: Top 15 individual predictors",
                      ["outputs/research_questions/rq4_feature_importance.csv"], "Permutation importance of the final Random Forest's top 15 conceptual predictors.")
    importance_figure(out, s["rq4_feature_group_importance"], "group", "rq4_all_feature_groups", "RQ4: Importance of all ten feature groups",
                      ["outputs/research_questions/rq4_feature_group_importance.csv"], "Joint within-group permutation importance. Group importance is not the sum of individual importances.")
    # Fixed comparable rows chosen once by overall training importance; engine is
    # constant within each engine subset and has no within-engine importance record.
    common = s["rq4_feature_importance"].query("feature != 'searchengine'").nlargest(15, "importance_mean").feature.tolist()
    matrix = s["rq5_feature_importance_by_engine"].pivot(index="feature", columns="searchengine", values="importance_mean").reindex(index=common, columns=ENGINES)
    out.check(matrix.notna().all().all(), "RQ5 heatmap has identical 15 features for all three engines")
    fig, ax = plt.subplots(figsize=(7.2, 7.4), layout="constrained")
    im = ax.pcolormesh(np.arange(4) - 0.5, np.arange(len(common) + 1) - 0.5,
                       matrix.to_numpy(), cmap="Blues", vmin=min(0.0, matrix.min().min()),
                       vmax=matrix.max().max(), rasterized=False)
    ax.invert_yaxis()
    ax.set_xticks(range(3), [e.replace("_DE", "") for e in ENGINES])
    ax.set_yticks(range(len(common)), [label(f) for f in common])
    ax.set_title("RQ5: Predictor importance across search engines", pad=12)
    for i in range(len(common)):
        for j in range(3):
            value = matrix.iloc[i, j]
            ax.text(j, i, f"{value:.4f}", ha="center", va="center", fontsize=8,
                    color="white" if value > matrix.max().max() * 0.6 else "black")
    colorbar = fig.colorbar(im, ax=ax, label="Decrease in PR-AUC")
    colorbar.solids.set_rasterized(False)
    out.close(np.asarray(im.get_array()).reshape(matrix.shape), matrix.to_numpy(), "RQ5 heatmap cells equal stored engine importances")
    out.figure(fig, "rq5_engine_importance_heatmap", matrix.reset_index(),
               "Training-data validation-fold permutation importance of the same 15 non-engine predictors, selected and ordered by pooled importance. Columns evaluate the pooled model within each engine; no engine-specific refitting. Search engine is omitted because it is constant within each subset. Shared color scale; predictive contribution is not a causal effect.",
               ["outputs/research_questions/rq4_feature_importance.csv", "outputs/research_questions/rq5_feature_importance_by_engine.csv"])
    fig, ax = plt.subplots(figsize=(5.3, 4.7), layout="constrained")
    cm = s["cm"]
    ax.pcolormesh(np.arange(3) - 0.5, np.arange(3) - 0.5, cm.to_numpy(),
                  cmap="Blues", vmin=0, rasterized=False)
    ax.invert_yaxis()
    for (i, j), value in np.ndenumerate(cm.to_numpy()):
        ax.text(j, i, f"{value:,}", ha="center", va="center", fontsize=15,
                color="white" if value > cm.to_numpy().max() / 2 else "black")
    labels = ["Non-Top-5", "Top-5"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set(xlabel="Predicted class", ylabel="Actual class", title="Final Random Forest: Test-data confusion matrix")
    out.figure(fig, "rf_test_confusion_matrix", cm.rename_axis("actual").reset_index(),
                f"Saved final Random Forest test-data confusion matrix at threshold {s['summary']['classification_threshold']:.2f}, n = {s['summary']['split']['rows_test']:,}. Rows are actual classes; columns are predicted classes.",
               ["outputs/final_model/test_confusion_matrix.csv", "outputs/final_model/test_predictions.csv"])


def make_distribution_figures(out: Exporter, s: dict[str, Any], engines: pd.DataFrame) -> None:
    positive = int(engines.top5_n.sum())
    total = int(engines.rows.sum())
    data = pd.DataFrame({"class": ["Non-Top-5", "Top-5"], "observations": [total - positive, positive]})
    fig, ax = plt.subplots(figsize=(5.6, 4), layout="constrained")
    bars = ax.bar(data["class"], data.observations, color=[GRAY, BLUE])
    for bar, count in zip(bars, data.observations):
        ax.text(bar.get_x() + bar.get_width() / 2, count + total * 0.012,
                f"{count:,}\n({count / total:.2%})", ha="center", va="bottom")
    ax.set(ylabel="Observations", title="Top-5 class distribution: Final cleaned sample", ylim=(0, data.observations.max() * 1.19))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    source = ["outputs/final_model/final_summary.json", "outputs/research_questions/rq4_searchengine_prevalence.csv", "outputs/final_model/test_metrics_by_searchengine.csv"]
    out.figure(fig, "ch4_class_distribution", data, "Class distribution of the final cleaned dataset (positions 1–5 versus 6–20). Counts recover the locked overall prevalence exactly.", source)
    fig, ax = plt.subplots(figsize=(7.2, 4.7), layout="constrained")
    labels = [e.replace("_DE", "") for e in engines.searchengine]
    ax.bar(labels, engines.non_top5_n, color=GRAY, label="Non-Top-5")
    ax.bar(labels, engines.top5_n, bottom=engines.non_top5_n, color=BLUE, label="Top-5")
    for i, row in enumerate(engines.itertuples(index=False)):
        ax.text(i, row.rows + 500, f"n = {row.rows:,}\nTop-5: {row.top5_prevalence:.2%}", ha="center", fontsize=9)
    ax.set(ylabel="Observations", title="Search-engine representation: Final cleaned sample", ylim=(0, engines.rows.max() * 1.20))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)
    out.figure(fig, "ch4_engine_distribution", engines, "Search-engine counts and Top-5 prevalence in the final cleaned dataset. Counts combine stored training and test aggregates; this figure replaces the raw-sample engine-count and engine-class plots.", source)


def make_updated_eda(out: Exporter, s: dict[str, Any], final: pd.DataFrame, engines: pd.DataFrame) -> None:
    """Regenerate only EDA whose original sample or predictor specification is stale."""
    names = [f for f in s["features"].feature if f != "searchengine"]
    out.check(set(names) == set(s["features"].feature) - {"searchengine"}, "EDA numeric features exactly match 36 final noncategorical predictors")
    source = ["data/RAT_Search_Results_Trends_SEO_2025.csv", "main.py", "outputs/final_model/final_feature_list.csv"]
    actual_engines = final.groupby("searchengine").high_ranking.agg(rows="count", top5_n="sum").reindex(ENGINES)
    out.close(actual_engines[["rows", "top5_n"]], engines.set_index("searchengine").loc[ENGINES, ["rows", "top5_n"]],
              "Raw data with existing cleaning reproduces stored final engine and Top-5 counts")
    for page, start in enumerate(range(0, len(names), 9), 1):
        fig, axes = plt.subplots(3, 3, figsize=(8.3, 8.3), layout="constrained")
        rows = []
        for ax, feature in zip(axes.flat, names[start:start + 9]):
            values = final[feature].dropna()
            counts, edges = np.histogram(values.to_numpy(dtype=float), bins=30)
            ax.stairs(counts, edges, fill=True, color=BLUE)
            ax.set(title=label(feature), ylabel="Count")
            ax.tick_params(labelsize=8)
            ax.title.set_fontsize(10)
            rows.extend({"feature": feature, "bin_left": left, "bin_right": right, "count": int(count),
                         "missing_n": int(final[feature].isna().sum())} for left, right, count in zip(edges[:-1], edges[1:], counts))
            out.check(counts.sum() == len(values), f"EDA histogram {feature}: bins cover all nonmissing observations")
        fig.suptitle(f"Final predictor distributions: Page {page}")
        out.figure(fig, f"eda_final_distributions_{page}", pd.DataFrame(rows),
                   "Final cleaned-sample distributions of final conceptual numeric predictors before model imputation; logarithms are the existing ln(1+x) representations. Missing values are omitted. No model is fitted.", source)
    columns = names + ["high_ranking"]
    for method in ("pearson", "spearman"):
        matrix = final[columns].corr(method=method)
        fig, ax = plt.subplots(figsize=(13.5, 12.5), layout="constrained")
        im = ax.pcolormesh(np.arange(len(columns) + 1) - 0.5,
                           np.arange(len(columns) + 1) - 0.5, matrix.to_numpy(),
                           cmap="RdBu_r", vmin=-1, vmax=1, rasterized=False)
        ax.invert_yaxis()
        labels = [label(f) for f in names] + ["Top-5 target"]
        ax.set_xticks(range(len(columns)), labels, rotation=90, fontsize=8)
        ax.set_yticks(range(len(columns)), labels, fontsize=8)
        ax.set_title(f"{method.title()} correlations: Final numeric predictors and target")
        colorbar = fig.colorbar(im, ax=ax, shrink=0.65, label=f"{method.title()} correlation")
        colorbar.solids.set_rasterized(False)
        out.figure(fig, f"eda_final_{method}_correlations", matrix.rename_axis("feature").reset_index(),
                   f"{method.title()} pairwise-complete correlations in the final cleaned sample for the 36 numeric conceptual predictors and Top-5 target. The categorical engine predictor is represented in the engine distribution figure. Descriptive associations only; missing values are not imputed. Undefined correlations remain blank.", source)
    rows = []
    for feature in names:
        g0 = final.loc[final.high_ranking.eq(0), feature].dropna()
        g1 = final.loc[final.high_ranking.eq(1), feature].dropna()
        pooled = np.sqrt(((len(g0) - 1) * g0.var(ddof=1) + (len(g1) - 1) * g1.var(ddof=1)) / (len(g0) + len(g1) - 2))
        smd = (g1.mean() - g0.mean()) / pooled if pooled > 0 else np.nan
        rows.append({"feature": feature, "standardized_mean_difference": smd,
                     "top5_mean": g1.mean(), "non_top5_mean": g0.mean(), "top5_n": len(g1), "non_top5_n": len(g0)})
    differences = pd.DataFrame(rows)
    # Save all descriptive values for audit; plot the same top-12 scope as original EDA.
    differences.to_csv(DEST / "appendices" / "eda_final_feature_differences.csv", index=False)
    top = differences.assign(magnitude=differences.standardized_mean_difference.abs()).nlargest(12, "magnitude").sort_values("standardized_mean_difference")
    fig, ax = plt.subplots(figsize=(7.2, 5.1), layout="constrained")
    ax.barh([label(f) for f in top.feature], top.standardized_mean_difference, color=BLUE)
    ax.axvline(0, color="0.3", linewidth=0.8)
    ax.set(xlabel="Standardized mean difference: Top-5 minus non-Top-5", title="Final predictors: Largest descriptive class differences")
    out.figure(fig, "eda_final_feature_target_differences", top,
               "Twelve largest absolute standardized mean differences among final numeric predictors in the full cleaned sample, using the original EDA pooled within-class sample-SD formula. Descriptive associations are not model importance or causal effects.", source)
    counts = final.groupby(["query", "searchengine"]).size().rename("results").reset_index()
    fig, ax = plt.subplots(figsize=(6.2, 4), layout="constrained")
    ax.boxplot([counts.loc[counts.searchengine.eq(e), "results"] for e in ENGINES],
               tick_labels=[e.replace("_DE", "") for e in ENGINES], patch_artist=True,
               boxprops={"facecolor": GRAY}, medianprops={"color": BLUE},
               flierprops={"markersize": 2, "markeredgecolor": "0.5"})
    ax.set(ylabel="Results per query–engine group", title="Query sizes: Final cleaned sample")
    out.figure(fig, "eda_final_results_per_query", counts,
               "Number of retained observations per query–engine group after the existing final cleaning. Boxplots show medians, quartiles, 1.5-IQR whiskers and outliers. This is a descriptive recount, not a new data split.", source)


def write_audit(out: Exporter) -> None:
    audit = """PRE-IMPLEMENTATION AUDIT AND EXPORT POLICY
Final counts: 87,201 raw; 85,872 cleaned; 1,329 unusable; 1,519 cleaned queries.
Locked split: training data 68,667 rows / 1,215 queries; test data 17,205 / 304; no query overlap.
The original eda/tables/dataset_overview.csv is a variable inventory, not a sample-flow table.

Existing numerical results reused directly:
- RQ1 category performance and category permutation importance.
- RQ2/RQ3 comparison and RF training/test metrics.
- RQ4 individual and ten-group permutation importance.
- RQ5 grouped-CV engine metrics, test metrics and engine importance.
- Saved final RF test confusion matrix and predictions.
- Authoritative 37-row feature list, 39 transformed names and selected parameters.

Existing EDA requiring replacement for final-sample/final-feature claims:
- target_distribution.png: raw sample; ch4_class_distribution replaces it.
- search_engine_distribution.png and target_distribution_by_engine.png: raw sample;
  both are covered by ch4_engine_distribution, with counts and class prevalence.
- results_per_query_by_engine.png: raw sample; eda_final_results_per_query replaces it.
- numeric_distributions_page_1..4.png: outdated predictor set; four final-feature pages.
- feature_target_differences.png: outdated predictor set; final-feature replacement.
- pearson_correlation_heatmap.png and spearman_correlation_heatmap.png: outdated
  predictor set; final numeric-feature replacements (engine is categorical).
All original EDA files remain untouched. Broad RQ1 scores are explicitly separate
from the final predictor set, which contains no SERP-percentile features.

No frozen cleaned/engineered CSV exists. Only descriptive EDA calls existing
load_raw_data, clean_data and engineer_features functions from main.py. No prepare_data,
splitting, training, prediction, tuning, fitted preprocessing or importance estimation runs.
Existing test predictions are used only to verify the saved test metrics/matrix.
The full cleaned sample is used for descriptive EDA; no claim that this is training-only.
Histograms omit missing values; correlations are pairwise-complete; no new imputation.

Rendering: serif font, vector PDF and 300-DPI PNG. Figures' CSVs contain the exact
plotted data; captions.tex supplies LaTeX figure environments and methodological captions.
Tables use booktabs without vertical rules; Appendix A/B use multipage longtable.
LaTeX preamble: \\usepackage{booktabs,longtable,array,graphicx}.
Include table .tex files with \\input; appendix tables already have captions.
Figure paths in captions.tex are relative to the project root; adjust for your thesis.
Appendix A is best placed in a landscape page (e.g. pdflscape) for readable columns.
Large correlation figures are best used on landscape/full-page appendix pages.

Repeated execution refreshes only presentation files in outputs/thesis/.
Existing modeling scripts, data and numerical analysis outputs are never written.
"""
    (DEST / "audit.txt").write_text(audit, encoding="utf-8")


def finish_verification(out: Exporter) -> None:
    """Verify emitted files, preserve a source hash manifest, and record limitations."""
    from PIL import Image

    if not any(shutil.which(engine) for engine in ("pdflatex", "xelatex", "lualatex", "tectonic")):
        out.notes.append("No LaTeX engine is installed on PATH: table sources are exported but their compiled page layout has not been verified.")

    figures = [key for key, value in out.products.items() if value["kind"] == "figure"]
    for name in figures:
        png, pdf = DEST / f"{name}.png", DEST / f"{name}.pdf"
        with Image.open(png) as img:
            out.check(all(abs(dpi - 300) < 0.1 for dpi in img.info["dpi"]), f"{name}: PNG is 300 DPI")
        content = pdf.read_bytes()
        out.check(content.startswith(b"%PDF-") and b"/Subtype /Image" not in content,
                  f"{name}: PDF uses vector marks without raster image objects")
    for relative, digest in out.sources.items():
        with (ROOT / relative).open("rb") as handle:
            out.check(hashlib.file_digest(handle, "sha256").hexdigest() == digest,
                      f"Source unchanged: {relative}")
    captions = ["% Requires graphicx. Paths assume compilation from the project root."]
    for name in figures:
        width = "0.98" if "correlations" in name else "0.95"
        captions.append("\\begin{figure}[p]\n\\centering\n"
                        + rf"\includegraphics[width={width}\textwidth]{{outputs/thesis/{name}.pdf}}" + "\n"
                        + rf"\caption{{{latex_escape(out.products[name]['caption'])}}}\label{{fig:{Path(name).name}}}" + "\n\\end{figure}\n")
    (DEST / "captions.tex").write_text("\n".join(captions), encoding="utf-8")
    report = {"status": "passed", "check_count": len(out.checks), "checks": out.checks,
              "limitations": out.notes, "figure_count": len(figures),
              "table_count": sum(p["kind"] == "table" for p in out.products.values()),
              "source_sha256": out.sources, "products": out.products}
    (DEST / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (DEST / "verification.txt").write_text(
        f"PASS: {len(out.checks)} checks; {len(figures)} PDF/PNG figure pairs; {report['table_count']} LaTeX tables.\n\n"
        + "LIMITATIONS / METHODOLOGICAL NOTES\n" + "\n".join(f"- {note}" for note in out.notes)
        + "\n\nCHECKS\n" + "\n".join(f"PASS {check}" for check in out.checks) + "\n", encoding="utf-8")
    print(f"Verified {len(out.checks)} checks; exported {len(figures)} figures and {report['table_count']} tables to {DEST}")
    for note in out.notes:
        print(f"Note: {note}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    configure_style()
    out = Exporter()
    write_audit(out)
    print("Loading and verifying frozen results...", flush=True)
    sources = load_sources(out)
    engines = verify_sources(out, sources)
    print("Loading existing cleaning/extraction for descriptive EDA only...", flush=True)
    raw, final = load_descriptive_data(out, sources)
    print("Exporting tables and figures...", flush=True)
    make_tables(out, sources, raw, final)
    make_distribution_figures(out, sources, engines)
    make_results_figures(out, sources)
    make_updated_eda(out, sources, final, engines)
    finish_verification(out)


if __name__ == "__main__":
    main()
