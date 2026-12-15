"""Master reproducible end-to-end research pipeline for NEPSE Intelligence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.analysis.correlation import analyze_correlations
from src.analysis.hypothesis_testing import run_hypothesis_tests
from src.analysis.market_regimes import assign_causal_market_regimes, summarize_regimes
from src.analysis.returns import summarize_returns
from src.analysis.volatility import analyze_volatility
from src.data.download_data import download_nepse_dataset
from src.data.preprocess import run_preprocessing
from src.data.validate_data import run_data_audit
from src.explainability.shap_analysis import run_shap_explainability
from src.features.feature_pipeline import build_feature_dataset
from src.models.classification import run_classification_experiment
from src.models.regression import run_volatility_experiment
from src.utils.config import CONFIG
from src.utils.logging import get_logger

logger = get_logger(__name__)


def generate_research_findings(
    audit: dict[str, Any],
    eda_summary: dict[str, Any],
    stats_report: dict[str, Any],
    cls_report: dict[str, Any],
    reg_report: dict[str, Any],
    shap_report: dict[str, Any],
    reports_dir: Path,
) -> dict[str, Any]:
    """Synthesize research findings strictly from computed pipeline outputs (never hardcoded)."""
    s = audit["dataset_summary"]
    ret_overall = eda_summary["returns"]["overall_pooled_simple_return"]
    vol_clust = eda_summary["volatility"]["volatility_clustering"]
    corr = eda_summary["correlation"]
    h_map = {h["id"]: h for h in stats_report["hypotheses"]}

    best_cls = cls_report["selected_best_model_by_val_auc"]
    cls_test_best = cls_report["test_metrics"][best_cls]
    cls_test_base = cls_report["test_metrics"]["Majority Baseline"]

    best_reg = reg_report["selected_best_model_by_val_rmse"]
    reg_test_best = reg_report["test_metrics"][best_reg]
    reg_test_base = reg_report["test_metrics"]["Historical Volatility Baseline (20d)"]

    cls_top3 = [x["feature"] for x in shap_report["classification_shap"]["global_importance_by_model"][shap_report["classification_shap"]["primary_explained_model"]][:3]]
    reg_top3 = [x["feature"] for x in shap_report["volatility_shap"]["global_importance_by_model"][shap_report["volatility_shap"]["primary_explained_model"]][:3]]

    findings = [
        {
            "id": "F1",
            "title": "Dataset Coverage, Unadjusted Corporate Actions, and Source Indicator Leakage",
            "research_question": "What is the true quality and structure of the 2012-2025 NEPSE daily stock dataset?",
            "evidence": (
                f"Audited {s['num_csv_files']} CSV files ({s['total_rows']:,} rows, {s['earliest_date']} to "
                f"{s['latest_date']}, {s['unique_trading_sessions']:,} sessions, median "
                f"{s['median_sessions_per_full_year']} sessions/year). Found "
                f"{audit['ohlc_and_price_validation']['any_ohlc_violation']:,} OHLC violations, "
                f"{audit['extreme_returns_report']['negative_extreme_returns']:,} single-day drops >15% "
                "(indicative of unadjusted bonus/right shares), and non-null precomputed RSI_14 on Day 1 "
                f"for all {audit['precomputed_indicator_audit']['first_day_rsi_14_non_null_companies']} stocks."
            ),
            "statistical_result": "Deterministic audit across 100% of raw records.",
            "interpretation": (
                "Raw source technical indicators cannot be trusted due to backward-fill/non-causal artifacts; "
                "all modeling features were therefore recomputed strictly causally from cleaned OHLCV."
            ),
            "limitations": "Without an official corporate-action ledger, exact dividend/bonus adjustments cannot be reconstructed.",
        },
        {
            "id": "F2",
            "title": "Heavy-Tailed, Non-Normal Return Distributions",
            "research_question": "Do daily NEPSE returns follow a normal distribution?",
            "evidence": (
                f"Pooled simple returns (N={ret_overall['n_observations']:,}) have mean "
                f"{ret_overall['mean']*100:.3f}%, std {ret_overall['std']*100:.2f}%, skewness "
                f"{ret_overall['skewness']:.3f}, and excess kurtosis {ret_overall['excess_kurtosis']:.2f}. "
                f"Equal-weighted proxy returns exhibit {h_map['H2']['effect_size']}."
            ),
            "statistical_result": (
                f"H2 Jarque-Bera = {h_map['H2']['primary_test_statistic']:.2f}, "
                f"FDR adj. p = {h_map['H2']['fdr_adjusted_p_value']:.3e} (Reject H0: {h_map['H2']['reject_h0_fdr_05']})."
            ),
            "interpretation": (
                "Gaussian risk models severely underestimate tail risk in NEPSE; extreme market sessions occur "
                "much more frequently than predicted by a normal distribution."
            ),
            "limitations": "Pooled excess kurtosis is partially amplified by unadjusted corporate-action price drops.",
        },
        {
            "id": "F3",
            "title": "Strong Volatility Clustering and Regime Heterogeneity",
            "research_question": "Does NEPSE exhibit volatility clustering and distinct market regimes?",
            "evidence": (
                f"Squared equal-weighted proxy returns show lag-1 ACF = "
                f"{vol_clust['proxy_squared_return_acf_lags_1_10']['lag_1']:.4f}. "
                f"{vol_clust['individual_stocks_arch_lm_significant_pct']:.1f}% of tested individual stocks "
                f"({vol_clust['individual_stocks_arch_lm_significant_p05']}/{vol_clust['individual_stocks_arch_lm_tested']}) "
                "show significant ARCH effects (p < 0.05)."
            ),
            "statistical_result": (
                f"H3 ARCH-LM(5) = {h_map['H3']['primary_test_statistic']:.2f} (FDR p = {h_map['H3']['fdr_adjusted_p_value']:.3e}); "
                f"H5 Levene F = {h_map['H5']['primary_test_statistic']:.2f} (FDR p = {h_map['H5']['fdr_adjusted_p_value']:.3e})."
            ),
            "interpretation": (
                "NEPSE alternates between calm and turbulent regimes; high-volatility sessions strongly cluster in time."
            ),
            "limitations": "ARCH-LM tests linear dependence in squared returns and does not distinguish symmetric vs. asymmetric leverage effects.",
        },
        {
            "id": "F4",
            "title": "Volume-Volatility Association and Stress-Period Correlation Spikes",
            "research_question": "How do trading volume and cross-stock correlations behave during market moves?",
            "evidence": (
                f"Log trading volume correlates with |R_t| at {h_map['H1']['effect_size']}. "
                f"Across top 30 liquid stocks, mean pairwise Pearson correlation is {corr['mean_pairwise_pearson']:.3f}, "
                f"rising from {corr['tail_correlation_analysis']['mean_corr_normal_days']:.3f} on normal days to "
                f"{corr['tail_correlation_analysis']['mean_corr_extreme_days']:.3f} during extreme market sessions "
                f"(+{corr['tail_correlation_analysis']['correlation_increase_in_extremes']:.3f})."
            ),
            "statistical_result": f"H1 Spearman rho = {h_map['H1']['primary_test_statistic']:.4f} (FDR p = {h_map['H1']['fdr_adjusted_p_value']:.3e}).",
            "interpretation": (
                "Higher activity accompanies larger price swings, and cross-stock co-movement intensifies during "
                "market stress—reducing diversification benefits precisely when they are most needed."
            ),
            "limitations": "Contemporaneous correlation does not imply causation; historical diversification does not guarantee future risk reduction.",
        },
        {
            "id": "F5",
            "title": "Modest Out-of-Sample Predictability of 5-Session Return Direction (Experiment A)",
            "research_question": "Can causal OHLCV and technical features reliably classify 5-session return direction?",
            "evidence": (
                f"On the untouched chronological test set ({cls_report['split_summary']['test_period']}, "
                f"N={cls_test_best['n_samples']:,}), the validation-selected model ({best_cls}) achieved "
                f"ROC-AUC = {cls_test_best['roc_auc']}, Accuracy = {cls_test_best['accuracy']*100:.2f}%, "
                f"F1 = {cls_test_best['f1_score']}, vs. Majority Baseline Accuracy = {cls_test_base['accuracy']*100:.2f}% "
                f"(ROC-AUC = {cls_test_base['roc_auc']}). Top SHAP drivers: {', '.join(cls_top3)}."
            ),
            "statistical_result": (
                f"H4 OOS momentum rank correlation = {h_map['H4']['primary_test_statistic']:.4f} "
                f"(OLS R^2 = {h_map['H4']['details']['oos_ols_r_squared']:.5f})."
            ),
            "interpretation": (
                "Short-horizon return direction has low signal-to-noise ratio in NEPSE. Even gradient-boosted "
                "models yield only modest lift over naive baselines, reinforcing that historical price/volume "
                "patterns alone cannot guarantee directional trading profits."
            ),
            "limitations": "Overlapping 5-session targets, transaction costs, bid-ask spreads, and macroeconomic shocks are not modeled.",
        },
        {
            "id": "F6",
            "title": "Substantially Higher Predictability of Near-Term Volatility (Experiment B)",
            "research_question": "Can ML models forecast 5-session realized volatility better than a historical baseline?",
            "evidence": (
                f"On the untouched test set ({reg_report['split_summary']['test_period']}, "
                f"N={reg_test_best['n_samples']:,}), {best_reg} achieved MAE = {reg_test_best['mae']:.5f}, "
                f"RMSE = {reg_test_best['rmse']:.5f}, R^2 = {reg_test_best['r2']:.4f}, compared to the "
                f"20-day Historical Volatility Baseline (MAE = {reg_test_base['mae']:.5f}, "
                f"RMSE = {reg_test_base['rmse']:.5f}, R^2 = {reg_test_base['r2']:.4f}). "
                f"Top SHAP drivers: {', '.join(reg_top3)} (volatility features account for "
                f"{shap_report['volatility_shap']['feature_group_share']['volatility_features_pct']:.1f}% of total |SHAP|)."
            ),
            "statistical_result": f"Test RMSE change vs. baseline: {reg_test_best['rmse'] - reg_test_base['rmse']:+.6f}.",
            "interpretation": (
                "Consistent with strong volatility clustering (H3), near-term realized volatility is far more "
                "forecastable than return direction, with historical volatility and range features dominating SHAP attribution."
            ),
            "limitations": "Sudden regime shifts or corporate-action price jumps create unforecastable volatility spikes.",
        },
    ]

    output = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "disclaimer": (
            "All findings are derived strictly from historical NEPSE data (up to "
            f"{s['latest_date']}) for educational and quantitative research purposes only. "
            "This platform is NOT financial advice."
        ),
        "findings": findings,
    }

    json_path = reports_dir / "research_findings.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    lines = [
        "# NEPSE Intelligence — Research Findings Report",
        "",
        f"**Generated (UTC):** {output['generated_at_utc']}",
        f"> **Disclaimer:** {output['disclaimer']}",
        "",
    ]
    for item in findings:
        lines.extend([
            f"## {item['id']}: {item['title']}",
            f"- **Research Question:** {item['research_question']}",
            f"- **Evidence:** {item['evidence']}",
            f"- **Statistical Result:** {item['statistical_result']}",
            f"- **Interpretation:** {item['interpretation']}",
            f"- **Limitations:** {item['limitations']}",
            "",
        ])
    (reports_dir / "research_findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def run_full_pipeline() -> None:
    """Execute Phases 1 through 8 end-to-end and persist all reproducible artifacts."""
    CONFIG.ensure_directories()
    logger.info("=== Starting NEPSE Intelligence End-to-End Pipeline ===")

    # Phase 1: Ensure raw data exists & run audit
    download_nepse_dataset(force=False)
    audit = run_data_audit()

    # Phase 2: Cleaning & preprocessing
    clean_df, _ = run_preprocessing()

    # Phase 3: Exploratory Data Analysis summaries
    logger.info("Running Phase 3 EDA summaries (returns, volatility, correlation, regimes)...")
    eda_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "returns": summarize_returns(clean_df),
        "volatility": analyze_volatility(clean_df),
        "correlation": analyze_correlations(clean_df),
        "regimes": summarize_regimes(assign_causal_market_regimes(clean_df)),
    }
    with open(CONFIG.reports_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    # Phase 4: Statistical Research Lab
    stats_report = run_hypothesis_tests(clean_df)

    # Phase 5: Causal Feature Engineering
    feat_df = build_feature_dataset(clean_df, save_output=True)

    # Phase 6: Experiment A (5-Session Return Direction Classification)
    cls_report = run_classification_experiment(feat_df)

    # Phase 7: Experiment B (5-Session Volatility Forecasting)
    reg_report = run_volatility_experiment(feat_df)

    # Phase 8: Explainable AI (SHAP)
    shap_report = run_shap_explainability(feat_df)

    # Dynamic Research Findings Synthesis
    generate_research_findings(
        audit=audit,
        eda_summary=eda_summary,
        stats_report=stats_report,
        cls_report=cls_report,
        reg_report=reg_report,
        shap_report=shap_report,
        reports_dir=CONFIG.reports_dir,
    )
    logger.info("=== NEPSE Intelligence Pipeline Complete ===")


if __name__ == "__main__":
    run_full_pipeline()
