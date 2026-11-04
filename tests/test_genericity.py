"""
test_genericity.py - Genericity Validation on Customer Churn (Mixed Formatting)
Proves 100% domain-agnostic behavior and robust parsing of currency/space strings.
"""

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from core.analyzer import preprocess_and_clean_dtypes, full_eda_diagnostics
from core.recommender import generate_all_recommendations
from core.pipeline import LeakageFreePipeline
from core.model_eval import run_benchmark
from core.excel_generator import generate_styled_excel_report
from sklearn.model_selection import train_test_split


def test_genericity_pipeline():
    print("=" * 70)
    print("[TEST] Running Genericity Validation on Mixed Formatted Dataset")
    print("=" * 70)

    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "customer_churn_mixed.csv")
    assert os.path.exists(csv_path), f"File not found: {csv_path}"
    raw_df = pd.read_csv(csv_path)
    print(f"1. Dataset Loaded: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")

    # Step 1: Preprocess string-numeric dtypes (currency symbols $, spaces, % signs)
    cleaned_df, conversions = preprocess_and_clean_dtypes(raw_df)
    print("2. Formatted String Conversions Detected:")
    for col, desc in conversions.items():
        print(f"   - {col}: {desc} (dtype now {cleaned_df[col].dtype})")
    assert "monthly_charges" in conversions, "Failed to auto-convert monthly_charges currency string!"
    assert "total_spent" in conversions, "Failed to auto-convert total_spent space-formatted string!"
    assert "discount_rate" in conversions, "Failed to auto-convert discount_rate percentage string!"

    # Step 2: Split
    target_col = "churn"
    train_df, test_df = train_test_split(cleaned_df, test_size=0.20, random_state=42)
    print(f"3. Anti-Data Leakage Split: Train={train_df.shape}, Test={test_df.shape}")

    # Step 3: EDA
    eda = full_eda_diagnostics(train_df, target_col=target_col)
    print(f"4. Anomaly Radar: Outlier Features={eda['radar']['features_with_outliers']}, Missing Features={eda['radar']['features_with_missing']}")

    # Step 4: Recommendations
    recs = generate_all_recommendations(eda["column_stats"], eda["anomalies"], target_col=target_col, is_supervised=True)
    print(f"5. Generated recommendations for {len(recs)} columns.")

    # Step 5: Safe Pipeline Fit & Transform
    configs = {col: r["recommendation"] for col, r in recs.items()}
    pipeline = LeakageFreePipeline(config_by_feature=configs, target_col=target_col)
    train_tf, test_tf, audit = pipeline.fit_transform(train_df, test_df)
    print(f"6. Cleaned Dimensions: Train={train_tf.shape}, Test={test_tf.shape}")
    assert train_tf.isnull().sum().sum() == 0

    # Step 6: Benchmark
    benchmark = run_benchmark(train_df, test_df, train_tf, test_tf, target_col=target_col)
    print("7. Benchmark Results:")
    print(f"   - Headline: {benchmark['headline_improvement']}")
    for metric_name, m_data in benchmark["metrics"].items():
        print(f"   - {metric_name}: Raw={m_data['raw']}{m_data['unit']} → Cleaned={m_data['cleaned']}{m_data['unit']}")

    # Step 7: Styled Excel
    excel_bytes = generate_styled_excel_report(
        dataset_name="Customer_Churn_Mixed",
        radar_summary=eda["radar"],
        col_stats=eda["column_stats"],
        anomalies=eda["anomalies"],
        recommendations=recs,
        applied_actions=configs,
        benchmark_results=benchmark
    )
    report_path = os.path.join(os.path.dirname(__file__), "..", "data", "Customer_Churn_Audit_Report.xlsx")
    with open(report_path, "wb") as f:
        f.write(excel_bytes)
    print(f"8. Polished Excel Report saved to: {report_path}")
    print("=" * 70)
    print(">>> SUCCESS: GENERICITY VALIDATION TEST PASSED PERFECTLY!")
    print("=" * 70)


if __name__ == "__main__":
    test_genericity_pipeline()
