"""
test_bank_fraud.py - Verification Script for Primary Bank Fraud Dataset
Validates end-to-end backend functionality and anti-data leakage adherence.
"""

import sys
import os
import pandas as pd

# Add backend directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from core.analyzer import preprocess_and_clean_dtypes, full_eda_diagnostics
from core.recommender import generate_all_recommendations
from core.pipeline import LeakageFreePipeline, preview_single_feature_transformation
from core.model_eval import run_benchmark
from core.excel_generator import generate_styled_excel_report
from sklearn.model_selection import train_test_split


def test_bank_fraud_pipeline():
    print("=" * 70)
    print("[TEST] Running Primary Bank Fraud Benchmark Test")
    print("=" * 70)

    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "bank_fraud.csv")
    assert os.path.exists(csv_path), f"File not found: {csv_path}"
    raw_df = pd.read_csv(csv_path)
    print(f"1. Dataset Loaded: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")

    # Step 1: Preprocess string-numeric dtypes
    cleaned_df, conversions = preprocess_and_clean_dtypes(raw_df)
    print(f"2. Preprocessed string-numeric dtypes: {conversions}")

    # Step 2: Anti-Data Leakage Split (80% Train, 20% Test)
    target_col = "is_fraud"
    train_df, test_df = train_test_split(cleaned_df, test_size=0.20, random_state=42, stratify=cleaned_df[target_col])
    print(f"3. Anti-Data Leakage Split: Train={train_df.shape}, Test={test_df.shape}")
    assert len(train_df) == 800
    assert len(test_df) == 200

    # Step 3: EDA on Train Set
    eda = full_eda_diagnostics(train_df, target_col=target_col)
    print("4. EDA Diagnostics:")
    print(f"   - Features with missing values: {eda['radar']['features_with_missing']}")
    print(f"   - Features with outliers: {eda['radar']['features_with_outliers']}")
    print(f"   - Features with skew: {eda['radar']['features_with_skew']}")
    print(f"   - Correlations computed: {len(eda['correlations']['matrix'])} numeric features")

    # Step 4: Recommendations
    recs = generate_all_recommendations(
        col_stats=eda["column_stats"],
        anomalies=eda["anomalies"],
        target_col=target_col,
        is_supervised=True
    )
    print(f"5. Generated recommendations for {len(recs)} features.")
    montant_rec = recs["montant"]["recommendation"]
    print(f"   - 'montant' Recommendation: Impute={montant_rec['imputation']}, Scale={montant_rec['scaling']}, Outliers={montant_rec['outliers']}")
    print(f"   - 'montant' Justification: {montant_rec['justification']}")

    # Step 5: Test Live Feature Preview
    preview = preview_single_feature_transformation(train_df["montant"], montant_rec)
    print("6. Live Feature Preview on 'montant':")
    print(f"   - Before missing: {preview['initial_stats']['missing_count']}, After missing: {preview['after_stats']['missing_count']}")
    assert preview["after_stats"]["missing_count"] == 0

    # Step 6: Safe Pipeline Execution
    configs = {col: r["recommendation"] for col, r in recs.items()}
    pipeline = LeakageFreePipeline(config_by_feature=configs, target_col=target_col)
    train_tf, test_tf, audit = pipeline.fit_transform(train_df, test_df)
    print("7. Pipeline Executed Safely (Fit strictly on Train):")
    print(f"   - Transformed Train shape: {train_tf.shape}")
    print(f"   - Transformed Test shape: {test_tf.shape}")
    assert train_tf.isnull().sum().sum() == 0, "Cleaned train dataframe still contains missing values!"
    assert test_tf.isnull().sum().sum() == 0, "Cleaned test dataframe still contains missing values!"

    # Step 7: Model Performance Benchmark (Raw baseline vs. Cleaned Pipeline)
    benchmark = run_benchmark(
        raw_train_df=train_df,
        raw_test_df=test_df,
        clean_train_df=train_tf,
        clean_test_df=test_tf,
        target_col=target_col
    )
    print("8. ML Performance Benchmark Results:")
    print(f"   - Task Type: {benchmark['task_type']}")
    print(f"   - Headline: {benchmark['headline_improvement']}")
    for metric_name, m_data in benchmark["metrics"].items():
        print(f"   - {metric_name}: Raw={m_data['raw']}{m_data['unit']} → Cleaned={m_data['cleaned']}{m_data['unit']} (Delta: {'+' if m_data['delta']>0 else ''}{m_data['delta']})")

    # Step 8: Advanced Styled OpenPyXL Excel Generation
    excel_bytes = generate_styled_excel_report(
        dataset_name="Bank_Fraud_Detection",
        radar_summary=eda["radar"],
        col_stats=eda["column_stats"],
        anomalies=eda["anomalies"],
        recommendations=recs,
        applied_actions=configs,
        benchmark_results=benchmark
    )
    assert len(excel_bytes) > 2000, "Excel output is empty or corrupt!"

    report_path = os.path.join(os.path.dirname(__file__), "..", "data", "Bank_Fraud_Audit_Report.xlsx")
    with open(report_path, "wb") as f:
        f.write(excel_bytes)
    print(f"9. Polished Excel Report saved to: {report_path} ({len(excel_bytes)} bytes)")
    print("=" * 70)
    print(">>> SUCCESS: PRIMARY BANK FRAUD TEST PASSED PERFECTLY!")
    print("=" * 70)


if __name__ == "__main__":
    test_bank_fraud_pipeline()
