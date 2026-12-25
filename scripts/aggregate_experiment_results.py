from pathlib import Path
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ["A", "AB", "ABC", "ABCD"]
MODELS = ["random_forest", "gradient_boosting", "knn"]
MODEL_FILES = {
    "random_forest": "random_forest_best.joblib",
    "gradient_boosting": "gradient_boosting_best.joblib",
    "knn": "knn_best.joblib",
}
SPLITS = [f"split{i}_test_score" for i in range(5)]
OUT = ROOT / "reports" / "experiment_aggregation"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    best_rows, all_rows, audit_rows = [], [], []

    print("=" * 76)
    print("TREMORLENS ML - EXPERIMENT RESULTS AGGREGATION")
    print("Using individual per-model CV files; final test is not accessed.")
    print("=" * 76)

    for exp in EXPERIMENTS:
        folder = ROOT / "experiments" / f"experiment_{exp}"
        summary_path = folder / f"experiment_{exp}_summary.csv"
        old_summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
        print(f"\nEXPERIMENT {exp}: existing summary rows={len(old_summary)}")

        for model in MODELS:
            cv_path = folder / f"{model}_cv_results.csv"
            model_path = folder / "models" / MODEL_FILES[model]

            if not cv_path.exists():
                audit_rows.append([exp, model, "FAIL", "Missing CV results file"])
                print(f"  FAIL {model}: missing CV file")
                continue

            cv = pd.read_csv(cv_path)
            if cv.empty:
                audit_rows.append([exp, model, "FAIL", "CV results file is empty"])
                continue

            if "mean_MAE_km" in cv.columns:
                cv["mae_recomputed"] = pd.to_numeric(cv["mean_MAE_km"], errors="coerce")
            elif "mean_test_score" in cv.columns:
                # The search uses negative MAE as its score.
                cv["mae_recomputed"] = -pd.to_numeric(cv["mean_test_score"], errors="coerce")
            else:
                audit_rows.append([exp, model, "FAIL", "No usable CV score column"])
                continue

            cv = cv.dropna(subset=["mae_recomputed"]).copy()
            if cv.empty:
                audit_rows.append([exp, model, "FAIL", "No valid numeric CV scores"])
                continue

            best = cv.loc[cv["mae_recomputed"].idxmin()]
            mae = float(best["mae_recomputed"])
            split_cols = [c for c in SPLITS if c in cv.columns]
            fold_maes = [-float(best[c]) for c in split_cols if pd.notna(best[c])]
            fold_mean = sum(fold_maes) / len(fold_maes) if fold_maes else None
            fold_consistent = fold_mean is None or abs(fold_mean - mae) <= 1e-5

            exists = model_path.exists()
            model_hash = sha256(model_path) if exists else ""
            old_rows = (
                old_summary[old_summary["model"].astype(str) == model]
                if not old_summary.empty and "model" in old_summary.columns
                else pd.DataFrame()
            )
            summary_status = "NOT_PRESENT"
            hash_status = "NOT_CHECKED"
            score_diff = None

            if not old_rows.empty:
                old = old_rows.iloc[0]
                if "best_cv_MAE_km" in old.index:
                    try:
                        score_diff = abs(float(old["best_cv_MAE_km"]) - mae)
                        summary_status = "MATCH" if score_diff <= 1e-5 else "MISMATCH"
                    except (TypeError, ValueError):
                        summary_status = "UNREADABLE"
                if "model_sha256" in old.index and pd.notna(old["model_sha256"]):
                    hash_status = "MATCH" if str(old["model_sha256"]).strip() == model_hash else "MISMATCH"

            params = str(best["params"]) if "params" in best.index else ""
            std = float(best["std_MAE_km"]) if "std_MAE_km" in best.index and pd.notna(best["std_MAE_km"]) else (
                float(best["std_test_score"]) if "std_test_score" in best.index and pd.notna(best["std_test_score"]) else None
            )

            best_rows.append({
                "experiment": exp,
                "model": model,
                "best_cv_MAE_km": mae,
                "std_cv_score_km": std,
                "search_candidates": len(cv),
                "cv_folds": len(split_cols),
                "best_parameters": params,
                "cv_results_file": str(cv_path.relative_to(ROOT)),
                "model_file": str(model_path.relative_to(ROOT)),
                "model_exists": exists,
                "model_sha256": model_hash,
                "existing_summary_status": summary_status,
                "existing_summary_score_difference": score_diff,
                "existing_summary_hash_status": hash_status,
                "fold_score_consistency": fold_consistent,
            })

            # Some experiment CSVs already contain model/experiment columns.
            # Assigning is safe for both older and newer file formats.
            cv["model"] = model
            cv["experiment"] = exp
            leading = ["experiment", "model"]
            cv = cv[leading + [c for c in cv.columns if c not in leading]]
            all_rows.append(cv)

            problems = []
            if not exists:
                problems.append("model file missing")
            if not fold_consistent:
                problems.append("fold mean differs from reported mean")
            if summary_status == "MISMATCH":
                problems.append("existing summary score mismatch")
            if hash_status == "MISMATCH":
                problems.append("existing model hash mismatch")
            status = "PASS" if not problems else "CHECK"
            detail = "; ".join(problems) if problems else "CV result and model file checked"
            audit_rows.append([exp, model, status, detail])
            print(
                f"  {model:20s} candidates={len(cv):2d}, folds={len(split_cols)}, "
                f"best MAE={mae:.6f} km, model={'YES' if exists else 'NO'}, "
                f"old summary={summary_status}"
            )

    best_df = pd.DataFrame(best_rows).sort_values("best_cv_MAE_km").reset_index(drop=True)
    audit_df = pd.DataFrame(audit_rows, columns=["experiment", "model", "status", "detail"])
    all_df = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()

    best_path = OUT / "all_experiments_best_model_comparison.csv"
    audit_path = OUT / "aggregation_audit.csv"
    candidates_path = OUT / "all_experiments_all_cv_candidates.csv"
    report_path = OUT / "aggregation_report.txt"

    best_df.to_csv(best_path, index=False)
    audit_df.to_csv(audit_path, index=False)
    all_df.to_csv(candidates_path, index=False)

    lines = [
        "TREMORLENS ML - EXPERIMENT AGGREGATION REPORT",
        "=" * 60,
        "Source: individual per-model CV result files.",
        "Only development-set CV results were read; final test was not accessed.",
        "",
        "BEST RESULTS (lower MAE is better)",
    ]
    for r in best_df.itertuples(index=False):
        lines.append(
            f"{r.experiment:4s} | {r.model:20s} | {r.best_cv_MAE_km:.6f} km | "
            f"{r.search_candidates} candidates | {r.cv_folds} folds"
        )
    lines += [
        "",
        f"Aggregated model runs: {len(best_df)} (expected 12)",
        f"Audit PASS: {(audit_df.status == 'PASS').sum()}",
        f"Audit CHECK: {(audit_df.status == 'CHECK').sum()}",
        f"Audit FAIL: {(audit_df.status == 'FAIL').sum()}",
        "",
        "Interpretation: CV scores are not final-test metrics and do not measure",
        "error against independently verified true earthquake depths.",
        "Search candidate counts differ; feature-group comparisons are exploratory,",
        "not a perfectly controlled feature ablation.",
        "",
        "Created files:",
        str(best_path),
        str(audit_path),
        str(candidates_path),
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print("\nAGGREGATION COMPLETE")
    print(best_df[["experiment", "model", "best_cv_MAE_km", "search_candidates", "cv_folds"]].to_string(index=False))
    print("\nAudit status:")
    print(audit_df.status.value_counts().to_string())
    print("\nOutputs:")
    print(best_path)
    print(audit_path)
    print(candidates_path)
    print(report_path)


if __name__ == "__main__":
    main()
