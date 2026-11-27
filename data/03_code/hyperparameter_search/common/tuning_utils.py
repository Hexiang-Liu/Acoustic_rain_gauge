import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import ParameterGrid

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

RF_PARAM_GRID = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [None, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None],
}

RF_FIXED_PARAMS = {
    "criterion": "gini",
    "bootstrap": True,
    "random_state": 42,
    "n_jobs": -1,
}

SVM_PARAM_GRID = {
    "C": [0.1, 1, 10, 100],
    "gamma": [0.001, 0.01, 0.1, 1],
}

SVM_FIXED_PARAMS = {
    "kernel": "rbf",
    "random_state": 42,
}


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def pick_best_result(grid_results: list[dict]) -> dict:
    return max(
        grid_results,
        key=lambda item: (item["validation"]["macro_f1"], item["validation"]["accuracy"]),
    )


def iter_param_grid(param_grid: dict) -> list[dict]:
    return list(ParameterGrid(param_grid))


def ensure_results_dir() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR


def save_json_result(payload: dict, filename: str) -> Path:
    output_dir = ensure_results_dir()
    output_path = output_dir / filename
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return output_path


def build_result_payload(
    *,
    material: str,
    model_name: str,
    best_result: dict,
    all_results: list[dict],
    split_sizes: dict[str, int],
    test_report: str,
    test_scores: dict[str, float],
) -> dict:
    return {
        "material": material,
        "model": model_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split_sizes": split_sizes,
        "best_params": best_result["params"],
        "validation": best_result["validation"],
        "test": {
            **test_scores,
            "classification_report": test_report,
        },
        "all_grid_results": all_results,
    }
