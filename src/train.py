"""Huấn luyện và chọn mô hình. Chỉ dùng train và validation."""
import joblib
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import cross_val_score

from src.data import MODELS, REPORTS, SEED, load
from src.features import build_pipeline, columns


def logistic(c):
    return LogisticRegression(C=c, max_iter=3000)


def naive_bayes(smoothing):
    return GaussianNB(var_smoothing=smoothing)


# (hàm tạo mô hình, các giá trị tham số cần thử)
MODEL_LIST = {"LogReg": (logistic, [0.01, 0.1, 1, 10]),                   # baseline
              "NaiveBayes": (naive_bayes, [1e-9, 1e-5, 1e-3, 1e-1])}     # mô hình so sánh


def best_threshold(y, p):
    return float(max(np.arange(10, 91) / 100, key=lambda t: f1_score(y, p >= t)))


def scores(y, p, t):
    pred = p >= t
    return {"threshold": t, "precision": precision_score(y, pred), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred)}


def compare_imbalance(train, val):
    """Ba cách: không xử lý, class_weight, chỉnh ngưỡng."""
    rows = []
    for name, weight, tune in [("Không xử lý", None, False),
                               ("class_weight=balanced", "balanced", False),
                               ("Chỉnh ngưỡng", None, True)]:
        model = build_pipeline(LogisticRegression(max_iter=3000, class_weight=weight), True)
        model.fit(train[columns(True)], train["target"])
        p = model.predict_proba(val[columns(True)])[:, 1]
        t = best_threshold(val["target"], p) if tune else 0.5
        rows.append({"method": name, **scores(val["target"], p, t),
                     "brier": brier_score_loss(val["target"], p)})
    return pd.DataFrame(rows)


def main():
    train, val = load("train"), load("val")
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    imbalance = compare_imbalance(train, val)
    imbalance.to_csv(REPORTS / "val_imbalance.csv", index=False)
    print(imbalance.round(3).to_string(index=False))

    saved, results, thresholds = {}, [], []
    for algorithm, (create, values) in MODEL_LIST.items():
        for use_sensitive in [True, False]:
            cols = columns(use_sensitive)
            name = algorithm + ("_co_nhay_cam" if use_sensitive else "_khong_nhay_cam")

            # Chọn tham số bằng PR-AUC trên validation
            tried = []
            for value in values:
                model = build_pipeline(create(value), use_sensitive)
                model.fit(train[cols], train["target"])
                p = model.predict_proba(val[cols])[:, 1]
                tried.append((average_precision_score(val["target"], p), value, model, p))
            pr_auc, value, model, p = max(tried, key=lambda item: item[0])

            # Độ ổn định qua 5 fold của train
            cv = cross_val_score(model, train[cols], train["target"], cv=5,
                                 scoring="average_precision")
            t = best_threshold(val["target"], p)
            saved[name] = {"model": model, "threshold": t, "columns": cols}
            results.append({"model": name, "param": value, "val_pr_auc": pr_auc,
                            "cv_mean": cv.mean(), "cv_std": cv.std(), **scores(val["target"], p, t)})
            for level in [0.3, 0.5, 0.7, t]:
                thresholds.append({"model": name, **scores(val["target"], p, level)})

    results = pd.DataFrame(results)
    results.to_csv(REPORTS / "val_models.csv", index=False)
    pd.DataFrame(thresholds).to_csv(REPORTS / "val_thresholds.csv", index=False)
    print(results.round(3).to_string(index=False))

    # Web dùng mô hình tốt nhất KHÔNG có sex/race, chọn theo validation
    safe = results[results["model"].str.endswith("_khong_nhay_cam")]
    served = safe.loc[safe["val_pr_auc"].idxmax(), "model"]

    # Miền giá trị hợp lệ cho web, lấy từ train
    schema = {c: {"min": int(train[c].min()), "max": int(train[c].max())}
              for c in columns(False)[:5]}
    schema.update({c: {"values": sorted(train[c].dropna().unique()) + ["?"]}
                   for c in columns(False)[5:]})
    joblib.dump({"models": saved, "served": served, "schema": schema},
                MODELS / "models.joblib", compress=3)
    print("Mô hình dùng cho web:", served)


if __name__ == "__main__":
    main()
