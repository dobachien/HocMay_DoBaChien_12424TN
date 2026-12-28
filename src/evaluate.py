"""Đánh giá cuối trên test. Mô hình và ngưỡng đã cố định từ bước train."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             average_precision_score, f1_score, roc_auc_score)

from src.data import MODELS, REPORTS, load


def scores(y, p, pred):
    return {"n": len(y),
            "ty_le_that": y.mean(),            # tỷ lệ >50K thực tế
            "xac_suat_tb": p.mean(),           # so với ty_le_that để xem calibration
            "ty_le_du_doan": pred.mean(),
            "tpr": pred[y == 1].mean(),
            "fpr": pred[y == 0].mean(),
            "accuracy": accuracy_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p)}


def main():
    train, test = load("train"), load("test")
    bundle = joblib.load(MODELS / "models.joblib")
    y = test["target"].to_numpy()

    # Mốc tham chiếu: luôn đoán lớp phổ biến
    outputs = {"Lop_pho_bien": (np.full(len(y), train["target"].mean()), np.zeros(len(y), int))}
    for name, item in bundle["models"].items():
        p = item["model"].predict_proba(test[item["columns"]])[:, 1]
        outputs[name] = (p, (p >= item["threshold"]).astype(int))

    overall = pd.DataFrame([{"model": n, **scores(y, p, pred)} for n, (p, pred) in outputs.items()])
    groups = []
    for name, (p, pred) in outputs.items():
        for attribute in ["sex", "race"]:
            for value in sorted(test[attribute].unique()):
                m = (test[attribute] == value).to_numpy()
                groups.append({"model": name, "attribute": attribute, "group": value,
                               **scores(y[m], p[m], pred[m])})
    groups = pd.DataFrame(groups)
    overall.to_csv(REPORTS / "test_overall.csv", index=False)
    groups.to_csv(REPORTS / "test_groups.csv", index=False)

    # Biểu đồ: ROC, ma trận nhầm lẫn, calibration theo giới tính
    served = bundle["served"]
    p, pred = outputs[served]
    figures = REPORTS / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for name in bundle["models"]:
        RocCurveDisplay.from_predictions(y, outputs[name][0], name=name, ax=axes[0])
    axes[0].legend(fontsize=7)
    ConfusionMatrixDisplay.from_predictions(y, pred, ax=axes[1], colorbar=False, cmap="Blues")
    for value in ["Female", "Male"]:
        m = (test["sex"] == value).to_numpy()
        CalibrationDisplay.from_predictions(y[m], p[m], n_bins=8, strategy="quantile",
                                            name=value, ax=axes[2])
    axes[2].set_title("Calibration theo giới tính")
    fig.tight_layout()
    fig.savefig(figures / "test.png", dpi=110)

    # Phân tích lỗi: nghề nào bị đoán sai nhiều nhất
    errors = test.assign(sai=pred != y).groupby("occupation")["sai"].agg(["size", "mean"])
    errors.sort_values("mean", ascending=False).to_csv(REPORTS / "test_errors.csv")

    print(overall[["model", "roc_auc", "pr_auc", "f1", "accuracy"]].round(3).to_string(index=False))
    print(groups.loc[groups["model"] == served,
                     ["group", "n", "ty_le_that", "xac_suat_tb", "tpr", "fpr"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
