"""Làm sạch dữ liệu và chia train / validation / test."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
SEED = 42
COLUMNS = ["age", "workclass", "fnlwgt", "education", "education_num",
           "marital_status", "occupation", "relationship", "race", "sex",
           "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"]


def clean(df):
    """Bỏ dòng trùng, coi '?' là thiếu, tạo nhãn 0/1 và nhóm tuổi."""
    df = df.drop_duplicates().replace("?", None).reset_index(drop=True)
    df["target"] = df["income"].str.startswith(">50K").astype(int)
    df["age_group"] = pd.cut(df["age"], [0, 25, 45, 65, 200],
                             labels=["<=25", "26-45", "46-65", ">65"]).astype(str)
    return df


def split(df):
    """60% train, 20% validation, 20% test, giữ nguyên tỷ lệ >50K."""
    train, rest = train_test_split(df, test_size=0.4, stratify=df["target"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["target"], random_state=SEED)
    return train, val, test


def load(name):
    return pd.read_csv(PROCESSED / f"{name}.csv")


if __name__ == "__main__":
    raw = pd.read_csv(ROOT / "data" / "raw" / "adult.csv", header=None,
                      names=COLUMNS, skipinitialspace=True)
    df = clean(raw)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, part in zip(["train", "val", "test"], split(df)):
        part.to_csv(PROCESSED / f"{name}.csv", index=False)
        print(name, len(part), "dòng")

    missing = df[COLUMNS].isna().sum()
    report = f"""# Chất lượng dữ liệu
- Số dòng thô: {len(raw)}
- Dòng trùng đã loại: {len(raw) - len(df)}
- Giá trị thiếu (?): { {k: int(v) for k, v in missing.items() if v} }
- Tỷ lệ >50K: {df["target"].mean():.2%}
- Không dùng: fnlwgt (trọng số điều tra), education (trùng education_num)
- Ngoại lệ được giữ lại (xem bảng)

```
{raw.describe().round(1).to_string()}
```
"""
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "data_quality.md").write_text(report, encoding="utf-8")
    print(report.split("```")[0])
