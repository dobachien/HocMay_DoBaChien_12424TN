"""Tiền xử lý. Mọi bước chỉ học từ dữ liệu đưa vào fit() (tức là train)."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = ["workclass", "marital_status", "occupation", "relationship", "native_country"]
SENSITIVE = ["sex", "race"]


def columns(use_sensitive):
    return NUMERIC + CATEGORICAL + (SENSITIVE if use_sensitive else [])


def build_pipeline(model, use_sensitive):
    categorical = CATEGORICAL + (SENSITIVE if use_sensitive else [])
    preprocess = ColumnTransformer([
        ("so", StandardScaler(), NUMERIC),
        ("chu", make_pipeline(SimpleImputer(strategy="constant", fill_value="Missing"),
                              OneHotEncoder(handle_unknown="ignore")), categorical),
    ], sparse_threshold=0)   # <-- sửa dòng này
    return make_pipeline(preprocess, model)
