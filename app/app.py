"""Web + API. Chỉ nạp mô hình đã lưu, không huấn luyện lại."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
bundle = joblib.load(ROOT / "models" / "models.joblib")
served = bundle["models"][bundle["served"]]
schema = bundle["schema"]
WARNING = "Chỉ dùng cho học tập. Không dùng cho tuyển dụng, lương, tín dụng hay phúc lợi."
app = Flask(__name__)


def check_input(data):
    """Trả về danh sách lỗi. Không tự ý sửa hay điền giá trị."""
    errors = [f"Thiếu trường: {k}" for k in schema if k not in data]
    errors += [f"Trường không được phép: {k}" for k in data if k not in schema]
    for key, rule in schema.items():
        if key not in data:
            continue
        value = data[key]
        if "min" in rule:
            if type(value) is not int or not rule["min"] <= value <= rule["max"]:
                errors.append(f"{key} phải là số nguyên từ {rule['min']} đến {rule['max']}")
        elif value not in rule["values"]:
            errors.append(f"{key} có giá trị không hợp lệ: {value}")
    return errors


@app.post("/api/demo-score")
def demo_score():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(errors=["Body phải là một đối tượng JSON"]), 400
    errors = check_input(data)
    if errors:
        return jsonify(errors=errors), 422
    row = pd.DataFrame([data]).replace("?", np.nan)
    probability = float(served["model"].predict_proba(row[served["columns"]])[0, 1])
    return jsonify(probability=round(probability, 4), threshold=served["threshold"],
                   predicted=">50K" if probability >= served["threshold"] else "<=50K",
                   model=bundle["served"], warning=WARNING)


@app.get("/")
def index():
    return render_template("index.html", warning=WARNING)


@app.get("/demo")
def demo():
    return render_template("demo.html", schema=schema, warning=WARNING)


@app.get("/dashboard")
def dashboard():
    def table(name):
        return pd.read_csv(ROOT / "reports" / name).round(3).to_html(index=False, border=0)

    return render_template("dashboard.html", warning=WARNING, served=bundle["served"],
                           overall=table("test_overall.csv"), groups=table("test_groups.csv"))


@app.get("/figures/<name>")
def figure(name):
    return send_from_directory(ROOT / "reports" / "figures", name)


if __name__ == "__main__":
    app.run(port=5001, debug=True)
