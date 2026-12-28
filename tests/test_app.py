from app.app import app
from src.data import load

GOOD = {"age": 35, "education_num": 13, "capital_gain": 0, "capital_loss": 0,
        "hours_per_week": 40, "workclass": "Private", "marital_status": "Never-married",
        "occupation": "Prof-specialty", "relationship": "Not-in-family",
        "native_country": "United-States"}


def post(body):
    return app.test_client().post("/api/demo-score", json=body)


def test_api():
    assert post(GOOD).status_code == 200
    assert post([1]).status_code == 400
    assert post({**GOOD, "age": 500}).status_code == 422
    assert post({**GOOD, "sex": "Male"}).status_code == 422


def test_pages():
    for url in ["/", "/demo", "/dashboard"]:
        assert app.test_client().get(url).status_code == 200


def test_split_sizes():
    total = sum(len(load(n)) for n in ["train", "val", "test"])
    assert abs(len(load("test")) / total - 0.2) < 0.01


def test_unknown_value_is_accepted():
    assert post({**GOOD, "occupation": "?"}).status_code == 200
