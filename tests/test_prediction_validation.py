import os
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

# Isolate database initialization from the real project database.
_fd, _db_path = tempfile.mkstemp(prefix="cargo_karma_test_", suffix=".sqlite3")
os.close(_fd)
_TEST_DB = Path(_db_path)

_original_connect = sqlite3.connect

def _isolated_connect(database, *args, **kwargs):
    return _original_connect(str(_TEST_DB), *args, **kwargs)

with patch.object(sqlite3, "connect", side_effect=_isolated_connect):
    import backend.main as cargo_main

# Keep subsequent database operations isolated too.
cargo_main.DB_PATH = _TEST_DB

PredictionInput = cargo_main.PredictionInput

VALID_INPUT = {
    "customer_state": "SP",
    "Total_Items": 2,
    "Total_Price": 150.0,
    "Total_Freight": 20.0,
    "Average_Price": 75.0,
    "Unique_Products": 2,
    "Unique_Sellers": 1,
    "Product_Weight": 500.0,
    "Product_Length": 20.0,
    "Product_Height": 10.0,
    "Product_Width": 15.0,
    "Seller_State": "SP",
    "Product_Category": "health_beauty",
    "Total_Payment": 170.0,
    "Payment_Installments": 1,
    "Payment_Methods": 1,
    "Purchase_Year": 2018,
    "Purchase_Month": 5,
    "Purchase_Day": 15,
    "Purchase_Hour": 14,
    "Purchase_Weekday": 1,
}

def test_valid_prediction_input():
    result = PredictionInput(**VALID_INPUT)
    assert result.customer_state == "SP"

@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Total_Price", -100),
        ("Total_Items", -1),
        ("Purchase_Year", 2015),
        ("Purchase_Year", 2019),
        ("Purchase_Month", 0),
        ("Purchase_Month", 13),
        ("Purchase_Day", 0),
        ("Purchase_Day", 32),
        ("Purchase_Hour", -1),
        ("Purchase_Hour", 24),
        ("Purchase_Weekday", -1),
        ("Purchase_Weekday", 7),
        ("Total_Price", float("inf")),
        ("Total_Price", float("nan")),
    ],
)
def test_invalid_prediction_input(field, value):
    payload = VALID_INPUT.copy()
    payload[field] = value

    with pytest.raises(ValidationError):
        PredictionInput(**payload)


# CSV Prediction API Tests

from fastapi.testclient import TestClient

client = TestClient(cargo_main.app)
FIXTURES_DIR = Path(__file__).parent / "fixtures"


def upload_csv(filename):
    with open(FIXTURES_DIR / filename, "rb") as csv_file:
        return client.post(
            "/predict",
            files={"file": (filename, csv_file, "text/csv")}
        )


def test_csv_valid_prediction():
    response = upload_csv("test_valid_prediction.csv")

    assert response.status_code == 200

    data = response.json()

    assert data["total_orders"] == 1
    assert len(data["predictions"]) == 1
    assert 0 <= data["predictions"][0]["Late_Delivery_Probability"] <= 100
    assert data["predictions"][0]["Risk_Level"] in ["Low Risk", "High Risk"]


@pytest.mark.parametrize(
    "filename",
    [
        "test_empty_prediction.csv",
        "test_missing_column.csv",
        "test_invalid_prediction.csv",
        "test_invalid_month.csv",
        "test_nan_prediction.csv",
        "test_infinity_prediction.csv",
    ],
)
def test_csv_invalid_fixtures(filename):
    response = upload_csv(filename)
    assert response.status_code == 400


def test_csv_oversized_upload():
    response = upload_csv("test_oversized.csv")
    assert response.status_code == 413


def test_csv_rejects_non_csv_extension():
    response = client.post(
        "/predict",
        files={"file": ("sample.txt", b"sample data", "text/plain")}
    )

    assert response.status_code == 400


def test_csv_rejects_empty_upload():
    response = client.post(
        "/predict",
        files={"file": ("empty.csv", b"", "text/csv")}
    )

    assert response.status_code == 400


def test_csv_batch_prediction():
    response = upload_csv("test_batch_prediction.csv")

    assert response.status_code == 200

    data = response.json()

    assert data["total_orders"] == 3
    assert len(data["predictions"]) == 3

    assert (
        data["high_risk_orders"] + data["low_risk_orders"]
        == 3
    )

    for prediction in data["predictions"]:
        assert 0 <= prediction["Late_Delivery_Probability"] <= 100
        assert prediction["Risk_Level"] in ["Low Risk", "High Risk"]


# Basic API Tests

def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    data = response.json()

    assert data["message"] == "Welcome to Cargo Karma API"
    assert data["status"] == "Running"


def test_model_info_endpoint():
    response = client.get("/model-info")

    assert response.status_code == 200
    data = response.json()

    assert data["model"] == "XGBoost"
    assert data["features"] == len(cargo_main.feature_columns)
    assert data["prediction"] == "Late Delivery Risk"


# Data Explorer Upload API Tests

def test_data_upload_valid_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    csv_content = b"name,value\nalpha,10\nbeta,20\n"

    response = client.post(
        "/data/upload",
        files={"file": ("sample.csv", csv_content, "text/csv")}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == "Dataset uploaded successfully"
    assert data["total_rows"] == 2
    assert data["total_columns"] == 2

    saved_file = tmp_path / f"{data['file_id']}.csv"
    assert saved_file.exists()


def test_data_upload_rejects_non_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    response = client.post(
        "/data/upload",
        files={"file": ("sample.txt", b"sample data", "text/plain")}
    )

    assert response.status_code == 400


def test_data_upload_rejects_empty_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    response = client.post(
        "/data/upload",
        files={"file": ("empty.csv", b"", "text/csv")}
    )

    assert response.status_code == 400


# Data Explorer Preview API Tests

def test_data_preview_valid_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    dataset = tmp_path / "testpreview123.csv"
    dataset.write_text(
        "name,value\nalpha,10\nbeta,20\n",
        encoding="utf-8"
    )

    response = client.get("/data/preview/testpreview123")

    assert response.status_code == 200

    data = response.json()

    assert data["columns"] == ["name", "value"]
    assert len(data["rows"]) == 2
    assert data["rows"][0]["name"] == "alpha"
    assert data["rows"][1]["value"] == 20


def test_data_preview_missing_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    response = client.get("/data/preview/nonexistentfile")

    assert response.status_code == 404



def test_data_profile_valid_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    dataset = tmp_path / "profiletest123.csv"
    dataset.write_text(
        "name,value\nalpha,10\nbeta,20\nalpha,10\ngamma,\n",
        encoding="utf-8"
    )

    response = client.get("/data/profile/profiletest123")

    assert response.status_code == 200

    data = response.json()

    assert data["total_rows"] == 4
    assert data["total_columns"] == 2
    assert data["missing_values"] == 1
    assert data["duplicate_rows"] == 1
    assert len(data["column_details"]) == 2

    assert data["column_details"][0]["column"] == "name"
    assert data["column_details"][0]["unique_values"] == 3
    assert data["column_details"][1]["missing"] == 1


def test_data_profile_missing_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    response = client.get("/data/profile/nonexistentprofile")

    assert response.status_code == 404


def test_data_clean_drop_rows_and_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    dataset = tmp_path / "cleandrop123.csv"
    dataset.write_text(
        "name,value\nalpha,10\nalpha,10\nbeta,\ngamma,30\n",
        encoding="utf-8"
    )

    response = client.post(
        "/data/clean/cleandrop123",
        params={"remove_duplicates": True, "missing_strategy": "drop_rows"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["original_rows"] == 4
    assert data["cleaned_rows"] == 2
    assert data["duplicates_removed"] == 1
    assert data["remaining_missing_values"] == 0


def test_data_clean_fill_median(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    dataset = tmp_path / "cleanmedian123.csv"
    dataset.write_text(
        "value\n10\nNaN\n30\n",
        encoding="utf-8"
    )

    response = client.post(
        "/data/clean/cleanmedian123",
        params={"remove_duplicates": False, "missing_strategy": "fill_median"}
    )

    assert response.status_code == 200

    cleaned = cargo_main.pd.read_csv(dataset)

    assert cleaned["value"].isnull().sum() == 0
    assert cleaned["value"].tolist() == [10.0, 20.0, 30.0]


def test_data_clean_fill_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    dataset = tmp_path / "cleanmode123.csv"
    dataset.write_text(
        "category\nalpha\nNaN\nbeta\nalpha\n",
        encoding="utf-8"
    )

    response = client.post(
        "/data/clean/cleanmode123",
        params={"remove_duplicates": False, "missing_strategy": "fill_mode"}
    )

    assert response.status_code == 200

    cleaned = cargo_main.pd.read_csv(dataset)

    assert cleaned["category"].isnull().sum() == 0
    assert cleaned["category"].tolist() == ["alpha", "alpha", "beta", "alpha"]


def test_data_clean_rejects_invalid_strategy(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    dataset = tmp_path / "cleaninvalid123.csv"
    dataset.write_text(
        "name,value\nalpha,10\n",
        encoding="utf-8"
    )

    response = client.post(
        "/data/clean/cleaninvalid123",
        params={"missing_strategy": "invalid_strategy"}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid missing value strategy"




def test_data_preprocess_scaling_and_encoding(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    dataset = tmp_path / "preprocesstest123.csv"
    dataset.write_text(
        "value,category\n10,red\nNaN,blue\n30,red\n",
        encoding="utf-8"
    )

    response = client.post("/data/preprocess/preprocesstest123")

    assert response.status_code == 200

    data = response.json()

    assert data["total_rows"] == 3
    assert data["total_features"] == 3
    assert "value" in data["features"]
    assert "category_red" in data["features"]
    assert "category_blue" in data["features"]

    processed = cargo_main.pd.read_csv(dataset)

    assert processed.isnull().sum().sum() == 0
    assert abs(processed["value"].mean()) < 1e-6
    assert abs(processed["value"].std(ddof=0) - 1) < 1e-6


def test_data_preprocess_missing_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    response = client.post("/data/preprocess/nonexistentpreprocess")

    assert response.status_code == 404


def test_data_download_valid_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    dataset = tmp_path / "downloadtest123.csv"
    dataset.write_text(
        "name,value\nalpha,10\nbeta,20\n",
        encoding="utf-8"
    )

    response = client.get("/data/download/downloadtest123")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert "cargo_karma_processed.csv" in response.headers.get(
        "content-disposition", ""
    )
    assert "alpha,10" in response.text


def test_data_download_missing_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "EXPLORER_DIR", tmp_path)

    response = client.get("/data/download/nonexistentdownload")

    assert response.status_code == 404


def test_feature_importance_valid_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "__file__", str(tmp_path / "backend" / "main.py"))

    reports = tmp_path / "reports"
    reports.mkdir()

    report = reports / "feature_importance.csv"
    report.write_text(
        "Feature,Importance\nA,0.2\nB,0.8\nC,0.5\n",
        encoding="utf-8"
    )

    response = client.get("/model/feature-importance")

    assert response.status_code == 200

    data = response.json()

    assert data["total_features"] == 3
    assert data["features"][0]["Feature"] == "B"
    assert data["features"][1]["Feature"] == "C"
    assert data["features"][2]["Feature"] == "A"


def test_feature_importance_missing_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "__file__", str(tmp_path / "backend" / "main.py"))

    response = client.get("/model/feature-importance")

    assert response.status_code == 404


def test_feature_importance_invalid_format(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "__file__", str(tmp_path / "backend" / "main.py"))

    reports = tmp_path / "reports"
    reports.mkdir()

    (reports / "feature_importance.csv").write_text(
        "WrongColumn,Value\nA,0.5\n",
        encoding="utf-8"
    )

    response = client.get("/model/feature-importance")

    assert response.status_code == 400


def test_shap_importance_valid_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "__file__", str(tmp_path / "backend" / "main.py"))

    reports = tmp_path / "reports"
    reports.mkdir()

    report = reports / "shap_importance.csv"
    report.write_text(
        "Feature,SHAP_Importance\nA,0.3\nB,0.9\nC,0.6\n",
        encoding="utf-8"
    )

    response = client.get("/model/shap-importance")

    assert response.status_code == 200

    data = response.json()

    assert data["total_features"] == 3
    assert data["features"][0]["Feature"] == "B"
    assert data["features"][1]["Feature"] == "C"
    assert data["features"][2]["Feature"] == "A"


def test_shap_importance_missing_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "__file__", str(tmp_path / "backend" / "main.py"))

    response = client.get("/model/shap-importance")

    assert response.status_code == 404


def test_shap_importance_invalid_format(tmp_path, monkeypatch):
    monkeypatch.setattr(cargo_main, "__file__", str(tmp_path / "backend" / "main.py"))

    reports = tmp_path / "reports"
    reports.mkdir()

    (reports / "shap_importance.csv").write_text(
        "WrongColumn,Value\nA,0.5\n",
        encoding="utf-8"
    )

    response = client.get("/model/shap-importance")

    assert response.status_code == 400


# Single Prediction and History API Tests

def test_predict_single_saves_prediction_to_history():
    conn = cargo_main.get_db_connection()
    before_count = conn.execute(
        "SELECT COUNT(*) FROM prediction_history"
    ).fetchone()[0]
    conn.close()

    response = client.post("/predict-single", json=VALID_INPUT)

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["prediction"] in [0, 1]
    assert data["risk_level"] in ["Low Risk", "High Risk"]
    assert 0 <= data["late_delivery_probability"] <= 100
    assert data["model"] == "XGBoost"

    conn = cargo_main.get_db_connection()
    after_count = conn.execute(
        "SELECT COUNT(*) FROM prediction_history"
    ).fetchone()[0]

    record = conn.execute(
        """
        SELECT customer_state, product_category,
               late_delivery_probability, risk_level,
               input_data_json
        FROM prediction_history
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()
    conn.close()

    assert after_count == before_count + 1
    assert record["customer_state"] == VALID_INPUT["customer_state"]
    assert record["product_category"] == VALID_INPUT["Product_Category"]
    assert record["input_data_json"] is not None


def test_predict_single_rejects_invalid_input():
    invalid_payload = VALID_INPUT.copy()
    invalid_payload["Total_Price"] = -100

    response = client.post("/predict-single", json=invalid_payload)

    assert response.status_code == 422


def test_prediction_history_returns_saved_records():
    response = client.get("/prediction-history")

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert isinstance(data["history"], list)
    assert data["total_records"] == len(data["history"])

    if data["history"]:
        record = data["history"][0]

        assert "id" in record
        assert "prediction_time" in record
        assert "customer_state" in record
        assert "product_category" in record
        assert "late_delivery_probability" in record
        assert "risk_level" in record
        assert "model_name" in record


# Individual SHAP Explanation Error Tests

def create_shap_test_record(input_data_json):
    conn = cargo_main.get_db_connection()

    cursor = conn.execute(
        """
        INSERT INTO prediction_history (
            prediction_time,
            customer_state,
            product_category,
            late_delivery_probability,
            risk_level,
            model_name,
            input_data_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "2026-12-02 10:00:00",
            "SP",
            "health_beauty",
            21.81,
            "Low Risk",
            "XGBoost",
            input_data_json
        )
    )

    prediction_id = cursor.lastrowid
    conn.commit()
    conn.close()

    return prediction_id


def test_shap_explanation_missing_prediction():
    response = client.get("/explain/prediction/99999999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Prediction record not found."


def test_shap_explanation_missing_snapshot():
    prediction_id = create_shap_test_record(None)

    response = client.get(f"/explain/prediction/{prediction_id}")

    assert response.status_code == 422
    assert "snapshot was not saved" in response.json()["detail"]


def test_shap_explanation_invalid_saved_json():
    prediction_id = create_shap_test_record("{invalid-json")

    response = client.get(f"/explain/prediction/{prediction_id}")

    assert response.status_code == 422
    assert response.json()["detail"] == "Saved prediction input data is invalid."


def test_shap_explanation_incomplete_features():
    prediction_id = create_shap_test_record(
        '{"customer_state": "SP"}'
    )

    response = client.get(f"/explain/prediction/{prediction_id}")

    assert response.status_code == 422

    detail = response.json()["detail"]

    assert detail["message"] == "Saved input is incomplete."
    assert len(detail["missing_features"]) == len(cargo_main.feature_columns) - 1


def test_shap_explanation_actual_model_calculation():
    prediction_response = client.post(
        "/predict-single",
        json=VALID_INPUT
    )

    assert prediction_response.status_code == 200

    conn = cargo_main.get_db_connection()
    prediction_id = conn.execute(
        "SELECT id FROM prediction_history ORDER BY id DESC LIMIT 1"
    ).fetchone()["id"]
    conn.close()

    response = client.get(
        f"/explain/prediction/{prediction_id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["prediction_id"] == prediction_id
    assert data["feature_count"] == len(cargo_main.feature_columns)
    assert len(data["features"]) == len(cargo_main.feature_columns)

    assert data["saved_probability"] == data["calculated_probability"]
    assert data["additivity_error"] < 0.0001

    assert data["explanation_scale"] == "XGBoost raw margin (log-odds)"
    assert "not causation" in data["explanation_note"]

    contributions = [
        abs(item["shap_value"])
        for item in data["features"]
    ]

    assert contributions == sorted(contributions, reverse=True)

    for feature in data["features"]:
        assert feature["direction"] in [
            "increases_late_delivery_risk",
            "decreases_late_delivery_risk",
            "neutral"
        ]

# ==============================
# AI ASSISTANT TESTS
# ==============================

MOCK_SHAP_EXPLANATION = {
    "success": True,
    "prediction_id": 999,
    "risk_level": "Low Risk",
    "calculated_probability": 21.81,
    "total_shap_contribution": 0.4116,
    "base_value": -1.0,
    "explanation_scale": "XGBoost raw margin (log-odds)",
    "features": [
        {
            "feature": "Total_Price",
            "input_value": 150.0,
            "shap_value": 0.6256,
            "direction": "increases_late_delivery_risk"
        },
        {
            "feature": "Total_Freight",
            "input_value": 20.0,
            "shap_value": -0.2140,
            "direction": "decreases_late_delivery_risk"
        }
    ]
}


def mock_assistant_explanation(prediction_id):
    explanation = MOCK_SHAP_EXPLANATION.copy()
    explanation["prediction_id"] = prediction_id
    explanation["features"] = [
        feature.copy()
        for feature in MOCK_SHAP_EXPLANATION["features"]
    ]
    return explanation


def test_assistant_english_response(monkeypatch):
    monkeypatch.setenv("CARGO_KARMA_DISABLE_GEMINI", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(
        cargo_main,
        "explain_prediction",
        mock_assistant_explanation
    )

    response = client.post(
        "/assistant/chat",
        json={"prediction_id": 999, "message": "Give me a summary"}
    )

    assert response.status_code == 200
    data = response.json()

    assert data["success"] is True
    assert data["prediction_id"] == 999
    assert data["risk_level"] == "Low Risk"
    assert data["probability"] == 21.81
    assert "This prediction" in data["answer"]
    assert "not real-world causation" in data["answer"]
    assert "deterministic fallback" in data["source"]


def test_assistant_hinglish_response(monkeypatch):
    monkeypatch.setenv("CARGO_KARMA_DISABLE_GEMINI", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(
        cargo_main,
        "explain_prediction",
        mock_assistant_explanation
    )

    response = client.post(
        "/assistant/chat",
        json={"prediction_id": 999, "message": "Iska summary batao"}
    )

    assert response.status_code == 200
    answer = response.json()["answer"]

    assert "Is prediction ka risk level" in answer
    assert "probability" in answer
    assert "real-world causation" in answer


def test_assistant_devanagari_response(monkeypatch):
    monkeypatch.setenv("CARGO_KARMA_DISABLE_GEMINI", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(
        cargo_main,
        "explain_prediction",
        mock_assistant_explanation
    )

    response = client.post(
        "/assistant/chat",
        json={"prediction_id": 999, "message": "इसका सारांश बताओ"}
    )

    assert response.status_code == 200
    answer = response.json()["answer"]

    assert "इस prediction का risk level" in answer
    assert "probability" in answer


def test_assistant_feature_specific_shap_response(monkeypatch):
    monkeypatch.setenv("CARGO_KARMA_DISABLE_GEMINI", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(
        cargo_main,
        "explain_prediction",
        mock_assistant_explanation
    )

    response = client.post(
        "/assistant/chat",
        json={
            "prediction_id": 999,
            "message": "Explain Total_Price"
        }
    )

    assert response.status_code == 200
    answer = response.json()["answer"]

    assert "Total_Price" in answer
    assert "150.0" in answer
    assert "+0.6256" in answer
    assert "increases" in answer
    assert "not real-world causation" in answer


def test_assistant_gemini_disabled_uses_fallback(monkeypatch):
    monkeypatch.setenv("CARGO_KARMA_DISABLE_GEMINI", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder-key")
    monkeypatch.setattr(
        cargo_main,
        "explain_prediction",
        mock_assistant_explanation
    )

    response = client.post(
        "/assistant/chat",
        json={"prediction_id": 999, "message": "Give me a summary"}
    )

    assert response.status_code == 200
    assert "deterministic fallback" in response.json()["source"]


def test_assistant_gemini_exception_uses_fallback(monkeypatch):
    monkeypatch.delenv("CARGO_KARMA_DISABLE_GEMINI", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder-key")
    monkeypatch.setattr(
        cargo_main,
        "explain_prediction",
        mock_assistant_explanation
    )

    def raise_gemini_error(*args, **kwargs):
        raise RuntimeError("Simulated Gemini failure")

    monkeypatch.setattr(cargo_main.genai, "Client", raise_gemini_error)

    response = client.post(
        "/assistant/chat",
        json={"prediction_id": 999, "message": "Give me a summary"}
    )

    assert response.status_code == 200
    data = response.json()

    assert "deterministic fallback" in data["source"]
    assert "This prediction" in data["answer"]
    assert "test-placeholder-key" not in data["answer"]
