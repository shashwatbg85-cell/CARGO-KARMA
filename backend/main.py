from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
import pandas as pd
import numpy as np
import joblib
import io
import logging
import json
import uuid
import sqlite3
from datetime import datetime
from fastapi import Form
from pydantic import BaseModel, Field, model_validator
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from sklearn.preprocessing import StandardScaler

# Initialize FastAPI
app = FastAPI(
    title="Cargo Karma API",
    description="AI-Based Supply Chain Risk Prediction API",
    version="1.0"
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    safe_errors = []

    for error in exc.errors():
        safe_errors.append({
            "loc": error.get("loc", ()),
            "msg": error.get("msg", "Invalid input"),
            "type": error.get("type", "value_error")
        })

    return JSONResponse(
        status_code=422,
        content={"detail": safe_errors}
    )


# Allow React frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "https://cargo-karma.vercel.app"
],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(dotenv_path=BASE_DIR / ".env")

MODEL_PATH = BASE_DIR / "models" / "supplychainx_xgboost.pkl"

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
feature_columns = bundle["feature_columns"]
# ==============================
# PREDICTION HISTORY DATABASE
# ==============================

DB_PATH = BASE_DIR / "prediction_history.db"


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database():
    conn = get_db_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_time TEXT NOT NULL,
            customer_state TEXT,
            product_category TEXT,
            late_delivery_probability REAL,
            risk_level TEXT,
            model_name TEXT
        )
    """)

    columns = {
        row["name"]
        for row in conn.execute(
            "PRAGMA table_info(prediction_history)"
        ).fetchall()
    }

    if "input_data_json" not in columns:
        conn.execute(
            "ALTER TABLE prediction_history ADD COLUMN input_data_json TEXT"
        )

    conn.commit()
    conn.close()


initialize_database()

# Single Order Prediction Input Model

class PredictionInput(BaseModel):

    customer_state: str

    Total_Items: float
    Total_Price: float
    Total_Freight: float
    Average_Price: float
    Unique_Products: float
    Unique_Sellers: float

    Product_Weight: float
    Product_Length: float
    Product_Height: float
    Product_Width: float

    Seller_State: str
    Product_Category: str

    Total_Payment: float
    Payment_Installments: float
    Payment_Methods: float

    Purchase_Year: float
    Purchase_Month: float
    Purchase_Day: float
    Purchase_Hour: float
    Purchase_Weekday: float

    @model_validator(mode="after")
    def validate_prediction_inputs(self):

        # Validate all numerical fields
        numerical_fields = [
            "Total_Items",
            "Total_Price",
            "Total_Freight",
            "Average_Price",
            "Unique_Products",
            "Unique_Sellers",
            "Product_Weight",
            "Product_Length",
            "Product_Height",
            "Product_Width",
            "Total_Payment",
            "Payment_Installments",
            "Payment_Methods",
            "Purchase_Year",
            "Purchase_Month",
            "Purchase_Day",
            "Purchase_Hour",
            "Purchase_Weekday",
        ]

        for field_name in numerical_fields:
            value = getattr(self, field_name)

            if not np.isfinite(value):
                raise ValueError(
                    f"{field_name} must be a finite number."
                )

        # Reject negative values
        non_negative_fields = [
            "Total_Items",
            "Total_Price",
            "Total_Freight",
            "Average_Price",
            "Unique_Products",
            "Unique_Sellers",
            "Product_Weight",
            "Product_Length",
            "Product_Height",
            "Product_Width",
            "Total_Payment",
            "Payment_Installments",
            "Payment_Methods",
        ]

        for field_name in non_negative_fields:
            if getattr(self, field_name) < 0:
                raise ValueError(
                    f"{field_name} cannot be negative."
                )

        # Validate purchase date and time fields
        if not 2016 <= self.Purchase_Year <= 2018:
            raise ValueError("Purchase_Year must be between 2016 and 2018.")

        if not 1 <= self.Purchase_Month <= 12:
            raise ValueError("Purchase_Month must be between 1 and 12.")

        if not 1 <= self.Purchase_Day <= 31:
            raise ValueError("Purchase_Day must be between 1 and 31.")

        if not 0 <= self.Purchase_Hour <= 23:
            raise ValueError("Purchase_Hour must be between 0 and 23.")

        if not 0 <= self.Purchase_Weekday <= 6:
            raise ValueError("Purchase_Weekday must be between 0 and 6.")

        return self

# Individual Prediction Assistant Request Model

class AssistantChatRequest(BaseModel):
    prediction_id: int | None = Field(default=None, gt=0)
    message: str = Field(..., min_length=1, max_length=1000)
# Home API
@app.get("/")
def home():
    return {
        "message": "Welcome to Cargo Karma API",
        "status": "Running"
    }


# Model information
@app.get("/model-info")
def model_info():
    return {
        "model": "XGBoost",
        "features": len(feature_columns),
        "prediction": "Late Delivery Risk"
    }


# CSV Prediction API
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    MAX_FILE_SIZE = 10 * 1024 * 1024
    CHUNK_SIZE = 1024 * 1024

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    try:
        content = bytearray()

        while True:
            chunk = await file.read(CHUNK_SIZE)

            if not chunk:
                break

            content.extend(chunk)

            if len(content) > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail="CSV file size must not exceed 10 MB."
                )

        if not content:
            raise HTTPException(
                status_code=400,
                detail="The uploaded CSV file is empty."
            )

        try:
            df = pd.read_csv(io.BytesIO(content))
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid readable CSV."
            )

        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="The CSV file contains no data rows."
            )

        missing_columns = [
            col for col in feature_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required columns: {missing_columns}"
            )

        input_data = df[feature_columns].copy()

        numerical_fields = [
            "Total_Items",
            "Total_Price",
            "Total_Freight",
            "Average_Price",
            "Unique_Products",
            "Unique_Sellers",
            "Product_Weight",
            "Product_Length",
            "Product_Height",
            "Product_Width",
            "Total_Payment",
            "Payment_Installments",
            "Payment_Methods",
            "Purchase_Year",
            "Purchase_Month",
            "Purchase_Day",
            "Purchase_Hour",
            "Purchase_Weekday",
        ]

        for field_name in numerical_fields:
            converted = pd.to_numeric(
                input_data[field_name],
                errors="coerce"
            )

            if converted.isna().any() or not np.isfinite(converted).all():
                raise HTTPException(
                    status_code=400,
                    detail=f"Column '{field_name}' contains missing or invalid numerical values."
                )

            input_data[field_name] = converted

        categorical_fields = [
            "customer_state",
            "Seller_State",
            "Product_Category",
        ]

        for field_name in categorical_fields:
            if (
                input_data[field_name].isna().any()
                or input_data[field_name].astype(str).str.strip().eq("").any()
            ):
                raise HTTPException(
                    status_code=400,
                    detail=f"Column '{field_name}' contains missing or empty values."
                )

        # Vectorized validation using the same rules as single-order prediction.
        invalid_rows = pd.Series(False, index=input_data.index)

        non_negative_fields = [
            "Total_Items",
            "Total_Price",
            "Total_Freight",
            "Average_Price",
            "Unique_Products",
            "Unique_Sellers",
            "Product_Weight",
            "Product_Length",
            "Product_Height",
            "Product_Width",
            "Total_Payment",
            "Payment_Installments",
            "Payment_Methods",
        ]

        for field_name in non_negative_fields:
            invalid_rows |= input_data[field_name] < 0

        date_ranges = {
            "Purchase_Year": (2016, 2018),
            "Purchase_Month": (1, 12),
            "Purchase_Day": (1, 31),
            "Purchase_Hour": (0, 23),
            "Purchase_Weekday": (0, 6),
        }

        for field_name, (minimum, maximum) in date_ranges.items():
            invalid_rows |= ~input_data[field_name].between(
                minimum,
                maximum,
                inclusive="both"
            )

        categorical_fields = [
            "customer_state",
            "Seller_State",
            "Product_Category",
        ]

        for field_name in categorical_fields:
            invalid_rows |= ~input_data[field_name].map(
                lambda value: isinstance(value, str)
            )

        if invalid_rows.any():
            first_invalid_index = invalid_rows[invalid_rows].index[0]
            row_position = input_data.index.get_loc(first_invalid_index)
            csv_row_number = row_position + 2

            raise HTTPException(
                status_code=400,
                detail=f"Invalid feature values in CSV row {csv_row_number}. Check the numerical values, categorical fields and allowed ranges."
            )

        probabilities = model.predict_proba(input_data)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        results = pd.DataFrame({
            "Late_Delivery_Probability": [
                round(float(p) * 100, 2)
                for p in probabilities
            ],
            "Prediction": predictions,
            "Risk_Level": [
                "High Risk" if p == 1 else "Low Risk"
                for p in predictions
            ]
        })

        results = results.replace({np.nan: None})

        return {
            "total_orders": len(results),
            "high_risk_orders": int((predictions == 1).sum()),
            "low_risk_orders": int((predictions == 0).sum()),
            "predictions": results.to_dict(orient="records")
        }

    except HTTPException:
        raise

    except Exception:
        logging.exception("Unexpected error during CSV prediction")
        raise HTTPException(
            status_code=500,
            detail="CSV prediction failed due to an internal server error."
        )

# ==========================================
# CARGO KARMA - DATA EXPLORER
# ==========================================

EXPLORER_DIR = BASE_DIR / "data" / "processed" / "explorer"
EXPLORER_DIR.mkdir(parents=True, exist_ok=True)


def get_dataset_path(file_id: str):
    if not file_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid file ID")

    path = EXPLORER_DIR / f"{file_id}.csv"

    if not path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found")

    return path


@app.post("/data/upload")
async def upload_dataset(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported"
        )

    content = await file.read()

    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Maximum file size is 10 MB"
        )

    try:
        df = pd.read_csv(io.BytesIO(content))

        if df.empty or len(df.columns) == 0:
            raise ValueError("CSV is empty")

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to read CSV file"
        )

    file_id = uuid.uuid4().hex

    file_path = EXPLORER_DIR / f"{file_id}.csv"
    df.to_csv(file_path, index=False)

    return {
        "message": "Dataset uploaded successfully",
        "file_id": file_id,
        "filename": file.filename,
        "total_rows": len(df),
        "total_columns": len(df.columns)
    }


@app.get("/data/preview/{file_id}")
def dataset_preview(file_id: str):

    path = get_dataset_path(file_id)
    df = pd.read_csv(path)

    return {
        "columns": df.columns.tolist(),
        "rows": df.head(10).replace({np.nan: None}).to_dict(
            orient="records"
        )
    }


@app.get("/data/profile/{file_id}")
def dataset_profile(file_id: str):

    path = get_dataset_path(file_id)
    df = pd.read_csv(path)

    missing = df.isnull().sum()

    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "missing_values": int(missing.sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_details": [
            {
                "column": col,
                "data_type": str(df[col].dtype),
                "missing": int(df[col].isnull().sum()),
                "unique_values": int(df[col].nunique())
            }
            for col in df.columns
        ]
    }


@app.post("/data/clean/{file_id}")
def clean_dataset(
    file_id: str,
    remove_duplicates: bool = True,
    missing_strategy: str = "keep"
):

    path = get_dataset_path(file_id)
    df = pd.read_csv(path)

    if missing_strategy not in ["keep", "drop_rows", "fill_median", "fill_mode"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid missing value strategy"
        )

    original_rows = len(df)
    original_duplicates = int(df.duplicated().sum())

    if remove_duplicates:
        df = df.drop_duplicates()

    if missing_strategy == "drop_rows":
        df = df.dropna()

    elif missing_strategy == "fill_median":
        for col in df.select_dtypes(include="number").columns:
            df[col] = df[col].fillna(df[col].median())

    elif missing_strategy == "fill_mode":
        for col in df.columns:
            if not df[col].mode().empty:
                df[col] = df[col].fillna(df[col].mode()[0])

    df.to_csv(path, index=False)

    return {
        "message": "Dataset cleaned successfully",
        "original_rows": original_rows,
        "cleaned_rows": len(df),
        "duplicates_removed": original_duplicates if remove_duplicates else 0,
        "remaining_missing_values": int(df.isnull().sum().sum())
    }


@app.post("/data/preprocess/{file_id}")
def preprocess_dataset(file_id: str):

    path = get_dataset_path(file_id)
    df = pd.read_csv(path)

    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    if numeric_columns:
        df[numeric_columns] = df[numeric_columns].fillna(
            df[numeric_columns].median()
        )

        scaler = StandardScaler()
        df[numeric_columns] = scaler.fit_transform(
            df[numeric_columns]
        )

    if categorical_columns:
        df = pd.get_dummies(
            df,
            columns=categorical_columns,
            dtype=int
        )

    df.to_csv(path, index=False)

    return {
        "message": "Dataset preprocessing completed",
        "total_rows": len(df),
        "total_features": len(df.columns),
        "features": df.columns.tolist()
    }


@app.get("/data/download/{file_id}")
def download_dataset(file_id: str):

    path = get_dataset_path(file_id)

    return FileResponse(
        path,
        media_type="text/csv",
        filename="cargo_karma_processed.csv"
    )

@app.get("/model/feature-importance")
def get_feature_importance():
    import pandas as pd
    from pathlib import Path
    from fastapi import HTTPException

    BASE_DIR = Path(__file__).resolve().parent.parent
    file_path = BASE_DIR / "reports" / "feature_importance.csv"

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Feature importance file not found"
        )

    df = pd.read_csv(file_path)

    if not {"Feature", "Importance"}.issubset(df.columns):
        raise HTTPException(
            status_code=400,
            detail="Invalid CSV format"
        )

    df = df.sort_values(
        by="Importance",
        ascending=False
    ).head(15)

    return {
        "total_features": len(df),
        "features": df.to_dict(orient="records")
    }

@app.get("/model/shap-importance")
def get_shap_importance():
    import pandas as pd
    from fastapi import HTTPException

    BASE_DIR = Path(__file__).resolve().parent.parent
    file_path = BASE_DIR / "reports" / "shap_importance.csv"

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="SHAP importance file not found"
        )

    df = pd.read_csv(file_path)

    if not {"Feature", "SHAP_Importance"}.issubset(df.columns):
        raise HTTPException(
            status_code=400,
            detail="Invalid SHAP CSV format"
        )

    df = df.sort_values(
        by="SHAP_Importance",
        ascending=False
    ).head(15)

    return {
        "total_features": len(df),
        "features": df.to_dict(orient="records")
    }

    # Single Order Prediction API

@app.post("/predict-single")
async def predict_single_order(payload: PredictionInput):

    try:
        # Convert input into dictionary
        input_data = payload.dict()

        # Create DataFrame with exact model feature order
        input_df = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        # Predict late delivery probability
        probability = model.predict_proba(input_df)[0][1]

        # Apply prediction threshold
        prediction = int(probability >= 0.5)

        # Determine risk level
        risk_level = (
            "High Risk" if prediction == 1 else "Low Risk"
        )
        # Save prediction to database
        conn = get_db_connection()

        conn.execute(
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
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                payload.customer_state,
                payload.Product_Category,
                round(float(probability * 100), 2),
                risk_level,
                "XGBoost",
                json.dumps(input_data, ensure_ascii=False)
            )
        )

        conn.commit()
        conn.close()

        return {
            "success": True,
            "prediction": prediction,
            "risk_level": risk_level,
            "late_delivery_probability": round(
                float(probability * 100), 2
            ),
            "message": (
                "Order has a high risk of late delivery."
                if prediction == 1
                else "Order has a low risk of late delivery."
            ),
            "model": "XGBoost"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# ==============================
# PREDICTION HISTORY API
# ==============================

@app.get("/prediction-history")
def get_prediction_history():
    conn = None
    try:
        conn = get_db_connection()
        records = conn.execute(
            """
            SELECT id, prediction_time, customer_state,
                   product_category, late_delivery_probability,
                   risk_level, model_name
            FROM prediction_history
            ORDER BY id DESC
            LIMIT 100
            """
        ).fetchall()

        return {
            "success": True,
            "total_records": len(records),
            "history": [dict(record) for record in records]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if conn is not None:
            conn.close()


# ==============================
# INDIVIDUAL SHAP EXPLANATION API
# ==============================

_shap_explainer = None


@app.get("/explain/prediction/{prediction_id}")
def explain_prediction(prediction_id: int):

    global _shap_explainer

    conn = None

    try:
        import shap

        # Retrieve saved prediction and original input snapshot
        conn = get_db_connection()

        record = conn.execute(
            """
            SELECT id, prediction_time, late_delivery_probability,
                   risk_level, input_data_json
            FROM prediction_history
            WHERE id = ?
            """,
            (prediction_id,)
        ).fetchone()

        if record is None:
            raise HTTPException(
                status_code=404,
                detail="Prediction record not found."
            )

        if not record["input_data_json"]:
            raise HTTPException(
                status_code=422,
                detail="Individual explanation unavailable: original input snapshot was not saved for this prediction."
            )

        try:
            input_data = json.loads(record["input_data_json"])
        except (json.JSONDecodeError, TypeError):
            raise HTTPException(
                status_code=422,
                detail="Saved prediction input data is invalid."
            )

        conn.close()
        conn = None

        # Validate and reconstruct original feature order
        missing_features = [
            feature for feature in feature_columns
            if feature not in input_data
        ]

        if missing_features:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Saved input is incomplete.",
                    "missing_features": missing_features
                }
            )

        input_df = pd.DataFrame(
            [{feature: input_data[feature] for feature in feature_columns}],
            columns=feature_columns
        )

        # Access the existing trained pipeline components
        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]

        transformed = preprocessor.transform(input_df)
        transformed_names = preprocessor.get_feature_names_out()

        # Initialize TreeExplainer only once
        if _shap_explainer is None:
            _shap_explainer = shap.TreeExplainer(classifier)

        explanation = _shap_explainer(transformed)

        shap_values = np.asarray(explanation.values)

        if shap_values.ndim == 3:
            if shap_values.shape[0] != 1 or shap_values.shape[2] < 2:
                raise ValueError("Unexpected SHAP output dimensions.")
            shap_values = shap_values[0, :, 1]
        elif shap_values.ndim == 2:
            shap_values = shap_values[0]
        else:
            raise ValueError("Unexpected SHAP output dimensions.")

        if len(shap_values) != len(transformed_names):
            raise ValueError("SHAP values and transformed features do not match.")

        base = float(
            np.asarray(explanation.base_values).reshape(-1)[0]
        )

        shap_total = float(np.sum(shap_values))

        raw_score = float(
            classifier.predict(
                transformed,
                output_margin=True
            )[0]
        )

        probability = float(model.predict_proba(input_df)[0][1])

        additivity_error = abs(
            (base + shap_total) - raw_score
        )

        # Group encoded one-hot features into original input features
        grouped_features = []

        for feature in feature_columns:

            if feature in [
                "customer_state",
                "Seller_State",
                "Product_Category"
            ]:
                indexes = [
                    index
                    for index, name in enumerate(transformed_names)
                    if str(name).startswith("cat__" + feature + "_")
                ]
            else:
                indexes = [
                    index
                    for index, name in enumerate(transformed_names)
                    if str(name) == "num__" + feature
                ]

            if not indexes:
                raise ValueError(
                    f"Could not map transformed features for {feature}."
                )

            contribution = float(
                np.sum(shap_values[indexes])
            )

            if contribution > 0:
                direction = "increases_late_delivery_risk"
            elif contribution < 0:
                direction = "decreases_late_delivery_risk"
            else:
                direction = "neutral"

            grouped_features.append({
                "feature": feature,
                "input_value": input_data[feature],
                "shap_value": round(contribution, 8),
                "direction": direction
            })

        # Largest absolute contributions first
        grouped_features.sort(
            key=lambda item: abs(item["shap_value"]),
            reverse=True
        )

        return {
            "success": True,
            "prediction_id": prediction_id,
            "prediction_time": record["prediction_time"],
            "risk_level": record["risk_level"],
            "saved_probability": record["late_delivery_probability"],
            "calculated_probability": round(probability * 100, 2),
            "base_value": round(base, 8),
            "total_shap_contribution": round(shap_total, 8),
            "raw_model_score": round(raw_score, 8),
            "additivity_error": round(additivity_error, 10),
            "explanation_scale": "XGBoost raw margin (log-odds)",
            "features": grouped_features,
            "feature_count": len(grouped_features),
            "explanation_note": (
                "SHAP values describe the model's contribution for this "
                "prediction. They indicate model behavior, not causation."
            )
        }

    except HTTPException:
        raise

    except Exception:
        logging.exception("Unexpected error during individual SHAP calculation")
        raise HTTPException(
            status_code=500,
            detail="Individual SHAP calculation failed due to an internal server error."
        )

    finally:
        if conn is not None:
            conn.close()

# ==============================
# INDIVIDUAL PREDICTION AI ASSISTANT
# ==============================

@app.post("/assistant/chat")
def prediction_assistant(request: AssistantChatRequest):

    endpoint_start = time.perf_counter()

    # GENERAL CHAT: No prediction is selected.
    if request.prediction_id is None:
        original_message = request.message.strip()
        answer = (
            "I can help you understand Cargo Karma, its dashboard, "
            "machine-learning model, dataset, SHAP explanations and features. "
            "Ask me a question about the project!"
        )
        assistant_source = "General Chat (deterministic fallback)"

        api_key = os.getenv("GEMINI_API_KEY")
        gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
        disable_gemini = (
            os.getenv("CARGO_KARMA_DISABLE_GEMINI", "").strip() == "1"
        )

        if api_key and not disable_gemini:
            try:
                client = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(
                        timeout=20_000,
                        retry_options=types.HttpRetryOptions(attempts=1)
                    )
                )

                prompt = f"""
You are Cargo Karma's general project assistant.

Answer the user's question clearly and concisely.
You can explain:
- Cargo Karma's dashboard and its modules.
- Machine learning, XGBoost and SHAP concepts.
- Prediction workflow and risk interpretation.
- The Brazilian Olist e-commerce dataset used by this project.

IMPORTANT:
- Do not claim access to a live prediction unless a prediction ID is supplied.
- Do not invent current dashboard values, prediction history or statistics.
- The Olist dataset is Brazilian e-commerce data and is not validated
  for Indian freight, ports or bulk cargo.
- SHAP explains model behavior, not real-world causation.
- If a question requires a specific prediction, ask the user to select one.
- Reply in the same language and writing style as the user's question.
- Hindi written in Roman letters should receive a Hinglish reply.
- Keep the answer friendly and normally within 2-5 sentences.

USER QUESTION:
{original_message}
"""

                response = client.models.generate_content(
                    model=gemini_model,
                    contents=prompt
                )

                generated_answer = (response.text or "").strip()
                if generated_answer:
                    answer = generated_answer
                    assistant_source = f"Gemini General Chat ({gemini_model})"

            except Exception as gemini_error:
                print(
                    "Gemini unavailable; using general chat fallback. "
                    f"Error type: {type(gemini_error).__name__}"
                )

        total_elapsed = time.perf_counter() - endpoint_start
        print(f"[Assistant Timing] General Chat: {total_elapsed:.2f}s")

        return {
            "success": True,
            "prediction_id": None,
            "question": original_message,
            "answer": answer,
            "risk_level": None,
            "probability": None,
            "source": assistant_source,
            "disclaimer": (
                "General project information only. "
                "Select a prediction for individual SHAP explanations."
            )
        }

    # Fetch the actual SHAP explanation
    shap_start = time.perf_counter()
    explanation = explain_prediction(request.prediction_id)
    shap_elapsed = time.perf_counter() - shap_start
    print(f"[Assistant Timing] SHAP: {shap_elapsed:.2f}s")

    features = explanation["features"]
    message = request.message.strip().lower()

    positive = [
        item for item in features
        if item["shap_value"] > 0
    ]

    negative = [
        item for item in features
        if item["shap_value"] < 0
    ]

    top_features = features[:5]

    def feature_summary(items):
        if not items:
            return "No significant contribution available."

        return ", ".join(
            f'{item["feature"]} ({item["shap_value"]:+.4f})'
            for item in items
        )

    # Prepare SHAP contribution groups.
    positive = sorted(
        [item for item in features if item["shap_value"] > 0],
        key=lambda item: item["shap_value"],
        reverse=True
    )

    negative = sorted(
        [item for item in features if item["shap_value"] < 0],
        key=lambda item: item["shap_value"]
    )

    overall_top = sorted(
        features,
        key=lambda item: abs(item["shap_value"]),
        reverse=True
    )

    def feature_summary(items):
        if not items:
            return "No significant contribution available."

        return ", ".join(
            f'{item["feature"]} ({item["shap_value"]:+.4f})'
            for item in items
        )


    # Detect the user's language and writing style.
    original_message = request.message.strip()
    message = original_message.lower()

    uses_devanagari = any(
        "\u0900" <= char <= "\u097F"
        for char in original_message
    )

    words = set(
        message.replace("?", " ")
        .replace(",", " ")
        .replace(".", " ")
        .replace("!", " ")
        .replace("?", " ")
        .split()
    )

    hinglish_markers = {
        "kya", "ka", "ki", "ke", "hai", "hain",
        "mein", "par", "ko", "batao",
        "samjhao", "iska", "iske", "kaise",
        "kaun", "se", "kar", "karo", "do",
        "badha", "badh", "kam", "samjha"
    }

    uses_hinglish = (
        not uses_devanagari
        and bool(words.intersection(hinglish_markers))
    )

    # Detect whether the user asks about a specific feature.
    mentioned_feature = next(
        (
            item for item in features
            if str(item["feature"]).lower() in message
        ),
        None
    )

    # Identify question intent.
    asks_reducing = bool(words.intersection({
        "decrease", "decreases", "decreasing",
        "reduce", "reduces", "reducing",
        "negative", "lower", "lowering",
        "kam", "ghata", "ghatata", "ghatati"
    })) or "risk ko kam" in message

    asks_increasing = bool(words.intersection({
        "increase", "increases", "increasing",
        "raise", "raising", "positive",
        "badha", "badhata", "badhati"
    })) or "risk ko badha" in message

    asks_top_risk = (
        "top" in words
        or "important" in words
        or "major" in words
        or "contributing" in words
        or "risk factors" in message
        or "risk factor" in message
    )

    asks_overall = bool(words.intersection({
        "overall", "complete", "entire", "total"
    })) or "overall risk" in message

    asks_summary = bool(words.intersection({
        "summary", "summarize", "summarise",
        "brief", "simple", "short", "सारांश"
    })) or "simple summary" in message

    probability = explanation["calculated_probability"]
    risk_level = explanation["risk_level"]

    # Specific feature questions have the highest priority.
    if mentioned_feature:
        item = mentioned_feature
        feature_name = item["feature"]
        input_value = item.get("input_value", "Unknown")
        shap_value = item["shap_value"]

        if shap_value > 0:
            direction = "increases"
            direction_hi = "badhaata hai"
            direction_hi_devanagari = "\u092c\u0922\u093c\u093e\u0924\u093e \u0939\u0948"
        elif shap_value < 0:
            direction = "decreases"
            direction_hi = "kam karta hai"
            direction_hi_devanagari = "\u0915\u092e \u0915\u0930\u0924\u093e \u0939\u0948"
        else:
            direction = "has negligible impact on"
            direction_hi = "ka negligible impact hai"
            direction_hi_devanagari = "\u0915\u093e\u092e \u0905\u0938\u0930 \u0939\u0948"

        if uses_devanagari:
            answer = (
                f"{feature_name} \u0915\u0940 input value '{input_value}' \u0939\u0948\u0964 "
                f"Iska SHAP value {shap_value:+.4f} \u0939\u0948, \u091c\u094b model ke "
                f"raw risk score \u0915\u094b {direction_hi_devanagari}\u0964 "
                "SHAP model ke behaviour ko explain karta hai, "
                "real-world cause prove nahi karta."
            )
        elif uses_hinglish:
            answer = (
                f"{feature_name} ki input value '{input_value}' hai. "
                f"Iska SHAP value {shap_value:+.4f} hai, jo model ke "
                f"raw risk score ko {direction_hi}. "
                "SHAP model ka behaviour explain karta hai, "
                "real-world cause prove nahi karta."
            )
        else:
            answer = (
                f"The input value of {feature_name} is '{input_value}'. "
                f"Its SHAP value is {shap_value:+.4f}, which {direction} "
                "the model's raw risk score. SHAP explains model behavior, "
                "not real-world causation."
            )

    elif asks_reducing:
        selected = negative[:5]
        summary = feature_summary(selected)

        if uses_devanagari:
            answer = (
                "\u0907\u0938 prediction \u092e\u0947\u0902 risk score \u0915\u094b \u0915\u092e \u0915\u0930\u0928\u0947 "
                "\u0935\u093e\u0932\u0947 top features \u0939\u0948\u0902: "
                f"{summary}\u0964 "
                "Negative SHAP values model ke raw risk score ko kam karti hain."
            )
        elif uses_hinglish:
            answer = (
                "Is prediction mein risk score ko kam karne wale "
                f"features hain: {summary}. "
                "Negative SHAP values model ke raw risk score ko reduce karti hain."
            )
        else:
            answer = (
                "Features decreasing the model's raw risk score: "
                + summary
            )

    elif asks_increasing or asks_top_risk:
        selected = positive[:5]
        summary = feature_summary(selected)

        if uses_devanagari:
            answer = (
                "\u0907\u0938 prediction \u092e\u0947\u0902 risk score \u0915\u094b \u092c\u0922\u093c\u093e\u0928\u0947 "
                "\u0935\u093e\u0932\u0947 top features \u0939\u0948\u0902: "
                f"{summary}\u0964 "
                "Positive SHAP values model ke raw risk score ko badhati hain."
            )
        elif uses_hinglish:
            answer = (
                "Is prediction mein risk score badhane wale top "
                f"features hain: {summary}. "
                "Positive SHAP values model ke raw risk score ko increase karti hain."
            )
        else:
            answer = (
                "Top features increasing the model's raw risk score: "
                + summary
            )

    elif asks_overall or asks_summary:
        top_summary = feature_summary(overall_top[:3])
        total_shap = explanation["total_shap_contribution"]

        if uses_devanagari:
            answer = (
                f"\u0907\u0938 prediction \u0915\u093e risk level {risk_level} \u0939\u0948 \u0914\u0930 "
                f"late-delivery \u0915\u0940 probability {probability}% \u0939\u0948\u0964 "
                f"Total SHAP contribution {total_shap:+.4f} \u0939\u0948\u0964 "
                f"\u0938\u092c\u0938\u0947 influential features \u0939\u0948\u0902: {top_summary}\u0964 "
                "SHAP model ke behaviour ko explain karta hai, real-world cause prove nahi karta."
            )
        elif uses_hinglish:
            answer = (
                f"Is prediction ka risk level {risk_level} hai aur "
                f"late-delivery probability {probability}% hai. "
                f"Total SHAP contribution {total_shap:+.4f} hai. "
                f"Sabse influential features hain: {top_summary}. "
                "SHAP model ke behaviour ko explain karta hai, "
                "real-world causation ko nahi."
            )
        else:
            answer = (
                f"This prediction has a {risk_level} risk level and "
                f"a late-delivery probability of {probability}%. "
                f"Total SHAP contribution: {total_shap:+.4f}. "
                f"The most influential features are: {top_summary}. "
                "SHAP explains model behavior, not real-world causation."
            )

    else:
        if uses_devanagari:
            answer = (
                "\u092e\u0948\u0902 prediction \u0915\u093e overall risk, top risk factors, "
                "risk \u0915\u092e \u0915\u0930\u0928\u0947 \u0935\u093e\u0932\u0947 features \u0914\u0930 individual feature "
                "\u0915\u093e SHAP impact explain \u0915\u0930 \u0938\u0915\u0924\u093e \u0939\u0942\u0901\u0964"
            )
        elif uses_hinglish:
            answer = (
                "Main prediction ka overall risk, top risk factors, "
                "risk kam karne wale features aur individual feature "
                "ka SHAP impact explain kar sakta hoon."
            )
        else:
            answer = (
                "I can explain the overall risk, top risk factors, "
                "risk-reducing features and individual feature contributions."
            )

    # Gemini generates a natural-language explanation grounded in actual SHAP data.
    # If Gemini is unavailable or its free quota is exhausted, retain the
    # deterministic answer prepared above.
    assistant_source = "Individual SHAP explanation (deterministic fallback)"

    api_key = os.getenv("GEMINI_API_KEY")
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")

    disable_gemini = os.getenv("CARGO_KARMA_DISABLE_GEMINI", "").strip() == "1"

    if api_key and not disable_gemini:
        try:
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=20_000,
                    retry_options=types.HttpRetryOptions(attempts=1)
                )
            )

            context = {
                "prediction_id": explanation["prediction_id"],
                "risk_level": explanation["risk_level"],
                "late_delivery_probability_percent": explanation["calculated_probability"],
                "base_value": explanation["base_value"],
                "total_shap_contribution": explanation["total_shap_contribution"],
                "explanation_scale": explanation["explanation_scale"],
                "features": features
            }

            prompt = f"""
You are Cargo Karma's machine-learning explanation assistant.

Answer the user's question using ONLY the prediction context supplied below.

STRICT RULES:
1. Treat the supplied feature values, SHAP values, risk level and probability as authoritative.
2. Never invent, modify, estimate or recalculate prediction values or SHAP contributions.
3. A positive SHAP value increases the model's raw risk score.
4. A negative SHAP value decreases the model's raw risk score.
5. SHAP values are in raw model margin (log-odds), NOT percentage-point changes in probability.
6. Explain that SHAP describes model behavior, not real-world causation.
7. If asked about a feature, find its exact feature name in the supplied list and explain its actual input value and contribution.
8. Explain common feature names in simple language. If a feature's meaning is unclear, say so rather than guessing.
9. Do not claim that a feature caused a real-world delivery delay.
10. Keep the answer clear, friendly and concise (normally 2-5 sentences).
11. Automatically detect the language and writing style of the user's question.
12. If the user writes Hindi using English/Roman letters, reply in natural Hinglish using Roman letters.
13. If the user writes in English, reply in English.
14. If the user writes Hindi in Devanagari script, reply in Hindi using Devanagari.
15. If the user explicitly requests a language, follow that language.
16. For mixed-language questions, use the dominant language and writing style.
17. Do not unnecessarily switch scripts or languages in your response.

PREDICTION CONTEXT:
{json.dumps(context, indent=2, default=str)}

USER QUESTION:
{request.message}
"""

            # Make one bounded Gemini request.
            gemini_start = time.perf_counter()
            response = client.models.generate_content(
                model=gemini_model,
                contents=prompt
            )
            gemini_elapsed = time.perf_counter() - gemini_start
            print(f"[Assistant Timing] Gemini API: {gemini_elapsed:.2f}s")

            generated_answer = (response.text or "").strip()

            if generated_answer:
                answer = generated_answer
                assistant_source = f"Gemini + Individual SHAP ({gemini_model})"

        except Exception as gemini_error:
            # Do not expose API keys or sensitive error details.
            error_code = getattr(gemini_error, "code", "Unknown")
            error_message = str(getattr(gemini_error, "message", "No details available"))
            api_key = os.getenv("GEMINI_API_KEY", "")

            if api_key:
                error_message = error_message.replace(api_key, "[REDACTED]")

            print(
                "Gemini unavailable; using deterministic SHAP fallback. "
                f"Error type: {type(gemini_error).__name__}; "
                f"HTTP code: {error_code}; "
                f"Details: {error_message[:500]}"
            )

    total_elapsed = time.perf_counter() - endpoint_start
    print(f"[Assistant Timing] Total: {total_elapsed:.2f}s")

    return {
        "success": True,
        "prediction_id": explanation["prediction_id"],
        "question": request.message,
        "answer": answer,
        "risk_level": explanation["risk_level"],
        "probability": explanation["calculated_probability"],
        "source": assistant_source,
        "disclaimer": (
            "SHAP values explain model behavior, not real-world causation. "
            "Positive and negative values represent changes in raw model "
            "margin, not direct percentage-point changes in probability."
        )
    }

# OVERVIEW DASHBOARD SUMMARY API
# ==============================

@app.get("/dashboard/summary")
def get_dashboard_summary():
    conn = None
    try:
        conn = get_db_connection()
        totals = conn.execute(
            """
            SELECT
                COUNT(*) AS total_predictions,
                SUM(CASE WHEN LOWER(COALESCE(risk_level, '')) = 'high risk' THEN 1 ELSE 0 END) AS high_risk_predictions,
                SUM(CASE WHEN LOWER(COALESCE(risk_level, '')) = 'low risk' THEN 1 ELSE 0 END) AS low_risk_predictions,
                AVG(late_delivery_probability) AS average_late_probability
            FROM prediction_history
            """
        ).fetchone()
        recent = conn.execute(
            """
            SELECT id, prediction_time, customer_state, product_category,
                   late_delivery_probability, risk_level, model_name
            FROM prediction_history
            ORDER BY id DESC
            LIMIT 5
            """
        ).fetchall()
        return {
            "success": True,
            "total_predictions": int(totals["total_predictions"] or 0),
            "high_risk_predictions": int(totals["high_risk_predictions"] or 0),
            "low_risk_predictions": int(totals["low_risk_predictions"] or 0),
            "average_late_probability": round(float(totals["average_late_probability"] or 0), 2),
            "recent_predictions": [dict(row) for row in recent],
            "data_source": "Cargo Karma saved prediction history"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if conn is not None:
            conn.close()
