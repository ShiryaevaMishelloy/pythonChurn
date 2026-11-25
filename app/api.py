from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
from src.process_batch import load_active_model
from src.quality_storage import connect_db

app = FastAPI(title="E-Commerce Churn Prediction API")


class ClientProfile(BaseModel):
    CustomerID: int = Field(gt=0)
    Tenure: float = Field(ge=0, le=60)
    PreferredLoginDevice: str = "Mobile Phone"
    CityTier: int = Field(ge=1, le=3)
    WarehouseToHome: float = Field(ge=5, le=50)
    PreferredPaymentMode: str = "Debit Card"
    Gender: str = "Male"
    HourSpendOnApp: float = Field(ge=0, le=5)
    NumberOfDeviceRegistered: int = Field(ge=1, le=6)
    PreferedOrderCat: str = "Laptop & Accessory"
    SatisfactionScore: int = Field(ge=1, le=5)
    MaritalStatus: str = "Single"
    NumberOfAddress: int = Field(ge=1, le=15)
    Complain: int = Field(ge=0, le=1)
    OrderAmountHikeFromlastYear: float = Field(ge=10, le=30)
    CouponUsed: float = Field(ge=0, le=20)
    OrderCount: float = Field(ge=1, le=20)
    DaySinceLastOrder: float = Field(ge=0, le=35)
    CashbackAmount: float = Field(ge=0, le=500)


@app.get("/health")
def health():
    _, info = load_active_model()
    return {"status": "ok", "model_version": info["version"]}


@app.post("/predict")
def predict(client: ClientProfile):
    model, info = load_active_model()
    proba = float(model.predict_proba(pd.DataFrame([client.model_dump()]))[0, 1])
    return {
        "CustomerID": client.CustomerID,
        "probability": round(proba, 3),
        "at_risk": bool(proba >= info["threshold"]),
        "model_version": info["version"],
    }


@app.get("/metrics")
def latest_metrics():
    con = connect_db()
    df = pd.read_sql("SELECT * FROM metrics_history", con)
    last_b = df["batch"].max()
    return {"batch": last_b, **df[df["batch"] == last_b].set_index("metric")["value"].to_dict()}