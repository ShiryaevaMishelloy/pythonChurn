import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_NUM = [
    "Tenure", "WarehouseToHome", "HourSpendOnApp", "OrderAmountHikeFromlastYear",
    "CouponUsed", "OrderCount", "DaySinceLastOrder", "CashbackAmount",
    "NumberOfDeviceRegistered", "SatisfactionScore", "NumberOfAddress", "Complain", "CityTier"
]
NEW_NUM = [
    "avg_cashback_per_order", "coupon_usage_ratio", "complaint_dissatisfaction_index",
    "inactivity_ratio", "estimated_monthly_spending"
]
BASE_CAT = ["PreferredLoginDevice", "PreferredPaymentMode", "Gender", "PreferedOrderCat", "MaritalStatus"]
NEW_CAT = ["tenure_group"]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, add_new_features: bool = True):
        self.add_new_features = add_new_features
        self.num_medians_ = {}
        self.cat_modes_ = {}

    @staticmethod
    def clean_base(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["PreferredLoginDevice"] = df["PreferredLoginDevice"].replace({"Phone": "Mobile Phone"})
        df["PreferredPaymentMode"] = df["PreferredPaymentMode"].replace({"CC": "Credit Card", "COD": "Cash on Delivery"})
        df["PreferedOrderCat"] = df["PreferedOrderCat"].replace({"Mobile": "Mobile Phone"})
        df["Tenure"] = df["Tenure"].clip(lower=0.0, upper=60.0)
        df["WarehouseToHome"] = df["WarehouseToHome"].clip(lower=5.0, upper=50.0)
        df["DaySinceLastOrder"] = df["DaySinceLastOrder"].clip(lower=0.0, upper=35.0)
        df["NumberOfAddress"] = df["NumberOfAddress"].clip(lower=1, upper=15)
        return df

    def fit(self, X: pd.DataFrame, y=None):
        df = self.clean_base(X)
        for c in BASE_NUM:
            self.num_medians_[c] = float(df[c].median())
        for c in BASE_CAT:
            self.cat_modes_[c] = str(df[c].mode()[0])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self.clean_base(X)
        for c, med in self.num_medians_.items():
            df[c] = df[c].fillna(med)
        for c, mod in self.cat_modes_.items():
            df[c] = df[c].fillna(mod)
        df["CouponUsed"] = np.minimum(df["CouponUsed"], df["OrderCount"])
        if self.add_new_features:
            df["avg_cashback_per_order"] = (df["CashbackAmount"] / np.maximum(1.0, df["OrderCount"])).round(2)
            df["tenure_group"] = pd.cut(
                df["Tenure"],
                bins=[-1, 1, 6, 15, 100],
                labels=["New_0_1m", "Onboarding_2_6m", "Regular_7_15m", "Loyal_15m_plus"]
            ).astype(str)
            df["coupon_usage_ratio"] = np.minimum(1.0, df["CouponUsed"] / np.maximum(1.0, df["OrderCount"])).round(3)
            df["complaint_dissatisfaction_index"] = df["Complain"] * df["SatisfactionScore"]
            df["inactivity_ratio"] = (df["DaySinceLastOrder"] / (df["Tenure"] + 1.0)).round(3)
            df["estimated_monthly_spending"] = (df["OrderCount"] * df["OrderAmountHikeFromlastYear"]).round(2)
        return df


def clip_extremes(df: pd.DataFrame, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.DataFrame:
    """Ограничивает выбросы числовых признаков по квантилям, чтобы снизить шум при дрейфе."""
    out = df.copy()
    for col in ["CashbackAmount", "DaySinceLastOrder", "Tenure", "OrderCount"]:
        if col in out.columns:
            s = pd.to_numeric(out[col], errors="coerce")
            valid = s.dropna()
            if not valid.empty:
                low, high = np.percentile(valid, [lower_q * 100, upper_q * 100])
                out[col] = s.clip(lower=float(low), upper=float(high))
    return out


def compute_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Считает PSI между эталонной и текущей выборкой."""
    e_c = pd.to_numeric(expected, errors="coerce").dropna()
    a_c = pd.to_numeric(actual, errors="coerce").dropna()
    if e_c.empty or a_c.empty:
        return 0.0
    bp = np.unique(np.percentile(e_c, np.linspace(0, 100, bins + 1)))
    if len(bp) < 2:
        return 0.0
    exp_p = np.clip(np.histogram(e_c, bp)[0] / len(e_c), 1e-4, 1.0)
    act_p = np.clip(np.histogram(a_c, bp)[0] / len(a_c), 1e-4, 1.0)
    return float(np.sum((exp_p - act_p) * np.log(exp_p / act_p)))


def make_pipeline(model, use_new_features: bool = True) -> Pipeline:
    num_c = BASE_NUM + NEW_NUM if use_new_features else BASE_NUM
    cat_c = BASE_CAT + NEW_CAT if use_new_features else BASE_CAT
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_c),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_c)
    ])
    return Pipeline([
        ("fe", ChurnFeatureEngineer(add_new_features=use_new_features)),
        ("prep", prep),
        ("model", model)
    ])