import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu


def run_eda_and_hypotheses(train_csv: str = "data/raw/train_base.csv") -> pd.DataFrame:
    df = pd.read_csv(train_csv)
    chi2_c, p_c, _, _ = chi2_contingency(pd.crosstab(df["Complain"], df["Churn"]))
    u_t, p_t = mannwhitneyu(
        df[df["Churn"] == 0]["Tenure"].dropna(),
        df[df["Churn"] == 1]["Tenure"].dropna()
    )
    u_cb, p_cb = mannwhitneyu(
        df[df["Churn"] == 0]["CashbackAmount"],
        df[df["Churn"] == 1]["CashbackAmount"]
    )
    r_co = df[["CouponUsed", "OrderCount"]].dropna().corr().iloc[0, 1]
    chi2_m, p_m, _, _ = chi2_contingency(pd.crosstab(df["MaritalStatus"], df["Churn"]))

    print(f"H1 Complain: chi2={chi2_c:.2f}, p={p_c:.2e}")
    print(f"H2 Tenure: U={u_t:.1f}, p={p_t:.2e}")
    print(f"H3 Cashback: U={u_cb:.1f}, p={p_cb:.2e}, r(Coupon,Order)={r_co:.3f}")
    print(f"H4 MaritalStatus: chi2={chi2_m:.2f}, p={p_m:.2e}")
    return df.describe(include="all").T


if __name__ == "__main__":
    run_eda_and_hypotheses()