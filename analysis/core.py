"""Transparent financial metrics and exploratory analysis."""
from __future__ import annotations
from io import BytesIO
import numpy as np
import pandas as pd

REQUIRED = {"date", "description", "amount", "category", "type"}
VALID_TYPES = {"income", "expense"}

def clean_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    df = df[["date", "description", "amount", "category", "type"] + [c for c in df.columns if c not in REQUIRED]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed", dayfirst=False)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["type"] = df["type"].astype(str).str.strip().str.lower()
    df["category"] = df["category"].astype(str).str.strip()
    df["description"] = df["description"].astype(str).str.strip()
    bad = df["date"].isna() | df["amount"].isna() | ~np.isfinite(df["amount"]) | (df["amount"] <= 0) | ~df["type"].isin(VALID_TYPES) | df["category"].isin(["", "nan"]) | df["description"].isin(["", "nan"])
    if bad.any() or df.empty:
        raise ValueError(f"{int(bad.sum())} invalid row(s), or empty input. Require valid dates, positive amounts, income/expense types and descriptions/categories.")
    return df.sort_values("date", kind="stable").reset_index(drop=True)

def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["month"] = work["date"].dt.to_period("M").dt.to_timestamp()
    pivot = work.pivot_table(index="month", columns="type", values="amount", aggfunc="sum", fill_value=0)
    for col in ("income", "expense"):
        if col not in pivot:
            pivot[col] = 0.0
    if pivot.empty:
        return pd.DataFrame(columns=["month", "income", "expense", "net_cash_flow", "savings_rate_pct", "expense_mom_pct"])
    pivot = pivot.reindex(pd.date_range(pivot.index.min(), pivot.index.max(), freq="MS"), fill_value=0.0)
    pivot.index.name = "month"
    pivot["net_cash_flow"] = pivot["income"] - pivot["expense"]
    pivot["savings_rate_pct"] = np.where(pivot["income"] > 0, 100 * pivot["net_cash_flow"] / pivot["income"], np.nan)
    prev = pivot["expense"].shift(1)
    pivot["expense_mom_pct"] = np.where(prev > 0, 100 * (pivot["expense"] - prev) / prev, np.nan)
    return pivot.reset_index()

def kpis(df: pd.DataFrame) -> dict:
    inc = float(df.loc[df.type == "income", "amount"].sum())
    exp = float(df.loc[df.type == "expense", "amount"].sum())
    return {"income": inc, "expenditure": exp, "net_cash_flow": inc-exp, "savings_rate_pct": 100*(inc-exp)/inc if inc else np.nan, "transaction_count": len(df), "expense_mean": float(df.loc[df.type == "expense", "amount"].mean()) if (df.type == "expense").any() else 0.0}

def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    result = df.loc[df.type == "expense"].groupby("category", as_index=False)["amount"].sum().sort_values("amount", ascending=False)
    total = result.amount.sum()
    result["share_pct"] = result.amount / total * 100 if total else 0.0
    return result.reset_index(drop=True)

def budget_variance(df: pd.DataFrame, budgets: pd.DataFrame) -> pd.DataFrame:
    if not {"category", "monthly_budget"}.issubset(budgets.columns):
        raise ValueError("Budget file needs category,monthly_budget columns.")
    b = budgets[["category", "monthly_budget"]].copy()
    b["monthly_budget"] = pd.to_numeric(b["monthly_budget"], errors="coerce")
    if b["monthly_budget"].isna().any() or (~np.isfinite(b["monthly_budget"])).any() or (b["monthly_budget"] < 0).any() or b["category"].duplicated().any():
        raise ValueError("Budgets must be finite, non-negative and categories unique.")
    months = df["date"].dt.to_period("M").nunique()
    actual = category_summary(df)[["category", "amount"]].rename(columns={"amount": "actual"})
    out = b.merge(actual, how="outer", on="category")
    out["actual"] = out["actual"].fillna(0)
    out["planned"] = out["monthly_budget"] * months
    out["variance"] = out["actual"] - out["planned"]
    out["variance_pct"] = np.where(out["planned"] > 0, 100 * out["variance"] / out["planned"], np.nan)
    return out.sort_values("variance", ascending=False).reset_index(drop=True)

def flag_outliers(df: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
    exp = df.loc[df.type == "expense", "amount"]
    out = df.copy()
    out["z_score"] = np.nan
    out["unusual_transaction"] = False
    if exp.empty:
        return out
    mean, std = exp.mean(), exp.std(ddof=0)
    z = pd.Series(0.0, index=exp.index) if std == 0 else (exp - mean) / std
    q1, q3 = exp.quantile([.25, .75])
    upper = q3 + 1.5 * (q3 - q1)
    out.loc[exp.index, "z_score"] = z
    out.loc[exp.index, "unusual_transaction"] = (z.abs() >= threshold) | (exp > upper)
    return out

def financial_insights(df: pd.DataFrame, budgets: pd.DataFrame | None = None) -> list[str]:
    metrics = kpis(df)
    statements = []
    if metrics["income"] > 0:
        statements.append(f"Savings rate: {metrics['savings_rate_pct']:.1f}% of recorded income; net cash flow is {metrics['net_cash_flow']:,.0f}.")
    else:
        statements.append("Income not recorded; savings rate cannot be interpreted.")
    cats = category_summary(df)
    if not cats.empty:
        lead = cats.iloc[0]
        statements.append(f"{lead.category} accounts for {lead.share_pct:.1f}% of expenditure, the largest category share.")
    months = monthly_summary(df)
    if len(months) > 1 and pd.notna(months.iloc[-1].expense_mom_pct):
        statements.append(f"Most recent month-on-month expenditure change: {months.iloc[-1].expense_mom_pct:+.1f}%.")
    flags = flag_outliers(df)
    statements.append(f"{int(flags.unusual_transaction.sum())} expense transaction(s) flagged for review; these are not proof of fraud.")
    if budgets is not None:
        v = budget_variance(df, budgets)
        over = v.loc[v.variance > 0]
        if not over.empty:
            statements.append(f"Largest budget overrun: {over.iloc[0].category} by {over.iloc[0].variance:,.0f} over the selected period.")
    return statements

def excel_report(df: pd.DataFrame, budgets: pd.DataFrame | None = None) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Transactions", index=False)
        monthly_summary(df).to_excel(writer, sheet_name="Monthly trends", index=False)
        category_summary(df).to_excel(writer, sheet_name="Category analysis", index=False)
        flag_outliers(df).to_excel(writer, sheet_name="Outlier review", index=False)
        if budgets is not None:
            budget_variance(df, budgets).to_excel(writer, sheet_name="Budget variance", index=False)
    return output.getvalue()
