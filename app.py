"""Financial expenditure analysis dashboard."""
import pandas as pd
import plotly.express as px
import streamlit as st
from analysis.core import (clean_transactions, kpis, monthly_summary,
    category_summary, budget_variance, flag_outliers, financial_insights, excel_report)

st.set_page_config(page_title="Financial Expenditure Analysis", page_icon="📊", layout="wide")
st.title("Financial Expenditure Analysis")
st.caption("Household financial performance, expenditure patterns and statistical review")
with st.sidebar:
    st.header("Data")
    upload = st.file_uploader("Transaction CSV", type=["csv"])
    budget_upload = st.file_uploader("Monthly budgets (optional)", type=["csv"])
    st.caption("Required: date, description, amount, category, type. Use type=income or expense; amounts must be positive.")
try:
    raw = pd.read_csv(upload if upload else "data/sample_transactions.csv")
    df = clean_transactions(raw)
    budgets = pd.read_csv(budget_upload if budget_upload else "data/sample_budgets.csv")
    if not budget_upload and upload:
        budgets = None
    date_min, date_max = df.date.min().date(), df.date.max().date()
    selected = st.date_input("Analysis date range", (date_min, date_max), min_value=date_min, max_value=date_max)
    if not isinstance(selected, tuple) or len(selected) != 2:
        st.info("Select both dates to view analysis."); st.stop()
    df = df.loc[df.date.dt.date.between(selected[0], selected[1])].copy()
    if df.empty:
        st.warning("No transactions in the selected date range."); st.stop()
    metrics = kpis(df)
    cols = st.columns(4)
    for col, (name, val, suffix) in zip(cols, [
        ("Recorded income", metrics["income"], ""),
        ("Expenditure", metrics["expenditure"], ""),
        ("Net cash flow", metrics["net_cash_flow"], ""),
        ("Savings rate", metrics["savings_rate_pct"], "%")]):
        col.metric(name, f"{val:,.1f}{suffix}" if pd.notna(val) else "N/A")
    st.caption("Values use input currency units (sample data uses INR). Savings rate is undefined without income.")
    trends = monthly_summary(df)
    categories = category_summary(df)
    a, b = st.columns(2)
    with a:
        st.subheader("Monthly income and expenditure")
        monthly_long = trends.melt(id_vars="month", value_vars=["income", "expense"], var_name="Flow", value_name="Amount")
        st.plotly_chart(px.line(monthly_long, x="month", y="Amount", color="Flow", markers=True), use_container_width=True)
    with b:
        st.subheader("Expenditure composition")
        if not categories.empty:
            st.plotly_chart(px.pie(categories, names="category", values="amount", hole=.45), use_container_width=True)
        else:
            st.info("No expense transactions.")
    st.subheader("Monthly trend and growth")
    st.dataframe(trends, hide_index=True, use_container_width=True)
    st.subheader("Budget performance")
    if budgets is None:
        st.info("Upload a monthly budget CSV to compare actual and planned expenditure.")
    else:
        st.dataframe(budget_variance(df, budgets), hide_index=True, use_container_width=True)
        st.caption("Budgets are multiplied by the number of represented calendar months. Partial months are not prorated.")
    st.subheader("Statistical transaction review")
    flagged = flag_outliers(df)
    st.dataframe(flagged.loc[flagged.unusual_transaction, ["date", "description", "category", "amount", "z_score"]], hide_index=True, use_container_width=True)
    st.caption("IQR and Z-score flags are descriptive outliers, not fraud predictions.")
    st.subheader("Key observations")
    for line in financial_insights(df, budgets):
        st.write("• " + line)
    st.download_button("Download analysis workbook", data=excel_report(df, budgets), file_name="financial_expenditure_analysis.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.subheader("Underlying transactions")
    st.dataframe(df, hide_index=True, use_container_width=True)
except (ValueError, KeyError, pd.errors.ParserError, FileNotFoundError) as exc:
    st.error(str(exc))
