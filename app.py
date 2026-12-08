
import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import date
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Page configuration
st.set_page_config(
    page_title="AI Finance Assistant",
    page_icon="💰",
    layout="wide"
)

st.title("💰 AI-Powered Finance Assistant")
st.write("Manage your income, expenses and monthly budget.")

# Machine Learning training data
training_data = {
    "description": [
        "grocery vegetables supermarket",
        "milk bread fruits",
        "restaurant lunch dinner",
        "pizza coffee food",
        "uber taxi bus fuel",
        "petrol parking train",
        "electricity water internet bill",
        "mobile recharge phone bill",
        "doctor medicine pharmacy",
        "hospital medical checkup",
        "movie music entertainment",
        "games concert tickets",
        "clothes shoes shopping",
        "online shopping electronics",
        "school college books",
        "salary monthly wages",
        "freelance business payment",
        "house rent apartment"
    ],
    "category": [
        "Groceries", "Groceries",
        "Food", "Food",
        "Transport", "Transport",
        "Utilities", "Utilities",
        "Healthcare", "Healthcare",
        "Entertainment", "Entertainment",
        "Shopping", "Shopping",
        "Education", "Income",
        "Income", "Housing"
    ]
}

model = Pipeline([
    ("vectorizer", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(
    training_data["description"],
    training_data["category"]
)

# Session state
if "transactions" not in st.session_state:
    st.session_state.transactions = pd.DataFrame(
        columns=["Date", "Description", "Type", "Category", "Amount"]
    )

if "budget" not in st.session_state:
    st.session_state.budget = 15000.0

# Sidebar
st.sidebar.title("Finance Assistant")
st.sidebar.write("Personal Finance Dashboard")

budget = st.sidebar.number_input(
    "Monthly Budget (₹)",
    min_value=0.0,
    value=float(st.session_state.budget),
    step=500.0
)

st.session_state.budget = budget

# Navigation
menu = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Add Transaction", "Transactions", "Budget & Insights"]
)

df = st.session_state.transactions.copy()

today = date.today()

if not df.empty:
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    current_month = df[
        pd.to_datetime(df["Date"]).dt.to_period("M")
        == pd.Period(today, freq="M")
    ]
else:
    current_month = df

income = current_month.loc[
    current_month["Type"] == "Income", "Amount"
].sum() if not current_month.empty else 0

expenses = current_month.loc[
    current_month["Type"] == "Expense", "Amount"
].sum() if not current_month.empty else 0

savings = income - expenses

# Dashboard
if menu == "Dashboard":

    st.header("Financial Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Monthly Income", f"₹{income:,.2f}")
    col2.metric("Monthly Expenses", f"₹{expenses:,.2f}")
    col3.metric("Estimated Savings", f"₹{savings:,.2f}")
    col4.metric(
        "Budget Used",
        f"{expenses / budget * 100:.1f}%" if budget else "N/A"
    )

    st.divider()

    st.subheader("Expense Analysis")

    if df.empty:
        st.info("Add transactions to view your financial dashboard.")
    else:
        expense_df = df[df["Type"] == "Expense"]

        if not expense_df.empty:

            category_data = expense_df.groupby(
                "Category"
            )["Amount"].sum().reset_index()

            col1, col2 = st.columns(2)

            with col1:
                fig = px.pie(
                    category_data,
                    names="Category",
                    values="Amount",
                    title="Expenses by Category",
                    hole=0.4
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                fig = px.bar(
                    category_data,
                    x="Category",
                    y="Amount",
                    title="Category-wise Spending"
                )
                st.plotly_chart(fig, use_container_width=True)

# Add Transaction
elif menu == "Add Transaction":

    st.header("Add New Transaction")

    with st.form("transaction_form"):

        transaction_date = st.date_input("Transaction Date", today)

        transaction_type = st.selectbox(
            "Transaction Type",
            ["Income", "Expense"]
        )

        description = st.text_input(
            "Description",
            placeholder="Example: Grocery shopping"
        )

        amount = st.number_input(
            "Amount (₹)",
            min_value=1.0,
            step=100.0
        )

        if description.strip():
            predicted_category = model.predict([description])[0]
        else:
            predicted_category = "Other"

        st.write(
            f"AI Suggested Category: **{predicted_category}**"
        )

        categories = [
            "Groceries", "Food", "Transport", "Utilities",
            "Healthcare", "Entertainment", "Shopping",
            "Education", "Income", "Housing", "Other"
        ]

        category = st.selectbox(
            "Select Category",
            categories,
            index=categories.index(predicted_category)
            if predicted_category in categories else 10
        )

        submitted = st.form_submit_button("Save Transaction")

        if submitted:

            if not description.strip():
                st.error("Please enter a description.")

            else:
                new_transaction = pd.DataFrame([{
                    "Date": transaction_date,
                    "Description": description,
                    "Type": transaction_type,
                    "Category": category,
                    "Amount": amount
                }])

                st.session_state.transactions = pd.concat(
                    [st.session_state.transactions, new_transaction],
                    ignore_index=True
                )

                st.success("Transaction added successfully!")

# Transactions
elif menu == "Transactions":

    st.header("Transaction History")

    if df.empty:
        st.info("No transactions available.")

    else:
        st.dataframe(df, use_container_width=True)

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Transactions CSV",
            csv,
            file_name="transactions.csv",
            mime="text/csv"
        )

        if st.button("Clear All Transactions"):
            st.session_state.transactions = pd.DataFrame(
                columns=["Date", "Description", "Type", "Category", "Amount"]
            )
            st.rerun()

# Budget and Insights
elif menu == "Budget & Insights":

    st.header("Budget Management")

    remaining = budget - expenses

    st.metric("Monthly Budget", f"₹{budget:,.2f}")
    st.metric("Amount Spent", f"₹{expenses:,.2f}")
    st.metric("Remaining Budget", f"₹{remaining:,.2f}")

    if budget > 0:
        st.progress(min(expenses / budget, 1.0))

    if budget > 0 and expenses > budget:
        st.error("You have exceeded your monthly budget!")

    elif budget > 0 and expenses >= budget * 0.8:
        st.warning("You have used 80% or more of your budget.")

    else:
        st.success("You are within your monthly budget.")

    st.subheader("Smart Financial Insights")

    if current_month.empty or expenses == 0:
        st.info("Add expenses to generate insights.")

    else:
        expense_data = current_month[
            current_month["Type"] == "Expense"
        ]

        category_totals = expense_data.groupby(
            "Category"
        )["Amount"].sum().sort_values(ascending=False)

        if not category_totals.empty:

            st.write(
                f"Your highest spending category is "
                f"**{category_totals.index[0]}**."
            )

            st.write(
                f"Amount spent: ₹{category_totals.iloc[0]:,.2f}"
            )

        if income > 0:
            savings_rate = savings / income * 100

            st.write(
                f"Your estimated savings rate is "
                f"**{savings_rate:.1f}%**."
            )

st.divider()

st.caption(
    "AI Finance Assistant | Developed by Sravani V | "
    "Educational portfolio project"
)
