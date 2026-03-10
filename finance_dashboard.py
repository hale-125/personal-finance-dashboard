import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

st.title("Personal Finance Dashboard")

# Load dataset
df = pd.read_csv("transactions.csv")
st.sidebar.header("Filters")

category_filter = st.sidebar.selectbox(
    "Select Category",
    ["All"] + list(df["category"].unique())
)

if category_filter != "All":
    df = df[df["category"] == category_filter]

st.sidebar.header("Add New Transaction")

date = st.sidebar.date_input("Date")
category = st.sidebar.selectbox("Category", ["Food", "Transport", "Shopping", "Bills", "Other"])
amount = st.sidebar.number_input("Amount", min_value=0)
description = st.sidebar.text_input("Description")

if st.sidebar.button("Add Transaction"):
    new_row = {
        "date": date,
        "category": category,
        "amount": amount,
        "description": description
    }

    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    st.success("Transaction Added!")

# Show dataset
st.subheader("Transaction Data")
st.write(df)

st.subheader("Total Spending")

total_spending = df["amount"].sum()

st.metric("Total Money Spent", f"₹{total_spending}")
st.subheader("Spending by Category")

category_spending = df.groupby("category")["amount"].sum()

st.bar_chart(category_spending)
df["date"] = pd.to_datetime(df["date"])

daily_spending = df.groupby("date")["amount"].sum()

st.subheader("Daily Spending Trend")

st.line_chart(daily_spending)
st.subheader("Spending Clusters")

X = df[["amount"]]

kmeans = KMeans(n_clusters=3, random_state=0)

df["cluster"] = kmeans.fit_predict(X)

st.write(df[["amount", "cluster"]])
st.subheader("Cluster Visualization")

fig, ax = plt.subplots()

ax.scatter(df.index, df["amount"], c=df["cluster"])

ax.set_xlabel("Transaction Number")
ax.set_ylabel("Amount")

st.pyplot(fig)
st.subheader("Top Spending Category")

category_spending = df.groupby("category")["amount"].sum()

top_category = category_spending.idxmax()

st.write("You spend the most on:", top_category)
st.subheader("Unusual Transactions")

threshold = df["amount"].mean() + 2 * df["amount"].std()

unusual = df[df["amount"] > threshold]

st.write(unusual)
st.subheader("Top 5 Largest Expenses")

top_expenses = df.sort_values(by="amount", ascending=False).head(5)

st.write(top_expenses)
uploaded_file = st.file_uploader("Upload your transaction CSV")

if uploaded_file:
    df = pd.read_csv(uploaded_file)

category_spending = df.groupby("category")["amount"].sum()
top_category = category_spending.idxmax()
top_amount = category_spending.max()
st.subheader("AI Spending Advisor")

advice = []

# Suggestion based on highest spending category
advice.append(f"You spend the most on {top_category} (₹{top_amount}). Consider setting a budget for this category.")

# Detect large transactions
threshold = df["amount"].mean() + 2 * df["amount"].std()
large_transactions = df[df["amount"] > threshold]

if not large_transactions.empty:
    advice.append("You have some unusually large transactions. Review them to see if they were necessary.")

# Suggest reducing frequent spending
avg_spend = df["amount"].mean()
if avg_spend > 1000:
    advice.append("Your average transaction amount is quite high. Try reducing discretionary spending.")

# Display suggestions
for tip in advice:
    st.write("💡", tip)