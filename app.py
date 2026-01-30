import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import joblib
import base64

# ---------------- BACKGROUND IMAGE ---------------- #

def set_bg_image(image_path):
    with open(image_path, "rb") as img:
        encoded = base64.b64encode(img.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: linear-gradient(rgba(0,0,0,0.6), rgba(0,0,0,0.6)),
                        url("data:image/jpg;base64,{encoded}");
            background-size: cover;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_bg_image("b.png")

# ---------------- LOAD MODELS ---------------- #

model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
accuracies = joblib.load("accuracies.pkl")

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(page_title="Stock Price Prediction System", layout="wide")

st.title("📈 Stock Price Prediction System")
st.subheader("Upload Yesterday’s Stock Excel/CSV & Predict Tomorrow")
st.markdown("---")

# ---------------- FILE UPLOAD ---------------- #

uploaded_file = st.file_uploader("📂 Upload Stock File (CSV / Excel)", type=["csv", "xlsx"])

if uploaded_file is not None:

    # ✅ Load File
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.success("✅ File Uploaded Successfully!")
    st.dataframe(df.head())

    # ---------------- COLUMN CLEANING ---------------- #

    df.columns = df.columns.str.strip()

    rename_map = {}
    for col in df.columns:
        if col.lower() == "open":
            rename_map[col] = "Open"
        elif col.lower() == "high":
            rename_map[col] = "High"
        elif col.lower() == "low":
            rename_map[col] = "Low"
        elif col.lower() in ["close", "closing", "adj close"]:
            rename_map[col] = "Close"
        elif col.lower() in ["volume", "vol"]:
            rename_map[col] = "Volume"

    df = df.rename(columns=rename_map)

    required_cols = ["Open", "High", "Low", "Close", "Volume"]

    for col in required_cols:
        if col not in df.columns:
            st.error(f"❌ '{col}' column not found in file.")
            st.stop()

    # ✅ Force numeric conversion
    for col in required_cols:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(",", "")
            .str.replace("₹", "")
            .str.replace("$", "")
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required_cols)

    if df.empty:
        st.error("❌ No valid numeric data found after cleaning.")
        st.stop()

    # ---------------- DATE HANDLING ---------------- #

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.sort_values("Date")
    else:
        df["Date"] = range(len(df))

    # ---------------- FEATURE ENGINEERING ---------------- #

    if len(df) < 10:
        st.warning("⚠️ Minimum 10 rows required for trend analysis.")
        st.stop()

    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA10"] = df["Close"].rolling(10).mean()
    df["Daily_Change"] = df["Close"].diff()
    df["Daily_Return"] = df["Close"].pct_change() * 100
    df["Cumulative_Return"] = (1 + df["Daily_Return"] / 100).cumprod()

    # ---------------- 🔟 AUTOMATIC STOCK TREND GRAPHS ---------------- #

    st.markdown("---")
    st.subheader("📊 Automatic Stock Trend Analysis (10 Graphs)")

    fig1 = px.line(df, x="Date", y="Close", title="1️⃣ Close Price Trend")
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.bar(df, x="Date", y="Volume", title="2️⃣ Volume Traded")
    st.plotly_chart(fig2, use_container_width=True)

    up_days = (df["Daily_Change"] > 0).sum()
    down_days = (df["Daily_Change"] <= 0).sum()

    fig3 = px.pie(values=[up_days, down_days], names=["Up Days", "Down Days"],
                  title="3️⃣ Market Sentiment")
    st.plotly_chart(fig3, use_container_width=True)

    fig4 = px.box(df, y="Close", title="4️⃣ Close Price Outliers")
    st.plotly_chart(fig4, use_container_width=True)

    fig5 = px.histogram(df, x="Close", title="5️⃣ Close Price Distribution")
    st.plotly_chart(fig5, use_container_width=True)

    corr = df[required_cols].corr()
    fig6 = px.imshow(corr, text_auto=True, title="6️⃣ Feature Correlation Heatmap")
    st.plotly_chart(fig6, use_container_width=True)

    fig7 = px.scatter(df, x="Volume", y="Close", title="7️⃣ Volume vs Close")
    st.plotly_chart(fig7, use_container_width=True)

    fig8 = px.area(df, x="Date", y=["MA5", "MA10"], title="8️⃣ Moving Averages")
    st.plotly_chart(fig8, use_container_width=True)

    fig9 = px.bar(df, x="Date", y="Daily_Change", title="9️⃣ Daily Price Change")
    st.plotly_chart(fig9, use_container_width=True)

    fig10 = px.histogram(df, x="Daily_Return", title="🔟 Daily Return (%)")
    st.plotly_chart(fig10, use_container_width=True)

    # ---------------- LAST DAY DATA ---------------- #

    last_row = df.iloc[-1]

    open_p = float(last_row["Open"])
    high_p = float(last_row["High"])
    low_p = float(last_row["Low"])
    close_p = float(last_row["Close"])
    volume = float(last_row["Volume"])

    st.markdown("### ✅ Yesterday’s Stock Data Used")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Open", open_p)
    c2.metric("High", high_p)
    c3.metric("Low", low_p)
    c4.metric("Close", close_p)
    c5.metric("Volume", volume)

    # ---------------- PREDICTION ---------------- #

    new_data = np.array([[open_p, high_p, low_p, close_p, volume]])
    new_data_scaled = scaler.transform(new_data)

    if st.button("🔮 Predict Tomorrow"):

        prediction = model.predict(new_data_scaled)[0]

        st.markdown("---")
        st.subheader("📊 Final Prediction Result")

        if prediction == 1:
            st.success("📈 Tomorrow's Stock Price is Likely to GO UP")
        else:
            st.error("📉 Tomorrow's Stock Price is Likely to GO DOWN")

        best_model_name = max(accuracies, key=accuracies.get)

        st.subheader("🏆 Best Model Selected Automatically")
        st.success(f"{best_model_name} → {round(accuracies[best_model_name]*100, 2)}% Accuracy")

        acc_df = pd.DataFrame({
            "Model": list(accuracies.keys()),
            "Accuracy (%)": [round(v * 100, 2) for v in accuracies.values()]
        })

        st.subheader("📋 Accuracy of All Models")
        st.dataframe(acc_df, use_container_width=True)

        fig = px.bar(acc_df, x="Model", y="Accuracy (%)", text="Accuracy (%)")
        st.plotly_chart(fig, use_container_width=True)


# ---------------- DISCLAIMER ---------------- #

st.markdown("""
---
### ⚠️ Disclaimer

This Stock Price Prediction System is developed strictly for **educational and research purposes only**.  
All predictions generated by this application are based on historical data and machine learning models.

**The developer shall not be held responsible for any financial loss or trading decisions made using this system.**
---

🚀 Powered by Machine Learning + Streamlit
""")
