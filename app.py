import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="ML Project", page_icon="🤖")
st.title("Our Machine Learning Project")

CURRENT_YEAR = 2026
CAT_FEATURES = ["manufacturer", "model", "condition", "cylinders", "fuel", "title_status",
                "transmission", "drive", "type", "paint_color", "state"]


@st.cache_resource
def load(path):
    return joblib.load(path)


def clean_text(text):  # same function used in Part C
    return re.sub(r"[^a-z0-9\s]", "", str(text).lower()).strip()


tab1, tab2, tab3 = st.tabs(["🚗 Car Price", "🍎 Fruit Classifier", "📩 Spam Detector"])

#                    Part A
with tab1:
    st.subheader("Predict a used car price")
    try:
        car = load("car_models.pkl")
    except FileNotFoundError:
        st.warning("car_models.pkl not found. Run the save cell at the end of Part A.")
    else:
        pre = car["preprocessor"]
        options = dict(zip(CAT_FEATURES, pre.named_transformers_["cat"].categories_))

        col1, col2 = st.columns(2)
        year = col1.number_input("Year", 1990, CURRENT_YEAR, 2015)
        odometer = col2.number_input("Odometer (miles)", 100, 300000, 80000, step=1000)

        values = {}
        for i, name in enumerate(CAT_FEATURES):
            box = col1 if i % 2 == 0 else col2
            label = "Car model" if name == "model" else name.replace("_", " ").title()
            values[name] = box.selectbox(label, [str(o) for o in options[name]])

        algos = [k for k in car if k != "preprocessor"]
        algo = st.selectbox("Algorithm", algos, key="car_algo")

        if st.button("Predict price"):
            row = pd.DataFrame([{"age": CURRENT_YEAR - year, "odometer": odometer, **values}])
            price = np.expm1(car[algo].predict(pre.transform(row)))[0]
            st.success(f"Estimated price: ${price:,.0f}")

#                          Part B
with tab2:
    st.subheader("Apple / Banana / Strawberry")
    try:
        fruit = load("fruit_models.pkl")
    except FileNotFoundError:
        st.warning("fruit_models.pkl not found. Run the save cell at the end of Part B.")
    else:
        algos = {"Logistic Regression": "lr", "KNN": "knn", "Ensemble": "ensemble", "K-Means": "kmeans"}
        algo = st.selectbox("Algorithm", list(algos), key="fruit_algo")
        file = st.file_uploader("Upload a fruit image", type=["jpg", "jpeg", "png"])

        if file:
            img = Image.open(file).convert("RGB")
            st.image(img, width=200)

            x = np.array(img.resize((32, 32)), dtype=np.float32).ravel() / 255.0
            x_pca = fruit["pca"].transform([x])

            if algo == "K-Means":
                cluster = int(fruit["kmeans"].predict(x_pca.astype(np.float32))[0])
                label = fruit["cluster_mapping"].get(cluster, "Unknown")
                st.success(f"Prediction: {label}")
            else:
                model = fruit[algos[algo]]
                x_scaled = fruit["scaler"].transform(x_pca)
                st.success(f"Prediction: {model.predict(x_scaled)[0]}")
                st.bar_chart(pd.Series(model.predict_proba(x_scaled)[0], index=model.classes_))

#                            Part C
with tab3:
    st.subheader("Is this SMS spam ")
    try:
        spam = load("spam_models.pkl")
    except FileNotFoundError:
        st.warning("spam_models.pkl not found. Run the save cell at the end of Part C.")
    else:
        algos = {"Logistic Regression": "lr", "Linear SVM": "svm", "Voting Ensemble": "ens"}
        algo = st.selectbox("Algorithm", list(algos), key="spam_algo")
        text = st.text_area("Type a message", "Congratulations! You won a free prize, call now")

        if st.button("Check message"):
            X = spam["vectorizer"].transform([clean_text(text)])
            pred = spam[algos[algo]].predict(X)[0]
            if pred == 1:
                st.error("🚨 SPAM")
            else:
                st.success("✅ HAM (normal message)")
            if algo == "Logistic Regression":
                st.write(f"Spam probability: {spam['lr'].predict_proba(X)[0][1]:.1%}")