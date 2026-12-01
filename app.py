"""Interactive Streamlit interface for the Iris classifier."""

from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.data_loader import FEATURE_COLUMNS, TARGET_NAMES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "best_iris_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"
COMPARISON_PATH = ROOT / "artifacts" / "model_comparison.csv"
CONFUSION_PATH = ROOT / "reports" / "figures" / "confusion_matrix.png"

st.set_page_config(
    page_title="Iris Classifier",
    page_icon="🌸",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title {font-size: 2.35rem; font-weight: 750; margin-bottom: 0.1rem;}
    .sub-title {color: #64748b; font-size: 1rem; margin-bottom: 1.4rem;}
    .result-card {
        padding: 1.25rem 1.4rem; border-radius: 16px;
        background: linear-gradient(120deg, rgba(219,234,254,.65), rgba(240,253,250,.8));
        border: 1px solid rgba(100,116,139,.22);
    }
    .species {font-size: 1.8rem; font-weight: 750; text-transform: capitalize;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">🌸 Iris Flower Classifier</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">اندازه‌های گل را وارد کن تا مدل یادگیری ماشین گونه آن را پیش‌بینی کند.</div>',
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error("مدل آموزش‌دیده پیدا نشد. ابتدا در ترمینال پروژه دستور زیر را اجرا کن:")
    st.code("python -m src.train", language="powershell")
    st.stop()

model = joblib.load(MODEL_PATH)

if METRICS_PATH.exists():
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        metrics = json.load(f)
else:
    metrics = {}

with st.sidebar:
    st.header("🌿 مشخصات گل")
    st.caption("همه اندازه‌ها بر حسب سانتی‌متر هستند.")
    sepal_length = st.number_input("طول کاسبرگ (Sepal length)", 0.1, 10.0, 5.1, 0.1)
    sepal_width = st.number_input("عرض کاسبرگ (Sepal width)", 0.1, 10.0, 3.5, 0.1)
    petal_length = st.number_input("طول گلبرگ (Petal length)", 0.1, 10.0, 1.4, 0.1)
    petal_width = st.number_input("عرض گلبرگ (Petal width)", 0.1, 10.0, 0.2, 0.1)
    predict_clicked = st.button("🔍 تشخیص گونه گل", type="primary", use_container_width=True)
    st.divider()
    st.caption("مدل ذخیره‌شده در پوشه artifacts بارگذاری می‌شود.")

left, right = st.columns([1.25, 1], gap="large")

with left:
    st.subheader("ورودی‌های مدل")
    input_df = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=FEATURE_COLUMNS,
    )
    st.dataframe(
        input_df.rename(
            columns={
                "sepal length (cm)": "طول کاسبرگ",
                "sepal width (cm)": "عرض کاسبرگ",
                "petal length (cm)": "طول گلبرگ",
                "petal width (cm)": "عرض گلبرگ",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.info("برای نتیجه‌گیری، دکمه «تشخیص گونه گل» را از نوار کناری بزن.")

with right:
    st.subheader("عملکرد مدل")
    accuracy = metrics.get("accuracy")
    best_model = metrics.get("best_model", "مدل ذخیره‌شده")
    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("الگوریتم برتر", best_model)
    metric_col2.metric(
        "دقت آزمون",
        f"{accuracy * 100:.2f}%" if accuracy is not None else "نامشخص",
    )

if predict_clicked:
    prediction = int(model.predict(input_df)[0])
    species = TARGET_NAMES[prediction]
    st.divider()
    st.subheader("نتیجه پیش‌بینی")
    result_col, probability_col = st.columns([1, 1.25], gap="large")

    with result_col:
        st.markdown(
            f'<div class="result-card"><div>گونه تشخیص‌داده‌شده</div>'
            f'<div class="species">🌸 {species}</div></div>',
            unsafe_allow_html=True,
        )
        st.success("پیش‌بینی با موفقیت انجام شد.")

    with probability_col:
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            probability_df = pd.DataFrame(
                {"گونه": [name.capitalize() for name in TARGET_NAMES],
                 "احتمال": probabilities}
            ).set_index("گونه")
            st.write("احتمال هر گونه")
            st.bar_chart(probability_df, y="احتمال", height=220)
        else:
            st.info("این مدل امکان محاسبه احتمال پیش‌بینی را ارائه نمی‌کند.")

st.divider()
tab1, tab2, tab3 = st.tabs(["📊 مقایسه مدل‌ها", "🧩 ماتریس درهم‌ریختگی", "📘 درباره پروژه"])

with tab1:
    st.subheader("مقایسه الگوریتم‌های یادگیری ماشین")
    if COMPARISON_PATH.exists():
        comparison = pd.read_csv(COMPARISON_PATH)
        comparison["accuracy_percent"] = comparison["accuracy"] * 100
        st.bar_chart(comparison.set_index("model")["accuracy_percent"], y_label="Accuracy (%)")
        st.dataframe(
            comparison.rename(columns={"model": "الگوریتم", "accuracy": "دقت", "accuracy_percent": "دقت (درصد)"})
            .drop(columns=["accuracy"]),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.warning("فایل مقایسه موجود نیست. ابتدا مدل‌ها را با دستور python -m src.train آموزش بده.")

with tab2:
    st.subheader("ماتریس درهم‌ریختگی")
    if CONFUSION_PATH.exists():
        st.image(str(CONFUSION_PATH), caption="مقایسه برچسب واقعی و پیش‌بینی‌شده")
    else:
        st.info("برای تولید این نمودار، دستور آموزش مدل را اجرا کن.")

with tab3:
    st.markdown(
        """
        این پروژه از مجموعه‌داده معروف **Iris** استفاده می‌کند. هدف، پیش‌بینی یکی از سه گونه
        Setosa، Versicolor و Virginica با استفاده از چهار اندازه‌گیری گل است.

        **الگوریتم‌های مقایسه‌شده:** K-Nearest Neighbors، Decision Tree،
        Logistic Regression و Support Vector Machine.

        **نکته:** دقت نمایش‌داده‌شده مربوط به مجموعه آزمون همین اجرای پروژه است؛
        عملکرد روی داده‌های جدید ممکن است متفاوت باشد.
        """
    )

st.caption("Iris Classification • Python • scikit-learn • Streamlit")
