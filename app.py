
import streamlit as st
import pandas as pd
import joblib
import os
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="CreditAI | Risk Analytics",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------
# FUTURISTIC CSS DESIGN
# ---------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 10%, #24134a 0%, transparent 30%),
        radial-gradient(circle at 90% 80%, #06364a 0%, transparent 30%),
        #080b16;
    color: #f4f5ff;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111329, #090d19);
    border-right: 1px solid #28264d;
}

[data-testid="stSidebar"] * {
    color: #e9eaff;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    background: linear-gradient(90deg, #c084fc, #22d3ee);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: #929bb8;
    font-size: 14px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 20px;
    font-weight: 700;
    color: #e8e9ff;
    margin-top: 20px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(135deg, #171a32, #111a2b);
    border: 1px solid #34315f;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 0 18px rgba(139, 92, 246, 0.10);
    min-height: 112px;
}

.metric-label {
    color: #9ba5c4;
    font-size: 13px;
    margin-bottom: 10px;
}

.metric-value {
    font-size: 25px;
    font-weight: 800;
    color: #ffffff;
}

.metric-purple {
    color: #c084fc;
}

.metric-cyan {
    color: #22d3ee;
}

.result-card {
    background: linear-gradient(120deg, #1b1640, #102b3a);
    border: 1px solid #6550a6;
    border-radius: 18px;
    padding: 24px;
    margin-top: 15px;
}

.result-positive {
    color: #22d3ee;
    font-size: 26px;
    font-weight: 800;
}

.result-warning {
    color: #fbbf24;
    font-size: 26px;
    font-weight: 800;
}

.small-note {
    color: #8994b2;
    font-size: 12px;
}

div.stButton > button {
    background: linear-gradient(90deg, #8b5cf6, #0891b2);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 12px 20px;
    transition: 0.3s;
    width: 100%;
}

div.stButton > button:hover {
    box-shadow: 0 0 20px rgba(34, 211, 238, 0.35);
    border: 1px solid #22d3ee;
    color: white;
}

.stTextInput input, .stNumberInput input {
    background-color: #151a2d;
    color: white;
    border: 1px solid #39365e;
}

div[data-baseweb="select"] > div {
    background-color: #151a2d;
    border-color: #39365e;
}

[data-testid="stMetric"] {
    background: #151a2d;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #34315f;
}

[data-testid="stDataFrame"] {
    border: 1px solid #34315f;
    border-radius: 12px;
}

hr {
    border-color: #292747;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------
# PDF REPORT GENERATOR
# ---------------------------------


def generate_pdf_report(
    age,
    income,
    loan_amount,
    credit_history_label,
    debt,
    employment_years,
    prediction,
    selected_model,
    probability
):

    buffer = BytesIO()

    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    content = []

    content.append(
        Paragraph(
            "CREDIT SCORING MODEL",
            styles["Title"]
        )
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "AI Credit Risk Prediction Report",
            styles["Heading2"]
        )
    )

    content.append(Spacer(1, 20))

    risk = (
        "Higher Predicted Risk"
        if prediction == 1
        else "Lower Predicted Risk"
    )

    probability_text = (
        f"{probability * 100:.2f}%"
        if probability is not None
        else "Not available"
    )

    report_data = [
        ["Parameter", "Value"],
        ["Age", str(age)],
        ["Annual Income", f"INR {income:,.0f}"],
        ["Loan Amount", f"INR {loan_amount:,.0f}"],
        ["Credit History", credit_history_label],
        ["Existing Debt", f"INR {debt:,.0f}"],
        ["Employment Years", str(employment_years)],
        ["Selected Model", selected_model],
        ["Prediction", risk],
        ["Estimated Default Probability", probability_text]
    ]

    table = Table(
        report_data,
        colWidths=[220, 240]
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#30205A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F0F0F8")),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.black),
        ("PADDING", (0, 0), (-1, -1), 9),
    ]))

    content.append(table)
    content.append(Spacer(1, 25))

    content.append(
        Paragraph(
            "DISCLAIMER: This report is generated by an "
            "educational Machine Learning project using a small "
            "synthetic dataset. It is not a real credit score, "
            "loan approval, or financial recommendation.",
            styles["Normal"]
        )
    )

    pdf.build(content)

    buffer.seek(0)

    return buffer.getvalue()


# ---------------------------------
# MODEL LOADING
# ---------------------------------

MODEL_PATHS = {
    "Logistic Regression": "model/logistic_regression.pkl",
    "Decision Tree": "model/decision_tree.pkl",
    "Random Forest": "model/random_forest.pkl"
}

@st.cache_resource
def load_model(path):
    return joblib.load(path)


# ---------------------------------
# SIDEBAR
# ---------------------------------

with st.sidebar:

    st.markdown("## 💠 CreditAI")
    st.caption("INTELLIGENT RISK ANALYTICS")

    st.markdown("---")

    st.markdown("### ⚙️ Model Configuration")

    selected_model = st.selectbox(
        "Select ML Model",
        list(MODEL_PATHS.keys())
    )

    st.markdown("---")

    st.markdown("### 📊 Navigation")
    page = st.radio(
        "Go to",
        ["Dashboard", "Prediction History", "Model Comparison", "About Project"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("**SYSTEM STATUS**")
    st.success("Models configured")

    st.caption("CreditAI Dashboard v2.0")


# ---------------------------------
# HEADER
# ---------------------------------

st.markdown(
    '<div class="main-title">CREDIT SCORING MODEL</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered credit risk prediction and analytics platform</div>',
    unsafe_allow_html=True
)


# ---------------------------------
# DASHBOARD PAGE
# ---------------------------------

if page == "Dashboard":




    # ANALYTICS OVERVIEW

    history_file = "prediction_history.csv"

    st.markdown(
        '<div class="section-title">📊 Analytics Overview</div>',
        unsafe_allow_html=True
    )

    if os.path.exists(history_file) and os.path.getsize(history_file) > 0:

        analytics = pd.read_csv(history_file)

        total = len(analytics)

        higher = (
            pd.to_numeric(analytics["prediction"], errors="coerce") == 1
        ).sum()

        lower = (
            pd.to_numeric(analytics["prediction"], errors="coerce") == 0
        ).sum()

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Predictions", total)

        with col2:
            st.metric("Higher Predicted Risk", higher)

        with col3:
            st.metric("Lower Predicted Risk", lower)

        with col4:
            st.metric(
                "Models Available",
                len(MODEL_PATHS)
            )

        st.markdown("### Prediction Distribution")

        chart_data = pd.DataFrame({
            "Prediction Category": [
                "Higher Predicted Risk",
                "Lower Predicted Risk"
            ],
            "Count": [int(higher), int(lower)]
        })

        st.bar_chart(
            chart_data.set_index("Prediction Category")
        )

    else:
        st.info(
            "Generate predictions to see your analytics overview."
        )

    st.markdown("---")


    st.markdown(
        '<div class="section-title">⚡ Credit Risk Prediction</div>',
        unsafe_allow_html=True
    )

    st.write("Enter applicant information to generate a model prediction.")

    # INPUT FORM

    with st.form("credit_form"):

        st.markdown("#### 👤 Applicant Information")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=25
            )

            income = st.number_input(
                "Annual Income (₹)",
                min_value=1,
                value=30000,
                step=1000
            )

            loan_amount = st.number_input(
                "Loan Amount (₹)",
                min_value=0,
                value=5000,
                step=1000
            )

        with col2:
            credit_history_label = st.selectbox(
                "Credit History",
                ["Good", "Poor"]
            )

            debt = st.number_input(
                "Existing Debt (₹)",
                min_value=0,
                value=2000,
                step=500
            )

            employment_years = st.number_input(
                "Employment Years",
                min_value=0,
                max_value=60,
                value=2
            )

        submitted = st.form_submit_button(
            "⚡ ANALYZE CREDIT RISK",
            use_container_width=True
        )

    # PREDICTION

    if submitted:


        

        if income <= 0:
            st.error("Income must be greater than zero.")

        elif debt > income:
            st.warning(
                "Existing debt is greater than annual income. "
                "Please verify the entered information."
            )

        else:

            model_path = MODEL_PATHS[selected_model]

            if not os.path.exists(model_path):
                st.error(f"Model file not found: {model_path}")

            else:

                try:
                    model = load_model(model_path)

                    credit_history = (
                        1 if credit_history_label == "Good" else 0
                    )

                    debt_to_income = debt / income

                    input_data = pd.DataFrame([{
                        "age": age,
                        "income": income,
                        "loan_amount": loan_amount,
                        "credit_history": credit_history,
                        "debt": debt,
                        "employment_years": employment_years,
                        "debt_to_income": debt_to_income
                    }])

                   
                    prediction = int(model.predict(input_data)[0])

                    

                    # SAVE PREDICTION HISTORY

                    history_file = "prediction_history.csv"

                    history_record = pd.DataFrame([{
                        "age": age,
                        "income": income,
                        "loan_amount": loan_amount,
                        "credit_history": credit_history_label,
                        "debt": debt,
                        "employment_years": employment_years,
                        "prediction": prediction,
                        "model": selected_model
                    }])

                    file_exists = (
                        os.path.exists(history_file)
                        and os.path.getsize(history_file) > 0
                    )

                    history_record.to_csv(
                        history_file,
                        mode="a",
                        header=not file_exists,
                        index=False
                    )

                    st.success("Prediction saved to history!")

                

                    probability = None

                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(input_data)[0]

                        classes = list(model.classes_)

                        if 1 in classes:
                            probability = float(
                                probabilities[classes.index(1)]
                            )

                    st.markdown("---")

                    st.markdown(
                        '<div class="section-title">📡 Prediction Results</div>',
                        unsafe_allow_html=True
                    )

                    result_col1, result_col2 = st.columns(2)

                    with result_col1:
                        st.markdown(
                            '<div class="metric-card">'
                            '<div class="metric-label">SELECTED MODEL</div>'
                            f'<div class="metric-value metric-purple">{selected_model}</div>'
                            '</div>',
                            unsafe_allow_html=True
                        )

                    with result_col2:
                        risk_text = (
                            "Higher predicted risk"
                            if prediction == 1
                            else "Lower predicted risk"
                        )

                        risk_color = (
                            "result-warning"
                            if prediction == 1
                            else "result-positive"
                        )

                        st.markdown(
                            '<div class="metric-card">'
                            '<div class="metric-label">MODEL OUTPUT</div>'
                            f'<div class="{risk_color}">{risk_text}</div>'
                            '</div>',
                            unsafe_allow_html=True
                        )

                    if probability is not None:

                        st.markdown(
                            '<div class="section-title">📈 Estimated Default Probability</div>',
                            unsafe_allow_html=True
                        )

                        st.progress(probability)

                        st.markdown(
                            f"**{probability * 100:.2f}%** estimated probability "
                            "for the model's default class."
                        )

                    st.markdown(
                        '<div class="result-card">'
                        '<h4>🧠 AI Analysis Complete</h4>'
                        f'<p>Prediction generated using <b>{selected_model}</b>.</p>'
                        '<p class="small-note">This is an educational model output, '
                        'not a real credit score or lending decision.</p>'
                        '</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        '<div class="section-title">📋 Applicant Summary</div>',
                        unsafe_allow_html=True
                    )

                    summary = pd.DataFrame({
                        "Feature": [
                            "Age",
                            "Annual Income",
                            "Loan Amount",
                            "Credit History",
                            "Existing Debt",
                            "Employment Years",
                            "Debt-to-Income"
                        ],
                        "Value": [
                            age,
                            f"₹{income:,.0f}",
                            f"₹{loan_amount:,.0f}",
                            credit_history_label,
                            f"₹{debt:,.0f}",
                            employment_years,
                            f"{debt_to_income:.2f}"
                        ]
                    })

                    st.dataframe(
                        summary,
                        use_container_width=True,
                        hide_index=True
                    )

                    # PDF REPORT DOWNLOAD

                    pdf_data = generate_pdf_report(
                        age=age,
                        income=income,
                        loan_amount=loan_amount,
                        credit_history_label=credit_history_label,
                        debt=debt,
                        employment_years=employment_years,
                        prediction=prediction,
                        selected_model=selected_model,
                        probability=probability
                    )

                    st.download_button(
                        label="📄 Download PDF Report",
                        data=pdf_data,
                        file_name="CreditAI_Prediction_Report.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                        on_click="ignore"
                    )


                except Exception as e:
                    st.error(f"Prediction error: {e}")


# ---------------------------------
# PREDICTION HISTORY PAGE
# ---------------------------------

elif page == "Prediction History":

    st.markdown(
        '<div class="section-title">📜 Prediction History</div>',
        unsafe_allow_html=True
    )

    history_file = "prediction_history.csv"

    if os.path.exists(history_file) and os.path.getsize(history_file) > 0:

        history = pd.read_csv(history_file)

        if not history.empty:

            # METRIC CARDS

            total_predictions = len(history)

            higher_risk = (
                pd.to_numeric(history["prediction"], errors="coerce") == 1
            ).sum()

            lower_risk = (
                pd.to_numeric(history["prediction"], errors="coerce") == 0
            ).sum()

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">TOTAL PREDICTIONS</div>
                        <div class="metric-value metric-purple">
                            {total_predictions}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with col2:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">HIGHER PREDICTED RISK</div>
                        <div class="metric-value" style="color:#fbbf24">
                            {higher_risk}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with col3:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">LOWER PREDICTED RISK</div>
                        <div class="metric-value metric-cyan">
                            {lower_risk}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown("---")

            # HISTORY TABLE

            st.markdown("### 📋 All Previous Predictions")

            st.dataframe(
                history,
                use_container_width=True,
                hide_index=True
            )

            # CSV DOWNLOAD

            csv_data = history.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="⬇️ Download Prediction History CSV",
                data=csv_data,
                file_name="credit_prediction_history.csv",
                mime="text/csv",
                use_container_width=True
            )

        else:
            st.info("No prediction records available yet.")

    else:
        st.info(
            "No prediction history found. "
            "Generate your first prediction from the Dashboard."
        )

# ---------------------------------
# MODEL COMPARISON PAGE
# ---------------------------------

elif page == "Model Comparison":

    st.markdown(
        '<div class="section-title">📊 Machine Learning Model Comparison</div>',
        unsafe_allow_html=True
    )

    comparison_file = "model_comparison.csv"

    if os.path.exists(comparison_file):

        comparison = pd.read_csv(comparison_file)

        st.markdown("#### Model Performance Overview")

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        numeric_columns = comparison.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_columns:

            selected_metric = st.selectbox(
                "Select Performance Metric",
                numeric_columns
            )

            chart_data = comparison.set_index(
                comparison.columns[0]
            )[[selected_metric]]

            st.markdown("#### Performance Visualization")

            st.bar_chart(chart_data)

    else:
        st.warning(
            "model_comparison.csv not found. "
            "Run compare_models.py first."
        )


# ---------------------------------
# ABOUT PROJECT PAGE
# ---------------------------------

elif page == "About Project":

    st.markdown(
        '<div class="section-title">💜 About CreditAI</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="result-card">

    ### Intelligent Credit Risk Analytics

    CreditAI is an educational Machine Learning project
    designed to demonstrate credit default prediction.

    **Technologies Used**

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - Streamlit

    **Project Workflow**

    1. Data preprocessing
    2. Exploratory Data Analysis
    3. Feature Engineering
    4. Model Training
    5. Model Comparison
    6. Interactive Prediction Dashboard

    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Disclaimer: This project uses a very small synthetic practice "
        "dataset. Its predictions and performance metrics are for "
        "educational demonstration only. It is not suitable for actual "
        "credit assessment, loan approval, or financial decisions."
    )


# ---------------------------------
# FOOTER
# ---------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#77819e; font-size:12px;">
        💠 CREDITAI | POWERED BY MACHINE LEARNING
        <br>
        Built with Python & Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
