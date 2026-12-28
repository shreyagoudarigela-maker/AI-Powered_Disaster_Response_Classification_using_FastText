

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from prediction import predict_disaster, label_encoder


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Disaster Response Intelligence",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)




# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
    color: #FAFAFA;
}

.main-title {
    color: #4DA8FF;
    font-size: 52px !important;
    font-weight: 800 !important;
    line-height: 1.2 !important;
    margin-bottom: 15px;
}

.sub-title {
    color: #B8C7D9;
    font-size: 20px !important;
}

.metric-box {
    background-color: #1C2533;
    padding: 22px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #29384A;
}

.metric-value {
    font-size: 30px;
    color: #4DA8FF;
    font-weight: bold;
}

.metric-label {
    font-size: 14px;
    color: #D0D7E2;
}

.result-box {
    background-color: #1C2533;
    padding: 20px;
    border-radius: 12px;
    border-left: 5px solid #4DA8FF;
}

.info-box {
    background-color: #172333;
    padding: 18px;
    border-radius: 10px;
    border: 1px solid #29384A;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🌍 Disaster AI")
st.sidebar.caption("Disaster Response Classification")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Single Prediction",
        "Bulk Prediction",
        "Model Analytics",
        "About"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("FastText + Optimized ANN")
st.sidebar.caption("HumAID Disaster Dataset")


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.markdown(
        '<p class="main-title">AI-Powered Disaster Response Classification</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="sub-title">FastText Word Embeddings + Optimized Artificial Neural Network</p>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.write("""
    This application uses Natural Language Processing and Deep Learning
    to classify disaster-related social media messages into humanitarian
    information categories.

    It helps organize large volumes of disaster-related text into
    meaningful categories for easier analysis.
    """)

    st.subheader("📊 Final Test Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-value">73.28%</div>
            <div class="metric-label">Test Accuracy</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-value">69.07%</div>
            <div class="metric-label">Macro F1 Score</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-value">72.46%</div>
            <div class="metric-label">Weighted F1 Score</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("✨ Project Highlights")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-box">
        <h4>🧠 FastText Embeddings</h4>
        Skip-gram-based word embeddings with 100-dimensional
        sentence representations using mean pooling.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
        <h4>⚙️ Optimized ANN</h4>
        An Artificial Neural Network optimized using Optuna
        hyperparameter tuning.
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-box">
        <h4>📂 Bulk Classification</h4>
        Upload a CSV file and classify multiple disaster-related
        messages in one operation.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
        <h4>📊 Ten Categories</h4>
        Classifies messages into ten humanitarian information
        categories.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.info(
        "Use the sidebar to classify an individual message, "
        "process a CSV file, or explore model performance."
    )


# --------------------------------------------------
# SINGLE PREDICTION PAGE
# --------------------------------------------------

elif page == "Single Prediction":

    st.title("🔍 Single Message Prediction")

    st.write(
        "Enter a disaster-related social media message "
        "to identify its humanitarian category."
    )

    tweet = st.text_area(
        "Enter your message",
        placeholder="Example: Heavy rainfall has caused severe flooding and people need immediate rescue.",
        height=150
    )

    if st.button("Classify Message", type="primary"):

        if not tweet.strip():

            st.warning("Please enter a message first.")

        else:

            try:

                result = predict_disaster(tweet)

                st.success("Classification completed!")

                st.subheader("Prediction Result")

                st.markdown(
                    f"""
                    <div class="result-box">
                    <h3>Predicted Category</h3>
                    <h2 style="color:#4DA8FF;">
                    {result['predicted_class'].replace('_', ' ').title()}
                    </h2>
                    <h4>Confidence Score: {result['confidence']:.2f}%</h4>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.subheader("Top 3 Predictions")

                top_indices = np.argsort(
                    result["probabilities"]
                )[::-1][:3]

                for rank, index in enumerate(top_indices, start=1):

                    category = label_encoder.classes_[index]

                    score = (
                        result["probabilities"][index] * 100
                    )

                    st.write(
                        f"**{rank}. {category.replace('_', ' ').title()}**"
                    )

                    st.progress(float(score / 100))

                    st.caption(f"{score:.2f}%")

                with st.expander("View Cleaned Message"):

                    st.write(result["cleaned_text"])

            except Exception as e:

                st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# BULK PREDICTION PAGE
# --------------------------------------------------

elif page == "Bulk Prediction":

    st.title("📂 Bulk Message Prediction")

    st.write("""
    Upload a CSV file containing disaster-related messages.
    The application will classify every valid message and
    generate a downloadable results file.
    """)

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            if "tweet_text" not in df.columns:

                st.error(
                    "Your CSV must contain a column named 'tweet_text'."
                )

            elif df.empty:

                st.warning("The uploaded CSV is empty.")

            else:

                st.write(f"**Total messages:** {len(df)}")

                if st.button(
                    "Classify All Messages",
                    type="primary"
                ):

                    results = []

                    progress_bar = st.progress(0)

                    status_text = st.empty()

                    for i, tweet in enumerate(df["tweet_text"]):

                        if pd.isna(tweet) or not str(tweet).strip():

                            results.append({
                                "predicted_category": "Invalid or Empty Text",
                                "confidence": 0.0
                            })

                        else:

                            try:

                                prediction = predict_disaster(
                                    str(tweet)
                                )

                                results.append({
                                    "predicted_category":
                                        prediction["predicted_class"],
                                    "confidence":
                                        round(
                                            prediction["confidence"],
                                            2
                                        )
                                })

                            except Exception:

                                results.append({
                                    "predicted_category": "Prediction Error",
                                    "confidence": 0.0
                                })

                        progress_bar.progress(
                            (i + 1) / len(df)
                        )

                        status_text.write(
                            f"Processing message {i + 1} of {len(df)}"
                        )

                    results_df = pd.concat(
                        [
                            df.reset_index(drop=True),
                            pd.DataFrame(results)
                        ],
                        axis=1
                    )

                    st.success(
                        "Bulk classification completed!"
                    )

                    st.subheader("Classification Results")

                    st.dataframe(
                        results_df,
                        use_container_width=True
                    )

                    st.subheader("Category Distribution")

                    category_counts = (
                        results_df["predicted_category"]
                        .value_counts()
                    )

                    st.bar_chart(category_counts)

                    st.download_button(
                        label="⬇️ Download Prediction Results",
                        data=results_df.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="disaster_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(f"Bulk prediction failed: {e}")


# --------------------------------------------------
# MODEL ANALYTICS PAGE
# --------------------------------------------------

elif page == "Model Analytics":

    st.title("📊 Model Performance Analytics")

    st.write(
        "Explore the final test performance of the "
        "FastText + Optimized ANN classification model."
    )

    st.markdown("---")

    st.subheader("Overall Test Metrics")

    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        ("Accuracy", "73.28%"),
        ("Macro Precision", "72.11%"),
        ("Macro Recall", "67.33%"),
        ("Macro F1", "69.07%")
    ]

    for col, (label, value) in zip(
        [col1, col2, col3, col4],
        metrics
    ):

        with col:

            st.metric(label, value)

    st.markdown("---")

    st.subheader("Class-wise Test Performance")

    class_names = [
        "Caution and Advice",
        "Displaced People",
        "Infrastructure Damage",
        "Injured or Dead People",
        "Missing or Found People",
        "Not Humanitarian",
        "Other Relevant Information",
        "Requests or Urgent Needs",
        "Rescue and Donation Effort",
        "Sympathy and Support"
    ]

    precision = [
        0.69, 0.79, 0.73, 0.86, 0.71,
        0.59, 0.54, 0.62, 0.78, 0.83
    ]

    recall = [
        0.61, 0.83, 0.82, 0.92, 0.57,
        0.51, 0.46, 0.40, 0.90, 0.76
    ]

    f1_scores = [
        0.65, 0.81, 0.77, 0.89, 0.63,
        0.55, 0.50, 0.48, 0.84, 0.79
    ]

    support = [
        1070, 790, 1617, 1447, 72,
        1245, 2407, 521, 4219, 1772
    ]

    report_df = pd.DataFrame({
        "Category": class_names,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1_scores,
        "Support": support
    })

    st.dataframe(
        report_df.style.format({
            "Precision": "{:.2f}",
            "Recall": "{:.2f}",
            "F1 Score": "{:.2f}"
        }),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("F1 Score by Category")

    chart_df = pd.DataFrame({
        "Category": class_names,
        "F1 Score": f1_scores
    })

    st.bar_chart(
        chart_df.set_index("Category")
    )

    st.markdown("---")

    st.subheader("Precision vs Recall")

    comparison_df = pd.DataFrame({
        "Category": class_names,
        "Precision": precision,
        "Recall": recall
    })

    st.bar_chart(
        comparison_df.set_index("Category")
    )

    st.info("""
    **Interpretation:** The model performs particularly well
    on injured or dead people, rescue and donation efforts,
    and displaced people categories.

    Categories such as other relevant information and
    requests or urgent needs are more challenging.
    """)

    st.caption(
        "These metrics are from the held-out test evaluation. "
        "Charts show recorded evaluation results, not live "
        "re-evaluation of uploaded messages."
    )


# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------

elif page == "About":

    st.title("ℹ️ About the Project")

    st.markdown("""
    ## AI-Powered Disaster Response Classification

    This project applies Natural Language Processing (NLP)
    and Deep Learning to categorize disaster-related social
    media messages.

    ### 🎯 Objective

    To automatically classify disaster-related text into
    meaningful humanitarian information categories.

    ### 📚 Dataset

    **HumAID Dataset**

    - Source: QCRI
    - Dataset: HumAID-all
    - Total messages: 76,484
    - Training samples: 53,531
    - Validation samples: 7,793
    - Test samples: 15,160
    - Number of categories: 10

    ### ⚙️ Project Workflow

    1. Load and explore the HumAID dataset.
    2. Clean and preprocess text messages.
    3. Train FastText Skip-gram word embeddings.
    4. Generate 100-dimensional sentence vectors using mean pooling.
    5. Standardize sentence vectors using StandardScaler.
    6. Train different ANN architectures.
    7. Optimize hyperparameters using Optuna.
    8. Evaluate the selected model on the held-out test set.
    9. Deploy the prediction pipeline using Streamlit.

    ### 🧠 Model Architecture

    **Text Processing:** Text cleaning and tokenization.

    **Word Embeddings:** FastText Skip-gram.

    **Sentence Representation:** Mean pooling of word vectors.

    **Feature Scaling:** StandardScaler.

    **Classification:** Optuna-optimized Artificial Neural Network.

    ### 🏷️ Classification Categories

    - Caution and Advice
    - Displaced People and Evacuations
    - Infrastructure and Utility Damage
    - Injured or Dead People
    - Missing or Found People
    - Not Humanitarian
    - Other Relevant Information
    - Requests or Urgent Needs
    - Rescue, Volunteering or Donation Effort
    - Sympathy and Support

    ### 🛠️ Technologies Used

    - Python
    - Pandas and NumPy
    - Gensim FastText
    - TensorFlow / Keras
    - Scikit-learn
    - Optuna
    - Streamlit
    - Matplotlib and Seaborn

    ### ⚠️ Limitations

    This model classifies text based on patterns learned from
    the HumAID dataset. Its predictions may be incorrect,
    especially for ambiguous or overlapping categories.

    It is an experimental text classification application,
    not an emergency alert system or a replacement for
    verified disaster-response information.
    """)

    st.markdown("---")

    st.subheader("Dataset Reference")

    st.markdown(
        "[QCRI HumAID Dataset](https://crisisnlp.qcri.org/humaid_dataset.html)"
    )

    st.markdown(
        "[HumAID on Hugging Face](https://huggingface.co/datasets/QCRI/HumAID-all)"
    )

    st.caption(
        "Developed as a Natural Language Processing and "
        "Deep Learning portfolio project."
    )
