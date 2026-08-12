import streamlit as st
import pickle
import re


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SpamShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# LOAD MODEL AND TF-IDF
# =========================================================

@st.cache_resource
def load_model():

    with open("spam_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("tfidf.pkl", "rb") as file:
        tfidf = pickle.load(file)

    return model, tfidf


model, tfidf = load_model()


# =========================================================
# SESSION STATE
# =========================================================

if "email_text" not in st.session_state:
    st.session_state.email_text = ""


# =========================================================
# HEADER
# =========================================================

st.title("🛡️ SpamShield AI")

st.markdown(
    """
    ### Intelligent Email Spam Detection

    Enter an email message below and let the machine learning
    model determine whether it is **Spam** or **Ham (Legitimate)**.
    """
)

st.divider()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("🛡️ SpamShield AI")

    st.write(
        "This application uses a trained machine learning model "
        "and TF-IDF text features to classify emails."
    )

    st.divider()

    st.subheader("🔧 ML Pipeline")

    st.write("📧 Email Text")
    st.write("⬇️")
    st.write("🔤 TF-IDF Vectorization")
    st.write("⬇️")
    st.write("🧠 Machine Learning Model")
    st.write("⬇️")
    st.write("🚨 Spam / Ham")

    st.divider()

    st.subheader("🤖 Model")

    model_name = type(model).__name__

    st.info(model_name)

    st.divider()

    st.subheader("📌 Important")

    st.caption(
        "The prediction is based on patterns learned from "
        "the training dataset. It should not be treated as "
        "a perfect spam detector."
    )


# =========================================================
# EXAMPLES
# =========================================================

st.subheader("🧪 Try an Example")

examples = {

    "Custom Email": "",

    "🚨 Spam Email":
        "Congratulations! You have won a $1000 cash prize. "
        "Click here to claim your reward now!",

    "💼 Work Email":
        "Hi, please send me the project report before 5 PM.",

    "🎁 Promotional Email":
        "FREE entry in our weekly competition! "
        "Text WIN to 80000 now.",

    "👋 Normal Message":
        "Hey, are we still meeting for lunch today?",

    "🏦 Suspicious Bank Email":
        "URGENT! Your bank account has been suspended. "
        "Click the link immediately to verify your account."
}


selected_example = st.selectbox(
    "Select an example:",
    list(examples.keys())
)


# If an example is selected
if selected_example != "Custom Email":

    st.session_state.email_text = examples[selected_example]


# =========================================================
# EMAIL INPUT
# =========================================================

st.subheader("📧 Email Message")

email = st.text_area(
    "Paste your email below:",
    value=st.session_state.email_text,
    height=220,
    placeholder=(
        "Example: Congratulations! You have won a prize..."
    )
)


# =========================================================
# BUTTONS
# =========================================================

col1, col2 = st.columns([3, 1])

with col1:

    analyze_button = st.button(
        "🔍 Analyze Email",
        type="primary",
        use_container_width=True
    )

with col2:

    clear_button = st.button(
        "🧹 Clear",
        use_container_width=True
    )


# =========================================================
# CLEAR BUTTON
# =========================================================

if clear_button:

    st.session_state.email_text = ""

    st.rerun()


# =========================================================
# ANALYZE EMAIL
# =========================================================

if analyze_button:

    # -----------------------------------------------------
    # CHECK EMPTY INPUT
    # -----------------------------------------------------

    if not email.strip():

        st.warning(
            "⚠️ Please enter an email message before analyzing."
        )

        st.stop()


    # -----------------------------------------------------
    # BASIC EMAIL INFORMATION
    # -----------------------------------------------------

    character_count = len(email)

    word_count = len(email.split())

    sentence_count = len(
        re.findall(r"[.!?]+", email)
    )


    # -----------------------------------------------------
    # TF-IDF TRANSFORMATION
    # -----------------------------------------------------

    email_vectorized = tfidf.transform([email])


    # -----------------------------------------------------
    # MODEL PREDICTION
    # -----------------------------------------------------

    prediction = model.predict(email_vectorized)[0]


    # -----------------------------------------------------
    # PROBABILITY
    # -----------------------------------------------------

    spam_probability = None
    ham_probability = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(
            email_vectorized
        )[0]

        ham_probability = probabilities[0] * 100
        spam_probability = probabilities[1] * 100


    # =====================================================
    # RESULT
    # =====================================================

    st.divider()

    st.header("📊 Prediction Result")


    if prediction == 1:

        st.error(
            "🚨 SPAM DETECTED"
        )

        st.write(
            "This email appears to be suspicious or unwanted."
        )

    else:

        st.success(
            "✅ HAM / LEGITIMATE EMAIL"
        )

        st.write(
            "This email appears to be a normal legitimate message."
        )


    # =====================================================
    # PROBABILITY
    # =====================================================

    if spam_probability is not None:

        st.subheader("🎯 Prediction Probability")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "🚨 Spam Probability",
                f"{spam_probability:.2f}%"
            )

        with col2:

            st.metric(
                "✅ Ham Probability",
                f"{ham_probability:.2f}%"
            )


        st.write(
            f"Spam Probability: {spam_probability:.2f}%"
        )

        st.progress(
            int(spam_probability)
        )


        # -------------------------------------------------
        # CONFIDENCE MESSAGE
        # -------------------------------------------------

        confidence = max(
            spam_probability,
            ham_probability
        )

        if confidence >= 90:

            st.success(
                f"High confidence prediction: {confidence:.2f}%"
            )

        elif confidence >= 70:

            st.warning(
                f"Moderate confidence prediction: {confidence:.2f}%"
            )

        else:

            st.info(
                f"Low confidence prediction: {confidence:.2f}%"
            )


    # =====================================================
    # EMAIL STATISTICS
    # =====================================================

    st.subheader("📏 Email Statistics")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Characters",
            character_count
        )

    with col2:

        st.metric(
            "Words",
            word_count
        )

    with col3:

        st.metric(
            "Sentences",
            sentence_count
        )


    # =====================================================
    # SUSPICIOUS KEYWORDS
    # =====================================================

    st.subheader("🔎 Email Analysis")

    suspicious_words = [

        "free",
        "winner",
        "won",
        "prize",
        "urgent",
        "claim",
        "cash",
        "lottery",
        "reward",
        "click",
        "offer",
        "congratulations",
        "selected",
        "bank details",
        "verify",
        "account suspended"
    ]


    email_lower = email.lower()

    found_words = []

    for word in suspicious_words:

        if word in email_lower:

            found_words.append(word)


    if found_words:

        st.warning(
            "⚠️ Potentially suspicious terms detected:"
        )

        st.write(
            ", ".join(found_words)
        )

    else:

        st.info(
            "No common suspicious keywords were detected."
        )


    # =====================================================
    # EMAIL PREVIEW
    # =====================================================

    st.subheader("📄 Analyzed Email")

    with st.expander("View email text"):

        st.write(email)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "🛡️ SpamShield AI • Built with Python, "
    "Scikit-Learn, TF-IDF and Streamlit"
)