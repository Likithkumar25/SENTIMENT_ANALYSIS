import streamlit as st
import joblib

model = joblib.load(
    "../models/sentiment_model.pkl"
)

vectorizer = joblib.load(
    "../models/vectorizer.pkl"
)

st.title(
    "Customer Sentiment Analysis"
)

review = st.text_area(
    "Enter Customer Review"
)

if st.button(
    "Analyze Sentiment"
):

    review_vector = vectorizer.transform(
        [review]
    )

    prediction = model.predict(
        review_vector
    )[0]

    if prediction == 2:

        st.success(
            "Positive Sentiment 😊"
        )

    elif prediction == 1:

        st.info(
            "Neutral Sentiment 😐"
        )

    else:

        st.error(
            "Negative Sentiment 😠"
        )