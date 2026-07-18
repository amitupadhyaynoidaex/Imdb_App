import re
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
import streamlit as st

# ==========================================
# Configuration & Setup
# ==========================================
MAX_FEATURES = 10000 
MAX_LEN = 500

@st.cache_resource
def load_assets():
    """Caches the model and word index."""
    word_mapping = imdb.get_word_index()
    trained_model = load_model('simple_rnn_imdb.h5')
    return word_mapping, trained_model

try:
    word_index, model = load_assets()
except Exception as e:
    st.error(f"Error loading model file: {e}")
    st.stop()

# ==========================================
# Fixed Text Preprocessing
# ==========================================

def preprocess_text(text, word_mapping, max_features=MAX_FEATURES, maxlen=MAX_LEN):
    """
    Correctly cleans text and aligns word indices to match standard 
    Keras pre-trained IMDB matrix offsets.
    """
    # 1. Clean punctuation and lowercase
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text) 
    words = text.split()
    
    # 2. Encode to integers using correct structural shifts
    encoded_review = [1]  # Always start with the Keras start token (1)
    
    for word in words:
        if word in word_mapping:
            idx = word_mapping[word] + 3  # Shift dataset words past indices 0, 1, 2
            # Enforce max features cap; if it exceeds, map to OOV (2)
            if idx < max_features + 3:
                encoded_review.append(idx)
            else:
                encoded_review.append(2)  # Out of Vocabulary
        else:
            encoded_review.append(2)  # Word doesn't exist -> Out of Vocabulary
            
    # 3. Pad sequences and cast to int32 array for TensorFlow
    #padded_review = sequence.pad_sequences([encoded_review], maxlen=maxlen, dtype='int32')
    padded_review = sequence.pad_sequences([encoded_review], maxlen=maxlen, dtype='int32', padding='post')
    return padded_review

def predict_sentiment(review):
    """Generates the final prediction classification and raw score."""
    preprocessed_input = preprocess_text(review, word_index)
    prediction_raw = model.predict(preprocessed_input)
    score = float(prediction_raw[0][0])
    
    sentiment = 'Positive' if score > 0.5 else 'Negative'
    return sentiment, score

# ==========================================
# Streamlit Interface
# ==========================================
st.set_page_config(page_title="IMDB Sentiment Analyzer", page_icon="🎬")
st.title("🎬 IMDB Movie Review Sentiment Analysis")

user_review = st.text_area("Review Content:", height=150, placeholder="Type your review here...")

if st.button("Classify Review", type="primary"):
    if not user_review.strip():
        st.warning("Please type a meaningful text review first!")
    else:
        with st.spinner("Analyzing text patterns..."):
            sentiment, score = predict_sentiment(user_review)
        
        st.markdown("### Analysis Results")
        if sentiment == 'Positive':
            st.success(f"**Predicted Sentiment**: {sentiment} 😊")
        else:
            st.error(f"**Predicted Sentiment**: {sentiment} 😞")
            
        st.info(f"**Model Raw Probability Output**: {score:.4f}")
