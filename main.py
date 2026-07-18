#Step1: Import libraries and load models
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense

### Load the IMDB dataset word index
word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

##load the pre-trained model with ReLu Activation function
##model = load_model('simple_rnn_model.h5')
model = load_model('simple_rnn_imdb.h5')

#Step2: Helper functions
#function to decode the review
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])

#function to preprocess the review
def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]  # Add 3 to account for reserved indices
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review
  
### Step3: Prediction function
def predict_sentiment(review):
    preprocessed_input = preprocess_text(review)
    prediction = model.predict(preprocessed_input)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
    return sentiment, prediction[0][0]

import streamlit as st
##streamlit app
st.title("IMDB Movie Review Sentiment Analysis")
st.write("Enter a movie review below to predict its sentiment (Positive or Negative).")

#user input
user_review = st.text_area("Enter your review here:")
if st.button("Classify"):
    preporcessed_input = preprocess_text(user_review)
    
    ##Make prediction
    prediction = model.predict(preporcessed_input)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
    
    #Display the result
    st.write(f"Sentiment: {sentiment}")
    st.write(f"Prediction Score: {prediction[0][0]:.4f}")   
else:
        st.write("Please enter a review to classify.")