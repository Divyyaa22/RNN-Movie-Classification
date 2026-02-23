import  numpy as np
import pandas as pd
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

#Load the IMDB Dataset word index
word_index= imdb.get_word_index()
reverse_word_index= {value:key for key, value in word_index.items()}

#Loading the pre-trained model with ReLU activation
model= load_model('simple_rnn_imdb.h5')

#helper Function
##Function to decode reviews
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i - 3 , '?') for i in encoded_review])

##Function to preprocess user input


def preprocess_text(text):
    words = text.lower().split()

    # Convert words to indices
    encoded = [1]  # start token
    for word in words:
        idx = word_index.get(word, 2)  # 2 = unknown
        if idx < 10000:  # limit vocab size
            encoded.append(idx + 3)

    padded = pad_sequences([encoded], maxlen=500)
    return padded
##Prediction Function
def predict_sentiment(review):
    preprocessed_input=preprocess_text(review)

    prediction=model.predict(preprocessed_input)

    sentiment = 'Positive' if prediction[0][0] >  0.5 else 'Negative'
    
    return sentiment, prediction[0][0]

##Streamlit app
import streamlit as st
st.title('IMDB Movie Review Sentiment Analysis')
st.write('Enter a movie review to classify it as positive or negative')


#User_Input
user_input = st.text_area('Movie_Review')

if st.button('Classify'):
    preprocess_input= preprocess_text(user_input)

    ##make prediction
    prediction= model.predict(preprocess_input)
    sentiment= 'Positive 'if prediction [0][0] > 0.5 else 'Negative'

    ##Displaying the result
    st.write(f'Sentiment: {sentiment}')
    st.write(f'Prediction Score: {prediction[0][0]}')

else:
    st.write('Please enter a movie review')
