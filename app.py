import re
import pickle
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import streamlit as st

nltk.download('stopwords')
nltk.download('wordnet')

vectorizer = None
model = None
with open('vectorizer.pkl', 'rb') as file:
    vectorizer = pickle.load(file)
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)
    
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
def preprocess_text(content):
    content = re.sub(r'[^a-zA-Z]', ' ', content) 
    content = content.lower().split()
    content = [lemmatizer.lemmatize(word) for word in content if word not in set(stop_words)]
    content = ' '.join(content)
    return content

# User Interface
st.title('🎭 Fake News Detector 📰')
news = st.text_area('Enter the headline/title of the news article to check its authenticity').strip()
if st.button('Check authenticity'):
    if news == "":
        st.warning("Please enter some text to analyze.")
    else:
        display_news = news
        news = preprocess_text(news)
        news = vectorizer.transform([news])
        y_pred = int(model.predict(news)[0])
        conf = model.predict_proba(news)[0][y_pred]
        st.write(display_news)
        if y_pred == 1:
            st.error('This news might be fake!👎')
        else:
            st.success('This news is likely true!👍')
        st.info(f'Confidence: {conf * 100 :.2f}%')
        
# Dataset Link: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification