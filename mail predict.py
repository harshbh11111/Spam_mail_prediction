# -*- coding: utf-8 -*-
"""
Created on Wed Mar  5 12:04:01 2025

@author: Saurabh
"""
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import pickle



# loading the saved model and vectoizer 
vectorizer_model = pickle.load(open('C:/Users/Saurabh/Desktop/desktop/Deploying for mail/vectorizer1.pkl','rb'))
loaded_model = pickle.load(open('C:/Users/Saurabh/Desktop/desktop/Deploying for mail/trained_model.logestic','rb'))


input_mail=["XXXMobileMovieClub: To use your credit, click the WAP link in the next txt message or click here>> http://wap. xxxmobilemovieclub.com?n=QJKGIGHJJGCBL"]

# convert text to feature vectors


input_data_features=vectorizer_model.transform(input_mail)

#making prediction

prediction = loaded_model.predict(input_data_features)

if (prediction[0]==1):
 print('Ham mail')

else:
  print('Spam mail')