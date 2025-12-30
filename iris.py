import streamlit as st
import pandas as pd
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier

st.write("""
# Simple Iris Flower Prediction App
This app predicts the **Iris flower** type!
""")

st.sidebar.header('User Input Parameters')

def user_input_features():
    sepal_length = st.sidebar.slider("Sepal length (cm)", 4.3, 7.9, 5.4)
    sepal_width = st.sidebar.slider("Sepal width (cm)", 2.0, 4.4, 3.4)
    petal_length = st.sidebar.slider("Petal length (cm)", 1.0, 6.9, 1.3)
    petal_width = st.sidebar.slider("Petal width (cm)", 0.1, 2.5, 0.2)

    data = {
        'sepal_length': sepal_length,
        'sepal_width': sepal_width,
        'petal_length': petal_length,
        'petal_width': petal_width
    }
    return pd.DataFrame(data, index=[0])

df = user_input_features()

st.subheader('User Input Parameters')
st.write(df)

# Load data
iris = datasets.load_iris()
X = iris.data
y = iris.target

# Train model
clf = RandomForestClassifier(random_state=42)
clf.fit(X, y)

# Predictions
prediction = clf.predict(df)
prediction_proba = clf.predict_proba(df)

st.subheader('Class labels and their corresponding index number')
st.write(iris.target_names)

st.subheader('Prediction')
st.write(iris.target_names[prediction][0])

st.subheader('Prediction Probability')
st.write(prediction_proba)
