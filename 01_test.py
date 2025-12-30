import streamlit as st
import seaborn as sns

st.header("This vedio is brought to you by Waseem")
st.text("Waseem is a data science learner and enthusiast")

st.header("I want to be a data scientist and bioinformatician")

df = sns.load_dataset("iris")

st.write(df.head())