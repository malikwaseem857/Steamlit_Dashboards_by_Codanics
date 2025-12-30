import numpy as np
import pandas as pd
import streamlit as st
import seaborn as sns
from ydata_profiling import ProfileReport
from streamlit_ydata_profiling import st_profile_report


st.markdown("# **Exploratory Data Analysis (EDA) App"
"This app is developed by Codanics youtube channel called EDA app**")

# how to upload a file from PC

with st.sidebar.header("Upload your dataset (.csv)"):
    uploaded_file = st.sidebar.file_uploader("Upload your file", type= ["csv"])
    df = sns.load_dataset("titanic")
    st.sidebar.markdown("Example CSV file(titanic dataset): https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv")


# profiling report for the pandas
if uploaded_file is not None:

    def load_csv():
        csv = pd.read_csv(uploaded_file)
        return csv
    df = load_csv()
    pr = ProfileReport(df, explorative= True)
    st.header("**Input DF**")
    st.write(df)
    st.write("----")
    st.header("**Profiling Report**")
    st_profile_report(pr)
else:
    st.info("Awaiting for CSV file to be uploaded.")
    if st.button("Press to use Example Dataset"):
        # example dataset
        @st.cache_data
        def load_data():
            a = pd.DataFrame( np.random)
            return a
        df = load_data()
        pr = ProfileReport(df, explorative= True)
        st.header("**Input DF**")
        st.write(df)
        st.write("----")
        st.header("**Profiling Report**")
        st_profile_report(pr)

