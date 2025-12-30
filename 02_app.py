import streamlit as st
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# we will make 4 containers
header = st.container()
data_set = st.container()
features = st.container()
model_training  = st.container()


# lets start with header section
with header:
    st.title("Kashti ki app")
    st.text("In this project, we will work on Kashti data")


# noew lets import the data set

with data_set:
    st.header("Kashti doob gae, opps!")
    st.text("We will work on Titanic data set")
# import data set
    df = sns.load_dataset("titanic")
    df = df.dropna()
    st.write(df.head(10))
# after loading the data set we will make a bar chart
    st.header('Nadia G- Meri sohri Sahari_G Kitny adami the')
    st.bar_chart(df["sex"].value_counts())
# other plot
    st.header('Class wise distribution')
    st.bar_chart(df['class'].value_counts())
# Other bar_plot
    st.header('age distribution')
    st.bar_chart(df['age'].sample(10)) # or head(10)
                 





with features:
    st.header("Thee are our app features")
    st.text("Awen boht sary feattures add krny pary hn, but assan hn ")
    st.markdown('1. **Feature 1:** I do not know really about it')
    st.markdown('2. **Feature 2:** Lets know about it')




with model_training:
    st.header("Kashti walon ka kia bana? - Model Training")
    st.text("ان میں ہم پیرامیٹرز کو بڑھا یا گھٹائیں گے۔")
# making columns
    input, display = st.columns(2)

    # in first column we have selection points
    max_depth = input.slider("How many people do you know?", min_value=10, max_value=100, value=20, step=5)
# n-estimators
    n_estimators = input.selectbox("How many trees should be there in RF?", options=[50, 100, 200, 300, 'No limit'])

# adding list of features
input.write(df.columns)

# input features from Users

input_features = input.text_input('Which feature should we use')



# now lets deploy the machine learning model

model = RandomForestRegressor(max_depth=max_depth, n_estimators=n_estimators)
# lets start a conditon here
if n_estimators == 'No limit':
    model = RandomForestRegressor(max_depth=max_depth)
else:
    model = RandomForestRegressor(max_depth=max_depth, n_estimators=n_estimators)

# define X and y
X = df[[input_features]]
y = df[['fare']]

# fit the model
model.fit(X,y)
# make predictions
pred = model.predict(X)

# display the metrics
display.subheader("Means absolute error of the model is:")
display.write(mean_absolute_error(y, pred))
display.subheader("Means squared error of the model is:")
display.write(mean_squared_error (y, pred))
display.subheader("R squared score of the model is:")
display.write(r2_score(y, pred))