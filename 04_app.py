# lets start import libaries
import streamlit as st
import pandas as pd 
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# our Heading
st.write("""
# Explore Different ML Models and Datasets
Lets see which one is the best
""")

# lets put all datasets in one box and used a sidebar 
dataset_name = st.sidebar.selectbox(
    "Select Dataset",
    ("Iris", "Breast Cancer", "Wine")
)

# lets put all classifier in one box and used a sidebar
classifier_name = st.sidebar.selectbox(
    "Select Classifier",
    ("KNN", "SVM", "Random Forest")
)

# Now lets import the datasets before it we need to create a function
def get_dataset(dataset_name):
    data = None
    if dataset_name == "Iris":
        data = datasets.load_iris()
    elif dataset_name == "Wine":
        data = datasets.load_wine()
    else:
        data = datasets.load_breast_cancer()

    X = data.data
    y = data.target
    return X, y

# lets call the function
X, y = get_dataset(dataset_name)

# lets show the shape of the dataset and number of classes
st.write("Shape of dataset:", X.shape)
st.write("Number of classes:", len(set(y)))

# now lets add the parameters of different classifiers in user input
def add_parameter_ui(classifier_name):
    params = dict()  # create an empty dictionary

    if classifier_name == "SVM":
        C = st.sidebar.slider("C", 0.01, 10.0, 1.0)
        params["C"] = C  # its the degree of correct classification

    elif classifier_name == "KNN":
        K = st.sidebar.slider("K", 1, 15, 5)
        params["K"] = K  # its the number of nearest neighbors

    else:
        max_depth = st.sidebar.slider("max_depth", 2, 15, 5)
        n_estimators = st.sidebar.slider("n_estimators", 1, 100, 10)
        params["max_depth"] = max_depth  # depth of every tree that grow in random forest
        params["n_estimators"] = n_estimators

    return params

# now lets call the function
params = add_parameter_ui(classifier_name)

# now lets create classifier on the base of their name
def get_classifier(classifier_name, params):
    clf = None

    if classifier_name == "SVM":
        clf = SVC(C=params["C"])
    elif classifier_name == "KNN":
        clf = KNeighborsClassifier(n_neighbors=params["K"])
    else:
        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            random_state=1234
        )

    return clf

# now lets call the function
clf = get_classifier(classifier_name, params)

# now lets split the dataset into training and testing 80/20 ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1234
)

# now lets train the classifier
clf.fit(X_train, y_train)

# now lets make predictions
y_pred = clf.predict(X_test)

# now lets calculate the accuracy 
acc = accuracy_score(y_test, y_pred)

st.write(f"Classifier = {classifier_name}")
st.write(f"Accuracy = {acc:.2f}")


### Plot Datasets ####
# Now by using PCA, we will draw all the features in 2D plot
pca = PCA(2) # reduce the feature to 2 dimension
X_projected = pca.fit_transform(X)

# now we will split our data into 0 and 1

x1 = X_projected[:, 0]
x2 = X_projected[:, 1]

# 
fig = plt.figure()
plt.scatter(x1, x2, c=y, alpha=0.8, cmap="viridis")


plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")


# plt show

st.pyplot(fig)


