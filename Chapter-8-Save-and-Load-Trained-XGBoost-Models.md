# Chapter 8 Save and Load Trained XGBoost Models

XGBoost can be used to create some of the most performant models for tabular data using the
gradient boosting algorithm. Once trained, it is often a good practice to save your model to
le for later use in making predictions new test and validation datasets and entirely new data.
In this tutorial you will discover how to save your XGBoost models to le using the standard
Python pickle API. After completing this tutorial, you will know:
- How to save and later load your trained XGBoost model using pickle.
- How to save and later load your trained XGBoost model using joblib.

Let's get started.

# 8.1 Serialize Models with Pickle

Pickle is the standard way of serializing objects in Python. You can use the Python pickle
API1 to serialize your machine learning algorithms and save the serialized format to a le, for
example:

~~~
# save model to file
pickle.dump(model, open("pima.pickle.dat", "wb"))
Listing 8.1: Example Saving an XGBoost Model using Pickle.
Later you can load this le to deserialize your model and use it to make new predictions, for
example:

# load model from file
loaded_model = pickle.load(open("pima.pickle.dat", "rb"))
Listing 8.2: Example Loading an XGBoost Model using Pickle.


# Train XGBoost model, save to file using pickle, load and make predictions
from numpy import loadtxt
from xgboost import XGBClassifier
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# load data
dataset = loadtxt('pima-indians-diabetes.csv', delimiter=",")

# split data into X and y
X = dataset[:,0:8]
Y = dataset[:,8]

# split data into train and test sets
seed = 7
test_size = 0.33
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size,
random_state=seed)

# fit model on training data
model = XGBClassifier()
model.fit(X_train, y_train)

# save model to file
pickle.dump(model, open("pima.pickle.dat", "wb"))
print("Saved model to: pima.pickle.dat")

# some time later...
# load model from file
loaded_model = pickle.load(open("pima.pickle.dat", "rb"))
print("Loaded model from: pima.pickle.dat")

# make predictions for test data
y_pred = loaded_model.predict(X_test)
predictions = [round(value) for value in y_pred]

# evaluate predictions
accuracy = accuracy_score(y_test, predictions)
print("Accuracy: %.2f%%" % (accuracy * 100.0))
Listing 8.3: Worked Example of Saving and Loading an XGBoost Model with Pickle.

Running this example saves your trained XGBoost model to the pima.pickle.dat pickle
le in the current working directory. After loading the model and making predictions on the
test dataset, the accuracy of the model is printed.
Saved model to: pima.pickle.dat
Loaded model from: pima.pickle.dat
Accuracy: 77.95%
Listing 8.4: Sample Output From Worked Example of Saving and Loading an XGBoost Model
with Pickle.

~~~

# 8.2 Serialize Models with Joblib
Joblib is part of the SciPy ecosystem and provides utilities for pipelining Python jobs. The
Joblib API2 provides utilities for saving and loading Python objects that make use of NumPy
data structures, eciently. It may be a faster approach for you to use with very large models.

The API looks a lot like the pickle API, for example, you may save your trained model as
follows:

~~~
# save model to file
joblib.dump(model, "pima.joblib.dat")
Listing 8.5: Example Saving an XGBoost Model using Joblib.
You can later load the model from le and use it to make predictions as follows:
# load model from file
loaded_model = joblib.load("pima.joblib.dat")
Listing 8.6: Example Loading an XGBoost Model using Joblib.

~~~

The example below demonstrates how you can train an XGBoost model for classication on
the Pima Indians onset of diabetes dataset, save the model to le using Joblib and load it at a
later time in order to make predictions.

~~~
# Train XGBoost model, save to file using joblib, load and make predictions
from numpy import loadtxt
from xgboost import XGBClassifier
from sklearn.externals import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# load data
dataset = loadtxt('pima-indians-diabetes.csv', delimiter=",")

# split data into X and y
X = dataset[:,0:8]
Y = dataset[:,8]

# split data into train and test sets
seed = 7
test_size = 0.33
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size,
random_state=seed)

# fit model on training data
model = XGBClassifier()
model.fit(X_train, y_train)

# save model to file
joblib.dump(model, "pima.joblib.dat")
print("Saved model to: pima.joblib.dat")

# some time later...
# load model from file
loaded_model = joblib.load("pima.joblib.dat")
print("Loaded model from: pima.joblib.dat")

# make predictions for test data
y_pred = loaded_model.predict(X_test)
predictions = [round(value) for value in y_pred]

# evaluate predictions
accuracy = accuracy_score(y_test, predictions)
print("Accuracy: %.2f%%" % (accuracy * 100.0))
Listing 8.7: Worked Example of Saving and Loading an XGBoost Model with Joblib.

~~~

Running the example saves the model to le as pima.joblib.dat in the current working
directory and also creates one le for each NumPy array within the model (in this case two
additional les).

~~~
pima.joblib.dat
pima.joblib.dat_01.npy
pima.joblib.dat_02.npy
Listing 8.8: List of Files Created When Serializing a Model with Joblib.

After the model is loaded, it is evaluated on the test dataset and the accuracy of the
predictions is printed.
Saved model to: pima.joblib.dat
Loaded model from: pima.joblib.dat
Accuracy: 77.95%
Listing 8.9: Sample Output From Worked Example of Saving and Loading an XGBoost Model
with Joblib.
~~~

# 8.3 Summary

In this tutorial you discovered how to serialize your trained XGBoost models and later load
them in order to make predictions. Specically, you learned:
- How to serialize and later load your trained XGBoost model using the pickle API.
- How to serialize and later load your trained XGBoost model using the Joblib API.

In the next tutorial you will discover how you can use feature importance calculated by an
XGBoost model to better understand your dataset and even perform feature selection.