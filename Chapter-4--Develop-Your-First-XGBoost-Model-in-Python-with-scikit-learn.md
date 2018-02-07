# Chapter 4  Develop Your First XGBoost Model in Python with scikit-learn

XGBoost is an implementation of gradient boosted decision trees designed for speed and
performance that is dominative competitive machine learning. In this tutorial you will discover
how you can install and create your rst XGBoost model in Python. After reading this tutorial
you will know:
- How to install XGBoost on your system for use in Python.
- How to prepare data and train your rst XGBoost model.
- How to make predictions using your XGBoost model.

Let's get started.

# 4.1 Install XGBoost for Use in Python

Assuming you have a working SciPy environment, XGBoost can be installed easily using pip.
For example:

~~~

sudo pip install xgboost
Listing 4.1: Install XGBoost using pip.
To update your installation of XGBoost you can type:
sudo pip install --upgrade xgboost
Listing 4.2: Update XGBoost using pip.

~~~

An alternate way to install XGBoost if you cannot use pip or you want to run the latest code
from GitHub requires that you make a clone of the XGBoost project and perform a manual
build and installation. For example to build XGBoost without multithreading on Mac OS X
(with GCC already installed via macports or homebrew), you can type:

~~~

git clone --recursive https://github.com/dmlc/xgboost
cd xgboost
cp make/minimum.mk ./config.mk
make -j4
cd python-package
sudo python setup.py install
Listing 4.3: Build and Install XGBoost on Mac OS X.

~~~

Below are some resources to help you with the installation of the XGBoost library on your
platform.
 You can learn more about how to install XGBoost for dierent platforms on the XGBoost
Installation Guide.
http://xgboost.readthedocs.io/en/latest/build.html

 For up-to-date instructions for installing XGBoost for Python see the XGBoost Python
Package.
https://github.com/dmlc/xgboost/tree/master/python-package
XGBoost v0.6 is the latest at the time of writing and is used in this book.

# 4.2 Problem Description: Predict Onset of Diabetes

In this tutorial we are going to use the Pima Indians onset of diabetes dataset. This dataset is
comprised of 8 input variables that describe medical details of patients and one output variable
to indicate whether the patient will have an onset of diabetes within 5 years. You can learn
more about this dataset on the UCI Machine Learning Repository website1.

This is a good dataset for a rst XGBoost model because all of the input variables are
numeric and the problem is a simple binary classication problem. It is not necessarily a good
problem for the XGBoost algorithm because it is a relatively small dataset and an easy problem
to model.

~~~

6,148,72,35,0,33.6,0.627,50,1
1,85,66,29,0,26.6,0.351,31,0
8,183,64,0,0,23.3,0.672,32,1
1,89,66,23,94,28.1,0.167,21,0
0,137,40,35,168,43.1,2.288,33,1
Listing 4.4: Sample of the Pima Indians dataset.

~~~

Download this dataset2 and place it into your current working directory with the le name
pima-indians-diabetes.csv.

# 4.3 Load and Prepare Data

In this section we will load the data from le and prepare it for use for training and evaluating
an XGBoost model. We will start o by importing the classes and functions we intend to use in
this tutorial.

~~~
from numpy import loadtxt
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
Listing 4.5: Import Classes and Functions.

# load data
dataset = loadtxt('pima-indians-diabetes.csv', delimiter=",")
Listing 4.6: Load the Dataset.
We must separate the columns (attributes or features) of the dataset into input patterns (X)
and output patterns (Y). We can do this easily by specifying the column indices in the NumPy
array format.
# split data into X and y
X = dataset[:,0:8]
Y = dataset[:,8]
Listing 4.7: Separate Dataset into X and Y.

~~~

Finally, we must split the X and Y data into a training and test dataset. The training
set will be used to prepare the XGBoost model and the test set will be used to make new
predictions, from which we can evaluate the performance of the model. For this we will use
the train test split() function from the scikit-learn library. We also specify a seed for the
random number generator so that we always get the same split of data each time this example
is executed.

~~~
# split data into train and test sets
seed = 7
test_size = 0.33
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size,
random_state=seed)
Listing 4.8: Separate Dataset into Train and Test sets.

~~~

We are now ready to train our model.

# 4.4 Train the XGBoost Model

XGBoost provides a wrapper class to allow models to be treated like classiers or regressors in
the scikit-learn framework. This means we can use the full scikit-learn library with XGBoost
models. The XGBoost model for classication is called XGBClassifier. We can create and
t it to our training dataset. Models are t using the scikit-learn API and the model.fit()
function. Parameters for training the model can be passed to the model in the constructor.
Here, we use the sensible defaults.

~~~
# fit model on training data
model = XGBClassifier()
model.fit(X_train, y_train)
Listing 4.9: Fit the XGBoost model.

print(model)
Listing 4.10: Summarize the XGBoost model.
~~~

We are now ready to use the trained model to make predictions.

# 4.5 Make Predictions with XGBoost Model

We can make predictions using the t model on the test dataset. To make predictions we use
the scikit-learn function model.predict(). By default, the predictions made by XGBoost are
probabilities. Because this is a binary classication problem, each prediction is the probability
of the input pattern belonging to the rst class. We can easily convert them to binary class
values by rounding them to 0 or 1.

~~~
# make predictions for test data
y_pred = model.predict(X_test)
predictions = [round(value) for value in y_pred]
Listing 4.11: Make Predictions wit the XGBoost model.

# evaluate predictions
accuracy = accuracy_score(y_test, predictions)
print("Accuracy: %.2f%%" % (accuracy * 100.0))
Listing 4.12: Evaluate Accuracy of XGBoost Predictions.

~~~

4.6 Tie it All Together
We can tie all of these pieces together, below is the full code listing.

~~~
# First XGBoost model for Pima Indians dataset
from numpy import loadtxt
from xgboost import XGBClassifier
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

# make predictions for test data
y_pred = model.predict(X_test)
predictions = [round(value) for value in y_pred]

# evaluate predictions
accuracy = accuracy_score(y_test, predictions)
print("Accuracy: %.2f%%" % (accuracy * 100.0))
Listing 4.13: Complete Working Example of Your First XGBoost Model.
Running this example produces the following output.
Accuracy: 77.95%
Listing 4.14: Sample Output From First XGBoost Model.

~~~

This is a good accuracy score on this problem3, which we would expect, given the capabilities
of the model and the modest complexity of the problem.

# 4.7 Summary

In this tutorial you discovered how to develop your rst XGBoost model in Python. Specically,
you learned:
- How to install XGBoost on your system ready for use with Python.
- How to prepare data and train your rst XGBoost model on a standard machine learning
dataset.
- How to make predictions and evaluate the performance of a trained XGBoost model using
scikit-learn.

In the next tutorial, you will build upon these skills and learn how to best prepare your data
for modeling with XGBoost.