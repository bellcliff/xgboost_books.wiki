# Chapter 10 Monitor Training Performance and Early Stopping

Overfitting is a problem with sophisticated nonlinear learning algorithms like gradient boosting.

In this tutorial you will discover how you can use early stopping to limit overtting with
XGBoost in Python. After reading this tutorial, you will know:
- About early stopping as an approach to reducing overtting of training data.
- How to monitor the performance of an XGBoost model during training and plot the
learning curve.
- How to use early stopping to prematurely stop the training of an XGBoost model at an
optimal epoch.

Let's get started.

# 10.1 Early Stopping to Avoid Overtting

Early stopping is an approach to training complex machine learning models to avoid overtting.

It works by monitoring the performance of the model that is being trained on a separate test
dataset and stopping the training procedure once the performance on the test dataset has not
improved after a xed number of training iterations.

It avoids overtting by attempting to automatically select the inection point where perfor-
mance on the test dataset starts to decrease while performance on the training dataset continues
to improve as the model starts to overt. The performance measure may be the loss function
that is being optimized to train the model (such as logarithmic loss), or an external metric of
interest to the problem in general (such as classication accuracy).

# 10.2 Monitoring Training Performance With XGBoost
The XGBoost model can evaluate and report on the performance on a test set for the model
during training. It supports this capability by specifying both an test dataset and an evaluation
metric on the call to model.fit() when training the model and specifying verbose output. For
example, we can report on the binary classication error rate (error) on a standalone test set
(eval set) while training an XGBoost model as follows:

~~~
eval_set = [(X_test, y_test)]
model.fit(X_train, y_train, eval_metric="error", eval_set=eval_set, verbose=True)
Listing 10.1: Example of Evaluating a Validation Dataset During Training.
~~~

XGBoost supports a suite of evaluation metrics not limited to:
- rmse for root mean squared error.
- mae for mean absolute error.
- logloss for binary logarithmic loss and mlogloss for multiclass log loss (cross entropy).
- error for classication error.
- auc for area under ROC curve.

The full list is provided in the Learning Task Parameters section of the XGBoost Parameters
webpage1. For example, we can demonstrate how to track the performance of the training of
an XGBoost model on the Pima Indians onset of diabetes dataset (see Section 4.2). The full
example is provided below:

~~~
# monitor training performance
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
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.33, random_state=7)

# fit model on training data
model = XGBClassifier()
eval_set = [(X_test, y_test)]
model.fit(X_train, y_train, eval_metric="error", eval_set=eval_set, verbose=True)

# make predictions for test data
y_pred = model.predict(X_test)
predictions = [round(value) for value in y_pred]

# evaluate predictions
accuracy = accuracy_score(y_test, predictions)
print("Accuracy: %.2f%%" % (accuracy * 100.0))
Listing 10.2: Worked Example of Evaluating a Validation Dataset During Training.
~~~

Running this example trains the model on 67% of the data and evaluates the model every
training epoch on a 33% test dataset. The classication error is reported each iteration and
nally the classication accuracy is reported at the end. The output is provided below, truncated
for brevity. We can see that the classication error is reported each training iteration (after
each boosted tree is added to the model).

~~~
...
[89] validation_0-error:0.204724
[90] validation_0-error:0.208661
[91] validation_0-error:0.208661
[92] validation_0-error:0.208661
[93] validation_0-error:0.208661
[94] validation_0-error:0.208661
[95] validation_0-error:0.212598
[96] validation_0-error:0.204724
[97] validation_0-error:0.212598
[98] validation_0-error:0.216535
[99] validation_0-error:0.220472
Accuracy: 77.95%
Listing 10.3: Sample Output of Worked Example of Evaluating a Validation Dataset During
Training.
~~~

Reviewing all of the output, we can see that the model performance on the test set sits 
at
and even gets worse towards the end of training.

# 10.3 Evaluate XGBoost Models With Learning Curves

We can retrieve the performance of the model on the evaluation dataset and plot it to get
insight into how learning unfolded while training. We provide an array of X and y pairs to the
eval metric argument when tting our XGBoost model. In addition to a test set, we can also
provide the training dataset. This will provide a report on how well the model is performing on
both training and test sets during training. For example:

~~~
eval_set = [(X_train, y_train), (X_test, y_test)]
model.fit(X_train, y_train, eval_metric="error", eval_set=eval_set, verbose=True)
Listing 10.4: Example of Evaluating a Validation Dataset During Training.
~~~

In addition, the performance of the model on each evaluation set is stored and made available
by the model after training by calling the model.evals result() function. This returns a
dictionary of evaluation datasets and scores, for example:

~~~
results = model.evals_result()
print(results)
Listing 10.5: Retrieve and Print Validation Results Collected During Training.
This will print results like the following (truncated for brevity):
{
'validation_0': {'error': [0.259843, 0.26378, 0.26378, ...]},
'validation_1': {'error': [0.22179, 0.202335, 0.196498, ...]}
}
Listing 10.6: Sample Output of Validation Performance Results.

~~~

Each of validation 0 and validation 1 correspond to the order that datasets were provided
to the eval set argument in the call to fit(). A specic array of results, such as for the rst
dataset and the error metric can be accessed as follows:

~~~
results['validation_0']['error']
Listing 10.7: Access Validation Results By Dataset and Metric.
~~~

Additionally, we can specify more evaluation metrics to evaluate and collect by providing an
array of metrics to the eval metric argument of the fit() function. We can then use these
collected performance measures to create a line plot and gain further insight into how the model
behaved on train and test datasets over training epochs. Below is the complete code example
showing how the collected results can be visualized on a line plot.

~~~
# plot learning curve
from numpy import loadtxt
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from matplotlib import pyplot

# load data
dataset = loadtxt('pima-indians-diabetes.csv', delimiter=",")

# split data into X and y
X = dataset[:,0:8]
Y = dataset[:,8]

# split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.33, random_state=7)

# fit model on training data
model = XGBClassifier()
eval_set = [(X_train, y_train), (X_test, y_test)]
model.fit(X_train, y_train, eval_metric=["error", "logloss"], eval_set=eval_set,
verbose=True)

# make predictions for test data
y_pred = model.predict(X_test)
predictions = [round(value) for value in y_pred]

# evaluate predictions
accuracy = accuracy_score(y_test, predictions)
print("Accuracy: %.2f%%" % (accuracy * 100.0))

# retrieve performance metrics
results = model.evals_result()
epochs = len(results['validation_0']['error'])
x_axis = range(0, epochs)

# plot log loss
fig, ax = pyplot.subplots()
ax.plot(x_axis, results['validation_0']['logloss'], label='Train')
ax.plot(x_axis, results['validation_1']['logloss'], label='Test')
ax.legend()
pyplot.ylabel('Log Loss')
pyplot.title('XGBoost Log Loss')
pyplot.show()

# plot classification error
fig, ax = pyplot.subplots()
ax.plot(x_axis, results['validation_0']['error'], label='Train')
ax.plot(x_axis, results['validation_1']['error'], label='Test')
ax.legend()
pyplot.ylabel('Classification Error')
pyplot.title('XGBoost Classification Error')
pyplot.show()

Listing 10.8: Worked Example of Plotting Training and Validation Performance.
~~~

Running this code reports the classication error on both the train and test datasets each
epoch. We can turn this o by setting verbose=False (the default) in the call to the fit()
function. Two plots are created. The rst shows the logarithmic loss of the XGBoost model for
each epoch on the training and test datasets.

~~~
Figure 10.1: XGBoost Learning Curves For Log Loss

The second plot shows the classication error of the XGBoost model for each epoch on the
training and test datasets.

Figure 10.2: XGBoost Learning Curves For Classication Error

~~~

From reviewing the logloss plot, it looks like there is an opportunity to stop the learning
early, perhaps somewhere around epoch 20 to epoch 40. We see a similar story for classication
error, where error appears to go back up at around epoch 40.

# 10.4 Early Stopping With XGBoost

XGBoost supports early stopping after a xed number of iterations. In addition to specifying a
metric and test dataset for evaluation each epoch, you must specify a window of the number of
epochs over which no improvement is observed. This is specied in the early stopping rounds
parameter. For example, we can check for no improvement in logarithmic loss over the 10 epochs
as follows:

~~~

eval_set = [(X_test, y_test)]
model.fit(X_train, y_train, early_stopping_rounds=10, eval_metric="logloss",
eval_set=eval_set, verbose=True)
Listing 10.9: Example of Conguring Early Stopping.

If multiple evaluation datasets or multiple evaluation metrics are provided, then early
stopping will use the last in the list. Below provides a full example for completeness with early
stopping.

# early stopping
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
eval_set = [(X_test, y_test)]
model.fit(X_train, y_train, early_stopping_rounds=10, eval_metric="logloss",
eval_set=eval_set, verbose=True)

# make predictions for test data
y_pred = model.predict(X_test)
predictions = [round(value) for value in y_pred]

# evaluate predictions
accuracy = accuracy_score(y_test, predictions)
print("Accuracy: %.2f%%" % (accuracy * 100.0))
Listing 10.10: Worked Example of Early Stopping During Training.

Running the example provides the following output, truncated for brevity:
...
[35] validation_0-logloss:0.487962
[36] validation_0-logloss:0.488218
[37] validation_0-logloss:0.489582
[38] validation_0-logloss:0.489334
[39] validation_0-logloss:0.490969
[40] validation_0-logloss:0.48978
[41] validation_0-logloss:0.490704
[42] validation_0-logloss:0.492369
Stopping. Best iteration:
[32] validation_0-logloss:0.487297
Listing 10.11: Sample Output of Worked Example of Early Stopping During Training.

~~~

We can see that the model stopped training at epoch 42 (close to what we expected by
our manual judgment of learning curves) and that the model with the best loss was observed
at epoch 32. It is generally a good idea to select the early stopping rounds as a reasonable
function of the total number of training epochs (10% in this case) or attempt to correspond to
the period of in
ection points as might be observed on a plots of learning curves.

# 10.5 Summary

In this tutorial you discovered how to monitor the performance of an XGBoost model being
trained and to support early stopping to limit overtting. You learned:
- About the early stopping technique to stop model training before the model overts the
training data.
- How to monitor the performance of XGBoost models during training and to plot learning
curves.
- How to congure early stopping when training XGBoost models.

In the next tutorial, you will discover how XGBoost can be congured to use all of the CPU
cores of your system and how to best congure it to get the most from your hardware.