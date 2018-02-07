# Chapter 9 Feature Importance With XGBoost and Feature Selection

A benet of using ensembles of decision tree methods like gradient boosting is that they can
automatically provide estimates of feature importance from a trained predictive model. In this
tutorial you will discover how you can estimate the importance of features for a predictive
modeling problem using the XGBoost library in Python. After reading this tutorial you will
know:

- How feature importance is calculated using the gradient boosting algorithm.
- How to plot feature importance in Python calculated by the XGBoost model.
- How to use feature importance calculated by XGBoost to perform feature selection.

Let's get started.

# 9.1 Feature Importance in Gradient Boosting

A benet of using gradient boosting is that after the boosted trees are constructed, it is relatively
straightforward to retrieve importance scores for each attribute. Generally, importance provides
a score that indicates how useful or valuable each feature was in the construction of the boosted
decision trees within the model. The more an attribute is used to make key decisions with
decision trees, the higher its relative importance. This importance is calculated explicitly for
each attribute in the dataset, allowing attributes to be ranked and compared to each other.

Importance is calculated for a single decision tree by the amount that each attribute split
point improves the performance measure, weighted by the number of observations the node is
responsible for. The performance measure may be the purity (Gini index) used to select the
split points or another more specic error function. The feature importances are then averaged
across all of the decision trees within the model. For more technical information on how feature
importance is calculated in boosted decision trees, see Section 10.13.1 Relative Importance of
Predictor Variables of the book The Elements of Statistical Learning: Data Mining, Inference,
and Prediction, page 367.

# 9.2 Manually Plot Feature Importance

A trained XGBoost model automatically calculates feature importance on your predictive
modeling problem. These importance scores are available in the feature importances member
variable of the trained model. For example, they can be printed directly as follows:

~~~
print(model.feature_importances_)
Listing 9.1: Example of Printing Feature Importances from an XGBoost Model.

We can plot these scores on a bar chart directly to get a visual indication of the relative
importance of each feature in the dataset. For example:

# plot
pyplot.bar(range(len(model.feature_importances_)), model.feature_importances_)
pyplot.show()
Listing 9.2: Example of Plotting Feature Importances from an XGBoost Model.

We can demonstrate this by training an XGBoost model on the Pima Indians onset of diabetes
dataset (see Section 4.2) and creating a bar chart from the calculated feature importances.

# plot feature importance manually
from numpy import loadtxt
from xgboost import XGBClassifier
from matplotlib import pyplot

# load data
dataset = loadtxt('pima-indians-diabetes.csv', delimiter=",")

# split data into X and y
X = dataset[:,0:8]
y = dataset[:,8]

# fit model on training data
model = XGBClassifier()
model.fit(X, y)

# feature importance
print(model.feature_importances_)

# plot
pyplot.bar(range(len(model.feature_importances_)), model.feature_importances_)
pyplot.show()
Listing 9.3: Worked Example of Manually Plotting Feature Importance.

Running this example rst outputs the importance scores:
[ 0.089701 0 .17109634 0 .08139535 0 .04651163 0 .10465116 0 .2026578 0.1627907
0 .14119601]
Listing 9.4: Print of Raw Importance Scores.

~~~

We also get a bar chart of the relative importances.

# 9.3. Using theBuilt-in XGBoost Feature Importance Plot 46

~~~
Figure 9.1: Manual Bar Chart of XGBoost Feature Importance
~~~

A downside of this plot is that the features are ordered by their input index rather than
their importance. We could sort the features before plotting. Thankfully, there is a built in plot
function to help us.

# 9.3 Using theBuilt-in XGBoost Feature Importance Plot

The XGBoost library provides a built-in function to plot features ordered by their importance.
The function is called plot importance() and can be used as follows:

~~~
# plot feature importance
plot_importance(model)
pyplot.show()
Listing 9.5: Example of Built-in Function To Plot Feature Importances.

For example, below is a complete code listing plotting the feature importance for the Pima
Indians dataset using the built-in plot importance() function.

# plot feature importance using built-in function
from numpy import loadtxt
from xgboost import XGBClassifier
from xgboost import plot_importance
from matplotlib import pyplot

# load data
dataset = loadtxt('pima-indians-diabetes.csv', delimiter=",")

# split data into X and y
X = dataset[:,0:8]
y = dataset[:,8]

# fit model on training data
model = XGBClassifier()
model.fit(X, y)

# plot feature importance
plot_importance(model)
pyplot.show()
Listing 9.6: Worked Example of Automatically Plotting Feature Importance.

Running the example gives us a more useful bar chart.

Figure 9.2: Bar Chart of XGBoost Feature Importance
~~~

You can see that features are automatically named according to their index in the input
array (X) from F0 to F7. Manually mapping these indices to names in the problem description1,
we can see that the plot shows F5 (body mass index) has the highest importance and F3 (skin
fold thickness) has the lowest importance.

# 9.4 Feature Selection with XGBoost Feature Importance Scores

Feature importance scores can be used for feature selection in scikit-learn. This is done using
the SelectFromModel class that takes a model and can transform a dataset into a subset with
selected features. This class can take a pre-trained model, such as one trained on the entire
training dataset. It can then use a threshold to decide which features to select. This threshold is
used when you call the transform() function on the SelectFromModel instance to consistently
select the same features on the training dataset and the test dataset.

In the example below we rst train and then evaluate an XGBoost model on the entire
training dataset and test datasets respectively. Using the feature importances calculated from
the training dataset, we then wrap the model in a SelectFromModel instance. We use this to
select features on the training dataset, train a model from the selected subset of features, then
evaluate the model on the testset, subject to the same feature selection scheme. For example:

~~~
# select features using threshold
selection = SelectFromModel(model, threshold=thresh, prefit=True)
select_X_train = selection.transform(X_train)

# train model
selection_model = XGBClassifier()
selection_model.fit(select_X_train, y_train)

# eval model
select_X_test = selection.transform(X_test)
y_pred = selection_model.predict(select_X_test)
Listing 9.7: Example of Feature Selection Using XGBoost Feature Importance.

For interest, we can test multiple thresholds for selecting features by feature importance.
Specically, the feature importance of each input variable, essentially allowing us to test each
subset of features by importance, starting with all features and ending with a subset with the
most important feature. The complete code listing is provided below.

# use feature importance for feature selection
from numpy import loadtxt
from numpy import sort
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.feature_selection import SelectFromModel

# load data
dataset = loadtxt('pima-indians-diabetes.csv', delimiter=",")

# split data into X and y
X = dataset[:,0:8]
Y = dataset[:,8]

# split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.33, random_state=7)

# fit model on all training data
model = XGBClassifier()
model.fit(X_train, y_train)

# make predictions for test data and evaluate
y_pred = model.predict(X_test)
predictions = [round(value) for value in y_pred]
accuracy = accuracy_score(y_test, predictions)
print("Accuracy: %.2f%%" % (accuracy * 100.0))

# Fit model using each importance as a threshold
thresholds = sort(model.feature_importances_)
for thresh in thresholds:

# select features using threshold
selection = SelectFromModel(model, threshold=thresh, prefit=True)
select_X_train = selection.transform(X_train)

# train model
selection_model = XGBClassifier()
selection_model.fit(select_X_train, y_train)

# eval model
select_X_test = selection.transform(X_test)
y_pred = selection_model.predict(select_X_test)
predictions = [round(value) for value in y_pred]
accuracy = accuracy_score(y_test, predictions)
print("Thresh=%.3f, n=%d, Accuracy: %.2f%%" % (thresh, select_X_train.shape[1],
accuracy*100.0))
Listing 9.8: Worked Example of Feature Selection Using XGBoost Feature Importance.

Running this example prints the following output:
Accuracy: 77.95%
Thresh=0.071, n=8, Accuracy: 77.95%
Thresh=0.073, n=7, Accuracy: 76.38%
Thresh=0.084, n=6, Accuracy: 77.56%
Thresh=0.090, n=5, Accuracy: 76.38%
Thresh=0.128, n=4, Accuracy: 76.38%
Thresh=0.160, n=3, Accuracy: 74.80%
Thresh=0.186, n=2, Accuracy: 71.65%
Thresh=0.208, n=1, Accuracy: 63.78%
Listing 9.9: Output of Model Performance With Feature Subsets by Importance Scores.

~~~

We can see that the performance of the model generally decreases with the number of
selected features. On this problem there is a trade-o of features to test set accuracy and we
could decide to take a less complex model (fewer attributes such as n=4) and accept a modest
decrease in estimated accuracy from 77.95% down to 76.38%. This is likely to be a wash on such
a small dataset, but may be a more useful strategy on a larger dataset and using cross-validation
as the model evaluation scheme.

# 9.5 Summary

In this tutorial you discovered how to access features and use importance in a trained XGBoost
gradient boosting model. Specically, you learned:
- What feature importance is and generally how it is calculated in XGBoost.
- How to access and plot feature importance scores from an XGBoost model.
- How to use feature importance from an XGBoost model for feature selection.

In the next tutorial you will discover how to can monitor the performance of a model as it is
being trained and congure training to stop early under specic criteria.