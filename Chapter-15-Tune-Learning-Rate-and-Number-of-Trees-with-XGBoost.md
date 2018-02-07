# Chapter 15 Tune Learning Rate and Number of Trees with XGBoost

A problem with gradient boosted decision trees is that they are quick to learn and overt
training data. One eective way to slow down learning in the gradient boosting model is to
use a learning rate, also called shrinkage (or eta in XGBoost documentation). In this tutorial
you will discover the eect of the learning rate in gradient boosting and how to tune it on your
machine learning problem using the XGBoost library in Python. After reading this tutorial you
will know:

~~~
 The eect learning rate has on the gradient boosting model.
 How to tune learning rate on your machine learning on your problem.
 How to tune the trade-o between the number of boosted trees and learning rate on your
problem.
~~~

Let's get started.

# 15.1 Slow Learning in Gradient Boosting with a Learning Rate

Gradient boosting involves creating and adding trees to the model sequentially. New trees are
created to correct the residual errors in the predictions from the existing sequence of trees.
The eect is that the model can quickly t, then overt the training dataset. A technique to
slow down the learning in the gradient boosting model is to apply a weighting factor for the
corrections by new trees when added to the model. This weighting is called the shrinkage factor
or the learning rate, depending on the literature or the tool.

Naive gradient boosting is the same as gradient boosting with shrinkage where the shrinkage
factor is set to 1.0. Setting values less than 1.0 has the eect of making less corrections for each
tree added to the model. This in turn results in more trees that must be added to the model. It
is common to have small values in the range of 0.1 to 0.3, as well as values less than 0.1. Let's
investigate the eect of the learning rate on a standard machine learning dataset.

# 15.2 Tuning Learning Rate

When creating gradient boosting models with XGBoost using the scikit-learn wrapper, the
learning rate parameter can be set to control the weighting of new trees added to the model.
We can use the grid search capability in scikit-learn to evaluate the eect on logarithmic loss of
training a gradient boosting model with dierent learning rate values. We will hold the number
of trees constant at the default of 100 and evaluate of suite of standard values for the learning
rate on the Otto dataset (see Section 11.1).

~~~
learning_rate = [0.0001, 0.001, 0.01, 0.1, 0.2, 0.3]
Listing 15.1: Example of Learning Rates to Evaluate.

There are 6 variations of learning rate to be tested and each variation will be evaluated
using 10-fold cross-validation, meaning that there is a total of 6  10 or 60 XGBoost models to
be trained and evaluated. The log loss for each learning rate will be printed as well as the value
that resulted in the best performance.

# XGBoost on Otto dataset, Tune learning_rate
from pandas import read_csv
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot

# load data
data = read_csv('train.csv')
dataset = data.values

# split data into X and y
X = dataset[:,0:94]
y = dataset[:,94]

# encode string class values as integers
label_encoded_y = LabelEncoder().fit_transform(y)

# grid search
model = XGBClassifier()
learning_rate = [0.0001, 0.001, 0.01, 0.1, 0.2, 0.3]
param_grid = dict(learning_rate=learning_rate)
kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=7)
grid_search = GridSearchCV(model, param_grid, scoring="neg_log_loss", n_jobs=-1, cv=kfold)
grid_result = grid_search.fit(X, label_encoded_y)

# summarize results
print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
means = grid_result.cv_results_['mean_test_score']
stds = grid_result.cv_results_['std_test_score']
params = grid_result.cv_results_['params']
for mean, stdev, param in zip(means, stds, params):
print("%f (%f) with: %r" % (mean, stdev, param))

# plot
pyplot.errorbar(learning_rate, means, yerr=stds)
pyplot.title("XGBoost learning_rate vs Log Loss")
pyplot.xlabel('learning_rate')
pyplot.ylabel('Log Loss')
pyplot.savefig('learning_rate.png')
Listing 15.2: Worked Example of Tuning the Learning Rate.

Running this example prints the best result as well as the log loss for each of the evaluated
learning rates.
Best: -0.001156 using {'learning_rate': 0.2}
-2.155497 (0.000081) with: {'learning_rate': 0.0001}
-1.841069 (0.000716) with: {'learning_rate': 0.001}
-0.597299 (0.000822) with: {'learning_rate': 0.01}
-0.001239 (0.001730) with: {'learning_rate': 0.1}
-0.001156 (0.001684) with: {'learning_rate': 0.2}
-0.001158 (0.001666) with: {'learning_rate': 0.3}
Listing 15.3: Sample Output of Worked Example of Tuning the Learning Rate.
~~~

Interestingly, we can see that the best learning rate was 0.2. This is a high learning rate and
it suggest that perhaps the default number of trees of 100 is too low and needs to be increased.
We can also plot the eect of the learning rate of the (inverted) log loss scores, although the
log10-like spread of chosen learning rate values means that most are squashed down the
left-hand side of the plot near zero.

~~~

Figure 15.1: Plot of the Results from Tuning the Learning Rate in XGBoost

~~~

Next, we will look at varying the number of trees whilst varying the learning rate.

# 15.3 Tuning Learning Rate and the Number of Trees

Smaller learning rates generally require more trees to be added to the model. We can explore
this relationship by evaluating a grid of parameter pairs. The number of decision trees will be
varied from 100 to 500 and the learning rate varied on a log10 scale from 0.0001 to 0.1.

~~~
n_estimators = [100, 200, 300, 400, 500]
learning_rate = [0.0001, 0.001, 0.01, 0.1]
Listing 15.4: Example of Learning Rates and Number of Trees to Evaluate.
~~~

There are 5 variations of n estimators and 4 variations of learning rate. Each combi-
nation will be evaluated using 10-fold cross-validation, so that is a total of 4  5  10 or 200
XGBoost models that must be trained and evaluated. The expectation is that for a given
learning rate, performance will improve and then plateau as the number of trees is increased.
The full code listing is provided below.

~~~

# XGBoost on Otto dataset, Tune learning_rate and n_estimators
from pandas import read_csv
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot
import numpy

# load data
data = read_csv('train.csv')
dataset = data.values

# split data into X and y
X = dataset[:,0:94]
y = dataset[:,94]

# encode string class values as integers
label_encoded_y = LabelEncoder().fit_transform(y)

# grid search
model = XGBClassifier()
n_estimators = [100, 200, 300, 400, 500]
learning_rate = [0.0001, 0.001, 0.01, 0.1]
param_grid = dict(learning_rate=learning_rate, n_estimators=n_estimators)
kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=7)
grid_search = GridSearchCV(model, param_grid, scoring="neg_log_loss", n_jobs=-1, cv=kfold)
grid_result = grid_search.fit(X, label_encoded_y)

# summarize results
print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
means = grid_result.cv_results_['mean_test_score']
stds = grid_result.cv_results_['std_test_score']
params = grid_result.cv_results_['params']
for mean, stdev, param in zip(means, stds, params):
print("%f (%f) with: %r" % (mean, stdev, param))

# plot results
scores = numpy.array(means).reshape(len(learning_rate), len(n_estimators))
for i, value in enumerate(learning_rate):
pyplot.plot(n_estimators, scores[i], label='learning_rate: ' + str(value))
pyplot.legend()
pyplot.xlabel('n_estimators')
pyplot.ylabel('Log Loss')
pyplot.savefig('n_estimators_vs_learning_rate.png')
Listing 15.5: Worked Example of Tuning the Learning Rate and Number of Trees.

Running the example prints the best combination as well as the log loss for each evaluated
pair.
Best: -0.001152 using {'n_estimators': 300, 'learning_rate': 0.1}
-2.155497 (0.000081) with: {'n_estimators': 100, 'learning_rate': 0.0001}
-2.115540 (0.000159) with: {'n_estimators': 200, 'learning_rate': 0.0001}
-2.077211 (0.000233) with: {'n_estimators': 300, 'learning_rate': 0.0001}
-2.040386 (0.000304) with: {'n_estimators': 400, 'learning_rate': 0.0001}
-2.004955 (0.000373) with: {'n_estimators': 500, 'learning_rate': 0.0001}
-1.841069 (0.000716) with: {'n_estimators': 100, 'learning_rate': 0.001}
-1.572384 (0.000692) with: {'n_estimators': 200, 'learning_rate': 0.001}
-1.364543 (0.000699) with: {'n_estimators': 300, 'learning_rate': 0.001}
-1.196490 (0.000713) with: {'n_estimators': 400, 'learning_rate': 0.001}
-1.056687 (0.000728) with: {'n_estimators': 500, 'learning_rate': 0.001}
-0.597299 (0.000822) with: {'n_estimators': 100, 'learning_rate': 0.01}
-0.214311 (0.000929) with: {'n_estimators': 200, 'learning_rate': 0.01}
-0.080729 (0.000982) with: {'n_estimators': 300, 'learning_rate': 0.01}
-0.030533 (0.000949) with: {'n_estimators': 400, 'learning_rate': 0.01}
-0.011769 (0.001071) with: {'n_estimators': 500, 'learning_rate': 0.01}
-0.001239 (0.001730) with: {'n_estimators': 100, 'learning_rate': 0.1}
-0.001153 (0.001702) with: {'n_estimators': 200, 'learning_rate': 0.1}
-0.001152 (0.001704) with: {'n_estimators': 300, 'learning_rate': 0.1}
-0.001153 (0.001708) with: {'n_estimators': 400, 'learning_rate': 0.1}
-0.001153 (0.001708) with: {'n_estimators': 500, 'learning_rate': 0.1}
Listing 15.6: Sample Output of Worked Example of Tuning the Learning Rate and Number of
Trees.
~~~

We can see that the best result observed was a learning rate of 0.1 with 300 trees. It is hard
to pick out trends from the raw data and small negative log loss results. Below is a plot of each
learning rate as a series showing log loss performance as the number of trees is varied.

~~~
Figure 15.2: Plot of the Results from Tuning the Learning Rate and Number of Trees in
XGBoost
~~~

We can see that the expected general trend holds, where the performance (inverted log loss)
improves as the number of trees is increased. Performance is generally poor for the smaller
learning rates, suggesting that a much larger number of trees may be required. We may need to
increase the number of trees to many thousands which may be quite computationally expensive.
The results for learning rate=0.1 are obscured due the large y-axis scale of the graph. We
can extract the performance measure for just learning rate=0.1 and plot them directly.

~~~
# Plot performance for learning_rate=0.1
from matplotlib import pyplot
n_estimators = [100, 200, 300, 400, 500]
loss = [-0.001239, -0.001153, -0.001152, -0.001153, -0.001153]
pyplot.plot(n_estimators, loss)
pyplot.xlabel('n_estimators')
pyplot.ylabel('Log Loss')
pyplot.title('XGBoost learning_rate=0.1 n_estimators vs Log Loss')
pyplot.show()
Listing 15.7: Plot Performance of learning rate
~~~

Running this code shows the increased performance as the number of trees are added,
followed by a plateau in performance across 400 and 500 trees.

~~~
Figure 15.3: Plot of Learning Rate=0.1 and varying the Number of Trees in XGBoost.
~~~

# 15.4 Summary

In this tutorial you discovered the eect of weighting the addition of new trees to a gradient
boosting model, called shrinkage or the learning rate. Specically, you learned:

~~~
 That adding a learning rate is intended to slow down the adaptation of the model to the
training data.
 How to evaluate a range of learning rate values on your machine learning problem.
 How to evaluate the relationship of varying both the number of trees and the learning
rate on your problem.
~~~

In the next tutorial you will discover how to tune the sampling methods for stochastic
gradient boosting models in XGBoost.