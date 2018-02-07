# Chapter 14 Tune the Number and Size of Decision Trees with XGBoost

Gradient boosting involves the creation and addition of decision trees sequentially, each at-
tempting to correct the mistakes of the learners that came before it. This raises the question as
to how many trees (weak learners or estimators) to congure in your gradient boosting model
and how big each tree should be. In this tutorial you will discover how to design a systematic
experiment to select the number and size of decision trees to use on your problem. After reading
this tutorial you will know:

~~~
 How to evaluate the eect of adding more decision trees to your XGBoost model.
 How to evaluate the eect of creating larger decision trees to your XGBoost model.
 How to investigate the relationship between the number and depth of trees on your
problem.
~~~

Let's get started.

# 14.1 Tune the Number of Decision Trees

Most implementations of gradient boosting are congured by default with a relatively small
number of trees, such as hundreds or thousands. The general reason is that on most problems,
adding more trees beyond a limit does not improve the performance of the model. The reason
is in the way that the boosted tree model is constructed, sequentially where each new tree
attempts to model and correct for the errors made by the sequence of previous trees. Quickly,
the model reaches a point of diminishing returns.

We can demonstrate this point of diminishing returns easily on the Otto dataset (see
Section 11.1). The number of trees (or rounds) in an XGBoost model is specied to the
XGBClassifier or XGBRegressor class in the n estimators argument. The default in the
XGBoost library is 100. Using scikit-learn we can perform a grid search of the n estimators
model parameter, evaluating a series of values from 50 to 350 with a step size of 50 (50, 150,
200, 250, 300, 350).

~~~
# grid search
model = XGBClassifier()
n_estimators = range(50, 400, 50)
param_grid = dict(n_estimators=n_estimators)
kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=7)
grid_search = GridSearchCV(model, param_grid, scoring="neg_log_loss", n_jobs=-1, cv=kfold)
result = grid_search.fit(X, label_encoded_y)
Listing 14.1: Example of Grid Searching the Number of Trees.
We can perform this grid search on the Otto dataset, using 10-fold cross-validation, requiring
60 models to be trained (6 congurations  10 folds). The full code listing is provided below
for completeness.

# XGBoost on Otto dataset, Tune n_estimators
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
n_estimators = range(50, 400, 50)
param_grid = dict(n_estimators=n_estimators)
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
pyplot.errorbar(n_estimators, means, yerr=stds)
pyplot.title("XGBoost n_estimators vs Log Loss")
pyplot.xlabel('n_estimators')
pyplot.ylabel('Log Loss')
pyplot.savefig('n_estimators.png')
Listing 14.2: Worked Example of Tuning the Number of Trees.

Running this example prints the following results.
Best: -0.001152 using {'n_estimators': 250}
-0.010970 (0.001083) with: {'n_estimators': 50}
-0.001239 (0.001730) with: {'n_estimators': 100}
14.1. Tune the Number of Decision Trees 84
-0.001163 (0.001715) with: {'n_estimators': 150}
-0.001153 (0.001702) with: {'n_estimators': 200}
-0.001152 (0.001702) with: {'n_estimators': 250}
-0.001152 (0.001704) with: {'n_estimators': 300}
-0.001153 (0.001706) with: {'n_estimators': 350}
Listing 14.3: Sample Output of Worked Example of Tuning the Number of Trees.

~~~

We can see that the cross-validation log loss scores are negative. This is because the scikit-
learn cross-validation framework inverted them. The reason is that internally, the framework
requires that all metrics that are being optimized are to be maximized, whereas log loss is a
minimization metric. It can easily be made maximizing by inverting the scores.
The best number of trees was n estimators=250 resulting in a log loss of 0.001152, but
really not a signicant dierence from n estimators=200. In fact, there is not a large relative
dierence in the number of trees between 100 and 350 if we plot the results. Below is line graph
showing the relationship between the number of trees and mean (inverted) logarithmic loss,
with the standard deviation shown as error bars.

~~~
Figure 14.1: Plot of the Results from Tuning the Number of Trees in XGBoost
~~~

# 14.2 Tune the Size of Decision Trees

In gradient boosting, we can control the size of decision trees, also called the number of layers
or the depth. Shallow trees are expected to have poor performance because they capture few
details of the problem and are generally referred to as weak learners. Deeper trees generally
capture too many details of the problem and overt the training dataset, limiting the ability
to make good predictions on new data. Generally, boosting algorithms are congured with
weak learners, decision trees with few layers, sometimes as simple as just a root node, also
called a decision stump rather than a decision tree. The maximum depth can be specied in the
XGBClassifier and XGBRegressor wrapper classes for XGBoost in the max depth parameter.
This parameter takes an integer value and defaults to a value of 3.

~~~
model = XGBClassifier(max_depth=3)
Listing 14.4: Example of Setting the Max Tree Depth.
~~~

We can tune this hyperparameter of XGBoost using the grid search infrastructure in scikit-
learn on the Otto dataset. Below we evaluate odd values for max depth between 1 and 9 (1, 3,
5, 7, 9). Each of the 5 congurations is evaluated using 10-fold cross-validation, resulting in 50
models being constructed. The full code listing is provided below for completeness.

~~~
# XGBoost on Otto dataset, Tune max_depth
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
max_depth = range(1, 11, 2)
print(max_depth)
param_grid = dict(max_depth=max_depth)
kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=7)
grid_search = GridSearchCV(model, param_grid, scoring="neg_log_loss", n_jobs=-1, cv=kfold,
verbose=1)
grid_result = grid_search.fit(X, label_encoded_y)

# summarize results
print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
means = grid_result.cv_results_['mean_test_score']
stds = grid_result.cv_results_['std_test_score']
params = grid_result.cv_results_['params']
for mean, stdev, param in zip(means, stds, params):
print("%f (%f) with: %r" % (mean, stdev, param))

# plot
pyplot.errorbar(max_depth, means, yerr=stds)
pyplot.title("XGBoost max_depth vs Log Loss")
pyplot.xlabel('max_depth')
pyplot.ylabel('Log Loss')
pyplot.savefig('max_depth.png')
Listing 14.5: Worked Example of Tuning the Tree Depth.

Running this example prints the log loss for each max depth. The optimal conguration was
max depth=5 resulting in a log loss of 0.001236.
Best: -0.001236 using {'max_depth': 5}
-0.026235 (0.000898) with: {'max_depth': 1}
-0.001239 (0.001730) with: {'max_depth': 3}
-0.001236 (0.001701) with: {'max_depth': 5}
-0.001237 (0.001701) with: {'max_depth': 7}
-0.001237 (0.001701) with: {'max_depth': 9}
Listing 14.6: Sample Output of Worked Example of Tuning the Tree Depth.
~~~

Reviewing the plot of log loss scores, we can see a marked jump from max depth=1 to
max depth=3 then pretty even performance for the rest the values of max depth. Although the
best score was observed for max depth=5, it is interesting to note that there was practically little
dierence between using max depth=3 or max depth=7. This suggests a point of diminishing
returns in max depth on a problem that you can tease out using grid search. A graph of
max depth values is plotted against (inverted) logarithmic loss below.

~~~
Figure 14.2: Plot of the Results from Tuning the Tree Size in XGBoost
~~~

# 14.3 Tune The Number and Size of Trees

There is a relationship between the number of trees in the model and the depth of each tree.
We would expect that deeper trees would result in fewer trees being required in the model, and
the inverse where simpler trees (such as decision stumps) require many more trees to achieve
similar results. We can investigate this relationship by evaluating a grid of n estimators and
max depth conguration values. To avoid the evaluation taking too long, we will limit the total
number of conguration values evaluated. Parameters were chosen to tease out the relationship
rather than optimize the model.

We will create a grid of 4 dierent n estimators values (50, 100, 150, 200) and 4 dierent
max depth values (2, 4, 6, 8) and each combination will be evaluated using 10-fold cross-
validation. A total of 4  4  10 or 160 models will be trained and evaluated. The full code
listing is provided below.

~~~
# XGBoost on Otto dataset, Tune n_estimators and max_depth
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
n_estimators = [50, 100, 150, 200]
max_depth = [2, 4, 6, 8]
print(max_depth)
param_grid = dict(max_depth=max_depth, n_estimators=n_estimators)
kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=7)
grid_search = GridSearchCV(model, param_grid, scoring="neg_log_loss", n_jobs=-1, cv=kfold,
verbose=1)
grid_result = grid_search.fit(X, label_encoded_y)

# summarize results
print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
means = grid_result.cv_results_['mean_test_score']
stds = grid_result.cv_results_['std_test_score']
params = grid_result.cv_results_['params']
for mean, stdev, param in zip(means, stds, params):
print("%f (%f) with: %r" % (mean, stdev, param))

# plot results
scores = numpy.array(means).reshape(len(max_depth), len(n_estimators))
for i, value in enumerate(max_depth):
pyplot.plot(n_estimators, scores[i], label='depth: ' + str(value))
pyplot.legend()
pyplot.xlabel('n_estimators')
pyplot.ylabel('Log Loss')
pyplot.savefig('n_estimators_vs_max_depth.png')
Listing 14.7: Worked Example of Tuning the Number of Trees and Tree Depth.

Running the code produces a listing of the logloss for each parameter pair.
Best: -0.001141 using {'n_estimators': 200, 'max_depth': 4}
-0.012127 (0.001130) with: {'n_estimators': 50, 'max_depth': 2}
-0.001351 (0.001825) with: {'n_estimators': 100, 'max_depth': 2}
-0.001278 (0.001812) with: {'n_estimators': 150, 'max_depth': 2}
-0.001266 (0.001796) with: {'n_estimators': 200, 'max_depth': 2}
-0.010545 (0.001083) with: {'n_estimators': 50, 'max_depth': 4}
-0.001226 (0.001721) with: {'n_estimators': 100, 'max_depth': 4}
-0.001150 (0.001704) with: {'n_estimators': 150, 'max_depth': 4}
-0.001141 (0.001693) with: {'n_estimators': 200, 'max_depth': 4}
-0.010341 (0.001059) with: {'n_estimators': 50, 'max_depth': 6}
-0.001237 (0.001701) with: {'n_estimators': 100, 'max_depth': 6}
-0.001163 (0.001688) with: {'n_estimators': 150, 'max_depth': 6}
-0.001154 (0.001679) with: {'n_estimators': 200, 'max_depth': 6}
-0.010342 (0.001059) with: {'n_estimators': 50, 'max_depth': 8}
-0.001237 (0.001701) with: {'n_estimators': 100, 'max_depth': 8}
-0.001161 (0.001688) with: {'n_estimators': 150, 'max_depth': 8}

-0.001153 (0.001679) with: {'n_estimators': 200, 'max_depth': 8}

Listing 14.8: Sample Output of Worked Example of Tuning the Number of Trees and Tree
Depth.
~~~

We can see that the best result was achieved with a n estimators=200 and max depth=4,
similar to the best values found from the previous two rounds of standalone parameter tun-
ing (n estimators=250, max depth=5). We can plot the relationship between each series of
max depth values for a given n estimators.

~~~
Figure 14.3: Plot of the Results from Tining the Number of Trees and Max Tree Depth in
XGBoost.
~~~

The lines overlap making it hard to see the relationship, but generally we can see the
interaction we expect. Fewer boosted trees are required with increased tree depth. Further, we
would expect the increase complexity provided by deeper individual trees to result in greater
overtting of the training data which would be exacerbated by having more trees, in turn
resulting in a lower cross-validation score. We don't see this here as our trees are not that deep
nor do we have too many. Exploring this expectation is left as an exercise you could explore
yourself.

# 14.4 Summary
In this tutorial you discovered how to tune the number and depth of decision trees when using
gradient boosting with XGBoost in Python. Specically you learned:
 
~~~
 How to tune the number of decision trees in an XGBoost model.
 How to tune the depth of decision trees in an XGBoost model.
 How to jointly tune the number of trees and tree depth in an XGBoost model.
~~~

In the next tutorial you will discover how you can tune the learning rate and number of
trees in an XGBoost model