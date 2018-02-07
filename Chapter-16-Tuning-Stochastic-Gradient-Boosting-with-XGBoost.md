# Chapter 16 Tuning Stochastic Gradient Boosting with XGBoost
A simple technique for ensembling decision trees involves training trees on subsamples of the
training dataset. Subsets of the rows in the training data can be taken to train individual trees
called bagging. When subsets of rows of the training data are also taken when calculating each
split point, this is called random forest. These techniques can also be used in the gradient tree
boosting model in a technique called stochastic gradient boosting. In this tutorial you will
discover stochastic gradient boosting and how to tune the sampling parameters using XGBoost
with scikit-learn in Python. After reading this tutorial you will know:

~~~
 The rationale behind training trees on subsamples of data and how this can be used in
gradient boosting.
 How to tune row-based subsampling in XGBoost using scikit-learn.
 How to tune column-based subsampling by both tree and split-point in XGBoost.
~~~

Let's get started.

# 16.1 Stochastic Gradient Boosting

Gradient boosting is a greedy procedure. New decision trees are added to the model to correct
the residual error of the existing model. Each decision tree is created using a greedy search
procedure to select split points that best minimize an objective function. This can result in
trees that use the same attributes and even the same split points again and again. Bagging
is a technique where a collection of decision trees are created, each from a dierent random
subset of rows from the training data. The eect is that better performance is achieved from
the ensemble of trees because the randomness in the sample allows slightly dierent trees to be
created, adding variance to the ensembled predictions.

Random forest takes this one step further, by allowing the features (columns) to be subsam-
pled when choosing split points, adding further variance to the ensemble of trees. These same
techniques can be used in the construction of decision trees in gradient boosting in a variation
called stochastic gradient boosting. It is common to use aggressive sub-samples of the training
data such as 40% to 80%.

# 16.2 Tutorial Overview
In this tutorial we are going to look at the eect of dierent subsampling techniques in gradient
boosting. We will tune three dierent 
avors of stochastic gradient boosting supported by the
XGBoost library in Python, specically:
~~~
1. Subsampling of rows in the dataset when creating each tree.
2. Subsampling of columns in the dataset when creating each tree.
3. Subsampling of columns for each split in the dataset when creating each tree.
~~~

# 16.3 Tuning Row Subsampling
Row subsampling involves selecting a random sample of the training dataset without replacement.
Row subsampling can be specied in the scikit-learn wrapper of the XGBoost class in the
subsample parameter. The default is 1.0 which is no sub-sampling. We can use the grid search
capability built into scikit-learn to evaluate the eect of dierent subsample values from 0.1 to
1.0 on the Otto dataset (see Section 11.1).

~~~
[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
Listing 16.1: Example of Row Sampling Rates To Evaluate.
There are 9 variations of subsample and each model will be evaluated using 10-fold cross-
validation, meaning that 9  10 or 90 models need to be trained and tested. The complete code
listing is provided below.
# XGBoost on Otto dataset, tune subsample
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
subsample = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
param_grid = dict(subsample=subsample)
kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=7)
grid_search = GridSearchCV(model, param_grid, scoring="neg_log_loss", n_jobs=-1, cv=kfold)
grid_result = grid_search.fit(X, label_encoded_y)
# summarize results
print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
16.3. Tuning Row Subsampling 100
means = grid_result.cv_results_['mean_test_score']
stds = grid_result.cv_results_['std_test_score']
params = grid_result.cv_results_['params']
for mean, stdev, param in zip(means, stds, params):
print("%f (%f) with: %r" % (mean, stdev, param))
# plot
pyplot.errorbar(subsample, means, yerr=stds)
pyplot.title("XGBoost subsample vs Log Loss")
pyplot.xlabel('subsample')
pyplot.ylabel('Log Loss')
pyplot.savefig('subsample.png')
Listing 16.2: Worked Example of Tuning the Row Sampling Rate.
Running this example prints the best conguration as well as the log loss for each tested
conguration. We can see that the best results achieved were 0.3, or training trees using a 30%
sample of the training dataset.
Best: -0.000647 using {'subsample': 0.3}
-0.001156 (0.000286) with: {'subsample': 0.1}
-0.000765 (0.000430) with: {'subsample': 0.2}
-0.000647 (0.000471) with: {'subsample': 0.3}
-0.000659 (0.000635) with: {'subsample': 0.4}
-0.000717 (0.000849) with: {'subsample': 0.5}
-0.000773 (0.000998) with: {'subsample': 0.6}
-0.000877 (0.001179) with: {'subsample': 0.7}
-0.001007 (0.001371) with: {'subsample': 0.8}
-0.001239 (0.001730) with: {'subsample': 1.0}
Listing 16.3: Sample Output of Worked Example of Tuning the Row Sampling Rate.
~~~

We can plot these mean and standard deviation log loss values to get a better understanding
of how performance varies with the subsample value.


Figure 16.1: Plot of the Results from Tuning the Row Sample Rate in XGBoost

We can see that indeed 30% has the best mean performance, but we can also see that as
the ratio increased, the variance in performance grows quite markedly. It is interesting to note
that the mean performance of all subsample values outperforms the mean performance without
subsampling (subsample=1.0).

# 16.4 Tuning Column Subsampling By Tree

We can also create a random sample of the features (or columns) to use prior to creating each
decision tree in the boosted model. In the XGBoost wrapper for scikit-learn, this is controlled
by the colsample bytree parameter. The default value is 1.0 meaning that all columns are
used in each decision tree. We can evaluate values for colsample bytree between 0.1 and 1.0
incrementing by 0.1.

~~~
[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
Listing 16.4: Example of Column Sampling Rates By Tree To Evaluate.
The full code listing is provided below.
# XGBoost on Otto dataset, tune colsample_bytree
from pandas import read_csv
from xgboost import XGBClassifier
16.4. Tuning Column Subsampling By Tree 102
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
colsample_bytree = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
param_grid = dict(colsample_bytree=colsample_bytree)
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
pyplot.errorbar(colsample_bytree, means, yerr=stds)
pyplot.title("XGBoost colsample_bytree vs Log Loss")
pyplot.xlabel('colsample_bytree')
pyplot.ylabel('Log Loss')
pyplot.savefig('colsample_bytree.png')
Listing 16.5: Worked Example of Tuning the Column Sampling Rate By Tree.
Running this example prints the best conguration as well as the log loss for each tested
conguration. We can see that the best performance for the model was colsample bytree=1.0.
This suggests that subsampling columns on this problem does not add value.
Best: -0.001239 using {'colsample_bytree': 1.0}
-0.298955 (0.002177) with: {'colsample_bytree': 0.1}
-0.092441 (0.000798) with: {'colsample_bytree': 0.2}
-0.029993 (0.000459) with: {'colsample_bytree': 0.3}
-0.010435 (0.000669) with: {'colsample_bytree': 0.4}
-0.004176 (0.000916) with: {'colsample_bytree': 0.5}
-0.002614 (0.001062) with: {'colsample_bytree': 0.6}
-0.001694 (0.001221) with: {'colsample_bytree': 0.7}
-0.001306 (0.001435) with: {'colsample_bytree': 0.8}
-0.001239 (0.001730) with: {'colsample_bytree': 1.0}
Listing 16.6: Sample Output of Worked Example of Tuning the Column Sampling Rate By
Tree.
Plotting the results, we can see the performance of the model plateau (at least at this scale)
with values between 0.5 to 1.0.
Figure 16.2: Plot of the Results from Tuning the Column Sample Rate By Tree in XGBoost
~~~

# 16.5 Tuning Column Subsampling By Split

Rather than subsample the columns once for each tree, we can subsample them at each split
in the decision tree. In principle, this is the approach used in random forest. We can set the
size of the sample of columns used at each split in the colsample bylevel parameter in the
XGBoost wrapper classes for scikit-learn. As before, we will vary the ratio from 10% to the
default of 100%. The full code listing is provided below.

~~~
# XGBoost on Otto dataset, tune colsample_bylevel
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
colsample_bylevel = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
param_grid = dict(colsample_bylevel=colsample_bylevel)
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
pyplot.errorbar(colsample_bylevel, means, yerr=stds)
pyplot.title("XGBoost colsample_bylevel vs Log Loss")
pyplot.xlabel('colsample_bylevel')
pyplot.ylabel('Log Loss')
pyplot.savefig('colsample_bylevel.png')
Listing 16.7: Worked Example of Tuning the Column Sampling Rate By Split.
Running this example prints the best conguration as well as the log loss for each tested
conguration. We can see that the best results were achieved by setting colsample bylevel
to 70%, resulting in an (inverted) log loss of -0.001062, which is better than -0.001239 seen
when setting the per-tree column sampling to 100%. This suggest to not give up on column
subsampling if per-tree results suggest using 100% of columns, and to instead try per-split
column subsampling.
Best: -0.001062 using {'colsample_bylevel': 0.7}
-0.159455 (0.007028) with: {'colsample_bylevel': 0.1}
-0.034391 (0.003533) with: {'colsample_bylevel': 0.2}
-0.007619 (0.000451) with: {'colsample_bylevel': 0.3}
-0.002982 (0.000726) with: {'colsample_bylevel': 0.4}
-0.001410 (0.000946) with: {'colsample_bylevel': 0.5}
-0.001182 (0.001144) with: {'colsample_bylevel': 0.6}
-0.001062 (0.001221) with: {'colsample_bylevel': 0.7}
-0.001071 (0.001427) with: {'colsample_bylevel': 0.8}
-0.001239 (0.001730) with: {'colsample_bylevel': 1.0}
Listing 16.8: Sample Output of Worked Example of Tuning the Column Sampling Rate By
Split.
~~~
We can plot the performance of each colsample bylevel variation. The results show
relatively low variance and seemingly a plateau in performance after a value of 0.3 at this scale.
Figure 16.3: Plot of the Results from Tuning the Column Sample Rate By Split in XGBoost

# 16.6 Summary
In this tutorial you discovered stochastic gradient boosting with XGBoost in Python. Specically,
you learned:
~~~
 About stochastic boosting and how you can subsample your training data to improve the
generalization of your model
 How to tune row subsampling with XGBoost in Python and scikit-learn.
 How to tune column subsampling with XGBoost both per-tree and per-split.
~~~

This concludes Part IV of this book. Next in Part V the book will be concluded and you will
discover resources that you can use to get help with gradient boosting and the XGBoost library