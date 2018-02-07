# Chapter 11 Tune Multithreading Support for XGBoost
The XGBoost library for gradient boosting uses is designed for ecient multi-core parallel
processing. This allows it to eciently use all of the CPU cores in your system when training.
In this tutorial you will discover the parallel processing capabilities of the XGBoost in Python.
After reading this tutorial you will know:

- How to conrm that XGBoost multi-threading support is working on your system.
- How to evaluate the eect of increasing the number of threads on XGBoost.
- How to get the most out of multithreaded XGBoost when using cross-validation and grid
search.

Let's get started.

# 11.1 Problem Description: Otto Dataset

In this tutorial we will use the Otto Group Product Classication Challenge1 dataset. This
dataset is available from Kaggle (you will need to sign-up to Kaggle to be able to download
this dataset). You can download the training dataset train.csv.zip from the Data page2 and
place the unzipped trian.csv le into your working directory.

This dataset describes the 93 obfuscated details of more than 61,000 products grouped into
10 product categories (e.g. fashion, electronics, etc.). Input attributes are counts of dierent
events of some kind. The goal is to make predictions for new products as an array of probabilities
for each of the 10 categories and models are evaluated using multiclass logarithmic loss (also
called cross entropy). This competition completed in May 2015 and this dataset is a good
challenge for XGBoost because of the nontrivial number of examples and the diculty of the
problem and the fact that little data preparation is required (other than encoding the string
class variables as integers).

# 11.2 Impact of the Number of Threads

XGBoost is implemented in C++ to explicitly make use of the OpenMP API3 for parallel
processing. The parallelism in gradient boosting can be implemented in the construction of
individual trees, rather than in creating trees in parallel like random forest. This is because in
boosting, trees are added to the model sequentially. The speed of XGBoost is both in adding
parallelism in the construction of individual trees, and in the ecient preparation of the input
data to aid in the speed up in the construction of trees.

Depending on your platform, you may need to compile XGBoost specically to support
multithreading. See the XGBoost installation instructions for more details4. The XGBClassifier
and XGBRegressor wrapper classes for XGBoost for use in scikit-learn provide the nthread
parameter to specify the number of threads that XGBoost can use during training.
By default this parameter is set to -1 to make use of all of the cores in your system.

~~~
model = XGBClassifier(nthread=-1)
Listing 11.1: Example of Setting the Number of Threads used by XGBoost.
~~~

Generally, you should get multithreading support for your XGBoost installation without any
extra work. Depending on your Python environment (e.g. Python 3) you may need to explicitly
enable multithreading support for XGBoost. The XGBoost library provides an example if you
need help5. You can conrm that XGBoost multi-threading support is working by building a
number of dierent XGBoost models, specifying the number of threads and timing how long
it takes to build each model. The trend will both show you that multi-threading support is
enabled and give you an indication of the eect it has when building models. For example, if
your system has 4 cores, you can train 8 dierent models and time how long in seconds it takes
to create each, then compare the times.

~~~
# evaluate the effect of the number of threads
results = []
num_threads = [1, 2, 3, 4]
for n in num_threads:
start = time.time()
model = XGBClassifier(nthread=n)
model.fit(X_train, y_train)
elapsed = time.time() - start
print(n, elapsed)
results.append(elapsed)
Listing 11.2: Example of Evaluating the Eect of the Number of Threads on Model Training.

We can use this approach on the Otto dataset. The full example is provided below for
completeness. You can change the num threads array to meet the number of cores on your
system.

# Otto, tune number of threads
from pandas import read_csv
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from time import time
from matplotlib import pyplot

# load data
data = read_csv('train.csv')
dataset = data.values

# split data into X and y
X = dataset[:,0:94]
y = dataset[:,94]

# encode string class values as integers
label_encoded_y = LabelEncoder().fit_transform(y)

# evaluate the effect of the number of threads
results = []
num_threads = [1, 2, 3, 4]
for n in num_threads:
start = time()
model = XGBClassifier(nthread=n)
model.fit(X, label_encoded_y)
elapsed = time() - start
print(n, elapsed)
results.append(elapsed)

# plot results
pyplot.plot(num_threads, results)
pyplot.ylabel('Speed (seconds)')
pyplot.xlabel('Number of Threads')
pyplot.title('XGBoost Training Speed vs Number of Threads')
pyplot.show()
Listing 11.3: Worked Example of Timing Training With Dierent Numbers of Threads.

Running this example summarizes the execution time in seconds for each conguration, for
example:
(1, 115.51652717590332)
(2, 62.7727689743042)
(3, 46.042901039123535)
(4, 40.55334496498108)
Listing 11.4: Sample Output of Worked Example of Timing Training With Dierent Numbers
of Threads.

A plot of these timings is provided below.
Figure 11.1: XGBoost Tune Number of Threads for Single Model

~~~

We can see a nice trend in the decrease in execution time as the number of threads is
increased. If you do not see an improvement in running time for each new thread, you may
want to investigate how to enable multithreading support in XGBoost as part of your install or
at runtime. We can run the same code on a machine with a lot more cores. The large Amazon
Web Services EC2 instance is reported to have 32 cores (see Chapter 12). We can adapt the
above code to time how long it takes to train the model with 1 to 32 cores. The results are
plotted below.


~~~
Figure 11.2: XGBoost Time to Train Model on 1 to 32 Cores
~~~

It is interesting to note that we do not see much improvement beyond 16 threads (at about
7 seconds). I expect the reason for this is that the Amazon instance only provides 16 cores in
hardware and the additional 16 cores are available by hyperthreading. The results suggest that
if you have a machine with hyperthreading, you may want to set nthread to equal the number
of physical CPU cores in your machine. The low-level optimized implementation of XGBoost
with OpenMP squeezes every last cycle out of a large machine like this.

#11.3 Parallelism When Cross Validating XGBoost Mod-
els

The k-fold cross-validation support in scikit-learn also supports multithreading. For example,
the n jobs argument on the cross val score() function used to evaluate a model on a dataset
using k-fold cross-validation allows you to specify the number of parallel jobs to run. By default,
this is set to 1, but can be set to -1 to use all of the CPU cores on your system, which is good
practice. For example:

~~~
results = cross_val_score(model, X, label_encoded_y, cv=kfold, scoring='neg_log_loss',
n_jobs=-1, verbose=1)

Listing 11.5: Example of k-fold Cross-Validation Using all CPU Cores.
~~~

This raises the question as to how cross-validation should be congured:
- Disable multi-threading support in XGBoost and allow cross-validation to run on all cores.
- Disable multi-threading support in cross-validation and allow XGBoost to run on all cores.
- Enable multi-threading support for both XGBoost and cross-validation.

We can get an answer to this question by simply timing how long it takes to evaluate the
model in each circumstance. In the example below we use 10-fold cross-validation to evaluate the
default XGBoost model on the Otto training dataset. Each of the above scenarios is evaluated
and the time taken to evaluate the model is reported. The full code example is provided below.

~~~
# Otto, parallel cross validation
from pandas import read_csv
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
import time

# load data
data = read_csv('train.csv')
dataset = data.values

# split data into X and y
X = dataset[:,0:94]
y = dataset[:,94]

# encode string class values as integers
label_encoded_y = LabelEncoder().fit_transform(y)

# prepare cross validation
kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=7)

# Single Thread XGBoost, Parallel Thread CV
start = time.time()
model = XGBClassifier(nthread=1)
results = cross_val_score(model, X, label_encoded_y, cv=kfold, scoring='neg_log_loss',
n_jobs=-1)
elapsed = time.time() - start
print("Single Thread XGBoost, Parallel Thread CV: %f" % (elapsed))

# Parallel Thread XGBoost, Single Thread CV
start = time.time()
model = XGBClassifier(nthread=-1)
results = cross_val_score(model, X, label_encoded_y, cv=kfold, scoring='neg_log_loss',
n_jobs=1)
elapsed = time.time() - start
print("Parallel Thread XGBoost, Single Thread CV: %f" % (elapsed))

# Parallel Thread XGBoost and CV
start = time.time()
model = XGBClassifier(nthread=-1)
results = cross_val_score(model, X, label_encoded_y, cv=kfold, scoring='neg_log_loss',
n_jobs=-1)
elapsed = time.time() - start
print("Parallel Thread XGBoost and CV: %f" % (elapsed))
Listing 11.6: Worked Example of Timing Training With Multithreading of CV and XGBoost.

Running the example prints the following results:
Single Thread XGBoost, Parallel Thread CV: 359.854589
Parallel Thread XGBoost, Single Thread CV: 330.498101
Parallel Thread XGBoost and CV: 313.382301
Listing 11.7: Sample Output of Worked Example of Timing Training With Multithreading of
CV and XGBoost.

~~~

We can see that there is a benet from parallelizing XGBoost over the cross-validation folds.
This makes sense as 10 sequential fast tasks is better than (10 divided by nthread) slow tasks.
Interestingly we can see that the best result is achieved by enabling both multi-threading within
XGBoost and in cross-validation. This is surprising because it means that nthread number
of parallel XGBoost models are competing for the same nthread in the construction of their
models. Nevertheless, this achieves the fastest results and is the suggested usage of XGBoost
for cross-validation. Because grid search uses the same underlying approach to parallelism, we
expect the same nding to hold for optimizing the hyperparameters for XGBoost.

# 11.4 Summary
In this tutorial you discovered how to get the most from your hardware when using the XGBoost
model. You learned:
- How to check that the multi-threading support in XGBoost is enabled on your system.
- How increasing the number of threads aects the performance of training XGBoost models.
- How to best congure XGBoost and Cross-Validation in Python for minimum running
time.

In the next tutorial you will discover how you can scale up your model to use many more
cores using Amazon cloud infrastructure