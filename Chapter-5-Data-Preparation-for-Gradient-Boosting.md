# Chapter 5 Data Preparation for Gradient Boosting

XGBoost is a popular implementation of Gradient Boosting because of its speed and performance.
Internally, XGBoost models represent all problems as a regression predictive modeling problem
that only takes numerical values as input. If your data is in a dierent form, it must be prepared
into the expected format. In this tutorial you will discover how to prepare your data for using
with gradient boosting with the XGBoost library in Python. After reading this tutorial you will
know:
- How to encode string output variables for classication.
- How to prepare categorical input variables using one hot encoding.
- How to automatically handle missing data with XGBoost.

Let's get started.

# 5.1 Label Encode String Class Values

The iris 
owers classication problem is an example of a problem that has a string class value.
This is a prediction problem where given measurements of iris 
owers in centimeters, the task is
to predict to which species a given 
ower belongs. Below is a sample of the raw dataset. You
can learn more about this dataset and download the raw data in CSV format from the UCI
Machine Learning Repository1.

~~~
5.1,3.5,1.4,0.2,Iris-setosa
4.9,3.0,1.4,0.2,Iris-setosa
4.7,3.2,1.3,0.2,Iris-setosa
4.6,3.1,1.5,0.2,Iris-setosa
5.0,3.6,1.4,0.2,Iris-setosa
Listing 5.1: Sample of the Iris dataset.
~~~
# 5.1. Label Encode String Class Values 24

XGBoost cannot model this problem as-is as it requires that the output variables be numeric.
We can easily convert the string values to integer values using the LabelEncoder. The three
class values (Iris-setosa, Iris-versicolor, Iris-virginica) are mapped to the integer
values (0, 1, 2).

~~~
# encode string class values as integers
label_encoder = LabelEncoder()
label_encoder = label_encoder.fit(Y)
label_encoded_y = label_encoder.transform(Y)
Listing 5.2: Example of LabelEncoder.

# multiclass classification
from pandas import read_csv
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
# load data
data = read_csv('iris.csv', header=None)
dataset = data.values
# split data into X and y
X = dataset[:,0:4]
Y = dataset[:,4]
# encode string class values as integers
label_encoder = LabelEncoder()
label_encoder = label_encoder.fit(Y)
label_encoded_y = label_encoder.transform(Y)
seed = 7
test_size = 0.33
X_train, X_test, y_train, y_test = train_test_split(X, label_encoded_y,
test_size=test_size, random_state=seed)
# fit model on training data
model = XGBClassifier()
model.fit(X_train, y_train)
print(model)
# make predictions for test data
y_pred = model.predict(X_test)
predictions = [round(value) for value in y_pred]
# evaluate predictions
accuracy = accuracy_score(y_test, predictions)
print("Accuracy: %.2f%%" % (accuracy * 100.0))
Listing 5.3: Example of Using LabelEncoder on the Iris Dataset.

~~~

~~~
Running the example produces the following output:
XGBClassifier(base_score=0.5, colsample_bylevel=1, colsample_bytree=1,
gamma=0, learning_rate=0.1, max_delta_step=0, max_depth=3,
min_child_weight=1, missing=None, n_estimators=100, nthread=-1,
objective='multi:softprob', reg_alpha=0, reg_lambda=1,
scale_pos_weight=1, seed=0, silent=True, subsample=1)
Accuracy: 92.00%
Listing 5.4: Sample output of LabelEncoder and XGBoost on the Iris Dataset.
~~~

Notice how the XGBoost model is congured to automatically model the multiclass classi-
cation problem using the multi:softprob objective, a variation on the softmax loss function
to model class probabilities. This suggests that internally, that the output class is converted
into a one hot type encoding automatically.

# 5.2 One Hot Encode Categorical Data

Some datasets only contain categorical data, for example the breast cancer dataset. This dataset
describes the technical details of breast cancer biopsies and the prediction task is to predict
whether or not the patient has a recurrence of cancer. Below is a sample of the raw dataset.
You can learn more about this dataset at the UCI Machine Learning Repository2 and download
it in CSV format from mldata.org3.

~~~
'40-49','premeno','15-19','0-2','yes','3','right','left_up','no','recurrence-events'
'50-59','ge40','15-19','0-2','no','1','right','central','no','no-recurrence-events'
'50-59','ge40','35-39','0-2','no','2','left','left_low','no','recurrence-events'
'40-49','premeno','35-39','0-2','yes','3','right','left_low','yes','no-recurrence-events'
'40-49','premeno','30-34','3-5','yes','2','left','right_up','no','recurrence-events'
Listing 5.5: Sample of the Breast Cancer Dataset.
~~~

We can see that all 9 input variables are categorical and described in string format. The
problem is a binary classication prediction problem and the output class values are also
described in string format. We can reuse the same approach from the previous section and
convert the string class values to integer values to model the prediction using the LabelEncoder.
For example:

~~~
# encode string class values as integers
label_encoder = LabelEncoder()
label_encoder = label_encoder.fit(Y)
label_encoded_y = label_encoder.transform(Y)
Listing 5.6: Example of Using the LabelEncoder on the Output Variable.
~~~

We can use this same approach on each input feature in X, but this is only a starting point.

~~~
# encode string input values as integers
features = []
for i in range(0, X.shape[1]):
label_encoder = LabelEncoder()
feature = label_encoder.fit_transform(X[:,i])
features.append(feature)
encoded_x = numpy.array(features)
encoded_x = encoded_x.reshape(X.shape[0], X.shape[1])
Listing 5.7: Example of Using the LabelEncoder on all Input Variables.
~~~

# 5.2. One Hot Encode Categorical Data 26

XGBoost may assume that encoded integer values for each input variable have an ordinal
relationship. For example that left-up encoded as 0 and left-low encoded as 1 for the
breast-quad variable have a meaningful relationship as integers. In this case, this assumption
is untrue. Instead, we must map these integer values onto new binary variables, one new variable
for each categorical value. For example, the breast-quad variable has the values:

~~~
left-up
left-low
right-up
right-low
central
Listing 5.8: Sample Categorical Values for breast-quad Variable.
~~~

We can model this as 5 binary variables as follows:

~~~
left-up, left-low, right-up, right-low, central
1,0,0,0,0
0,1,0,0,0
0,0,1,0,0
0,0,0,1,0
0,0,0,0,1
Listing 5.9: One Hot Encoding of the breast-quad Variable.
~~~

This is called one hot encoding. We can one hot encode all of the categorical input variables
using the OneHotEncoder class in scikit-learn. We can one hot encode each feature after we
have label encoded it. First we must transform the feature array into a 2-dimensional NumPy
array where each integer value is a feature vector with a length 1.

~~~
feature = feature.reshape(X.shape[0], 1)
Listing 5.10: Example of Reshaping an Encoded Variable.
~~~

We can then create the OneHotEncoder and encode the feature array.

~~~
onehot_encoder = OneHotEncoder(sparse=False)
feature = onehot_encoder.fit_transform(feature)
Listing 5.11: Example of using the OneHotEncoder on a Variable.
~~~

Finally, we can build up the input dataset by concatenating the one hot encoded features,
one by one. We end up with an input vector comprised of 43 binary input variables.

~~~
# encode string input values as integers
columns = []
for i in range(0, X.shape[1]):
label_encoder = LabelEncoder()
feature = label_encoder.fit_transform(X[:,i])
feature = feature.reshape(X.shape[0], 1)
onehot_encoder = OneHotEncoder(sparse=False)
feature = onehot_encoder.fit_transform(feature)
columns.append(feature)
# collapse columns into array
encoded_x = numpy.column_stack(columns)
Listing 5.12: Example of using the OneHotEncoder on all Input Variables.
~~~

Ideally, we may experiment with not one hot encode some of input attributes as we could
encode them with an explicit ordinal relationship, for example the rst column age with values
like 40-49 and 50-59. This is left as an exercise, if you are interested in extending this example.
Below is the complete example with label and one hot encoded input variables and label encoded
output variable.

~~~
# binary classification, breast cancer dataset, label and one hot encoded
from numpy import column_stack
from pandas import read_csv
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder

# load data
data = read_csv('datasets-uci-breast-cancer.csv', header=None)
dataset = data.values

# split data into X and y
X = dataset[:,0:9]
X = X.astype(str)
Y = dataset[:,9]

# encode string input values as integers
columns = []
for i in range(0, X.shape[1]):
label_encoder = LabelEncoder()
feature = label_encoder.fit_transform(X[:,i])
feature = feature.reshape(X.shape[0], 1)
onehot_encoder = OneHotEncoder(sparse=False)
feature = onehot_encoder.fit_transform(feature)
columns.append(feature)

# collapse columns into array
encoded_x = column_stack(columns)
print("X shape: : ", encoded_x.shape)

# encode string class values as integers
label_encoder = LabelEncoder()
label_encoder = label_encoder.fit(Y)
label_encoded_y = label_encoder.transform(Y)

# split data into train and test sets
seed = 7
test_size = 0.33
X_train, X_test, y_train, y_test = train_test_split(encoded_x, label_encoded_y,
test_size=test_size, random_state=seed)

# fit model on training data
model = XGBClassifier()
model.fit(X_train, y_train)
print(model)

# make predictions for test data
y_pred = model.predict(X_test)
predictions = [round(value) for value in y_pred]

# evaluate predictions
accuracy = accuracy_score(y_test, predictions)
print("Accuracy: %.2f%%" % (accuracy * 100.0))
Listing 5.13: Example of Using OneHotEncoder on the Breast Cancer Dataset.
~~~

Running this example we get the following output:

~~~
('X shape: : ', (285, 43))
XGBClassifier(base_score=0.5, colsample_bylevel=1, colsample_bytree=1,
gamma=0, learning_rate=0.1, max_delta_step=0, max_depth=3,
min_child_weight=1, missing=None, n_estimators=100, nthread=-1,
objective='binary:logistic', reg_alpha=0, reg_lambda=1,
scale_pos_weight=1, seed=0, silent=True, subsample=1)
Accuracy: 71.58%
Listing 5.14: Sample output of OneHotEncoder and XGBoost on the Breast Cancer Dataset.
~~~

Again we can see that the XGBoost framework chose the binary:logistic objective
automatically, the right objective for this binary classication problem.

# 5.3 Support for Missing Data

XGBoost can automatically learn how to best handle missing data. In fact, XGBoost was
designed to work with sparse data, like the one hot encoded data from the previous section, and
missing data is handled the same way that sparse or zero values are handled, by minimizing the
loss function. For more information on the technical details for how missing values are handled
in XGBoost, see Section 3.4 Sparsity-aware Split Finding in the paper XGBoost: A Scalable
Tree Boosting System4.

The Horse Colic dataset is a good example to demonstrate this capability as it contains a
large percentage of missing data, approximately 30%. You can learn more about the Horse Colic
dataset and download the raw data le from the UCI Machine Learning repository5. The values
are separated by whitespace and we can easily load it using the Pandas function read csv().

~~~
dataframe = read_csv("horse-colic.csv", delim_whitespace=True, header=None)
Listing 5.15: Load the Horse Colic Dataset.
~~~

Once loaded, we can see that the missing data is marked with a question mark character (?).
We can change these missing values to the sparse value expected by XGBoost which is the value
zero (0).

~~~
# set missing values to 0
X[X == '?'] = 0
Listing 5.16: Mark Missing Values with a Zero Value.
~~~

Because the missing data was marked as strings, those columns with missing data were all
loaded as string data types. We can now convert the entire set of input data to numerical values.

~~~
# convert to numeric
X = X.astype('float32')
Listing 5.17: Convert Input Variables to Floats.
~~~

Finally, this is a binary classication problem although the class values are marked with the
integers 1 and 2. We model binary classication problems in XGBoost as logistic 0 and 1 values.
We can easily convert the Y dataset to 0 and 1 integers using the LabelEncoder, as we did in
the iris 
owers example.

~~~
# encode Y class values as integers
label_encoder = LabelEncoder()
label_encoder = label_encoder.fit(Y)
label_encoded_y = label_encoder.transform(Y)
Listing 5.18: Apply LabelEncoder to Output Variable.
The full code listing is provided below for completeness.

# binary classification, missing data
from pandas import read_csv
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# load data
dataframe = read_csv("horse-colic.csv", delim_whitespace=True, header=None)
dataset = dataframe.values

# split data into X and y
X = dataset[:,0:27]
Y = dataset[:,27]

# set missing values to 0
X[X == '?'] = 0

# convert to numeric
X = X.astype('float32')

# encode Y class values as integers
label_encoder = LabelEncoder()
label_encoder = label_encoder.fit(Y)
label_encoded_y = label_encoder.transform(Y)

# split data into train and test sets
seed = 7
test_size = 0.33
X_train, X_test, y_train, y_test = train_test_split(X, label_encoded_y,
test_size=test_size, random_state=seed)

# fit model on training data
model = XGBClassifier()
model.fit(X_train, y_train)
print(model)

# make predictions for test data
y_pred = model.predict(X_test)
predictions = [round(value) for value in y_pred]

# evaluate predictions
accuracy = accuracy_score(y_test, predictions)
print("Accuracy: %.2f%%" % (accuracy * 100.0))
Listing 5.19: Example of Missing Data Handling on the Horse Colic Dataset.
Running this example produces the following output.
XGBClassifier(base_score=0.5, colsample_bylevel=1, colsample_bytree=1,
gamma=0, learning_rate=0.1, max_delta_step=0, max_depth=3,
min_child_weight=1, missing=None, n_estimators=100, nthread=-1,
objective='binary:logistic', reg_alpha=0, reg_lambda=1,
scale_pos_weight=1, seed=0, silent=True, subsample=1)
Accuracy: 83.84%
Listing 5.20: Sample output of Missing Data Handling with XGBoost on the Horse Colic

~~~

Dataset.

We can tease out the eect of XGBoost's automatic handling of missing values, by marking
the missing values with a non-zero value, such as 1.

~~~
X[X == '?'] = 1
Listing 5.21: Mark Missing Values with a One Value.
Re-running the example demonstrates a drop in accuracy for the model.
Accuracy: 79.80%
Listing 5.22: Model Accuracy With Missing Values Set to One.
~~~

We can also mark the values as a NaN and let the XGBoost framework treat the missing
values as a distinct value for the feature.

~~~

import numpy
...
X[X == '?'] = numpy.nan
Listing 5.23: Mark Missing Values with a NaN Value.
Re-running the example demonstrates a small lift in accuracy for the model.
Accuracy: 85.86%
Listing 5.24: Model Accuracy With Missing Values Set to NaN.
~~~

We can also impute the missing data with a specic value. It is common to use a mean or a
median for the column. We can easily impute the missing data using the scikit-learn Imputer
class.

~~~
# impute missing values as the mean
imputer = Imputer()
imputed_x = imputer.fit_transform(X)
Listing 5.25: Example Usage of the Imputer Class.
Below is the full example with missing data imputed with the mean value from each column.

# binary classification, missing data, impute with mean
import numpy
from pandas import read_csv
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import Imputer

# load data
dataframe = read_csv("horse-colic.csv", delim_whitespace=True, header=None)
dataset = dataframe.values

# split data into X and y
X = dataset[:,0:27]
Y = dataset[:,27]

# set missing values to NaN
X[X == '?'] = numpy.nan

# convert to numeric
X = X.astype('float32')

# impute missing values as the mean
imputer = Imputer()
imputed_x = imputer.fit_transform(X)

# encode Y class values as integers
label_encoder = LabelEncoder()
label_encoder = label_encoder.fit(Y)
label_encoded_y = label_encoder.transform(Y)

# split data into train and test sets
seed = 7
test_size = 0.33
X_train, X_test, y_train, y_test = train_test_split(imputed_x, label_encoded_y,
test_size=test_size, random_state=seed)

# fit model on training data
model = XGBClassifier()
model.fit(X_train, y_train)
print(model)

# make predictions for test data
y_pred = model.predict(X_test)
predictions = [round(value) for value in y_pred]

# evaluate predictions
accuracy = accuracy_score(y_test, predictions)
print("Accuracy: %.2f%%" % (accuracy * 100.0))
Listing 5.26: Example of Missing Data Handling With Imputing on the Horse Colic Dataset.
~~~

Running this example we see results equivalent to the xing the value to one (1). This
suggests that at least in this case we are better o marking the missing values with a distinct
value of NaN or zero (0) rather than a valid value (1) or an imputed value.

~~~
Accuracy: 79.80%
Listing 5.27: Model Accuracy With Imputed Missing Values.
~~~

It is a good lesson to try both approaches (automatic handling and imputing) on your data
when you have missing values.

# 5.4 Summary
In this tutorial you discovered how you can prepare your machine learning data for gradient
boosting with XGBoost in Python. Specically, you learned:
- How to prepare string class values for binary classication using label encoding.
- How to prepare categorical input variables using a one hot encoding to model them as
binary variables.
- How XGBoost automatically handles missing data and how you can mark and impute
missing values.

In the next tutorial you will further build upon these capabilities and discover how you can
evaluate the performance of your XGBoost models.