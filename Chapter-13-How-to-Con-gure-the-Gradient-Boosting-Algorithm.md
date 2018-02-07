# Chapter 13 How to Congure the Gradient Boosting Algorithm

Gradient boosting is one of the most powerful techniques for applied machine learning and as
such is quickly becoming one of the most popular. But how do you congure gradient boosting
on your problem? In this tutorial you will discover how you can congure gradient boosting on
your machine learning problem by looking at congurations reported in books, papers and as a
result of competitions. After reading this tutorial, you will know:

- How to congure gradient boosting according to the original sources.
- Ideas for conguring the algorithm from defaults and suggestions in standard implementa-
tions.
- Rules of thumb for conguring gradient boosting and XGBoost from a top Kaggle com-
petitors.

Let's get started.

# 13.1 Conguration Advice from Primary Sources

In the 1999 paper Greedy Function Approximation: A Gradient Boosting Machine, Jerome
Friedman comments on the trade-o between the number of trees (M) and the learning rate (v):

~~~
The v-M trade-o is clearly evident; smaller values of v give rise to larger optimal
M-values. They also provide higher accuracy, with a diminishing return for v < 0:125.
The misclassication error rate is very 
at for M > 200, so that optimal M-values
for it are unstable. [...] the qualitative nature of these results is fairly universal.
~~~

He suggests to rst set a large value for the number of trees, then tune the shrinkage
parameter to achieve the best results. Studies in the paper preferred a shrinkage value of 0.1, a
number of trees in the range 100 to 500 and the number of terminal nodes in a tree between 2
and 8. In the 1999 paper Stochastic Gradient Boosting, Friedman reiterated the preference for
the shrinkage parameter:

~~~
The \shrinkage" parameter 0 < v < 1 controls the learning rate of the procedure.
Empirically [...], it was found that small values (v  0:1) lead to much better
generalization error.
~~~

In the paper, Friedman introduces and empirically investigates stochastic gradient boosting
(row-based sub-sampling). He nds that almost all subsampling percentages are better than
so-called deterministic boosting and perhaps 30%-to-50% is a good value to choose on some
problems and 50%-to-80% on others.

~~~
... the best value of the sampling fraction [...] is approximately 40% (f =
0:4) [...] However, sampling only 30% or even 20% of the data at each iteration
gives considerable improvement over no sampling at all, with a corresponding
computational speed-up by factors of 3 and 5 respectively.
He also studied the eect of the number of terminal nodes in trees nding values like 3 and
6 better than larger values like 11, 21 and 41.
In both cases the optimal tree size as averaged over 100 targets is L = 6. Increasing
the capacity of the base learner by using larger trees degrades performance through
\over-tting".
In his talk titled Gradient Boosting Machine Learning at H2O1, Trevor Hastie made the
comment that in general gradient boosting performs better than random forest, which in turn
performs better than individual decision trees.
Gradient Boosting > Random Forest > Bagging > Single Trees
~~~

Chapter 10 titled Boosting and Additive Trees of the book The Elements of Statistical
Learning: Data Mining, Inference, and Prediction is dedicated to boosting. In it they provide
both heuristics for conguring gradient boosting as well as some empirical studies. They
comment that a good value the number of nodes in the tree (J) is about 6, with generally good
values in the range of 4-to-8.

Although in many applications J = 2 will be insucient, it is unlikely that
J > 10 will be required. Experience so far indicates that 4  J  8 works well in
the context of boosting, with results being fairly insensitive to particular choices in
this range.

They suggest monitoring the performance on a validation dataset in order to calibrate the
number of trees and to use an early stopping procedure once performance on the validation
dataset begins to degrade. As in Friedman's rst gradient boosting paper, they comment on the
trade-o between the number of trees (M) and the learning rate (v) and recommend a small
value for the learning rate < 0.1.

Smaller values of v lead to larger values of M for the same training risk, so that
there is a tradeo between them. [...] In fact, the best strategy appears to be to set
v to be very small (v < 0:1) and then choose M by early stopping.

Also, as in Friedman's stochastic gradient boosting paper, they recommend a subsampling
percentage (n) without replacement with a value of about 50%.

~~~
A typical value for n can be 1
2 , although for large N, n can be substantially
smaller than 1
2 .
~~~

# 13.2 Conguration Advice From R

The gradient boosting algorithm is implemented in R as the gbm package. Reviewing the
package documentation2, the gbm() function species sensible defaults:
~~~
 n.trees = 100 (number of trees).
 interaction.depth = 1 (number of leaves).
 n.minobsinnode = 10 (minimum number of samples in tree terminal nodes).
 shrinkage = 0.001 (learning rate).
~~~

It is interesting to note that a smaller shrinkage factor is used and that stumps are the
default. The small shrinkage is explained by Ridgeway next. In the vignette for using the gbm
package in R titled Generalized Boosted Models: A guide to the gbm package3, Greg Ridgeway
provides some usage heuristics. He suggest rs setting the learning rate (lambda) to as small as
possible then tuning the number of trees (iterations or T) using cross-validation.

In practice I set lambda to be as small as possible and then select T by cross-
validation. Performance is best when lambda is as small as possible performance
with decreasing marginal utility for smaller and smaller lambda.
He comments on his rationale for setting the default shrinkage to the small value of 0.001
rather than 0.1.

It is important to know that smaller values of shrinkage (almost) always give
improved predictive performance. That is, setting shrinkage=0.001 will almost
certainly result in a model with better out-of-sample predictive performance than
setting shrinkage=0.01. [...] The model with shrinkage=0.001 will likely require ten
times as many iterations as the model with shrinkage=0.01
Ridgeway also uses quite large numbers of trees (called iterations here), thousands rather
than hundreds.

I usually aim for 3,000 to 10,000 iterations with shrinkage rates between 0.01
and 0.001.

# 13.3 Conguration Advice From scikit-learn

The Python library provides an implementation of gradient boosting for classication called the
GradientBoostingClassifier class and regression called the GradientBoostingRegressor
class. It is useful to review the default conguration for the algorithm in this library. There are
many parameters, but below are a few key defaults.

~~~
learning rate = 0.1 (shrinkage).
 n estimators = 100 (number of trees).
 max depth = 3.
 min samples split = 2.
 min samples leaf = 1.
 subsample = 1.0.
~~~

It is interesting to note that the default shrinkage does match Friedman and that the tree
depth is not set to stumps like the R package. A tree depth of 3 (if the created tree was
symmetrical) will have 8 leaf nodes, matching the upper bound of the preferred number of
terminal nodes in Friedman's studies (alternately max leaf nodes can be set). In the scikit-learn
user guide under the section titled Gradient Tree Boosting4 the authors comment that setting
the maximum leaf nodes has a similar eect to setting the max depth to one minus the maximum
leaf nodes, but results in worse performance.

We found that max leaf nodes=k gives comparable results to max depth=k 􀀀 1
but is signicantly faster to train at the expense of a slightly higher training error.
In a small study demonstrating regularization methods for gradient boosting titled Gradient
Boosting regularization5, the results show the benet of using both shrinkage and sub-sampling.

# 13.4 Conguration Advice From XGBoost

The XGBoost library is dedicated to the gradient boosting algorithm. It too species default
parameters that are interesting to note, rstly the XGBoost Parameters page6:

~~~
 eta = 0.3 (a.k.a learning rate).
 max depth = 6.
 subsample = 1.
~~~

This shows a higher learning rate and a larger max depth than we see in most studies and
other libraries. Similarly, we can summarize the default parameters for XGBoost in the Python
API Reference7.

~~~
 max depth = 3.
 learning rate = 0.1.
 n estimators = 100.
 subsample = 1.
~~~

These defaults are generally more in-line with scikit-learn defaults and recommendations
from the papers. In a talk to TechEd Europe titled xgboost: An R package for Fast and Accurate
Gradient Boosting8, when asked how to congure XGBoost, Tong He suggested the three most
important parameters to tune are: the number of trees, tree depth and learning rate. He also
provide a terse conguration strategy for new problems:

~~~
1. Run the default conguration (and presumably review learning curves?).
2. If the system is overlearning, slow the learning down (using shrinkage?).
3. If the system is underlearning, speed the learning up to be more aggressive (using
shrinkage?).
~~~

In Owen Zhang's talk to the NYC Data Science Academy in 2015 titled Winning Data Science
Competitions9, he provides some general tips for conguring gradient boost with XGBoost.

~~~
Owen is a heavy user of gradient boosting.
My confession: I (over)use GBM. When in doubt, use GBM.
He provides some tips for conguring gradient boosting:
 Target 500-to-1000 trees and then tune the learning rate (n estimators).
 Set the number of samples in the leaf nodes to enough observations needed to make a
good mean estimate (min child weight).
 Congure the interaction depth to about 10 or more (max depth).

~~~

In an updated slide deck for the same talk10, he provides a table of common parameters he
uses for XGBoost, summarized as follows:

~~~
 Number of Trees (n estimators) set to a xed value between 100 and 1000, depending
on the dataset size.
 Learning Rate (learning rate) simplied to the ratio: [2 to 10]
trees , depending on the
number of trees.
 Row Sampling (subsample) grid searched values in the range [0.5, 0.75, 1.0].
 Column Sampling (colsample bytree and maybe colsample bylevel) grid searched
values in the range [0.4, 0.6, 0.8, 1.0].
 Min LeafWeight (min child weight) simplied to the ratio 3
rare events , where rare events
is the percentage of rare event observations in the dataset.
 Tree Size (max depth) grid searched values in the rage [4, 6, 8, 10].
 Min Split Gain (gamma) xed with a value of zero.

~~~

What is interesting to note is that this world class practitioner does not ddle with gamma
or the terms for the regularization penalty (reg alpha and reg lambda). In a similar talk by
Owen at ODSC Boston 2015 titled Open Source Tools and Data Science Competitions11, he
again summarized common parameters he uses. We can see some minor dierences that may be
relevant:

~~~
 Number of Trees and Learning Rate: Fix the number of trees at around 100 (rather
than 1000) and then tune the learning rate.
 Max Tree Depth: Start with a value of 6 and presumably tune from there.
 Min Leaf Weight: Use a modied ratio of 1
sqrt(rare events) , where rare events is the
percentage of rare event observations in the dataset.
 Column Sampling: Grid search values in the range of 0.3 to 0.5 (more constrained).
 Row Sampling: Fixed at the value 1.0.
 Min Split Gain: Fixed at the value 0.0.
~~~

Finally, Abhishek Thakur, in his tutorial titled Approaching (Almost) Any Machine Learning
Problem12 provided a similar table listing out key XGBoost parameters and suggestions for
tuning. The tuning ranges for each parameter are much the same with some notable dierences.
Specically, he suggests grid searching values for the Min Split Gain (gamma) and the regular-
ization penalty terms (reg alpha and reg lambda). He also explore large values for tree size
(max depth) values above 10 as well as xed Min Leaf Weight (min child weight) values in
the range of about 1 to 10.

# 13.5 Summary

In this tutorial you got insight into how to congure gradient boosting for your own machine
learning problems. Specically you learned:

~~~
 About the trade-o in the number of trees and the shrinkage and good defaults for
sub-sampling.
 Dierent ideas on limiting tree size and good defaults for tree depth and the number of
terminal nodes.
 Grid search strategies used by a top Kaggle competition winner.
~~~

In the next tutorial you will learn how to design controlled experiments to tune the number
and size of trees in an XGBoost model