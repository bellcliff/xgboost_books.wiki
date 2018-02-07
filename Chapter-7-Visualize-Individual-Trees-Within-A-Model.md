# Chapter 7 Visualize Individual Trees Within A Model

Plotting individual decision trees can provide insight into the gradient boosting process for a
given dataset. In this tutorial you will discover how you can plot individual decision trees from
a trained gradient boosting model using XGBoost in Python. Let's get started.

# 7.1 Plot a Single XGBoost Decision Tree

The XGBoost Python API provides a function for plotting decision trees within a trained
XGBoost model. This capability is provided in the plot tree() function that takes a trained
model as the rst argument, for example:

~~~
plot_tree(model)
Listing 7.1: Example of Plotting The First Tree in the Model.
~~~

This plots the rst tree in the model (the tree at index 0). This plot can be saved to le or
shown on the screen using Matplotlib and pyplot.show(). This plotting capability requires
that you have the graphviz library installed1. We can create an XGBoost model on the Pima
Indians onset of diabetes dataset and plot the rst tree in the model (see Section 4.2). The full
code listing is provided below.

~~~
# plot decision tree
from numpy import loadtxt
from xgboost import XGBClassifier
from xgboost import plot_tree
from matplotlib import pyplot

# load data
dataset = loadtxt('pima-indians-diabetes.csv', delimiter=",")

# split data into X and y
X = dataset[:,0:8]
y = dataset[:,8]

# fit model on training data
model = XGBClassifier()
model.fit(X, y)

# plot single tree
plot_tree(model)
pyplot.show()
Listing 7.2: Example of Plotting the First Tree in the XGBoost Model.
~~~

Running the code creates a plot of the rst decision tree in the model (index 0), showing the
features and feature values for each split as well as the output leaf nodes.
Figure 7.1: XGBoost Plot of Single Decision Tree

You can see that variables are automatically named like f1 and f5 corresponding with the
feature indices in the input array. You can see the split decisions within each node and the
dierent colors for left and right splits (blue and red). The plot tree() function takes some
parameters. You can plot specic graphs by specifying their index to the num trees argument.
For example, you can plot the 5th boosted tree in the sequence as follows:

~~~
plot_tree(model, num_trees=4)
Listing 7.3: Plot a Specic Decision Tree within an XGBoost Model.
~~~

You can also change the layout of the graph to be left to right (easier to read) by changing
the rankdir argument as LR (left-to-right) rather than the default top to bottom (UT). For
example:

~~~
plot_tree(model, num_trees=0, rankdir='LR')
Listing 7.4: Use Left-to-Right Layout When Plotting Trees.
The result of plotting the tree in the left-to-right layout is shown below.
Figure 7.2: XGBoost Plot of Single Decision Tree Left-To-Right
~~~

# 7.2 Summary

In this tutorial you learned how to plot individual decision trees from a trained XGBoost
gradient boosted model in Python. This concludes Part II of this book. Next in Part III you
will build upon these basic skills with XGBoost, starting with how to save and load an XGBoost
model to le.