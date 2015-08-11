In this page I will provide some example code on how to get started using PyScriptClassifier.

If we look in the `datasets` folder in the root directory, there are a couple of ARFF files, but the one we'll focus on is `diabetes.arff` (it doesn't actually matter what ARFF we use in this example, as long as it's a classification dataset). In order to make things easy, we'll build a classifier with the help of Scikit-Learn (note that this is purely illustrative, because we could have simply used the `wekaPython` package to build a Scikit-Learn model instead).

To make things simple and easy to debug, we will start writing a Python script and test it out on the command line, and when we're finally done we will run it in WEKA. Throughout this tutorial it probably won't be entirely clear why we're doing the steps we are doing but hopefully it will become clear at the end.

To get started, `cd` into the `datasets` folder and run the following:

```
java weka.Run weka.classifiers.pyscript.PyScriptClassifier \
-fn ../scripts/zeror.py \
-t diabetes.arff \
-df diabetes.pkl.gz \
-no-cv
```

The `-df` flag tells PyScriptClassifier that we want to serialise the ARFF file to a pickle, which is a file that represents a serialised Python object (more specifically, a gzipped pickle). In this case, the Python script we specify doesn't matter (i.e. the `-fn` parameter) since we're only invoking PyScriptClassifier for the purposes of dumping out a pickle file. The `-no-cv` flag tells WEKA to not do any cross-validation, i.e. simply train a model on the entire dataset then predict on it. This should spit out two files called `diabetes.pkl.gz.train` and `diabetes.pkl.gz.test` - ignore the latter, we only care about the other one.

Now, we need to write code that will load in this pickle. Write a Python script containing this code and call it `driver.py`:

```
import gzip
import cPickle as pickle
import imp
import sys

f = gzip.open("diabetes.pkl.gz.train", "rb")
args = pickle.load(f)
f.close()
```

In this code we load the pickle into Python into a variable called `args`. If we wanted to we could execute this code in the Python interpreter and look at what's inside `args`.

Now, it's time to create our actual classifier. Let's create another Python script called `scikit-rf.py` and add the following:

```
from sklearn.ensemble import RandomForestClassifier

def train(args):
    X_train = args["X_train"]
    y_train = args["y_train"].flatten()
    rf = RandomForestClassifier(n_estimators=args["num_trees"]) # user needs to specify num trees
    rf = rf.fit(X_train, y_train)
    return rf

def describe(args, model):
    return "RandomForestClassifier with %i trees" % args["num_trees"]

def test(args, model):
    X_test = args["X_test"]
    return model.predict_proba(X_test).tolist()
```

Ok, now add the following code at the end of `driver.py`:

```
args["num_trees"] = 10
cls = imp.load_source("cls", "scikit-rf.py")
model = cls.train(args)
```

First, we pass a custom argument to the `args` variable called `num_trees` - this is because the `train()` function in `scikit-rf.py` expects this argument. After this, we dynamically load in `scikit-rf.py` and invoke the `train()` function, passing in the `args` variable.

All we have to do now is run `driver.py`, and it will train a random forest model on the diabetes dataset!

To see how the classifier processes new instances, let's add a bit more code to the end of `driver.py`:

```
args["X_test"] = args["X_train"]
preds = cls.test(args, model)
for pred in preds:
  print pred
```

In this block of code we simply define the test set to be the same as the training set and insert it into `args` with the name `X_test`. Then, we invoke the `test()` method, providing `args` and the model that we trained earlier by calling the `train()` function. What is returned by `test()` is an n*k array, where n = the number of test instances and k = the number of classes (an array of probability distributions).

Ok, now it's time to test this script properly (i.e. using WEKA, rather than `driver.py`). Run this in the terminal:

```
java weka.Run weka.classifiers.pyscript.PyScriptClassifier \
-fn scikit-rf.py \
-xp "'num_trees'=10" \
-t diabetes.arff
```

These were the results I obtained:

```
Options: -fn scikit-rf.py -xp 'num_trees'=10

RandomForestClassifier with 10 trees

Time taken to build model: 1.19 seconds
Time taken to test model on training data: 0.14 seconds

=== Error on training data ===

Correctly Classified Instances         758               98.6979 %
Incorrectly Classified Instances        10                1.3021 %
Kappa statistic                          0.9712
Quadratic Weighted Kappa 0.9712437095614666Mean absolute error                      0.1148
Root mean squared error                  0.1701
Relative absolute error                 25.2686 %
Root relative squared error             35.6862 %
Coverage of cases (0.95 level)         100      %
Mean rel. region size (0.95 level)      80.0781 %
Total Number of Instances              768


=== Detailed Accuracy By Class ===

                 TP Rate  FP Rate  Precision  Recall   F-Measure  MCC      ROC Area  PRC Area  Class
                 0.994    0.026    0.986      0.994    0.990      0.971    0.999     1.000     tested_negative
                 0.974    0.006    0.989      0.974    0.981      0.971    0.999     0.998     tested_positive
Weighted Avg.    0.987    0.019    0.987      0.987    0.987      0.971    0.999     0.999


=== Confusion Matrix ===

   a   b   <-- classified as
 497   3 |   a = tested_negative
   7 261 |   b = tested_positive



=== Stratified cross-validation ===

Correctly Classified Instances         566               73.6979 %
Incorrectly Classified Instances       202               26.3021 %
Kappa statistic                          0.3883
Quadratic Weighted Kappa 0.3883035770613842Mean absolute error                      0.3195
Root mean squared error                  0.42
Relative absolute error                 70.3029 %
Root relative squared error             88.1242 %
Coverage of cases (0.95 level)          98.3073 %
Mean rel. region size (0.95 level)      89.5833 %
Total Number of Instances              768


=== Detailed Accuracy By Class ===

                 TP Rate  FP Rate  Precision  Recall   F-Measure  MCC      ROC Area  PRC Area  Class
                 0.860    0.493    0.765      0.860    0.810      0.395    0.789     0.851     tested_negative
                 0.507    0.140    0.660      0.507    0.574      0.395    0.789     0.642     tested_positive
Weighted Avg.    0.737    0.370    0.729      0.737    0.727      0.395    0.789     0.778


=== Confusion Matrix ===

   a   b   <-- classified as
 430  70 |   a = tested_negative
 132 136 |   b = tested_positive

```