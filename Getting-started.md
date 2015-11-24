In this page I will provide some example code on how to get started using PyScriptClassifier.

If we look in the `datasets` folder in the root directory, there are a couple of ARFF files, but the one we'll focus on is `iris.arff` (it doesn't actually matter what ARFF we use in this example, as long as it's a classification dataset). In order to make things easy, we'll use Scikit-Learn to build one of our scripts.

To make things simple and easy to debug, we will start writing a Python script and test it out on the command line, and when we're finally done we will run it in WEKA. Let's create a Python script called `scikit-rf.py` and add the following:

```
from sklearn.ensemble import RandomForestClassifier
from pyscript.pyscript import ArffToArgs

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

Ok, now while we can test this within WEKA and use the `-stdout` flag to debug the script, we can actually test the script entirely within Python if so we prefer and this can be done by adding the following code at the end of the script:

```
if __name__ == '__main__':
    f = ArffToArgs()
    f.set_input("datasets/iris.arff")
    f.set_class_index("last") # default is "last" but let's do this anyway
    args = f.get_args()
    f.close()

    args["num_trees"] = 10
    rf_model = train(args)
```

What we did was use the `ArffToArgs` class to generate an args object from the ARFF file, and then we added an extra variable to args called `num_trees` - this is because the `train()` function in `scikit-rf.py` expects this argument to determine how many trees to build.

To see how the classifier processes new instances, let's add a bit more code to the end:

```
args["X_test"] = args["X_train"]
preds = test(args, rf_model)
for pred in preds:
  print pred
```

In this block of code we simply define the test set to be the same as the training set and insert it into `args` with the name `X_test` (we don't care that the test set is the training set because in this case, we just want to see how the script behaves). Then, we invoke the `test()` method, providing `args` and the model that we trained earlier by calling the `train()` function. What is returned by `test()` is an n*k array, where n = the number of test instances and k = the number of classes (an array of probability distributions).

Ok, now it's time to test this script from WEKA. Run this in the terminal (this defaults to a 10-fold cross-validation):

```
java weka.Run .PyScriptClassifier \
    -cmd python \
    -script scikit-rf.py \
    -args "num_trees=10" \
    -t datasets/diabetes.arff \
    -c last
```

These were the results I obtained:

```
Options: -cmd python -script scikit-rf.py -args 'num_trees'=10

RandomForestClassifier with 10 trees

Time taken to build model: 1.19 seconds
Time taken to test model on training data: 0.14 seconds

=== Error on training data ===

Correctly Classified Instances         758               98.6979 %
Incorrectly Classified Instances        10                1.3021 %
Kappa statistic                          0.9712
Mean absolute error                      0.1148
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
Mean absolute error                      0.3195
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