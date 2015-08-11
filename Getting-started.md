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
    return predict_proba(X_test)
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