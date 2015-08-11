In this page I will provide some example code on how to get started using PyScriptClassifier.

If we look in the `datasets` folder in the root directory, there are a couple of ARFF files, but the one we'll focus on is `diabetes.arff`. It doesn't actually matter what ARFF we use in this example, as long as it's a classification dataset. In order to make things easy, we'll use. Note that in this case we could have simply used the `wekaPython` package to build a Scikit-Learn model, but for the sake of succinctness we'll keep moving along with this.

To make things simple and easy to debug, we will start writing a Python script and test it out on the command line, and when we're finally done we will run it in WEKA.

To get started, `cd` into the `datasets` folder and run the following:

```
java weka.Run weka.classifiers.pyscript.PyScriptClassifier \
-fn ../scripts/zeror.py \
-t diabetes.arff \
-df diabetes.pkl.gz \
-x 2
```

The `-df` flag tells PyScriptClassifier that we want to serialise the ARFF file to a pickle, which is a file that represents a serialised Python object. In this case, the Python script we specify doesn't matter (i.e. `-fn`) since we only want the pickle files. Because we have set the number of cross-validation folds to be 2, WEKA will do the following:

* Build a model on the entire training set, then test on the entire training set
* Cut training set into 2 folds, train on fold 1 and test on fold 2
* Train on fold 2 and test on fold 1

This means we'll get 6 pkl.gz files:

```
diabetes.pkl.gz.test
diabetes.pkl.gz.train

diabetes.pkl.gz.test.0
diabetes.pkl.gz.test.1
diabetes.pkl.gz.train.0
diabetes.pkl.gz.train.1
```