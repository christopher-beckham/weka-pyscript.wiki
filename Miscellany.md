Having to run WEKA to debug a Python script may be inconvenient. PyScriptClassifier provides a helper class called `ArffToPickle`, which will convert any ARFF file to a Python pickle (i.e., a serialised Python object) so that scripts can be tested independently of WEKA if the user so desires. The class is invoked like so:

```
java weka.Run .ArffToPickle \
    -i <input arff> \
    -o <output pickle> \
    -c <class index> \
    [-impute] [-standardize] [-binarize] [-debug]
```
More conveniently, however, PyScriptClassifier comes with a Python module called `pyscript` which can be used to convert ARFF files to an `args` object within a Python script. Simply install the module by running `python setup.py install` in the root directory of the PyScriptClassifier repository to install it.

The code below shows how to use the `ArffToArgs` class from the `pyscript` module to test out a classifier within Python. In this example we create an `args` object from the Iris dataset and call the `train` function, to emulate what WEKA does when it trains a classifier.

```
from pyscript.pyscript import ArffToArgs

def train(args):
    pass

def describe(args, model):
    pass

def test(args, model):
    pass

if __name__ == '__main__':
    f = ArffToArgs()
    f.set_input("datasets/iris.arff")
    args = f.get_args()
    f.close()
    # train model
    model = train(args)
```

Notice how we used the `__name__ == __main__` if statement to ensure that the block of code following this statement only gets executed when we invoke the script from the command-line -- when we execute a script like this in WEKA, it will not be executed.

Serialised PyScriptClassifier models maintain a reference to a Python script on the file system, and if the script that the model is referring to is moved then it will no longer work (unless the `-save` flag is used, but this saves a copy of the script in the model). To remedy this issue, PyScriptClassifier comes with another helper class called `ChangeScriptPath` that can deserialise the model and change the path name of the Python script inside. This helper class is invoked as follows:

```
java weka.Run .ChangeScriptPath \
    -i <input model> \
    -o <output model> \
    -script <new path to script>
```

The below code shows an example usage of this.

```
# create a zeror model from iris.arff and save the model to
# /tmp/zeror.model
java weka.Run .PyScriptClassifier \
    -script scripts/zeror.py \
    -t datasets/iris.arff -no-cv -d /tmp/zeror.model

# use the model to predict on the same dataset (iris.arff)
java weka.Run .PyScriptClassifier \
    -l /tmp/zeror.model \
    -T datasets/iris.arff

# make a copy of the script somewhere else
cp scripts/zeror.py /tmp/zeror.py

# make a new model that references /tmp/zeror.py instead of
# scripts/zeror.py
java weka.Run .ChangeScriptPath \
    -i /tmp/zeror.model -o /tmp/zeror_2.model \
    -script "/tmp/zeror.py"

# use new model to predict iris.arff
java weka.Run .PyScriptClassifier \
    -l /tmp/zeror_2.model \
    -T datasets/iris.arff
```

To ensure that users pass the sensible arguments to a script, the `train()` function can be decorated using the `uses` decorator. This decorator takes a list of strings that are valid arguments to the script. An example is shown below.

```
@uses(["foo","bar"])
def train(args):
  foo = args["foo"]
  bar = args["bar"]
  ...
def describe(args, model):
  ...
def test(args, model):
  ...
```

If an argument is passed that is not `foo` or `bar` then an exception will be thrown by PyScriptClassifier.

Lastly, the `output-debug-info` flag may prove useful when issues occur with a Python script -- this will print to standard error all the commands that get executed on the Python VM (if WEKA is run from the command-line) or in the error log (in WEKA's Explorer). Likewise, the `-stdout` flag can be useful as it prints any standard out from the invoked Python script.
