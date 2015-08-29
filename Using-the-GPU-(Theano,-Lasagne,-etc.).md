Currently, you are not able to invoke Python from PyScriptClassifier by passing in Theano flags, so you must modify the `.theanorc` file (located in your home directory) if you want to use the GPU.

http://deeplearning.net/software/theano/library/config.html

E.g. simply have something like this in your `.theanorc` file:

```
[global]
floatX = float32
device = gpu0
```

Now run your Python script (that uses Theano) from PyScriptClassifier and it should use the GPU!