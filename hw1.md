## Usage
* added more option in config_train_dep.xml 
  * if want to use neural network, then make 'is_nn' field 'true'
```xml
<is_nn>true</is_nn>
```
  * if want cube activation, , then make 'activation_cube' field 'true'
```xml
<activation_cube>true</activation_cube>
```
  * number of hidden node size can be adjusted using 'hidden_size'
```xml
<hidden_size>100</hidden_size>
```


## Algorithm
* We made FeedForwardNeuralNetwork usable for a model and optimizer
  * If NN is used, instead of having predictBest of a model we made FeedForwardNeuralNetwork.predictBest called
  * CubeFunction is added to activation

## Features
  * DEPFeatureTemplateStanford is used
  