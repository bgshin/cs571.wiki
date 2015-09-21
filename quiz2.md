## Overall
* Best performance score: 97.23
  * decay_rate: 0.4
  * learning_rate: 0.1
  * batch_ratio: 0.15
  * bias: 0
  * algorithm: AdaDelta 
  * features: default

## Hyper-parameters
### Decay rate
![Decay rate](https://raw.githubusercontent.com/bgshin/cs571/master/src/test/resources/edu/emory/mathcs/nlp/img/Q2decay.jpg)
* Almost identical except 1.0. 0.4 shows the best.

### Learning rate
![Learning rate](https://raw.githubusercontent.com/bgshin/cs571/master/src/test/resources/edu/emory/mathcs/nlp/img/Q2learn.jpg)
* The accuracy decreases as the value is increased to 1.0. The best performance is shown at 0.1 

### Batch ratio
![Batch ratio](https://raw.githubusercontent.com/bgshin/cs571/master/src/test/resources/edu/emory/mathcs/nlp/img/Q2batch.jpg)
* The performance goes down at the two extremes. 0.15 is the best choice

### Bias
![Bias](https://raw.githubusercontent.com/bgshin/cs571/master/src/test/resources/edu/emory/mathcs/nlp/img/Q2bias.jpg)
* The bias performs well either 0 or 1.

## Features
I added 1-gram features only for the memory issues. This addition doesn't affect to the result.
```java
	protected void init()
 	{
 		// 1-gram features 
+		add(new FeatureItem<>(-3, Field.simplified_word_form));
 		add(new FeatureItem<>(-2, Field.simplified_word_form));
 		add(new FeatureItem<>(-1, Field.simplified_word_form));
 		add(new FeatureItem<>( 0, Field.simplified_word_form));
 		add(new FeatureItem<>( 1, Field.simplified_word_form));
 		add(new FeatureItem<>( 2, Field.simplified_word_form));
+		add(new FeatureItem<>( 3, Field.simplified_word_form));
 
+		add(new FeatureItem<>(-2, Field.word_shape, 2));
 		add(new FeatureItem<>(-1, Field.word_shape, 2));
 		add(new FeatureItem<>( 0, Field.word_shape, 2));
 		add(new FeatureItem<>( 1, Field.word_shape, 2));
+		add(new FeatureItem<>( 2, Field.word_shape, 2));
 
+		add(new FeatureItem<>(-4, Field.pos_tag));
 		add(new FeatureItem<>(-3, Field.pos_tag));
 		add(new FeatureItem<>(-2, Field.pos_tag));
 		add(new FeatureItem<>(-1, Field.pos_tag));
 @@ -54,6 +59,7 @@ protected void init()
 		add(new FeatureItem<>( 1, Field.ambiguity_class));
 		add(new FeatureItem<>( 2, Field.ambiguity_class));
 		add(new FeatureItem<>( 3, Field.ambiguity_class));
+		add(new FeatureItem<>( 4, Field.ambiguity_class));
 
 		// 2-gram features
 		add(new FeatureItem<>(-2, Field.uncapitalized_simplified_word_form), new FeatureItem<>(-1, Field.uncapitalized_simplified_word_form));
```

## Algorithms
I used AdaDelta only, since it is known to be the best.