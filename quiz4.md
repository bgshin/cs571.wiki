# Quiz4


### TrainTask.adjustLearningRate()
* as iteration goes alpha gets smaller since word_count_global is increased
* it gets decreased until ALPHA_MIN_RATE
```java
void adjustLearningRate()
	{
		double rate = Math.max(ALPHA_MIN_RATE, 1 - MathUtils.divide(word_count_global, train_iteration * word_count_train + 1));
		alpha_global = alpha_init * rate;
	}
```

## bagOfWords
### TrainTask.bagOfWords()
* words: input
* word: output
* neu1[k] = sum w_j * x_j
* and then, neu1[k] = 1/|B| sum w_j * x_j
* learnBagOfWords calculates gradients, and set them to neu1e
* updates W using neu1e
```java
	void bagOfWords(int[] words, int index, int window, Random rand, float[] neu1e, float[] neu1)
	{
		int i, j, k, l, wc = 0, word = words[index];

		// input -> hidden
		for (i=-window,j=index+i; i<=window; i++,j++)
		{
			if (i == 0 || words.length <= j || j < 0) continue;
			l = words[j] * vector_size;
			for (k=0; k<vector_size; k++) neu1[k] += W[k+l];
			wc++;
		}
		
		if (wc == 0) return;
		for (k=0; k<vector_size; k++) neu1[k] /= wc;
		optimizer.learnBagOfWords(rand, word, W, neu1, neu1e, alpha_global);
		
		// hidden -> input
		for (i=-window,j=index+i; i<=window; i++,j++)
		{
			if (i == 0 || words.length <= j || j < 0) continue;
			l = words[j] * vector_size;
			for (k=0; k<vector_size; k++) W[k+l] += neu1e[k];
		}
	}
```



### NegativeSampling.learnBagOfWords()
* parameters passed to it: (rand, word, W(syn1), neu1, neu1e, alpha_global)
* update weights for a positive label and then do it for some(5) negative samples
```java
	public void learnBagOfWords(Random rand, int word, float[] syn1, float[] neu1, float[] neu1e, double alpha)
	{
		learnBagOfWords(1, word, syn1, neu1, neu1e, alpha);
		
		for (int sample : getNegativeSamples(rand, word))
			learnBagOfWords(0, sample, syn1, neu1, neu1e, alpha);
	}
```

### optimizer.learnBagOfWords()
* parameters passed to it: (1 or 0, word, W(syn1), neu1, neu1e, alpha_global)
* I think there is a bug in this code
* According to the code, the parameter passed to it for syn1 is W, but it should be V
    * because we already calculate hidden node values, h_k, through W
    * we need to compute the output score using HV (not HW), so that we can have activation, f(HV)
    * error vector neu1e = (y-f(HV))H
        *  and it should be used for updating V
    * error vector syn1 = \sum_{i for x_i \in context}(y-f(HV))x_i
        *  and it should be used for updating W

```java
    protected void learnBagOfWords(int label, int word, float[] syn1, float[] neu1, float[] neu1e, double alpha)
	{
		int l = word * vector_size, k;
		double score = 0, gradient;
		
		// hidden -> output
		for (k=0; k<vector_size; k++) score += neu1[k] * syn1[k+l];
		gradient = (label - sigmoid.get(score)) * alpha;
		
		if (gradient != 0)
		{
			// output -> hidden
			for (k=0; k<vector_size; k++) neu1e[k] += syn1[k+l] * gradient;
			// hidden -> output
			for (k=0; k<vector_size; k++) syn1[k+l] += neu1[k] * gradient;
		}
	}
```

## skipGram
### TrainTask.skipGram()
* word: input
* words: output
* l1 = words[j] * vector_size
    * l1 is the index of the hidden layer, for a given word(words[j]) 
* calculate gradients using averaged scores and set them to neu1e
* updates W

```java
	void skipGram(int[] words, int index, int window, Random rand, float[] neu1e)
	{
		int i, j, k, l1, word = words[index];
		
		for (i=-window,j=index+i; i<=window; i++,j++)
		{
			if (i == 0 || words.length <= j || j < 0) continue;
			l1 = words[j] * vector_size;
			Arrays.fill(neu1e, 0);
			optimizer.learnSkipGram(rand, word, W, V, neu1e, alpha_global, l1);
			
			// input -> hidden
			for (k=0; k<vector_size; k++) W[l1+k] += neu1e[k];
		}
	}
```
### NegativeSampling.learnBagOfWords()
* parameters: rand, word, W(syn0), V(syn1), neu1e, alpha_global, l1
* the same with learnBagOfWords except parameters

```java
public void learnSkipGram(Random rand, int word, float[] syn0, float[] syn1, float[] neu1e, double alpha, int l1)
	{
		learnSkipGram(1, word, syn0, syn1, neu1e, alpha, l1);
		
		for (int sample : getNegativeSamples(rand, word))
			learnSkipGram(0, sample, syn0, syn1, neu1e, alpha, l1);
	}
```
### NegativeSampling.learnSkipGram()
* parameters: 0 or 1, word, W(syn0), V(syn1), neu1e, alpha_global, l1
* l1: output index of V for each context word
* l2: input index of W for a specific word
  * I think l1 and l2 should be changed, because l1 is used for input weight W, and l2 is used for V 
```java
	protected void learnSkipGram(int label, int word, float[] syn0, float[] syn1, float[] neu1e, double alpha, int l1)
	{
		int l2 = word * vector_size, k;
		double score = 0, gradient;
		
		// input -> output
		for (k=0; k<vector_size; k++) score += syn0[k+l1] * syn1[k+l2];
		gradient = (label - sigmoid.get(score)) * alpha;
		
		if (gradient != 0)
		{
			// output -> hidden
			for (k=0; k<vector_size; k++) neu1e[k] += syn1[k+l2] * gradient;
			// input -> output
			for (k=0; k<vector_size; k++) syn1[k+l2] += syn0[k+l1] * gradient;
		}
	}
```