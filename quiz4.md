## Quiz4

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

### TrainTask.bagOfWords()
* l = words[j] * vector_size
    * l is the index of the hidden layer, for a given word(words[j]) 
* neu1[k] = sum w_j * x_j
    * because W[k+l] represents weight b/w node k and words[j] 
    * increase wc for taking averaging 
* neu1[k] = 1/|B| sum w_j * x_j
    * averaged scores
* calculate gradients using averaged scores and set them to neu1e
* updates W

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


### TrainTask.skipGram()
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
* According to the code, the parameter passed to it for neu1 is W, but it should be V
    * because we already calculate hidden node values, h_k, through W
    * we need to compute the output score using HV (not HW), so that we can have activation, f(HV)
    * error vector neu1e = (y-f(HV))H
        *  and it should be used for updating V
    * error vector neu1e = (y-f(HV))W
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


### NegativeSampling.learnSkipGram()
* do the similar thing to learnBagOfWords except it gets l1 as parameter
* 
```java
	public void learnSkipGram(Random rand, int word, float[] syn0, float[] syn1, float[] neu1e, double alpha, int l1)
	{
		learnSkipGram(1, word, syn0, syn1, neu1e, alpha, l1);
		
		for (int sample : getNegativeSamples(rand, word))
			learnSkipGram(0, sample, syn0, syn1, neu1e, alpha, l1);
	}
```