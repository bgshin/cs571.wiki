* Write a method that takes two arrays of NERNode and returns the F1-score of the named entities with exact match. 
  * Since named entities can have various number of chunks in one sentence, I considered the exact matched case as correct prediction.
  * the methods is designed as follows

```java
public double getF1(NERNode[] gold, NERNode[] sys) {
        double True_Positives=0;
        double False_Positives=0;
        double False_Negatives=0;


        int i,j; // i for gold, j for sys

        // find exact match (True_Positives)
        for (i=0; i<gold.length; i++) {
            String gold_i = gold[i].getNamedEntityTag();
            if (gold_i.length()==0)
                continue;

            boolean is_gold_found=false;
            for (j=0; j<sys.length; j++) {
                String sys_j = sys[j].getNamedEntityTag();
                if (sys_j.length()==0)
                    continue;

                if (gold_i.compareTo(sys_j) == 0 && isSame(gold[i], sys[j])) {
                    // sys predicts correctly
                    True_Positives++;
                    is_gold_found=true;
                }
            }

            if (is_gold_found==false)
                False_Negatives++;// sys doesn't predict
        }

        // find False_Positives
        for (j=0; j<sys.length; j++) {
            String sys_j = sys[j].getNamedEntityTag();
            if (sys_j.length()==0)
                continue;

            False_Positives++;
            for (i=0; i<gold.length; i++) {
                String gold_i = gold[i].getNamedEntityTag();
                if (gold_i.length()==0)
                    continue;
                if (gold_i.compareTo(sys_j) == 0 && isSame(gold[i], sys[j])) {
                    // sys predicts correctly
                    False_Positives--;
                }
            }
        }

        System.out.println(True_Positives);
        System.out.println(False_Negatives);
        System.out.println(False_Positives);


        double Precision = True_Positives / (True_Positives + False_Positives);
        double Recall = True_Positives / (True_Positives + False_Negatives);
        double f1 = Precision*Recall/(Precision+Recall);

        System.out.println(Precision);
        System.out.println(Recall);
        System.out.println(f1);


        return f1;
    }

    public boolean isSame(NERNode a, NERNode b) {
        boolean c2=a.isLemma(b.getLemma());
        boolean c3=a.isPOSTag(b.getPOSTag());

        return c2&&c3;
    }
```

  * Test code for this method is available at [here](https://github.com/bgshin/cs571/blob/master/src/test/java/edu/emory/mathcs/nlp/component/ner/NERNodeTest.java)