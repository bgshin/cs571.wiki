* Write a method that returns the argument candidates of the predicate using the higher-order pruning.  Create a wiki page called `Semantic Role Labeling` and post your answer.

```java
public List<NLPNode> getArgumentCandidateList(NLPNode[] nodes, int predicateID)
{
	List<NLPNode> candidates = new ArrayList<NLPNode>();;

        Set<NLPNode> ancestors =  nodes[predicateID].getAncestorSet();

        // ancestors' dependents
        for (NLPNode n:ancestors) {
            for (NLPNode d:n.getDependentList())
                if (d.compareTo(nodes[predicateID])!=0)
                    candidates.add(d);
        }

        //subtree
        Queue<NLPNode> queue = new LinkedList<NLPNode>();
        queue.clear();
        queue.add(nodes[predicateID]);

        while(!queue.isEmpty()) {
            NLPNode node = queue.remove();

            List<NLPNode> dependents = node.getDependentList();
            for (NLPNode n : dependents) {
                queue.add(n);
                candidates.add(n);
            }
        }

        return candidates;
}
```

* [Source code link](https://github.com/bgshin/emorynlp/blob/master/src/main/java/edu/emory/mathcs/nlp/emorynlp/srl/quiz6.java)
* [Test code link](https://github.com/bgshin/emorynlp/blob/master/src/test/java/edu/emory/mathcs/nlp/emorynlp/benchmark/Quiz6.java)