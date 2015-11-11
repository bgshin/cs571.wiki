## Usage

* Ambiguity class with word window size 3
```bash
ARG_TST='-c src/main/resources/configuration/config_train_ner.xml  -t /home/bgshin/works/data/ -te trn.bilou -d /home/bgshin/works/data/ -de tst.bilou -f 4'
ARG_DEV='-c src/main/resources/configuration/config_train_ner.xml  -t /home/bgshin/works/data/ -te trn.bilou -d /home/bgshin/works/data/ -de dev.bilou -f 4'
mvn exec:java -Dexec.mainClass="edu.emory.mathcs.nlp.bin.NERTrain" -Dexec.args="$ARG_DEV"
```

* Ambiguity class with word window size 2
```bash
ARG_TST='-c src/main/resources/configuration/config_train_ner.xml  -t /home/bgshin/works/data/ -te trn.bilou -d /home/bgshin/works/data/ -de tst.bilou -f 3'
ARG_DEV='-c src/main/resources/configuration/config_train_ner.xml  -t /home/bgshin/works/data/ -te trn.bilou -d /home/bgshin/works/data/ -de dev.bilou -f 3'
mvn exec:java -Dexec.mainClass="edu.emory.mathcs.nlp.bin.NERTrain" -Dexec.args="$ARG_DEV"
```

* Ambiguity class with default features
```bash
ARG_TST='-c src/main/resources/configuration/config_train_ner.xml  -t /home/bgshin/works/data/ -te trn.bilou -d /home/bgshin/works/data/ -de tst.bilou -f 0'
ARG_DEV='-c src/main/resources/configuration/config_train_ner.xml  -t /home/bgshin/works/data/ -te trn.bilou -d /home/bgshin/works/data/ -de dev.bilou -f 0'
mvn exec:java -Dexec.mainClass="edu.emory.mathcs.nlp.bin.NERTrain" -Dexec.args="$ARG_DEV"
```