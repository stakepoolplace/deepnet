# HNA V22 · Compilation et contrôles

Les classes Java HNA se compilent avec un JDK 21 sur un classpath indépendant. Depuis la racine du dépôt, avec `JAVA_HOME` pointant vers le JDK :

```bash
classes=$(mktemp -d)
"$JAVA_HOME/bin/javac" -d "$classes" -sourcepath src/main/java src/main/java/fr/rcrn/icl/Hna*.java
"$JAVA_HOME/bin/java" -cp "$classes" fr.rcrn.icl.HnaTest
"$JAVA_HOME/bin/java" -cp "$classes" fr.rcrn.icl.HnaOperatorProgression test
"$JAVA_HOME/bin/java" -cp "$classes" fr.rcrn.icl.HnaUnifiedTechnical test
"$JAVA_HOME/bin/java" -cp "$classes" fr.rcrn.icl.HnaPlanningInstrument test
```

Les CSV publient les mesures E2-B, ACTION, BILINEAR et UNIFIED. Le [rapport de convergence](../REPORT_V22_HNA_CONVERGENCE.md) donne les résultats par protocole. Les checkpoints complets, lanceurs gelés et manifestes de campagne sont dans la livraison locale `/home/eric/hna-convergence-20261209`. Le diagnostic contextuel utilise les sources d'overlay sous `context/source`, à compiler avec les classes HNA de base et à placer en tête du classpath.

Le [patch autonome](patch/0001-hna-operator-routes-action-frame.patch) est fourni pour les autres copies de la base historique. Sur cette branche les six sources sont présentes. `git apply --reverse --check` permet de vérifier leur correspondance.
