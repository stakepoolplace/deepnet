# CEST — Conceptual Emergence, Context and Skill Transfer (extension du RCRN)

Packages : `fr.rcrn.context`, `fr.rcrn.skill`, `fr.rcrn.math`, `fr.rcrn.world.cest`, `fr.rcrn.neural.CestModel`, `fr.rcrn.reasoning.CestReasoner`, `fr.rcrn.evaluation.Cest*`. Le modèle transformer n'est pas modifié.

## Principe
- Un **contexte** est un concept comme un autre : le réseau `ContextEmergenceNetwork` choisit par attention des concepts actifs (faits, objectif, contextes antérieurs), le compositeur général les compose, le réificateur crée le nœud (provenance `EMERGE_CONTEXT`, relations `DERIVED_FROM`). Aucune table concept→contexte, aucune énumération de contextes.
- Une **compétence** (`SkillRegistry`, extensible) a un embedding ; `SkillActivationNetwork` la sélectionne. Le réseau choisit aussi l'opération (`MathematicalOperationSelector`) et les opérandes (pointeurs). `ArithmeticExecutor` exécute de façon déterministe sur des valeurs typées et ne choisit jamais la stratégie ; unités incompatibles → échec explicite.
- Le résultat est réifié (nœud `RESULTAT`, provenance `SKILL_RESULT`) ; `ContextStack` (profondeur, cycles, répétitions) ramène à la racine en conservant objectif et résultats.
- `ContextMemory` : consolidation explicite ; la réutilisation d'un contexte mémorisé ne modifie aucun poids.
- Variantes : A RCRN initial · B routeur à 4 contextes prédéfinis · C contextes émergents · D C + mémoire.

## Limites / écarts
- DJL n'est pas utilisé : autodiff maison en Java pur, vérifié par différences finies. Écart volontaire par rapport à la spec.
- Aucune compétence nouvelle n'est apprise automatiquement : le registre est étendu à la main ; le réseau apprend seulement à sélectionner celles qui existent.

## Lancer
```
mvn -o test -Dtest='Cest*Test'                       # tests unitaires + CEST-01..16
mvn -o exec:java -Dexec.mainClass=fr.rcrn.CestDemo   # démo (modèle D : experiments/models/ ou entraînement rapide)
java -cp "target/classes:$(mvn -o -q dependency:build-classpath -Dmdep.outputFile=/dev/stdout)" fr.rcrn.evaluation.BenchmarkRunner cest --seeds 5 --epochs 24 --threads 8 --out experiments/cest_report.md
... BenchmarkRunner cest-strict --seeds 3 --epochs 24 --out experiments/cest_strict_report.md
```
Résultats : `experiments/cest_report.md`, `experiments/cest_strict_report.md`, `experiments/CEST_REPORT.md`.
