# Préenregistrement — ARC-AGI-3 v11 : règles de victoire et dynamique écrites par un LLM, certifiées (2 décembre 2026)

Rédigé **avant** toute partie d'évaluation de v11 ; résultats publiés même s'ils réfutent les hypothèses. Répertoire
`experiments/benchmarks/arc3-v11-20261202/` (journal de développement : `NOTE.md`). **Changement de cadre décidé par l'utilisateur** :
la contrainte « pas de LLM pendant la partie » (mission v7) est levée ; modèle choisi par l'utilisateur : `muse-spark-1.3` (OpenCode Zen,
`reasoning_effort` low). Le LLM ne voit que des images observées décrites en objets ; il ne voit jamais le moteur.

## Mécanismes (sur v9)
- **M11-G** : après chaque niveau terminé dont l'image est observée, sauf si une règle déjà enregistrée l'explique (au plus 3 synthèses par
  partie), le LLM écrit `violation(objs)` ; certifiée si elle vaut 0 sur toutes les images de niveau terminé observées et > 0 sur 40 états
  non gagnants du niveau (l'état précédant la victoire d'abord), réparation par contre-exemple (3 tours) ; enregistrée comme prédicat de
  la grammaire (`llm#i`, complexité 3) avec la preuve de v8 (image du niveau terminé, ordre sur les états du niveau).
- **M11-D** : après la première règle enregistrée, le LLM écrit `step(objs, action)` à partir de 60 transitions observées ; certifiée si elle
  reproduit exactement les listes d'objets d'au moins 70 % d'entre elles ; planification meilleur d'abord (20 000 états, 30 s) vers
  `violation = 0` de la règle du LLM la plus crédible ; exécution vérifiée objet par objet ; 2 synthèses de dynamique au plus ; pause de 40
  actions après une recherche sans plan, abandon du modèle après 5.
- Ablation : `v11-nollm` = v9 (reproduction vérifiée sur ft09 graine 6) ; les parties d'évaluation de v9 servent d'ablation.

## Développement (jeux de développement seulement ; aucun jeu de validation joué par v11)
12 jeux, graine 5 (avant les derniers réglages de la recherche) : 15 niveaux contre 17 pour v9 ; règles certifiées dans 11 jeux, dynamique
dans 5 ; aucun plan du LLM trouvé (recherche sans état gagnant : sc25 violation minimale 2, ar25 496, vc33 10 états atteignables).
Le mécanisme n'a donc **pas** montré d'effet positif en développement ; l'évaluation est lancée à la demande de l'utilisateur.

## Évaluation
| Mode | 13 jeux réels de validation | 12 jeux réels de développement |
|---|---|---|
| `v11` | graines 4–13 | graines 4–8 |
Pas de jeux générés (coût) : déclaré. Délai 3 600 s par partie ; 4 parties en parallèle ; plafond de coût 60 $ (au-delà, arrêt, parties
manquantes comptées 0 et déclarées). Jeux de validation réutilisés pour la 10e fois : pas un test indépendant.

## Hypothèses (seuils fixés avant mesure)
- **H1 (principale)** : 13 jeux de validation, `v11` ≥ 1,15 × `v9` (10,20 → 11,73) et IC 95 % bootstrap apparié (jeux) de v11 − v9 > 0.
- **H2** : niveaux au-delà du premier sur ces jeux, `v11` ≥ 1,5 × `v9` (3,20 → 4,80).
- **H3** : sur les parties de validation, au moins 10 % des niveaux gagnés au-delà du premier l'ont été pendant un plan du LLM (mesure :
  parties avec `llmPlanSteps` > 0 et un niveau gagné après la première règle) — décrit sans seuil si non mesurable proprement.
Décrits : coût et temps du LLM, taux de certification, plans du LLM (proposés, pas exécutés, démentis), jeu par jeu.
