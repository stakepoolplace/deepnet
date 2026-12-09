# V21 · Vérification de clôture J2R et GRADDIAG‑2

Cette note complète les rapports définitifs [J2R](REPORT_V21_HCMT_J2R.md), [GRADDIAG‑2 ROUTE](REPORT_V21_GRADDIAG2.md) et [GRADDIAG‑2 J2R](REPORT_V21_GRADDIAG2_J2R.md). Les verdicts et fichiers historiques sont conservés. Les trois analyses gelées ont produit les mêmes octets que les sorties archivées. Un second parseur indépendant vérifie les dénominateurs et restitue les comptes, avec la distinction ci-dessous pour l'affichage d'une baisse à petite amplitude. Les traitements ont relu les résultats locaux achevés, sans entraînement ni réexécution des audits JVM.

## J2R · Deux panneaux au pas 9 000

Les 16 exécutions, quatre par bras, atteignent 9 000 mises à jour et 144 000 épisodes chacune. Les valeurs d'acquisition et de conservation viennent de EVAL, un panneau de 150 épisodes par type, à graine fixe et renouvelé par type mais partagé entre jalons. Les verdicts terminaux définis sur la fin utilisent FINAL_PAR_TYPE, un panneau de 200 épisodes par type et partition dont la graine diffère. Deux exemples illustrent la différence.

- CALT, monde 1, graine 1. COMP vaut 0,927 à la dernière EVAL et 0,955 au panneau terminal. Le gel compte cette cellule parmi les deux COMP maîtrisés en fin de CALT. La courbe EVAL ne franchit pas son seuil d'acquisition.
- C, monde 1, graine 1. CTX vaut 0,947 à la dernière EVAL et 0,955 au panneau terminal. La ligne de formation imprime 0,95 à deux décimales, mais le test emploie la valeur non arrondie à deux décimales, 0,947.

RR‑1, RR‑2 et RR‑3 sont répliquées. RR‑4 n'est pas répliquée et aucune des quatre exécutions M ne termine avec COMP < 0,50. Une seule exécution, CALT monde 0 graine 2, satisfait J2‑1 et le seuil 0,80 sur les trois TEST_STRUCT. C maintient COMP dans les quatre exécutions selon FINAL, et S échoue à le conserver après sa phase. Aucune conclusion causale sur l'ordre seul ne découle d'une comparaison qui change aussi les expositions.

| Bras | COMP frais | ASSOC frais | CTX frais |
|---|---:|---:|---:|
| M | Non instrumenté | Non instrumenté | Non instrumenté |
| S | 48 000 | 48 000 | 48 000 |
| C | 87 965–88 227 | 39 686–40 201 | 15 834–16 087 |
| CALT | 39 918–40 294 | 87 744–88 010 | 15 846–16 072 |

Les totaux par type sont des observations du journal. Les bras instrumentés affichent un rejeu vide. Dans M, seule la somme de 144 000 est comptée dans les logs, et le tirage uniforme entre les trois tâches spécifie 48 000 épisodes attendus par type, sans garantir le réalisé. L'exposition COMP observée de CALT correspond à environ 2 495–2 518 mises à jour équivalentes. C en reçoit environ 5 498–5 514. Les performances n'ont donc pas le même dénominateur d'exposition COMP malgré un budget global d'épisodes égal.

## GRADDIAG‑2 · Contrôles et comparabilité des pas

Le second parseur vérifie le marqueur de fin et la couverture exacte de deux lots de chacun des trois types à chaque point. N0 vaut exactement zéro dans les 180/180 contrôles ROUTE (30 sauvegardes) et 480/480 contrôles J2R (80 sauvegardes). La quantité contrôlée et imprimée est la différence de perte du lot source après un déplacement nul. Le contrôle n'est pas un test de trajectoire complète Adam. L'analyse N1 opère sur des pertes et erreurs standard affichées à cinq décimales. Les effets proches du seuil sont sensibles à cet arrondi et, ponctuellement, aux comparaisons binaires du parseur. On conserve les verdicts de ce dernier.

Sur ROUTE, les pas ADAM_REEL généralisent à leur type dans 50/90 cas pour R0 et 44/90 pour R1, contre 63/90 et 60/90 avec GRAD. Les interférences sur les autres types sont 28/180 et 48/180 pour ADAM_REEL, contre 16/180 et 14/180 avec GRAD. Ces dosages soutiennent la lecture descriptive de Q3. Pour Q4, à 4 500 mises à jour les pas ASSOC sous ADAM_REEL ne montrent aucune interférence soutenue avec COMP dans S (0/8) et en montrent 6/8 dans C. Le résultat ne mesure pas ce qui aurait causé l'oubli de COMP dans S.

La comparaison à norme égale oppose ADAM_REEL et GRAD, ainsi que la direction ALEA de référence. ADAM_NEUF remet moments et horloge à zéro avant le calcul et possède sa propre norme. Le ratio norme neuve / réelle a une médiane de 4,36–4,61 dans ROUTE et de 4,44–4,61 dans J2R selon le bras. Son étendue dans J2R est 2,65–9,27. Les cosinus décrivent des directions et les effets sur la perte restent la mesure principale. Le lot source est homogène par tâche, même lorsque l'entraînement historique mélange des tâches. Une direction dite réelle reproduit le calcul du pas dans l'état Adam sauvegardé sur ce lot diagnostique, dont l'historique de moments peut refléter plusieurs tâches. Elle ne prétend pas retrouver le lot effectivement utilisé lors de la campagne.

### Précision sur le signe à petite amplitude

Dans Q2 en mélange, la case historique ADAM_NEUF pour ASSOC → COMP affiche **3/12**, qui compte les trois flèches de bénéfice visibles et les douze hausses aux deux amplitudes. L'application littérale de N1 séparément à la petite amplitude donne **4 baisses sur 40**. Le quatrième cas est le lot ASSOC 0 de M, monde 1, graine 1, pas 3 000. La perte COMP baisse de −0,00155 ± 0,00062 à f = 0,1, pour ALEA +0,00003 ± 0,00002. À f = 1 elle augmente de +0,02461 ± 0,00614. Le parseur gelé privilégie l'étiquette hausse à f = 1 dans ce cas mixte, masquant la flèche de baisse à f = 0,1. Les 12 interférences soutenues demeurent inchangées. Ce cas illustre la dépendance à l'amplitude et ne change aucun verdict.

## Reproduction locale

Les scripts gelés sont dans hcmt/j2r et hcmt/graddiag2. L'adaptation déclarée hcmt/relais-codex-20261209/analyse_grad.py normalise les noms de liens temporaires pour J2R. Le parseur gelé n'est pas édité. Un outil de seconde lecture, des CSV indépendants et les sorties reproduites sont conservés dans le dossier autonome indiqué dans la passation.

Les sources de vérification, journaux de comparaison et exports sont disponibles dans [l'archive autonome](/home/eric/hna-convergence-20261209/validation/v21/).
