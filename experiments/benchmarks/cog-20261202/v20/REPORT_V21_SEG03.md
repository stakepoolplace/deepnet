# REPORT V21 — SEG-03 : répétition avec variation et réutilisation dans une seconde tâche (pilote borné) — 2026-12-06
Protocole figé : `PREREGISTRATION_V21_SEG03.md`, addendum S1o écrit avant observation (`freeze-seg03.txt`).
- 27 exécutions : 9 bras × 3 unités (initialisation, monde) = (1, 17), (2, 3), (3, 5) ; 3 000 mises à jour.
- Identifiabilité vérifiée avant entraînement : `seg03/identifiabilite.txt`. Contrôles techniques 14/14 : `seg03/selftest-seg04.txt`.
- Journaux `seg03/P1/`, analyse `seg03/analyze.py`, synthèse `seg03/summary.txt`. **Exploratoire.**

## Résultats (moyennes sur 3 unités)
Colonnes :
- K3/K6/K8 : exactitude ; inedit : compositions inédites ;
- nrK1/nrK3 : nouvelles réalisations sans adaptation ;
- F1, seg : segments/vrais ;
- ctx : cos(même mot, contextes différents) ; same : cos(motifs différents, même effet) ; diff : cos(effets différents) ; look : cos(ressemblants d'effets différents) ; U = same − diff ;
- subS : substitution de même effet, prédiction inchangée ; subL : ressemblant d'effet différent, conséquence correcte ;
- T3/T2 : transferts sans entraînement ;
- NLm/NLz : nouveau lexique depuis le modèle / depuis zéro ;
- req : requêtes supplémentaires.

| bras | K3 | K6 | K8 | inedit | nrK1 | nrK3 | F1 | seg | ctx | same | diff | look | U | subS | subL | T3 | T2 | NLm | NLz | req |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 (n=3) | 0.90 | 0.69 | 0.71 | 0.82 | 0.30 | 0.27 | 0.31 | 2.81 | 0.99 | 0.20 | 0.13 | 0.11 | 0.07 | 0.85 | 0.90 | 1.00 | 0.94 | 0.34 | 0.19 | 0 |
| S0x (n=3) | 0.89 | 0.81 | 0.78 | 0.86 | 0.34 | 0.29 | 0.33 | 3.37 | 1.00 | 0.27 | 0.16 | 0.12 | 0.11 | 0.86 | 0.95 | 1.00 | 0.94 | 0.43 | 0.19 | 0 |
| S1o (n=3) | 0.96 | 0.90 | 0.85 | 0.90 | 0.08 | 0.12 | 0.35 | 3.33 | 0.99 | 0.42 | 0.23 | 0.06 | 0.19 | 0.94 | 0.97 | 1.00 | 0.95 | 0.41 | 0.19 | 0 |
| S1 (n=3) | 0.98 | 0.89 | 0.87 | 0.94 | 0.19 | 0.18 | 0.34 | 3.36 | 1.00 | 0.34 | 0.16 | 0.12 | 0.18 | 0.95 | 0.98 | 1.00 | 0.97 | 0.40 | 0.19 | 540000 |
| S2 (n=3) | 0.89 | 0.72 | 0.74 | 0.87 | 0.28 | 0.22 | 0.34 | 3.28 | 0.99 | 0.27 | 0.14 | 0.17 | 0.13 | 0.86 | 0.89 | 1.00 | 0.92 | 0.38 | 0.19 | 144000 |
| S3 (n=3) | 0.95 | 0.84 | 0.81 | 0.91 | 0.14 | 0.17 | 0.34 | 3.41 | 1.00 | 0.25 | 0.14 | 0.09 | 0.11 | 0.93 | 0.96 | 1.00 | 0.94 | 0.43 | 0.19 | 684000 |
| A (n=3) | 1.00 | 1.00 | 1.00 | 1.00 | 0.11 | 0.12 | 1.00 | 1.00 | 1.00 | 0.78 | 0.07 | 0.08 | 0.71 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.23 | 0 |
| D (n=3) | 0.99 | 0.90 | 0.86 | 0.96 | 0.20 | 0.17 | 0.66 | 1.68 | 0.89 | 0.60 | 0.11 | 0.18 | 0.49 | 0.98 | 0.99 | 0.99 | 0.99 | 0.22 | 0.16 | 0 |
| N (n=3) | 0.64 | 0.21 | 0.18 | 0.41 | 0.14 | 0.17 | 0.00 | 0.33 | 0.34 | 0.15 | 0.05 | 0.06 | 0.11 | 0.61 | 0.51 | 1.00 | 0.89 | 0.18 | 0.17 | 0 |

minimum–maximum par bras pour U, K6, K8 :
A U 0.32–0.91 K6 1.00–1.00 K8 1.00–1.00
D U 0.43–0.56 K6 0.87–0.94 K8 0.80–0.94
N U -0.03–0.18 K6 0.15–0.29 K8 0.17–0.18
S0 U -0.03–0.14 K6 0.52–1.00 K8 0.56–1.00
S0x U 0.01–0.16 K6 0.43–1.00 K8 0.35–1.00
S1 U 0.08–0.28 K6 0.81–0.99 K8 0.81–0.98
S1o U 0.11–0.28 K6 0.73–0.99 K8 0.69–0.98
S2 U 0.05–0.22 K6 0.50–1.00 K8 0.51–1.00
S3 U -0.01–0.27 K6 0.68–0.94 K8 0.65–0.94

S1 vs S0 : ΔU=+0.110 séparation(min>max)=False -> non satisfait
S2 vs S0 : ΔU=+0.062 séparation(min>max)=False -> non satisfait
descriptifs:
S1 vs S1o : ΔU=-0.015 séparation(min>max)=False -> non satisfait
S1o vs S0 : ΔU=+0.125 séparation(min>max)=False -> non satisfait
S3 vs S0 : ΔU=+0.041 séparation(min>max)=False -> non satisfait
S0x vs S0 : ΔU=+0.039 séparation(min>max)=False -> non satisfait
critère unités fonctionnelles A 2 / 3
critère unités fonctionnelles D 0 / 3
critère unités fonctionnelles N 0 / 3
critère unités fonctionnelles S0 0 / 3
critère unités fonctionnelles S0x 0 / 3
critère unités fonctionnelles S1 0 / 3
critère unités fonctionnelles S1o 0 / 3
critère unités fonctionnelles S2 0 / 3
critère unités fonctionnelles S3 0 / 3

Coûts d'entraînement (unité 1, en secondes) :
- A : 134 s ;
- S0 : 615 s ;
- S1 : 1 060 s, plus 540 000 requêtes ;
- S3 : 898 s, plus 684 000 requêtes.

Les budgets d'exemples T1 sont égaux (96 000), sauf S0x (144 000).

## Verdicts (critères figés)
- **C1 (S1 vs S0)** : ΔU = +0,110, sans séparation des unités. **Non satisfait.**
- **C2 (S2 vs S0)** : ΔU = +0,062. **Non satisfait.**
- **Critère « unités fonctionnelles découvertes »** : 0/3 pour tous les bras appris (S0, S0x, S1, S1o, S2, S3) et pour D et N. Avec frontières exactes (A), 2/3 : le critère est atteignable par l'instrument, une unité donnant U = 0,32.

## Observations (descriptives)
1. **L'organisation compte plus que l'information de comparaison.**
   - S1o (mêmes triplets e1/e2/e3, sans perte contrastive) ≈ S1 : ΔU −0,015 ; K8 0,85 contre 0,87.
   - Les 540 000 requêtes de comparaison n'apportent donc rien de mesurable.
   - L'organisation en triplets (même suite de motifs sous des surfaces différentes) améliore la profondeur par rapport à S0 : K6 0,90 contre 0,69, K8 0,85 contre 0,71. Elle fait plus que S0x, qui a 1,5 fois plus de données (K6 0,81). Cette différence n'est pas séparée sur les 3 unités.
   - Réserve : la distribution des K des triplets (`unit`) peut différer de celle de `gen`. L'effet n'est pas isolé de ce facteur.
2. **Aucun bras appris ne découvre des unités de la taille du mot.**
   - Sur-segmentation ×2,8–3,4 ; F1 0,31–0,35, rappel élevé, précision faible.
   - Les segments restent des fragments de mot, comme dans SEG-01.
   - D (statistique) donne ×1,7, F1 0,66, U 0,49 (0,43–0,56). C'est la meilleure référence non privilégiée, juste sous le seuil.
3. **La seconde tâche (T3) n'exerce aucune pression sur la segmentation.** Les candidats sont isolés et traités comme une unité (prior déclaré) ; le contrôle technique le confirme : gradient nul vers le segmenteur. S2 ne pouvait agir que sur l'opérateur et les feuilles. C'est un **défaut de conception de la pression « réutilisation »** : pour qu'elle contraigne la segmentation, les candidats doivent être des fragments non délimités pris dans des flux. Consigné, non corrigé dans ce pilote.
4. **Mesures non informatives, déclarées comme telles :**
   - **T3 sans entraînement = 1,00 dans tous les bras, N compris.** Un candidat isolé à partir d'un état de départ, c'est exactement T1 avec K = 1. Ce n'est pas un transfert entre tâches.
   - **cos(même mot, contextes différents) ≈ 1** dès que le dernier segment ne contient que les dernières lettres, ce qui est trivial sous sur-segmentation.
   - **Nouvelles réalisations sans adaptation ≈ hasard dans tous les bras, A compris (0,11).** Une nouvelle surface sans aucune expérience n'est pas identifiable dans cet instrument : le test pertinent demande quelques expériences. C'est un défaut de conception de la mesure, pas un résultat négatif sur les modèles.
5. **Transfert vers un nouveau lexique** (200 mises à jour, puis K3–4) :
   - A 0,99 contre 0,23 depuis zéro : l'opérateur à frontières exactes transfère ;
   - bras appris 0,34–0,43 contre 0,19 ;
   - D 0,22.
   La segmentation apprise transfère peu ; l'opérateur ne transfère qu'avec de bonnes unités.
6. **Pas d'effondrement** : les ressemblants d'effets différents ne sont pas plus proches que les effets différents (look ≤ diff + 0,2 partout). Substitution 0,85–0,98 pour les bras appris, inférieure au seuil de 0,90 pour S0 et S2.

## Conclusion
Dans ce pilote, la répétition avec variation et la seconde tâche ne font pas émerger d'unités fonctionnelles de la taille du mot. La comparaison explicite n'ajoute rien à l'organisation.

Pour une suite, trois défauts sont à corriger avant toute nouvelle conclusion :
1. la pression de réutilisation ne touchait pas la segmentation ;
2. la mesure des nouvelles réalisations doit inclure quelques expériences ;
3. l'opérateur partagé reste un repli gauche. TREE sur segmentation latente n'est pas implémenté, écart déclaré.

La référence statistique D reste la plus proche du critère. La piste « D propose, la réutilisation fonctionnelle sélectionne » (directive §7) est la suite naturelle. Non lancée.
