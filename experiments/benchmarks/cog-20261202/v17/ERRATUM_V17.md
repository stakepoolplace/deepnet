# Erratum v17 (rédigé le 3 décembre 2026, après v18 phase 1) — les verdicts de REPORT_V17.md ne sont pas modifiés

Le perceur utilisé par v17 (`lang/world.py`) ignorait les rangées ≥ 60 ; la main/le jeton occupe les rangées 56-61 ; les objets de taille 2 tenus en main étaient tronqués (v18 : `diag_p.py`, `REPORT_V18_PHASE1.md`). De plus `succ` et la tranche d'évaluation n'étaient définis que sur le niveau 0, et l'exploration aléatoire n'atteignait pas le niveau 2.

| Statut | Résultats v17 |
|---|---|
| **Valides** (ne dépendent pas du perceur de cogd) | LANG-01..12 (mondes synthétiques `langbench.py`) ; tests de conformité du moteur (7/7) ; description du langage L1 ; choix du protocole ; le fait que le plafond n'était pas les données *dans le montage v17* |
| **Compromis / interprétation invalidée** pour les environnements dont les objets tenus en main sont de taille 2 | Expérience 1 (E1 : représentabilité O1 25 % ; E2 : L1 − L0 = +0,178 ; E3 ; E5 : O1 ≈ L1) ; le diagnostic post-hoc « mécanisme plus riche que prévu » (Q 0,51–0,64 pour 06-6, 08-6, 02-6) ; la conclusion « E1 échoue : identifier la primitive manquante » ; l'audit « représentable en L1 : non confirmé ». Dans l'analogue de développement, B − A = +0,224 [0,121 ; 0,326] (v18 C1). |
| **Non évaluables** | E6 (`succ ≠ 0` : jamais observé, mesuré au niveau 0 seulement) ; SEQ (tranche triviale) ; réutilisation/composition sur cogd (E4) : mesurée avec le perceur défectueux, non réinterprétée |
| **À confirmer indépendamment** | L'effet propre du langage relationnel avec perception correcte ; la découverte autonome de l'attribut ; la réutilisation ; les régimes `succ ≠ 0` ; SEQ (v18 C2) |

Les environnements de validation analysés par v17 sont désormais **diagnostiques** ; les confirmations utilisent des graines indépendantes (v18 C2).
