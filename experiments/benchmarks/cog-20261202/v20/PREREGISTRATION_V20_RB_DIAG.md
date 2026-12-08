# V20 — Attention structurée par objet (R-B), facteurs de R1, réplication : critères fixés avant les runs

Statut : DIAGNOSTIC (budget borné, 3 graines au plus, pas de validation confirmatoire). Instruments : `fr.rcrn.icl.RelFact` (ObjNet : flat / pad / objB / objRand ; configurations F0–F7 ; O1–O3 ; plans MIX/CUM/SEQ) et `RelLadder` (R2). Rédigé avant le moindre résultat de RelFact.

## Défaut d'instrument découvert avant ce lot (conservé)
Le générateur R1 de `RelLadder` (v2) rejetait les paires de valeurs réservées : le libellé devenait biaisé (P(ok)≈0,61) et dépendait du masque (jusqu'à 0,2). Les scores R1 de Ladder v2 (std 0,75 à 50k, 0,86 à 150k ; `ladder/R1*.log`) sont donc à relire contre une majorité ≈ 0,61 et ne doivent pas être cités comme exactitude équilibrée ; R1 simple à 1,00 n'est pas concerné (mais voir les nouvelles mesures). `RelFact` construit y sans rejet (std) : P(ok)=0,50 ± 0,01 et dépendance au masque ≤ 0,05 (autotest `selftest-relfact.txt`). Les réplications R1 de Ladder (graines 2–3) ont été arrêtées pour cette raison et ne sont pas utilisées. Les runs R2 de Ladder (équilibrés par construction, 50 %) restent valides.

## Prédisposition R-B (documentée)
Le regroupement des trois propriétés en objet est fourni par la structure de la séquence (jeton OBJ après chaque triplet). Le vecteur d'objet est appris (MLP partagé sur les embeddings des 3 jetons précédents) ; les jetons de propriété restent. Aucune comparaison/mécanisme/réponse fournie. Contrôles : `pad` (jeton OBJ inerte : même longueur, mêmes positions), `objRand` (même MLP, regroupement erroné : jetons i−2, i−1 et i−6), `flat`. Paramètres : flat/pad 118 917 ; objB/objRand 151 877 (+28 %, rapporté). Coût rapporté : secondes réelles et nombre d'exemples ; longueur : +1 jeton par objet.

## Budgets
Facteurs F0–F7 : 50 000 exemples, graine 1, flat. Réplication : F1 (50k), F7 (150k), R2 (50k, Ladder) × graines 1–3, flat. R-B : F1 et F7 × {flat, pad, objB, objRand} à 50k puis F7 à 150k, graine 1 ; extension à 3 graines uniquement si un effet est vu sur la graine 1. O1–O3 : 50k, graine 1. Curriculum : F7 en MIX/CUM sur {F1,F4,F5,F7} à 150k ; R1+R2 : MIX {F7,R2}. Pas de million de séquences.

## Critères
- Référence « aveugle au masque » (meilleur seuil sur le nombre d'égalités, optimiste) rapportée par configuration. Une configuration est **maîtrisée** si exactitude ≥ 0,90 **et** (si masque variable) sonde jointe ≥ 0,80. « Dégradée » si exactitude < référence aveugle + 0,05 ou sonde < 0,50.
- Facteur responsable (A propriétés, B intercalaires, C inégalité) : la différence entre configurations ne différant que par ce facteur ≤ −0,10 sur l'exactitude ou la sonde (indicatif, une graine).
- Réplication : « signal solide » si les 3 graines atteignent le seuil de maîtrise (F7 ≥ 0,90 / sonde ≥ 0,80 ; R2 décision ≥ 0,80) ; sinon rapporter moyenne et étendue.
- R-B vs flat : gain attribuable au regroupement si objB − flat ≥ +0,05 (exactitude) et ≥ +0,15 (sonde de masque) **et** objB dépasse pad et objRand des mêmes marges ; courbes en fonction des exemples et des secondes ; affirmation générale seulement si même signe sur 3 graines.
- Contrôles privilégiés : O1 (correspondances fournies, sélection apprise), O2 (valeurs pertinentes seules, comparaison apprise), O3 (drapeaux de 15 paires fournis, décision apprise) ; ≥ 0,95 = capacité apprenable une fois l'information amont fournie.
- Curriculum : CUM vs MIX (mêmes exemples) : bénéfice si +0,05 exactitude et +0,10 sonde ; généralisation si combo/newv augmentent aussi ; sinon « mémorisation / sans effet ».
- R1+R2 : effet de R1 sur R2 : R2 décision +0,10 vs R2 seul ; effet de R2 sur R1 : +0,05 sur F7 ou +0,10 sonde vs F7 seul (exposition R1 égale). Oubli ≠ enrichissement.
- Valeurs : combinaisons inédites (F1/F7_combo), embeddings jamais entraînés (newv), distracteurs (distr0/2/5 : objets intercalés), distance (gap2/5 : jetons neutres) séparés ; le renommage cohérent des valeurs est sans effet par construction (valeurs échangeables dans le générateur).
- Latent : pilote T0/T1/T3/T4 seulement si les comparaisons élémentaires (F1) sont maîtrisées mais F7/R2 non, après les lots ci-dessus ; non lancé sinon.
- Porte de marge d'ICL-01a″ inchangée ; pas de passage au confirmatoire.
