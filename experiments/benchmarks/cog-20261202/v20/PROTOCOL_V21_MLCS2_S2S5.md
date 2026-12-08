# PROTOCOLE V21 — MLC-S2 : nouvelle évaluation des étapes S2–S5 après confirmation de S1 — 2026-12-07
**Préparation seulement : non gelé, non lancé.** Rédigé en application de la décision préenregistrée de MLC-GEN2 : C1, C3 et C4 satisfaits pour REL avec l'objectif M3, voir `REPORT_V21_MLCGEN2.md`.

Ce protocole est **nouveau**. Il ne modifie ni `PREREGISTRATION_V21_MLCS.md` ni ses verdicts (S1 non évaluable, S2–S5 non interprétés), ni les critères des préenregistrements MLC-S1 suivants. Aucun seuil antérieur n'est abaissé.

## 1. Point de départ et ce qui reste à démontrer
- **Établi** (MLC-GEN2) : avec un encodage de position relatif appris (REL), la recherche d'une association parmi 3–5, nouvelle à chaque épisode, se maîtrise. Elle généralise à 6–8 paires, à des positions de départ inédites, à des contextes plus longs et aux distracteurs. Elle suit la permutation des paires.
- **Réserve 1.** Cette confirmation porte sur l'objectif M3. Ses objectifs intermédiaires sont choisis par le concepteur. Si M0 (objectif générique) ne satisfait pas C1, S1 n'est confirmé qu'avec des objectifs intermédiaires conçus. MLC-S2 doit alors garder M3 comme **référence diagnostique**, séparée du bras principal générique (§4).
- **Réserve 2.** MLC-GEN2 n'utilise pas les fonctions. L'interface S1 → S2 (appliquer à la valeur retrouvée une transformation inférée en contexte) n'a jamais été mesurée.

## 2. Propriétés requises pour la composition et critère qui en découle
Le critère de MLC-S (exactitude complète par étape) reste une **condition nécessaire**, avec les mêmes seuils : ≥ 0,95 pour S2–S3 et ≥ 0,90 pour S4, S5 et S5x. Il n'est pas suffisant, car une exactitude élevée peut venir d'un raccourci. Par exemple, en S3, la copie de la couleur du mot interrogé atteint déjà 0,45.

On ajoute donc des propriétés, chacune justifiée par ce qu'exige une composition :

| Propriété | Justification | Mesure | Seuil |
|---|---|---|---|
| **P1 — liaison fonction ← démonstrations** (S2) | Appliquer une fonction suppose de l'inférer des démonstrations de l'épisode, pas de l'identité du mot-fonction, qui est réaffectée à chaque épisode. | Paires contrefactuelles : même requête, démonstrations remplacées par celles d'une autre transformation. La réponse doit suivre la nouvelle transformation. | cohérence ≥ 0,90 **et** exactitude S2 ≥ 0,95 |
| **P2 — ordre de composition** (S3) | Les transformations ne commutent pas (T et R) : composer, c'est respecter l'ordre externe/interne. | Paires contrefactuelles où l'échange de l'ordre change la réponse. | cohérence ≥ 0,90 **et** S3 − copie (0,45) ≥ 0,45 |
| **P3 — systématicité** (S4) | Une composition systématique s'applique à une combinaison de types jamais vue (RT). | S4 retenu, jamais entraîné. | ≥ 0,90 (seuil de MLC-S inchangé) |
| **P4 — récursion et profondeur** (S5, S5x) | La composition doit s'itérer au-delà de la profondeur vue. | S5 en réponse complète à deux jetons ; S5x à profondeur 4. | ≥ 0,90 / ≥ 0,90 |
| **P5 — indépendance de la position** (S2–S5) | S1 n'est utile que s'il reste indépendant de la position quand des fonctions sont présentes. | Grille MLC-GEN2 réduite : décalage de départ 16/32, 8 intercalaires et 1 distracteur par paire, sur S2 et S3. | ≥ 0,90 de l'exactitude sans décalage |

Une étape n'est déclarée **démontrée** que si son seuil d'exactitude et ses propriétés sont satisfaits.

## 3. Instrument
Le générateur part de `MlcS` (Z6, affine ±x + b). **Règles et associations varient entre épisodes** :
- couleur de chaque primitive, transformation de chaque mot-fonction ;
- **format de présentation** tiré par épisode parmi F1, F2 et F3 de MLC-GEN2 (clé = valeur ; valeur = clé ; clé valeur), pour que la syntaxe elle-même ne soit pas fixe.

Les ensembles retenus sont exclus de l'entraînement par construction :
- type RT (S4) ;
- profondeur 4 (S5x) ;
- un format de démonstration de fonction (inversé), réservé à l'évaluation ;
- les mondes de confirmation (étiquetage des jetons), qui diffèrent du monde de développement.

## 4. Bras
L'encodage est **REL** partout ; NOPE sert de contrôle secondaire. Données, lots et mises à jour sont identiques d'un bras à l'autre.
- **G (principal)** : objectif générique M0, c'est-à-dire la réponse plus l'observation des éléments de paires. Tirage conjoint des étapes {1, 2, 3, 5}.
- **G-CUM** : G avec un curriculum cumulatif S1 → S2 → S3 → S5, où les expositions anciennes restent présentes. ACQ-EXT3 a montré que le séquentiel strict oublie.
- **R-M3 (référence diagnostique)** : objectifs intermédiaires M3 de MLC-GEN2. Il ne sert jamais à conclure sur G.
- **R-AUX (référence privilégiée)** : supervision du résultat intermédiaire de la fonction interne, comme dans MLC-S. C'est de l'information privilégiée, rapportée à part.
- **ABS** : contrôle négatif de position, sur G seulement.

## 5. Plan
- **Phase A (développement)** : monde 0, graine 1, un format par exécution.
  - Budget **par bras** suivant la règle de MLC-GEN2 : 1,5 × maîtrise maximale, arrondi au 500 supérieur, borné à [2 000, 24 000].
  - La maîtrise de S1 dans ce format (≥ 0,95) est vérifiée d'abord. Si elle n'est pas atteinte, la porte G0 n'est pas franchie et le protocole devient **non évaluable**.
- **Phase B (confirmation)** : 3 mondes × 3 graines par bras, au budget fixé.
  - **Toutes** les exécutions sont rapportées. Les résultats conditionnels (parmi les exécutions qui maîtrisent S1) sont séparés et ne fondent pas la conclusion principale.
- **Décisions** :
  - une étape est démontrée pour G si au moins 7 exécutions sur 9 satisfont seuil et propriétés, avec au moins 2/3 par monde ;
  - comparaisons G-CUM − G et G − ABS : écart ≥ 0,10 de la proportion d'exécutions démontrées, et 6/9 au moins dans le même sens.

## 6. Arrêts
- Porte G0 non franchie : rapport « non évaluable », aucune interprétation de S2 et au-delà.
- Si S2 n'est pas démontré, S3–S5 sont rapportés de façon descriptive seulement.
- Pas de nouveau régime ni de modification des seuils après observation ; les addenda éventuels sont déclarés.

## 7. Code à écrire (après validation)
- `MlcS2`, réutilisant `MlcS.tryGen`, le module d'attention relative de `MlcGen2` (`ContextualAttention` useRel) et la grille de facteurs.
- Paires contrefactuelles P1/P2 vérifiées par un solveur énumératif.
- Contrôles techniques : unicité des réponses, absence de fuite des ensembles retenus, références de copie, cohérence des paires contrefactuelles avec le solveur.
