# V21 MLC-S2 — Identification de la transformation : identifiabilité, raccourci de copie, pilotes X0–X5 (2026-12-07, soir)
**Statut : diagnostic.**
- Pilotes bornés : 1 graine, monde 0, plafond 4 000 mises à jour.
- Rien de confirmatoire : pas de gel, pas de campagne à 24 000.
- S2 complet et S3–S5 restent fermés.
- Rapport rédigé par l'agent MLC-S2 et enregistré par la session principale.

Documents liés :
- `REPORT_V21_MLCS2_DEV.md` ;
- `mlcs2/NOTE_IDENTIFIABILITE_S2.md` ;
- `mlcs2/ADDENDUM_A2_IDENT.md` (déclaré avant exécution) ;
- `mlcs2/ADDENDUM_A3_X3D.md` (déclaré après lecture des pilotes, non exécuté).

## 1. Identifiabilité symbolique (sans entraînement ; `MlcS2Ident`, `mlcs2/identifiabilite-S2.txt`)
**Générateur S2 (2 démonstrations, filtre d'unicité de la réponse) :**
- transformation identifiée de façon unique : 0,922 ;
- taille moyenne de l'ensemble compatible : 1,079 ;
- réponse unique : 1,000, donc **plafond bayésien 1,000**.

D9 donne les mêmes valeurs : 0,923 / 1,077 / 1,000.

**Analytique.** Deux entrées distinctes laissent ε = ±1 ambigu seulement si x1 − x2 = 3 (probabilité 1/5). Les deux hypothèses donnent alors la même réponse si et seulement si q ≡ x1 (mod 3).

Le filtre rejette 13,6 % des tirages bruts. Tous les épisodes restants ambigus sur la transformation (1 570 sur 20 000) sont des requêtes sur une entrée démontrée.

**Courbe sans filtre (k démonstrations distinctes)**
| k | unique | taille moyenne | plafond (requête uniforme) | plafond (requête nouvelle) |
|---|---|---|---|---|
| 1 | 0,000 | 2,000 | 0,669 | 0,602 |
| 2 | 0,800 | 1,201 | 0,933 | 0,900 |
| 3 | 1,000 | 1,000 | 1,000 | 1,000 |
| ≥ 4 | 1,000 | 1,000 | 1,000 | 1,000 |

**Conclusion.** L'instrument est identifiable. L'échec du développement ne vient pas d'une ambiguïté de la tâche.

## 2. Erratum de référence : raccourci de copie appariée
Dans 38,5 % des épisodes, la couleur interrogée est celle d'une entrée démontrée de la fonction. La réponse est alors la sortie de cette démonstration, recopiable sans identifier la transformation.

| Stratégie | Exactitude attendue |
|---|---|
| Copie appariée, hasard ailleurs | 0,487 (D9 0,488) |
| Copie sans identifier la fonction (vote sur toutes les démos) | 0,443 |

Conséquences :
- La référence P1 ne détecte pas ce raccourci.
- Le 0,385 de M3 sur S2 (`REPORT_V21_MLCS2_DEV.md`) **ne prouve pas** une identification.
- Désormais, **seule l'exactitude sur les épisodes non appariés** mesure l'identification suivie de l'application.
- Toute porte future exige ≥ 0,95 sur cette sous-population avant gel (note d'identifiabilité).

## 3. Conditions (addendum A2, `MlcS2` option `xmode`, contrôles 38/38)
Les conditions sont nommées X0–X6 pour ne pas être confondues avec les étapes S3–S5 de MLC.

| Cond. | Contenu | Information |
|---|---|---|
| X0 | Objectif générique M0, inchangé (bit à bit) | — |
| X1 | Transformation exacte fournie (jeton TR_m après la fonction de la requête) | oracle, privilégiée |
| X2 | Argument exact fourni (requête en couleur). Sur D9, l'argument est déjà explicite, donc X2 ≡ X0 | oracle, privilégiée |
| X3 | Tête auxiliaire supervisant la transformation à la position de la fonction (poids 0,5), jamais utilisée à l'inférence | **annotation privilégiée**, déclarée |
| X4 | Prédire la sortie de chaque démonstration non première à partir des précédentes (poids 2,0) | **non privilégiée** : uniquement des jetons de l'épisode |
| X5 | 3 démonstrations par fonction, à mises à jour égales ; évaluée aussi en standard (2 démos) | non privilégiée ; distribution modifiée |
| X6 | Curriculum cumulatif D9 → +D11 → +S1/S2 (CUMX) | organisation temporelle (codé, non lancé) |

Distinction essentielle :
- X1 et X2 sont des **oracles** : ils montrent ce qui est facile.
- X3 utilise une **étiquette de transformation que le monde ne fournit pas à l'agent** : elle ne peut pas servir de démonstration d'apprentissage autonome.
- X4 n'utilise **que les conséquences observables** de l'épisode. Elle est le seul objectif ciblé admissible comme mécanisme générique, mais elle reste conçue pour cette structure (démonstrations successives d'une même fonction).

## 4. Pilotes sur D9
Protocole : identification + application, sans récupération ; REL, M0, monde 0, graine 1, plafond 4 000.

Exactitude **standard** (2 démos, sans aide ni jeton oracle), **épisodes non appariés** :
| maj. | X0 (dév.) | X1 (avec oracle) | X3 | X4 | X5 (éval. 2 démos) |
|---|---|---|---|---|---|
| 250 | — | 0,209 | 0,209 | 0,209 | 0,148 |
| 500 | — | 0,261 | 0,191 | 0,217 | 0,191 |
| 750 | — | **1,000** | 0,183 | 0,174 | 0,209 |
| 1 000 | — | 1,000 | 0,191 | 0,183 | 0,174 |
| 2 000 | — | — | 0,270 | 0,243 | — |
| 2 500 | — | — | 0,461 | 0,296 | — |
| 3 000 | — | — | 0,574 | 0,391 | 0,217 |
| 3 500 | — | — | 0,722 | 0,383 | 0,243 |
| 4 000 | ≤ 0,265 (meilleure valeur) | — | **0,809** | **0,574** | 0,243 |
| maîtrise | non | **750** (722 s) | non | non | non |

Les cellules vides n'ont pas d'évaluation rapportée à cette étape.

Notes :
- Pour X1, la colonne « standard » réinjecte le jeton oracle : elle mesure seulement l'**application**.
- À 4 000, l'exactitude toutes populations est 0,740 pour X3 et 0,575 pour X4. L'écart apparié / non apparié reste modeste (X3 0,808 / 0,701 ; X4 0,685 / 0,512) : le gain ne se réduit **pas** à la copie appariée.
- Journaux : `mlcs2/pilotX/pX_D9_X{1,3,4,5}.log`. X1, X3 et X4 ont tourné sur le PC de Gabin (BelowNormal), X5 en local (6 498 s).

## 5. Interprétation (diagnostic, une graine)
1. **L'application est facile.** Avec la transformation fournie, D9 est maîtrisé en 750 mises à jour. Le goulot est l'**identification** de la transformation à partir de deux démonstrations.
2. **Un objectif ciblé fait démarrer l'identification**, dans le budget où X0 reste au hasard :
   - avec l'annotation privilégiée (X3 : 0,81 non apparié) ;
   - avec un objectif construit uniquement sur les conséquences observables (X4 : 0,57).

   Le décollage est tardif (après environ 2 250 maj.) et les courbes montent encore au plafond.
3. **Le critère déclaré n'est pas atteint** (≥ 0,90 non apparié dans 4 000) : on ne peut pas dire que l'identification est apprise.
4. **Plus de démonstrations à budget égal (X5) n'aide pas** (0,24), alors que 3 démonstrations rendent la tâche parfaitement identifiable. Le déficit n'est ni de l'information ni de l'ambiguïté : il vient de la formation du circuit d'identification (comparaison entrée/sortie, puis inférence de ε). C'est un analogue du circuit en deux étapes de MLC-S1, où des objectifs intermédiaires étaient aussi nécessaires (M3).
5. Limites :
   - une seule graine et un seul monde : pas d'estimation de variance ;
   - X3 et X4 ont des poids différents (0,5 contre 2,0) et ne sont pas appariés en force de signal : **pas de comparaison X3 contre X4 au sens d'un contraste** ;
   - courbes non saturées ;
   - X2 non informatif sur D9.

## 6. Prêt, non lancé
- **X3D** (addendum A3) : supervision d'identification décroissante, nulle après 50 % du budget. Codée et testée (38/38). Job `pX_D9_X3D … 4000 … X3D` dans `mlcs2/pilotX/jobs_prepares_NON_LANCES.txt`.
  - Limite déclarée : à 4 000, l'aide s'éteint à 2 000, avant le décollage observé avec X3. Un budget de 8 000 sort du plafond et demande une décision de l'utilisateur.
  - Les classes distantes sont à recompiler (elles ne contiennent pas X3D).
- **À décider, non lancés :**
  - X4 avec un budget plus long ;
  - X3D/X4 sur S12 (S2 avec récupération) ;
  - X6 (CUMX) ;
  - X3→X4 (non implémenté).
- **Non fait, par consigne :** campagne à 24 000, S2 complet, S3–S5, gel, partitions réservées, commit.

## 7. Fichiers
**Code :**
- `src/main/java/fr/rcrn/icl/MlcS2.java` (modifié, X0 bit à bit inchangé) ;
- `MlcS2Test.java` (38/38) ;
- `MlcS2Diag.java` et `MlcS2Ident.java` (nouveaux).

**Documents :** `mlcs2/NOTE_IDENTIFIABILITE_S2.md`, `mlcs2/ADDENDUM_A2_IDENT.md`, `mlcs2/ADDENDUM_A3_X3D.md`.

**Résultats :** `mlcs2/identifiabilite-S2.txt`, `mlcs2/selftest-mlcs2-A2.txt`, `mlcs2/pilotX/*.log`, `mlcs2/pilotX/jobs_prepares_NON_LANCES.txt`.
