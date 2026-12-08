# MLC-S2 — Addendum A4 : X3D et X4 à 8 000 mises à jour (préenregistré, 2026-12-07, nuit)
Déclaré **avant toute exécution** des conditions ci-dessous.
- Décision de l'utilisateur : budget de 8 000 validé pour X3D, prolongation de X4 validée (directive « Fermeture fonctionnelle… », §8–§9).
- **Statut : exploratoire.** Deux mondes, une graine. Rien de confirmatoire, pas de campagne à 24 000.
- S2 complet et S3–S5 restent fermés.
- Les mesures historiques ne sont pas modifiées (A1–A3, `REPORT_V21_MLCS2_IDENT.md`).

## 1. Conditions (D9 : identification + application, sans récupération ; REL ; objectif M0 ; lot 32 ; lr 1e-3)
Toutes les conditions ont le même budget de **8 000 mises à jour**. Aucun arrêt anticipé (mode `devfull`) : on peut ainsi observer la conservation après le retrait de l'aide.

| Cond. | Contenu | Information |
|---|---|---|
| M0 (= X0) | objectif générique seul | — |
| X3 | tête auxiliaire supervisant l'identité de la transformation à la position de la fonction, poids constant 0,5 | annotation **privilégiée** |
| X3D | X3 avec un poids décroissant selon le calendrier du §2, puis **nul** | annotation privilégiée retirée |
| X4 | prédire la sortie de chaque démonstration non première à partir des précédentes, poids constant 2,0 | **non privilégiée** (jetons de l'épisode), mais conçue pour cette structure |

Différences déclarées, non appariées :
- X3 et X4 n'ont pas la même force de signal (poids 0,5 contre 2,0, cibles différentes). Elles ne sont pas comparées entre elles comme un contraste.
- X3D reçoit moins d'aide cumulée que X3.

## 2. Calendrier de X3D, fixé sur les données de développement (monde 0, graine 1, pilote X3 de l'addendum A2)
Exactitude standard non appariée de X3 en développement :

| maj. | 2 000 | 2 500 | 3 000 | 3 500 | 4 000 |
|---|---|---|---|---|---|
| X3 | 0,270 | 0,461 | 0,574 | 0,722 | 0,809 |

Le circuit commence à se former entre 2 000 et 2 500 et dépasse 0,80 à 4 000. Règle appliquée :
- aide **pleine** jusqu'à la première évaluation de développement ≥ 0,80, soit 4 000 = 50 % du budget ;
- décroissance linéaire sur 1 000 mises à jour ;
- **aide nulle de 5 000 à 8 000**, soit 3 000 mises à jour (37,5 % du budget) pour vérifier la conservation.

Code : `-Dmlcs2.x3d.full=0.5 -Dmlcs2.x3d.zero=0.625`. Facteur = 1 si f < 0,5, puis (0,625 − f)/0,125, puis 0. Le contrôle correspondant est dans `selftest-mlcs2-A4.txt` (40/40). Les valeurs par défaut restent celles de A3.

Ce calendrier n'est **pas** ajusté sur les mondes d'évaluation.

## 3. Plan
- Mondes **1 et 2** (le monde 0 a servi au développement) × graine 1 × 4 conditions = **8 exécutions**.
- Évaluation toutes les 250 mises à jour (200 épisodes D9) ; diagnostics de sondes toutes les 1 000 mises à jour.
- Calcul : PC de Gabin, ≤ 4 processus, priorité BelowNormal.
- Classes : `C:\gw01run\tmp\icl-rel77r`, compilées depuis les sources figées (`pilotA4/freeze.txt`).

## 4. Mesures
On rapporte toujours sur **tous les épisodes** et séparément sur les **épisodes non appariés**, c'est-à-dire sans raccourci de copie : la couleur interrogée n'est pas une entrée démontrée.

**Principale** : exactitude standard non appariée (2 démonstrations, sans aide ni jeton oracle), en **moyenne des évaluations 7 500, 7 750 et 8 000** : Ā_fin.

Décomposition demandée (§9) :

| Aspect | Mesure | Limite |
|---|---|---|
| identification de la transformation | sonde linéaire transformation@fonction (12 classes, hasard 0,083) | les sondes de `MlcS2Diag` portent sur des épisodes S2 ordinaires, pas D9 |
| représentation des conséquences | sonde `effets@fonction` : f(c₀) lisible pour 6 arguments c₀ fixes, moyenne (hasard 0,167) | — |
| récupération des démonstrations | exactitude sur épisodes appariés ; sonde couleur_recuperee | — |
| application à un argument inédit | exactitude non appariée | — |
| composition avec d'autres transformations | **non évaluable** | S3 fermée ; aucune mesure de composition ne sera revendiquée |

Le plafond symbolique (1,0) et les références de copie (appariée 0,487 ; hasard 0,167) restent ceux de `NOTE_IDENTIFIABILITE_S2.md`.

## 5. Critères, fixés avant observation et identiques pour les deux mondes
| Critère | Définition | Soutenu si |
|---|---|---|
| **I-X4** : identification apprise depuis les conséquences observables | Ā_fin(X4) ≥ 0,90 | dans les deux mondes |
| **I-X3** : identification apprise avec aide privilégiée constante | Ā_fin(X3) ≥ 0,90 | dans les deux mondes |
| **C-X3D** : conservation après retrait | Ā_fin(X3D) ≥ Ā_pré(X3D) − 0,05, où Ā_pré = moyenne des évaluations 3 500, 3 750 et 4 000 (aide pleine) | dans les deux mondes **et** Ā_pré ≥ 0,50 (sinon : « non évaluable, circuit non formé avant retrait ») |
| **A-X3D** : maîtrise autonome après retrait | Ā_fin(X3D) ≥ 0,90 | dans les deux mondes |
| **Gain sur M0** | Ā_fin(X) − Ā_fin(M0) ≥ +0,20 | dans les deux mondes, pour chaque X |

Règles d'interprétation :
- Satisfaire I-X3 ou A-X3D ne démontre pas un apprentissage autonome : l'annotation est privilégiée.
- Seul I-X4 relève de l'hypothèse développementale. Il reste un objectif conçu pour cette structure.
- Un monde sur deux est rapporté comme « partiel ».
- Pas de prolongation, de condition ou de seuil nouveaux après observation sans addendum déclaré.
- S3–S5 restent fermées même si I-X4 est satisfait. Leur réouverture exigerait la porte de la note d'identifiabilité (≥ 0,95 non apparié avant gel) et une décision de l'utilisateur.

## 6. Fichiers
- Journaux : `mlcs2/pilotA4/A4_<cond>_w<monde>.log`.
- Analyse : `mlcs2/pilotA4/analyse.py`.
- Rapport : `REPORT_V21_MLCS2_A4.md`.
