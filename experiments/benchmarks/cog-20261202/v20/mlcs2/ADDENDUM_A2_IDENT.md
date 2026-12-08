# MLC-S2 — Addendum A2 : objectifs ciblant l'identification de la transformation (conditions X0–X6) — 2026-12-07 (soir)
Déclaré **avant** toute exécution des conditions X. L'utilisateur **ne valide pas** la prolongation à 24 000 et choisit de préparer un objectif intermédiaire ciblant l'identification. Il fait suite à `REPORT_V21_MLCS2_DEV.md` et à `mlcs2/NOTE_IDENTIFIABILITE_S2.md`.
- Les conditions sont nommées **X0–X6** pour ne pas être confondues avec les étapes S3–S5 de la progression MLC, qui restent **fermées**.
- Toutes les exécutions de cet addendum sont des **pilotes diagnostiques** : monde 0, graine 1, jamais les mondes et graines de confirmation.

## Conditions (code `MlcS2`, option `xmode`, contrôles `mlcs2/selftest-mlcs2-A2.txt` 37/37 à la déclaration ; 38/38 avec le contrôle X3D de l’addendum A3)
| Condition | Contenu | Information |
|---|---|---|
| X0 | objectif générique actuel (M0), inchangé : paramètres, rendu et diagnostic initial identiques au bit près (contrôle 25 ; DIAG upd=0 reproduit) | — |
| X1 | **transformation exacte fournie** : jeton TR_m après chaque fonction de la requête (vocabulaire +12) | oracle, **privilégiée** |
| X2 | **argument exact fourni** : requête en couleur (pour S2, équivalent à D10). Sur D9, l'argument est déjà explicite : **X2 ≡ X0** (le pilote D9-X0 du développement en tient lieu) | oracle, **privilégiée** |
| X3 | **supervision de l'identification** : tête `auxM` (12 classes) prédisant la transformation de chaque fonction de la requête à sa position, poids 0,5. Jamais utilisée à l'inférence | annotation **privilégiée**, déclarée |
| X4 | **conséquences observables** : prédire la sortie de chaque démonstration non première de sa fonction à partir de ce qui précède, donc des démonstrations antérieures (formats F1/F3 ; poids 2,0, en plus du terme M0 de 0,5) | **non privilégiée** : uniquement des jetons de l'épisode |
| X5 | démonstrations supplémentaires : 3 par fonction (entrées distinctes), à mises à jour égales. Évaluation aussi sur la tâche standard (2 démonstrations) | non privilégiée ; change la distribution |
| X6 | curriculum cumulatif identification → application (régime CUMX) : D9 seul (0–30 %), puis + D11 (30–60 %), puis + S1/S2, les étapes antérieures restant présentes | organisation temporelle |

## Mesures (précision, aucun seuil abaissé)
- Chaque évaluation rapporte l'exactitude **toutes / appariées / non appariées**. Appariée : la couleur interrogée est celle d'une entrée démontrée de la fonction, cas du raccourci de copie, couverture 0,385.
- Pour X1–X5, chaque évaluation rapporte aussi l'exactitude **standard** (2 démonstrations, sans aide ni jeton oracle).
- Seule l'exactitude **non appariée** mesure l'identification suivie de l'application.

## Pilotes (bornés)
- **Sur D9** (identification + application, sans récupération) : X1, X3, X4, plus X5. REL, M0, plafond **4 000** mises à jour, 1 graine, monde 0, diagnostic toutes les 1 000.
- Référence X0 = `mlcs2/dev/devS2_REL_M0_D9.log` (au mieux 0,265).
- **Critère d'apprentissage** (pilote, descriptif) : « l'identification est apprenable avec l'objectif ciblé » si, sur D9 standard, l'exactitude non appariée atteint ≥ 0,90 dans le plafond de 4 000. Pour X1, le même critère s'applique à D9 **avec** le jeton oracle : il mesure seulement l'application.
- **Calcul** :
  - PC distant (autorisé par l'utilisateur) : au plus 3 processus, priorité BelowNormal, répertoire `C:\gw01run\mlcs2x` ;
  - local : au plus 2 processus, sans changement de priorité.
- **Pas de campagne à 24 000. Pas de X6 ni de S2 complet** avant lecture des pilotes D9.
- Si un objectif ciblé permet l'apprentissage, une variante à aide réduite ou remplacée par un objectif générique est préparée, **sans être lancée**.
