# RAPPORT V21 — MLC-GEN2 : confirmation indépendante de la généralisation associative — 2026-12-07
Préenregistrement : `PREREGISTRATION_V21_MLCGEN2.md`, gelé avant toute exécution.
- Code figé : `fr.rcrn.icl.MlcGen2`, classes `/tmp/mlcgen2-classes-frozen` ; contrôles 28/28.
- Budgets : `mlcgen2/budget.txt`, chacun fixé avant la phase B de son objectif.
- Journaux : `mlcgen2/P1/` (54 exécutions), `mlcgen2/dev/` et `mlcgen2/dev_local/` (phase A).
- Analyse : `mlcgen2/analyze.py` → `mlcgen2/summary.txt`.
- Aucun seuil, budget ni exécution n'a été modifié après observation.

## 0. Verdict
| Critère | REL M0 | REL M3 | NOPE M0 | NOPE M3 | ABS M0 / M3 |
|---|---|---|---|---|---|
| C1 : ≥ 7/9 généralisent, ≥ 2/3 dans chaque monde | **satisfait** (8/9 ; 3/3, 3/3, 2/3) | **satisfait** (9/9) | non (4/9 ; 0/3 en monde 1) | non (6/9 ; 1/3 en monde 2) | 0/9 et 0/9 |
| C2 : encodage − ABS ≥ 0,5 | **satisfait** (0,89 − 0) | **satisfait** (1,00 − 0) | — | — | — |
| C3 : permutation et échange à np 4, ≥ 0,95 | **satisfait** (9/9) | **satisfait** | — | — | — |
| C4 : 16 et 24 intercalaires, ≥ 0,90 | **satisfait** (8/9) | **satisfait** | — | — | — |

- **Décision préenregistrée** : C1, C3 et C4 sont satisfaits pour REL, **avec l'objectif générique M0 comme avec M3**. S1 est considéré **maîtrisé et généralisé** pour REL, sans objectifs intermédiaires conçus.
- **Réserve** : dans les conditions testées seulement, c'est-à-dire trois formats artificiels d'une même tâche, np ≤ 8 et un budget de 12 000 mises à jour.
- La réserve 1 de `PROTOCOL_V21_MLCS2_S2S5.md` (« S1 confirmé seulement avec objectifs conçus ») **ne s'applique pas**.
- **Bras principal de MLC-S2** : G (M0, REL). Décision consignée dans `mlcs2/regime.txt`.

## 1. Plan et graines
- **Graine de monde** (w1, w2, w3) : elle fixe le format de surface (F1 « clé = valeur ; », F2 « valeur = clé ; », F3 « clé valeur ; ») et le réétiquetage des jetons mots et couleurs. Le monde 0 n'a servi qu'au développement du budget.
- **Graine d'initialisation** (s101, s102, s103) : elle fixe l'initialisation des paramètres et le flux d'épisodes d'entraînement.
  - Plan **croisé** : chaque graine apparaît dans les trois mondes. Les 9 exécutions d'une cellule ne sont donc pas 9 initialisations indépendantes, mais 3 mondes × 3 graines.
  - Avec une même graine, ABS, REL et NOPE partagent l'initialisation du tronc.
- **Budget fixe sans arrêt anticipé** : M3 B = 2 000 ; M0 B = 12 000 (7/9 exécutions de développement maîtrisent, maximum 8 000, puis 1,5 × 8 000 = 12 000).

## 2. Capacité d'apprentissage, nombre de mises à jour, fiabilité
Maîtrise stable : np 3–5 ≥ 0,95 sur deux évaluations consécutives (toutes les 250 mises à jour). −1 signifie aucune maîtrise dans le budget.

| Cellule | Maîtrise | Mises à jour (médiane ; min–max) | Généralisent (toutes) | Parmi les maîtrisées (conditionnel) |
|---|---|---|---|---|
| ABS M0 | 7/9 | 5 250 ; 3 750–6 750 | 0/9 | 0/7 |
| REL M0 | **9/9** | 8 250 ; 5 250–**11 000** | **8/9** | 8/9 |
| NOPE M0 | 5/9 | 8 250 ; 6 000–10 500 | 4/9 | 4/5 |
| ABS M3 | 9/9 | 750 ; 500–750 | 0/9 | 0/9 |
| REL M3 | 9/9 | 1 000 ; 750–1 500 | 9/9 | 9/9 |
| NOPE M3 | 9/9 | 1 000 ; 750–1 500 | 6/9 | 6/9 |

- **M0 est apprenable**, mais il coûte environ 8 fois plus de mises à jour que M3 : médiane 8 250 contre 1 000 pour REL.
- Une exécution REL M0 (w1 s101) n'atteint la maîtrise qu'à 11 000 sur 12 000. Le budget est donc juste suffisant. Avec un budget plus court, la conclusion aurait pu être différente.
- Le point intermédiaire de 00 h 19, en début de phase B, montrait toutes les exécutions M0 sur un plateau de 0,35–0,45. La transition est tardive et abrupte, comme dans MLC-S1 (formation d'un circuit en deux étapes).
- **NOPE M0** n'est pas fiable : 4 exécutions sur 9 ne maîtrisent pas, et en monde 1 (F1) aucune exécution ne généralise.
- **ABS** maîtrise la distribution d'entraînement, mais ne généralise jamais au-delà de np 5. C'est une mémorisation positionnelle.

## 3. Généralisation, facteur par facteur
Moyennes sur toutes les exécutions. Pour REL, toutes les exécutions maîtrisent, donc les valeurs conditionnelles sont identiques. Tableau complet, conditionnel compris : `mlcgen2/summary.txt`.

| Facteur | REL M0 | REL M3 | NOPE M0 (toutes / maîtrisées) | ABS M0 |
|---|---|---|---|---|
| **Nombre d'associations** np 6 / 7 / 8 (inédits) | 0,99 / 0,98 / 0,96 | 1,00 / 1,00 / 0,99 | 0,82 / 0,79 / 0,73 · 0,97 / 0,95 / 0,92 | 0,40 / 0,41 / 0,35 |
| **Position absolue** inédite, décalage 8 / 16 / 32 / 64 | 1,00 partout | 1,00 | 0,91–0,92 · 0,99–1,00 | 0,30–0,34 |
| np 6 / 8 décalés de 16 | 0,99 / 0,96 | 1,00 / 1,00 | 0,82 / 0,75 · 0,97 / 0,93 | 0,27 / 0,24 |
| **Longueur du contexte**, intercalaires 8 / 16 / 24 avant la requête | 1,00 / 0,99 / 0,98 | 1,00 | 0,95 / 0,95 / 0,93 · 1,00 / 0,99 / 0,98 | 0,72 / 0,59 / 0,53 |
| **Distance clé–valeur** 1 / 2 / 4 intercalaires | **0,61 / 0,56 / 0,45** | 0,89 / 0,86 / 0,67 | 0,85 / 0,81 / 0,74 · 0,92 / 0,87 / 0,78 | 0,29 / 0,35 / 0,28 |
| **Distracteurs** 1 / 2 / 3 | 0,99 / 1,00 / 1,00 | 1,00 | 0,92 / 0,91 / 0,91 · 1,00 / 0,99 / 0,99 | 0,35–0,37 |
| Permutation à np 7 : ordre inchangé / échange suivi | 0,96 / 0,97 | 1,00 / 1,00 | 0,82 / 0,76 · 0,92 / 0,94 | 0,37 / 0,39 |

- **Nombre d'associations** : REL généralise de np 2–5 à np 8, avec les deux objectifs.
- **Position absolue** : REL et NOPE sont invariants par construction (note a priori du préenregistrement). Ce test vérifie l'implémentation, pas une compétence ; l'échec d'ABS est le contraste informatif.
- **Longueur du contexte** : robuste pour REL ; ABS se dégrade.
- **Distance clé–valeur** : c'est la limite principale de REL.
  - Résultats très variables : g2 de 0,24 à 0,96. En monde 3 (F3 « clé valeur ; », sans séparateur), s102 et s103 tombent à 0,20–0,28.
  - REL M0 apprend un circuit lié à la distance exacte clé→valeur vue à l'entraînement. M3 l'atténue en partie (0,86 contre 0,56 à g2).
  - Paradoxalement, NOPE, une fois maîtrisé, est plus robuste à cette distance (0,87 à g2). Il paie cette robustesse par une fiabilité d'apprentissage bien plus faible.
  - Conformément au préenregistrement, cet échec est attendu et informatif : la distance change la structure relative. **La liaison apprise n'est pas une liaison indépendante de la distance.**
- **Distracteurs** : sans effet pour REL.

## 4. Contribution des objectifs intermédiaires (M3 − M0)
| Encodage | Généralisation (M3 contre M0) | Maîtrise médiane (M3 contre M0) |
|---|---|---|
| ABS | 0/9 contre 0/9 | 750 contre 5 250 |
| REL | 9/9 contre 8/9 | 1 000 contre 8 250 |
| NOPE | 6/9 contre 4/9 | 1 000 contre 8 250 |

- M3 **accélère** fortement l'apprentissage (environ ×8) et le **fiabilise** (NOPE : 9/9 maîtrises contre 5/9).
- M3 améliore la robustesse à la distance clé–valeur.
- En revanche, M3 n'est **pas nécessaire** à la généralisation en nombre d'associations avec REL.
- **Contraste à budgets différents** : 2 000 contre 12 000 mises à jour, chacun fixé par la même règle. C'est donc un contraste « objectif + budget adapté », pas « objectif à budget égal ».

## 5. Contribution de l'encodage positionnel
- **ABS** : maîtrise sans généralisation (0/18). La position absolue apprise mène à une solution non transférable.
- **REL** : seul encodage fiable avec les deux objectifs (18/18 maîtrises, 17/18 généralisations).
- **NOPE** : généralisation possible (10/18) mais peu fiable, surtout avec M0. Le masque causal seul suffit parfois ; le biais relatif rend le circuit beaucoup plus atteignable.

## 6. Interruptions, relances et exécution
- **Phase A (développement)** :
  - 5 des 9 exécutions M0 ont été interrompues, par surcharge puis arrêt de processus sur le PC distant : ABS F1, REL F1, REL F2, NOPE F1, NOPE F2.
  - Elles ont été relancées **depuis zéro avec la même graine** : NOPE F1/F2 en local (`dev_local/`), ABS F1, REL F1 et REL F2 sur le PC distant (`dev_r2`, recopiés sous leur nom normal).
  - La reproduction exacte est vérifiée sur NOPE F1/F2 : premières évaluations identiques.
  - Les journaux interrompus sont conservés (`dev/*.interrompu.log`) et n'ont pas servi au calcul du budget.
- **Phase B, M3** : 14 exécutions en local et 13 sur le PC distant (`P1b`). Les journaux partiels d'une première tentative distante (`C:\gw01run\mlcgen2\P1`) sont inutilisés.
- **Phase B, M0** :
  - 7 exécutions en local : ABS w1 s101, ABS w2 s102, ABS w3 s103, REL w1 s101, REL w2 s102, REL w3 s103, NOPE w2 s101.
  - 20 exécutions sur le PC distant (`C:\gw01run\mlcgen2\P1c`, 16 en parallèle).
  - Toutes sont allées au terme (`TOTAL_SECS`) sans interruption.
  - Durées : de 2 873 à 8 884 s selon la charge, ce qui n'a pas d'effet sur le résultat, déterministe par graine.
- Le PC distant a été utilisé avec l'autorisation de l'utilisateur.

## 7. Ce que ce résultat ne montre pas
- Ce n'est pas une liaison indépendante de la distance clé–valeur (§3).
- Ce n'est pas une composition : S2–S5 ne sont pas testés ici.
- La généralisation ne s'étend pas au-delà de np 8 ni à des formats non vus. Les trois mondes sont trois habillages de la même tâche.
- Ce n'est pas une démonstration de découverte autonome des étapes. M0 contient déjà une perte prédictive sur le second élément de chaque paire : c'est un objectif générique, mais un choix de conception.
- Les 9 exécutions par cellule ne sont pas indépendantes (§1).
