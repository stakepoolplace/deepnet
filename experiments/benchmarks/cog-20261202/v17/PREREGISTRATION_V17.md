# Préenregistrement v17 — langage conceptuel compositionnel : expressivité, induction, réutilisation (2 décembre 2026)

Rédigé **avant** toute exécution des tests LANG-01..12 et de l'expérience 1. Fait suite à `REPORT_V16.md` (verdicts conservés). Aucun seuil de v12–v16 n'est modifié. Ni commit, ni push, ni fusion. Pas de phase 5, pas de validation finale ARC-AGI-3, jeux réservés et split de test du générateur (indices 9–11) **non consultés**.

## 0. Historique d'exploration (déclaré)
Conception et réglage du langage L1 et de l'induction sur environnements de **développement** (cogd-01-0, 02-0, 03-0, 01-1, 02-1, 04-1, 04-2, 11-2, 05-3), plus un **test de fumée sur une version initiale du moteur** (sans séparer-et-conquérir, sans registres ni invariants) de **trois environnements de validation : cogd-01-6, 04-6, 09-6**. Ces trois environnements sont **exclus** de l'évaluation. Aucune évaluation de l'expérience 1 n'a eu lieu. Les réglages du moteur gelés ci-dessous résultent de l'examen des environnements de développement : leurs erreurs de recherche (littéraux relationnels écartés d'un faisceau trop étroit) ont été corrigées ; voir `lang/` et le journal de session.
Deficit connu non corrigé, déclaré avant évaluation : **relations par correspondance de valeurs** (une cible d'indice a+1 s'apparie à l'acteur d'indice a ; `succ ≠ 0` dans le générateur, p. ex. cogd-02-0) ne sont pas représentables par `eq` : aucune primitive `Map` n'est fournie en v17. **SEQ** (ordre par magnitude cachée, nécessite négation/universel sur une seconde entité et un prédicat « marqué ») n'est pas non plus représentable en L1. Les deux sont des prédictions de non-représentabilité à vérifier avec O1.

## 1. Hypothèses scientifiques
Trois déficits à isoler : (D1) le langage ne peut pas représenter la connaissance ; (D2) il le peut mais l'induction ne la découvre pas ; (D3) les expériences disponibles ne départagent pas les hypothèses.

## 2. Instrument et budgets (gelés)
`lang/world.py`, `lang/lang.py`, `lang/langbench.py`, `lang/langtests.py`, `lang/exp1.py` (hash dans `addendum-freeze.md`). Budgets : `EVAL_BUDGET = 150000` évaluations de corps par induction (50 000 par étage, 3 étages), `BEAM = 20`, `DEPTH = 3`, `NLIT_KIND = 30`, `KBMA = 8`. Condition L1W : budget 300 000. Complexité : bits des littéraux (`LIT_BITS`). Concept réutilisé : coût `LIB_BITS + LIB_SLOT × (nombre de littéraux)`. Un événement de test est une expérience unique (répétitions à l'identique retirées par `dedup`).

## 3. Mesures
Cible prédite : réponse locale de l'entité cliquée. **Tranche principale** : événements dont l'entité cliquée est une cible conditionnelle du mécanisme (porte, coffre, pont, conteneur, lampe-précondition selon le monde) ; mesure privilégiée, jamais fournie à l'agent. Métrique primaire : **précision équilibrée sur la tranche** (positifs : ouvertures ; négatifs : échecs). Secondaires : Brier sur la tranche, précision positive, complexité (bits), évaluations, nombre d'événements pour atteindre Q ≥ 0,9. Unité statistique de l'expérience 1 : **l'environnement** (moyenne de ses réplicats), IC95 % par bootstrap sur les environnements. Les prédictions répétitives ne sont pas un indicateur : seules les expériences uniques comptent. **La décision (plan, coût censuré, résolution) n'est pas évaluée dans l'expérience 1** ; extension uniquement si justifiée (étape 8).

## 4. Tests cognitifs LANG-01..12 (5 instances, graines 1–5 ; entraînement 400 événements uniques, test 600 sur une autre graine d'événements)
Q = précision équilibrée sur la tranche. Chaque test indique un critère **de capacité** (preuve expérimentale sur instances indépendantes) ; l'exécution correcte du moteur sans ce critère n'est qu'une conformité logicielle.
- **LANG-01 relation entre propriétés** (attribut d'appariement tiré parmi shape/size/col, p = 3, emplacement visible) : Q(L1) ≥ 0,90 dans ≥ 4/5 instances ; Q(L1) − Q(L0) ≥ 0,20 en moyenne.
- **LANG-02 abstraction des identités** : la règle induite sur l'instance A est appliquée **telle quelle** à l'instance B (valeurs d'attributs tirées autrement) : Q_B(L1) ≥ 0,85 en moyenne ; Q_B(L0) ≤ 0,65 en moyenne.
- **LANG-03 condition contextuelle** (une lampe à allumer d'abord) : Q ≥ 0,85 et règle contenant un littéral de précondition `zR` dans ≥ 3/5.
- **LANG-04 conditions conjointes** (deux lampes) : Q ≥ 0,80 en moyenne et ≥ 2 littéraux `zR` dans ≥ 2/5.
- **LANG-05 état latent** (emplacement masqué) : Q ≥ 0,85 en moyenne avec un registre `regEq` dans la règle de ≥ 3/5 instances.
- **LANG-06 dépendance temporelle** (ordre inversé : cible puis acteur) : Q ≥ 0,85 en moyenne avec un littéral `Last` ou `regEq`.
- **LANG-07 réutilisation dans un environnement inédit** (bibliothèque issue de 3 instances d'appariement par forme ; nouvel environnement appariement par couleur ; N = 60) : Q(L1C) − Q(L1) ≥ 0,10 en moyenne **et** Q(L1C) − Q(L1W) ≥ 0,05 **et** la bibliothèque erronée (issue de tâches à leurre) n'apporte pas plus de 0,03 par rapport à L1.
- **LANG-08 construction à partir de concepts acquis** (bibliothèque = concept d'égalité à l'emplacement + concept de précondition appris séparément ; nouvel environnement exigeant les deux ; N = 60) : règle finale = superposition de composants réutilisés **et** Q(L1C) − Q(L1) ≥ 0,10 **et** Q(L1C) − Q(L1W) ≥ 0,05.
- **LANG-09 corrélation / causalité** : journal d'observation où un leurre est toujours cliqué juste avant la paire correcte ; puis journal avec interventions (clics aléatoires) : avec interventions, littéral du leurre absent de la règle dans ≥ 4/5 et Q ≥ 0,85 ; le résultat sur journal d'observation seul est rapporté sans seuil.
- **LANG-10 analogie superficielle** (bibliothèque : égalité de forme ; nouvel environnement : formes identiques partout, appariement par couleur) : Q ≥ 0,85 et attribut retenu = couleur dans ≥ 4/5.
- **LANG-11 révision sans destruction** : phase 1 (lampe toujours allumée), phase 2 (contextes sans lampe) ; après entraînement sur phases 1+2 : Q(contexte lampe allumée) ≥ 0,90 **et** Q(contexte lampe éteinte) ≥ 0,85 en moyenne. La relation vraie conduit, en contexte sans lampe, à un plan échoué : H7 est donc mesurable.
- **LANG-12 coût d'acquisition** : nombre d'événements uniques (20, 40, 80, 160, 320) pour atteindre Q ≥ 0,9 : médiane(L1C) / médiane(L1) ≤ 0,6 et L1C ≤ L1W.
Rapport : nombre de critères satisfaits ; chaque échec est rapporté et analysé.

## 5. Expérience 1 (environnements cogd)
**Environnements d'évaluation (validation, hors les trois exclus)** : EXCH : 02-6, 03-6, 06-6, 08-6, 12-6, 04-7 ; UNLOCK2 : 05-6, 11-6, 14-6, 15-6, 03-7, 05-7 ; SEQ (contrôle de non-représentabilité) : 01-7, 02-7, 06-7, 08-7, 12-7. **Bibliothèque (développement)** : Key 01-0, 02-0, 03-0, 04-0, 05-0, 06-0, 08-0, 11-0, 12-0, 14-0, 15-0, 01-3, 02-3, 03-3, 04-3 ; Switch 01-1, 02-1, 04-1, 05-1, 06-1, 08-1 ; Arm 04-2, 11-2, 13-2, 16-2. Entrent dans la bibliothèque les règles de précision équilibrée ≥ 0,90 sur la tranche (test sur graine indépendante), induites par L1 sans oracle. **Bibliothèque erronée (contrôle)** : règles induites sur des environnements Items/Match (07, 09 dev) et sur Seq.
**Métadonnée de mesure** (jamais fournie) : `succ` du module à la porte : `succ = 0` ⇒ « égalité-représentable ».
**Conditions** : L0 (langage actuel, moteur commun) ; L0i (+ invariants) ; L1r (+ relations, sans invariants) ; L1 ; L1C (L1 + bibliothèque dev) ; L1W (L1, budget ×2) ; L1Cx (bibliothèque erronée) ; O0 / O1 : même moteur, langage L0 / L1, entraîné sur 3× plus de données (N = 2 700, graines distinctes) — **même privilège, seule la capacité de représentation diffère** ; un oracle O n'a aucune information sur la règle.
**Tailles et graines** : N ∈ {100, 900} événements uniques ; réplicats d'entraînement : 2 pour N = 100 (graines 101, 102), 1 pour N = 900 (graine 101) ; test : 1 500 événements uniques, graine 900.
**Hypothèses (unité = environnement ; IC95 % bootstrap 10 000 rééchantillonnages)** :
- E1 *représentabilité* : parmi les environnements EXCH+UNLOCK2 avec `succ = 0`, Q(O1) ≥ 0,90 dans ≥ 70 % ; Q(O0) < 0,70 dans ≥ 70 % de ces mêmes environnements. SEQ : Q(O1) < 0,90 dans ≥ 80 % (non-représentabilité prédite). Si E1 échoue, le langage reste insuffisant (D1).
- E2 *découverte autonome* : Q(L1, N = 900) ≥ 0,85 dans ≥ 50 % des environnements EXCH+UNLOCK2 `succ = 0`, et Q(L1) − Q(L0) ≥ 0,20 en moyenne, IC > 0.
- E3 *décomposition* : Q(L0i), Q(L1r), Q(L1) rapportés ; critère : L1 > max(L0i, L1r) en moyenne (IC95 % de la différence avec chacun > 0) pour attribuer le gain à l'union relations + invariants.
- E4 *réutilisation* (N = 100) : Q(L1C) − Q(L1) ≥ 0,10, IC > 0 ; Q(L1C) − Q(L1W) ≥ 0,05, IC > 0 ; Q(L1Cx) − Q(L1) ≤ 0,03. Le gain est attribué à la réutilisation seulement si les trois sont satisfaits.
- E5 *écart à l'oracle* : Q(O1) − Q(L1, N = 900) rapporté ; D2 déclaré si O1 représentable (E1) et Q(O1) − Q(L1) > 0,10 en moyenne.
- E6 *non-nuisance* : sur les environnements `succ ≠ 0`, Brier(L1) ≤ Brier(L0) + 0,02 (pas de dégradation de calibration par un langage plus riche).
**Critères d'échec** (déclarés avant mesure) : (i) gain uniquement sur une famille ; (ii) gain obtenu par les contrôles L1W ou L1Cx aussi grand que celui de L1C ; (iii) Q(L1) ≈ Q(L0) ; (iv) dépendance à une information privilégiée ; (v) Brier qui se dégrade ; (vi) non-reproductibilité entre réplicats (écart > 0,15 entre réplicats pour > 30 % des environnements).

## 6. Critères d'arrêt et extension
- Si E1 échoue (O1 non représentable pour la majorité) : s'arrêter, identifier la primitive manquante, ne pas étendre.
- Si E1 réussit et E2 échoue : déficit D2 (induction) ou D3 (données), ne pas poursuivre sans nouvelle hypothèse sur l'exploration.
- Si E2 réussit : étape 8 envisageable (évaluation décisionnelle avec le planificateur v16 identique entre conditions), sur environnements non encore utilisés (jamais le split de test sans nouvelle préinscription).
- Aucune extension de plusieurs milliers de parties dans cette étape.

## 7. Conformité vs capacité
`lang/langtests.py` contient (a) des **tests de conformité** (exécution correcte de la sémantique : littéral Eq évalué exactement ; le registre vide ne satisfait aucun `regEq` ; le budget est respecté ; le compteur d'évaluations est exact) qui échouent si le code est faux, et (b) les critères LANG ci-dessus, qui sont des **expériences** de généralisation (instances indépendantes, contrôles). Réussir (a) ne prouve rien sur la capacité ; seuls les critères de (b) et l'expérience 1 portent sur la capacité.
