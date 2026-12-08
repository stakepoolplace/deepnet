# V20 — Attention structurée par objet (R-B), facteurs de R1, réplication, curriculum, pilote latent

Statut : DIAGNOSTIC, budget borné (≤ 3 graines, 50k–250k exemples, d=64 / 3 couches). Critères : `PREREGISTRATION_V20_RB_DIAG.md` (sha256 `freeze-rb-diag.txt`, rédigé avant les résultats ; `run_fact.sh` a ensuite changé de classpath seulement : /tmp/icl-rel8→9). Code : `RelFact.java` (ObjNet flat/pad/objB/objRand, F0–F7, O1–O3, MIX/CUM/SEQ, sonde de masque, références aveugles), `RelLat.java` (pilote latent). Sorties : `fact/`, `lat/`, `ladder/`. Rien de confirmatoire ; ni E, ICL-01b, ICL-02, LAT-01 principal ; réf. réservées, cogd et split de test non touchés ; ni commit ni push.

## 0. Correction d'instrument (à lire d'abord)
Le générateur R1 de Ladder v2 rejetait les paires de valeurs réservées : P(ok)≈0,61 et dépendance au masque. **Les scores R1 de Ladder v2 (0,75 à 50k ; 0,86 à 150k) ne sont pas des exactitudes équilibrées** : l'hypothèse « l'échec de R1 complet est surtout une question d'efficacité d'échantillonnage » du rapport précédent **n'est pas soutenue** ; avec le générateur corrigé (RelFact, P(ok)=0,50±0,01, dépendance au masque ≤ 0,05, références aveugles au masque 0,75–0,85 rapportées), F7 (= R1 complet) reste **au hasard à 150 000 exemples sur 3 graines** (0,497/0,510/0,510 ; sonde de masque 0,20/0,02/0,00).

## 1. Réplication (3 graines, flat)
| Tâche | Graine 1 | Graine 2 | Graine 3 | Verdict (seuils préenregistrés) |
|---|---|---|---|---|
| F1 (R1 simple) exactitude / sonde de masque | 1,00 / 0,90 | 1,00 / 0,89 | 1,00 / 0,93 | **maîtrisé, répliqué** (sonde ≥ 0,80) ; combinaisons inédites 0,94–0,96, valeurs jamais entraînées 0,85–0,94 |
| F4 (masques 1–3 propriétés, égalité seule) | 0,93 / 0,66 | 0,97 / 0,80 | 1,00 / 0,92 | exactitude ≥ 0,90 partout ; sonde 0,66–0,92 : **maîtrise partielle**, variable |
| F3 (F1 + inégalité) | 0,58 / 0,29 | 0,75 / 0,31 | 0,72 / 0,32 | **dégradé sur 3 graines** (≈ référence aveugle 0,755 ; sonde ≈ 0,3) |
| F7 (R1 complet, 150k) | 0,50 / 0,20 | 0,51 / 0,02 | 0,51 / 0,00 | **non maîtrisé, 3 graines** |
| R2 (P fourni, 50k) décision (paire) | 0,45 (0,68) | 0,43 (0,63) | 0,42 (0,68) | **non maîtrisé** (seuil 0,80), signal stable |
Coût : F1 ≈ 7 min, R2 ≈ 21 min, F7 150k ≈ 30 min (CPU, 8 cœurs partagés).

## 2. Facteurs de R1 (graine 1, 50k ; sonde recalculée à la longueur propre à la configuration)
F0 (propriété fixe) 1,00 ; F1 1,00/0,90 ; F2 (+2 intercalaires) 1,00/0,93 ; **F3 (+inégalité) 0,58/0,29** ; F4 (1–3 propriétés) 0,93/0,66 ; F5 (F4+intercalaires) 0,93/0,58 ; **F6 (F4+inégalité) 0,73/0,00** ; F7 0,51/0.
- A (nombre de propriétés) : coût modéré (−0,07 acc, −0,2 sonde).
- B (objets intercalés) : **pas de coût d'exactitude** à longueur d'entraînement ; **mais** aucune généralisation à une autre distance/disposition : les modèles entraînés à 0 intercalaire tombent à ≈ 0,52 à 5 intercalaires, ceux entraînés à 2 à ≈ 0,51 à 0 ou 5 (distr0/distr5/gap2/gap5) → ils utilisent des positions absolues, pas une récupération par contenu.
- C (égalité/inégalité) : **facteur dominant** (F3, F6, F7 ≤ référence aveugle). L'inégalité exige de composer la détection d'égalité avec une polarité portée par un jeton distant.
- D (sélection par le masque) : apprise en forme simple (F1 sonde 0,90), partielle en multi-propriétés.
- E (distance) : voir B (confondue avec distracteurs ; les jetons neutres `gap` donnent le même effondrement).

## 3. Contrôles privilégiés (graine 1, 50k, F7 sauf O3)
O1 (correspondances exactes fournies, sélection par masque + polarité à apprendre) **1,00** → la sélection et la polarité sont apprenables dès que les comparaisons sont fournies. O2 (seules les valeurs pertinentes montrées, comparaison à apprendre) **0,51** → la comparaison *composée avec la polarité et plusieurs propriétés* n'est pas apprise même sans sélection. O3 (R2 + 15 drapeaux exacts de succès par paire, décision à apprendre) : décision **0,23**, paire 0,63 → la production de l'action (retrouver, par contenu, l'indice de la paire dont les objets sont cités, puis lire son drapeau) est elle-même un second goulot. Localisation : **comparaison polaire/compositionnelle (représentation de la relation) d'abord, puis adressage par contenu de l'action** ; pas la sélection par masque en soi.

## 4. R-A / pad / R-B / R-B-rand (graine 1, 50k ; params 118 917 / 118 917 / 151 877 / 151 877 ; +1 jeton par objet ; secondes 6–9 min)
| Config | flat | pad | objB | objRand |
|---|---|---|---|---|
| F1 | 1,00 / 0,90 | 0,81 / 0,66 | 1,00 / 0,90 | 0,79 / 0,64 |
| F3 | 0,58 / 0,29 | 0,70 / 0,52 | 0,51 / 0,00 | 0,68 / 0,33 |
| F4 | 0,93 / 0,66 | 0,97 / 0,79 | 0,92 / 0,56 | 1,00 / 0,89 |
| F7 | 0,51 / 0 | 0,51 / 0 | 0,51 / 0 | 0,51 / 0 |
**Aucun gain attribuable au regroupement** (critère : +0,05 acc et +0,15 sonde, et supérieur à pad et objRand) : objB = flat sur F1, plus faible sur F3/F4 ; le contrôle erroné fait aussi bien ou mieux (F4). Les écarts entre variantes (± 0,2) sont de l'ordre de la variance entre graines observée pour le flat (F3 : 0,58–0,75) et d'un seul run. R-B n'a donc pas été étendu à 3 graines (règle préenregistrée). Limite : une seule graine ; les configurations F1/F3/F4 à 50k ; F7 non apprenable donc non discriminant ; pas d'évaluation de R-B sur la généralisation de distance.

## 5. Curriculum interne (F1→F4→F3→F6→F7, 250k, graine 1)
MIX (mélangé) : F1 1,00, F4 0,87, **F3 0,90**, F6 0,84, F7 0,64 ; sonde 0,94 ; combinaisons inédites F1 0,95, valeurs jamais entraînées 0,90. CUM (cumulatif, 30 % de maintien) : F1 0,83, F4 0,83, F3 0,86, F6 0,83, F7 0,69 ; sonde 0,56 ; combos 0,77. → **le curriculum cumulatif n'apporte pas de bénéfice sur le mélange** (mêmes exemples, une graine) ; en revanche **l'entraînement mélangé améliore F3 (0,90 contre 0,58–0,75 isolés à exposition F3 égale)** : cross-fertilisation entre tâches d'égalité (indicatif, une graine). F7 reste faible (0,64–0,69, sonde 0,4–0,5). Distance : aucun gain.
## 6. R1+R2 (F4 + R2, 100k, graine 1)
F4 0,93 / sonde 0,84 (vs 0,93 / 0,66–0,92 seul) ; R2 décision 0,30 (vs 0,42–0,45 seul). **R1 n'aide pas R2 ; R2 n'enrichit pas R1 de façon détectable** ; pas d'oubli ici (mélange). Capacités élémentaires non exploitées pour la décision.
## 7. Pilote latent minimal (F3, 50k, graine 1 ; pas LAT-01)
T0 (direct) 0,67 ; T3 COCONUT n=2 0,63, n=4 0,50 (sans curriculum multi-étapes) ; T4 pauses n=2/4 0,46 (au-dessous du hasard, effondrement). Coût ×2–3 (T3). **Aucun intérêt diagnostique dans ce pilote** ; T1 (étapes discrètes) et T2 (Soft Thinking en inférence) non exécutés ; pas de conclusion générale (une graine, F3 seulement).

## 8. Réponses
1. R1 complet : le déficit vient d'abord de la **comparaison composée avec la polarité (inégalité)** et de la multi-propriété ; la sélection par masque est apprise en simple (0,90) et O1 = 1,00 ; elle reste partielle en multi-propriétés.
2. Les objets intercalés ne sont pas l'obstacle d'exactitude, mais les modèles **ne généralisent pas la distance** (positions absolues).
3. Regroupement par objet (R-B) : **pas de gain** (une graine ; contrôles pad/rand égaux ou meilleurs).
4. Budget comparable : non applicable (pas de gain à budget égal) ; courbes dans `fact/*.log`.
5. Curriculum : le cumulatif n'améliore ni la sonde ni la généralisation ; le mélange améliore F3 (indicatif).
6. Capacités élémentaires → R2 : non (R2 0,30–0,45).
7. R2 → capacités élémentaires : non détecté.
8. Représentation relationnelle supplémentaire (R-C) : **plausiblement utile mais non justifiée par R-B** ; la règle préenregistrée n'autorise pas son test (R-B sans effet). O1/O2/O3 suggèrent que l'information manquante est la relation polaire entre objets et l'adressage par contenu.
9. Calcul latent : pas d'intérêt dans le pilote minimal.

## 9. Bilan architectural (aucune amélioration nette)
Un Transformer de 119 k paramètres apprend l'égalité simple (maîtrise répliquée, généralisation à des combinaisons/valeurs non vues ≥ 0,85), pas son interprétation polaire ni l'adressage par contenu d'une action ; ni le regroupement par objet, ni le curriculum cumulatif, ni le calcul latent minimal n'y changent rien à budget borné ; la capacité et le budget (150k) n'ont pas été suffisants non plus (F7). Priorité scientifique si poursuite : (1) tester si R-B améliore la distance/disposition (récupération par contenu) avec variation de disposition à l'entraînement ; (2) R-C (relation apprise) seulement après un signal sur (1) ; (3) toute extension reste diagnostique. La porte de marge d'ICL-01a″ n'est pas franchie ; pas de protocole confirmatoire à présenter.
