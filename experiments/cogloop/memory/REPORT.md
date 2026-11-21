# Rapport — MVP 6 « apprendre ce qui mérite d'être mémorisé et consolidé » (`fr.rcrn.cogloop.memory`)

Branche `cog-mem` (worktree `/home/eric/git/deepnet-cog-mem`). Pré-enregistrement `PREREGISTRATION.md` commité (a44e2c5) avant toute expérience ; amendement 1 commité avant le test
(calibration et sélection du scorer sur validation seulement). Test lancé UNE fois (10 graines). Aucun seuil modifié. Rien n'est poussé. Aucune classe existante modifiée.

## Verdict (honnête)
**NON DÉMONTRÉ.** C1 (LEARNED − UNIFORM ≥ +0,03, p ≤ 0,05) ne tient pas : +0,023 (p = 0,35 ; 5/10 graines positives). C2 ne tient contre aucun des trois (FIFO +0,028, NOVELTY +0,051,
SURPRISE +0,085 ; p de 0,14 à 0,34). La variance inter-graines (écart-type 0,11–0,21 sur le taux de choix optimal) est du même ordre que les effets : 10 graines ne permettent pas de conclure
à un gain de cet ordre. Ce qui est établi, en revanche : (i) C3 tient — la saillance apprise ne tombe pas dans le piège des erreurs ; (ii) C6 tient — la pondération apprise bat nettement la somme égale
fixe (+0,125, p = 0,016) ; (iii) retenir les erreurs ou la surprise est NUISIBLE (voir ci-dessous). C4 (signaux) et C5 (rejeu) ne tiennent pas.

## Ce qui est appris / calculé
Calculé (non appris) : traits de l'adaptateur `Features`, les 4 signaux (surprise = écart à la prédiction courante ; utilité-but = proxy `tail/CP` de la tâche touchée dans la fermeture du but ; nouveauté = distance au plus proche
retenu ; coût = conséquence observée), standardisation en ligne (passé seul), étiquette de regret (solveur exact). Appris : tête `g` et clés `Wk` (rejeu hors ligne, autodiff, Adam) ; scorer de saillance MLP 4→4→1
(25 paramètres, stratégie d'évolution : pop 12, 25 générations, 2 méta-flux disjoints, fitness = taux de choix optimal sur sondes de méta-validation).

## Banc
Pool de décisions étiquetées depuis `cogloop.env` (400 instances d'entraînement × SEARCH_B300 / GREEDY / RANDOM_VALID : 7 080 / 7 116 / 7 083 décisions ; regret > 0 : 4 % / 5 % / 31 %). Conséquence = regret en ligne (solveur exact).
Flux N = 600, capacité K = 96, 30 % de conséquences remplacées par un tirage uniforme (bruit-piège). Sondes de test (fixes, ≈ 275 états chacune) : ID (familles connues, 5–7 tâches), TAILLE (8–9), FORME (LATTICE/SKIP, jamais vues) ; chance ≈ 0,59–0,63.
**Calibration (validation, 5 graines, `results/calibration.md`)** : cellule choisie par la règle = K=96, N=600, bruit 0,30 (UNIFORM 0,719, FULL_CLEAN 0,886, ORACLE_VAL 0,912, chance 0,638 ; position 0,33 ; marge 0,19). Observation : UNIFORM est très instable
selon la cellule (de 0,41 à 0,84 ; il passe sous la chance à K=24, N=1200 car la mémoire contient surtout des WAIT sans regret, donc anti-informative : les rares erreurs réelles portent l'information).
Scorer : MLP4 choisi sur validation (0,877/0,927 TR/ID contre LINEAR 0,734/0,675 ; 3 graines).

## Résultats TEST (10 graines ; moyenne ; `results/test_summary.md`, par graine : `test_runs.csv`)
| bras | ACC TRANSFERT (± sd) | ACC ID | bruit retenu | RN | précision des erreurs retenues |
|---|---|---|---|---|---|
| UNIFORM | 0,793 ± 0,115 | 0,773 | 0,286 | 0,96 | 0,27 |
| FIFO | 0,787 ± 0,151 | 0,770 | 0,301 | 1,01 | 0,23 |
| NOVELTY | 0,765 ± 0,173 | 0,762 | 0,293 | 0,98 | 0,24 |
| SURPRISE | 0,731 ± 0,176 | 0,719 | 0,471 | 1,58 | 0,18 |
| ERROR_ONLY (piège) | 0,715 ± 0,192 | 0,682 | 0,886 | 2,98 | 0,11 |
| FIXED_EQUAL | 0,691 ± 0,099 | 0,683 | 0,635 | 2,14 | 0,16 |
| **SALIENCE_LEARNED** | **0,816 ± 0,109** | 0,825 | 0,286 | 0,97 | 0,40 |
| REPLAY_OFF | 0,768 ± 0,163 | 0,771 | 0,298 | 1,00 | 0,38 |
| ABL −surprise / −utilité / −nouveauté / −coût | 0,773 / 0,815 / 0,825 / 0,806 | | | | |
| ORACLE_VAL (borne) | 0,925 ± 0,026 | 0,922 | 0 | 0 | 1,00 |
| ORACLE_TEST (borne avec fuite) | 0,920 | 0,924 | 0 | 0 | 1,00 |
| FULL_CLEAN (plafond du modèle) | 0,911 | 0,905 | | | |

Critères : C1 non ; C2 non ; **C3 oui** (RN 0,97 ≤ 1,25 ; RN(SURPRISE) − RN(LEARNED) = +0,61, p = 0,02 ; RN(ERROR_ONLY) = 2,98) ; C4 non (aucun retrait ne coûte ≥ 0,015 significativement ; retirer surprise : +0,042 en faveur du complet, p = 0,28) ;
C5 non (+0,047, p = 0,25) ; **C6 oui** (+0,125, p = 0,016) ; C7 : 18 % de l'écart UNIFORM→ORACLE comblé (indicatif, seuil 25 % non atteint).

## Interprétation sobre
1. Le piège est réel et mesuré : coût seul garde 89 % de bruit (RN 2,98), surprise seule 47 % ; leur précision d'erreur tombe à 0,11–0,18 et leur exactitude passe sous UNIFORM (−0,08 et −0,05 en moyenne, non significatif). La somme égale des signaux
   (qui revient à retenir erreurs/surprise) est la pire (0,691).
2. La saillance apprise apprend surtout à NE PAS retenir le bruit : sa composition de mémoire ressemble à UNIFORM (même part de bruit, RN 0,97) mais avec une meilleure précision d'erreurs (0,40 contre 0,27) et un peu plus d'erreurs vraies (12 % contre 9,5 %).
   Le gain d'exactitude (+0,02 à +0,05) est dans le bruit expérimental. Elle est loin de l'oracle (0,92) : la sélection reste très imparfaite.
3. Écart validation/test : en sélection de scorer (3 graines, validation) le MLP atteignait 0,88–0,93 contre UNIFORM 0,54 ; au test, 0,82 contre 0,79. L'avantage de validation était donc largement dû à la faiblesse/variance d'UNIFORM sur ces graines et/ou à un sur-ajustement de la
   sélection ; il ne s'est pas reproduit. Cela illustre la fragilité de ce banc (variance du modèle induite par de petites mémoires).
4. Les ablations de signal sont indiscernables (±0,04, p > 0,28) : avec cette variance on ne peut ni affirmer ni infirmer qu'un signal compte. Le rejeu hors ligne n'apporte pas de gain mesurable en conservant la même sélection (+0,047, n.s.) — à noter que
   la récupération associative seule (REPLAY_OFF) atteint déjà 0,768 ; la MSE de REPLAY_OFF est même meilleure (0,098 contre 0,177) : le rejeu améliore le choix de l'action mais dégrade l'étalonnage de la valeur.
5. L'oracle (0,92) ≈ plafond propre (0,91) : une sélection parfaite récupère la totalité du potentiel du modèle ; il existe donc 10 points de marge que ni la saillance apprise ni aucune heuristique testée n'atteint.

## Limites
Utilité-but = proxy calculé à partir de la structure (tail/CP), fortement corrélé aux traits d'entrée (peu d'information nouvelle) ; une seule cellule (K, N, bruit) ; sondes fixes (≈ 275 états ; erreur de sondage ≈ 2,5 points, non incluse dans l'écart-type inter-graines) ;
bruit injecté et indépendant de la décision (non naturel) ; régression à une étape sans crédit temporel ; ES sur 25 paramètres avec fitness bruitée (ES peut sur-ajuster la méta-validation) ; l'oracle est heuristique (noyau gaussien) et ORACLE_TEST a une fuite ;
les signaux dépendent de l'état non stationnaire du modèle ; domaine d'ordonnancement uniquement ; slack 0,5 ; les 10 graines donnent une puissance limitée pour des effets de 2–3 points (les p exacts sont rapportés tels quels, sans correction multiple : 15 comparaisons).
Pistes (non faites, hors pré-enregistrement) : moyenner les sondes sur davantage d'états et de graines, baisser la variance du modèle (ensembles), réduire la marge calibrée à un régime où UNIFORM est plus stable.

## API pour le contrôleur (paquet `fr.rcrn.cogloop.memory`)
- `EpisodeRecord(id, situation[], goal[], decision[], consequence, goalUtility, Provenance(source, ref, step, streamIndex))` — immuable ; `vector()`.
- `EpisodicMemory(capacity, RetentionPolicy, seed)` : `offer(record, score)` → `Offer(ADDED|REPLACED|REJECTED, evicted)` ; `entries()`, `records()`, `checkIntegrity()`, `toContextMemory(model)` (adaptateur ContextMemory, `consolidated` reste faux).
  Politiques : `TopScore`, `Fifo`, `Reservoir`.
- `AssociativeModel(inputDim, hidden, keyDim, seed)` : `predict(x, memory.entries())` = g(x) + résidu attentionnel ; `attention(...)`, `head(x)`.
- `ReplayConsolidator(enabled, batch, refs, lr, seed).replay(model, memory, steps)` : seul composant qui change des poids ; désactivable.
- `SignalComputer.compute(record, memory.entries(), model)` → `Signals(surprise, utility, novelty, cost)` ; `SaliencyScorer` (`Linear`, `Mlp`, `Single`, `Standardizer`) ; recette d'écriture : signaux → `Standardizer.apply` → `scorer.score` → `offer` → `Standardizer.update`.
- Adaptateur domaine/banc : `bench.Features.of(statement, stateView, action, setB)`, `bench.Labeler`, `bench.Pool`, `bench.Experiments` (ES : `Es.train`).
Recommandation : en l'état, utiliser `Reservoir` (uniforme) ou la saillance apprise (équivalente au test) ; NE PAS utiliser surprise seule, coût seul ni somme égale.

## Reproduction
```
cd /home/eric/git/deepnet-cog-mem
mvn -o test -Dtest='fr.rcrn.cogloop.**.*Test'      # tests memory : 26 + env/state
rm -rf /tmp/cogmem-classes && cp -r target/classes /tmp/cogmem-classes ; CP="/tmp/cogmem-classes:$(cat /home/eric/.claude/jobs/9cba98b1/tmp/cp.txt)"
for c in calibrate select test; do flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g -XX:ActiveProcessorCount=3 -cp "$CP" fr.rcrn.cogloop.memory.bench.MemMain $c; done
```
Durées : données 55 s ; calibration 1 min 15 ; sélection ≈ 6 min ; test ≈ 40 min (3 fils).
