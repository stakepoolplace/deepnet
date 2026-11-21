# MVP 1 — mémoire de travail distincte du texte (cogloop.state) : rapport

Protocole : `PREREGISTRATION.md` (commité avant toute évaluation ; une correction de formulation sans résultat observé,
commit suivant). Seuils et règles inchangés. Résultats bruts : `results/calibration.md`, `results/test.md`.
Calibration lancée une fois (VAL), test lancé une fois (TEST, n = 200 par condition, balayage inclus).

## Verdict

Les critères C1 à C5 pré-enregistrés TIENNENT TOUS : le MVP 1 est « validé » au sens de la revendication
pré-enregistrée. **Mais cette revendication est étroite et le résultat est très peu informatif sur la valeur de la
représentation ; lire « Ce que le résultat ne montre pas » avant de s'en servir.**

## Ce qui est appris / calculé

Rien n'est appris. État, vérificateur, sélecteur, verbalisateurs (gabarits, LLM à sec), extracteurs : déterministes.
Les vecteurs (ConceptEncoder/Composer/ThoughtReifier RCRN réutilisés, non modifiés) sont aléatoires, non entraînés,
stockés mais inutilisés pour décider (un test vérifie que l'état ne modifie aucun poids). Donc : pas de variance entre
graines d'entraînement, pas de test de gradient (aucun module appris) ; l'apprentissage commence au MVP 2.
Les IC95 sont ceux de l'échantillonnage d'épisodes.

## Calibration (VAL, surfaces A, n = 100, fenêtre 4000 caractères)

CORE4 du meilleur contrôle fenêtré : N=0 → 1,000 ; N=20 → 1,000 ; N=60 → 0,450 ; N=150 → 0,170 ; N=400 → 0,138.
Règle (≤ 0,70, plus petit N) → **N\* = 60** (journal moyen ≈ 5 100 caractères pour une fenêtre de 4 000). La transition
est abrupte (de 1,0 à 0,45 entre N=20 et N=60) : elle correspond au moment où le journal dépasse la fenêtre.

## Résultats TEST à N\* = 60 (n = 200 ; IC95 ≤ 0,06 sauf mention)

| bras | RET | PROV | GOAL | CONS | NONPROMO | CONF_RECALL | SPEC | CORE4 |
|---|---|---|---|---|---|---|---|---|
| **ID (surfaces A)** | | | | | | | | |
| STATE | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| STATE_PARSED | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| TXT_PAT/LEX_TAGGED (fenêtre) | 0,581 | 0,581 | 0,810 | 0,000 | 1,000 | 0,433 | 1,000 | 0,456 |
| TXT_PAT/LEX_NAIVE (fenêtre) | 0,540 | 0,581 | 0,810 | 0,000 | 0,000 | 0,433 | 0,884 | 0,446 |
| FULL_*_TAGGED (sans limite) | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| **PARA (surfaces B)** | | | | | | | | |
| STATE | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| STATE_PARSED | 1,000 | 1,000 | 0,000 | 0,000 | 1,000 | 1,000 | 1,000 | 0,500 |
| TXT_LEX_TAGGED (fenêtre) | 0,523 | 0,523 | 0,000 | 0,000 | 1,000 | 0,353 | 1,000 | 0,219 |
| TXT_LEX_NAIVE (fenêtre) | 0,510 | 0,523 | 0,000 | 0,000 | 0,000 | 0,353 | 0,906 | 0,216 |
| TXT_PAT_* (fenêtre ou non) | 0,000–0,125 | 0 | 0 | 0 | 0 ou 1 | 0 | 1 | 0–0,031 |
| FULL_LEX_TAGGED (sans limite) | 1,000 | 1,000 | 0,000 | 0,000 | 1,000 | 1,000 | 1,000 | 0,500 |

Écarts appariés STATE − meilleur contrôle fenêtré (IC95) : ID : RET +0,419 [0,397 ; 0,440], GOAL +0,190 [0,135 ; 0,245],
CONS +1,000, CONF_RECALL +0,567 [0,527 ; 0,607], CORE4 +0,544 [0,525 ; 0,562]. PARA : RET +0,477 [0,454 ; 0,499],
PROV +0,477, CONF_RECALL +0,647 [0,607 ; 0,686].
Autres mesures STATE : exactitude de vérification des hypothèses 1,000 ; aller-retour de verbalisation : 0 non sûr,
restitutions vérifiées 1,000 ; violations d'intégrité 0 ; signatures TEST ∩ VAL = 0, doublons 0 ; empreintes de
déterminisme identiques (37125a75c19eec1d). Tests JUnit cogloop : 26 verts.

### Critères pré-enregistrés
- C1 (STATE ≥ seuils, invariance ID/PARA) : tient (toutes métriques à 1,000, écart ID–PARA 0).
- C2 (écarts ID) : tient (GOAL +0,190 est le plus proche du seuil +0,15, borne basse 0,135 > 0).
- C3 (écarts PARA) : tient.
- C4 (contrôles NAIVE : NONPROMO ≤ 0,75) : tient (0,000 : toute affirmation de l'agent est promue en fait).
- C5 (intégrité, déterminisme, disjonction) : tient.
- S1 (STATE_PARSED − meilleur contrôle, CORE4 ID ≥ +0,10) : tient (+0,544 ; 1,000 vs 0,456).
- S2 (coût de la paraphrase pour le meilleur contrôle : RET PARA ≤ RET ID − 0,10) : **ne tient pas** (0,523 vs 0,581 :
  −0,058). Le contrôle LEXICAL, indépendant de la forme de phrase, encaisse presque les paraphrases de faits ; seul le
  contrôle à motifs stricts s'effondre (0,000).
- S3 : voir FULL ci-dessus.

### Balayage (CORE4, TEST)
| N | 0 | 20 | 60 | 150 | 400 |
|---|---|---|---|---|---|
| STATE (ID = PARA) | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| meilleur texte fenêtré, ID | 1,000 (TAGGED) / 0,938 (NAIVE) | idem | 0,456 | 0,202 | 0,161 |
| meilleur texte fenêtré, PARA | 0,500 (LEX_TAGGED) | 0,500 | 0,219 | 0,023 | 0,000 |
| FULL_LEX_TAGGED, ID / PARA | 1,000 / 0,500 | idem | idem | idem | idem |

## Ce que le résultat ne montre PAS (limites honnêtes)

1. **L'avantage vient entièrement de la limite de longueur.** Les contrôles textuels SANS limite (FULL_*_TAGGED) obtiennent
   1,000 sur ID, comme STATE, à toutes les tailles de bruit. Sur les faits, même sous paraphrase, FULL_LEX_TAGGED égale
   STATE (RET/PROV/CONF 1,000). Tout stockage sans perte bat une fenêtre tronquée : ce MVP démontre que l'état structuré
   ne perd rien et ne se laisse pas promouvoir par ses propres phrases, pas qu'il représente mieux que du texte non
   borné. La valeur de la représentation (compression, rappel sous contrainte de budget, vecteurs) reste à prouver
   (MVP 2+).
2. **STATE = 1,000 partout est attendu par construction** : l'entrée structurée, le générateur et l'oracle sont
   alignés ; les épisodes ne contiennent aucune erreur de perception ni information « floue ». Un score parfait
   est un test d'intégrité de l'infrastructure, pas une mesure de capacité de raisonnement.
3. **Invariance aux paraphrases en partie par construction** (interface structurée). Quand la perception est imparfaite
   (STATE_PARSED, même extracteur que les contrôles), la paraphrase détruit le but et les contraintes (0,000) : les
   formes B de buts/contraintes sont inconnues des extracteurs par construction, donc GOAL/CONS PARA (0,000) mesurent
   la couverture du lexique, non la mémoire. C3 ne les retient pas pour cette raison. La vraie difficulté (perception
   linguistique) n'est pas traitée dans ce MVP ; elle est déportée sur l'interface structurée.
4. **CONS = 0,000 pour les contrôles fenêtrés** vient de la mise en page : les 4 ressources initiales sont posées au
   début de l'épisode et sortent de la fenêtre ; ce n'est pas un échec général des motifs.
5. **La taille N\* est choisie pour que le contrôle échoue (CORE4 ≤ 0,70)**, comme demandé (« tailles où le contrôle
   textuel ne plafonne pas ») ; à N ≤ 20 le contrôle fenêtré TAGGED est parfait (1,000) et STATE n'a aucun avantage.
   Le contrôle NAIVE est déjà à 0,938 (RET 0,750) à N=0 à cause de l'écho des hypothèses de l'agent ; c'est le seul
   avantage observé à bruit nul.
6. NONPROMO : face aux contrôles TAGGED (qui ignorent les lignes de l'agent) STATE n'a aucun avantage (1,000 chacun) ;
   l'avantage ne vaut que face aux contrôles qui relisent leurs propres phrases (0,000). Les contrôles TAGGED perdent
   en revanche tout résultat dérivé de l'agent (non testé ici).
7. Monde jouet : 5 prédicats fonctionnels, vocabulaire fermé, bruit sans verbe ressemblant à un fait (pas de « bruit dur »),
   contradictions toujours de type même clé / valeurs différentes, jamais de mise à jour légitime d'une valeur.
   Aucune stratégie de résolution de contradiction n'est testée (`resolve` existe et est testé unitairement).
8. Pas de variance entre graines d'entraînement (rien n'est appris) ; les IC95 ne couvrent que l'échantillonnage d'épisodes.
9. Le mode LLM est un mode à sec sans réseau ; l'alignement de l'interface avec un vrai modèle n'est pas évalué.

## Ce qui a été construit (API publique, pour le contrôleur MVP 2)

Paquet `fr.rcrn.cogloop.state` (aucune classe existante modifiée ; réutilisation de ConceptGraph, ConceptComposer,
ThoughtReifier, ConceptEncoder, EpistemicStatus, Provenance, Contradiction, RelationType) :

`CognitiveState(Set<String> functionalPredicates[, Limits, VectorLayer])`
- `ObserveResult observe(Observation)` — seule voie de création d'un FACT (source de nature OBSERVATION) ; corroboration = source ajoutée ; texte seul ignoré.
- `Lookup lookup(subject, predicate)` (ABSENT / VALUE / CONFLICT + candidats avec sources) ; `boolean isEstablishedFact(Proposition)` ; `List<Contradiction> contradictions()` ; `List<String> resolve(keepConceptId)`.
- `Thought propose(Proposition, SourceRef, confidence)` (refuse la nature OBSERVATION) ; `List<Thought> ingestVerbalization(Utterance, utteranceId, confidence)` (source `verb:<id>`, TOUJOURS hypothèse) ; `Verification verify(thoughtId, Verifier)` ; `List<Verification> verifyPending(Verifier)` ; `Thought recordResult(key, value, factConceptIds)` (résultat intermédiaire jamais FACT, invalidé par propagation).
- Buts/contraintes : `setGoal`, `interrupt`, `resume`, `activeGoal`, `goalStack`, `addConstraint`, `removeConstraint`, `constraints`, `constraintSpecs`.
- Lecture : `facts()`, `hypotheses()`, `thoughts()`, `select(Selector)`, `vectorOf(conceptId)`, `graph()`.
- Infrastructure : `checkIntegrity()` (liste de violations), `digest()` (SHA-256), `Limits(maxNodes, maxFacts, maxHypotheses, maxThoughts)` → `IllegalStateException`.

`Thought(id, kind{OBSERVATION,HYPOTHESIS,RESULT}, Proposition, sourceIds, result, verification{GROUNDED,UNVERIFIED,VERIFIED,REFUTED,UNVERIFIABLE}, step, conceptId)` (immuable, `withVerification`).

`Verbalizer { Utterance verbalize(StateSelection) }` ; `Utterance(text, List<Proposition> claims)` ; `StateSelection(goal, constraints, facts, hypotheses)` ; `Selector { StateSelection select(CognitiveState) }` (`Selectors.goalRelevant(maxFacts, maxHyp)` : point d'insertion d'une politique apprise) ; `TemplateVerbalizer` ; `LlmVerbalizer(LlmClient)` + `DryRunLlmClient` ; `Verifier` / `FactVerifier`. Règle : une phrase n'est jamais un fait ; la boucle est `verbalize → ingestVerbalization → verifyPending`.

Hors API : `experiment.*` (générateur, bras, harnais) et `baseline.*` (TextMemory, PatternExtractor). L'adaptation vers
`cogloop.env` passera par un adaptateur d'événements vers `Observation`/`GoalSpec`/`ConstraintSpec` (`MemorySystem.feed`
montre la correspondance).

## Reproduction

```
cd /home/eric/git/deepnet-cog-state && mvn -o -q test -Dtest='fr.rcrn.cogloop.**.*Test'
mvn -o -q compile && rm -rf /tmp/cogstate-classes && cp -r target/classes /tmp/cogstate-classes
CP=/tmp/cogstate-classes:$(cat /home/eric/.claude/jobs/9cba98b1/tmp/cp.txt)
flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g -XX:ActiveProcessorCount=3 -cp $CP fr.rcrn.cogloop.state.experiment.StateExperiment calibrate --n 100 --out experiments/cogloop/state/results/calibration.md
flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g -XX:ActiveProcessorCount=3 -cp $CP fr.rcrn.cogloop.state.experiment.StateExperiment test --noise 60 --n 200 --sweep --out experiments/cogloop/state/results/test.md
```
(Durée : quelques secondes ; aucun calcul lourd.)
