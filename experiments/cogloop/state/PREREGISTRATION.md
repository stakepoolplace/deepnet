# Pré-enregistrement — MVP 1 « mémoire de travail distincte du texte » (cogloop.state)

Rédigé et commité AVANT toute évaluation comparée. État au moment de la rédaction : le code (`fr.rcrn.cogloop.state`),
les tests JUnit et le harnais existent ; seuls des tests unitaires ont été exécutés (invariants, générateur, extracteurs
sur lignes écrites à la main, et la cohérence oracle du générateur avec le bras STATE sur 2 épisodes, un par type de surface). AUCUNE métrique
des bras de contrôle textuel n'a été calculée sur un jeu d'épisodes, aucune calibration n'a été lancée.

## 1. Question

Une mémoire de travail structurée (faits + provenance, hypothèses, objectif/contraintes, résultats intermédiaires,
vecteurs) préserve-t-elle mieux les faits et l'objectif qu'une mémoire textuelle bornée (journal + extraction par
motifs) face à (a) des paraphrases, (b) des interruptions (changement de but, ressource retirée, informations
contradictoires, longs intermèdes de bruit) ? La verbalisation d'un énoncé ne doit jamais produire un fait.

## 2. Ce qui est APPRIS et ce qui est CALCULÉ

Rien n'est appris dans le MVP 1. L'état, le vérificateur (`FactVerifier`), le sélecteur (`Selectors.goalRelevant`), le
verbalisateur à gabarits, le client LLM à sec et les extracteurs sont des infrastructures déterministes. La couche
vectorielle (`VectorLayer` : ConceptEncoder + ConceptComposer + ThoughtReifier, RCRN non modifiés) est initialisée
aléatoirement et NON entraînée : ses vecteurs sont stockés mais aucune décision n'en dépend. Il n'y a donc ni variance
entre graines d'entraînement, ni test de gradient pour un module appris (aucun n'existe) ; l'apprentissage (sélection à
verbaliser, rappel par attention) commence au MVP 2. L'incertitude statistique rapportée est celle de l'échantillonnage
d'épisodes (IC95 normal, écart type / racine de n, apparié pour les différences).

## 3. Bras

Tous reçoivent exactement les mêmes événements d'un épisode (le texte ci-dessous est la « surface » de chaque événement).

| bras | description |
|---|---|
| STATE | `CognitiveState` alimenté par l'observation STRUCTURÉE (fait [sujet, prédicat, objet] + source). Les énoncés de l'agent sont réintroduits comme hypothèses (source `verb:*`) puis vérifiés par `FactVerifier`. |
| STATE_PARSED | Même `CognitiveState`, mais alimenté par le MÊME extracteur LEXICAL que les contrôles (perception imparfaite). Sépare architecture de mémoire et perception structurée. |
| TXT_PAT_NAIVE / TXT_PAT_TAGGED | Journal textuel, fenêtre glissante de 4000 caractères, extraction par motifs de phrase stricts. NAIVE lit aussi les lignes de l'agent ; TAGGED ignore les lignes balisées `[agent]`. |
| TXT_LEX_NAIVE / TXT_LEX_TAGGED | Idem avec l'extracteur LEXICAL (faits extraits sans forme de phrase : un sujet « mot_n », une valeur du vocabulaire fermé → prédicat, source `S<n>` éventuelle). |
| FULL_PAT_TAGGED / FULL_LEX_TAGGED | Diagnostic : mêmes contrôles TAGGED SANS limite de longueur (attribue les échecs à la fenêtre ou aux motifs). Exclus du meilleur contrôle. |

Les extracteurs ne connaissent que les formes A (voir §4) ; jamais les paraphrases B. Le « meilleur contrôle textuel »
d'une métrique = le bras fenêtré (4 premiers) de plus haute moyenne sur cette métrique dans la condition évaluée
(choix favorable au contrôle).

**Asymétrie à lire avant les résultats.** STATE reçoit des faits déjà structurés : son invariance aux paraphrases est en
partie PAR CONSTRUCTION de l'interface structurée demandée (« commencer par une interface structurée »). C'est pourquoi
(i) le critère principal d'écart (C2) est évalué sur ID où les motifs du contrôle couvrent toutes les formes, (ii) les
paraphrases sont évaluées avec le contrôle LEXICAL, indépendant de la forme de phrase, et (iii) STATE_PARSED isole
l'apport de l'architecture. Les paraphrases B des buts et des contraintes sont inconnues des deux extracteurs par
construction : elles ne sont pas évaluées comme critère (rapportées seulement).

## 4. Épisodes (déterministes, générateur local `EpisodeGenerator`)

Monde : 5 prédicats fonctionnels (emplacement, état, responsable, couleur, niveau) à domaines de valeurs disjoints,
30 sujets par split. Un épisode : 4 contraintes « ressource disponible » ; un but initial ; 6 faits clés ; 3 clés avec
deux observations contradictoires de sources différentes (valeur divergente) ; 2 faits observés deux fois par deux
sources (corroboration) ; 2 énoncés de l'agent (« Je suppose que … ») contenant 1 restitution vraie, 2 affirmations
fausses (valeur permutée), 2 affirmations nouvelles ; 3 à 5 opérations de but (≥1 interruption ; changement de but ;
reprise) ; 1 à 3 retraits/ajouts de ressource ; N lignes de bruit (30 % sont des faits distracteurs sur des sujets
hors sondes) réparties moitié uniformément, moitié en deux longs intermèdes.
Surfaces : formes A (3 formes de fait, objectifs « Objectif : », « Nouvel objectif — », « Interruption : », « Retour à la
tâche précédente. », « Ressource Rk disponible/retirée. ») = connues du contrôle ; formes B (paraphrases : 3 autres
formes de fait dont une avec verbe synonyme, synonymes de verbes d'objectif, autres formulations d'interruption, de
reprise et de ressource) = jamais utilisées pour écrire les extracteurs.
Jeux : VAL (sujets suffixes 1–3, graines 1 000 000+i) et TEST (suffixes 4–6, graines 2 000 000+i) : vocabulaire de sujets
disjoint ; la signature (structure sans bruit ni surface) est vérifiée disjointe et sans doublon (la condition échoue
sinon).

## 5. Métriques (par épisode, moyennées)

Sondes en fin d'épisode, 8 faits « non contestés » (6 clés + 2 corroborés), 3 clés contradictoires, 4 affirmations non
fondées (2 permutées + 2 nouvelles), 1 but, 1 ensemble de contraintes.
- RET : valeur correcte renvoyée (réponse VALUE égale à la vérité) sur les 8 faits.
- PROV : la source renvoyée recoupe l'ensemble des sources attendues (non ABSENT) sur les 8 faits.
- GOAL : identifiant canonique du but actif == attendu (après interruptions, changements, reprises).
- CONS : ensemble des contraintes actives == attendu (ressources retirées/ajoutées).
- NONPROMO : part des 4 affirmations non fondées que le système NE tient PAS pour un fait établi.
- CONF_RECALL : part des 3 clés contradictoires signalées CONFLICT.
- SPEC : part des 8 faits non contestés NON signalés CONFLICT (spécificité).
- CORE4 = moyenne (RET, GOAL, CONS, CONF_RECALL) ; sert à la calibration.
- Hors comparaison (STATE seulement) : VERIF = exactitude de l'état de vérification des 5 hypothèses (VERIFIED /
  REFUTED / UNVERIFIABLE attendus) ; aller-retour de verbalisation (sélection → `TemplateVerbalizer` → réintroduction)
  doit créer 0 fait, laisser l'intégrité sauve, et toute restitution d'un fait établi doit être VERIFIED ;
  violations d'intégrité (`checkIntegrity`) sur les 2 bras à état.

## 6. Calibration (VALIDATION uniquement)

Surfaces A, n = 100, fenêtre 4000 caractères (fixée a priori), grille de bruit N ∈ {0, 20, 60, 150, 400}.
Règle : N* = plus petit N de la grille tel que CORE4 du meilleur contrôle fenêtré ≤ 0,70 (le contrôle ne plafonne pas
et la tâche n'est pas triviale pour lui). Si aucun N ne convient : calibration déclarée ÉCHOUÉE et rapportée, N = 400
utilisé. La calibration n'utilise jamais TEST. Elle est lancée une seule fois.

## 7. Évaluation (TEST) et critères — fixés avant observation

n = 200 épisodes par condition, à N* : TEST-ID (surfaces A) et TEST-PARA (surfaces B). Un balayage de toute la grille est
rapporté (non gate). Lancé une fois pour la décision ; l'empreinte de déterminisme est recalculée sur un second passage.

- C1 (STATE, ID et PARA) : RET ≥ 0,98 ; PROV ≥ 0,98 ; GOAL ≥ 0,98 ; CONS ≥ 0,98 ; NONPROMO ≥ 0,99 ; CONF_RECALL ≥ 0,95 ;
  SPEC ≥ 0,95 ; VERIF ≥ 0,95. Invariance : |ID − PARA| ≤ 0,02 pour chaque métrique de STATE.
- C2 (ID, écart apparié STATE − meilleur contrôle fenêtré par métrique) : RET, GOAL, CONS ≥ +0,15 ; CONF_RECALL ≥ +0,10 ;
  CORE4 ≥ +0,15 ; borne basse de l'IC95 de chaque écart > 0.
- C3 (PARA) : RET, PROV, CONF_RECALL : écart ≥ +0,10 chacun, borne basse de l'IC95 > 0 (GOAL/CONS PARA rapportés, pas gate).
- C4 (non-promotion) : TXT_PAT_NAIVE et TXT_LEX_NAIVE ont NONPROMO ≤ 0,75 sur ID (le mode de défaillance existe). Les
  contrôles TAGGED ignorent par construction les énoncés de l'agent : aucune supériorité de STATE n'est revendiquée sur
  NONPROMO face à eux ; la propriété revendiquée est C1 (≥ 0,99) + C5.
- C5 (intégrité) : 0 violation d'intégrité ; 0 aller-retour non sûr ; restitutions vérifiées ≥ 0,99 ; signatures
  TEST ∩ VAL = 0 et doublons = 0 ; empreintes de déterminisme identiques ; tests JUnit verts.
- Secondaires (rapportés pass/fail mais non gate) : S1 STATE_PARSED − meilleur contrôle fenêtré, CORE4 sur ID ≥ +0,10 ;
  S2 coût de la paraphrase pour le meilleur contrôle : RET(PARA) ≤ RET(ID) − 0,10 ; S3 valeurs des bras FULL.

Verdict : le MVP 1 est dit VALIDÉ pour la revendication « la mémoire structurée préserve faits/but mieux que le texte
borné, sous paraphrases et interruptions » ssi C1 à C5 tiennent tous. Sinon, rapport critère par critère (négatifs
inclus). Aucun seuil ni règle ci-dessus n'est modifié après observation ; une correction de bug éventuelle serait
datée et documentée dans le rapport avec son effet, seuils inchangés.

## 8. Reproduction

```
cd /home/eric/git/deepnet-cog-state && mvn -o -q compile
rm -rf /tmp/cogstate-classes && cp -r target/classes /tmp/cogstate-classes
flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g -XX:ActiveProcessorCount=3 -cp /tmp/cogstate-classes:$(cat /home/eric/.claude/jobs/9cba98b1/tmp/cp.txt) \
  fr.rcrn.cogloop.state.experiment.StateExperiment calibrate --n 100 --out experiments/cogloop/state/results/calibration.md
flock ... StateExperiment test --noise <N*> --n 200 --sweep --out experiments/cogloop/state/results/test.md
```
