# Passation de session — RCRN, 28 novembre 2026

À lire après [l'architecture](RCRN_ARCHITECTURE.md). Objectif utilisateur : faire évoluer RCRN vers une architecture cognitive plus générale, vérifier les capacités réellement apprises, conserver les entraînements et réduire les variantes devenues inutiles. Le système n'est pas démontré comme équivalent à la cognition humaine.

## 1. Où reprendre immédiatement

- Référence d'action active : **C_RELATIONAL + FILTERED**, manifeste [`config/action-controller.json`](../config/action-controller.json).
- Poids actifs locaux : `experiments/models/rcrn_action_controller.json`, copie de C/seed1, pas de sélection de la meilleure graine de test.
- Entrée prête à utiliser : `scripts/rcrn.sh rcrn-action-plan --file experiments/benchmarks/rcrn-actions-20261128/example.json`.
- Entraînement courant : `scripts/rcrn.sh rcrn-action-benchmark experiments/benchmarks/UN_NOUVEAU_NOM` ; seul C est entraîné.
- Variantes A/B et recette D retirées du calcul/entraînement courant. Les anciens champs de configuration sont conservés pour identifier les sauvegardes, sans réactiver ces branches.
- Les archives ne sont pas supprimées : rapports, poids des douze modèles, protocoles, empreintes, quatre sources figées. Rejeu historique isolé via `scripts/replay-action-control-archive.sh`.
- La boucle `RcrnAgent` sur des opérateurs ouverts reste distincte du contrôleur sur les schémas typés de `PlanningWorld`.

Les poids sont ignorés par Git : leur présence dans ce workspace ne signifie pas qu'ils seront disponibles dans un clone neuf. Si l'archive locale manque également, entraîner C puis installer son checkpoint avec `scripts/select-action-controller.py <répertoire_expérience>`.

## 2. Travail réalisé pendant la session

### Sélection, mémoire de travail et boucle générale

Des corrections de sélection/validation dans le RCRN temporel et CogLoop ont été apportées : branches distinctes en recherche bornée, couverture des dépendances, mémoire adressée par emplacement, budgets et pertinence vis-à-vis du but. Les éléments calculés et les têtes apprises sont documentés dans le README.

Une boucle cognitive ouverte a été ajoutée : croyances/provenance/conflits, attention bornée, opérateurs paramétrés, simulation de plusieurs actions, exécution dans un environnement explicite, vérification et révision. La mémoire conserve les épisodes, statistiques de fiabilité/coût et procédures issues de succès observés ; le rejeu met à jour des poids associatifs uniquement sur demande. Les mathématiques typées réutilisent des primitives déterministes ; elles ne sont pas nouvellement découvertes par le réseau.

`CognitiveAgent` a ensuite été remplacé par `RcrnAgent`, rattaché à un `RcrnModel`. Des scénarios d'interruption/reprise, d'information manquante, d'erreur de modèle, de bornes de mémoire/risque et de transfert de procédure ont été testés.

### Langage

Le client Ollama existant a été réutilisé pour extraire faits, buts et dépendances à partir d'énoncés. Les sorties restent des spécifications candidates validées. Les essais réels avec un petit modèle local n'ont pas établi une extraction générale fiable. Ne pas confondre les exemples JSON bien structurés avec une capacité de compréhension de texte libre démontrée.

### Déduction et preuves

Un moteur de preuve monotone distinct du planificateur d'actions a été ajouté, avec certificats DAG et vérificateur indépendant. La négation est explicite. ProofWriter est lu depuis les représentations formelles officielles, sans demander au LLM de résoudre les problèmes. Le lecteur OWA normalise les signes négatifs des prémisses selon le format du dataset.

Une sélection par dépendances remonte depuis le but et sa négation avant de saturer le sous-ensemble pertinent. Le coût de cette sélection est inclus dans les compteurs de travail. Le résultat UNKNOWN exige une clôture ; en cas d'interruption, le moteur s'abstient.

### Unification du noyau

Les anciens modèles autonomes `ContextModel`, `KnowledgeModel`, `PlanningModel` ont été supprimés. Leurs remplaçants `ContextAttentionModule`, `KnowledgeHeads`, `ActionPlanningModule` partagent le noyau RCRN. Les modules de contexte/compétences inspirés de CEST et le contrôleur CogLoop sont attachables au même store de paramètres.

Cette unification ne signifie pas que le raisonneur CEST complet a été porté, ni que tous les poids ont été fusionnés. Les familles historiques CEST et les diagnostics restent disponibles pour la recherche. Un défaut d'ablation a été corrigé : « sans contexte » retirait les biais d'attention mais laissait contexte et but dans la requête. L'ablation retire désormais aussi ces entrées.

### Persistance

`ModelSerializer` conserve les têtes attachées en plus du noyau ; `CognitionMain` recharge automatiquement les poids existants et les sauvegarde après `rcrn-run`. Tests avec entraînement préalable, fichier corrompu, collision de chemins, écriture atomique et deux JVM indépendantes. La planification seule reste sans écriture.

Les poids d'Adam et la progression complète d'entraînement ne sont pas persistés. Le chargement conserve les poids entraînés, mais ne réalise pas une reprise exacte d'optimisation. La mémoire reste un fichier séparé, sans transaction commune avec le modèle.

### Contrôle d'actions

Le faible résultat du premier benchmark de planification concernait un scoreur d'actions simple, pas le contrôleur CEST d'origine. La supervision du benchmark multitâche ne portait pas sur le contrôleur récurrent ou la sélection des compétences.

Après recherche bibliographique, un contrôleur a été adapté à partir de mécanismes CEST : attention depuis le but, liaisons rôle–entité, arguments conditionnels, STOP. Une variante a ajouté des caractéristiques de préconditions/effets/dépendances calculées et une perte de classement. Une autre a reçu des exemples correctifs provenant d'explorations sur les seuls problèmes d'entraînement.

Les inspirations sont [GABAR, NeurIPS2025](https://proceedings.nips.cc/paper_files/paper/2025/hash/fb3c261cc0a611ec191f3aeb210e2f6f-Abstract-Conference.html), [GADAR, prépublication2026](https://arxiv.org/abs/2610.34868), et [Learning to Search and Searching to Learn, ICML2026](https://arxiv.org/abs/2605.25720). Ce code n'est pas une reproduction exacte de ces algorithmes, de leurs expériences, ni un transfert des poids CEST d'origine.

Le dernier nettoyage a retenu C, FILTERED et seed1 comme référence fixe. Le calcul courant ne contient plus la branche A ni l'option B sans relations, et le runner courant ne contient plus la collecte corrective D. RAW et SEARCH restent des modes de diagnostic du même modèle C.

## 3. Résultats à connaître et sources

### ProofWriter

Sources : [`experiments/proofwriter/`](../experiments/proofwriter/), `source_manifest.json`, `protocol.json`, `manifest.json`, `results/report.json`, `goal-directed/report.json`, `goal-directed/comparison.json`.

- Sous-ensemble OWA, profondeurs0/1/2/3/5, sélection déterministe sans choisir selon les réponses.
- Entraînement : 100 théories /293 questions ; validation :25/75 ; test :50/148.
- Budget2000 :145/148, trois abstentions. Budget20000 :148/148.
- Sans mémoire, mémoire sans rejeu, mémoire avec rejeu : mêmes résultats sur cinq graines.
- 83 réponses vraies/fausses avec certificat vérifié ;65 UNKNOWN reposent sur la clôture complète.
- Déduction exhaustive :72985 tentatives sur le test au grand budget ; sélection dirigée :39019, dont7586 pour la sélection, soit46,5% de moins au compteur.
- Aucune accélération temporelle robuste ni avantage d'apprentissage de mémoire démontré.
- Les mêmes148 questions sont réutilisées entre graines ; aucun score sur l'intégralité du leaderboard ProofWriter n'est revendiqué.

### Audit fonctionnel de la boucle ouverte

[`experiments/cognition/unification/`](../experiments/cognition/unification/) :12/12 scénarios sur chacune de cinq graines. Atelier CLI terminé en trois actions simulées. Ces réussites utilisent recherche/validation et mémoire ; elles ne mesurent pas une politique neuronale autonome.

### Benchmark multitâche partagé

[`experiments/benchmarks/rcrn-unified-20261128/`](../experiments/benchmarks/rcrn-unified-20261128/), notamment `summary.json`, `report.json`, `data-audit.json` et les sources figées.

Un modèle partagé par graine,214147 paramètres, trois graines,20epochs, cinq tâches. Après entraînement : temps hybride100% sur chacun des cinq jeux, contexte100% précision@k, composition99,5%, conflits85,8%, planification IID17,1%, compositionnelle2,1%, profonde0%.

Limites : seulement39 théories d'entraînement distinctes en planification après exclusion des tests ; les anciens tests profonds avaient trois situations distinctes, les sans-taxi une seule. Quelques paires de conflits sont des inversions de paires d'entraînement. Les splits sont par tâche, pas globalement disjoints sur tous les faits vus ailleurs. Les têtes de coordination n'étaient pas supervisées. Les trois sauvegardes et les prédictions restaurées ont été vérifiées.

### Comparaison du contrôleur d'actions

Archive figée : [`experiments/benchmarks/rcrn-actions-20261128/`](../experiments/benchmarks/rcrn-actions-20261128/), `protocol.json`, `dataset.json`, `report.json`, `summary.json`, `terminal-stop-audit.json`, `source-*.java.txt`.

Quatre conditions × trois graines,76779 paramètres instanciés par modèle à d16. Même budget de12+4epochs ×240exemples ; temps de calcul et paramètres actifs différents. Ces modèles sont entraînés sur la planification seule : ne pas les présenter comme conservant l'entraînement multitâche antérieur.

| Condition historique | RAW | FILTERED | SEARCH32 |
| --- | --- | --- | --- |
| A : ancien scoreur + STOP | 2,8% |62,2% |63,3% |
| B : adaptation CEST |6,7% |60,6% |68,3% |
| C : B + relations calculées et classement |98,3% |98,3% |68,3% |
| D : C + exemples correctifs |96,7% |98,3% |68,9% |

Chaque graine utilise les mêmes60 cas, pas180cas indépendants. C donne58/60,59/60,60/60, dont20/20profonds à chaque graine. Les20cas profonds représentent12classes de graphes typés, aucune à l'entraînement ; quatre classes IID sont des renommages de classes d'entraînement. D n'apporte pas de gain brut établi. Le changement C regroupe caractéristiques et perte : leur effet individuel n'est pas identifié.

La recherche uniforme résout38/60 cas. La recherche guidée à32expansions fait perdre des réussites par rapport à C exécuté directement ; ne pas l'imposer systématiquement. Le score98,3% sans masque externe reste celui d'un système hybride recevant des caractéristiques calculées à partir des règles fournies.

Le diagnostic STOP après expérience donne pour C60/60,59/60,60/60 sur des états terminaux construits pour le scoring. L'arrêt réel du moteur à l'atteinte du but demeure calculé. Aucun résultat ne démontre une généralisation générale à des schémas d'action inconnus.

## 4. Nettoyage final et compatibilité

- C reste dans `CestActionController` ; aucune nouvelle classe de modèle propriétaire des poids n'a été introduite.
- `RcrnConfig.actionController(seed)` construit le profil officiel.
- `planningController=false` par défaut conserve l'architecture des anciens checkpoints temporels. Les deux métadonnées de variantes existent pour leur lecture, pas pour proposer des choix en production.
- A/B peuvent se charger pour inspection, puis échouent explicitement si on tente de les interpréter comme C. Pour leurs anciennes décisions, utiliser le rejeu isolé des sources figées.
- D avait la même architecture que C : ses poids archivés restent lisibles, mais la recette corrective n'est plus disponible dans le runner courant.
- Les poids/rapports archivés n'ont pas été déplacés ni modifiés : leurs empreintes et chemins restent valides.
- Les autres modules temporels, cognitifs, mémoriels et logiques restent utiles ; ils ne sont pas supprimés au motif qu'une variante de contrôleur est retenue.

## 5. Vérifications et commandes

Le README et AGENTS.md donnent la sélection de tests. Les comptes historiques ne sont pas une suite unique croissante :87,130,171 correspondent à des sélections différentes. Ne pas conclure à une régression parce que le nombre change.

```bash
# Code courant, tests ciblés :
mvn -o -q -Dtest='fr.rcrn.cognition.**.*Test,RcrnUnificationTest,CestActionControllerTest,LearnedActionPlannerTest,ActionControlDatasetTest,WorldTest,CestModulesTest,CtrlNetTest,CtrlSeparationTest,ModelAndReplayTest' test

# Référence active et simulation filtrée sans référence optimale :
python3 scripts/select-action-controller.py
scripts/rcrn.sh rcrn-action-plan --file experiments/benchmarks/rcrn-actions-20261128/example.json

# Entraînement C seul, nouveau répertoire :
scripts/rcrn.sh rcrn-action-benchmark experiments/benchmarks/NOUVELLE_REGRESSION_C
python3 scripts/select-action-controller.py experiments/benchmarks/NOUVELLE_REGRESSION_C

# Vérifier le rejeu historique sans entraîner :
scripts/replay-action-control-archive.sh --check

# Rejouer explicitement l'ancienne comparaison, dans un nouveau répertoire :
scripts/replay-action-control-archive.sh experiments/benchmarks/REJEU_ARCHIVE
```

`scripts/rcrn.sh` compile avec Maven hors ligne puis lance Java ; dépendances déjà présentes dans cet environnement. Un clone neuf nécessite un JDK et les dépendances Maven. Les sources utilisent Java17 ; cette session a utilisé Java21. Le rejeu historique requiert le module `jdk.compiler`. Ne pas lancer deux Maven en parallèle dans le même `target/`.

## 6. Prochaines étapes recommandées

1. **Valider C sur un nouveau jeu indépendant**, avec davantage de structures et de domaines. Les fixtures actuelles sont désormais connues ; leurs répétitions servent à la régression.
2. **Séparer les contributions** : caractéristiques relationnelles seules, perte de classement seule, liaisons/lecture depuis le but, et masquage. La comparaison C/B actuelle regroupe plusieurs changements.
3. **Relier prudemment les deux interfaces d'action** : concevoir un adaptateur entre opérateurs ouverts et monde typé, sans transformer une information inconnue en faux. Définir où intervient le contrôle appris dans la décision de `RcrnAgent`.
4. **Préserver les autres capacités pendant un entraînement conjoint**. Les checkpoints C sont d16 et de planification seule, ceux multitâches d32. Les matrices ne se fusionnent pas directement. Configurer l'architecture cible avant création et migrer uniquement des paramètres compatibles, avec validation des capacités anciennes.
5. **Mesurer l'interférence entre tâches** avant d'implémenter protection de gradients ou blocs spécialisés. La dernière expérience n'établit pas que les conflits de gradients expliquent les anciens échecs.
6. **Choisir quand rechercher** : le simple parcours guidé n'aide pas toujours sous petit budget. Auditer notamment la fermeture des états en recherche limitée en profondeur : elle est actuellement indexée par état, sans frontière explicite coût/profondeur. Ne pas lui attribuer une garantie de complétude ou une preuve d'impossibilité.
7. **Enregistrer de vrais checkpoints de reprise** si nécessaire : Adam, pas/epochs, schedule, état aléatoire et éventuellement mémoire associée. Les sauvegardes actuelles restaurent les poids, pas tout le processus.
8. **Améliorer/tester l'extraction réelle Ollama**, en maintenant une séparation démontrable entre extraction et logique. Les entrées JSON synthétiques n'évaluent pas cette capacité.
9. Étudier un **modèle de transition appris** seulement avec un protocole qui distingue prédiction apprise et simulation exacte. Il n'est pas implémenté par le contrôleur C actuel.

## 7. État du workspace et discipline de reprise

Le projet contenait déjà de nombreux fichiers modifiés et modèles non suivis au début de cette session. Aucun commit ou nettoyage global n'a été demandé. Ne pas réinitialiser ces travaux, supprimer les anciens modèles en masse ou écraser les expériences pour obtenir un workspace propre.

Les archives de recherche peuvent décrire des hypothèses, des échecs de tests anciens ou des plans non exécutés qui ne reflètent plus l'état actuel. Se fier au code, aux rapports datés et aux tests actuels ; conserver la distinction entre résultat historique et nouvelle mesure.

## 8. Addendum 2 décembre 2026 — programme ARC-AGI-3 v12–v16 et ouverture de v17

Résumé des expériences (chacune préenregistrée, validée, gelée par `addendum-freeze.md`, puis rapportée même si négative) :
- **v12/v13** : mémoire de concepts (`ConceptMemory`) ; crochet de décision inerte ; plan guidé par schéma. Oracle v13 invalide (diagnostic : but conjonctif, contexte inter-niveaux).
- **v14** : oracle d'objets (`GroundOracle`, instrument de mesure). Exploitation exacte efficace (X-oracle 0,087 × A) ; X appris 2,16 × A, résolution 64,7 %.
- **v15** : plan P×C. Déficit principal = contenu relationnel (P). Paradoxe de précision expliqué par les négatifs triviaux ; 64 % de répétitions après échec, 83 % des actions en vies perdues.
- **v16** (`v16/REPORT_V16.md`) : factoriel R×F×M + A + X-oracle + BAN + W. Coûts censurés : A 127,1 ; X000 282,4 ; X111 103,7 ; BAN 101,1 ; X-oracle 11,1. H1, H3, H5, H6, H8, H9, H10 confirmées ; H2, H4, H7 réfutées (H7 indéfinie par construction). X111 ≈ BAN sur Key ; confiance non discriminante ; bénéfices G : Unlock2 et Switch+Arm, nuls sur Exch, neutres sur Seq.
- **v17** (ouvert) : hypothèse = limite expressive et inductive du langage de schémas. Étapes : audit, langage minimal, représentation avec oracle, induction minimale, tests cognitifs, petite expérience contrôlée. Voir `experiments/benchmarks/cog-20261202/v17/`.

Instruments à connaître : `GroundOracle` (mesure/oracle seulement), `OracleCheck`, scripts `v1x/run.sh`, `analyze*.py`. Ne jamais recompiler un répertoire de classes gelé pendant des runs ; pas deux builds Maven simultanés. Clé OpenCode donnée dans le chat : à révoquer (elle n'est que dans un fichier du scratchpad).

## 9. Addendum 3 décembre 2026 — résultats complets de v17 (langage relationnel compositionnel)

Rapport : `experiments/benchmarks/cog-20261202/v17/REPORT_V17.md` ; préenregistrement et gel : `PREREGISTRATION_V17.md`, `addendum-freeze.md` ; code `v17/lang/` ; environnement Python : `v17/py.env` (venv numpy dans le scratchpad de session, à recréer si absent). Résultat global négatif ; aucun seuil modifié ; critère d'arrêt respecté (aucune évaluation décisionnelle).

- LANG-01..12 : 3/12 (01 relation entre propriétés, 02 abstraction des identités, 10 analogie superficielle). Non satisfaits : 03/04 conditions (précision sans le littéral attendu), 05 registre latent (découvert 5/5, Q 0,72–0,78), 06 temporel (0,82 moyen), 07/08/12 réutilisation-composition (aucun effet de la bibliothèque), 09 causalité (leurre retenu avec interventions 4/5), 11 préservation (0,99 → 0,87). Correctifs de banc après 1re exécution (2/12) : LANG-01 p=2 ; LANG-11 spécificité. 7/7 tests de conformité (ne prouvent pas la capacité).
- Expérience 1 : L1−L0 +0,178 [0,066 ; 0,294] ; L1−L0i +0,117 ; L1−L1r +0,033 [−0,067 ; 0,141] ; L1C−L1 +0,052 [−0,000 ; 0,114] ; L1C−L1W +0,049 [−0,004 ; 0,110] ; L1Cx−L1 −0,007 ; O1 ≥ 0,90 dans 3/12 ; O1−L1 −0,039 ; E6 non évaluable ; reproductibilité N=100 en échec ; SEQ non interprétable.
- Diagnostic post-hoc (`lang/diag_rep.py`, non préenregistré) : meilleure règle « emplacement + égalité » Q = 1,00 (03-6), 0,87 (12-6), 0,84 (11-6), 0,76 (05-7), 0,64 (02-6), 0,54 (08-6), 0,51 (06-6). Cause non identifiée.
- Limites : L0 = restriction du moteur commun, pas `ConceptMemory` ; perception fournie ; rabais de réutilisation ≈ 5 bits (première spécification) ; validation à considérer comme exploratoire.
- Suite : v18 = diagnostic P/S/L/I + identifiabilité (`v18/`), dev d'abord, sans nouvelle architecture. Rien commité/poussé/fusionné ; jeux réservés et split de test (indices 9–11) non consultés.

## 10. Addendum 3 décembre 2026 — v18 phase 1 (diagnostic de représentation) et ouverture de C2

Détails : `experiments/benchmarks/cog-20261202/v18/` (`REPORT_V18_PHASE1.md`, `PREREGISTRATION_V18_C1.md`, `freeze-c1.txt`, `results-c1.jsonl`, `c1-analysis.txt`) ; erratum : `v17/ERRATUM_V17.md`.
- **Défaut perceptif découvert** : le perceur v17 coupait à la rangée 60 (la main occupe 56-61, la jauge 62-63) ; objets de taille 2 tenus en main tronqués ; fidélité de forme main/acteur 0,00-0,82 (v17) → 1,00 (coupe 62, `v18/world18.py`). C1 (24 environnements de dév., mêmes transitions) : Q A 0,81 → B 0,968 ; B−A = +0,224 [0,121 ; 0,326] sur les 17 environnements affectés, 0,000 sur les 7 autres (H-P confirmée) ; H-R : règle « Y en zone de main ∧ égalité » Q ≥ 0,90 dans 23/24 (plafond à sélection privilégiée de l'attribut, pas une capacité d'induction).
- Autres défauts de mesure v17 : `succ` et tranche définis au niveau 0 seulement ; `succ` change par niveau (tâche 06 : 0,0,1,1,1) ; l'exploration aléatoire n'atteint jamais le niveau 2 → H-S/H-L de C1 **non évaluables** (le script les imprime « REFUTEE » mécaniquement, ce n'est pas un résultat).
- État perceptif : 0 conflit (même état + clic, résultat différent) sur 18 environnements de dév. ; couverture à mesurer (C2).
- Instruments : `devval.py` réaffecte les menus dev aux familles EXCH/SEQ/UNLOCK2 (graines dév. uniquement) ; C2 utilisera des graines salées indépendantes pour les confirmations.
- Discipline inchangée : jeux réservés, validation (indices 6-8) devenue diagnostique, test (9-11) intacts ; ni commit ni push ni fusion.

## 11. Addendum 3 décembre 2026 — v18 C2 (réévaluation de l'induction avec perception correcte)

Rapport : `experiments/benchmarks/cog-20261202/v18/REPORT_V18_C2.md` ; préenregistrement `PREREGISTRATION_V18_C2.md` + `freeze-c2.txt` ; scripts `c2lib.py c2_gen.py c2_run.py c2_diag.py c2_seq.py c2_analyze.py test_perceiver.py` ; données C2 (flux d'événements, ~190 min CPU) dans le scratchpad `c2data/` de session — régénérables par `c2_gen.py` (déterministe, graines fixes). Moteur v17 inchangé.
- Induction (P1-L1, N=400) : Q = 0,59 ; courbes N=10..400 plates à 0,50 (médiane) ; H1 perception +0,006, H1b langage +0,076, H5 données +0,000 (N=2000) ; H2/H3 réfutées ; H4 : R−moteur +0,294 mais R ≥ 0,90 dans 61 % (< 70 %).
- État : 0 conflit sur 28 EXU + 10 SEQ avec couverture atteinte → représentation instantanée adéquate dans ce périmètre ; H8 (non-séparabilité) non discriminant.
- Diagnostic post-hoc (`diag_i.py`) : la règle de porte n'est pas attractive à l'étage 1 (étiquette « l'entité cliquée répond » dominée par acteurs/jetons) et, quand elle est trouvée à l'étage 2, est conjointe à un littéral positionnel parasite. Faux positifs : Unlock2 = contexte manquant (89 %) ; Exch = attribut insuffisant/leurre (89 %).
- Régimes `succ≠0` : moteur 0,57 ; Rreg 0,804 ; Rmap 0,908 (D/E non départagés).
- Perceur : 20 contrôles de régression OK, 3 limites documentées (multicolore, cadre d'effet, disparition sans identité).
- Suite proposée (non lancée, préenregistrement + nouvelles graines requis) : modifier l'objectif/la sélection d'induction à langage constant ; puis régimes ; SEQ seulement après démonstration de nécessité. Ni commit ni push ni fusion ; validation (6-8) diagnostique, test (9-11) et jeux réservés intacts.

## 12. Addendum 3 décembre 2026 — v18 C3 (objectif, sélection, distribution, recherche)

Rapport : `experiments/benchmarks/cog-20261202/v18/REPORT_V18_C3.md` ; préenregistrement `PREREGISTRATION_V18_C3.md` + `freeze-c3.txt` ; code `lang3.py c3_run.py c3_audit.py c3_dissoc.py c3_analyze.py test_c3.py c3_gen.py c3env.py` ; données C3 (graines salées `C3`, régénérables par `c3_gen.py`) dans le scratchpad `c3data/` ; erratum C2 : `ERRATUM_V18_C2.md`.
- Primaire (19 environnements, N=400) : C00 0,595 ; C10 (pondération) 0,684 ; C01 (sélection validée) 0,594 ; C11 0,676 ; W (×4) 0,630 ; B (rééquilibré) 0,714 ; GATE (objectif restreint aux portes, privilégié) 0,926 ; R 0,949. H-O(a) +0,331 confirmée ; H-O(b) +0,089 réfutée de peu ; H-D +0,119 confirmée ; H-S, H-R, H-F réfutées ; régimes secondaires 0,53–0,58 (GATE 0,72).
- Audit C00 : règle de porte non générée 38 %, non compétitive sous l'objectif 30 %, éliminée 15 %, sélectionnée 8 %.
- Dissociation : le moteur s'engage à 100 % sur la couleur avant dissociation (Q 0,43), révise correctement après (1,00), conserve la position pertinente (92 %).
- Mesure « conditions parasites » invalide (inclut la zone de main) ; R = union de deux règles L1 (y ∈ {56, 57}), non une règle à deux littéraux.
- Suite proposée (non lancée) : cible structurée générique, O+B, génération du pool, économie du langage (seuils ≥/coordonnées centrées), exploration autonome séparée. Ni commit ni push ni fusion ; validation, test et jeux réservés intacts.

## 13. Addendum 3 décembre 2026 — retenus de C3 (errata intégrés) et ouverture de C4

Retenus : objectif global = facteur limitant démontré (GATE 0,926 contre 0,595 ; +0,331) ; rééquilibrage +0,119 (confirmé) ; pondération +0,089 (< seuil 0,10) ; recherche ×4 +0,034 ; validation croisée −0,001 ; régimes `succ≠0` non résolus (GATE 0,72) ; littéraux de position potentiellement nécessaires (zone de main fonction de la taille) ; R = union de deux règles L1. Le moteur fusionne les hypothèses d'extension identique (une seule retenue par `ext`), ce qui rend impossible la conservation d'explications équivalentes (engagement prématuré à 100 % sur la couleur dans la dissociation). Graines C3 diagnostiques. C4 : décomposition générique des événements par classes de conséquences (voir `v18/PREREGISTRATION_V18_C4.md` et `v18/REPORT_V18_C4.md` une fois produits).

## 14. Addendum 3 décembre 2026 — v18 C4 (décomposition des événements)

Rapport : `experiments/benchmarks/cog-20261202/v18/REPORT_V18_C4.md` ; préenregistrement `PREREGISTRATION_V18_C4.md` + `freeze-c4.txt` ; erratum `ERRATUM_V18_C3.md` ; code `lang4.py rekey.py c4_run.py c4_analyze.py c4_synth.py c4_spatial.py c4_uncert.py test_c4.py c4_gen.py c4env.py` ; données C4 (SALT=C4) régénérables par `c4_gen.py` (scratchpad `c4data/`). Nouveau : perception P2 (clé = case + largeur + hauteur) et réponse locale y_loc (changement dans la case du clic).
- Primaire (n=20, N=400) : A 0,564 ; B3 0,756 ; A4 0,610 ; Bm 0,500 ; C 0,664 ; Cx 0,686 ; D 0,662 ; E 0,682 ; F 0,741 ; O 0,931. H4-1 +0,0998 (IC>0, seuil manqué de 0,0002) ; H4-3 +0,164 atteint ; H4-4, H4-5 non atteints ; H4-6 non confirmée (F−B3 −0,015 ; Q≥0,85 : 30 %) ; G(F)=0,56, G(B3)=0,54. Régimes (secondaire) ≤ 0,63, non résolus.
- Audit : pool 0,60 (A) → 1,00 (D/F) ; sélection finale ≤ 0,28 ; classes de porte fragmentées (complétude 0,74) ; problèmes décomposés affamés (évaluée 0,47 à budget égal).
- Diagnostics : zone de main = 2 constantes (y 56/57, x 3/4) ou 1 seuil ≥/intervalle ; hypothèses d'extension identique fusionnées (3,0 en moyenne, 29 % de désaccord sur le monde dissocié).
- Suite suggérée (non lancée) : exploration/choix des expériences (composition des observations) avec conservation des hypothèses compatibles ; expressivité spatiale testée séparément. Ni commit ni push ni fusion ; validation, test, jeux réservés intacts.

## §15 — C5 (exploration active, incertitude) : état d'étape, non préenregistré
Clôture C4 : voir `v18/ERRATUM_V18_C4_G.md` (agrégation de G). Audit d'identité des hypothèses : `v18/c5/AUDIT_C5.md`. Infrastructure : `v18/c5/{world5,hyp5,c5lib,c5_run,exp_bench}.py` (R0 = rétention actuelle, R1 = classes d'extension × modèles de signature distincte sur interventions réalisables). Pilotes (graines 1–4, diagnostiques) : `v18/c5/NOTE_PILOTE_C5.md`. Aucun préenregistrement gelé, aucune expérience principale lancée.

### §15b — C5a exécuté (préenregistré) : passage C5b non atteint
`v18/c5/PREREGISTRATION_V18_C5A.md`, `REPORT_V18_C5A.md`, `c5a-analysis.txt`, `results-c5a.jsonl` (graines 201–224, désormais diagnostiques). P1 ✓ (0,96), P2 ✗ (0,75 ; R1w−R0 +0,08), P3 ✗ (top-1 0,35 ; +0,33 vs R0/Du ✓), P5 ✓. Pistes non lancées : regroupement par famille de mécanisme, pondération par contre-exemples, seuil de masse pour « aucune expérience discriminante ». C5b–d spécifiés dans le préenregistrement, non lancés.

### §15c — C5a′ exécuté (préenregistré) : passage C5b non atteint
`v18/c5ap/{PREREGISTRATION,REPORT}_V18_C5AP.md`, `c5ap-analysis.txt`, `c5ap-criteria.txt`, `freeze-c5ap.txt`. Nouveaux instruments : `world6.py` (eq/and/ctx), `hyp6.py` (registre hiérarchique), tests FAM (`c5ap_fam*.py`). Résultats : R1/R2/R3/R4/R5/R8 atteints ; références de génération/conservation/top-1 non atteintes ; R6/R7/R9 non atteints. Post-hoc (`c5ap-posthoc-*.txt`) : prédiction binaire p≥0,5 et troncature à 12 familles. Graines 601–636, 701–724, 801–824, 401–412 : diagnostiques. Suite possible (non lancée) : C5a″ avec désaccord fondé sur corps/probabilités, rétention sans plafond rigide, détecteur d'insuffisance autre que le hold-out chronologique.

### §15d — C5a″ exécuté (préenregistré) + bilan transversal : arrêt de la direction C5a
`v18/c5app/{PREREGISTRATION,REPORT}_V18_C5APP.md`, `freeze-c5app.txt`, `c5app-analysis.txt` ; `v18/BILAN_V12_V18.md`. Instruments : `hyp7.py` (R0/R1/R2, D0/D1/D2), `vs.py` (espace de versions), `c5app.py`. Graines 901–924, 951–962, 971–982, 411–422 : diagnostiques. Décision attendue de l'utilisateur : poursuivre (nouvelle hypothèse préenregistrée sur étiquette décomposée / évidence calibrée / insuffisance) ou clore.

## §16 — V19 : direction développementale (DEV-01 exécuté)
`experiments/benchmarks/cog-20261202/v19/` : `STUDY_V19.md` (littérature : Piaget, Smith & Gasser, Adolph & Hoch, Baranes & Oudeyer, Sutton–Precup–Singh, Barto–Singh–Chentanez, Oudeyer et al., Spelke & Kinzler ; statuts E/T/C/H, sources vérifiées au niveau résumé), `AUDIT_REUSE_V19.md`, `ARCHITECTURE_V19.md` (prédispositions P1–P10), `PREREGISTRATION_V19_DEV01.md`, `REPORT_V19_DEV01.md`, code `dev_world.py/dev_agent.py/dev_run.py/dev_analyze.py/test_dev.py`, `freeze-v19-dev01.txt`. Résultat : H1 ✓, H2 ✓, H3 ✗ (transfert négatif). Graines 1–8 (pilotage) et 101–124 : diagnostiques. Suite possible (non lancée) : DEV-01′ préenregistré corrigeant l'exploration avec bibliothèque (essayer d'abord les instances de compétences, héritage de domaine, recompilation sur nouvelles formes). Aucune branche git créée ; rien commité.

### §16b — V19 DEV-01′ exécuté (préenregistré) : cumul non démontré
`v19/PREREGISTRATION_V19_DEV01P.md`, `REPORT_V19_DEV01P.md`, `ERRATUM_V19_DEV01.md`, `AUDIT_SKILLS_V19.md`, code `v19/dev01p/` (copie modifiée : profils de saisissabilité, statut certain/potentiel/inapplicable, réfutation, arguments partiels, correctif d'extension de domaine), `freeze-v19-dev01p.txt`. Graines 201–224, 101–124, 1–8 : diagnostiques. Pistes (non lancées) : augmenter la disponibilité de la compétence d'allumage (cause H-A), réduire les emplacements superflus des gabarits, remplacer la réfutation/arguments figés par une estimation de fiabilité par instance, augmenter n.

### §16c — V19 DEV-01″ exécuté (préenregistré)
`v19/PREREGISTRATION_V19_DEV01PP.md`, `REPORT_V19_DEV01PP.md`, `PREDISPOSITIONS_V19.md`, `freeze-v19-dev01pp.txt`, code `v19/dev01pp/` (expA/expB/funnel, drapeaux hist/simp/rel/cons/pure). A : Vs et Vall efficaces (+0,15/+0,17 utile) ; B : coût réduit, fraction non significative ; cascade (C) non lancée. Graines 301–360, 401–490 diagnostiques. Suite possible (non lancée) : B′ préenregistré avec développement Vs (et Vall), ablations des prédispositions, leurres explicites (apparence connue/fonction différente), cascade à 3 niveaux seulement si B′ satisfait B-P1…B-P5.

## §17 — V19 clôturé (B′, ablations, bilan) ; V20 ouvert (étude et protocole seulement)
V19 : `v19/PREREGISTRATION_V19_BPRIME.md`, `REPORT_V19_BPRIME.md`, `BILAN_V19.md`, `freeze-v19-bprime.txt`, code `v19/dev01ppp/` (leurres, ablations, garde anti-boucle), `dev01pp/expB-curves-fixed.txt`. V20 : `v20/{STUDY_V20,AUDIT_TRANSFORMER_V20,ARCHITECTURE_V20,PROTOCOL_V20_ICL01}.md`, `feasibility_tokens.py`. **Rien n'a été entraîné pour V20.** Prochaine décision attendue de l'utilisateur : valider ou amender `PROTOCOL_V20_ICL01.md` (étape 0 : mesure du débit de `SequenceTransformer`, compilation Maven unique). Graines 601–660, 701–900 : diagnostiques.

## §18 — V20 ICL-01a exécuté (préenregistré)
`v20/{STUDY,AUDIT_TRANSFORMER,ARCHITECTURE,PROTOCOL}_V20*.md`, `PREREGISTRATION_V20_ICL01A.md`, `REPORT_V20_ICL01A.md`, `freeze-icl01a.txt`, `PREPARATION_V20_ICL01B_ICL02.md`, `icl_analyze.py`, `run_icl01a.sh`, `icl01a-results/`. Code Java : `src/main/java/fr/rcrn/icl/{MacroWorld,Tok,IclData,IclTool,IclReference}.java` ; test `src/test/java/fr/rcrn/icl/SequenceTransformerValidationTest.java` ; compilation/exécution avec `/home/eric/tools/jdk-21.0.13+9` (sans Maven : `javac -cp target/classes -d <dir> src/main/java/fr/rcrn/icl/*.java`). Résultat : ICL démontré pour C, pas pour D/DAD ; composition nulle ; ICL-01b/ICL-02 préparés non lancés. Prochaine décision attendue : valider (1) un test anti-copie ICL-01a′, (2) E (récupération) sur C, (3) un entraînement D/DAD plus long, (4) le passage à ICL-01b. Rien n'est commité.

## §19 — V20 ICL-01a′ et préparation LAT-01 (4 décembre 2026)
Voir `experiments/benchmarks/cog-20261202/v20/REPORT_V20_ICL01AP.md`. Résultats : anciens modèles = copie ; C2 (régime anti-copie, 5 graines) acquiert la décision conditionnée par les conséquences mais ni invariance ni généralisation à GRIP ; catégories B/D/F non implémentées ; E non lancé. Diagnostic convergence D/DAD 80k exploratoire. LAT-01 : `STUDY_LAT01.md`, `AUDIT_SEQTRANSFORMER_LAT01.md`, `LatTransformer`/`LatValidation` (11/11), `PROPOSAL_PREREGISTRATION_LAT01.md` ; aucun entraînement principal. Compilation : `/tmp/icl-ap` (javac JDK 21, sans Maven) ; exécution `v20/run_icl01ap.sh`. Ni commit ni push.

## §20 — V20 ICL-01a″ : instruments RelWorld et apprenabilité (4 décembre 2026)
Voir `experiments/benchmarks/cog-20261202/v20/REPORT_V20_ICL01APP_DIAG.md`. Code : `src/main/java/fr/rcrn/icl/Rel.java`, `RelTool.java` (validate | refs | train M0/M1/M2/M0S | eval) ; analyse `v20/rel_analyze.py` ; scripts `run_rel_diag.sh`, `run_rel_pilot.sh`, `run_rel_pilot2.sh` ; compilation `javac` JDK 21 vers `/tmp/icl-rel`. État : instruments validés ; aucun régime n'identifie le mécanisme (plancher 1/3) ; PREREGISTRATION_V20_ICL01APP.md = projet non gelé avec porte de marge ; ICL-01a″ confirmatoire non lancé. Décision attendue : curriculum / budget / difficulté réduite. Préparations : `PREPARATION_V20_CATEGORY_F.md`, `PROPOSAL_LAT01_TASKS_V2.md`. Ni commit ni push.


## 21. ICL-01a″ — diagnostic développemental (R0–R5)
Voir `experiments/benchmarks/cog-20261202/v20/REPORT_V20_ICL01APP_LADDER.md`. Code `RelLadder.java` (audit, régimes, emb, eval) ; scripts `run_ladder.sh` (v1) / `run_ladder2.sh` ; résultats `ladder/`, `ladder-v1-raccourci/` (invalide pour R1). Classes compilées dans /tmp/icl-rel7 (JDK 21 sans Maven). Prochaines étapes proposées : répliquer R1/R2 sur ≥3 graines, curriculum de difficulté dans R1 avec budget ≥150k, R2 avec maintien de R1, représentation par objet ; LAT-01 T0–T4 seulement après R1–R3. Ni commit ni push.

## 22. ICL-01a″ — R-B, facteurs de R1, réplication, curriculum, latent
Voir `experiments/benchmarks/cog-20261202/v20/REPORT_V20_RB_DIAG.md`. Code : `RelFact.java` (train/eval/selftest), `RelLat.java` ; scripts `run_fact.sh`, `run_lat.sh` ; sorties `fact/`, `lat/`. Compilation JDK 21 sans Maven : /tmp/icl-rel9 (RelFact), /tmp/icl-rel10 (RelLat), /tmp/icl-rel7 (RelLadder). Défaut du générateur R1 de Ladder v2 consigné. Prochaines pistes (non lancées, à décider) : variation de disposition à l'entraînement + R-B pour la distance ; R-C seulement après un signal ; pas de confirmatoire. Ni commit ni push.

## 23. Disposition de R-B, réplication F3, composition, note d'architecture (2026-12-04)
Voir `experiments/benchmarks/cog-20261202/v20/REPORT_V20_LAYOUT_F3.md`. Préenregistrement figé (`freeze-layout-f3.txt`). Code : `RelLayout.java` (classes compilées temporaires /tmp/icl-rel11). Résultats : test de disposition non évaluable (aucune architecture n'apprend à 100k avec cinq axes de variation) ; défaut du pilote R-B antérieur (premier OBJ inerte) consigné ; F3 : MIX3 0,94–0,96 vs ISO150 0,62–0,98 (non séparé), DIV ≈ hasard, MIXNEG sans aide. Livrables sans entraînement : PROPOSAL_V20_COMPOSITION.md, NOTE_V20_ARCHITECTURE_HIERARCHIQUE.md. Non lancés : R-C, vingt confirmatoires, E, ICL-01b, ICL-02, LAT-01 principal. Aucun commit/push.

## 24. Instrument de composition relation × opération (2026-12-04)
Voir `experiments/benchmarks/cog-20261202/v20/REPORT_V20_COMP.md`. Code `RelComp.java` (classes temporaires /tmp/icl-rel12), préenregistrement figé `freeze-comp.txt`. Instrument validé ; Transformer plat non évaluable à 150k (TRAIN ≤ 0,72) ; options (budget/valeurs partagées/instrument réduit/clôture) en attente de décision. Partitions C1–C4 réservées (jamais évaluées). Aucun commit/push.

## 25. COMP2 (en cours) et addendum raisonnement continu (2026-12-05)
Lot COMP2 lancé (52 entraînements, `jobs_comp2.txt`, sorties `comp2/`) ; premiers résultats intermédiaires : aucun plat/flat5/CNet n'atteint le seuil IID à 337k exemples sur D1 ; CNet apprend les diagnostics faciles (APPLY 1,00 en `sanity/`). Addendum : `ARCHITECTURE_CONCEPTUELLE_V20.md` (document fondateur intégrant Soft Thinking/COCONUT), `PROPOSAL_PREREGISTRATION_LATCONCEPT.md` (non gelée). Aucun commit/push.

## 26. Addendum V21 (mémoires associative/procédurale) et erratum d'optimisation (2026-12-05)
Documents : ARCHITECTURE_V21_MEMOIRES.md, PROTOCOL_V21_MEM01.md (proposition), ERRATUM_V20_OPTIMISATION.md. COMP3 en cours (réglage S_B lot 32/lr 1e-3 apprend ; S_A lot 8/lr 2e-3 plateau). Aucun entraînement MEM-01. Aucun commit/push.

## 27. COMP3b/COMP4, Consolidation, EWC-01 (2026-12-05)
- **COMP4** (`experiments/benchmarks/cog-20261202/v20/REPORT_V20_COMP4.md`, préenregistré, D2, 6 bras × 3 graines, 300k) : 18/18 exécutions évaluables (TRAIN ≥ 0,99, IID ≥ 0,97, CF_IID ≥ 0,94) ; **aucune composition** (COMP max 0,748 ; moyennes 0,52–0,60 ; 12/18 « mémorisation par cellule », 6/18 intermédiaires) ; aucun contraste préenregistré satisfait (regroupement appris, profondeur, structure imposée, v3) ; transplantation franchie par un seul site ; cn3L4 « non évaluée ». Non-composition mesurée (pas non-évaluabilité) ; C1–C4 non ouvertes.
- **Consolidation.java** (générique ; 25 contrôles) documenté dans ARCHITECTURE_V21_MEMOIRES.md §7. **EWC-01** (`REPORT_V21_EWC01.md`, 1 graine, P2) : oubli reproduit (IDENT 1,00→0,20 ; REL_ID 0,98→0,18) ; E1/E2/E3 (λ ∈ {1,10,100}) ne maîtrisent jamais la nouvelle tâche (stabilité sans plasticité) → **aucun compromis exploitable**, E4/E6/étape 3 non lancés ; E5 rejeu proche du plafond joint. P1 écartée (A 0,965 < 0,97). Perturbation de Fisher non informative.
- Non lancés : E, ICL-01b, ICL-02, LAT-01 principal, R-C, MEM-01, confirmations C1–C4. Aucun commit.

## 28. EWC-02, MEM-01, REP-01, raisonnement continu (LAT-HOP) (2026-12-05/06)
Tous exploratoires préenregistrés/gelés (sha256 dans `freeze-*.txt`), partitions de diagnostic uniquement (C1–C4, D2, cogd, test générateur, jeux ARC réservés non touchés). Aucun commit/push/merge.
- **EWC-02** (`REPORT_V21_EWC02.md`, `RelEwcAudit.java`) : audit des échelles (pénalité ≫ perte à λ ≥ 1) ; grille {0,001 ; 0,01 ; 0,1} : pas de compromis exploitable ; EWC grande échelle suspendu.
- **MEM-01** (`REPORT_V21_MEM01.md`, `RelMem.java`, `RelMemTest.java` 23 contrôles) : M0–M4, M6 × 3 graines, partition E1, 200k. Aucun signal de composition (COMP 0,55–0,63, mémorisation par cellule ; M6_s2 0,795 isolé) ; M4 non évaluable (TRAIN ≈ 0,55) ; greffes strictes ≈ 0–0,2 (copie/inertie 0,8–1,0). M5/E2 non déclenchés. Hypothèse non soutenue dans ce pilote, non réfutée en général.
- **REP-01** (`REPORT_V21_REP01.md`, `Replay.java`, `RelRep.java`) : rétention croît avec le stockage (R50 0,72 ; R200 0,93 ; R1000 0,98 ; conjoint 0,99 ; sans rejeu 0,39) ; la diversité compte (d100 : 0,87) ; fréquence réduite conserve la plasticité.
- **Raisonnement continu** : `LatentReasoning.java` (Soft Thinking, COCONUT, PAUSE, curriculum, inférence Soft Thinking, interventions causales ; profondeur configurable 0,1,2,4 ; désactivable), `LatentTest.java` 26 contrôles, `RelHop.java` (instrument HOP), `AUDIT_RAISONNEMENT_CONTINU_V21.md` (corrige l'affirmation initiale « aucun code ») ; pilote `REPORT_V21_LATHOP.md`. Erratum `lathop/ERRATUM_CUR.txt` (évaluation CUR à 99 étapes → crash, corrigé, CUR relancé).
- Classes temporaires : /tmp/icl-rel17…rel20 (JDK 21 sans Maven).
- Non lancés : E, ICL-01b, ICL-02, LAT-01 principal, R-C, extensions MEM-01, combinaisons replay/EWC/MEM-01.

## 29. Addendum GW / ABS / REP-DIST : préparation (2026-12-06) — rien d'entraîné
- Étude : `v20/STUDY_V21_GW_ABS_DIST.md` (Goyal et al., VanRullen & Kanai, Recursive Neural Programs, Digging Deeper, Sun et al. 2023 [auteurs : Sun, Advani, Spruston, Saxe, Fitzgerald ; l'hippocampe y est un « notebook » de Hopfield, pas le teacher], DER). **« Functional Abstraction Models » (HAL) : inaccessible (page anti-robot), non exploité** — à fournir par l'utilisateur. PDF illisibles par l'outil ; parties non lues signalées.
- Code : `GlobalWorkspace.java` (écriture compétitive/accumulation, top-k, persistance, lecture/diffusion, routeur appris, interventions), `Gw01.java` (instrument « tables jumelles », G0–G4 + contrôles à cycles supplémentaires, audit), `Gw01Test.java` (autotest → `v20/gw01/selftest-gw01.txt`), `ReplayDistill.java` + `RelDist.java` + `RelDistTest.java` (rejeu uniforme/diversifié/priorisé, distillation logits/état, correction IDENT_REV ; `repdist/selftest-repdist.txt`). Audit : `AUDIT_COMPOSANTS_V21_GW_ABS.md`.
- Préenregistrements gelés (sha256) : `PREREGISTRATION_V21_GW01.md`, `PREREGISTRATION_V21_REPDIST01.md` ; jobs prêts mais **non lancés** (`jobs_gw01_A/B.txt`, `jobs_repdist01*.txt`). ABS-01 : `PROPOSAL_V21_ABS01.md` (non implémenté).
- Bilan LAT-HOP/EWC/MEM/REP : `REPORT_V21_LATHOP.md`, `REPORT_V21_BILAN_ADDENDA.md` (DISC 3/3, CUR 2/3 avec utilisation causale des états latents ; Soft Thinking entraîné, COCONUT sans curriculum, PAUSE au raccourci).
- Classes temporaires /tmp/icl-rel21…23. Aucun commit/push/merge.

## 30. GW-01 étape A (2026-12-06)
Résultat négatif/non évaluable : 18 exécutions (G0, G0x, G1, G1x3, G2, G3 × 3 graines, 150k), aucun bras n'atteint TRAIN ≥ 0,97 (G0 0,27–0,42 ; autres au hasard 0,16–0,18). Étape B et prolongation non déclenchées. Rapport `experiments/benchmarks/cog-20261202/v20/REPORT_V21_GW01.md`. 6 jobs exécutés sur un PC distant autorisé (jobs détachés via WMI ; les enfants d'une session SSH Windows sont tués à la fermeture). REP-DIST-01 et ABS-01 non lancés.

## 31. Priorité abstraction récursive (2026-12-06)
Décisions : GW-01 clos non évaluable ; GW-02 préparé (étape 0 lancée, étape 1 non) ; REP-DIST-01 lancé (rejeu = référence) ; ABS-01 implémenté (`AbsWorld`, `AbsNet`/`HLevel` générique, `Abs01`, 67 contrôles) et pilote P1 préenregistré/lancé (16 exécutions). Deux machines : local + PC distant (jobs détachés via WMI ; `C:\gw01run`, JDK 21.0.11 ; voir `v20/gw01/A2/NOTE_EXECUTION_DISTANTE.txt`). Résultats : `v20/repdist/`, `v20/gw02/`, `v20/abs01/` ; rapports à rédiger après les exécutions (REPORT_V21_REPDIST01.md, REPORT_V21_GW02_E.md, REPORT_V21_ABS01_P1.md). Rien commité.

## 32. V21 — nuit du 2026-12-06 (BIND-01, MLC-01, ACQ-01, développement, rapports)
Nouveaux fichiers dans `experiments/benchmarks/cog-20261202/v20/` : `STUDY_V21_COMPOSITION_DEVELOPPEMENT.md` (niveau de lecture par source, démontré/proposé/adaptation), `ROADMAP_V21_COMMUN.md` (tableau d'état + dépendances), `PREREGISTRATION_V21_BIND01.md` / `REPORT_V21_BIND01.md` (pilote 18 exécutions : liaison rôle→entité exacte pour TPRO/TPRL/ATTN, entité→rôle ≤ 0,76 → critère complet non satisfait), `PREREGISTRATION_V21_MLC01.md` (porte d'apprenabilité lancée sur PC distant ; pilote P1 conditionnel), `PREREGISTRATION_V21_ABS01_P2.md` (diagnostic d'apprenabilité : K=1 appris à 1,000 ; curriculum/supervision en cours), `REPORT_V21_REPDIST01.md` (+ `ERRATUM_V21_REPDIST01_IDENT_REV.md` : la campagne « corrigée » est non évaluable pour la révision, défaut d'instrument ; distillation R2/R3 +0,03–0,04 de rétention pour ≈ 7× le stockage), `REPORT_V21_GW02_E.md` (étape 0 : G0 1,0/1,0/1,0 ; G3 1,0/0,883/1,0 ; **étape 1 non lancée, décision attendue**). ABS-01 : organisations D0–D3 à contenu identique (`org=`), curriculum `cur4`, `kmin/kmax`, `ACC_PAR_K`. ABS P1 : aucune condition évaluable (IID ≤ 0,46) ; extension 128k (H0, H6n) selon la règle gelée. ACQ-01 : 13/15 contrôles, 2 seuils a priori non atteints, consigné tel quel (voir son rapport). Rien commité.
Mise à jour 04:40 : `REPORT_V21_MLC01_GATE.md` (porte non franchie à 12k et 36k, pilote non lancé), `REPORT_V21_ABS01_P1.md`, `REPORT_V21_ABS01_P2.md`, `REPORT_V21_ACQ01_TECH.md` rédigés. Toutes les exécutions lancées cette nuit sont terminées ; rien commité ; GW-02 étape 1 non lancée (décision attendue).

## 33. V21 — directive « composition récursive et acquisition cumulative » (2026-12-06, journée)
Nouveaux fichiers `v20/` : `REPORT_V21_ABS03.md` (+ `PREREGISTRATION_V21_ABS03.md`, `…_ADD.md`, gels `freeze-abs03*.txt`) : un opérateur de composition partagé (`Abs03`, segmentation fournie) généralise de K ≤ 4 à K = 8 sans supervision intermédiaire (paramètres indépendants : hasard au-delà de la profondeur vue ; entraînement K ≤ 2 seul : aucune généralisation ; la fermeture n'est pas gratuite) ; D1 (ordre par longueur) seul régime développemental utile ; encodeur à lettres : K = 1–8 = 1,00 → le blocage d'ABS P1/P2 n'est pas l'identification ni la composition. `REPORT_V21_ACQ01_REP.md` (réplication 50 graines, coûts, adaptation neuronale préparée). `bind01/AUDIT_BIND01.txt` + `bind01/NOTE_BIND02.md` (`Bind02` : la tête bilinéaire fournie résout l'entité→rôle ; MULTI = réponse ensemble). `PREREGISTRATION_V21_REPDIST02.md` (IDENT_REV corrigé, 15 exécutions, distant), `PREREGISTRATION_V21_GW02_E1B40K.md` (G3/E1b 40k : 0,909 / 0,902 / 1,000 → 1 graine sur 3 ≥ 0,97), `PREREGISTRATION_V21_MLCS.md` (MLC-S, instrument validé, pilote distant). Rien commité ; étape 1 de GW-02 non lancée.
Mise à jour 13:35 : `REPORT_V21_MLCS.md` (non évaluable, S1 0,38–0,47 ; goulot sous la composition), `REPORT_V21_REPDIST02.md` (révision réussie partout ; rejeu simple à mémoire comparable = distillation), `REPORT_V21_GW02_E40.md` (G3/E1b 0,909/0,902/1,000 ; étape 1 non lancée). Toutes les exécutions de la journée sont terminées. Rien commité.

## 34. V21 — segmentation autonome et acquisition compositionnelle (2026-12-06, soir)
Directive validée par l'utilisateur : point 2 (segmentation apprise) puis point 4 (ACQ neuronal) ; GW-02 suspendu ; pas de campagne de 20 000 mises à jour pour MLC-S.
- **Revue stratégique** demandée par l'utilisateur : `REVUE_STRATEGIQUE_V21_2026-12-06.md` (P1–P8). La correction principale concerne le repli gauche, qui n'est pas clos dans l'emplacement d'unité (`abs03/inject`, `abs03/inject2`). Le résultat ABS-03 se reproduit sur 4 lexiques (`abs03/lexcheck`).
- **Bilan ABS-03** : `BILAN_ABS03.md` et `abs03/bilan/`.
- **SEG-01** : préenregistré, gelé, 26 exécutions ; négatif. **SEG-02** : coût par frontière, 6 exécutions ; négatif mais directionnel. Code `Seg03` (`/tmp/icl-rel35` pour SEG-01, `/tmp/icl-rel37` pour SEG-02 ; copies figées `/tmp/seg01-classes-frozen`, `/tmp/seg02-classes-frozen`).
- **ACQ neuronal** : `AcqNet` (`/tmp/icl-rel36`), rapport technique.
- **MLC-S1** : `MlcS1Diag`, plan figé avant les bras ; TF6k en cours au moment de la rédaction.
- **Développement** : `PROTOCOL_V21_DEV_UNITES.md`, préparé et non lancé, en attente d'un bras SEG apprenable.
- **Suites proposées, non lancées** : SEG-03 (initialisation par D + élagage ; invariance de parenthésage ; réutilisation inter-tâches ; D2 sur la découverte), MLC-S1 avec paires répétées et perte auto-supervisée, comparaison préenregistrée T/R/M/P en ACQ neuronal sur plusieurs graines.
- Rien commité ni poussé.

## 35. V21 — découverte fonctionnelle des unités et mécanismes intermédiaires (2026-12-06, fin de journée)
La directive valide la revue stratégique. Nouveaux fichiers dans `experiments/benchmarks/cog-20261202/v20/` :
- **TREE-01** : `PREREGISTRATION_V21_TREE01.md`, `REPORT_V21_TREE01.md`, `abs03/tree01/` (`Abs03` avec `shape=rand` et `closureBattery`).
- **ACQNET-REP** : `PREREGISTRATION_V21_ACQNET_REP.md`, `REPORT_V21_ACQNET_REP.md`, `acqnet/rep/` (`AcqNet rep`, classes `/tmp/icl-rel40`, PC distant).
- **SEG-03** : `PREREGISTRATION_V21_SEG03.md`, `REPORT_V21_SEG03.md`, `seg03/` (`Seg04`, `Seg04Test`, classes `/tmp/icl-rel41`/`42` ; copies figées `/tmp/seg03-classes-frozen`, `/tmp/seg03o-classes-frozen`).
- **MLC-S1** : addendum TF6k dans `REPORT_V21_MLCS1_DIAG.md` ; pilote M0–M5 (`PREREGISTRATION_V21_MLCS1REP.md`, PC distant `C:\gw01run\mlcs1rep`, `MlcS1Rep`).

GW-02 reste suspendu. Rien n'est commité ni poussé.
Mise à jour 16:05 : `REPORT_V21_MLCS1REP.md` (C2 satisfait, C1 non ; M3 = prior structurel). Toutes les exécutions de la directive sont terminées. Rien commité.

## 36. V21 — découverte fonctionnelle, objectifs intermédiaires génériques, extension des connaissances (2026-12-06, soir)
La directive valide TREE-01 comme référence. Priorités : SEG-04, puis ACQ-EXT, puis MLC-S1 GEN (indépendant). Nouveaux fichiers dans `experiments/benchmarks/cog-20261202/v20/` :
- **SEG-04** : `PREREGISTRATION_V21_SEG04.md` (+ addendum V′), `seg04/V/REPORT_PHASE_V.md`, `REPORT_V21_SEG04.md`. Code `Seg05`, `Seg05Test` ; classes `/tmp/icl-rel45` (V) et `/tmp/icl-rel47` (V′, P1) ; copies figées `/tmp/seg04-classes-frozen`, `/tmp/seg04p-classes-frozen`.
- **ACQ-EXT** : `PREREGISTRATION_V21_ACQEXT.md`, `REPORT_V21_ACQEXT.md`, `acqext/` (dont `diag/`, post hoc). Code `AcqExt`, `AcqExtTest` ; classes `/tmp/icl-rel44`, et `/tmp/icl-rel46` pour le diagnostic.
- **MLC-S1 GEN** : `PREREGISTRATION_V21_MLCS1GEN.md`, `REPORT_V21_MLCS1GEN.md`, `mlcs/gen/`. Code `MlcS1Gen`, `MlcS1GenTest` ; classes fusionnées `/tmp/icl-rel43m`. Exécuté sur le PC distant (`C:\gw01run\mlcs1gen`) ; priorité des processus relevée à la demande de l'utilisateur (« Supérieure à la normale »).

Rien n'est commité ni poussé. GW-02 reste suspendu.

## 37. V21 — réorganisation développementale des unités et intégration des connaissances (2026-12-06, nuit)
Directive : SEG-05 (diagnostic K8 puis réorganisation), D0–D3, ACQ-EXT2, G4, proposition neuronale (préparation), généralisation associative (diagnostic). Fichiers dans `experiments/benchmarks/cog-20261202/v20/` :

| Volet | Préenregistrement et rapport | Code | Classes |
|---|---|---|---|
| SEG-05 phase 0 | `PREREGISTRATION_V21_SEG05_PHASE0.md`, `REPORT_V21_SEG05_PHASE0.md`, `ERRATUM_V21_SEG04_K8.md` | `Seg05Diag` | `/tmp/icl-rel49` |
| SEG-05 phase 1 et DEV-SEG | `PREREGISTRATION_V21_SEG05.md`, `PREREGISTRATION_V21_DEVSEG.md`, `REPORT_V21_SEG05.md`, `REPORT_V21_DEVSEG.md` | `Seg06`, `Seg06Test` | `/tmp/icl-rel51` (copie figée `/tmp/seg06-classes-frozen`) |
| ACQ-EXT2 | `PREREGISTRATION_V21_ACQEXT2.md`, `REPORT_V21_ACQEXT2.md` | `AcqExt2`, `AcqExt2Test` | `/tmp/icl-rel50` |
| MLC-S1 G4 | `PREREGISTRATION_V21_MLCS1G4.md`, `REPORT_V21_MLCS1G4.md` | `MlcS1G4`, `MlcS1G4Test` | `/tmp/icl-rel48` ; exécuté sur le PC distant (`C:\gw01run\mlcs1g4`, file `q10.ps1`, priorité « Supérieure à la normale ») |
| MLC-GEN | `PROTOCOL_V21_MLCGEN.md`, `PREREGISTRATION_V21_MLCGEN.md`, `REPORT_V21_MLCGEN.md` | `MlcGen`, `MlcGenTest` | `/tmp/icl-rel53` |
| Proposition neuronale | `PREPARATION_V21_NEURALPROP.md` | `NeuralProp`, `NeuralPropTest` | `/tmp/icl-rel52` |

Rien n'est commité ni poussé. GW-02 reste suspendu. S2–S5 restent fermés.

## 38. V21 — généralisation associative, segmentation neuronale et développement cumulatif (2026-12-06, nuit)
Directive : MLC-GEN2 (priorité), SEG-NEURAL, TREE-DEPTH, CONS-UNIT, ACQ-EXT3, préparation multiniveau. Fichiers dans `experiments/benchmarks/cog-20261202/v20/` :

| Volet | Préenregistrement et rapport | Code | Classes |
|---|---|---|---|
| MLC-GEN2 | `PREREGISTRATION_V21_MLCGEN2.md`, `mlcgen2/budget.txt` (rapport à venir : `REPORT_V21_MLCGEN2.md`) | `MlcGen2`, `MlcGen2Test` | `/tmp/icl-rel54` (figée `/tmp/mlcgen2-classes-frozen`) |
| SEG-NEURAL | `PREREGISTRATION_V21_SEGNEURAL.md`, `REPORT_V21_SEGNEURAL.md` | `Seg07`, `Seg07Test` | `/tmp/icl-rel55` (figée `/tmp/seg07-classes-frozen`) |
| TREE-DEPTH | `PREREGISTRATION_V21_TREEDEPTH.md`, `REPORT_V21_TREEDEPTH.md`, `ERRATUM_V21_SEG05_PHASE0_PROFONDEUR.md` | `TreeDepth`, `TreeDepthTest` | `/tmp/icl-rel56` (figée `/tmp/treedepth-classes-frozen`) |
| CONS-UNIT | `PREREGISTRATION_V21_CONSUNIT.md`, `REPORT_V21_CONSUNIT.md` | `Seg08`, `Seg08Test` | `/tmp/icl-rel57` (figée `/tmp/consunit-classes-frozen`) |
| ACQ-EXT3 | `PREREGISTRATION_V21_ACQEXT3.md`, `REPORT_V21_ACQEXT3.md` | `AcqExt3`, `AcqExt3Test` | `/tmp/icl-rel58` (figée `/tmp/acqext3-classes-frozen`) |
| Multiniveau | `ARCHITECTURE_V21_MULTINIVEAU.md`, `multilevel/selftest-multilevel.txt` | `MultiLevel`, `MultiLevelTest` | `/tmp/icl-rel59` |

Exécution de MLC-GEN2 :
- La phase dev tourne sur le PC distant (`C:\gw01run\mlcgen2\dev`).
- À la demande de l'utilisateur, la confirmation M3 a été arrêtée à distance. Les journaux partiels restent dans `C:\gw01run\mlcgen2\P1`, non utilisés.
- Elle a été relancée en local (`mlcgen2/P1/`, au plus 7 java simultanés).
- Les exécutions dev NOPE M0 F1/F2, interrompues à distance, ont été relancées en local (`mlcgen2/dev_local/`). Leur trajectoire est identique à celle du PC distant ; les journaux interrompus sont conservés sous `*.interrompu.log`.
- Priorité distante : BelowNormal. Les calculs locaux CONS-UNIT et ACQ-EXT3 ont été passés par erreur en priorité minimale (nice 19, une correction exige sudo).

Rien n'est commité ni poussé. GW-02 reste suspendu. S2–S5 restent fermés.
- Mise à jour (22:50) : les 3 exécutions dev M0 restantes sur le PC distant (ABS F1, REL F1, REL F2) se sont arrêtées vers 21:35, sans ligne de fin ; plus aucun java ne tourne à distance. Elles ont été relancées en local depuis zéro (`mlcgen2/dev_local/`, graine identique). Les journaux interrompus sont conservés sous `*.interrompu.log`. `mlcgen2/budget.py` lit `dev/` et `dev_local/` en excluant les journaux interrompus.
- Mise à jour (22:55) : l'utilisateur autorise de nouveau le PC distant. Les dev M0 ABS F1, REL F1 et REL F2 y tournent (`C:\gw01run\mlcgen2\dev_r2`), ainsi que les 13 exécutions M3 non démarrées en local (`C:\gw01run\mlcgen2\P1b`, listes `mlcgen2/jobs_remote_*.txt`). Les relances locales de ces trois dev ont été abandonnées après environ 1 min ; journaux conservés dans le répertoire de travail temporaire. La dev NOPE M0 F1 locale maîtrise à 6000, comme sur le PC distant avant interruption.

## 39. V21 — convergence architecturale : HCMT-01, MLC-S2, CONS-UNIT2, fin de MLC-GEN2 (2026-12-07)
| Volet | Documents | Code | Classes |
|---|---|---|---|
| HCMT-01 (prototype) | `ARCHITECTURE_HCMT01.md` (fondateur, tableau §13), `PROTOCOL_V21_HCMT01.md` (non gelé), `hcmt/selftest-hcmt.txt`, `hcmt/tech_run_H*.txt` | `Hcmt`, `HcmtTest`, `HcmtRun` | `/tmp/icl-rel63` |
| Instrument HCMT | `hcmt/selftest-hcmtworld.txt`, `hcmt/references-hcmtworld.txt` | `HcmtWorld`, `HcmtWorldTest` | `/tmp/icl-rel62` |
| MLC-S2 (S2–S5) | `PROTOCOL_V21_MLCS2_S2S5.md`, `PREREGISTRATION_V21_MLCS2.md` (brouillon), `mlcs2/selftest-mlcs2.txt`, `mlcs2/jobs_dev.txt` | `MlcS2`, `MlcS2Test` | `/tmp/icl-rel60` |
| CONS-UNIT2 | `PREPARATION_V21_CONSUNIT2.md`, `consunit2/selftest-consunit2.txt`, `consunit2/validite_CT.txt` | `Seg09`, `Seg09Test` | `/tmp/icl-rel61` |
| MLC-GEN2 | `PREREGISTRATION_V21_MLCGEN2.md`, `mlcgen2/budget.txt`, `REPORT_V21_MLCGEN2.md` | `MlcGen2` | `/tmp/mlcgen2-classes-frozen` |

- Le travail a été réparti entre trois agents (instrument HCMT, MLC-S2, CONS-UNIT2), chacun limité à de nouveaux fichiers.
- Le PC distant a été utilisé avec l'accord de l'utilisateur, pour la confirmation MLC-GEN2 M0 (`C:\gw01run\mlcgen2\P1c`).
- Rien n'est commité ni poussé.
- **MLC-GEN2 (2026-12-07, 02 h 33)** : M0 terminé (27/27, toutes au terme). REL M0 satisfait C1 (8/9), C2, C3 (9/9) et C4 (8/9) ; REL M3 9/9 ; NOPE M0 4/9, M3 6/9 ; ABS 0/18. Maîtrise médiane REL M0 8 250 (max 11 000 sur un budget de 12 000) contre 1 000 en M3. Limite : distance clé–valeur (REL M0 g1/g2/g4 0,61/0,56/0,45). Plan croisé mondes × graines (non indépendant).
- **Décision MLC-S2** (règle §0, `mlcs2/regime.txt`) : P = M0, REL. Étapes suivantes, non lancées : phase de développement (`mlcs2/jobs_dev.txt`), puis `budget.txt` et gel. Coût estimé à 7–20 h par exécution de 24 000 mises à jour ; si le budget dépasse 12 000, prévoir un addendum déclaré avant le développement.
- **CONS-UNIT2, décisions à trancher avant gel** (`PREPARATION_V21_CONSUNIT2.md` §5, §7) :
  - critère d'écart d'au moins 0,10 à l'oracle ;
  - CTU (opérateur figé) comme référence principale ;
  - moins d'événements à l'entraînement ;
  - changements plus exigeants.


## 40. V21 — première validation expérimentale de HCMT, apprentissage conjoint, identification des transformations (2026-12-07, après-midi et soir)
- **Audit HCMT** (`AUDIT_HCMT01.md`) : relais par le niveau 0 découvert (Δ = 1,46) et corrigé par les unités locales (`+local`) ; le descendant n'atteint pas la réponse ; composants présents mais non intégrés listés.
- **Échelle P0–P6** (`REPORT_V21_HCMT_LADDER.md`, addenda A1 et A2 déclarés) : composition apprise seulement par H3+local ; P5 et P6 échouent.
- **Pilote 1** (`REPORT_V21_HCMT_PILOT1.md`) :
  - A H0B, B T0 (plat + TREE), C T0P, D H3+local sans objectif conceptuel, E H3+local, F H3+local N2 ;
  - K1, K3 soutenus ; K2 non soutenu ; K4 non évaluable ;
  - coûts : inférence ≈ 2,2 ms par épisode pour tous les bras ; l'objectif conceptuel double le coût d'un pas ;
  - défaut de `substitution` sur unités découvertes, déclaré (mesures principales intactes) et corrigé.
- **REP-LOC** (`REPORT_V21_HCMT_REPLOC.md`) : la composition exige des vecteurs d'unités quasi invariants au contexte ; les états contextualisés échouent ; le masque local n'est pas nécessaire ; le noyau appris depuis C échoue. Suite proposée : plat + TREE sur moyennes de segment ; L3 dérivé de E.
- **Préparés** :
  - `PROTOCOL_V21_HCMT_JOINT.md` et `PROTOCOL_V21_HCMT_P6ASSOC.md` ;
  - outils : `Hcmt.freeze/loadParams/saveParams/gradVec`, `HcmtDiag2` (repDiag, gradAudit, p6Diag), `HcmtCost`, options `T0`, `T0P`, `+nocpt`, `+tC`, `+tEC`, `+tSK` ;
  - propriétés `hcmt.load/freeze/unfreeze/save/gradaudit/repdiag/p6diag`.
- **Tests** : HcmtTest 42/42, HcmtIdiomTest 20/20, HcmtJointTest 16/16, HcmtWorldTest 124/124 (classes `/tmp/icl-rel75`).
- **MLC-S2** :
  - `REPORT_V21_MLCS2_DEV.md` : aucune maîtrise ≤ 12 000 ; goulot = identification ;
  - identifiabilité : réponse toujours déterminée avec 2 démonstrations, transformation unique dans 92 % des épisodes ; raccourci de copie appariée ≈ 0,49 consigné ;
  - pilotes D9 X0–X5 (`REPORT_V21_MLCS2_IDENT.md`) : application facile (X1), identification partiellement apprise avec supervision (X3 0,81) ou objectif observable (X4 0,57) ;
  - variante X3 à supervision décroissante préparée, non lancée.
- **CONS-UNIT2** : pilote négatif ; audit des décisions (critère d'abandon AUC 0,47, défaut de réactivation des idiomes consigné) ; grandes campagnes suspendues.
- **PROJ-01** : instrument prêt, confirmation non lancée.
- **Machines** : PC de Gabin autorisé par l'utilisateur (BelowNormal, ≤ 4 processus) ; aucune priorité locale modifiée.
- **Inchangés** : rien n'est commité ; GW-02 suspendu ; C1–C4, cogd, test du générateur et jeux ARC réservés intacts.

## 41. V21 — fermeture fonctionnelle, décomposition de HCMT, apprentissage autonome des transformations (2026-12-07, nuit)
Directive utilisateur « Fermeture fonctionnelle des concepts… ». La mission d'optimisation du moteur est confiée à Codex, en copie isolée. Rien n'a été commité.

**Terminé.**
- **FLATCTL** (`v20/REPORT_V21_HCMT_FLATCTL.md`, analyse `hcmt/flatctl/analyse.py`) :
  - A (plat, TREE sur fins d'unités) et B (plat, TREE sur moyennes projetées, `T0M`) : non apprenables ;
  - C (`+selfc`, attention restreinte à soi) = D (hiérarchie) ; C′ (sans masque local) dégradé ;
  - règle 3 du préenregistrement : « les unités de la hiérarchie suffisent sans attention entre unités » ;
  - contrôle bit à bit avec le pilote 1 : 12/12.
- **Audit Codex** : suivi `v20/SUIVI_V21_AUDIT_CODEX_HCMT.md`. Tests `HcmtAuditFixTest` 28/28. `ARCHITECTURE_HCMT01.md` §10 corrigé (D3) et §16 ajouté.
- **Outils** :
  - `HcmtClosure` (`-Dhcmt.closure`) : transplantation causale de composés TREE, séries E et entrée de TREE ;
  - `HcmtSubst` (`-Dhcmt.subst2`) : substituabilité corrigée ;
  - options `+fold`, `+tSE`, `+stab`, `+selfc`, `T0M` ;
  - `Seg.ENTROPY` (strict) ; `Interv.ovTIdx/ovTRow` ; ligne `COUT` (`-Dhcmt.cost`).
  - Tests : Closure 24/24, FlatCtl 27/27 ; régression Hcmt 42/42, Joint 16/16, Idiom 20/20.
  - Classes figées : `/tmp/icl-rel81` (CLOSURE), `/tmp/icl-rel78` (JOINT 0), `/tmp/icl-rel76` (FLATCTL), `/tmp/icl-rel77` (MLC-S2 A4).

**En cours.**
- **CLOSURE/STAB** (`v20/PREREGISTRATION_V21_HCMT_CLOSURE.md` + addendum A, gel `hcmt/closure/freeze.txt`) :
  - 30 exécutions : D, DF, SE, SES, DS × mondes 1–3 × graines 1–2 ;
  - 15 sur le PC de Gabin (`C:\gw01run\closure`) ; 15 en local (`hcmt/closure/run_local.sh`, démarre après JOINT 0).
  - Le pilote de développement (monde 0, `hcmt/closuredev/`) a révélé un défaut d'espace d'injection pour SE, corrigé avant lancement (addendum A).
- **JOINT étape 0** (`v20/PREREGISTRATION_V21_HCMT_JOINT_STEP0.md`, `hcmt/joint0/`).
- **MLC-S2 A4** (`v20/mlcs2/ADDENDUM_A4_X3D_X4_8K.md`, PC de Gabin, `C:\gw01run\mlcs2a4`).

**Préenregistré ou préparé, non lancé.**
- **P6-ASSOC** (`v20/PREREGISTRATION_V21_HCMT_P6ASSOC.md`) : contrats hors ligne / latence 1 / strict ; réplique F′ avec substituabilité corrigée.
- **CPRED** (`v20/PREPARATION_V21_CPRED.md`).
- Rôle R : non implémenté.

**Suspendus** : GW-02, CONS-UNIT2 (grandes campagnes), ACQ-EXT, EWC à grande échelle ; MLC-S2 S3–S5 fermés.

**Mise à jour 2026-12-08, 0 h** (directive « Préservation des expériences… ») :
- Aucune campagne en cours n'est modifiée.
- **P6-ASSOC et toute campagne lourde attendent l'analyse complète** de JOINT 0, CLOSURE/STAB et A4.
- Défaut d'appariement T0 / H5+local documenté (`v20/NOTE_V21_JOINT0_APPARIEMENT_ET_SUITE.md`). T0 reste la référence historique ; un plat apparié en paramètres actifs et en temps mesuré sera préparé plus tard.
- CLOSURE-GEN ne sera préparé que si CLOSURE/STAB satisfait ses critères.
- Analyse A4 prête (`mlcs2/pilotA4/analyse.py` : phases pré / décroissance / après, pente après retrait ; empreinte dans le gel).
- Erratum de la note de pré-analyse : valeurs « standard sans aide » d'A4 lues à 2 750 au lieu de 3 500.
- **JOINT étape 0 terminé** (2026-12-08, 1 h 15 ; `v20/REPORT_V21_HCMT_JOINT_STEP0.md`) : M = 2 500 / 2 000 / 1 000 (COMP / ASSOC / CTX, H5+local) ; ASSOC_COMP non maîtrisé ; B_tot = 5 500 ; points de contrôle `hcmt/joint0/*.bin`. J0 non lancé.
- **CLOSURE/STAB terminé** (2026-12-08, 1 h 30 ; `v20/REPORT_V21_HCMT_CLOSURE.md`) : fermeture vis-à-vis de TREE satisfaite pour D, DF, DS ; SE et SES non satisfaits ; `fold` au plafond ; corrélation confirmée. CLOSURE-GEN préparé (`v20/PREPARATION_V21_CLOSUREGEN.md`) : diagnostic sur les points de contrôle de J0, isolement de TREE par `noTree`, contrôle « constituant seul ».
- **MLC-S2 A4 terminé** (2026-12-08, 2 h ; `v20/REPORT_V21_MLCS2_A4.md`) : C-X3D soutenu ; gains X3/X3D sur M0 soutenus ; I-X3, A-X3D, I-X4 non soutenus ; X4 partiel (diverge selon le monde) ; plateau ≈ 0,85 ; M0 non convergé.
- **Les trois campagnes sont analysées.** Prochaine étape prévue : P6-ASSOC (préenregistré, validé), puis le plat apparié, le gel de J0, l'audit des gradients (outils Codex) et CLOSURE-GEN.

## 52. HNA V22 · Convergence, confirmation E2‑B et clôture V21

- Patch déjà intégré, six ajouts identiques. Vérification indépendante des 714 sources historiques, six classpaths, 24 CSV, T0 et reprise Adam NOOP_MIX bit à bit.
- J2R et GRADDIAG‑2, trois sorties gelées reproduites. RR‑1 à RR‑3 répliquées, RR‑4 non. Une coexistence CALT sur quatre. 660 contrôles N0 entre ROUTE et J2R. Note définitive dans `v20/NOTE_CLOTURE_V21_J2R_GRADDIAG2.md` sans changement de verdict.
- E2‑B, deux mondes × deux régimes × deux graines. CLAUSES_PRIOR 1 024/1 024 transitions et huit portes. LITERALS et CLAUSES réussissent chacun un régime. HNA et SELECTIVE sous la porte. Trois configurations réellement retenues par cellule sans cible correspondante.
- OPERATOR‑02. BILINEAR hors famille reste proche du produit à faible profondeur ; dérive RMS jusqu'à 0,202 à 50 rotations hors famille dans le second monde. O1 affine améliore nettement le témoin linéaire et manque le seuil de codes. O2 quadratique à coefficients appris et séquence d'appels réussit les cisaillements, topologie et base fournies.
- ACTION réplication. DELTA ≥63/64 états/feasibilité joints par classe légale dans les quatre panneaux. Faisabilité impossible sous la porte dans trois panneaux. Oracle de faisabilité améliore les séquences longues. Sur 36102, juxtaposition ou comparaison simultanée sans avantage conjoint par rapport au flux mélangé à données identiques. Planification principale fermée.
- UNIFIED homogène avec porte, delta et composition d'appels. Six sondes sur support vu et comparaison de simplicité ; compétition utile sur deux fixtures, non généralisable à ce stade. Checkpoints complets tirés du rejeu identique. Banc de planification technique vérifié. Transfert et conjoint non lancés.
- Dossier complet `/home/eric/hna-convergence-20261209/`. Lire `v20/REPORT_V22_HNA_CONVERGENCE.md` et les notes de clôture et préparation associées.
