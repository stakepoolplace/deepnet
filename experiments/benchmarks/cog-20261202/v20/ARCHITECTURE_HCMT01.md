# HCMT-01 — Hierarchical Conceptual Multidimensional Transformer : document fondateur du prototype — 2026-12-07
Directive « V21 — Convergence architecturale, généralisation associative et apprentissage conceptuel multiniveau ».

**Disponibilité technique ≠ validation scientifique.** Le prototype est implémenté et techniquement testé. Aucune expérience HCMT n'est lancée ; le protocole est préparé et non gelé (`PROTOCOL_V21_HCMT01.md`).

## 1. Code
| Fichier | Rôle | Contrôles |
|---|---|---|
| `fr.rcrn.icl.Hcmt` | architecture (niveaux génériques, segmentation, TREE, REL, descendant, projections contextuelles, pertes, interventions, N3, validation, déclenchement de la réorganisation) | `HcmtTest` : 42/42 (`hcmt/selftest-hcmt.txt`) |
| `fr.rcrn.icl.HcmtWorld` | instrument séquentiel multi-échelle (préparé par un agent) | `HcmtWorldTest` : 124/124 (`hcmt/selftest-hcmtworld.txt`), références `hcmt/references-hcmtworld.txt` |
| `fr.rcrn.icl.HcmtRun` | adaptateur monde → modèle, conditions H0–H6, évaluation par split et par type, neutralisation (porte G3) | essais techniques de 300 mises à jour : `hcmt/tech_run_H0/H2/H3.txt` (pipeline seulement, au niveau du hasard) |

Classes : `/tmp/icl-rel63` (Hcmt, HcmtRun) et `/tmp/icl-rel62` (HcmtWorld).

## 2. Principe hiérarchique (§6)
- **Niveau 0** : jetons → plongements propres, pile causale propre (position ABS | REL | NOPE), prédiction du jeton suivant, conséquences élémentaires (option).
- **Niveau k ≥ 1** : une seule classe `Hcmt.Level`, instanciée pour chaque niveau. Les niveaux ne sont pas des couches successives : chacun possède ses propres unités (segments du niveau inférieur) et sa propre combinatoire. Chaque niveau a :
  - sa propre segmentation ;
  - ses propres vecteurs conceptuels (projection et normalisation ; regroupement MEAN, comme HLevel, ou TREE) ;
  - sa propre position, REL par défaut, sur l'axe des concepts ;
  - sa propre attention causale ;
  - sa propre récupération associative REL (option) ;
  - sa propre prédiction : concept suivant, contrastif, cible EMA ou détachée ; conséquences fonctionnelles ;
  - sa propre composition TREE ;
  - sa propre politique de découpage (N3).
- **Récursivité** : les états du niveau k sont les unités du niveau k+1.
  - Paramètres **propres** par niveau, ou **partagés** (une seule instance, plongement de niveau distinct). Les deux configurations sont testées.
  - Trois niveaux sont instanciés et exécutés (8 → 4 → 2 concepts). C'est une possibilité technique, pas une validation de la récursivité fonctionnelle.
- **Compatibilité** : l'option `legacyHLevel` utilise `AbsNet.HLevel` d'origine comme niveau 1, sans modification. `MultiLevel.Lower` reste l'interface pour brancher une bibliothèque SEG-05 validée.

## 3. Découverte des unités (§7) et distinctions
| Source | Statut | Ce que c'est |
|---|---|---|
| PROVIDED | contrôle privilégié | frontières vraies du générateur |
| SURPRISAL (N2 générique) | découverte sans frontière fournie, **règle conçue** | surprise du prédicteur du niveau (jeton suivant au niveau 0, concept suivant aux niveaux ≥ 2), z-score **causal**. Référence actuelle, comme N2 dans SEG-NEURAL |
| POLICY (N3) | **apprentissage d'une règle de découpage** à partir de la cohérence d'exécution (REINFORCE) | ni imitation d'une règle, ni frontières fournies. Contrôle : récompense 0,37 → 0,90, F1 des frontières 0,75 (monde jouet) |
| LEARNED | découpage différentiable (straight-through, comme HLevel) | reçoit le gradient des pertes conceptuelle, de conséquence, de réponse et de compression. Le défaut de SEG-03 n'est pas reproduit |
| FIXED | contrôle | — |

- **Découverte fonctionnelle autonome** : aucune des sources ci-dessus ne la démontre seule. Elle exige la validation fonctionnelle (`validateSegments`, `UnitLib`) et la vérification §22.
- **Interface générique** : les mêmes sources s'appliquent aux jetons, aux concepts et aux concepts composés.
- **Plusieurs segmentations candidates** : PROVIDED, N2, N3 et LEARNED se calculent sur le même épisode. Leur sélection par utilité prédictive et fonctionnelle (perte du niveau supérieur, validité) est le point d'intégration prévu ; elle n'est pas encore automatisée dans `Hcmt`.

## 4. Réorganisation conditionnelle (§8)
`Hcmt.ReorgTrigger` déclenche la réorganisation seulement sur des signaux observables, sans frontières vraies :
- erreur persistante ;
- changement de l'environnement (hausse brusque par rapport à une référence) ;
- contradictions (unité validée devenue invalide) ;
- réutilisation faible.

Les opérations (fusionner, subdiviser, modifier, réviser le domaine, abandonner, préserver) sont celles de `Seg06`. Leur branchement dans `Hcmt` est prévu pour le pilote à unités découvertes. SEG-NEURAL a montré que la réorganisation systématique dégrade une bonne bibliothèque.

## 5. TREE (§9)
- Opérateur clos `Hcmt.Tree`. Il compose unité∘unité, unité∘composé, composé∘unité et composé∘composé, avec un parenthésage aléatoire à l'entraînement (diversité, TREE-01 ; charge bilatérale, TREE-DEPTH).
- Deux usages :
  1. **construction d'unités du niveau suivant** (`Pool.TREE` : le vecteur d'un segment est la composition de ses éléments) ;
  2. **composition pour la réponse** (H3, `treeAns`).
- **Distinctions** :
  - composition neuronale : l'opérateur ;
  - représentation composée : un vecteur ;
  - abstraction acquise : unité validée et réutilisée (`UnitLib`, vérification §22) ;
  - prédiction entre abstractions : niveau k+1.
- Une composition TREE n'est pas un concept acquis.

## 6. Positions : REL de référence, contrôles ABS et NOPE (§4)
- `Hcmt.RelPos` (biais appris par tête sur classes de distance, MLC-GEN2) est une option générique de chaque pile, au niveau 0 comme aux niveaux conceptuels, sur l'axe propre au niveau.
- Contrôle : REL et NOPE sont invariants à un décalage absolu de 37 positions ; ABS ne l'est pas.
- **Hypothèse à tester, non supposée** : la mémoire associative (retrouver indépendamment de la position) et la mémoire procédurale (sensible à l'ordre, aux distances, aux relations entre opérations) pourraient développer des mécanismes positionnels différents.
  - Le prototype le permet : chaque pile a sa propre position, et la lecture associative est un module REL séparé de la pile du niveau.
  - Tests prévus (instrument POS-MEM, à préparer) : séparer position absolue, position relative, ordre, distance, longueur du contexte, nombre de distracteurs et relations structurelles entre concepts. Les grilles de facteurs de MLC-GEN2 sont réutilisables.
  - La généralisation à des distances clé–valeur inédites est la limite principale de REL : g2 moyen 0,56 en M0, 0,86 en M3 (`REPORT_V21_MLCGEN2.md`). NOPE maîtrisé y est plus robuste, mais il est peu fiable.

## 7. Projections conceptuelles multidimensionnelles (§11)
- `Hcmt.ContextProj` : l'identité c est conservée. La vue contextuelle est v = lnc(Σ_m α_m(ctx)·c·W_m), avec M projections apprises et α tiré du contexte.
- Ce ne sont ni des dimensions sémantiques programmées ni des têtes d'attention.
- **Contrôle** : sur un jeu jouet à deux attributs, après apprentissage, le contexte 0 rapproche les concepts qui partagent A (0,87 contre −0,28) et le contexte 1 ceux qui partagent B (0,93 contre −0,32). L'identité n'est pas modifiée.
- **Intégrée au niveau 1** (option H6) : même E, vues Ev différentes selon le contexte.
- **Tests prévus dans l'instrument (type CTX, `contextPair`)** :
  - conservation de l'identité ;
  - similarité qui varie avec le contexte ;
  - stabilité des propriétés non pertinentes ;
  - sensibilité aux propriétés pertinentes ;
  - réutilisation du même concept dans plusieurs situations.

## 8. Communication ascendante et descendante (§12)
- **Ascendant** : les concepts proviennent des unités inférieures. Contrôle : modifier un jeton de l'unité 2 change le concept 2 et pas les concepts 0–1.
- **Descendant** (`td`) : attention croisée de chaque jeton du segment j vers [départ ; prédictions conceptuelles faites à la fin des segments 0…j−1].
  - Option `tdSeg` : second passage qui laisse le descendant influencer la segmentation apprise.
  - **Causalité** : la segmentation N2 et N3 utilise des statistiques du préfixe (z-score causal). Contrôle sur LEARNED, SURPRISAL et POLICY avec descendant actif : modifier les jetons ≥ t ne change ni les prédictions < t ni les frontières antérieures.
  - **Intervention** : modifier le concept 0 change les prédictions des jetons des segments ≥ 1, mais pas celles du segment 0.

## 9. Pertes (§13), chaque composante désactivable
| Composante | Poids |
|---|---|
| jeton suivant | `wTok` |
| conséquences élémentaires | `wCons0`, intermédiaire, déclaré |
| concept suivant, InfoNCE avec cible EMA ou détachée | `wConcept` |
| conséquences conceptuelles | `wConsL`, déclaré |
| réponse | `wAns` |
| compression du taux de frontières | `wComp` |
| anti-effondrement, variance par dimension | `wVar` |

- `gradNorms` vérifie le gradient de chaque composante par groupe de paramètres. Les gradients des pertes conceptuelle, de conséquence, de réponse et de compression atteignent la frontière LEARNED.
- N3 est **hybride** : REINFORCE séparé, avec une récompense d'exécution. N2 est une sélection externe. Ce ne sont pas des composantes de bout en bout.

## 10. Interventions et vérification (§19, §22)
- **Neutralisation par niveau** : les vecteurs conceptuels du niveau sont mis à zéro, et la réponse change.
  - **Correction (audit Codex D3, 2026-12-07)** : il s'agit d'une neutralisation **de contenu**, pas de structure. Le nombre d'unités J, les positions et le nombre de compositions TREE subsistent. Avec des biais TREE non nuls, deux épisodes de longueurs différentes peuvent donc donner des réponses différentes même neutralisés.
  - L'affirmation antérieure, « réponse identique pour tous les épisodes, contournement structurellement impossible », est **retirée**.
  - Les baisses mesurées sous neutralisation restent valides comme effets de la neutralisation de contenu.
- **Indice de contournement** : part des réponses inchangées sous neutralisation. Il reste à interpréter au-delà de l'argmax, d'où la porte G3 du protocole sur l'exactitude.
- **Transplantation** : un vecteur identique ne change rien ; un autre concept modifie les concepts suivants et pas les précédents.
- **Effondrement** : `collapseStats`, avec la pénalité de variance.
- Les mesures §22 (identité fonctionnelle, substituabilité, réutilisation, usage effectif) sont définies dans `PROTOCOL_V21_HCMT01.md`.

## 11. Points d'intégration futurs (§15, §17), non activés
| Composant | Point d'intégration prévu |
|---|---|
| Mémoire associative (MLC-GEN2 REL) | `Level.assoc` ; interface apprise vers la mémoire procédurale = vecteurs E/Ev partagés |
| Mémoire procédurale (TREE) | `Level.tree` ; FiLM/opérations de `RelMem` à brancher sur Ev |
| Variable Binding, AcqNet | entrées du niveau 1 (unités liées) |
| GlobalWorkspace | **non réactivé** ; place prévue entre niveaux (lecture et écriture des E) |
| Soft Thinking, COCONUT (`LatentReasoning`) | étapes de réflexion continue sur la suite de concepts d'un niveau (réinjection de C), pas seulement sur les jetons |
| Rejeu, distillation fonctionnelle, EWC, Online EWC | `Consolidation` / `ReplayDistill` sur `Hcmt.ps` ; paramètres par niveau identifiables par préfixe (`lvk.`) |

Une seule contribution est activée à la fois dans les premières expériences.

## 12. Apprentissage développemental (§14), à comparer ultérieurement
Comparaisons prévues : mélange, séquentiel, cumulatif, cumulatif avec rejeu. Exemples uniques, répétitions, mises à jour et calcul sont contrôlés, comme dans ACQ-EXT3. Le curriculum n'est pas supposé supérieur au mélange.

## 13. État de chaque mécanisme (§25)
Légende : ✓ oui ; ✗ non ; ◐ partiel ; — sans objet.
- **Intégré** : présent dans HCMT-01.
- **Évalué** : au moins une expérience préenregistrée.
- **Validé** : critère préenregistré satisfait, **dans les conditions testées seulement**.

| Mécanisme | Documenté | Implémenté | Testé techniquement | Intégré | Évalué | Validé (conditions testées) |
|---|---|---|---|---|---|---|
| Transformer élémentaire causal | ✓ | ✓ (`SequenceTransformer`, `AbsNet`, `Hcmt` niveau 0) | ✓ | ✓ | ✓ (V20, MLC-*) | ◐ : ICL de C = copie ; circuit associatif avec M3 |
| Position REL (biais relatif appris) | ✓ | ✓ (`MlcGen2`, `Hcmt.RelPos`) | ✓ | ✓ (option de chaque niveau) | ✓ MLC-GEN2 | ✓ C1–C4 avec M0 (8/9) et M3 (9/9), np ≤ 8 ; **non** indépendant de la distance clé–valeur (M0 g2 0,56) |
| Position ABS (contrôle) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ négatif : généralisation 0/18 (M0, M3) |
| Position NOPE (contrôle) | ✓ | ✓ | ✓ | ✓ | ✓ | ◐ : C1 non satisfait (M0 4/9, M3 6/9) |
| Récupération associative au niveau conceptuel | ✓ | ✓ (`Level.assoc`) | ✓ (causalité, gradient) | ✓ | ✗ | ✗ |
| Objectifs intermédiaires du concepteur (M3) | ✓ | ✓ | ✓ | ✗ | ✓ MLC-S1REP, MLC-GEN2 | ✓ avec biais structurel déclaré |
| Proposition N2 (modèle neuronal + règle conçue) | ✓ | ✓ (`Seg07`, `Hcmt` SURPRISAL) | ✓ | ✓ | ✓ SEG-NEURAL | ◐ : SN2 ✓ ; SN1, SN3 ✗ |
| Décision de découpage apprise N3 | ✓ | ✓ (`Seg07.CutPolicy`, `Hcmt` POLICY) | ✓ | ✓ | ✗ (technique) | ✗ |
| Découpage différentiable LEARNED | ✓ | ✓ (`HLevel`, `Hcmt`) | ✓ (gradients ≠ 0) | ✓ | ◐ (ABS-01, SEG-01/02, négatifs) | ✗ |
| Validation fonctionnelle et sélection | ✓ | ✓ (`Seg05`, `Hcmt.validateSegments`, `UnitLib`) | ✓ | ✓ | ✓ SEG-04/05 | ◐ (SEG-04 C2, SEG-05 R1–R3) |
| Réorganisation (fusionner, subdiviser…) | ✓ | ✓ (`Seg06`) | ✓ | ◐ (déclencheur seulement) | ✓ SEG-05, SEG-NEURAL | ◐ : utile depuis une mauvaise proposition, nuisible sinon |
| Déclenchement conditionnel de la réorganisation | ✓ | ✓ (`ReorgTrigger`) | ✓ | ✓ | ✗ | ✗ |
| Révision locale, conservation | ✓ | ✓ (`Seg08`, `Seg09`) | ✓ | ✗ | ✓ CONS-UNIT (non informatif) | ✗ ; CONS-UNIT2 : validité de CT non satisfaite, à trancher |
| Composition TREE | ✓ | ✓ (`Abs03`, `TreeDepth`, `Hcmt.Tree`) | ✓ | ✓ | ✓ TREE-01, TREE-DEPTH | ✓ fermeture 8/9 et diversité des parenthésages, constituants fournis |
| Niveau conceptuel (HLevel générique) | ✓ | ✓ | ✓ | ✓ | ◐ (ABS-01 non évaluable) | ✗ |
| Prédiction conceptuelle contrastive EMA | ✓ | ✓ | ✓ (la perte baisse) | ✓ | ◐ (ABS-01) | ✗ |
| Communication descendante | ✓ | ✓ (`AbsNet.td`, `Hcmt` td/tdSeg) | ✓ (intervention causale) | ✓ | ✗ | ✗ |
| Projections contextuelles multidimensionnelles | ✓ | ✓ (`ContextProj`) | ✓ (jeu jouet) | ✓ (option) | ✗ | ✗ |
| Récursivité (3 niveaux, propres ou partagés) | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ (technique seulement) |
| Curriculum cumulatif | ✓ | ✓ (`AcqExt3`, `TreeDepth`) | ✓ | ✗ | ✓ ACQ-EXT3, TREE-DEPTH | ◐ : AE1–AE3 ✓ ; intégration 0/9 ; à petit budget, le séquentiel l'emporte (TREE-DEPTH) |
| Rejeu | ✓ | ✓ (`ReplayDistill`) | ✓ | ✗ | ✓ REP-01/02, ACQ-EXT3 | ✓ maintien des acquis (AE3) ; rejeu simple = distillation |
| EWC, Online EWC | ✓ | ✓ (`Consolidation`) | ✓ | ✗ | ✓ EWC-01/02 | ✗ : aucun compromis ; suspendu |
| GlobalWorkspace | ✓ | ✓ | ✓ | ✗ (non réactivé) | ◐ GW-01 non évaluable | ✗ ; GW-02 suspendu |
| Variable Binding | ✓ | ✓ | ✓ | ✗ | ◐ BIND-01 pilote | ✗ |
| Soft Thinking, COCONUT, PAUSE | ✓ | ✓ (`LatentReasoning`) | ✓ | ✗ | ◐ LAT-HOP | ✗ (seul COCONUT avec curriculum apprend HOP) |
| AcqNet | ✓ | ✓ | ✓ | ✗ | ◐ ACQNET-REP (technique) | ✗ |
| Distillation fonctionnelle | ✓ | ✓ | ✓ | ✗ | ✓ REP-DIST-02 | ◐ : équivaut au rejeu simple |

## 14. Mise à jour du 2026-12-07 (directive « Première validation expérimentale de HCMT »)
| Élément | Documenté | Implémenté | Testé techniquement | Intégré au graphe | Validé expérimentalement |
|---|---|---|---|---|---|
| Unités locales (`+local`, correctif du relais de niveau 0) | `AUDIT_HCMT01.md` §1 | oui | Δ relais = 0 | oui | — |
| Témoins plats appariés H0B / H0BP / T0 / T0P (frontières, prédiction de l'unité suivante, TREE plat) | `PREREGISTRATION_V21_HCMT_PILOT1.md` | oui | oui (paramètres appariés à ±3 %) | oui | pilote 1 en cours |
| Idiomes (niveau 2 fonctionnel, `+idiom`, `+lv2p`) | `HcmtIdiomTest` | oui | 20/20 | oui | non lancé |
| Régimes MIX / CUM / SEQ / SEQR (rejeu par étape) | `HcmtRun` | oui | essai court | — | non lancé |
| Mesures §7 (substitution, sondes, interventions, effondrement) | `HcmtRun` | oui | oui | — | utilisées dans l'échelle |
| Composition apprise (COMP) | `REPORT_V21_HCMT_LADDER.md` | — | — | — | **H3+local seul** (1 graine, 1 monde, unités fournies) ; attribution à la hiérarchie non établie avant le pilote 1 |
Audit : `AUDIT_HCMT01.md`. Échelle : `REPORT_V21_HCMT_LADDER.md`.

## 15. Mise à jour du 2026-12-07 (soir) — pilote 1, REP-LOC, outils conjoints
| Élément | Documenté | Implémenté | Testé techniquement | Intégré | Validé expérimentalement |
|---|---|---|---|---|---|
| TREE sur vecteurs d'unités (H3) | §5 | oui | oui | oui | **pilote 1** : composition apprise et généralisée (VAL 0,98, TEST_STRUCT 0,90, 6/6), ≫ plat + TREE à capacité, calcul et supervision appariés (K1, K3) — unités fournies, une tâche |
| Objectif de prédiction conceptuelle | §9 | oui | oui | oui | **sans effet** sur la composition (K2), coût ×2 par pas ; prédiction sous la référence bigramme sur les mondes 1–3 |
| Entrée de TREE `treeIn` (E, C, EC, SK) et objectif de stabilité `wStab` | `PROTOCOL_V21_HCMT_REPLOC.md` | oui | 16/16 | oui (option) | REP-LOC : E (local ou non) ✓ ; C ✗ ; EC ≈ E ; SK (noyau appris depuis C) ✗ |
| Gel/dégel, sauvegarde/chargement par préfixe, gradients par type | `PROTOCOL_V21_HCMT_JOINT.md` | oui | 16/16 | — | non lancé |
| Diagnostics `HcmtDiag2` (représentations, gradients, P6) | protocoles REP-LOC, JOINT, P6-ASSOC | oui | 16/16 | — | repDiag utilisé (REP-LOC) |
| Frontières autonomes N2 + TREE | — | oui | — | oui | pilote 1 (F) : VAL 0,84, TEST_STRUCT 0,47 (partiel) |
- **Principe retenu (exploratoire)** : la composition opère sur des vecteurs d'unités quasi invariants au contexte (noyau). Le contexte reste à part (attention conceptuelle, projections). Un noyau ne s'est pas formé à partir de représentations déjà contextualisées (L3).
- **Rôle de composition** (§8 de la directive) : non implémenté. À considérer après le témoin « plat + TREE sur moyennes de segment ».

## 16. Mise à jour du 2026-12-07 (nuit) — décomposition de HCMT, fermeture fonctionnelle, audit Codex
**FLATCTL** (`REPORT_V21_HCMT_FLATCTL.md`, préenregistré, 30 exécutions) :
- Sur COMP, l'avantage hiérarchique vient de la **construction des unités** : masque local, traitement isolé de chaque unité, composition TREE. Sans attention entre unités (`+selfc`), on obtient D à ±0,01.
- **L'utilité propre de l'attention conceptuelle n'est pas démontrée.**
- Le regroupement d'états contextualisés dans un plat (moyennes projetées, `T0M`) aide sans rendre le plat apprenable.
- Sans attention, le masque local devient nécessaire (C − C′ = +0,40 TEST_STRUCT).

**Représentation optionnelle « noyau / projection contextuelle / rôle »** (directive §3, §8) :

| Composante | État | Ce qu'elle porte |
|---|---|---|
| noyau S | implémentée (`+tSE`) | représentation **relativement stable** de l'unité, apprise **depuis les unités** (S = lnc(sHead(Ev))), avant contextualisation. L'objectif de stabilité est optionnel (`+stab`) : moyenne mobile détachée par forme observable |
| projection contextuelle K | implémentée (`+tSE`) | K = kHead(C), issue des états conceptuels contextualisés. TREE reçoit lnc(skOut([S ; K])) : la séparation n'est **pas absolue**, une propriété fonctionnelle peut dépendre du contexte |
| rôle courant R | **non implémentée** (prévue) | position fonctionnelle de l'unité dans la composition en cours : argument gauche ou droit de TREE, clé ou valeur, requête |

Notes :
- La variante L3 de REP-LOC (S appris depuis C) a échoué ; elle est conservée.
- Aucune dimension sémantique n'est programmée : S, K et R sont des projections apprises, et leur interprétation passe par des sondes et des interventions.
- Le rôle R est envisagé comme un plongement appris, ajouté à l'entrée de TREE selon l'emplacement. Il ne sera ajouté qu'avec un instrument où le rôle est **nécessaire** : relations asymétriques, clé ↔ valeur.
- Compatibilité :
  - **TREE** : S, K et R n'interviennent qu'à l'entrée de TREE. TREE reste inchangé.
  - **REL** : biais d'attention positionnel, indépendant de S/K.
  - **HLevel** (legacy) : non concerné ; `fromLegacy` ne produit pas de S.
- Évaluation indépendante : CLOSURE/STAB (`PREREGISTRATION_V21_HCMT_CLOSURE.md`, bras SE et SES).

**Fermeture fonctionnelle** (directive §4) :
- `HcmtClosure` (`-Dhcmt.closure=true`) : un composé TREE est transplanté à la place d'une unité-mot à l'entrée du niveau.
  - La réponse attendue est donnée par l'oracle symbolique ; seules les substitutions discriminantes comptent.
  - Contrôles : unité réelle, profondeur 2, aléatoire, auto-transplantation nulle, modèle constant.
  - Mesures annexes : récupération par plus proche voisin, décodabilité.
- Contrainte autonome `+fold` : deux unités adjacentes sont remplacées par leur composé pendant l'entraînement, et la réponse est inchangée par associativité. Aucune identité de composé n'est fournie.
- Non évaluables ici : la lecture associative, le prédicteur conceptuel et le niveau supérieur.

**Audit Codex** (`SUIVI_V21_AUDIT_CODEX_HCMT.md`) :
- D1, D4 et R2 corrigés ; D2 requalifié en contrat « latence 1 », avec ajout d'une source stricte **ENTROPY** ; D3 corrigé dans le §10 ; R1 traité par la ligne `COUT` ; R5 par `HcmtSubst`.
- Nouvelle classe `fr.rcrn.neural.ad.AdamState` : les classes du moteur relevant de la mission d'optimisation Codex ne sont pas modifiées.
- Tests : `HcmtAuditFixTest` 28/28, `HcmtFlatCtlTest` 27/27, `HcmtClosureTest` 21/21.

| Mécanisme | Documenté | Implémenté | Testé techniquement | Intégré | Validé expérimentalement |
|---|---|---|---|---|---|
| attention conceptuelle entre unités | ✓ | ✓ | ✓ | ✓ | **non démontrée** (FLATCTL G3) |
| unités locales + TREE | ✓ | ✓ | ✓ | ✓ | COMP, frontières fournies (pilote 1, FLATCTL) |
| noyau S depuis les unités (`tSE`) | ✓ | ✓ | ✓ | option | difficile à apprendre en 4 000 maj. (SE 2/6, SES 5/6) ; bénéfice non démontré |
| rôle R | ✓ | — | — | — | — |
| fermeture TREE (`fold`, `HcmtClosure`) | ✓ | ✓ | ✓ | option | vis-à-vis de TREE, hors contexte, en position de feuille : satisfaite (CLOSURE) ; autres consommateurs non testés (CLOSURE-GEN préparé) |
| segmentation stricte ENTROPY | ✓ | ✓ | ✓ (causalité) | option | — (P6ASSOC préenregistré) |
