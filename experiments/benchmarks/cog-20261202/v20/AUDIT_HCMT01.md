# AUDIT FONCTIONNEL V21 — HCMT-01 tel qu'exécuté par `HcmtRun` — 2026-12-07
Directive « Première validation expérimentale de HCMT », §4.
- Code : `fr.rcrn.icl.Hcmt`, `HcmtRun`, `HcmtAudit` (classes `/tmp/icl-rel68`).
- Sortie brute : `hcmt/audit/audit-hcmtrun.txt`.
- Ce qui est mesuré :
  - **gradients** : norme moyenne, sur 12 épisodes des quatre types, à l'initialisation, unités fournies ;
  - **interventions** : écart maximal des sorties.
- **Distinction** : un composant est « intégré » si son résultat est consommé dans le graphe de calcul de la réponse ou d'une perte ; il est « exploité » si une intervention après entraînement dégrade la performance. L'exploitation est mesurée dans l'échelle P0–P6 et le pilote, pas ici.

## 1. Défaut corrigé avant tout entraînement : relais par le niveau 0
- **Constat** : dans la version précédente, le vecteur d'une unité est la moyenne des états de jetons de son segment. Or ces états sont calculés par une attention causale sur **tout** le préfixe.
  - Le vecteur de la dernière unité contient donc déjà toute la séquence.
  - La « combinatoire entre unités » peut alors être faite par le Transformer de jetons, le niveau conceptuel servant de relais.
  - Mesure : changer une lettre du premier mot change E(dernière unité) de Δ = 1,46.
  - La neutralisation (porte G3) ne détecte pas ce contournement, car le relais passe par le niveau 1 lui-même.
- **Correctif (option `localUnits`, `+local`)** : les vecteurs d'unités sont calculés par une seconde passe du même Transformer de jetons, avec un masque limité au segment. La prédiction des jetons garde le contexte complet.
  - Mesure : Δ = 0. La combinatoire entre unités doit passer par l'attention conceptuelle.
- **Mise en œuvre** :
  - Les conditions hiérarchiques de l'échelle et du pilote utilisent `+local`.
  - La variante sans `+local` reste disponible comme contrôle du relais.
  - Compatible avec les unités PROVIDED, FIXED, SURPRISAL et POLICY. Avec LEARNED, les frontières sont différentiables et apprises par le niveau lui-même ; elles ne sont pas connues avant la passe, donc le masque local n'est pas appliqué.

## 2. Composants
Abréviations : U = états de jetons ; E = vecteurs d'unités (identité) ; Ev = vues contextuelles ; C = états conceptuels ; J = nombre d'unités.

| Composant | Entrées | Sorties | Paramètres (H6+local) | Objectifs qui l'entraînent (gradient non nul) | Consommé par | Contournements possibles |
|---|---|---|---|---|---|---|
| Plongements + Transformer de jetons `s0` (2 blocs REL ; 4 en H0) | jetons | U | tok 1 792, s0 66 640 (H0 : 182 688) | jeton, conséquences élém., concept, réponse | tête de jetons ; unités (passe locale) ; descendant | sans `+local` : relais (§1) |
| Tête de jetons `head0` | U + descendant | logits du jeton suivant | 1 820 | jeton | perte de jeton ; surprise N2/N3 | — |
| Segmentation niveau 1 | frontières fournies, ou surprise causale (N2), ou politique (N3) | frontières | `lv1.bnd` 65 (LEARNED seulement), `lv1.policy` 145 (N3) | N2 : aucun (règle) ; N3 : REINFORCE séparé ; LEARNED : pertes en aval (straight-through) | regroupement | frontières fournies = information privilégiée |
| Regroupement + projection (`lv1.proj`, `lv1.lnz`) | U local, segments | E | 4 288 | jeton (via descendant), concept, réponse | attention conceptuelle, projections, cibles, TREE | — |
| Projections contextuelles `lv1.cp` | E, contexte | Ev (E inchangé) | 16 644 | concept, réponse, jeton (via descendant) | attention conceptuelle, lecture associative, TREE de réponse | le jeton de contexte est aussi dans la séquence : la réponse CTX peut ignorer Ev (intervention « sans projection » prévue) |
| Attention conceptuelle `lv1.st` (2 blocs REL, axe des unités) | Ev + plongement de niveau | C | 66 640 | concept, réponse, jeton (via descendant) | prédiction conceptuelle, réponse, niveau 2 | — |
| Lecture associative REL `lv1.assoc` | C (requêtes), Ev (clés et valeurs), biais relatif | ajout à C | 20 584 | concept, réponse, jeton | C | l'attention conceptuelle peut faire la même récupération |
| Prédiction conceptuelle `lv1.pred` | C | Pred (concept suivant) | 16 576 | concept (InfoNCE, cible EMA), jeton (via descendant) | perte conceptuelle ; descendant (clés) | **pas** la réponse (gradient réponse → pred = 0) |
| Cible EMA | modèle EMA, mêmes frontières | E cible (détachée) | copie | — | InfoNCE | effondrement possible : surveillé (écart-type, cosinus, E et cible) |
| TREE `lv1.tree` | Ev de toutes les unités (H3+) | vecteur composé + C final | 24 768 | réponse seulement (gradient 39,6) | tête de réponse | la réponse a aussi C final : intervention « sans TREE » mesurée |
| Descendant `td` | U ; [départ ; Pred des segments achevés] | ajout à U pour la tête de jetons | 20 608 | jeton | prédictions de jetons | **n'atteint pas la réponse** (Δ réponse sans descendant = 0) : il agit sur les calculs inférieurs, pas sur la décision |
| Tête de réponse `ans` | C de la dernière unité du niveau supérieur (+ TREE) | 12 classes | 780 | réponse | — | pas de lien direct jetons → réponse dans les conditions hiérarchiques |
| Conséquences `cons0`, `lv1.cons` | U, C | états | 390 + 390 | `+cons` seulement (information privilégiée, déclarée) | — | supervision intermédiaire : à apparier en H0 (`H0+cons`) |
| Niveau 2 (`+lv2`) | C du niveau 1 (regroupé par 2, FIXED) | E2, C2, Pred2 | 112 144 | réponse (lue au niveau 2), concept (niveau 2 : pred 14,8) | réponse | regroupement FIXED, sans sens fonctionnel (§5) |

## 3. Vérifications demandées (§4)
| Propriété | Mesure | Résultat |
|---|---|---|
| Le niveau conceptuel a sa propre attention | transplanter le concept 0 change C_{j ≥ 1} ; transplanter le dernier ne change pas C_{j < J−1} | Δ = 3,25 et 0 (causale) ✓ |
| Il apprend à prédire ses propres unités | gradient de la perte conceptuelle vers `lv1.pred` et `lv1.st` ; évolution mesurée dans P2 | 8,8 et 7,9 ✓ (intégré) ; apprentissage : P2 |
| TREE produit des représentations exploitées | gradient réponse → TREE 39,6 ; 252 compositions par passe | intégré ✓ ; exploitation : intervention « sans TREE » (P5, pilote) |
| REL fait une vraie récupération associative | sans lecture associative : réponse Δ = 1,70 sur ASSOC | intégré ✓ ; exploitation : P4 (« sans assoc ») |
| Les projections dépendent du contexte | contexte changé : E Δ = 0, Ev Δ = 0,88, réponse Δ = 1,18 | ✓ |
| Le descendant influence les calculs inférieurs | concept 0 transplanté : jetons des segments ≥ 1 Δ = 4,48 ; segment 0 Δ = 0 | ✓ ; segment 0 reçoit seulement le vecteur de départ (constant), sans fuite |
| Les unités d'un niveau sont consommées par le suivant | concept 0 du niveau 1 transplanté : E du niveau 2 Δ = 2,68, réponse Δ = 3,41 ; perte conceptuelle propre au niveau 2 (pred 14,8) | ✓ technique |

## 4. Présent dans le code, non intégré dans les conditions du pilote
- `lv1.bnd` (LEARNED) et `lv1.policy` (N3) ne sont pas utilisés avec les unités fournies ou N2.
- Le second passage `tdSeg` n'est pas utilisé.
- `UnitLib`, `validateSegments` et `ReorgTrigger` restent hors du graphe : ce sont des outils de sélection et de diagnostic, appelés par le protocole.
- GlobalWorkspace, Soft Thinking, COCONUT, Variable Binding, AcqNet, rejeu et distillation ne sont pas branchés (§14).

## 5. Limites
- Le niveau 2 (`+lv2`) regroupe les concepts par paires fixes. L'instrument actuel n'a pas de structure de « phrases » qui donnerait un sens fonctionnel à ce regroupement. Le test fonctionnel du niveau 2 exige une extension de l'instrument (§10, à préparer).
- Le descendant n'influence que la prédiction des jetons. Une influence sur la décision n'est pas prévue dans HCMT-01 ; elle serait une modification d'architecture à déclarer.
- Audit à l'initialisation : il établit la connectivité, pas l'usage appris. L'usage appris est mesuré par les interventions finales de chaque exécution (neutralisation, seule la dernière unité, sans TREE, sans lecture associative, sans descendant, sans projection).
