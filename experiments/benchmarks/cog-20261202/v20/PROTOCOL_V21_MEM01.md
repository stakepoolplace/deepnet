# V21 — Protocole MEM-01 (PROPOSITION, non gelée, non lancée) : séparation associatif/procédural sur l'instrument relation × opération

Prérequis et portes : (G1) le réglage d'optimisation et l'architecture de référence sont fixés par COMP3 (entraînement seulement, D1) et consignés ; (G2) au moins M0 (plat) est **évaluable** (seuils IID inchangés : TRAIN ≥ 0,97, IID ≥ 0,95, CF_IID ≥ 0,90, TRAIN − IID ≤ 0,03) sur D2 avec ce réglage ; (G3) les composants nouveaux (FiLM, deux sous-réseaux, interface, gel sélectif, interventions) sont codés avec tests unitaires (formes, gradients, gel effectif = poids inchangés, auto-intervention = identité, absence de fuite). Instrument : `RelComp` ; développement D2 (jamais utilisée pour concevoir), confirmation éventuelle C1–C4 seulement après un nouveau préenregistrement. Aucune information symbolique des relations/opérations n'est fournie ; les identifiants sont arbitraires (renommage `ren`).

## 1. Conditions (lot minimal d'abord)
| Code | Architecture | Rôle |
|---|---|---|
| M0 | Transformer plat (référence COMP3, paramètres appariés) | monolithe |
| M1 | CNet monolithique (A1 : `cn2L4`) | effet du regroupement conceptuel |
| M2a | **encodeur partagé** + deux branches spécialisées (relations / opérations) fusionnées par la tête | spécialisation sans séparation de paramètres de bout en bout |
| M2b | M2a avec branches **imposées** (jetons routés) | contrôle à séparation imposée |
| M3a | **deux réseaux distincts** A et P, interface latente apprise (n=2 slots), routage imposé | séparation des paramètres + routage fourni (privilège) |
| M3b | A et P distincts, **sans routage** (tous les jetons aux deux) | séparation sans information privilégiée |
| M3c | M3a avec interface **permutée aléatoirement** (message d'un autre exemple) | contrôle de l'interface |
| M4 | A et P avec cross-attention bidirectionnelle (2 tours) | communication enrichie ; **non lancée sauf si M3 > M1/M2 séparés** |
Plan minimal : M0, M1, M2a, M3a, M3b, M3c (6 conditions) × D2 × 3 graines = 18 exécutions ; M2b, M4 après lecture. Budget : celui où M0 est évaluable (G2), plafonné à 450 000 exemples uniques ; paramètres apparié à ±5 % (écarts consignés), mêmes exemples et mises à jour, même optimiseur, calcul consigné (FLOPs approchés ; si M3 est plus coûteux, un contrôle de calcul égal est ajouté).

## 2. Mesures (séparées)
1. Apprentissage élémentaire : relations seules (REL_ID), opérations seules (OP_LT0/OP_SUC0), apprentissage conjoint (MAIN) — TRAIN, IID, CF_IID.
2. Efficacité d'échantillonnage : courbes perte/exactitude vs exemples uniques et mises à jour.
3. Généralisation compositionnelle : COMP/CF_COMP par cellule et par partition (lecture seulement si évaluable) ; **réutilisation d'une opération sur une nouvelle relation** = cellules tenues à part (une relation vue seulement avec ID, niveau L2 de la proposition de composition) et coût d'adaptation (exemples pour 0,9 sur une cellule tenue à part avec le reste gelé).
4. **Factorisation fonctionnelle (interventions)** : transplantation du vecteur d'opération entre exemples (donneur d'une autre relation/opération) → la sortie doit suivre oracle(r, o_donneur, x, y) ; transplantation du message d'interface z_A (relation) ; remplacement par une direction aléatoire de même norme (contrôle numérique) ; donneur de même opération (effet nul) ; neutralisation (moyenne) ; auto-intervention = identité. Succès : sur un modèle évaluable, suivi du donneur ≥ 0,70 au meilleur site et contrôle ≥ 0,90. Réussite sur combinaisons vues ne démontre pas la factorisation.
5. Identité fonctionnelle d'une opération malgré la variation d'arguments/de contexte : sonde et intervention sur le plongement d'opération selon la relation (même o, relations différentes).
6. Stabilité de l'interface : dérive de z_A et accuracy de P lorsque A continue d'apprendre ; conditions gelées (A gelé / P gelé / conjoint).
## 3. Oubli catastrophique (MEM-01b, après le lot minimal ; protocole)
Apprentissage séquentiel strict (relations LT, puis SUC, puis opérations NEG/SWP) vs mélangé ; conditions : monolithe, deux réseaux, monolithe + rejeu, deux réseaux + rejeu, encodeur partagé + sorties spécialisées ; conservation des acquisitions antérieures (accuracy sur cellules anciennes après chaque étape) ; contrôle de l'interférence dans l'interface (dérive de z_A, accuracy de P sur anciennes relations). La séparation des paramètres n'est pas supposée protéger de l'oubli. (Rejeu = mémoire d'instances stockées, distinct des poids : MEM-02.)
## 4. Extensions hors MEM-01 (non lancées)
MEM-02 : mémoire épisodique rapidement modifiable (stockage d'expériences, récupération par similarité, adaptation en contexte, consolidation par rejeu, organisations temporelles comparées sans vitesse biologique fixée) ; MEM × réflexion continue (réflexion interne à A, à P, issue de leur interaction, contre contrôles à calcul comparable) ; développement conjoint (séparé / alterné / conjoint / conjoint + rejeu ; contributions mesurées dans les deux sens, sans confondre conjoint, absence d'oubli et enrichissement mutuel).
## 5. Critères et arrêts (à figer avant)
Bénéfice de la séparation si, sur D2, M3b (sans routage) dépasse M1 et M2a d'au moins 0,05 (min − max sur 3 graines) sur CF_COMP et sur la réutilisation d'opération, avec interventions concordantes ; M3a seul (routage fourni) n'est pas une preuve d'autonomie. Si M3a/M3b ≤ M1 + 0,05 → pas de bénéfice mesurable, documentation du résultat, aucune multiplication de mécanismes de communication. M3c ≈ M3a indiquerait que l'interface n'est pas utilisée. Arrêts : M0 non évaluable → non évaluable ; effondrement numérique (norme non bornée) sur ≥ 2 graines → bilan ; aucune extension de budget non prévue ; aucun ajustement sur C1–C4 ou sur les jeux réservés.
## 6. Ce que MEM-01 ne teste pas
La mémoire épisodique, le rejeu, la vitesse d'apprentissage différenciée (axe hippocampe/néocortex), la récursivité, la réflexion continue, l'apprentissage de compétences sensorimotrices, la séparation sur des tâches autres que relation × opération.
