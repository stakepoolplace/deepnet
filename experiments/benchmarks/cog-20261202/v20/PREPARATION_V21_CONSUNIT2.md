# PRÉPARATION V21 — CONS-UNIT2 : révision d'unités sous changements STRUCTURELS du monde — 2026-12-07
Directive « V21 — Convergence architecturale », §18. **Préparation de l'instrument seulement** : non gelé, aucune campagne lancée.
- Code : `fr.rcrn.icl.Seg09`, `Seg09Test`, classes dans `/tmp/icl-rel61`. Seg05, Seg06 et Seg08 ne sont pas modifiés : les mécanismes de révision sont recopiés dans Seg09, paramétrés par le monde changé.
- Contrôles techniques : `consunit2/selftest-consunit2.txt` (14/14).
- Contrôle de validité CT : `consunit2/validite_CT.txt` (synthèse) et journaux `consunit2/validite_*.log`.
- Le verdict de CONS-UNIT (`REPORT_V21_CONSUNIT.md` : CU1 **non informatif**, car un changement d'effet n'invalidait aucune unité) est **conservé tel quel**. CONS-UNIT2 est un nouvel instrument, pas une reprise.

## 1. Instrument : monde changé W'
Base : le monde et le modèle de SEG-05 / CONS-UNIT (`Seg08.build`, STAT_reorg). W' est défini ainsi :
- un **inventaire** de mots de code ;
- une exécution par **appariement le plus long**, robuste aux lettres sans appariement ;
- les flux dont le découpage le plus long diffère du découpage prévu par le générateur sont rejetés (0,4 % au contrôle).

Cinq motifs distincts sont tirés par graine :

| Type | Changement | Révision requise |
|---|---|---|
| (a) **invalide** | le mot cA n'est plus une unité. Il est remplacé par N1 = cA[0:2] et N2 = cA[2:]+w, deux unités nouvelles à effets nouveaux, présentes seules ou adjacentes. Adjacentes, la chaîne cA chevauche une vraie frontière. | abandonner cA, construire N1 et N2 |
| (b) **subdiviser** | cB se comporte comme deux unités B1 = cB[0:k] et B2 = cB[k:], d'effets distincts (B1∘B2 = ancien effet), présentes seules ou adjacentes. | subdiviser cB |
| (c) **fusionner** | la suite c1 c2 a un effet propre F, non décomposable. Ailleurs, c1 et c2 gardent leur effet. | fusionner c1·c2 |
| (d) **contexte** | l'effet de mD dépend du motif précédent (ensemble S, environ la moitié des motifs non affectés). | réviser le domaine de cD, ou créer les paires S·cD |
| (e) **non affectés** | les autres motifs sont inchangés. | conserver |

Le générateur produit des flux naturels, ou des flux où **exactement un** type d'événement est injecté (évaluation par type), ou des flux sans aucun événement.

## 2. Conditions préparées
- **CT** : adaptation seule, sans aucune révision. Unités, opérateur TREE, x0 et tête s'adaptent. C'est la référence de validité.
- **CTU** : adaptation des seules représentations d'unités, avec opérateur, x0 et tête figés. C'est le sens littéral de « adaptation des représentations sans réorganisation ».
- **C0** : révision globale, toutes les unités réévaluées. Les opérations sont les mêmes qu'en local : abandon par utilité, fusion de paires adjacentes fréquentes, subdivision et révision du domaine sur incohérence en contexte, modification de la représentation.
- **C1** : révision locale guidée par l'erreur. La détection est **sans oracle** :
  - unités dont la prédiction isolée après le préfixe diffère de la conséquence observée ;
  - **lacunes** : suites de lettres en repli mal prédites. Elles signalent les unités dont la lacune est un préfixe ou un suffixe, candidates à la subdivision.
  - Seules les unités signalées et celles créées par la révision sont plastiques.
- **C2** : C1 avec rejeu d'expériences anciennes, **revérifiées par exécution** dans W'.
- **C4** : « adapter d'abord, réviser ensuite ». Ronde 1 en adaptation seule (comme CT), puis détection et révision locale de ce qui reste faux aux rondes 2–3.
- **CO** : C1 avec la liste exacte des unités affectées. C'est le seul accès à l'oracle.
- **REF** : bibliothèque oracle de W' (inventaire et paires S·cD), adaptée au même budget. C'est une **référence privilégiée de résolubilité**, pas une condition à évaluer.

**Absence de fuite.** La liste oracle n'est accessible que par `World.affected()`. Pendant la détection et la révision des conditions non oracle, le monde est **scellé** : tout accès lève une exception. C'est vérifié par un contrôle.

## 3. Mesures (simultanées)
- **Exactitude par type** (a, b, c, d, aucun) sur des flux où un seul événement est injecté (K = 2–4), avant et après.
- **Unités affectées** (vérité du générateur, évaluation seulement) : correctes, abandonnées ou fausses actives.
  - Une unité est correcte dans W' si elle est cohérente en contexte sur toutes ses occurrences et si sa prédiction isolée est correcte.
- **Unités non affectées et correctes avant le changement** : conservées et correctes, ou abandonnées.
- **Réparation structurelle** :
  - N1, N2 actives et cA abandonnée ;
  - B1, B2 actives ;
  - F active ;
  - paires S·cD ou domaine de cD révisé.
- **Détection** : rappel et précision par rapport aux **unités fausses au moment de la détection**, déterminées par la vérité de W' et non par l'étiquette « touchée » de CONS-UNIT.
- **Coûts** : requêtes de détection, d'expériences de révision et de rejeu.
- **Correction et conservation sont toujours rapportées ensemble.** Préserver sans réviser n'est pas un succès : une condition qui conserve tout mais laisse a–d au niveau de CT échoue.

## 4. Contrôle de validité CT (exécuté, 2 lexiques, graine 1, construction 3 000 maj.)
Voir `consunit2/validite_CT.txt`. Exactitude sur des flux où un seul événement est injecté (a / b / c / d / aucun) :

| Condition | Lexique | Maj. par ronde | a | b | c | d | aucun | Conservation |
|---|---|---|---|---|---|---|---|---|
| CT | 31 | 300 | 0,72 | 0,84 | 0,90 | 0,94 | 0,94 | 0,85 |
| CT | 37 | 300 | 0,90 | 0,79 | 0,88 | 0,88 | 0,96 | 1,00 |
| CT | 31 | 900 | 0,82 | 0,96 | 0,95 | 0,96 | 0,99 | 0,85 |
| CTU | 31 | 300 | 0,48 | 0,67 | 0,82 | 0,78 | 0,93 | 0,85 |
| CTU | 37 | 300 | 0,55 | 0,54 | 0,63 | 0,57 | 0,87 | 1,00 |
| REF | 31 / 37 | 300 | ≥ 0,99 | 1,00 | 1,00 | ≥ 0,99 | 1,00 | 1,00 |

- **Résoluble.** REF ≥ 0,99 partout : avec les bonnes unités, le modèle résout W' au même budget.
- **L'exigence « CT < 0,80 par type » n'est pas satisfaite en général.**
  - À 300 mises à jour par ronde, elle ne l'est que pour a (lexique 31) et b (lexique 37).
  - À trois fois ce budget, CT atteint 0,95 sur b, c et d, et 0,82 sur a.
  - Quand il est plastique, l'opérateur TREE neuronal **absorbe** l'idiome (c), la dépendance au contexte (d) et, via les lettres en repli, la subdivision (b). Seul (a) résiste nettement : écart à REF de +0,18 à 900 mises à jour.
- **CTU (opérateur figé) reste sous 0,80** pour a, b et d dans les deux lexiques, et pour c dans un sur deux. En revanche, l'exactitude « aucun » baisse (0,87–0,93) : ajuster les vecteurs d'unités partagés dégrade les tâches non affectées.
- **Conclusion.** Tel quel, l'instrument ne garantit pas que l'adaptation sans réorganisation soit insuffisante quand l'opérateur est plastique et que le budget est suffisant. C'est vrai pour (a) et pour CTU. Les corrections du §7 sont à trancher **avant** le gel.

## 5. Critères proposés (à geler avant toute campagne)
- **Validité, par type t ∈ {a, b, c, d}.** L'instrument est valide pour t si :
  - REF(t) ≥ 0,95 (résoluble) ;
  - **REF(t) − CT(t) ≥ 0,10** dans au moins 5/6 exécutions ;
  - CT conserve les unités non affectées (≥ 0,90).
  
  L'exigence absolue CT(t) < 0,80, envisagée d'abord, n'est **pas** satisfaite par c et d (§4). Elle est remplacée par un écart à la référence. Les types sans écart sont déclarés non informatifs.
- **CU2-1, correction et conservation.** Pour une condition de révision X ∈ {C1, C2, C4} et chaque type valide :
  - X(t) − CT(t) ≥ +0,05 ;
  - conservation des unités non affectées ≥ 0,90 ;
  - exactitude « aucun » ≥ 0,95.
  
  Les trois conditions sont requises dans au moins 5/6 exécutions.
- **CU2-2, réparation structurelle** : l'opération attendue (abandon, subdivision, fusion, domaine ou paires) est présente dans au moins 4/6 exécutions, par type.
- **CU2-3, détection** : rappel ≥ 0,70 et précision ≥ 0,50 par rapport aux unités fausses au moment de la détection.
- **CU2-4, rejeu (descriptif)** : C2 − C1 et C4 − C1.

## 6. Pilote borné proposé (NON lancé)
- **Exécutions** : 3 lexiques (31, 37, 41) × 2 initialisations × 8 conditions (CT, CTU, C0, C1, C2, C4, CO, REF), soit 48 exécutions.
- **Budget** : construction 3 000 maj., 3 rondes × 300 maj. d'adaptation. Environ 4 minutes par exécution après une construction partagée, chaque JVM restaurant le même instantané.
- **Arrêt** : si moins de 2 types sont valides selon le critère de §5, le rapport est « instrument non informatif ». On corrige alors l'instrument (§7) avant toute autre mesure.

## 7. Corrections d'instrument envisagées si CT reste trop proche de REF
1. **Évaluer CTU comme référence principale** de « l'adaptation des représentations ». L'opérateur figé ne peut pas absorber l'idiome ni le contexte, ce qui est plus fidèle à la directive. CT reste rapporté.
2. **Contexte plus riche pour (d)** : trois classes de contexte, et plusieurs motifs dépendants du contexte. **Plusieurs idiomes pour (c)**, qui augmentent la charge sur un opérateur unique.
3. **Densité d'événements** : la proportion de flux avec événement à l'entraînement (50 %) favorise l'absorption par l'opérateur. Une densité plus faible, plus réaliste, rendrait la révision plus nécessaire. À fixer avant gel.
4. **Budget** : vérifier si l'écart REF − CT se referme avec plus de mises à jour (essai CT à 3 × 900 maj., §4).

## 8. Limites
- Un seul générateur (SEG-05). Opérations de révision symboliques, décision par utilité et cohérence.
- Le contrôle de validité porte sur 2 lexiques × 1 initialisation : il est indicatif.
- La séparation entre adaptation de l'opérateur et révision des unités est elle-même une question architecturale. Un opérateur assez riche peut absorber une partie de la structure, ce qui n'est pas un échec de l'instrument mais doit être mesuré.
