# V21 — Rapport EWC-02 (diagnostic borné à faibles coefficients, chaîne P2, graine 1)

Préenregistrement : `PREREGISTRATION_V21_EWC02.md` (gelé, `freeze-ewc02.txt`) ; audit des échelles : `ewc02/AUDIT_ECHELLES.txt`. Verdicts EWC-01 inchangés. 9 exécutions (E1, E2, E3 × λ ∈ {0,001 ; 0,01 ; 0,1}), 1 graine, partitions de diagnostic uniquement. Références E0/E5/J : EWC-01 (E0 : A,B,C finaux = 0,099 / 0,181 / 0,990 ; moyenne 0,423 ; anciennes tâches 0,140 ; B maîtrisée en 30 720 exemples, C en 20 480).

## Audit des échelles (avant le pilote)
Fisher brute moyenne 3,58e-4 ; λ_norm d'EWC-01 (1, 10, 100) = λ_brut 2,8e3–2,8e5. Perte moyenne par exemple 7,2 au début de REL_ID, norme du gradient de perte ≈ 14,6 (clippé à 1), gradient de consolidation à déplacement 0,025/paramètre : ×0,19 (λ = 0,1), ×1,9 (λ = 1), ×19 (λ = 10) du gradient de perte. Conventions cohérentes (moyenne par exemple, pénalité sans division par le lot, avant le clipping). Les λ d'EWC-01 plaçaient donc la pénalité au-dessus de la perte : la perte de plasticité observée est cohérente avec ce régime (hypothèse, désormais testée aux faibles λ).

## Résultats
| cond | λ | B maîtrisée (ex.) | C maîtrisée (ex.) | acc finales [A,B,C] | moyenne finale | anciennes (A,B) après C | compromis |
|---|---|---|---|---|---|---|---|
| E1 | 0.001 | True (40960) | True (15360) | [0.144, 0.215, 0.971] | 0.443 | 0.179 | non |
| E1 | 0.01 | True (46080) | True (25600) | [0.165, 0.264, 0.978] | 0.469 | 0.215 | non |
| E1 | 0.1 | False (80000) | False (120000) | [0.468, 0.381, 0.815] | 0.555 | 0.424 | non |
| E2 | 0.001 | True (35840) | True (25600) | [0.118, 0.288, 0.985] | 0.464 | 0.203 | non |
| E2 | 0.01 | True (30720) | True (35840) | [0.170, 0.179, 0.981] | 0.443 | 0.174 | non |
| E2 | 0.1 | False (80000) | False (120000) | [0.568, 0.294, 0.926] | 0.596 | 0.431 | non |
| E3 | 0.001 | True (35840) | True (20480) | [0.129, 0.346, 0.976] | 0.484 | 0.237 | non |
| E3 | 0.01 | True (30720) | True (20480) | [0.135, 0.171, 0.973] | 0.426 | 0.153 | non |
| E3 | 0.1 | False (80000) | False (56320) | [0.428, 0.344, 0.969] | 0.580 | 0.386 | non |

## Lecture selon les règles préenregistrées
- **λ ∈ {0,001 ; 0,01}** (consolidation ≪ perte) : les nouvelles tâches sont maîtrisées dans le budget (≤ 2 × E0 pour B : 30–46 k vs seuil 61 k ; C 15–36 k) mais l'**oubli est quasi identique à E0** (anciennes 0,15–0,24 contre 0,14) : la pénalité est trop faible pour protéger.
- **λ = 0,1** : la rétention progresse (anciennes 0,39–0,43, A 0,43–0,57 contre 0,10) mais **B n'est pas maîtrisée** dans les 80 000 exemples (B à l'étape 1 : E2 0,961, E3 0,961, E1 0,888 ; B finale 0,29–0,38) et C seulement partiellement (E2 0,926 ; E3 0,969 après 56 320 exemples). **Pas de compromis exploitable** : aucun λ n'a à la fois (i) maîtrise des nouvelles tâches en ≤ 2 × E0 et (ii) anciennes ≥ 0,24 (E0 + 0,10). Le meilleur compromis apparent (E2, λ = 0,1 : moyenne finale 0,596 contre 0,423, mais B < 0,97 et C < 0,97) viole le critère d'acquisition ; la rétention partielle reste très inférieure au rejeu (E5 : A 1,00 / B 0,95).
- E1 (L2 uniforme) ≈ E2/E3 aux mêmes λ : **pas d'apport mesurable de l'information de Fisher** (E2 − E1 sur la moyenne finale : −0,000 à +0,04, < 0,05) dans cette grille ; Online ≈ classique (différences de quelques points, 1 graine) avec mémoire constante (237 834 doubles contre 475 668).
- **Verdict EWC-02 : aucun compromis stabilité–plasticité exploitable sur cette chaîne dans la grille gelée {0,001 ; 0,01 ; 0,1}** ; transition nette entre λ = 0,01 (aucune protection) et λ = 0,1 (protection partielle avec perte de plasticité). Conformément à la décision de l'utilisateur et au préenregistrement : **les expériences EWC à grande échelle sont suspendues** ; E4, étape 3, groupes et γ = 1 non lancés. Les valeurs intermédiaires (0,02–0,05) n'ont pas été testées (grille gelée) : toute exploration serait exploratoire.
- **Disponibilité du mécanisme** : `Consolidation.java` reste le composant générique de toutes les architectures (activable/désactivable indépendamment par groupe de paramètres : `groupMultiplier`, `freeze` ; testé sur les systèmes associatif/procédural et l'échange : `mem01/selftest-latent.txt`). Une suspension scientifique n'est pas une indisponibilité.
