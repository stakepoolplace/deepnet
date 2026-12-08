# PRÉENREGISTREMENT (diagnostic) V21 — HCMT-01 : apprenabilité de l'instrument, échelle P0–P6 — 2026-12-07
Directive « Première validation expérimentale de HCMT », §5. **Diagnostic exploratoire** : monde 0 (développement), graine 1, aucune partition confirmatoire (mondes 1–3) utilisée.
- Écrit avant toute exécution de l'échelle.
- Code : `HcmtRun` (classes `/tmp/icl-rel68`). Audit préalable : `hcmt/audit/audit-hcmtrun.txt`.
- Unités fournies (PROVIDED, privilégiées) sauf P6. Option `+local` : unités encodées par leurs seuls jetons, ce qui supprime le relais du niveau 0 (audit).
- Budget : 6 000 mises à jour (lot 16), évaluation toutes les 500.

| Étape | Exécution | Mesure | Porte |
|---|---|---|---|
| P0 jetons | J1 `H2+local+noans` (jetons + prédiction conceptuelle, sans réponse) | exactitude intra-mot (jeton suivant déterminé par le préfixe du mot) | ≥ 0,95 |
| P1 unités fournies | J1 | sonde linéaire de la forme (contrôle, triviale avec unités locales) ; sonde fonctionnelle sur synonyme retenu (hasard 1/12) | forme ≥ 0,95 ; synonyme : rapporté |
| P2 prédiction entre unités | J1 | top-1 du concept suivant parmi les unités de l'épisode, par identité de forme, comparé à la référence bigramme de types (plafond prévisible) ; effondrement | ≥ référence − 0,05 ; E_sd ≥ 0,2 et E_cos ≤ 0,9 (E et cible EMA) |
| P3 composition | J2 `H0` COMP ; J3 `H2+local` COMP | VAL/COMP | ≥ 0,77 (meilleure référence 0,569 + 0,20) |
| P4 récupération associative | J4 `H0` ASSOC ; J5 `H5+local` ASSOC | VAL/ASSOC | ≥ 0,42 (0,222 + 0,20) |
| P5 conjoint | J6 `H0` ALL ; J7 `H2+local` ALL | VAL par type | COMP ≥ 0,77 ; ASSOC ≥ 0,42 ; CTX ≥ 0,73 (sans contexte 0,527 + 0,20) ; ASSOC_COMP ≥ 0,46 (0,259 + 0,20) |
| P6 unités découvertes | J8 `H2+local` SURPRISAL ALL | VAL par type | ≥ P5 (J7) − 0,10 par type |

## Règles
- **Apprenabilité** : une étape est dite apprenable si au moins une architecture franchit sa porte.
- **Si H0 échoue aussi** : l'instrument, le budget ou l'optimisation sont en cause. Une étape où aucune architecture ne franchit la porte n'autorise aucune comparaison architecturale (leçon de GW-01) : on adapte l'instrument ou le budget **avant** tout pilote, par un addendum déclaré.
- **Pilote H0/H1/H2** : préenregistré séparément, budgets fixés sur ces données de développement.
- **Fuite et contournement** : causalité vérifiée par `HcmtTest` (42/42) et l'audit ; intervention « seule la dernière unité » et neutralisation rapportées à la fin de chaque exécution.

## Addendum A1 (2026-12-07 13 h, déclaré ; écrit après avoir vu les valeurs intermédiaires à 500 mises à jour, intra-mot 0,70–0,80)
- **Erreur de conception de la porte P0** : le seuil 0,95 supposait que la lettre suivante d'un mot est déterminée par son préfixe. Or plusieurs mots partagent un même préfixe : le code est sans préfixe entre mots complets, mais pas entre débuts de mots.
- **Plafond calculé** : oracle bayésien sur le préfixe du mot, fréquences de TRAIN (`hcmt/ladder/IntraOracle.java.txt`). Il vaut 0,866 (monde 0), 0,832, 0,847 et 0,884 (mondes 1–3).
- **Porte P0 corrigée** : intra-mot ≥ plafond − 0,03, soit ≥ 0,836 pour le monde 0.
- **Limite** : le contexte de l'épisode peut parfois dépasser ce plafond, par exemple les clés déjà vues dans ASSOC_COMP. Une valeur supérieure à 0,866 n'est donc pas une anomalie.
- **Portes inchangées** : P1 à P6.

## Addendum A2 (2026-12-07 14 h 30, déclaré après l'échelle P0–P6, avant tout pilote)
- **Constat** (6 000 mises à jour) :
  - **Composition non apprise par aucune architecture** : VAL/COMP H0 0,487 et H2+local 0,480 (porte 0,77, inférieurs à la référence « sac d'unités » 0,569) ; ASSOC_COMP ≤ 0,21.
  - Les courbes montent encore à 6 000, surtout la hiérarchique (0,39 → 0,48 sur les 1 000 dernières).
  - Conformément à la règle (leçon de GW-01), **aucune comparaison architecturale sur la composition** n'est autorisée en l'état.
- **Diagnostic P3bis (COMP seul, monde 0, graine 1)** pour départager :
  1. le budget : H0 et H2+local à 16 000 ;
  2. l'opérateur TREE : H3+local à 8 000 ;
  3. l'information intermédiaire : `+cons`, états après chaque mot, **privilégiés**, donnés au plat comme à la hiérarchie ; H0+cons et H2+local+cons à 8 000.
- **Porte inchangée** : VAL/COMP ≥ 0,77. Une condition qui la franchit fixe le régime évaluable du pilote. Si seules les conditions `+cons` la franchissent, le pilote est mené avec l'information intermédiaire fournie à **tous** les bras, et cette information privilégiée est déclarée dans chaque conclusion.
- Classes : `/tmp/icl-rel69`. `HcmtRun` contient en plus les témoins plats H0B/H0BP et les mesures de substituabilité ; les conditions ci-dessus ne changent pas de sémantique.
