# REPORT V21 — SEG-04 : proposition statistique et sélection fonctionnelle des unités — 2026-12-06
Protocole : `PREREGISTRATION_V21_SEG04.md` + addendum 1 (phase V′, T3 à budget apparié), `freeze-seg04.txt`.
- Validation de l'instrument : `seg04/V/REPORT_PHASE_V.md`. V a échoué sur SEQ (budget de recherche non apparié). V′ a été validée.
- Pilote P1 : 15 exécutions, classes `/tmp/icl-rel47`, journaux `seg04/P1/`, synthèse `seg04/P1/summary.txt`. **Exploratoire, borné.**

## Résultats
Colonnes :
- **T3b** : T3 à budget de 8 candidats, mesure principale ; T3bh : hasard ; T3 : sans budget ; nev0 : candidats évalués sans budget.
- **nrK2av / nrK2** : nouvelles réalisations avant / après expérience.
- **act / vrais** : candidats actifs / vrais mots actifs.
- **comp** : compositions par flux de 3 mots.
- **req** : requêtes à l'environnement, sélection comprise.

| condition | K3 | K6 | K8 | T3b | T3bh | T3 | nev0 | mots | F1 | u/m | comp | subS | subL | nrK2av | nrK2 | nrK3 | act | vrais | req | secs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0_i1_w17 | 0.2 | 0.145 | 0.175 | 0.25 | 0.19 | 0.35 | 26.94 | 0.956 | 0.305 | 4.033 | 12.1 | 0.285 | 0.17 | 0.14 | 0.15 | 0.175 | 0 | 0 | 48000 | 213 |
| S0_i2_w3 | 0.205 | 0.21 | 0.16 | 0.235 | 0.205 | 0.325 | 28.8 | 0.933 | 0.286 | 4.33 | 12.99 | 0.48 | 0.215 | 0.39 | 0.465 | 0.21 | 0 | 0 | 48000 | 226 |
| S0_i3_w5 | 0.125 | 0.165 | 0.16 | 0.245 | 0.173 | 0.38 | 26.9 | 0.978 | 0.311 | 3.96 | 11.88 | 0.375 | 0.175 | 0.27 | 0.225 | 0.145 | 0 | 0 | 48000 | 206 |
| S1_i1_w17 | 1.0 | 0.825 | 0.78 | 0.81 | 0.286 | 0.81 | 4.77 | 1.0 | 0.86 | 0.837 | 2.51 | 0.995 | 1.0 | 0.18 | 0.65 | 0.555 | 60 | 15 | 48200 | 57 |
| S1_i2_w3 | 1.0 | 0.695 | 0.755 | 0.745 | 0.258 | 0.745 | 4.84 | 1.0 | 0.909 | 0.888 | 2.665 | 0.995 | 0.995 | 0.06 | 0.96 | 0.79 | 60 | 15 | 48200 | 52 |
| S1_i3_w5 | 1.0 | 0.68 | 0.66 | 0.805 | 0.276 | 0.805 | 4.7 | 1.0 | 0.844 | 0.82 | 2.46 | 1.0 | 0.99 | 0.31 | 0.97 | 0.875 | 60 | 15 | 48200 | 60 |
| S2_i1_w17 | 1.0 | 0.895 | 0.83 | 0.895 | 0.312 | 0.895 | 5.27 | 1.0 | 0.928 | 0.91 | 2.73 | 1.0 | 1.0 | 0.175 | 0.72 | 0.61 | 36 | 15 | 48400 | 58 |
| S2_i2_w3 | 1.0 | 0.795 | 0.73 | 0.92 | 0.299 | 0.92 | 5.51 | 1.0 | 0.966 | 0.957 | 2.87 | 0.995 | 1.0 | 0.045 | 0.98 | 0.82 | 30 | 15 | 48400 | 58 |
| S2_i3_w5 | 1.0 | 0.755 | 0.78 | 0.865 | 0.293 | 0.865 | 5.04 | 1.0 | 0.895 | 0.873 | 2.62 | 1.0 | 1.0 | 0.25 | 0.96 | 0.915 | 39 | 15 | 48400 | 51 |
| S3_i1_w17 | 0.665 | 0.275 | 0.25 | 0.645 | 0.264 | 0.715 | 13.34 | 1.0 | 0.491 | 2.063 | 6.19 | 0.515 | 0.62 | 0.11 | 0.53 | 0.335 | 19 | 7 | 48400 | 105 |
| S3_i2_w3 | 0.72 | 0.38 | 0.38 | 0.665 | 0.274 | 0.765 | 12.4 | 0.967 | 0.512 | 1.953 | 5.86 | 0.48 | 0.65 | 0.5 | 0.905 | 0.655 | 21 | 6 | 48400 | 108 |
| S3_i3_w5 | 0.295 | 0.17 | 0.165 | 0.53 | 0.206 | 0.65 | 15.45 | 1.0 | 0.428 | 2.363 | 7.09 | 0.37 | 0.275 | 0.195 | 0.49 | 0.24 | 25 | 3 | 48400 | 124 |
| S4_i1_w17 | 1.0 | 0.88 | 0.875 | 1.0 | 0.326 | 1.0 | 6.0 | 1.0 | 1.0 | 1.0 | 3.0 | 1.0 | 1.0 | 0.27 | 0.96 | 0.905 | 15 | 15 | 48200 | 49 |
| S4_i2_w3 | 1.0 | 0.925 | 0.905 | 1.0 | 0.313 | 1.0 | 6.0 | 1.0 | 1.0 | 1.0 | 3.0 | 1.0 | 1.0 | 0.17 | 0.95 | 0.88 | 15 | 15 | 48200 | 47 |
| S4_i3_w5 | 0.995 | 0.925 | 0.92 | 1.0 | 0.318 | 1.0 | 6.0 | 1.0 | 1.0 | 1.0 | 3.0 | 1.0 | 0.995 | 0.085 | 0.855 | 0.705 | 15 | 15 | 48200 | 44 |

S2 vs S1 (T3_BUDGET8) : 0.893 vs 0.787, Δ=+0.107, séparation=True -> non satisfait
S2 vs S3 (T3_BUDGET8) : 0.893 vs 0.613, Δ=+0.280, séparation=True -> satisfait
descriptif: S1 vs S0 (T3_BUDGET8) : 0.787 vs 0.243, Δ=+0.543, séparation=True -> satisfait
descriptif: S3 vs S1 (T3_BUDGET8) : 0.613 vs 0.787, Δ=-0.173, séparation=False -> non satisfait
critère unités fonctionnelles S1: 0/3
critère unités fonctionnelles S2: 0/3
critère unités fonctionnelles S3: 0/3
critère unités fonctionnelles S4: 3/3

S2_('i1', 'w17') sélection: ronde 1: gardés 43 (vrais 15), abandonnés 17 (vrais 0), changés par T2 6, AUC 1.000 ; ronde 2: gardés 36 (vrais 15), abandonnés 7 (vrais 0), changés par T2 1, AUC 1.000 | expérience: abandonnees_apres_validation=5 variantes retenues en bibliothèque=false
S2_('i2', 'w3') sélection: ronde 1: gardés 41 (vrais 15), abandonnés 19 (vrais 0), changés par T2 9, AUC 0.997 ; ronde 2: gardés 30 (vrais 15), abandonnés 11 (vrais 0), changés par T2 4, AUC 1.000 | expérience: abandonnees_apres_validation=5 variantes retenues en bibliothèque=true
S2_('i3', 'w5') sélection: ronde 1: gardés 48 (vrais 15), abandonnés 12 (vrais 0), changés par T2 6, AUC 1.000 ; ronde 2: gardés 39 (vrais 15), abandonnés 9 (vrais 0), changés par T2 4, AUC 1.000 | expérience: abandonnees_apres_validation=5 variantes retenues en bibliothèque=true
S3_('i1', 'w17') sélection: ronde 1: gardés 27 (vrais 7), abandonnés 33 (vrais 0), changés par T2 3, AUC 0.981 ; ronde 2: gardés 19 (vrais 7), abandonnés 8 (vrais 0), changés par T2 2, AUC 0.993 | expérience: abandonnees_apres_validation=4 variantes retenues en bibliothèque=false
S3_('i2', 'w3') sélection: ronde 1: gardés 28 (vrais 6), abandonnés 32 (vrais 0), changés par T2 5, AUC 1.000 ; ronde 2: gardés 21 (vrais 6), abandonnés 7 (vrais 0), changés par T2 1, AUC 0.947 | expérience: abandonnees_apres_validation=6 variantes retenues en bibliothèque=false
S3_('i3', 'w5') sélection: ronde 1: gardés 32 (vrais 3), abandonnés 28 (vrais 0), changés par T2 8, AUC 0.982 ; ronde 2: gardés 25 (vrais 3), abandonnés 7 (vrais 0), changés par T2 7, AUC 0.816 | expérience: abandonnees_apres_validation=5 variantes retenues en bibliothèque=true
S1_('i1', 'w17') AUC utilité (sans abandon) T1+T2=1.000 | expérience: variantes retenues en bibliothèque=false
S1_('i2', 'w3') AUC utilité (sans abandon) T1+T2=1.000 | expérience: variantes retenues en bibliothèque=true
S1_('i3', 'w5') AUC utilité (sans abandon) T1+T2=1.000 | expérience: variantes retenues en bibliothèque=true

## Verdicts (critères figés)
- **C1, effet de la sélection (S2 vs S1)** : T3b 0,893 contre 0,787, Δ = +0,107, unités séparées. **Non satisfait** (seuil Δ ≥ 0,15).
- **C2, effet de la proposition statistique (S2 vs S3)** : 0,893 contre 0,613, Δ = +0,280, séparées. **Satisfait.**
- **Critère « unités fonctionnelles découvertes » pour S2 : 0/3.**
  - Satisfaits : T3b ≥ 0,85 (0,865–0,92) ; substitution ≥ 0,995 ; nouvelles réalisations ≥ 0,80 dans 2/3 (0,98 et 0,96).
  - Limitant : **K8 0,73–0,83 < 0,85**, et nouvelles réalisations 0,72 dans l'unité (1, 17).
  - La référence privilégiée S4 obtient 3/3 (K8 0,875–0,92).

## Analyse
1. **La sélection fonctionnelle fait ce qu'elle doit, mais l'effet reste modeste.**
   - Elle n'a jamais abandonné un vrai mot (0 sur 6 rondes).
   - Elle a abandonné 24–30 candidats sur 45, et l'AUC de l'utilité pour les vrais mots vaut 0,997–1,000.
   - T2 change 1 à 9 décisions par ronde : la seconde tâche influence bien la sélection.
   - Effets : F1 des frontières 0,84–0,91 → 0,90–0,97 ; K6 +0,08 ; T3b +0,11.
   - Les 15–24 candidats restants ne sont pas des mots du générateur. La plupart sont des **regroupements de mots** (unités/mots = 0,87–0,96, F1 élevé), fonctionnellement valides et non pénalisés.
2. **La proposition est le facteur dominant.** Les candidats aléatoires (S3) ne contiennent que 3–7 vrais mots. La sélection les conserve tous, mais ne peut pas créer les unités manquantes.
   - S3 est **pire que S1 sans sélection** (T3b 0,61 contre 0,79), avec un découpage proche des lettres : 2,0–2,4 unités par mot.
   - **La fréquence n'est pas une preuve**, mais la proposition statistique (variété d'accesseurs) couvre 100 % des vrais mots parmi 60 candidats, contre 40–47 % pour l'aléatoire.
3. **Composition profonde (K8)** : S1/S2 restent en dessous de S4 (0,66–0,83 contre 0,875–0,92). Les unités multi-mots et les découpages résiduels erronés font que les flux longs ne sont pas tous découpés en unités qui se composent.
4. **Solutions dégénérées** (réponse au §6 de la directive) :
   - **lettres (S0)** : 12–13 compositions par flux, K8 0,16–0,18, T3b 0,24 (hasard 0,19) ;
   - **séquence entière (SEQ, phase V)** : T3 possible seulement par recherche exhaustive (≈ 110 candidats), composition nulle au-delà de 2 mots ;
   - **regroupements plus grands que le mot (W2, phase V)** : K8 0,30–0,34.

   Les unités intermédiaires (mots ou petits regroupements) ont donc un **avantage fonctionnel mesurable** : composition, localisation à coût fixe, nouvelles réalisations.
5. **Nouvelles réalisations avec expérience** : après 20 flux et 60 expériences, avec mise à jour des plongements d'unités seuls, on obtient 0,72–0,98 pour S2, 0,65–0,97 pour S1 et 0,86–0,96 pour S4. Quand la proposition a capté la variante retenue, l'unité est intégrée ; dans l'unité (1, 17), elle ne l'a pas captée (variantes en bibliothèque : false).
6. **Coûts** :
   - requêtes : 48 400 dans tous les bras, dont 400 pour la sélection ;
   - temps : 51–58 s pour S1/S2, contre 206–226 s pour S0 (flux de lettres plus longs à composer) ;
   - compositions par flux : 2,6–2,9 pour S2 contre 12–13 pour S0.

## Interprétation
- Dans cet instrument, **proposer des unités à partir de régularités statistiques, puis les filtrer par leur utilité fonctionnelle sur des expériences indépendantes** produit des unités de la taille du mot ou de petits regroupements. Ces unités sont composables par l'opérateur TREE, localisables dans un flux, substituables par fonction et extensibles par l'expérience.
- C'est un résultat **exploratoire et partiel** : le critère préenregistré n'est pas atteint, à cause de la composition à K8, et l'apport propre de la sélection (+0,11) reste sous le seuil.
- La proposition statistique (C2) est l'ingrédient nécessaire.
- Le lexique est un code préfixe-libre artificiel. La proposition par variété d'accesseurs est un mécanisme symbolique, non appris. L'opérateur, les plongements et l'utilité sont neuronaux.

## Suites proposées (non lancées)
- Sélection itérée avec opérations de fusion et de subdivision (interface `Lib` déjà implémentée et testée) pour corriger les regroupements qui gênent K8.
- Régimes développementaux D0–D3 sur S2, maintenant que l'instrument est apprenable.
- Proposition apprise (neuronale) au lieu de la variété d'accesseurs.
