# REPORT V21 — SEG-NEURAL : proposition neuronale des unités intégrée à SEG-05 — 2026-12-06 (nuit)
Protocole figé : `PREREGISTRATION_V21_SEGNEURAL.md` (`freeze-segneural.txt`).
- 42 exécutions du pilote et 3 tests techniques N3.
- Journaux `segneural/P1/`, `segneural/n3/` ; analyse `segneural/analyze.py` ; synthèse `segneural/summary.txt`. Contrôles 13/13.
- Lexiques neufs : 31, 37, 41, 43, 47, 53.

## Écart de contrôle découvert à l'analyse (déclaré)
- **Le budget N2 n'est pas toujours de 60.** La règle de découpage conçue produit, sur certains lexiques, moins de 60 fragments distincts de 2–8 lettres : 39, 42, 47, 57 ou 60 candidats. Les contrôles techniques (lexique 61) avaient 60.
- N0n, aléatoire apparié aux longueurs de N2, a **le même nombre** de candidats que N2 ; c'est donc le contrôle à budget égal pour SN2.
- Pour SN1 et SN3, N2 est comparé à N1 et N0 qui ont 60 candidats. N2 dispose donc d'**au plus** autant de candidats. Le critère est évalué tel quel.

## Résultats
| bras | N init | rappel init | précision valide init | vrais mots actifs | candidats | précision valide finale | fragments finaux | F1 | unités/mot | T3b | K1–4 | K8 | subst. même effet | subst. ressemblant | nouv. réal. K2 | conservation chgt | K3 après chgt | req. réorg. | secs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N0_single (n=6) | 60.00–60.00 | 0.27–0.67 | 0.12–0.28 | 4.00–10.00 | 16.00–22.00 | 0.40–0.72 | 5.00–12.00 | 0.48–0.74 | 1.36–1.99 | 0.56–0.93 | 0.61–0.92 | 0.15–0.41 | 0.33–0.89 | 0.40–0.92 | 0.48–0.86 | 0.70–0.80 | 0.58–0.93 | 0.00–0.00 | 182.00–317.00 |
| N0_reorg (n=6) | 60.00–60.00 | 0.27–0.67 | 0.12–0.28 | 12.00–15.00 | 26.00–29.00 | 0.55–1.00 | 0.00–13.00 | 0.80–0.94 | 0.92–1.23 | 0.89–0.95 | 0.97–1.00 | 0.63–0.91 | 0.98–1.00 | 0.93–1.00 | 0.84–1.00 | 0.48–0.68 | 0.88–0.96 | 5204.00–5726.00 | 152.00–256.00 |
| N0n_single (n=6) | 39.00–60.00 | 0.27–0.53 | 0.12–0.33 | 3.00–8.00 | 16.00–29.00 | 0.17–0.50 | 10.00–24.00 | 0.51–0.65 | 1.56–1.89 | 0.65–0.92 | 0.66–0.92 | 0.16–0.40 | 0.43–0.83 | 0.46–0.88 | 0.26–0.85 | 0.63–0.82 | 0.58–0.95 | 0.00–0.00 | 175.00–329.00 |
| N1_single (n=6) | 60.00–60.00 | 0.87–1.00 | 0.78–0.98 | 13.00–15.00 | 36.00–43.00 | 0.97–1.00 | 0.00–1.00 | 0.80–0.91 | 0.83–0.91 | 0.82–0.89 | 0.98–1.00 | 0.57–0.89 | 0.95–1.00 | 0.98–1.00 | 0.89–0.98 | 0.63–0.73 | 0.99–1.00 | 0.00–0.00 | 119.00–201.00 |
| N1_reorg (n=6) | 60.00–60.00 | 0.87–1.00 | 0.78–0.98 | 15.00–15.00 | 26.00–31.00 | 0.94–1.00 | 0.00–2.00 | 0.92–0.96 | 0.90–0.95 | 0.90–0.95 | 0.99–1.00 | 0.69–0.90 | 0.99–1.00 | 0.99–1.00 | 0.94–0.99 | 0.42–0.68 | 0.94–1.00 | 5438.00–5700.00 | 124.00–209.00 |
| N2_single (n=6) | 39.00–60.00 | 1.00–1.00 | 0.25–0.51 | 15.00–15.00 | 16.00–22.00 | 0.82–1.00 | 0.00–4.00 | 0.95–0.99 | 0.98–1.00 | 0.97–1.00 | 0.99–1.00 | 0.72–0.94 | 0.99–1.00 | 0.97–1.00 | 0.93–0.98 | 0.72–0.85 | 0.99–1.00 | 0.00–0.00 | 144.00–233.00 |
| N2_reorg (n=6) | 39.00–60.00 | 1.00–1.00 | 0.25–0.51 | 12.00–15.00 | 30.00–36.00 | 0.75–1.00 | 0.00–9.00 | 0.76–0.94 | 0.88–1.07 | 0.83–0.90 | 0.97–1.00 | 0.48–0.92 | 0.95–1.00 | 0.92–1.00 | 0.90–0.97 | 0.52–0.65 | 0.91–0.99 | 5176.00–5570.00 | 148.00–226.00 |

SN1 (non-infériorité N2_reorg vs N1_reorg)
 T3b N2_reorg − N1_reorg [t3b] : moyenne -0.046, positifs 0/6, valeurs [-0.08, -0.045, -0.03, -0.035, -0.055, -0.03]
 K1–4 N2_reorg − N1_reorg [k14] : moyenne -0.004, positifs 3/6, valeurs [-0.032, 0.0, 0.002, 0.001, 0.0, 0.002]
 N2_reorg vrais mots ≥ 13 : 5/6
 → SN1 non satisfait
SN2 (N2_single vs N0_single et N0n_single)
 T3b N2_single − N0_single [t3b] : moyenne +0.236, positifs 6/6, valeurs [0.135, 0.25, 0.26, 0.42, 0.29, 0.06]
 T3b N2_single − N0n_single [t3b] : moyenne +0.181, positifs 6/6, valeurs [0.135, 0.18, 0.195, 0.16, 0.08, 0.335]
 → SN2 satisfait
SN3 (précision valide initiale N2 − N0 ≥ 0,30 dans ≥ 5/6)
 différences [0.23, 0.219, 0.133, 0.131, 0.173, 0.084] → 0/6 → SN3 non satisfait
Descriptif : contrastes supplémentaires
 T3b N2_reorg − N0_reorg [t3b] : moyenne -0.044, positifs 0/6, valeurs [-0.085, -0.05, -0.025, -0.01, -0.055, -0.04]
 T3b N1_single − N0_single [t3b] : moyenne +0.111, positifs 5/6, valeurs [0.03, 0.12, 0.16, 0.26, 0.175, -0.08]
 T3b N2_single − N1_single [t3b] : moyenne +0.125, positifs 6/6, valeurs [0.105, 0.13, 0.1, 0.16, 0.115, 0.14]
 conservation N2_reorg − N1_reorg [consU] : moyenne -0.007, positifs 1/6, valeurs [-0.009, -0.032, 0.229, -0.105, -0.028, -0.097]
 précision finale N2_reorg − N1_reorg [precF] : moyenne -0.042, positifs 1/6, valeurs [-0.25, 0.0, 0.065, 0.0, 0.0, -0.065]
Budget effectif (N init) par bras : {'N0_single': [60], 'N0_reorg': [60], 'N0n_single': [39, 42, 47, 57, 60], 'N1_single': [60], 'N1_reorg': [60], 'N2_single': [39, 42, 47, 57, 60], 'N2_reorg': [39, 42, 47, 57, 60]}
NOUVEAU_LEXIQUE (200 flux) moyenne sur les 42 exécutions (n, rappel, précision valide) :
  N1: n 60.0 rappel 1.000 (min 1.000) précision 0.417
  N0: n 60.0 rappel 0.422 (min 0.267) précision 0.169
  N2_neuf: n 56.5 rappel 0.956 (min 0.867) précision 0.280
  N2_transfere: n 45.3 rappel 0.989 (min 0.933) précision 0.363

### N3, décision de découpage apprise (test technique, lexiques 31, 37 et 41)
| lexique | récompense (par 50 maj.) | AUC de la coupure apprise, avant → après | AUC de la règle conçue (N2) | précision valide N3 / N2 / N1 | rappel N3 | requêtes d'exécution |
|---|---|---|---|---|---|---|
| 31 | 0,56 → 1,00 | 0,34 → 0,994 | 0,994 | 0,88 / 0,51 / 0,92 | 1,00 | 29 588 |
| 37 | 0,71 → 0,98 | 0,43 → 0,983 | 0,985 | 0,92 / 0,44 / 0,87 | 1,00 | 27 240 |
| 41 | 0,62 → 0,83 | 0,59 → 0,946 | 0,953 | 0,60 / 0,25 / 0,78 | 1,00 | 26 072 |

## Verdicts (critères figés)
- **SN1, non-infériorité de N2 sous réorganisation : non satisfait.**
  - T3_BUDGET8 : N2_reorg − N1_reorg = −0,046, négatif dans 6/6 (de −0,03 à −0,08).
  - K1–4 : −0,004, conforme.
  - Vrais mots ≥ 13 : 5/6.
- **SN2, apport de la proposition neuronale sans opérations constructives : satisfait.**
  - N2_single − N0_single = +0,236 (6/6).
  - N2_single − N0n_single = +0,181 (6/6), contrôle à budget et longueurs appariés.
- **SN3, précision « unité valide » initiale (N2 − N0 ≥ 0,30) : non satisfait** (0/6 ; écarts de +0,08 à +0,23). N2 propose les 15 vrais mots dans 6/6 lexiques (rappel 1,00), mais avec beaucoup de fragments (précision 0,25–0,51).

## Observations (hors critères)
1. **La proposition neuronale avec sélection unique est la meilleure configuration du pilote.**
   - N2_single : T3b 0,97–1,00, F1 0,95–0,99, 15/15 vrais mots, unités par mot 0,98–1,00 et substitution ≥ 0,97.
   - C'est au-dessus de N1_single (T3b 0,82–0,89, +0,125, 6/6) et de N1_reorg (0,90–0,95).
   - Raison probable : N2 propose les mots entiers et peu de regroupements ; la sélection écarte les fragments.
2. **La réorganisation dégrade N2** : N2_reorg est à 0,83–0,90, contre 0,97–1,00 pour N2_single.
   - Les fusions ajoutent 15–20 regroupements, avec des fragments résiduels (jusqu'à 9) ; F1 et T3b baissent.
   - La réorganisation est utile quand la proposition est mauvaise (N0 : +0,30, comme dans SEG-05), mais nuisible quand elle est déjà bonne.
   - SN1 compare les deux bras réorganisés, d'où son échec. Il ne mesure pas la qualité de la proposition N2 elle-même.
3. **Changement du monde** : la conservation reste faible dans tous les bras (0,42–0,85), ce qui motive CONS-UNIT.
4. **Nouveau lexique, 200 flux d'expérience** (niveau proposition) :
   - rappel N1 1,00, N2 transféré 0,99, N2 neuf 0,96, N0 0,42 ;
   - précision N1 0,42, N2 transféré 0,36, N2 neuf 0,28.
   - Le transfert des modèles de langage améliore légèrement la proposition sur un lexique neuf.
5. **N3** : la décision de coupure apprise à partir de la seule cohérence d'exécution égale l'AUC de la règle conçue et propose des unités plus valides que N2 (regroupements de mots entiers).
   - Elle coûte environ 27 000 requêtes d'exécution, contre 0 pour N2.
   - Sur le lexique 41, la récompense n'a pas convergé en 400 mises à jour.

## Distinction et limites
- **N2 est une découverte autonome** : aucune frontière n'est fournie, mais la règle de découpage est conçue.
- **N3 est un apprentissage du mécanisme de découverte**, validé techniquement seulement.
- Les opérations de réorganisation restent symboliques.
- Suite suggérée, non lancée : un pilote N3 préenregistré, avec un budget exactement apparié à N candidats (compléter ou tronquer), et une réorganisation conditionnelle, déclenchée seulement si l'utilité de la bibliothèque est insuffisante.
