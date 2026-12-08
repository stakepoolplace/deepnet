# REPORT V21 — MLC-S1 G4 : pondération apprise des objectifs intermédiaires — 2026-12-06
Protocole figé : `PREREGISTRATION_V21_MLCS1G4.md` (`freeze-mlcs1g4.txt`).
- 24 exécutions sur le PC distant : G4 et G4e pour les graines 1–6 ; G0–G3 pour les graines 4–6.
- Les graines 1–3 de G0–G3 reprennent celles de `REPORT_V21_MLCS1GEN.md`.
- Journaux `mlcs/g4/run/`, analyse `mlcs/g4/analyze.py`, synthèse `mlcs/g4/summary.txt`. Contrôles 11/11.

## Résultats
| bras | maîtrise stable s1–s6 | np6 | np7 | interventions min | sonde clé couche1 (moy) | cibles aux (moy) | secs (moy) |
|---|---|---|---|---|---|---|---|
| G0 | 4500 / -1 / -1 / -1 / 3250 / 4750 | 0.31 0.66 0.49 0.34 0.64 0.30 | 0.29 0.35 0.40 0.35 0.28 0.34 | 0.29 | 0.38 | 0.00e+00 | 2194 |
| G1 | 500 / 500 / 500 / 500 / 500 / 500 | 0.33 0.69 0.23 0.47 0.60 0.34 | 0.29 0.39 0.37 0.42 0.40 0.50 | 1.00 | 0.99 | 8.64e+05 | 2204 |
| G2 | 2000 / 2750 / 5500 / 3000 / 3000 / 2500 | 0.31 0.36 0.35 0.32 0.35 0.32 | 0.31 0.36 0.32 0.34 0.33 0.38 | 0.99 | 1.00 | 3.13e+07 | 2333 |
| G3 | 3250 / 4500 / -1 / 3750 / 4500 / 3000 | 0.33 0.41 0.36 0.38 0.47 0.30 | 0.33 0.33 0.35 0.46 0.31 0.48 | 0.88 | 1.00 | 2.73e+06 | 2117 |
| G4 | 2000 / 2750 / 5750 / 3250 / 3000 / 2250 | 0.32 0.35 0.34 0.35 0.32 0.29 | 0.30 0.35 0.34 0.32 0.29 0.50 | 0.99 | 1.00 | 3.13e+07 | 2880 |
| G4e | 3000 / 4000 / 5500 / -1 / 2250 / 3500 | 0.31 0.41 0.39 0.40 0.33 0.34 | 0.31 0.36 0.32 0.31 0.27 0.33 | 1.00 | 0.87 | 3.13e+07 | 2869 |
P1 G4/G0 : maîtrise 6/6, rapports [0.44, 0.46, 0.96, 0.54, 0.92, 0.47] → non satisfait
P2 G4/G2 : rapports [1.0, 1.0, 1.05, 1.08, 1.0, 0.9], médiane 1.00, G4 plus rapide dans 1/6 → non satisfait
P3 G4/G4e : rapports [0.67, 0.69, 1.05, 0.54, 1.33, 0.64], médiane 0.68 ; corr(α,−perte) médiane 0.38 → satisfait
G4 s1: top α [(2, 0.102), (12, 0.075), (17, 0.055), (11, 0.047)] masse top2 0.18 masse k∈{1,2} 0.15 corrE 0.14 corrS 0.97 passes_mesure 46080
G4 s2: top α [(3, 0.077), (4, 0.074), (5, 0.062), (2, 0.06)] masse top2 0.15 masse k∈{1,2} 0.10 corrE 0.29 corrS 0.99 passes_mesure 46080
G4 s3: top α [(7, 0.075), (6, 0.056), (22, 0.055), (1, 0.054)] masse top2 0.13 masse k∈{1,2} 0.10 corrE 0.50 corrS 0.98 passes_mesure 46080
G4 s4: top α [(2, 0.089), (23, 0.075), (3, 0.064), (16, 0.053)] masse top2 0.16 masse k∈{1,2} 0.14 corrE 0.46 corrS 0.98 passes_mesure 46080
G4 s5: top α [(23, 0.098), (2, 0.085), (5, 0.054), (7, 0.051)] masse top2 0.18 masse k∈{1,2} 0.12 corrE 0.39 corrS 0.98 passes_mesure 46080
G4 s6: top α [(2, 0.08), (9, 0.061), (1, 0.058), (4, 0.055)] masse top2 0.14 masse k∈{1,2} 0.14 corrE 0.36 corrS 0.98 passes_mesure 46080
G4e s1: top α [(2, 0.092), (17, 0.092), (21, 0.092)]
G4e s2: top α [(2, 0.058), (23, 0.058), (3, 0.057)]
G4e s3: top α [(23, 0.094), (2, 0.093), (13, 0.093)]
G4e s4: top α [(23, 0.161), (12, 0.149), (20, 0.136)]
G4e s5: top α [(3, 0.064), (4, 0.064), (19, 0.064)]
G4e s6: top α [(23, 0.063), (5, 0.062), (19, 0.062)]
G0 temps jusqu’à maîtrise stable (s): [1655, 2136, 2144, 2247, 1319, 1797]
G2 temps jusqu’à maîtrise stable (s): [817, 1107, 1946, 1184, 1325, 1063]
G4 temps jusqu’à maîtrise stable (s): [961, 1314, 2742, 1581, 1361, 1040]

Maîtrise stable en mises à jour : −1 signifie non atteinte à 6 000 (censure).

## Verdicts (critères figés)
- **P1, accélération par rapport à G0 : non satisfait.**
  - G4 maîtrise dans 6/6 graines.
  - Rapports G4/G0 : 0,44, 0,46, 0,96, 0,54, 0,92 et 0,47. Seules 3/6 graines sont ≤ 0,5 ; il en fallait ≥ 5/6.
- **P2, apport de la pondération par rapport à G2 : non satisfait.** Rapports médians 1,00 ; G4 n'est plus rapide que dans 1/6 graines. En temps de calcul, G4 coûte environ 23 % de plus (mesures).
- **P3, pas de simple préférence pour les prédictions faciles : satisfait.**
  - Rapport médian G4/G4e : 0,68.
  - Corrélation médiane α ~ (−perte) : 0,38. α suit la similarité des gradients (corrélation 0,97–0,99), pas la facilité.
- **Phase 2 (contrôle causal) non lancée**, comme préenregistré. La masse des 2 décalages de plus fort α vaut 0,13–0,18 (seuil 0,30), et ce dans 0/6 graines.

## Interprétation
1. **La pondération apprise ne sélectionne pas.**
   - Avec τ = 0,05 fixé a priori, les similarités cosinus entre gradients auxiliaires et principal restent petites et proches entre décalages : α reste presque uniforme.
   - G4 se comporte donc comme G2 (tous les décalages), avec les mêmes temps de maîtrise à ±10 %, plus le coût des mesures.
   - Une tendance existe : le décalage 2 est en tête ou parmi les premiers dans 5/6 graines, et c'est l'un des deux décalages choisis par le concepteur (G1). Elle reste trop faible pour concentrer l'objectif.
   - Une température plus basse n'a **pas** été essayée : ce serait un réglage sur résultats, exclu par le préenregistrement.
2. **Le contrôle « facilité » est informatif.** Favoriser les décalages faciles (G4e) ralentit par rapport à G4 et ne maîtrise pas une graine. Le signal de similarité de gradient vaut mieux que la facilité, mais pas mieux que l'uniforme.
3. **Les décalages manuels (G1) restent très supérieurs** : 500 mises à jour dans 6/6 graines. La sélection autonome des objectifs intermédiaires utiles n'est **pas démontrée**.
4. **Aucun bras ne généralise à np 6–7** (≤ 0,69). Cette question est traitée séparément par MLC-GEN.
5. **G0 sur 6 graines** : maîtrise à 3 250, 4 500 et 4 750 dans 3/6 graines, et pas avant 6 000 dans les 3 autres. Le plateau budgétaire est confirmé.

## Suites possibles (non lancées)
Toute variante (température, normalisation des similarités, sélection discrète des k meilleurs, méta-gradient) demande un nouveau préenregistrement indépendant, avec la température choisie sur des graines distinctes.
