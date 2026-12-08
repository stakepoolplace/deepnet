# REPORT V21 — ACQ-EXT : intégrer une transformation réellement absente — 2026-12-06
Protocole figé : `PREREGISTRATION_V21_ACQEXT.md` (`freeze-acqext.txt`). 9 exécutions (init 1–3 × mondes 11, 22, 33), journaux `acqext/P1/`, analyse `acqext/analyze.py`, synthèse `acqext/summary.txt`.
- Vérifications avant entraînement : `acqext/verification_monde.txt`. ⟨a, b⟩ = 6 éléments, tous fixant le 4ᵉ objet ; ⟨a, b, c⟩ = 24 ; 0 sous-mot hors du sous-groupe ; c identifiable de façon unique.
- Contrôles techniques : 10/10.
- Phase initiale réussie dans les 9 exécutions : anciennes transformations 1,00.

## Résultats (min–max sur 9 exécutions)
exécutions: 9
| cond | nouvelle_1c | compositions_2-3c | anciennes | u×c3 | c3×u | c3×c3 | aleatoire | equilibre | gauche | stockee | recalcul | mises_a_jour | parametres_mis_a_jour | secs | intégration réussie |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 0.00–0.01 | 0.00–0.03 | 1.00–1.00 | 0.00–0.00 | 0.00–0.00 | 0.00–0.02 | 0.01–0.03 | 0.00–0.02 | 0.00–0.06 | 2.99–2.99 | 4.98–4.98 | 1500 | 64 | 26 | 0/9 |
| A0r | 0.47–0.60 | 0.01–0.08 | 0.00–0.00 | 0.00–0.11 | 0.00–0.18 | 0.01–0.11 | 0.10–0.19 | 0.07–0.13 | 0.10–0.18 | 2.99–2.99 | 4.98–4.98 | 1500 | 1104 | 26 | 0/9 |
| A1 | 0.67–0.75 | 0.01–0.22 | 0.00–0.12 | 0.00–0.31 | 0.00–0.30 | 0.03–0.27 | 0.16–0.29 | 0.13–0.26 | 0.29–0.36 | 2.99–2.99 | 4.98–4.98 | 1500 | 26000 | 26 | 0/9 |
| A2 | 0.72–0.79 | 0.00–0.00 | 1.00–1.00 | 0.00–0.00 | 0.00–0.00 | 0.00–0.00 | 0.17–0.21 | 0.13–0.20 | 0.19–0.27 | 2.99–2.99 | 4.98–4.98 | 1500 | 26000 | 24 | 0/9 |
| A3 | 0.75–0.85 | 0.00–0.13 | 1.00–1.00 | 0.00–0.27 | 0.00–0.24 | 0.00–0.19 | 0.20–0.28 | 0.18–0.27 | 0.22–0.35 | 2.99–2.99 | 4.98–4.98 | 9500 | 26000 | 184 | 0/9 |
| A5 | 0.00–0.01 | 0.02–0.20 | 1.00–1.00 | 0.00–0.17 | 0.00–0.13 | 0.01–0.07 | 0.02–0.11 | 0.00–0.04 | 0.03–0.12 | 2.99–2.99 | 4.98–4.98 | 1500 | 64 | 19 | 0/9 |
initial anciennes: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

## Verdicts (critères figés)
- **Intégration réussie : 0/9 pour toutes les conditions.** Les critères étaient : maîtrise ≥ 0,90, compositions nouvelles ≥ 0,85, conservation ≥ 0,95, fermeture ≥ 0,85.
- **Contraste principal A0 vs A2** : 0/9 contre 0/9, pas de différence de taux. Les deux échouent pour des raisons différentes :
  - **A0** (opérateur et lecture gelés) conserve tout (1,00) mais n'apprend rien de c (≤ 0,01).
  - **A5** (même gel, mais supervision exhaustive privilégiée) échoue aussi : nouvelles ≤ 0,01, compositions ≤ 0,20. **Aucune représentation de c n'existe dans l'espace figé** : un opérateur et une lecture entraînés sur S3 ne peuvent pas exprimer les transformations qui déplacent le 4ᵉ objet. L'échec de A0 tient donc à l'espace, non aux données.
  - **A2** (conjoint avec rejeu) conserve les anciennes (1,00) et apprend c dans les mots à un c (0,72–0,79). En revanche, **compositions à 2–3 c = 0,00** et fermeture = 0,00.
- **A1** (sans rejeu) : oubli catastrophique (anciennes 0,00–0,12).
- **A0r** (lecture réentraînée) : oubli total (0,00). Réentraîner la lecture avec les seules nouvelles observations la détruit.
- **A3** (réentraînement complet, 9 500 mises à jour, coût ×6,3) : compositions ≤ 0,13. Le réentraînement complet sur les **mêmes données** ne fait pas mieux que A2 : la limite n'est pas l'oubli.
- **A4 symbolique** : c induit exactement, toutes évaluations 1,00, 2 304 vérifications et 1 entier stocké.

## Diagnostic post hoc (non préenregistré, exploratoire ; `acqext/diag/`, 3 exécutions)
| | nouvelle (1 c) | compositions 2–3 c | anciennes | c3×c3 | L8 aléatoire |
|---|---|---|---|---|---|
| D3full : depuis zéro, données illimitées sur {a, b, c} | 1,00 | 0,99–1,00 | 1,00 | 0,99–1,00 | 0,96–1,00 |
| D2m : A2 avec 96 observations à 1–3 c | 0,77–0,85 | 0,60–0,78 | 1,00 | 0,44–0,74 | 0,44–0,62 |
| D2f : A2 avec expériences nouvelles illimitées | 0,95–0,96 | 0,73–0,90 | 1,00 | 0,56–0,90 | 0,66–0,73 |

- **L'architecture peut représenter S4** (D3full ≈ 1,00).
- **Les observations d'acquisition à un seul c ne suffisent pas.** Des observations où c se compose avec lui-même (D2m) ouvrent les compositions (0,60–0,78). Avec des expériences illimitées et le rejeu (D2f), l'intégration approche les critères sans les atteindre en 1 500 mises à jour, et la conservation est parfaite.

## Interprétation retenue
1. **Intégrer une transformation réellement absente exige de modifier l'opérateur** : l'espace appris sur S3 ne contient pas de place pour elle (A5). Le gel garantit la conservation, mais interdit l'extension.
2. **Le rejeu résout la conservation** (A2, D2f : 1,00) **mais pas l'intégration compositionnelle**. Celle-ci dépend des expériences d'acquisition : une unité nouvelle doit être observée **en composition avec elle-même et avec les anciennes**, et pas seulement isolément dans d'anciens contextes.
3. Il s'agit d'une **extension des transformations accessibles** (6 → 24) dans un domaine fini, avec une lecture prédéfinie (4 objets × 4 positions). Ce n'est pas une extension ouverte du domaine conceptuel. La référence symbolique résout tout, à un coût minimal.
4. **Suite proposée** (non lancée, à préenregistrer) : un curriculum d'acquisition, d'abord un c en contexte puis des compositions de c ; la sélection active des expériences d'acquisition ; un budget de mises à jour plus long pour D2f ; une comparaison au coût de A3 avec données riches.
