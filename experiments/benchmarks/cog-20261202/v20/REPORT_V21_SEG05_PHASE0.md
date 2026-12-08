# REPORT V21 — SEG-05 phase 0 : où naissent les erreurs longues de SEG-04 ? — 2026-12-06
Protocole : `PREREGISTRATION_V21_SEG05_PHASE0.md` (`freeze-seg05-phase0.txt`). Diagnostic, sans nouvel entraînement.
- Les 12 modèles de P1 ont été reconstruits par `Seg05Diag`. **Reproduction exacte** : la mesure « K8 » est identique au journal P1 pour 12/12.
- Journaux `seg05/diag/`, synthèse `seg05/diag/summary.txt`.
- Erratum associé : `ERRATUM_V21_SEG04_K8.md` (« K8 » = K uniforme 6–11).

## Synthèse à K = 8 exact (parenthésage aléatoire sauf mention)
| modèle | propre | pli gauche | équilibré | oracle frontières (aléatoire / gauche) | sans regroupements | profondeur d'arbre ≤ 4 | ≥ 6 | dernière étape si la précédente est juste | oracle intermédiaire |
|---|---|---|---|---|---|---|---|---|---|
| S2 (1, 17) | 0,855 | 0,975 | 0,880 | 0,860 / 0,985 | 0,860 | 0,973 | 0,778 | 0,985 | 1,000 |
| S2 (2, 3) | 0,820 | 0,975 | 0,840 | 0,810 / 0,970 | 0,810 | 0,962 | 0,715 | 0,985 | 1,000 |
| S2 (3, 5) | 0,840 | 0,940 | 0,795 | 0,770 / 0,980 | 0,770 | 0,946 | 0,676 | 0,990 | 1,000 |
| S1 (min–max) | 0,705–0,840 | 0,940–0,955 | | 0,645–0,835 / 0,945–0,985 | 0,645–0,835 | 0,908–0,956 | 0,579–0,748 | ≥ 0,974 | 1,000 |
| S4 (min–max) | 0,895–0,960 | 0,960–0,995 | 0,950–0,970 | identique | — | 0,985–0,992 | 0,879–0,944 | ≥ 0,975 | 1,000 |
| S3 (min–max) | 0,19–0,29 | 0,16–0,35 | | 0–1 flux sur 200 segmentables | | | | | |

Colonnes :
- « profondeur d'arbre » : frontières oracles, en parenthésage aléatoire. À l'entraînement, K ≤ 4, donc profondeur ≤ 4.
- « oracle intermédiaire » : l'état à K − 1 (et à K/2) est remplacé par la représentation propre de l'état vrai.

Composition des bibliothèques :
- **S2** : 15 vrais mots, 15–24 regroupements de mots entiers, **0 fragment chevauchant**.
- **S1** : 15 vrais mots, 41–43 regroupements, 2–4 chevauchants. Ces derniers ne sont jamais utilisés sur les flux évalués : 0 % des jetons.
- **S3** : 3–7 vrais mots, 10–17 chevauchants (16–31 % des jetons), lettres 47–70 % des jetons.
- **Unités appliquées seules** depuis les 6 états : **1,00** pour toutes les catégories de S1, S2 et S4 (S3 chevauchants : 0,98–1,00).

## Attribution (règles préenregistrées, S2, au moins 2/3 des unités)
| source | règle | résultat | retenue ? |
|---|---|---|---|
| frontières / sélection | oracle − propre ≥ 0,05, ou sélection oracle ≥ propre + 0,05 | +0,005 / −0,010 / −0,070 ; sélections oracles ≤ propre | **non** (0/3) |
| représentation des unités | < 0,95 pour une catégorie d'au moins 10 % des jetons | 1,00 partout | **non** |
| composition sous parenthésage non vu | pli gauche − aléatoire ≥ 0,05 ; profondeur ≤ 4 ≥ 0,95 ; écart ≥ 0,10 pour ≥ 6 | 3/3 ; 2/3 (0,973, 0,962, 0,946) ; 3/3 | **oui** (2/3) |
| accumulation séquentielle | dernière étape si la précédente est juste < 0,95, ou oracle intermédiaire ≥ +0,05 | 0,985–0,990 ; +0,015 à +0,030 | **non** |

## Interprétation
1. **L'échec de SEG-04 aux flux longs n'est pas un échec de segmentation.**
   - Avec les frontières exactes, en gardant les plongements et l'opérateur appris par S2, l'exactitude est la même ou plus faible.
   - Toutes les unités sont fonctionnellement exactes, et aucune unité chevauchante ne subsiste dans S2.
   - En pli gauche, la composition reste exacte jusqu'à K = 10 : 0,94–0,985 pour S2.
   - Les erreurs viennent des **arbres de composition plus profonds que ceux vus à l'entraînement** : l'exactitude chute de ≈ 0,96 (profondeur ≤ 4) à 0,68–0,78 (profondeur ≥ 6).
   - Il n'y a pas d'accumulation séquentielle : dans le pli gauche, les états intermédiaires restent décodables et la dernière étape est correcte à 0,985 et plus.
2. **Les regroupements aident.** Retirer les regroupements de S2 ou S1 laisse l'exactitude égale ou la **diminue** (jusqu'à −0,115 pour S1 (2, 3)), car ils raccourcissent les arbres. La fusion est donc utile pour la **profondeur de composition**, pas pour l'exactitude des frontières.
3. **Pourquoi S4 > S2 à frontières égales ?** L'opérateur de S2, entraîné sur des découpages qui contiennent des regroupements, a vu des arbres moins profonds : à profondeur ≥ 6, il atteint 0,68–0,78, contre 0,88–0,94 pour S4. C'est une interprétation post hoc, cohérente avec la ventilation par profondeur.
4. **S3** : l'échec vient de l'absence des vrais mots parmi les candidats. Les flux longs ne sont presque jamais segmentables en mots disponibles (0–1/200) ; les fragments chevauchants et les lettres dominent.

## Conséquences (préenregistrées)
- **K8 ne mesure pas la segmentation.** SEG-05 (réorganisation) sera évalué sur des mesures sensibles à la segmentation :
  - T3 à budget, F1, substitution, nouvelles réalisations ;
  - exactitude à K ≤ 4 sous les trois parenthésages ;
  - frontières oracles comme plafond ;
  - présence des vrais mots, cas S3.
- **La composition profonde** relève de l'organisation des expériences (D0–D3, dont la longueur progressive) ou de l'opérateur. Elle sera traitée dans l'évaluation développementale, en mesurant séparément la profondeur d'arbre.
- La fusion et la subdivision ne sont pas présumées résoudre K8. Le seul effet observé de la fusion sur K8 passe par la réduction de profondeur.
