# RAPPORT V21 — MLC-S2 : phase de développement de S2 et progression diagnostique — 2026-12-07
**Diagnostic, exploratoire.** Monde de développement 0, graine 1 seulement ; aucune partition de confirmation (mondes 1–3, graines 101–103) n'a été touchée. Directive « V21 — Première validation expérimentale de HCMT… », §2.
- **Addendum** déclaré avant toute exécution : `mlcs2/ADDENDUM_A1_DEV_S2.md` (régime S12 ; plafond 12 000 ; sous-tâches D9–D11 ; règle de budget inchangée).
- **Code** : `MlcS2` (ajouts compatibles), `MlcS2Diag` (sondes, références) ; classes `/tmp/mlcs2-dev-classes-frozen` ; contrôles 30/30 (`mlcs2/selftest-mlcs2-A1.txt`).
- **Journaux** : `mlcs2/dev/devS2_*.log` ; résumé `mlcs2/dev/summary_dev.txt` ; références `mlcs2/references-diag-S2.txt`.
- Rapport rédigé par l'agent MLC-S2 et enregistré par la session principale.

## 0. Verdict
- **Aucune exécution ne maîtrise S2** dans le plafond de développement : S2 vaut au mieux 0,30 pour M0 et 0,385 pour M3, contre 0,95 requis.
- **Budget non fixé** (addendum A1 §3) : `mlcs2/budget.txt` n'est pas écrit.
- **Porte non franchie** : pas de gel, pas de confirmation S2, S3–S5 fermés.
- **Décision à l'utilisateur** : prolonger jusqu'à 24 000, ou modifier le modèle ou l'instrument par un addendum.
- **Goulot** : l'identification de la transformation à partir des démonstrations (étape b). Pour M3, la récupération (a), la transmission (d) et la production (e) ne sont pas limitantes. M0 n'acquiert même pas la récupération dans ce régime.

## 1. Exécutions et coût
| Exécution | Régime | Plafond | Maîtrise | Meilleure exactitude | Durée |
|---|---|---|---|---|---|
| G-S2 (REL, M0), bras principal | S12 | 12 000 | non | S1 0,465 ; S2 0,30 | 3,85 h |
| R-M3-S2 (REL, M3), référence | S12 | 12 000 | non (S1 seul ≥ 0,95 dès 3 000) | S1 1,000 ; S2 0,385 | 3,82 h |
| D9 (identification + application, sans récupération) | D9 | 4 000 | non | 0,265 | 1,81 h |
| D10 (récupération dans les démonstrations, requête en couleur) | D10 | 4 000 | non | 0,205 | 1,71 h |
| D11 (démonstrations en couleurs, requête par mot) | D11 | 4 000 | non | 0,300 | 0,89 h |

- **Débit** : 1,0 s par mise à jour à vide ; 1,7 s sous la charge des autres chantiers (charge 16–17) ; environ 1,15 s en moyenne. Au plus 3 processus.
- **Réordonnancement** : D11 a été lancé après D10 au lieu d'après R-M3, avec les mêmes exécutions, pour tenir le temps. R-M3 n'a pas été interrompu.

## 2. Références (aucun entraînement)
- **Solveur exact** : 1,000 sur S2, D9–D11 et S3, formats F1–F3 (3 600/3 600).
- **Copies** : de 0,156 à 0,197.
- **Mémorisation d'une combinaison fixe** (table (mot-fonction, entrée) → réponse, 20 000 épisodes) : de 0,157 à 0,189, soit le hasard.
- **Sondes avant entraînement** : couleur du mot interrogé 0,43 à la position du mot et 0,44–0,49 à la position de réponse ; transformation ≤ 0,13 (hasard 0,083). Les sondes de récupération se lisent donc par rapport à ce niveau, pas au hasard.

## 3. Progression diagnostique (sondes linéaires, 1 600/400 épisodes S2, couches L0–L4)
| Étape | Mesure | Initial | M0 (12 000) | M3 (12 000) |
|---|---|---|---|---|
| (a) récupération | exactitude S1 | 0,03 | 0,42 (max 0,465) | 1,000 (≥ 0,95 dès 3 000) |
| (a)/(d) couleur à la position de réponse (L4) | sonde | 0,44 | 0,53 | 0,998 (0,88 dès 5 000) |
| (a) couleur à la position du mot (L4) | sonde | 0,43 | 0,31 | 0,45 (max 0,67) |
| (b) transformation à la position de la fonction (L4) | sonde, hasard 0,083 | 0,06 | 0,095 | 0,108 |
| (b) transformation à la position de réponse (L4) | sonde | 0,10 | 0,18 | 0,20 |
| (b) liaison fonction ← démonstrations | P1 conjoint | 0,00 | 0,09 | 0,12 |
| (b)+(c) sans récupération | D9, hors distribution pour ces bras | 0,07 | 0,21 | 0,31 |
| (e) réponse (sonde L4 / tête de sortie) | | 0,13 / 0,07 | 0,35 / 0,29 | 0,33 / 0,35 |
| (e) sorties qui sont des couleurs | part | 0,41 | 1,00 | 1,00 |

- **(a) Récupération.** M3 l'acquiert vite. M0 ne l'acquiert pas en 12 000 mises à jour du régime S12. En MLC-GEN2 (séquences plus courtes, sans fonctions), REL M0 maîtrisait en médiane à 8 250 : cohérent avec « M0 ≈ 8 fois plus lent », le plafond étant atteint avant.
- **(d) Transmission.** Chez M3, la couleur récupérée devient décodable à la position de réponse (0,92 dès 5 000, puis 0,99–1,00).
- **(b) Identification : goulot.** La transformation n'est jamais décodable au-delà de 0,21 ; P1 ≤ 0,14 ; D9 (sans récupération) non appris en 4 000 (≤ 0,27, sonde ≤ 0,19).
- **(c) Application.** Non isolable, l'identification échouant en amont. Le S2 de M3 à 0,385, avec une couleur connue à 1,00, suggère une inférence partielle (par exemple le décalage d'une seule démonstration), pas une identification complète.
- **(e) Production.** Non limitante.
- **D10 et D11** : non appris (≤ 0,30) ; comme ils exigent l'étape b, ils n'isolent pas davantage la récupération.

## 4. M0 contre M3
| | M0 | M3 |
|---|---|---|
| Récupération en S1 | non | vers 2 000–3 000 |
| Transmission à la position de réponse | non | vers 5 000 |
| Identification | non | non |
| S2 | ≤ 0,30 | ≤ 0,385 |

L'objectif du concepteur (M3) accélère l'étape a et rend l'étape d observable, mais ne cible pas l'étape b et ne la résout pas. Une graine, un monde : pas de conclusion sur la fiabilité.

## 5. Prêt / non prêt
- **Prêt** : instrument (30 contrôles), solveur, références, mémorisation de combinaisons fixes, sous-tâches D9–D11, sondes par couche (réutilisables pour S3–S5), gabarit de confirmation sans budget.
- **Non prêt** : budget S2 (non fixé), gel (porte non franchie). Confirmation S2 non évaluable au plafond de 12 000 ; S3–S5 fermés.
- **Pistes** (non lancées, chacune avec addendum préalable) : 1. D9 seul jusqu'à 24 000 ; 2. plus de 2 démonstrations par fonction ; 3. objectif ciblant l'étape b, déclaré comme biais structurel (référence diagnostique) ; 4. G-S2 jusqu'à 24 000.

## 6. Limites
- Une graine, un monde ; sous-tâches hors distribution pour G et R-M3 ; sondes linéaires seulement.
- Le plafond de 12 000 est un choix de coût déclaré avant exécution : l'absence de maîtrise de M0 n'est pas une impossibilité.
