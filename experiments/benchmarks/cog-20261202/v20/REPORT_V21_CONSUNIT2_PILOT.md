# RAPPORT V21 — CONS-UNIT2 v2 : pilote borné (réorganisation contre adaptation sous changements structurels) — 2026-12-07
- **Exploratoire** (pilote borné), exécuté **tel que gelé** (`PREREGISTRATION_V21_CONSUNIT2_V2.md`, empreintes `consunit2/v2/freeze-consunit2v2.txt`). `Seg10.java` vérifié identique (sha256 d9729900…) ; classes figées dans `/tmp/consunit2v2-classes-frozen`.
- **Journaux** : `consunit2/v2/pilot/pilot_lex*.log` (24 exécutions JVM, 60 enregistrements condition × budget, toutes terminées).
- **Analyse gelée** : `consunit2/v2/pilot/analyse_pilot.py` → `analyse_pilot.txt` (toutes les exécutions, écarts, unités et réparations par exécution).
- **Calcul** : local, 2 processus java au plus, de 14 h 29 à 15 h 40.
- **Nomenclature** : conditions K0–K4, distinctes des partitions réservées C1–C4 (non utilisées).
- Rapport rédigé par l'agent CONS-UNIT2 et enregistré par la session principale.

## 0. Verdict
| Critère gelé | Résultat |
|---|---|
| P1 : K3 − K0 ≥ +0,05 (≥ 5/6 exécutions, conservation, « aucun ») | non satisfait pour a, b, c, d : 0/6 partout ; écarts presque tous négatifs (−0,02 à −0,35) |
| P2 : récupération de K3 au moins deux fois plus rapide que K0 (≥ 4/6) | non satisfait : 0/6 par type ; K3 plus lent que K0 |
| P3 : K2 − K1 ≥ +0,05 (≥ 5/6) | non satisfait : 0/6, sauf d à 300 (1/6) ; écarts −0,10 à −0,74 |
| P4 : réparation (≥ 4/6, budget 2 700) | non satisfait : K3 a 0/6, b 0/6, c 0/6, d 3/6 ; K2 idem |
| P5 : détection (rappel ≥ 0,70, précision ≥ 0,50) | non satisfait : rappel 0,52–0,56, précision 0,57–0,63 ; 0/6 par exécution |
| Non-informativité | non déclenchée : écarts nettement négatifs, pas petits |

**Conclusion.**
- La réorganisation implémentée (détection sans oracle, opérations symboliques de Seg06/Seg09) **fait moins bien que l'adaptation seule** et ne reconstruit pas les unités requises.
- L'instrument distingue bien les mécanismes : la structure correcte (K4) est 5 à plus de 15 fois plus efficace que l'adaptation (K0).
- Résultat négatif pour **cette** réorganisation, pas pour l'utilité d'une réorganisation correcte.

## 1. Plan exécuté (identique au gel)
- Lexiques 43, 47, 53 × initialisations 1, 2.
- Construction STAT_reorg : 3 000 mises à jour, N = 60.
- Budgets 300, 900 et 2 700 (3 rondes).
- K0, K1, K4, K4f : une exécution à 2 700, lue à 300, 900 et 2 700. K2, K3 : une exécution par budget.
- 200 flux par type.

## 2. Exactitude moyenne sur 6 exécutions (a / b / c / d / aucun)
| B | K0 | K1 | K2 | K3 | K4 | K4f |
|---|---|---|---|---|---|---|
| 300 | 0,58/0,65/0,78/0,46/0,92 | 0,46/0,53/0,62/0,27/0,86 | 0,17/0,33/0,18/0,21/0,53 | 0,41/0,49/0,61/0,31/0,64 | 0,99/0,99/1,00/0,96/1,00 | 0,94/0,96/0,18/0,68/1,00 |
| 900 | 0,74/0,80/0,87/0,68/0,96 | 0,49/0,57/0,70/0,39/0,87 | 0,17/0,35/0,17/0,21/0,54 | 0,57/0,65/0,73/0,44/0,76 | 1,00/0,99/1,00/0,98/1,00 | 0,98/0,99/0,18/0,71/1,00 |
| 2 700 | 0,89/0,92/0,94/0,81/0,98 | 0,55/0,64/0,75/0,47/0,87 | 0,17/0,36/0,22/0,21/0,53 | 0,77/0,84/0,84/0,65/0,87 | 1,00/1,00/1,00/0,99/1,00 | 0,99/1,00/0,18/0,71/1,00 |

- Avant changement : « aucun » = 1,00 ; a 0,11–0,19 ; b 0,38–0,54 ; c 0,00 ; d 0,01–0,09.
- Plages par exécution : `analyse_pilot.txt`.

## 3. Courbes de récupération (moyenne a–d, exécutions à 2 700)
| maj. | 150 | 300 | 600 | 900 | 1 350 | 1 800 | 2 700 |
|---|---|---|---|---|---|---|---|
| K0 | 0,53 | 0,62 | 0,72 | 0,77 | 0,82 | 0,84 | 0,89 |
| K1 | 0,40 | 0,47 | 0,52 | 0,54 | 0,56 | 0,57 | 0,60 |
| K2 | 0,21 | 0,21 | 0,21 | 0,22 | 0,22 | 0,23 | 0,24 |
| K3 | 0,37 | 0,46 | 0,55 | 0,60 | 0,65 | 0,71 | 0,78 |
| K4 | 0,95 | 0,98 | 0,99 | 0,99 | 1,00 | 1,00 | 1,00 |
| K4f | 0,64 | 0,69 | 0,71 | 0,71 | 0,72 | 0,72 | 0,72 |

Mises à jour nécessaires pour atteindre 0,90 :
- **K4** : 150–300 pour tous les types.
- **K0** : a 1 950–2 550 (non atteint dans 1/6) ; b 1 050–2 550 (non atteint dans 1/6) ; c 450–2 700 ; d jamais.
- **K3** : atteint dans 1/6 (a), 2/6 (b), 2/6 (c), 0/6 (d).

## 4. Coûts (moyennes, budget 2 700)
| Cond. | Unités actives | Dérive non affectées | Dérive opérateur | Compositions / flux | Abandons/fusions/subdiv./domaines/repr. | Requêtes détection / expériences | Conservation |
|---|---|---|---|---|---|---|---|
| K0 | 27,2 | 0,285 | 0,403 | 2,79 | 0 | 0 / 0 | 0,94 |
| K1 | 27,2 | 0,473 | 0 | 2,79 | 0 | 0 / 0 | 0,94 |
| K2 | 20,2 | 0,005 | 0 | 4,14 | 14,0/4,0/2,0/1,8/1,0 | ≈ 2 110 / 2 290 | 0,92 |
| K3 | 23,5 | 0,280 | 0,399 | 3,91 | 12,2/4,7/2,2/1,8/0,7 | ≈ 2 110 / 2 330 | 0,92 |
| K4 | 36,3 | 0,168 | 0,251 | 2,47 | structure oracle | 0 / 0 | 1,00 |
| K4f | 36,3 | 0 | 0 | 2,47 | structure oracle | 0 / 0 | 1,00 |

- La structure correcte coûte plus d'unités, mais moins de compositions et moins de dérive.
- La réorganisation implémentée retire des unités sans construire les bonnes, et le découpage retombe sur les lettres.

## 5. Diagnostic (post hoc, non décisif)
- **Abandons excessifs.**
  - La détection retrouve environ 55 % des unités fausses, avec une précision d'environ 0,6.
  - La révision abandonne, par utilité, des unités (motifs d'idiome, motifs contextuels) fausses dans certains contextes mais nécessaires ailleurs.
  - Effet sur les flux sans changement (« aucun ») : 1,00 → 0,53 (K2) et 0,64–0,87 (K3).
  - La conservation par unité reste pourtant à environ 0,92 : cette mesure est insensible à ce dommage.
- **Constructions absentes.**
  - N1/N2, B1/B2 et les idiomes ne sont jamais construits (P4 0/6).
  - Les fusions portent sur des paires fréquentes non idiomatiques ; environ 2 subdivisions par exécution.
  - Pour d : domaines et paires dans 3/6 exécutions, sans gain.
- **K2** : après les abandons, l'opérateur figé donne une courbe plate (0,21–0,24).

## 6. Limites
- K4f ne résout pas c (0,18 [0,00–0,46]) ni d (0,71 [0,45–0,89]). La comparaison K2 contre K4f n'est interprétable que pour a et b (K2 − K4f : −0,49 à −0,88).
- Révision symbolique conçue ; un seul générateur ; 3 lexiques × 2 initialisations ; exploratoire.
- Les coûts de réorganisation (environ 4 400 requêtes) et d'adaptation (mises à jour) ne sont pas convertis dans une unité commune.
- Les lexiques 43/47/53 sont désormais utilisés ; 31/37/41 restent diagnostiques.

## 7. Ce que ce résultat ne montre pas
- Il ne montre pas que la réorganisation est inutile : la structure correcte (K4) atteint 0,90 en 150–300 mises à jour, contre 1 000 à plus de 2 700 pour l'adaptation.
- Il montre que **ce** mécanisme de détection et de révision ne la produit pas : il faudrait construire les unités manquantes et ne pas retirer des unités encore valides ailleurs.
- Aucune variante lancée. Le verdict « non informatif » de CONS-UNIT est inchangé.
