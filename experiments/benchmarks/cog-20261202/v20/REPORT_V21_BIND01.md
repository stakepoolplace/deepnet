# REPORT V21 — BIND-01 pilote (liaison entité/rôle) — 2026-12-06

Protocole figé : `PREREGISTRATION_V21_BIND01.md` (`freeze-bind01.txt`). 6 modèles × 3 graines, 3 000 pas, exploratoire. Journaux : `bind01/P1/`. Entités tirées à neuf par épisode (aucune identité apprenable). Moyennes sur 3 graines.

| Modèle | état | rôle→entité n=2 / 3 / 4 (entraînement) | n=5–8 (hors entraînement) | entité→rôle n=2 / 3 / 4 | substitution n=3 : suit / autres inchangés | permutation | 
|---|---|---|---|---|---|---|
| TPRO (rôles fournis orthonormaux) | 128 | 1,00 / 1,00 / 1,00 | 1,00 | 0,73 / 0,59 / 0,43 | 1,00 / 1,00 | 1,00 |
| TPRL (rôles appris) | 128 | 1,00 / 1,00 / 1,00 | 1,00 | 0,76 / 0,62 / 0,50 | 1,00 / 0,81 | 1,00 (n=3) |
| HRR (convolution circulaire) | 16 | 0,72 / 0,54 / 0,44 | 0,37 → 0,25 | 0,51 / 0,35 / 0,24 | 0,56 / 0,19 | 0,56 |
| CONCAT | 192 | 0,47 / 0,32 / 0,22 | 0,20 → 0,13 | 0,52 / 0,35 / 0,24 | 0,32 / 0,00 | 0,35 |
| SUM | 64 | 0,52 / 0,32 / 0,25 | 0,20 → 0,14 | 0,52 / 0,33 / 0,23 | 0,32 / 0,00 | 0,33 |
| ATTN | 16 | 1,00 / 1,00 / 1,00 | 1,00 | 0,13 / 0,14 / 0,14 (hasard) | 1,00 / 1,00 | 1,00 |

Application des critères figés (« liaison fonctionnelle » : rôle→entité ≥ 0,95, entité→rôle ≥ 0,95 pour n=2–4, substitution ≥ 0,90 et autres rôles ≥ 0,90, permutation ≥ 0,90, ≥ 2/3 graines) : **aucun modèle ne satisfait le critère complet**, car entité→rôle ≤ 0,76 partout. Résultats par sous-critère :
- Rôle→entité : TPRO, TPRL, ATTN parfaits, y compris hors entraînement (n=5–8) → productivité en nombre de composants satisfaite pour ces trois ; HRR, CONCAT, SUM échouent (collisions/emplacements mal alignés : HRR dégrade avec n, cohérent avec l'interférence attendue en d=16).
- Substitution/permutation : parfaites pour TPRO et ATTN ; TPRL : les autres rôles sont modifiés (0,81–0,85) → séparation imparfaite des rôles appris (cohérent avec rôles appris non orthogonaux) ; CONCAT/SUM/HRR échouent.
- Entité→rôle : la tête de lecture apprise reste à 0,43–0,76 pour TPRO/TPRL alors que la liaison est exacte pour le sens rôle→entité ; ATTN est au hasard (l'architecture est conçue pour requêtes par rôle, sans chemin inverse). Cause non établie : lecture insuffisamment entraînée (3 000 pas), ambiguïté entre entités gaussiennes proches (d=16), ou limite de la tête ; ne pas conclure sur la réversibilité de la liaison.
- Coût : TPR 128 dim d'état et 20 152 paramètres ; HRR/ATTN 16 dim ; la croissance récursive df·dr^k est vérifiée par `Bind01Test` mais non utilisée ici.
Lecture : le biais fourni (TPRO) donne une liaison exacte dans le sens rôle→entité et une bonne séparation (substitution), sans que cela soit une capacité apprise ; TPRL (rôles appris) s'en approche mais les rôles ne sont pas parfaitement séparés ; l'attention atteint le même résultat avec 16 dimensions pour les requêtes par rôle. Aucune conclusion sur la composition ni sur ABS-01 ; l'intégration BIND→ABS n'est pas lancée ; pilote exploratoire, 3 graines.
