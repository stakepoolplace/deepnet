# REPORT V21 — ABS-01 P2 (apprenabilité de l'instrument) — 2026-12-06
Protocole : `PREREGISTRATION_V21_ABS01_P2.md` (gel `freeze-abs01-p2.txt`), 10 exécutions, H0 et H6n, graines 1–2. Diagnostic exploratoire ; ne conclut ni sur H1–H6 ni sur la récursion.
Exactitude de la réponse par longueur K (nombre de motifs), graine 1 (seule graine 1 a un `ACC_PAR_K` consigné pour B/C ; graine 2 : IID ci-dessous) :
| Régime | K=1 | K=2 | K=3 | K=4 | K=5 | IID (K 2–5, moy. 2 graines) | COMP |
|---|---|---|---|---|---|---|---|
| A : K=1 seul, 32k (H0 / H6n) | 1,000 / 1,000 (2 graines) | 0,19 / 0,19 | 0,20 / 0,18 | 0,17 / 0,18 | 0,15 / 0,16 | 0,17 / 0,19 | 0,18 |
| B : curriculum de longueur, 64k (H0) | 1,000 | **0,950** | 0,370 | 0,155 | 0,190 | 0,418 | 0,16 |
| B (H6n) | 1,000 | **0,960** | 0,485 | 0,255 | 0,225 | 0,462 | 0,25 |
| C : H6n + supervision privilégiée des conséquences (0,5) | 0,980 | **0,990** | 0,735 | 0,370 | 0,230 | 0,579 | 0,35 |
Référence P1 (64k, longueurs mélangées) : H0 0,419, H6n 0,474.
Lecture selon les critères préenregistrés :
- **A satisfait** : la fonction élémentaire (identification du motif et de son effet) est apprise (K1 = 1,000 dans les 2 graines) ; le déficit de P1 n'est pas élémentaire.
- B et C améliorent IID de ≈ 0 (B) et +0,10 (C) par rapport à P1 : **le seuil de +0,15 n'est atteint par aucun** ; aucun régime n'atteint 0,90. Mais la décomposition par K montre un fait que l'IID masque : avec curriculum, K=2 est quasi résolu (0,95–0,99) et l'exactitude décroît ensuite (K=3 : 0,37–0,74 ; K≥4 : ≈ hasard 0,17–0,37). C'est une composition à courte portée apprise, pas productive en longueur (cohérent avec LONG ≈ 0,15–0,17 partout).
- La supervision de conséquences privilégiée (info du générateur, non acquise) aide le plus (K=3 0,735, K=4 0,37) sans résoudre ; elle ne doit pas être présentée comme apprentissage non supervisé.
- Conclusion : l'instrument est **partiellement apprenable** (K ≤ 2 par curriculum) ; le blocage est la profondeur de composition (K ≥ 3), dépendant du budget/régime. Aucune extension P2. Suite possible (à préenregistrer) : budget plus long avec curriculum, ou pools D0–D3 à contenu identique.
