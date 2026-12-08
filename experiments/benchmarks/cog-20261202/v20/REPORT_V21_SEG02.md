# REPORT V21 — SEG-02 (pilote) : coût par frontière — 2026-12-06
Protocole figé : `PREREGISTRATION_V21_SEG02.md` (`freeze-seg02.txt`), 6 exécutions (F, lam = 0,5 et 2,0, graines 1–3), journaux `seg01/P2/`. Référence : F de SEG-01 (lam = 0).

| lam | graine | K3 | K4 | K6 | K8 | F1 | segments/vrais | grossissement compatible | même effet − différent |
|---|---|---|---|---|---|---|---|---|---|
| 0 (SEG-01) | 1/2/3 | 1,00 / 0,88 / 0,98 | 0,98 / 0,74 / 0,96 | 0,96 / 0,39 / 0,85 | 0,93 / 0,30 / 0,78 | 0,24–0,43 | 2,58–3,24 | 0,00 | −0,01–0,05 |
| 0,5 | 1/2/3 | 0,70 / 0,67 / 0,67 | 0,36–0,40 | 0,18–0,24 | 0,16–0,21 | 0,23 / 0,00 / 0,25 | 0,68 / 0,33 / 0,62 | 0,41 / 1,00 / 0,50 | 0,01–0,23 |
| 2,0 | 1/2/3 | 0,51–0,65 | 0,27–0,32 | 0,15–0,21 | 0,17–0,21 | 0,00 | 0,33 (un seul segment) | 1,00 | 0,07–0,09 |

**Verdicts (critères figés)**
- **La pression agit dans le sens prévu.** Le nombre de segments par mot diminue : max lam = 2,0 (0,33) < min lam = 0 (2,58).
- **Aucune unité n'est découverte.**
  - lam = 0,5 sous-segmente et perd la généralisation (K6 ≤ 0,24).
  - lam = 2,0 ne coupe plus du tout : il équivaut à N (K6 ≤ 0,21).

**Lecture.** Le paysage d'optimisation passe directement de la sur-segmentation (lettres) à la sous-segmentation (fusion), sans bassin intermédiaire « mot ». La perte de réponse attribue peu de crédit à la position d'une frontière. Ce n'est pas la quantité de frontières qui manque, mais un signal qui distingue une **bonne** frontière d'une mauvaise.

Les candidats à préenregistrer, non lancés :
- **Initialisation par la segmentation statistique (D)** : tous les vrais bords plus des bords parasites, puis élagage par coût.
- **Invariance de forme** : composer les mêmes segments sous plusieurs parenthésages doit donner le même résultat. Des lettres sans effet propre ne le permettent qu'au prix d'un monoïde bien plus grand.
- **Réutilisation des unités dans une seconde tâche.**
- **Répétition avec variation (D2)** : mêmes mots sous d'autres variantes de surface. Le seul invariant commun est alors la suite des mots.
