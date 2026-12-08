# V20 — Diagnostic développemental (échelle R0–R5) : localisation du goulot d'apprentissage

Statut : DIAGNOSTIC, une seule initialisation (graine 1) pour tous les runs → aucune conclusion générale. Critères : `PREREGISTRATION_V20_LADDER_DIAG.md` (sha256 dans `freeze-ladder-diag.txt`, rédigé avant les résultats finaux). Code : `fr.rcrn.icl.RelLadder`. Sorties : `ladder/` (v2) et `ladder-v1-raccourci/` (premiers runs, **invalides pour R1**, conservés). Aucun entraînement confirmatoire, aucun E/ICL-01b/ICL-02/LAT-01 principal ; réf. réservées et split de test non touchés.

## 1. Audit des instruments (§2–3)
`ladder/audit2.txt` : AUDIT_OK (8/8). Alignement entrées/cibles (politique et monde), cohérence entraînement/inférence (préfixe identique), pas de fuite (position de la bonne paire ≈ uniforme, P équilibré, valeurs de requête disjointes du contexte), gradient de la perte d'action jusqu'aux jetons OK/FAIL du contexte, contribution de la perte auxiliaire (cosinus des gradients ≈ 0,03 : signaux quasi orthogonaux). **Surapprentissage : 16/16 instances fixes et 8/8 paires contrefactuelles jointes (même requête, P différent)** → l'architecture et l'optimisation peuvent utiliser le contexte ; le goulot n'est pas un défaut d'instrument. Premier audit (`ladder-v1-raccourci/audit.txt`) : 1 échec dû à mon test (contexte D sans jeton FAIL), corrigé en M puis rejoué.
Tokenisation : valeurs = jetons distincts par propriété (3 × 15) ; les valeurs 10–14 ne reçoivent jamais de gradient à l'entraînement (embeddings jamais entraînés) ; une même valeur a le même jeton dans le contexte et la requête. Les valeurs « inédites » testent donc aussi des embeddings non entraînés (voir R1newv ci-dessous).

## 2. Défauts d'instrument trouvés pendant ce diagnostic (conservés)
1. **Raccourci marginal dans R1 v1** (génération par rejet) : le nombre de propriétés du masque prédit le libellé ; plateau constant R1std = 0,673 = ce raccourci ; la sonde de masque (mêmes x, y, deux masques, réponses opposées) donne 0,000 : le modèle ignorait le masque. Corrigé (libellé tiré d'abord, y construit). Résultats v1 conservés mais non interprétables pour R1.
2. Le compteur d'égalités aveugle au masque atteint 0,82 sur R1 v2 : R1std seul ne prouve pas la sélection par masque ; la sonde `R1mask_joint` est le critère de sensibilité au masque.
3. Boucle infinie de l'évaluation « multi » en mode simple (runs bloqués conservés `*_hung.log`), corrigée.

## 3. Résultats (graine 1 ; n=300 pour R0/R1, 60 décisions pour R2–R4)
| Run | R0 | R1std | R1combo | R1newv | R1mask_joint | R2dec | R3S | D |
|---|---|---|---|---|---|---|---|---|
| CMP v1 (R0+R1 v1, 60k) | 1,00 | (0,67, raccourci) | – | – | 0,000 | – | – | – |
| R1 v2, 50k, forme complète | – | 0,75 | 0,48 | 0,62 | – | – | – | – |
| R1 v2 ×3 (150k) | – | 0,86 | 0,68 | 0,75 | – | – | – | – |
| R1 v2, d=128 4 couches, 50k | – | 0,71 | 0,40 | 0,58 | – | – | – | – |
| R1 v2, valeurs partagées entre propriétés | – | 0,68 | 0,38 | 0,53 | – | – | – | – |
| **R1 simple** (1 propriété, sans intercalaire, égalité seule) | – | **1,00** | **0,90** | **0,88** | **0,89** | – | – | – |
| R1 simple + valeurs partagées | – | 1,00 | 0,92 | 0,88 | 0,92 | – | – | – |
| R1 forme complète depuis R1 simple (50k) | – | 0,79 | 0,58 | 0,65 | 0,59 | – | – | – |
| R2 seul (P fourni, 50k) | – | – | – | – | – | 0,45 (paire 0,68) | – | – |
| R2 ×3 (150k) | – | – | – | – | – | 0,37 | – | – |
| R2 depuis R1 simple | – | 0,33 (oubli) | – | – | 0,00 | 0,40 | – | – |
| R3 seul (S, 60k) | – | – | – | – | – | – | 0,23 | 0,35 |
| R3 depuis R1 simple | – | – | – | – | – | – | 0,18 | 0,15 |
Régimes J0/J1/J2/BASE/INT (v1, 270k) : **interrompus** à 10–30 % (R1 non appris au sens où il le fallait ; en J0 R0 retombe à 0 après R1/R2 : **oubli catastrophique**). Leurs points de contrôle sont conservés mais ne tranchent pas la question du curriculum.

## 4. Réponses (une initialisation ; seuils du préenregistrement)
1. Comparer deux objets : **oui dans la forme simple** (R1 simple 1,00, sonde de masque 0,89) ; **non, pas encore dans la forme complète** à 50k (0,75, seuil 0,90 non atteint) ; 150k : 0,86 et croissant.
2. Généraliser la comparaison : paires de valeurs jamais vues ensemble 0,90 (simple) ; valeurs jamais entraînées 0,88 (simple) malgré des embeddings non entraînés ; à longueur d'intercalaires hors entraînement : effondrement (forme complète, far 0,32).
3. Prédire un effet avec le mécanisme connu (R2) : **non** (décision 0,37–0,45, seuil 0,80 ; plancher 0,067).
4. Identifier le mécanisme depuis une expérience (R3) : **non** (0,23, plancher structurel 1/3).
5. Intégrer plusieurs expériences (R4) : **non**.
6. **Premier niveau bloquant** : la comparaison relationnelle conditionnée par un indicateur (masque) et composée sur plusieurs propriétés/objets intercalés — apprise lentement (R1 complet) — puis l'application à 15 paires (R2). La comparaison *simple* n'est pas le goulot.
7. Représentation par objet (R-B) : **non testée**. Seul le partage des jetons de valeur entre propriétés a été testé : pas de gain (R1 complet 0,68 vs 0,75 ; simple 1,00 vs 1,00).
8. Curriculum cumulatif : **non évalué** (runs interrompus). Observation seulement : l'apprentissage séquentiel strict (init depuis R1 simple → R2/R3) provoque de l'oubli (R1 : 0,33 ; R0 : 0 en J0) et n'améliore pas R2/R3 ; l'initialisation depuis R1 simple n'améliore pas R1 complet à budget égal (0,79 vs 0,75, un seul run).
9. Remontant/descendant : non évalué (régimes de contenu interrompus).
10. Raisonnement latent : non évalué (aucun niveau R1–R3 réussi ; la condition préalable de la directive — R1–R3 fonctionnels — n'est pas remplie).

## 5. Interprétation et limites
- Le goulot est de l'**efficacité d'échantillonnage** d'une composition conditionnelle (indicateur × propriété × égalité) plus que d'une impossibilité : R1 complet croît avec le budget (0,75 → 0,86), la forme simple est maîtrisée en 50k, le surapprentissage est parfait.
- La capacité (d=128, 4 couches) n'a pas aidé à budget égal (0,71 contre 0,75) — non concluant (un run).
- Rien ne contredit la fiabilité d'un surapprentissage « par mémorisation » : l'audit ne distingue pas mémorisation et règle ; les rangs R3/R4 hors entraînement sont à hasard/plancher.
- Valeurs partagées et capacité : un run chacun, graine unique.
- **Porte de marge d'ICL-01a″ : non franchie** (R3/R4 ≤ 0,35, inchangée). Pas de protocole confirmatoire actualisé à présenter.

## 6. Suite (à décider, rien lancé)
(a) Réplication (≥ 3 graines) de R1 simple / R1 complet / R2 pour confirmer le signal diagnostique ; (b) rung intermédiaire : R1 forme complète avec curriculum de difficulté *dans* la tâche (masque 1 → 2–3 propriétés, intercalaires 0 → 4) et budget ≥ 150k ; (c) R2 avec maintien de R1 (J1 réel, sans oubli) ; (d) représentation par objet (R-B) ; (e) seulement après R1–R3 : T0–T4 (LatTransformer). Les régimes J0/J1/J2 ne seront comparés qu'avec un niveau R1/R2 stable.
