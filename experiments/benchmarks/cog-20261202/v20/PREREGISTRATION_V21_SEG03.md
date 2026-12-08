# Préenregistrement V21 — SEG-03 : découverte fonctionnelle des unités (répétition avec variation × réutilisation dans une seconde tâche), pilote borné
Rédigé avant exécution (essais techniques de 30 maj., graine 99, hors analyse). Antécédents : SEG-01 (sur-segmentation au niveau des lettres), SEG-02 (le coût par frontière fait basculer en sous-segmentation). Directive : pressions privilégiées = répétition avec variation de surface ; réutilisation dans une seconde tâche.
## Instrument (`Seg04`, classes `/tmp/icl-rel41`)
- AbsWorld, entrée en lettres seules, plus un **état initial observable** x0 : conséquence = x0 ∘ produit.
- Varient indépendamment : lettres (lexique par monde), longueurs (variantes de 2 à 5 lettres), contextes (chaîne markovienne), transformations (2 motifs par élément de S3), compositions (K = 1–4 à l'entraînement, 6 et 8 en test), conséquences (x0).
- Paires ressemblantes (distance de Hamming 1, effets différents).
- **Variantes retenues** : variante 1 des motifs 0, 2, 4, jamais vues à l'entraînement. Elles servent de nouvelles réalisations d'une fonction connue.
- **Identifiabilité vérifiée avant entraînement** (`seg03/identifiabilite.txt`, mondes 17, 3, 5, 1017) : 15/15 mots d'entraînement à effet déterminé de façon unique par les observations ; 0 variante retenue dans le flux ; 4/4 paires ressemblantes d'effets différents ; analyse symbolique 2000/2000.
## Bras (3 000 mises à jour ; opérateur commun : repli gauche depuis z0 = état initial, **identique dans tous les bras**)
TREE sur une segmentation latente n'est pas encore implémentable de façon différentiable : écart déclaré à la directive, à traiter dans une étape ultérieure.

| Bras | Contenu | Informations et budget supplémentaires |
|---|---|---|
| S0 | T1 seule, segmentation apprise | 32 exemples T1 par maj. |
| S0x | contrôle à données égales | 48 exemples T1 par maj. |
| S1 | + répétition avec variation et comparaison : 10 unités (e1, e2 = même suite de motifs sous d'autres variantes de surface, e3 = paire minimale) par maj. ; perte contrastive (e1 ~ e2, e1 ≁ e3) | 18 requêtes par unité (conséquences sur les 6 états initiaux, d'où se déduit l'égalité ou la différence de fonction) ; 32 exemples T1 par maj. |
| S2 | + T3, sélection d'une transformation adaptée à un but : 16 épisodes par maj. ; candidats isolés (délimités) traités comme une unité | prior architectural explicite ; 3 requêtes par épisode |
| S3 | S1 + S2 | |
| A | référence, frontières exactes | privilégiées |
| D | référence, segmentation statistique | — |
| N | référence, aucune segmentation | — |

Unités (graine d'initialisation, monde) : (1, 17), (2, 3), (3, 5). Graines et mondes sont distincts ; 24 exécutions.
## Mesures
- Exactitude K = 1–8 avec x0 aléatoire ; compositions inédites.
- Nouvelles réalisations (variantes retenues) sans adaptation.
- Nouveau lexique avec 200 maj. d'expériences (K ≤ 2), puis K3–4, comparé au même budget depuis zéro.
- Frontières (descriptif).
- Géométrie des unités, avec U = cos(motifs différents de même effet) − cos(effets différents) :
  - même mot dans des contextes différents ;
  - motifs différents de même effet ;
  - effets différents ;
  - paires ressemblantes d'effets différents (non-effondrement).
- Substitution : motif de même effet → prédiction inchangée ; ressemblant d'effet différent → conséquence correcte.
- Transfert sans entraînement : T1 → T3 et T2 (équivalence dérivée des conséquences prédites).
- Coûts : exemples, épisodes, requêtes, temps.
## Contrastes principaux (2)
- **C1 : S1 vs S0.**
- **C2 : S2 vs S0.**

Mesure principale : U. Règle : différence ≥ 0,20 et séparation des 3 unités (min > max). S3, S0x et les références sont descriptifs.
## Critère « unités fonctionnelles découvertes » (≥ 2/3 unités)
1. K6 et K8 ≥ 0,90.
2. U ≥ 0,50 **et** cos(ressemblants) ≤ cos(effets différents) + 0,20 (pas d'effondrement).
3. Substitution de même effet inchangée ≥ 0,90 **et** ressemblant correct ≥ 0,90.

Les frontières du générateur ne sont pas exigées : des segmentations alternatives fonctionnellement équivalentes sont admises. La fréquence (bras D) n'est pas une preuve d'identité conceptuelle.
## Arrêt
Pas d'extension (budgets, TREE latent, mondes supplémentaires) sans nouveau préenregistrement.

## Addendum (écrit avant toute observation des résultats SEG-03) — contrôle d'organisation S1o
**S1o** reçoit les mêmes unités e1/e2/e3, dans la même organisation du flux que S1, **sans perte contrastive**, donc sans l'information supplémentaire tirée des 18 requêtes. Il distingue l'effet de l'organisation (S1o vs S0) de celui de l'information de comparaison (S1 vs S1o).
- Classes `/tmp/icl-rel42` : identiques pour les autres bras.
- Mêmes 3 unités (graine, monde).
- Contraste descriptif (non principal).
