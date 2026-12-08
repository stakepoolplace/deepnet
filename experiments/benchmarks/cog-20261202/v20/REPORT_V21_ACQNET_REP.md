# REPORT V21 — ACQNET-REP : réplication d'AcqNet sur des initialisations et des mondes indépendants — 2026-12-06
Protocole figé : `PREREGISTRATION_V21_ACQNET_REP.md` (`freeze-acqnet-rep.txt`).
- 18 exécutions (PC distant) : graines d'initialisation 1–3 × mondes 0, 11, 22 × éléments retenus 0 ou 4.
- Journaux `acqnet/rep/`, analyse `acqnet/analyze_rep.py`, synthèse `acqnet/rep_summary.txt`.
- **Constituants (générateurs) fournis.** S4 est un instrument fini : il ne s'agit pas d'acquisition ouverte.

## Résultats
```
exécutions terminées: 18

## retenus=0 (n=9)
opérateur: L8 0.74–0.98, L12 0.23–0.81, injection 0.97–1.00
| cond | valides niv1 (moy) | reut2 moy [min–max] | reut4 moy | reut éléments retenus moy | reut connus moy | niv2 validées moy | reut niv2 moy | compositions acquisition | compositions/usage | stockés |
|---|---|---|---|---|---|---|---|---|---|---|
| S | 6.00 | 1.000 [1.00–1.00] | 1.000 | nan | 1.000 | 3.00 | 1.000 | 0 | 0.00 | 6 |
| T | 5.89 | 0.889 [0.78–0.97] | 0.583 | nan | 0.880 | 1.56 | 0.660 | 550 | 8.96 | 21 |
| R | 6.00 | 0.594 [0.51–0.64] | 0.318 | nan | 0.585 | 3.00 | 0.464 | 0 | 0.00 | 240 |
| M | 5.89 | 0.889 [0.78–0.97] | 0.583 | nan | 0.880 | 1.56 | 0.660 | 250 | 4.01 | 384 |
| P | 6.00 | 0.760 [0.52–0.90] | 0.395 | nan | 0.753 | 3.00 | 0.630 | 35485 | 4.01 | 384 |
E1 (M ≥4/6 validées et reut2 ≥0,85): 7 / 9
E3 n* = (A_M − A_T)/(c_T − c_M) : min -63.3 max -59.8 (négatif = amorti dès le premier usage)
P − M reut2 moyen: -0.129

## retenus=4 (n=9)
opérateur: L8 0.79–0.96, L12 0.44–0.81, injection 0.82–0.89
| cond | valides niv1 (moy) | reut2 moy [min–max] | reut4 moy | reut éléments retenus moy | reut connus moy | niv2 validées moy | reut niv2 moy | compositions acquisition | compositions/usage | stockés |
|---|---|---|---|---|---|---|---|---|---|---|
| S | 6.00 | 1.000 [1.00–1.00] | 1.000 | 1.000 | 1.000 | 3.00 | 1.000 | 0 | 0.00 | 6 |
| T | 5.78 | 0.854 [0.74–0.97] | 0.556 | 0.866 | 0.853 | 1.33 | 0.853 | 560 | 9.35 | 22 |
| R | 6.00 | 0.463 [0.43–0.49] | 0.259 | 0.452 | 0.508 | 3.00 | 0.510 | 0 | 0.00 | 240 |
| M | 5.78 | 0.854 [0.74–0.97] | 0.556 | 0.866 | 0.853 | 1.33 | 0.853 | 240 | 3.99 | 384 |
| P | 6.00 | 0.693 [0.39–0.89] | 0.349 | 0.702 | 0.712 | 3.00 | 0.851 | 33824 | 3.99 | 384 |
E1 (M ≥4/6 validées et reut2 ≥0,85): 5 / 9
E2 (M éléments retenus ≥2/3 validés et reut ≥0,80): 8 / 9
E3 n* = (A_M − A_T)/(c_T − c_M) : min -60.3 max -59.2 (négatif = amorti dès le premier usage)
P − M reut2 moyen: -0.162
```
Unités : compositions neuronales comptées ; « stockés » = entiers (S, T, R) ou flottants (M, P : 64 par macro).

## Verdicts (critères figés)
**E1, réplication du cycle** (M ≥ 4/6 validées et réutilisation à 2 unités ≥ 0,85 dans ≥ 7/9) :
- sans éléments retenus : **7/9, satisfait** ;
- avec 4 éléments retenus : **5/9, non satisfait**. Retenir des éléments dégrade l'opérateur : injection 0,82–0,89 au lieu de 0,97–1,00.

Le résultat d'une graine du rapport technique se réplique donc sur 3 mondes à générateurs aléatoires et 3 initialisations, avec une dispersion importante (réutilisation 0,78–0,97 ; L12 0,23–0,81).

**E2, macros d'éléments retenus** : M en valide ≥ 2/3 et les réutilise ≥ 0,80 dans **8/9 exécutions. Satisfait au sens du critère.** Réutilisation de ces macros : 0,75–0,94, contre 0,85 pour les macros d'éléments connus (moyennes 0,866 et 0,853).

**Erratum d'interprétation, constaté après exécution.** E2 avait été étiqueté « extension réelle de l'espace des transformations ». Or `trainOperatorHeld` n'exclut que les mots dont le **produit final** est retenu. Avec le parenthésage aléatoire, des **sous-arbres** dont le produit est retenu apparaissent librement comme représentations intermédiaires, sans supervision de sortie. E2 établit donc qu'un élément **jamais supervisé en sortie** peut être compilé, validé et réutilisé comme unité. Il n'établit pas l'intégration d'une transformation absente de l'espace fonctionnel interne : la catégorie (d) n'est **pas démontrée**. Un test strict demanderait des mondes où l'élément est hors de l'espace engendré pendant l'entraînement, par exemple un générateur nouveau introduit à l'acquisition. Ce test n'a pas été lancé.

**E3, coûts complets.**
- M est moins coûteux que T dès l'acquisition (≈ 245 compositions contre ≈ 555), parce que T recalcule la définition à chaque requête de validation. n* est négatif : amortissement immédiat, en compositions.
- À l'usage, M demande ≈ 4,0 compositions par item contre ≈ 9,0 pour T. M stocke 64 flottants par macro, contre 3–4 entiers pour T.
- **M et T ont exactement la même exactitude**, ce qui est attendu : M mémorise le vecteur que T recalculerait. La compilation est un pur échange calcul/mémoire, sans gain de compétence.
- **La référence symbolique compacte S domine sur tous les plans** :
  - exactitude 1,000 partout, y compris à 4 unités, au niveau 2 et pour les éléments retenus ;
  - 1 entier par macro, 0 composition neuronale, 3 consultations de table par item.

  Dans un domaine fini et entièrement connu, l'opérateur neuronal n'apporte rien qu'une table ne fournisse exactement. L'intérêt éventuel du neuronal reste à montrer là où aucune table n'existe : domaines non finis, constituants non fournis, perception bruitée.

**E4, comparaison P / M** : P (apprise depuis les seules issues, avec opérateur gelé) est en retrait de M (−0,13 et −0,16 en réutilisation à 2 unités). Elle coûte ≈ 34 000 compositions par acquisition (900 pas de gradient), soit environ 140 fois plus.

R (table contexte → issue) reste limité aux contextes observés : 0,46–0,59.

## Interprétation retenue
- Le cycle « définir → compiler → valider → réutiliser » se réplique sans éléments retenus (7/9), pas avec (5/9).
- La réutilisation cumulative reste fragile : niveau 2 1,3–1,6/3 validées par M, réutilisation à 4 unités ≈ 0,56–0,58.
- Catégories :
  - (a) transformation nouvelle par rapport aux générateurs : oui, trivialement ;
  - (b) transformation déjà présente dans l'espace fonctionnel : c'est le cas de toutes les macros testées, y compris celles d'éléments retenus (erratum ci-dessus) ;
  - (c) abstraction cumulative : partielle et fragile ;
  - (d) extension réelle : non testée correctement.
- Pas d'extension sans nouveau préenregistrement.
