# V20 — Préenregistrement : instrument de composition relation × opération (Phases 1–2)

Indépendant de R-B, R-C et des lots précédents (non relancés). Code : `RelComp.java` (+ `RelLayout.Net` mode flat, inchangé). Audit : `selftest-relcomp.txt` (34 contrôles). Somme de contrôle : `freeze-comp.txt`, rédigé AVANT toute exécution d'entraînement de ce protocole.
Jeux ARC-AGI-3 réservés, split de test du générateur, cogd non touchés. Aucun commit ni push.

## 1. Instrument (Phase 1, validé par l'autotest)
Relations LT_p (x.p < y.p), SUC_p (y.p = x.p + 1), p ∈ {0,1,2} ; opérations ID, NEG, SWP (échange des arguments) ; 18 cellules. Entrée `BOS REL OP x(3) y(3) MASKC → OK/FAIL`, disposition fixe, valeurs 0–9, REL/OP symboles arbitraires (permutation par graine `ren`). Aucun opérateur fourni. Génération constructive (libellé d'abord). Les valeurs inédites sont exclues (l'ordre de valeurs jamais vues n'est pas apprenable).
Partitions : 6 cellules tenues à part (une par relation ; ID jamais ; NEG tenue à part pour les relations d'un ensemble S, SWP pour les autres) ; 12 cellules d'entraînement (chaque relation avec ID et une autre opération ; NEG et SWP vues sur 3 relations chacune). **Confirmatoires** C1 S={LT0,LT1,SUC2}, C2 S={LT2,SUC0,SUC1}, C3 S={LT0,LT2,SUC1}, C4 S={LT1,SUC0,SUC2} (chaque relation tenue à part sous NEG dans 2 partitions et sous SWP dans 2). **Développement** D1 S={LT0,SUC0,SUC1}, D2 S={LT1,LT2,SUC2}.
Jeux : entraînement = pool fini de 4 000 instances par cellule d'entraînement (48 000) ; **TRAIN** = ces instances ; **IID** = instances neuves (disjointes du pool) des cellules d'entraînement ; **COMP** = instances neuves des cellules tenues à part ; **CF_IID** = sonde contrefactuelle jointe sur les cellules vues non-ID (mêmes x,y, (r,ID) et (r,o) ont des réponses opposées ; les deux doivent être justes) ; **CF_COMP** = même sonde sur les cellules tenues à part ((r,o) tenue à part, (r,ID) vue). Un modèle qui ignore l'opération obtient 0 aux sondes.
Références (autotest, valeurs observées sur COMP) : oracle 1,00 ; LR_SHARED (relation fournie, poids d'opération partagés) 1,00 → résoluble par composition ; LR_CELL (mémoriseur par cellule) 0,50 ; NB jetons 0,50–0,51 ; REL_VIEW 0,17–0,32 (raccourci « relation seule » : inférieur au hasard) ; oracle sans opération 0,09–0,15 ; oracle sans relation 0,49–0,50. Un modèle qui n'a pas appris à composer et s'appuie sur la relation seule est donc **sous 0,5** sur COMP.
Correction d'audit consignée avant tout entraînement : le premier autotest (`selftest-relcomp-run1-seuil-nuisance-fixe.txt`, 33/34) échouait sur un seuil fixe d'indépendance des nuisances (0,03) qui ignorait les comparaisons multiples (720 tests, écart max 0,037 = z 3,3) ; remplacé par un seuil de Bonferroni sur |z| (4,0). Le générateur n'a pas changé.

## 2. Phase 2 — Transformer plat de référence (EXPLORATOIRE, partitions de développement D1, D2)
SequenceTransformer d=64, 3 couches, 4 têtes, dff=128 ; 150 000 exemples tirés du pool, lot 8, lr 2e-3 cosinus ; graines 1–3 par partition (6 entraînements). Les partitions C1–C4 ne sont pas évaluées dans cette phase ; aucun changement de l'instrument, de la taille des pools ou du budget ne sera fait d'après ces résultats sans nouvel erratum ni nouveau préenregistrement.
**Seuil d'évaluabilité IID (fixé avant interprétation de COMP)** : un entraînement est évaluable ssi TRAIN ≥ 0,97, IID ≥ 0,95, CF_IID ≥ 0,90 et TRAIN − IID ≤ 0,03. Une partition est évaluable ssi ≥ 2 graines sur 3 le sont. Sinon : **non évaluable** (COMP non interprété ; ni succès ni échec de composition).
Lectures de COMP (partitions évaluables ; lecture par graine, cellule par cellule rapportée) :
- **Composition (au sens faible)** : COMP ≥ 0,90 et CF_COMP ≥ 0,80.
- **Mémorisation par cellule** : IID ≥ 0,95 et COMP ∈ [0,40 ; 0,60].
- **Raccourci « relation seule »** : COMP < 0,40 (cf. REL_VIEW).
- Intermédiaire sinon (rapporté tel quel, sans verdict).
Ces lectures sont **diagnostiques** : la phase 2 ne confirme rien. La confirmation (C1–C4, 3 graines chacune, ren ∈ {0,1}) ne sera préenregistrée qu'après la phase 2, avec des seuils reportés ici : composition démontrée si, dans ≥ 3 des 4 partitions évaluables, ≥ 2 graines sur 3 satisfont la lecture « Composition » et qu'aucune cellule tenue à part n'a une exactitude moyenne < 0,70 ; le résultat est donné cellule par cellule pour qu'aucune conclusion ne dépende d'une partition.

## 3. Phase 3 (préparation seulement)
Voir `PROTOCOL_V20_COMP_ARCHITECTURES.md` : aucun entraînement d'architecture conceptuelle avant le résultat de la phase 2 et la validation du protocole.
