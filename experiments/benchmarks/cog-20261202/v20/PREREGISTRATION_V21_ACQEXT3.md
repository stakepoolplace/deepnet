# PRÉENREGISTREMENT V21 — ACQ-EXT3 : curriculum cumulatif pour intégrer une transformation nouvelle — 2026-12-06 (nuit)
Directive « Généralisation associative, segmentation neuronale et développement cumulatif », §6. Pilote exploratoire borné. Fait suite à `REPORT_V21_ACQEXT2.md`.
- Code : `fr.rcrn.icl.AcqExt3` (classes `/tmp/icl-rel58`, copie figée `/tmp/acqext3-classes-frozen`), contrôles 9/9 (`acqext3/selftest-acqext3.txt`).
- Monde, réseau et ensemble H : `AcqExt` et `AcqExt2`, inchangés. H n'est le produit d'**aucun** sous-mot contigu des expériences.
- L'opérateur TREE est **entièrement plastique** dans toutes les conditions : ACQ-EXT2 a montré qu'il doit s'adapter.
- Mondes **neufs** 44, 55, 66 (vérifiés : 0 violation de H, c identifiable) × initialisations 1–3, soit 9 exécutions. Base entraînée sur {a, b} : 8 000 mises à jour.

## Plan factoriel : ordre × maintien des anciennes acquisitions, à expériences identiques
- **Expériences** : les mêmes 183 expériences enrichies (5 étapes d'ACQ-EXT2). Chacune est vue **exactement 262 fois**, soit 47 946 expositions et environ 3 000 mises à jour de 16, comme le budget d'ACQ-EXT2.
- **Ordre** :
  - **MIX** : mélange ;
  - **SEQ** : séquentiel strict par étape ;
  - **CUM** : cumulatif ; les expositions d'une expérience de l'étape s sont réparties sur les étapes s à 5, donc les expériences anciennes restent présentes jusqu'à la fin.
- **Rejeu des anciennes acquisitions** (mots sur {a, b}, tampon de la base) : non, ou oui avec 16 par mise à jour. Le rejeu est compté.
- **Conditions** :
  - A0 = MIX ;
  - A1 = SEQ ;
  - **A2 = CUM** ;
  - **A3 = CUM + rejeu** ;
  - contrôles MIXr et SEQr ;
  - A4 = réentraînement conjoint, référence de coût.
- **Comparaisons qui séparent l'effet de l'ordre du maintien** :
  - A2 − A1 : ordre cumulatif contre séquentiel, sans rejeu des anciennes acquisitions ;
  - A3 − A2 et SEQr − A1 : maintien des anciennes acquisitions par le rejeu ;
  - A2 − A0 : cumulatif contre mélange, à maintien égal des expériences nouvelles.

## Mesures (à chaque frontière d'étape et à la fin)
Les mesures sont rapportées séparément :
- maîtrise de c : c seul, mots à un c ;
- anciennes acquisitions ;
- compositions mixtes inédites : un c et des anciens, produit ∉ H ;
- plusieurs occurrences de c, inédites, produit ∉ H ;
- **séquences inédites dont le résultat fonctionnel était déjà connu** : produit observé à l'entraînement, ∉ H ;
- **transformations fonctionnellement absentes** : produit ∈ H. Ces deux dernières mesures ne sont **jamais** confondues ;
- exactitude sur les expériences de chaque étape, pour localiser l'oubli ;
- fermetures ;
- coûts : mises à jour, expositions, expériences uniques, répétitions, rejouées, compositions, secondes.

## Critères
- **AE1, cumulatif contre séquentiel** (A2 − A1) :
  - moyenne de (mixtes, plusieurs c) ≥ +0,10 dans ≥ 7/9 ;
  - **et** minimum, sur les 5 étapes, de l'exactitude finale par étape ≥ +0,20 dans ≥ 7/9. Le cumulatif doit réduire l'oubli interne.
- **AE2, cumulatif contre mélange** (A2 − A0) : moyenne de (mixtes, plusieurs c) ≥ −0,03, non-infériorité. Le gain éventuel est rapporté.
- **AE3, rejeu des anciennes** (A3 − A2) :
  - anciennes ≥ +0,05 en moyenne, **ou** A3 anciennes ≥ 0,95 dans ≥ 7/9 ;
  - **et** compositions ≥ −0,03.
- **AE4, intégration**, critère d'ACQ-EXT inchangé : nouvelle_1c ≥ 0,90, compositions_2-3c ≥ 0,85, anciennes ≥ 0,95 et fermeture minimale ≥ 0,85. Le compte est rapporté par condition.
- **AE5, inédites** : H ≥ 0,80, rapporté à part. Les séquences inédites à résultat connu sont rapportées à côté, **sans** compter comme extension conceptuelle.

## Limites déclarées
- Groupe fini à 24 éléments, une seule transformation nouvelle.
- Les étapes sont conçues par le concepteur.
