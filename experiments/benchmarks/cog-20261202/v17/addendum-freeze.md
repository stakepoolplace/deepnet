# Addendum de gel v17 (2 décembre 2026) — avant exécution de langtests et de l'expérience 1

Empreintes sha256 des fichiers de l'instrument (tout changement ultérieur doit être consigné ci-dessous avec sa raison, sans modification des critères) :

```
267a9f042b8a3b80c528375a8d852337394ed85fd6b4db968b908585fcc907bd  lang/world.py
f10e3c5cbbbac2e0f13621e345f84f850edf6c239975dda9c3c5af3a01f017fb  lang/lang.py
04d4cbde897f8ae22be34b18a8407b1907ff45b50467db938d70312fcc087d72  lang/langbench.py
7107de334de9a00f1818162de6ef181373d4eec6673659f5edce2bb0f9e87d26  lang/langtests.py
d870b066be7c8953198f89551bfeab932db9b043da14ff7e463615b078b9c9e2  PREREGISTRATION_V17.md
5cf33c788015d2f5636100a3ad5298b5e31fdad7a47e8df25c485ab0c2a1524e  LANGUAGE_L1_SPEC.md
```

## Correctifs de banc après la première exécution de `langtests.py` (sans modification du moteur ni des critères)
Résultats initiaux conservés : `lang/langtests-output-initial.txt`, `lang/langtests-results-initial.json` (2/12 critères satisfaits).
1. **LANG-01** : l'appariement par taille avec p = 3 était dégénéré (deux tailles seulement, toutes les entités avaient la même taille) : p = 2 pour cet appariement. Critère inchangé.
2. **LANG-11** : en contexte sans lampe aucune ouverture n'existe, la précision équilibrée est indéfinie (NaN) : la mesure de ce contexte devient la spécificité (négatifs prédits négatifs) ; critère inchangé (≥ 0,85).
Seuls LANG-01 et LANG-11 ont été relancés. Nouveau total : 3/12 (LANG-01, 02, 10). `lang/langtests.py` modifié ; sha256 : voir ci-dessous.
da2a448bbe395aefc08d036cff1e33783ca5318b724c0409419830bb9a5b7723  lang/langtests.py
