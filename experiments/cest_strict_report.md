# Transfert STRICT : entraînement sur quantités physiques SEULEMENT, test sur contraintes temporelles

Graines : 3 · epochs : 24 · n=500. L'entraînement ne contient AUCUN épisode temporel (ni heures, ni durées, ni mots BEFORE_BY/AFTER_BY) ; les concepts temporels sont seulement ancrés (composition des faits, sans supervision de raisonnement). Test : mots abstraits REL_PLUS / REL_MINUS appris sur des quantités, appliqués à des heures absolues et des durées.

| Variante | quantités physiques (IID, %) | contraintes temporelles inédites (%) | compétence (%) | opération (%) | opérandes (%) |
|---|---|---|---|---|---|
| A_INITIAL | 99.9 ± 0.6 | 0.0 ± 0.0 | 40.3 ± 1.1 | 69.8 ± 58.4 | 35.9 ± 8.3 |
| B_PREDEFINED_ROUTER | 99.7 ± 1.2 | 1.3 ± 3.8 | 43.2 ± 7.2 | 79.1 ± 41.3 | 33.3 ± 11.0 |
| C_EMERGENT | 99.4 ± 1.6 | 7.7 ± 24.4 | 52.7 ± 40.6 | 61.1 ± 39.2 | 38.8 ± 31.3 |
| D_EMERGENT_MEMORY | 99.4 ± 1.6 | 7.7 ± 24.4 | 52.7 ± 40.6 | 61.1 ± 39.2 | 38.8 ± 31.3 |
