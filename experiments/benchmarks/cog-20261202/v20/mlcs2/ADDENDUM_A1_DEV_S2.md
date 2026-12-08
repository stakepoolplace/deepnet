# MLC-S2 — Addendum A1 : phase de développement de S2 par étapes et progression diagnostique — 2026-12-07
Déclaré **avant** toute exécution de développement. Directive « V21 — Première validation expérimentale de HCMT et reprise de l'apprentissage compositionnel », §2. Le brouillon `PREREGISTRATION_V21_MLCS2.md` n'est pas gelé ; cet addendum le précise sans abaisser aucun seuil. Régime principal : M0 REL (`mlcs2/regime.txt`).

## Motif
- Débit mesuré sur la machine locale peu chargée : 60 mises à jour en 60 s, soit environ **1,0 s par mise à jour** (lot 32, REL, M0, JOINT, un processus).
- Le plan de développement du brouillon prévoit 10 exécutions avec un plafond de 24 000 mises à jour, soit environ 6,7 h chacune et environ 67 h en tout. C'est incompatible avec la consigne « ne lance pas immédiatement une campagne complète ».
- La directive demande de commencer par S2 et une progression diagnostique.

## Changements (phase A uniquement)
1. **Développement par étapes.** La phase A porte sur S2 seulement : régime **S12** (étapes {S1, S2} tirées uniformément). Maîtrise : S1 et S2 ≥ 0,95 sur 200 épisodes, lors de deux évaluations consécutives à 250 mises à jour d'intervalle.
   - S3–S5 ne sont pas entraînés dans cette phase. Ils seront développés à leur tour seulement si S2 est confirmé (règles d'évaluabilité du brouillon, §4 : « si S2 n'est pas démontré, S3 et au-delà sont descriptifs »).
2. **Exécutions de développement** (monde 0, graine 1, jamais les mondes 1–3 de confirmation) :
   - **G-S2** : REL, M0, S12 — bras principal ;
   - **R-M3-S2** : REL, M3, S12 — référence diagnostique et contrôle d'efficacité ;
   - plafond de **12 000** mises à jour (au lieu de 24 000), arrêt à la maîtrise stable.
   - ABS, NOPE, CUM et AUX ne sont pas développés dans cette phase (coût).
3. **Règle de budget inchangée** : B = 1,5 × maîtrise stable, arrondi au 500 supérieur, borné à [2 000 ; 24 000], par objectif. Une seule exécution de développement par objectif, d'où « maximum » = cette exécution. Le budget fixé vaut pour toutes les positions de l'objectif.
   - **Si G-S2 ne maîtrise pas avant 12 000** : le budget **n'est pas fixé**. La clause « B = 24 000 » du brouillon supposait un plafond de développement de 24 000, qui n'a pas été exploré. La décision revient à l'utilisateur : prolonger le développement à 24 000, ou réduire le modèle ou le lot par un nouvel addendum. Aucune confirmation n'est lancée.
4. **Progression diagnostique** (exploratoire, `MlcS2Diag`), mesurée toutes les 1 000 mises à jour, à 0 et à la fin :
   - exactitudes S1, S2 et sous-tâches D9, D10, D11, plus P1 conjoint ;
   - sondes linéaires couche par couche (couleur récupérée, transformation, réponse) ;
   - tête de sortie, et part des sorties qui sont des couleurs.

   Sous-tâches, chacune entraînable seule (régime `D9`, `D10`, `D11`, REL M0, plafond 4 000) :

   | Sous-tâche | Démonstrations | Requête | Étapes requises |
   |---|---|---|---|
   | D9 | couleurs explicites « f c = c′ » | « f c » | identification + application, sans aucune récupération |
   | D10 | par mots (récupération) | couleur explicite | la récupération sert l'identification |
   | D11 | couleurs explicites | par mot | la récupération sert l'application ; transmission de l'intermédiaire |

   - S2 = D10 ∧ D11. Les sous-tâches ne sont jamais tirées en JOINT, CUM ou S12 (contrôle 23).
   - Pour G-S2 et R-M3-S2, D9–D11 sont **hors distribution** (jetons de couleur à une place de mot) : descriptif seulement.
5. **Références** (`mlcs2/references-diag-S2.txt`) :
   - copies, majorité et solveur (= 1,000) ;
   - **mémorisation d'une combinaison fixe** : table (mot-fonction, entrée) → réponse majoritaire apprise sur 20 000 épisodes. Elle donne 0,157–0,189, soit le hasard : la tâche n'est pas résoluble par combinaison fixe, puisque les règles et associations sont retirées à chaque épisode.
6. **Gel.** Un fichier de gel pour la confirmation S2 (bras G et R-M3 au budget fixé, mondes 1–3, graines 101–103, critères S2 du brouillon §4) n'est préparé **que si** G-S2 maîtrise S1 et S2 en développement. Sinon : rapport de non-évaluabilité au budget de développement.

## Contrôles
`mlcs2/selftest-mlcs2-A1.txt` : les 27 contrôles d'origine, plus 3 pour l'addendum :
- solveur = générateur sur D9–D11, avec requête en couleur seulement pour D9/D10 ;
- tirages des régimes ;
- `hiddenAll` cohérent avec `hidden`.
