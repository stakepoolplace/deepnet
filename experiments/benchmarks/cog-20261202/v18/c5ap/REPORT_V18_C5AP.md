# Rapport V18 — C5a′ (organisation hiérarchique des hypothèses et pertinence du désaccord)

Préenregistrement `PREREGISTRATION_V18_C5AP.md` (hachages `freeze-c5ap.txt`) ; graines confirmatoires eq 601–636, and 701–724, ctx 801–824 ; sorties `c5ap-analysis.txt`, `c5ap-criteria.txt`. Conclusions limitées à des états construits dans un monde minimal à trois structures ; aucune exploration autonome ni planification épistémique n'est testée. AUC de C5a non arrondie : 0,695602 (`c5a-auc-unrounded.txt` ; verdict C5a inchangé).

## Verdict : PASSAGE À C5b NON ATTEINT. L'extension s'arrête.
Conditions non satisfaites : références de génération fonctionnelle (0,444 < 0,90), de conservation (0,444 < 0,80) et de top-1 (0,394 < 0,60). Tout le reste du bloc de passage est satisfait : fuite 36/36 ; R1 invariance ; R2 ordre/renommage ; R3 faux positifs ; R4 préservation ; R5 gain sur le hasard ; R8 abstention. R6, R7, R9 (rapportés) : non atteints.

| Critère | Résultat | Seuil | Verdict |
|---|---|---|---|
| R1 duplication ×20 (fam / famcx) | action changée 0,000 ; décalage 2·10⁻¹⁷ | ≤ 0,02 ; ≤ 10⁻⁶ | atteint |
| R1 sensibilité du test (poids plats) | décalage de D 0,116 ; action changée 0,046 | ≥ 0,02 | test informatif |
| R2 ordre / renommage | 1,000 / 1,000 | ≥ 0,95 | atteint |
| R3 fausses annonces eq : C / B | 0,292 / 0,583 (ratio 0,50) ; diff −0,292 [−0,444 ; −0,153] | ≤ 0,70 ; IC < 0 | atteint |
| R3 and | 0,375 / 0,625 (0,60) ; diff −0,250 [−0,417 ; −0,083] | ≤ 0,80 ; IC < 0 | atteint |
| R4 C − B top-1 (eq / and) | +0,014 [−0,023 ; 0,051] / +0,014 [0,000 ; 0,042] | ≥ −0,05 ; bas ≥ −0,10 | atteint |
| R5 C − hasard (eq / and) | +0,317 [0,187 ; 0,451] / +0,215 [0,076 ; 0,368] | ≥ +0,20, IC > 0 | atteint |
| R6 C − B (normalisation) | +0,014 [−0,023 ; 0,056] (eq) | ≥ +0,10 | non atteint |
| R7 D − C (contre-exemples) | −0,171 [−0,278 ; −0,079] (eq) ; −0,139 [−0,250 ; −0,042] (and) | ≥ +0,05 | non atteint (et dégradation) |
| R8 E[C] fausses annonces / rappel / top-1 conditionnel | 0,056 / 0,435 / 0,925 | ≤ 0,20 / ≥ 0,40 / ≥ 0,60 | atteint |
| R9 insuffisance (hold-out interne) | ctx 0,167 ; eq 0,167 | ≥ 0,50 ; ≤ 0,20 | non atteint (non sensible) |
| Références (eq, fonctionnelles) génération / conservation / top-1 / AUC | 0,444 / 0,444 (B) / 0,394 (C) / 0,705 (B) | 0,90 / 0,80 / 0,60 / 0,70 | AUC seul atteint |

## Réponses
1. **La multiplicité syntaxique influence-t-elle artificiellement la plausibilité ?** Oui, mécaniquement, dans les poids par modèle : dupliquer ×20 les variantes d'une famille décale D de 0,116 (poids plats) et change l'action choisie dans 4,6 % des états. Avec poids de famille indépendant du nombre de variantes, l'effet est nul. Cela ne montre pas que le moteur de C5a était biaisé en pratique sur les choix : les actions choisies n'ont presque pas changé.
2. **Explique-t-elle les différences de conservation entre propriétés ?** Non démontré. La conservation dépend de T (ori la plus faible) mais le regroupement ne la modifie pas (C = Z = 0,361 ; Dor/Cor = 0,444 = plafond de génération). À 150 événements, ≈ 744 variantes dans Δ forment ≈ 10,6 familles retenues sur 50–77 familles générées.
3. **Organisation en familles sans catégories privilégiées ?** Oui : le cœur relationnel (littéraux de comparaison, attributs comme variables) forme les familles sans catégorie couleur/forme/orientation ; 8,6 familles par monde ont la même extension observée (équivalence observationnelle séparée) et 4,9 familles conservent ≥ 2 variantes aux prédictions distinctes.
4. **Améliore-t-elle la conservation ?** Non (0,361 contre 0,444 pour B).
5. **Désaccord entre familles plus informatif ?** Il est plus *sélectif* (désaccord parasite 0,79 → 0,67 ; fausses annonces ÷ 2) sans changer le top-1 (C − B ≈ +0,014) : il enlève du bruit sans augmenter la sélection correcte. Le désaccord interne aux familles (D2) est quasi nul (0,006 contre D1 0,107).
6. **Variantes contextuellement importantes préservées ?** Les variantes de prédictions distinctes sont conservées (4,9 familles) ; leur utilité contextuelle n'est pas mesurée par ce protocole (ctx non représentable).
7. **Reconnaissance de l'absence d'expérience immédiatement discriminante ?** Avec un seuil de masse θ = 0,15 fixé sur développement : fausses annonces 0,056, rappel 0,435, couverture 0,19, précision d'engagement 0,93, top-1 conditionnel 0,925. C'est un gain réel du compromis, mais avec un rappel modeste (43 %) et une couverture de 19 % (l'abstention n'est pas systématique : 0,435 des occasions sont saisies). En revanche, la reconnaissance d'un registre insuffisant (R9) échoue : sur ctx, la précision de la famille de tête sur le hold-out interne est ≥ 0,8 dans 83 % des cas (même taux que sur eq) ; l'agent ne distingue pas « données insuffisantes » de « hypothèses disponibles insuffisantes ».
8. **Déficits persistants avec conservation par oracle ?** Dor/Cor ne dépassent pas 0,444 de conservation (plafond = génération) ; Cor top-1 = 0,403 ; l'oracle de sélection montre que dans 41 % seulement des états à expérience discriminante le registre voit un désaccord sur elle. Le plafond est donc double : génération/rétention et visibilité du désaccord.
9. **Généralisation à plusieurs structures ?** eq et and donnent les mêmes conclusions (R3–R5 atteints, R6/R7 non) ; ctx (non représentable) : génération 0/24, le moteur propose pourtant des familles et des désaccords (top-1 0,31, au-dessus du hasard 0,11) et ne signale pas son insuffisance.
10. **Conditions de passage à C5b ?** Non, à cause des références (génération, conservation, top-1).

## Constats post-hoc (non préenregistrés ; aucun verdict modifié)
- Le critère de correction fonctionnelle (prédiction binaire p ≥ 0,5) est trop dur : la règle canonique [eq(T) ∧ zone de main] a un **corps** correct sur toutes les portes des états construits (0 erreur), mais P(y|corps) = 0,37–0,53 car elle est aussi vraie quand on clique l'acteur resté en place (y = 0) ; la convention binaire à 0,5 la fait prédire « non » partout (`c5ap-posthoc-gen.txt` : 10/36 ; `c5ap_posthoc_body.py`). Avec une prédiction « le corps est vrai » : génération 0,750 (contre 0,444) mais conservation 0,389 et top-1 0,389 inchangés (`c5ap-posthoc-body.txt`) : la perte principale est la **troncature** (≤ 12 familles retenues sur 50–77 générées, classement par bits) et non la génération seule. Cette convention affecte aussi le désaccord de C5a et de C5a′ (un modèle à P < 0,5 ne vote jamais « oui »). À préenregistrer séparément : désaccord à partir des corps et des probabilités, pas du seuil binaire.
- Le critère par famille de C5a (eq(T) présent) surestimait la qualité fonctionnelle : 0,72–0,81 contre 0,28–0,44 en fonctionnel. Les conclusions de conservation de C5a doivent être lues avec cette réserve (le verdict de C5a reste inchangé).
- `conj` (condition à lampe) : aucune règle correcte générée (0/4 en pilotage) ; non retenu, cause non investiguée.
- FAM-10 (révision après intervention) : 21 actions exécutées, **aucune** réellement discriminante (l'action de plus fort désaccord ne dissocie pas) ; la révision n'a donc pas pu être évaluée.

## Déficit responsable
(i) **Troncature de la conservation** par classement (la bonne hypothèse est générée dans ≈ 75 % des cas sous prédiction par corps mais retenue dans 39 %) ; (ii) **désaccord binarisé à 0,5** qui masque des hypothèses correctes à probabilité modérée ; (iii) **absence de signal d'insuffisance du registre**. La pondération par contre-exemples distincts, telle que définie, dégrade la sélection (D < C).

## Limites
Monde minimal à 3 structures, états construits à main imposée, 24–36 mondes par structure ; θ fixé sur 24 mondes de développement ; contre-exemples pondérés sans calibration ; pseudo-poids non probabilistes ; sondes avec historique limité à 3 événements ; la comparaison A/B (hyp5) et C/D (hyp6) mêle deux implémentations de sondes (le registre « Z » à poids plats sur hyp6 sert de référence à registre identique). Les graines 601–636, 701–724, 801–824 deviennent diagnostiques.
