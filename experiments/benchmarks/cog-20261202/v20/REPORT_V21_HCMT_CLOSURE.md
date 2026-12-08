# V21 — HCMT CLOSURE/STAB : fermeture de TREE et noyau stable (2026-12-08, 1 h 45)
Préenregistrement : `PREREGISTRATION_V21_HCMT_CLOSURE.md` + addendum A (défaut d'espace d'injection pour SE, corrigé avant lancement). Gel : `hcmt/closure/freeze.txt` ; l'analyse `hcmt/closure/analyse.py` a été figée avant la lecture des résultats → `analyse.txt`.
- **Statut : exploratoire.**
- 30 exécutions : D, DF, SE, SES, DS × mondes 1–3 × graines 1–2. COMP, frontières PROVIDED (privilégiées), 4 000 mises à jour. 15 exécutions en local, 15 sur le PC de Gabin.
- Contrôles techniques :
  - oracle cohérent 60/60 ;
  - auto-transplantation sans effet (écart 0,0) dans toutes les exécutions ;
  - D reproduit le pilote 1 bit à bit.

## 1. Résultats par bras
| Bras | TRAIN | VAL | TEST_STRUCT | évaluable | série du critère | unité réelle | **composé** | gauche / droite | prof. 2 | constant | PPV | décodab. | paramètres actifs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D (`H3+local+nocpt`) | 0,995 | 0,998 | 0,935 | 6/6 | E | 0,990 | **0,977** | 0,966 / 0,987 | 0,945 | 0,196 | 0,93 | 0,89 | 167 240 |
| DF (`+fold`) | 0,998 | 0,998 | 0,964 | 6/6 | E | 0,994 | **0,991** | 0,984 / 0,998 | 0,977 | 0,196 | 0,97 | 0,95 | 167 240 |
| SE (`+tSE`) | 0,775 | 0,797 | 0,515 | **2/6** | T | 0,696 | **0,587** | 0,599 / 0,576 | 0,545 | 0,196 | 0,69 | 0,63 | 171 432 |
| SES (`+tSE+stab`) | 0,921 | 0,935 | 0,758 | 5/6 | T | 0,885 | **0,832** | 0,827 / 0,836 | 0,781 | 0,196 | 0,86 | 0,83 | 171 432 |
| DS (`+selfc`) | 0,994 | 0,989 | 0,924 | 6/6 | E | 0,987 | **0,970** | 0,965 / 0,974 | 0,946 | 0,196 | 0,93 | 0,92 | 150 776 |

Notes sur les séries :
- Série E : pour D, DF et DS, le composé est consommé par le niveau entier.
- Série T : le composé est consommé seulement par TREE. Pour D, DF et DS, la série T est quasi identique à la série E (0,977 / 0,992 / 0,971).
- Pour SE et SES, la série E reste au niveau du modèle constant (0,15–0,16), alors que la série T est exploitable (addendum A).

## 2. Verdicts préenregistrés
**Fermeture** (par exécution : TRAIN ≥ 0,90, composé ≥ 0,80, ≥ unité réelle − 0,10, ≥ constant + 0,30 ; bras : ≥ 5/6 exécutions, gauche et droite ≥ 0,70) :

| Bras | Exécutions satisfaites | Prof. 2 (secondaire) | Décodable sans être interchangeable | **Verdict** |
|---|---|---|---|---|
| D | 6/6 | 5/6 | 0/6 | **satisfaite** |
| DF | 6/6 | 6/6 | 0/6 | **satisfaite** |
| DS | 6/6 | 6/6 | 0/6 | **satisfaite** |
| SES | 4/6 | 3/6 | 0/6 | **non satisfaite** |
| SE | 1/6 | 1/6 | 0/6 | **non satisfaite** |

Pour SE, l'échec tient surtout à l'apprentissage : 4 exécutions sur 6 ont TRAIN < 0,90.

**Contrastes**

| Contraste | Écart | Verdict |
|---|---|---|
| DF − D sur le composé | +0,014 [−0,003 ; 0,031] | **plafond, non informatif** (D ≥ 0,90 dans 6/6) |
| DF − D, coût en VAL | 0,000 | pas de coût |
| DF − D, coût en TEST_STRUCT | +0,029 | pas de coût |
| SE − D en VAL | −0,20 | **non évaluable** (SE évaluable 2/6 < 4/6) |
| SE − D en TEST_STRUCT | −0,42 | **non évaluable** |
| SES − SE | — | **non évaluable** (même raison) |
| SES − SE en VAL, rapporté | +0,14, 5/6 | — |

**Corrélation de REP-LOC, confirmation indépendante** (n = 30, écart-type TEST_STRUCT 0,23) :

| Mesure | ρ | p | Verdict |
|---|---|---|---|
| `sonde_unites_sur_TREE` ↔ TEST_STRUCT | 0,797 | 1·10⁻⁴ | **confirmée** |
| composé ↔ TEST_STRUCT (rapporté) | 0,882 | — | — |

**Contrôle exploratoire, ajouté après coup.** La corrélation pourrait refléter le seul écart entre bras. Calculée **dans** chaque groupe, elle tient :

| Groupe | Mesure | ρ | p | Écart-type TEST_STRUCT |
|---|---|---|---|---|
| D/DF/DS (n = 18) | sonde | 0,44 | 0,03 | 0,064 |
| D/DF/DS (n = 18) | composé | 0,75 | 6·10⁻⁴ | 0,064 |
| SE/SES (n = 12) | sonde | 0,88 | 2·10⁻⁴ | 0,265 |
| SE/SES (n = 12) | composé | 0,94 | 1·10⁻⁴ | 0,265 |

C'est une association, pas une causalité : la qualité générale de TREE peut expliquer à la fois l'interchangeabilité et la généralisation.

## 3. Ce que montrent les résultats, et ce qu'ils ne montrent pas
Distinctions retenues (directive « Préservation… », §1) :

| Niveau | Statut ici |
|---|---|
| **Fermeture interne de TREE** : TREE consomme ses propres sorties aux nœuds internes pendant l'entraînement normal | induite par construction ; non testée comme telle |
| **Réutilisation hors contexte** : composé d'un **autre** épisode, injecté dans un receveur | **satisfaite** pour D, DF, DS (0,97–0,99, constant 0,20) |
| **Réutilisation en position de feuille** : à la place d'un mot, à gauche ou à droite, y compris à profondeur 2 | **satisfaite** pour D, DF, DS (gauche et droite ≥ 0,96 ; profondeur 2 ≥ 0,94) |
| **Fermeture fonctionnelle vis-à-vis d'autres mécanismes** | **non démontrée** |

Pourquoi la dernière ligne n'est pas démontrée :
- Pour D et DF, la série E (passage par les blocs conceptuels) égale la série T (TREE seul).
- DS, **sans attention entre unités**, satisfait la fermeture au même niveau : 0,970 contre 0,977.
- La réponse passe donc par TREE, et l'attention conceptuelle n'est pas un consommateur isolé par cet instrument.
- La lecture associative, le prédicteur et le niveau supérieur n'étaient pas présents.

**Conclusion à retenir** : sur COMP, avec des frontières fournies, un composé TREE est **interchangeable avec une unité réelle de même fonction, pour TREE, hors de son contexte d'origine et en position de feuille**. Ce n'est pas encore une fermeture fonctionnelle générale. Ce n'est pas non plus une découverte autonome des unités : celles-ci sont fournies.

Autres constats :
- **Contrainte `fold`** : son effet n'est pas mesurable, D étant déjà au plafond. Elle ne coûte rien, et la profondeur 2 passe à 6/6, contre 5/6 pour D (secondaire, non testé).
- **Noyau S appris depuis les unités** : SE seul est **difficile à apprendre** en 4 000 mises à jour (TRAIN 0,775).
  - L'objectif de stabilité (SES) améliore l'apprentissage (évaluable 5/6) sans atteindre D.
  - Dans SE/SES, la sonde linéaire de la pente est basse (0,63–0,72) alors que la fonction est souvent conservée. **L'échec d'une sonde linéaire ne prouve pas l'absence d'information.**
  - Aucun bénéfice du noyau S n'est démontré à ce budget.
- **Substituabilité corrigée** (R5, deux réponses justes exigées) : D 0,99, DF 0,99, DS 0,97–0,98, SES 0,85–0,90, SE 0,59–0,72. Un modèle constant obtient 0.

## 4. Limites
- Une tâche, frontières fournies, 6 exécutions par bras (plan monde × graine croisé), 4 000 mises à jour.
- Le composé est produit par TREE à partir des entrées de TREE du même modèle : aucune transplantation entre modèles.
- La série E ne sépare pas les consommateurs, puisque la réponse passe surtout par TREE.
- Les contrastes sur S sont non évaluables, ce qui n'est pas une réfutation.

## 5. Suite
Le critère de fermeture est satisfait (D, DF, DS). Conformément à la directive, **CLOSURE-GEN est préparé** (`PREPARATION_V21_CLOSUREGEN.md`), sans implémentation lourde ni lancement avant l'analyse complète de MLC-S2 A4.
