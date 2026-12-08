# Rapport V19 — DEV-01″ (consolidation, maturation, réutilisation)

Préenregistrement `PREREGISTRATION_V19_DEV01PP.md` (hachages `freeze-v19-dev01pp.txt`) ; expérience A : 60 graines (301–360) ; expérience B : 90 graines (401–490) ; sorties `dev01pp/expA-analysis.txt`, `dev01pp/expB-analysis.txt`. Verdicts de DEV-01 et DEV-01′ inchangés. Note de lecture : dans la ligne « proportion maîtrisée selon le budget » de `expB-analysis.txt`, la valeur à 8 000 compte les graines censurées (bogue d'affichage de l'analyse, sans effet sur les critères, qui utilisent « < 8 000 ») ; les fractions maîtrisées correctes sont dans les lignes « maîtrisé ».

## Verdict
- **Expérience A (acquisition)** : **la simplification des gabarits par variation contrôlée (Vs) améliore l'acquisition d'une compétence d'allumage utile** : +0,150 [+0,017 ; +0,283] (utile = succès ≥ 0,8 avec son propre domaine ET domaine exact), sans dégrader la saisie ; la combinaison Vall donne +0,167 [+0,033 ; +0,300]. Fiabilité progressive (+0,067 [−0,017 ; +0,167]), consolidation uniforme (0,000) et par progrès (−0,033), et source par historique seule (−0,133 [−0,283 ; +0,017]) n'atteignent pas le critère.
- **Expérience B (réutilisation, C1 comme référence) : critères B-P1 à B-P3 non atteints ; le développement cumulatif n'est pas démontré.** Mais le bénéfice de **coût** est net et reproductible : coût médian 566 contre 2 284 interactions (B1), RMST 0,63×, 70 % des graines maîtrisent le but dès 1 000 interactions contre 0 % pour B1 et 1 % pour Rand.
- **Cascade (expérience C)** : non lancée (condition B-P1…B-P5 non remplie).

| Critère | Résultat | Seuil | Verdict |
|---|---|---|---|
| A : Vs − V0 (utile) | +0,150 [0,017 ; 0,283] | ≥ +0,15, IC > 0 | atteint |
| A : Vcu/Vcp − V0 | 0,000 / −0,033 | ≥ +0,15 | non atteint |
| A : Vall − Vh | +0,300 [0,150 ; 0,450] | — | — |
| B validité (P) | 90/90 | ≥ 0,90 | OK |
| B-P1 C1 − B1 (fraction) ; RMST | +0,078 [−0,056 ; +0,211] ; 0,63 | ≥ +0,10 (IC>0) ; ≤ 0,7 | non atteint (fraction) |
| B-P2 C1 − Rand ; RMST | +0,044 [−0,089 ; +0,178] ; 0,65 | ≥ +0,10 ; ≤ 0,8 | non atteint |
| B-P3 conditionnel (n = 58) | +0,155 [−0,017 ; +0,328] ; RMST 0,46 | ≥ +0,20 (IC>0) | non atteint |
| B-P4 non-infériorité | borne basse −0,056 | ≥ −0,12 | atteint |
| B-P5 conservation de W1 | 1,02 | ≥ 0,8 | atteint |
| A1 − B1 | −0,122 [−0,244 ; +0,011] ; RMST 1,07 | — | A1 n'est pas équivalent à B1 (tendance négative) |
| C1 − A1 | +0,200 [0,078 ; 0,322] ; RMST 0,59 | — | la sélection contextuelle est le facteur qui supprime le handicap |

## Réponses
1. **Pourquoi certaines compétences ne sont-elles jamais acquises ?** L'effet est toujours rencontré (48/48 en diagnostic) ; l'échec vient de **gabarits candidats incohérents** (130 vérifications sur 211 ont 0/5 réussite en expérience A) : chemins du graphe bruité ou historiques contenant des actions incidentelles et des arguments accidentels (H-C), plus des compétences promues mais impropres (domaine inexact, 15 % en V0).
2. **La consolidation améliore-t-elle la disponibilité ?** Non dans cette implémentation (uniforme 0,000 ; par progrès −0,033).
3. **Les compétences mûrissent-elles ?** Les dimensions de maturité sont enregistrées séparément (n, k, longueur, emplacements, domaine, temps) ; aucune maturation progressive mesurable ne s'est traduite en meilleure utilité.
4. **La réduction des arguments améliore-t-elle la généralisation ?** **Oui, modérément** (Vs : utile +0,15, domaine exact 0,78 contre 0,85 en V0 mais acquisition de 0,82 contre 0,65) : la simplification augmente le taux d'acquisition ; le gain en utilité est de 15 points.
5. **L'estimation de fiabilité améliore-t-elle l'adaptation ?** Pas démontré (Vr +0,067, IC∋0) ; non testée en W2 (D1 de DEV-01′ n'est pas conservé).
6. **Les compétences acquises réduisent-elles le coût des acquisitions suivantes ?** Oui : RMST 0,63× (B1), médiane 566 contre 2 284 ; à maîtrise comparable (46 graines où les deux maîtrisent) : 560 contre 1 554 interactions ; coût total (acquisition en W1 + W2) médian 1 784 contre 4 036 (graines avec compétence) : rapport des moyennes 0,83.
7. **Supérieur à des macros aléatoires ?** En coût oui (RMST 0,65×), en fraction de graines maîtrisant non démontré (+0,044 [−0,089 ; +0,178]).
8. **Coût total réduit ?** Oui pour les graines où la compétence est acquise (rapport 0,83), sans threshold préenregistré.
9. **Premières cascades ?** Non démontrées ; « ouvrir le portail » ≈ 0,18 pour tous les agents autonomes (P : 0,77) ; les types d'effets contrôlables détectés en W2 sont identiques (6,6–6,8).
10. **Mécanismes à conserver / remettre en question.** Conserver : sélection contextuelle C1 (coût), correctif d'extension de domaine, **simplification des gabarits par variation contrôlée (Vs)**, vérification en situations indépendantes. Remettre en question : consolidation par essais répétés (sans effet sur l'acquisition), source par historique seule (dégrade), compétence unique par effet, A1 (bibliothèque sans sélection contextuelle : tendance négative persistante).

## Hypothèses H-A…H-F (§2)
H-A (acquisition insuffisante) : confirmée comme fait (65 %), et partiellement résolue par Vs (82 %). H-B (maturité insuffisante) : non soutenue (la consolidation n'aide pas). H-C (arguments accidentels) : **soutenue** (Vs). H-D (réfutation prématurée) : non évaluée dans cette étape (D1 abandonné) ; la fiabilité progressive n'apporte pas de gain détectable. H-E (une compétence par effet) : non testée (aucune nécessité établie). H-F (les compétences facilitent les acquisitions ultérieures indépendamment de l'exploration) : **soutenue pour le coût** (C1 contre B1 et Rand), **non démontrée pour le taux de maîtrise**.

## Limites
Monde jouet ; le bénéfice de C1 repose sur une propriété appris (saisissabilité) fournie par les contextes P4 ; l'expérience B a été exécutée avec les développements V0 et Vcp, pas avec Vs (mécanisme efficace de l'expérience A) : l'effet de la simplification sur la réutilisation n'est donc pas mesuré ; une expérience B′ préenregistrée sur de nouvelles graines avec le développement Vs serait la suite justifiée. Les ablations de prédispositions (`PREDISPOSITIONS_V19.md`) ne sont pas exécutées. Les graines 301–360 et 401–490 deviennent diagnostiques.
