# Rapport V20 — ICL-01a (apprentissage en contexte, niveau macro, REACH fourni)

Préenregistrement `PREREGISTRATION_V20_ICL01A.md` (hachages `freeze-icl01a.txt`) ; 4 conditions × 5 initialisations (graines 1–5) = 20 modèles ; 200 instances d'évaluation inédites (120 F1–F3, 40 F4 tenu à part, 40 F12 composition), identiques pour tous les modèles ; évaluation en boucle fermée **à poids figés** (vérifiée : poids identiques avant/après pour les 20 modèles) ; sorties `icl01a-analysis.txt`, `icl01a-results/`, références `reference-icl01a.txt`. Étape 0 : `SequenceTransformer` validé (8/8). **ICL-01a n'évalue ni l'acquisition autonome de primitives ni l'apprentissage conjoint** (REACH est fourni et n'est pas attribué au modèle ; ICL-01b/ICL-02 non lancés).

## Verdict
- **L'apprentissage en contexte est démontré pour le modèle C (démonstrations expertes en contexte)** : critères (i)–(iv) satisfaits. **Il n'est pas démontré pour D ni pour DAD** (modèles conditionnés par des historiques de tentatives avec échecs).
- Nuance déterminante : le comportement de C est compatible avec une **imitation conditionnée par la séquence démontrée** plus qu'avec une inférence du mécanisme à partir des conséquences (voir « Ce que C exploite »). Le test ne sépare pas ces deux explications.
- **Apprentissage à partir des échecs** (métrique spécifique) : démontré faiblement et seulement pour DAD ; absent pour C et D. **Composition (F12)** : nulle pour tous les modèles. E (récupération) : non introduite (préenregistrement séparé requis).

## Résultats (succès à poids figés ; moyenne [IC95 % graines × instances] ; F1–F3 sauf mention)
| Condition | B | C | D | DAD |
|---|---|---|---|---|
| absent (k = 0) | 0,165 [0,112 ; 0,220] | 0,105 | 0,123 | 0,413 |
| contexte pertinent (k = 3) | — | **0,760 [0,640 ; 0,870]** | 0,362 | 0,350 |
| contexte non pertinent | — | 0,155 | 0,138 | 0,191 |
| politique aléatoire (même instance) | — | 0,227 | 0,246 | 0,283 |
| alt_env_alt / alt_env_true | — | **0,763 / 0,145** | 0,357 / 0,145 | 0,394 / 0,146 |
| F4 (mécanisme tenu à part) : pertinent / absent | — | **0,816 / 0,179** | 0,474 / 0,065 | 0,505 / 0,020 |
| F12 (composition inédite) | 0 | 0 | 0 | ≈ 0 |
Références (`reference-icl01a.txt`) : expert 1,000 ; politique aléatoire 0,326 (F1–F3), 0,155 (F4), 0,004 (F12) ; apprenant scripté, succès par tentative 1..6 : 0,43 → 0,62 (F1–F3), 0,00 → 0,85 (F4), ≈ 0,08 (F12). Borne sans information d'instance : 0,395 ; B = 0,165 (validité atteinte).

| Critère (préenregistré) | C | D | DAD |
|---|---|---|---|
| (i) rel − absent ≥ +0,30 | **+0,654 [0,535 ; 0,777] OK** | +0,239 NON | −0,063 NON |
| (ii) rel − irrelevant ≥ +0,30 | **+0,604 OK** | +0,223 NON | +0,159 NON |
| (iii) alt_env_alt − alt_env_true ≥ +0,30 | **+0,619 [0,470 ; 0,747] OK** | +0,212 NON | +0,246 NON |
| (iv) k1 − k0 ≥ +0,30 et k4 − k1 ≥ −0,15 | **+0,829 ; −0,132 OK** | +0,224 NON | −0,095 NON |
| (v) poids identiques | oui | oui | oui |
| (vi) F4 : rel − absent ≥ +0,15 | **+0,635 [0,465 ; 0,795] OK** | +0,410 OK | +0,487 OK |
| Adaptation après échec (tentative 4 non masquée − masquée ≥ +0,15) | −0,000 NON | −0,022 NON | **+0,159 [0,111 ; 0,209] OK** |

## Ce que C exploite (lecture, non surinterprétée)
Le contexte compte : sans contexte (0,105), avec contexte d'une autre instance (0,155) ou d'une politique aléatoire (0,227), C échoue ; avec le contexte de l'instance (0,760) il réussit ; avec le contexte d'un **mécanisme alternatif plausible** il réussit dans l'environnement alternatif (0,763) et échoue dans le vrai (0,145) : le comportement **change de manière appropriée** quand les expériences changent. Il généralise à un **mécanisme jamais vu en entraînement (F4 : 0,816)**. **Mais** : (a) des démonstrations dont les événements d'allumage sont remplacés par des dépôts (**incompatibles**) donnent la même réussite (0,753 ; −0,007) ; (b) l'ordre des épisodes est sans effet (−0,005) ; (c) masquer les conséquences dégrade (−0,417), ce qui peut refléter autant un décalage de format (tous les événements remplacés, y compris dans l'épisode requête) que l'usage des conséquences. Donc C lit surtout **quelles formes ont été touchées dans quel ordre par l'expert**, et les rejoue sur la nouvelle disposition : c'est l'**apprentissage en contexte par démonstration** (comme ICRT), pas une inférence démontrée du mécanisme à partir de ses conséquences. Un mécanisme aussi simple que « copier la séquence démontrée » n'est pas exclu ; l'information privilégiée est celle des démonstrations expertes (rôles et famille connus de l'expert).
**k** : une seule démonstration suffit (k1 = 0,933), davantage ne s'améliore pas (k4 = 0,802 ; k1 → k4 = −0,132 [−0,245 ; −0,013]) ; critère (iv) satisfait de justesse sur la dégradation maximale tolérée.

## Historiques d'apprentissage (D, DAD)
Après 40 000 séquences (perte encore décroissante) D (+0,239 en succès avec contexte) et DAD (−0,063 : le contexte nuit, car l'apprenant imité explore dans ses tentatives suivantes) n'exploitent pas ces historiques de façon concluante. DAD est le seul à utiliser les conséquences après échec (non masqué − masqué = +0,159) et à réduire la répétition de la même première action (0,05 à la 2ᵉ tentative contre 0,14 masqué) ; son succès absolu reste faible (0,26 → 0,29) et inférieur à l'apprenant scripté qu'il distille (0,43 → 0,62). D et C répètent la même action après un échec dans 50–79 % des cas : pas d'apprentissage à partir des échecs.

## Coûts (sans conclusion de rentabilité)
Entraînement moyen par modèle : B 469 s, C 1 615 s, D 2 101 s, DAD 2 318 s (8 processus parallèles) ; pas d'environnement simulés pour générer les données : B 93 k, C 280 k, D 428 k, DAD 508 k ; évaluation ≈ 10 minutes/modèle. Le préentraînement (40 000 séquences) n'est pas amorti par un transfert : aucune réduction du coût global n'est revendiquée.

## Limites
Niveau macro avec REACH fourni ; démonstrations expertes (privilège total) pour C ; D/DAD : apprenant scripté (privilège sur la forme de l'espace de recherche) ; test qui ne sépare pas copie de séquence et inférence de mécanisme ; composition nulle ; un seul monde et quatre familles ; 5 initialisations (effets ≥ 0,15–0,30 interprétables) ; entraînement fixe à 40 000 séquences (D/DAD probablement non convergés) ; Un décalage de format dans « masked » ; B inférieur à la borne sans contexte (0,165 contre 0,395 : l'exploration par touchers multiples n'est pas apprise). Graines 1–5 et instances d'évaluation deviennent diagnostiques pour toute suite.

## Suites justifiées (non lancées, préenregistrements séparés)
(1) **ICL-01a′ test anti-copie** : contextes dont la séquence démontrée ne peut pas être copiée telle quelle (rôles interchangeables : une autre forme porteuse/cible dans la disposition requête ; consignes de complétion) pour séparer inférence de rôles et imitation ; (2) **E** (récupération d'expériences d'autres instances) sur le modèle C ; (3) entraînement D/DAD plus long (budget préenregistré) ; (4) ICL-01b au niveau primitif (REACH non fourni) : préparé dans `PREPARATION_V20_ICL01B_ICL02.md`, non lancé ; ICL-02 (conjoint) préparé, non lancé.
