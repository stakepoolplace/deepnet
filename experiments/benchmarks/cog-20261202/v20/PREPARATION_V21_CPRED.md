# PRÉPARATION V21 — CPRED : un instrument où la prédiction conceptuelle a une utilité fonctionnelle identifiable (2026-12-07, nuit)
**Préparation seulement** : ni code d'entraînement lancé, ni gel (directive « Fermeture fonctionnelle… », §5). Aucune grande campagne sur ce mécanisme.

## 0. Ce qui est conservé
- Pilote 1 : la prédiction conceptuelle (InfoNCE sur l'unité suivante, cible EMA) **n'apporte rien** sur COMP (K2 : −0,019 VAL, −0,035 TEST_STRUCT) et **double le coût d'un pas** (1 297 s contre 625 s).
- Elle reste un mécanisme **optionnel** (`wConcept`), désactivé par défaut dans les campagnes FLATCTL, CLOSURE et JOINT.
- On ne relance pas la même expérience en espérant un autre résultat. Raison : sur COMP, l'unité suivante est tirée uniformément et indépendamment des précédentes. Sa prédiction n'a donc **aucune utilité** pour la réponse : ni la tâche ni l'objectif ne la rendent informative.

## 1. Principe de l'instrument
Monde de suites conceptuelles où l'unité suivante est **prévisible par une règle cachée tirée par épisode**. La réponse exige cette anticipation. La règle est indiquée par les unités précédentes, jamais par un jeton.

| Tâche | Contenu | Réponse | Ce que la prédiction apporte |
|---|---|---|---|
| CP-NEXT (anticipation) | suite de mots dont les fonctions suivent une règle d'épisode (alternance, cycle de longueur 2–3, ou « chaque fonction = composée des deux précédentes ») ; la requête arrive avant le dernier mot | état x après application du mot **non montré** | prédire la fonction de l'unité absente |
| CP-COMPL (complétion) | même suite avec une unité masquée au milieu (jeton TROU) | fonction composée totale | inférer l'unité masquée depuis la règle |
| CP-CONS (conséquences) | même suite | état intermédiaire après l'unité suivante | prédire la conséquence de l'unité future, pas sa forme |
| CP-MULTI (plusieurs échelles) | phrases de 2 mots, règle au niveau des phrases ; le mot suivant n'est prévisible qu'à l'intérieur d'une phrase connue | phrase suivante et mot suivant | prédiction au niveau 2 contre au niveau 1 |

Les synonymes (2 réalisations par fonction) et les réalisations nouvelles sont tirés comme dans HcmtWorld : la prédiction doit porter sur la **fonction**, pas sur la forme.

## 2. Distinctions obligatoires
- **Prédiction libre** : le vecteur prédit est décodé parmi **toutes** les unités du lexique (16 mots), ou par une sonde des 12 fonctions. **Sélection** : choix parmi les unités observées dans l'épisode, comme le top-1 actuel. Les deux sont rapportées séparément ; seule la première montre une anticipation au-delà de la copie.
- **Faux négatifs contrastifs** (audit Codex R6) :
  - objectif multi-positifs : toutes les occurrences de même forme comptent comme positives (variante « forme ») ;
  - variante « fonction » : les synonymes aussi, ce qui est **privilégié** et déclaré ;
  - on rapporte le plafond d'identifiabilité d'indice, c'est-à-dire la part des cibles dont la forme apparaît ailleurs parmi les candidats.
- **Prédiction de forme / de fonction / d'indice** : trois exactitudes distinctes.

## 3. Références et contrôles (mêmes informations, mêmes objectifs auxiliaires)
- Plat + TREE + prédiction de l'unité suivante, InfoNCE sur les moyennes de segment projetées. C'est l'analogue de T0P avec les unités de T0M (FLATCTL B).
- Hiérarchie sans prédiction conceptuelle (`nocpt`) et hiérarchie avec ; option multi-positifs.
- Références symboliques :
  - solveur de règle (plafond) ;
  - n-gramme de fonctions sur le même historique (même fenêtre que C) ;
  - n-gramme de formes ;
  - « copie de l'unité k positions avant ».
- Contrôle de **nécessité** : variante où la règle est rompue (unité suivante uniforme). La prédiction ne doit plus aider. Un gain qui persiste signalerait un raccourci.
- **Identifiabilité** : par énumération symbolique, la règle est identifiable dans ≥ 95 % des épisodes avec le préfixe montré. Les épisodes non identifiables sont exclus des mesures et comptés.

## 4. Critères envisagés (à geler dans un préenregistrement futur)
- **Utilité** : hiérarchie + prédiction − hiérarchie sans prédiction ≥ +0,10 sur CP-NEXT **et** CP-COMPL (mondes de test). Le contraste ne compte que si le contrôle de nécessité ne montre aucun gain (|Δ| ≤ 0,03).
- **Spécificité hiérarchique** : avantage sur le plat + prédiction appariée ≥ +0,10.
- **Prédiction libre** ≥ sélection − 0,05 : la prédiction ne se réduit pas à pointer une unité observée.
- **Échelles** : CP-MULTI, prédiction au niveau 2 > niveau 1 seul, si et seulement si `lv2p` est utilisé (frontières de phrases fournies, privilégiées).

## 5. Coût
- Chaque bras avec prédiction double environ le coût d'un pas (pilote 1).
- Pilote envisagé : 4 bras × 3 mondes × 1 graine × 4 000 maj., soit environ 12 exécutions et 3–4 h sur 5 processus.

## 6. Travail restant avant tout gel
- Générateur `CpWorld` et tests d'identifiabilité.
- Objectif multi-positifs (`infoNce` avec masque de positifs).
- Décodage libre par le lexique et par la sonde de fonction.
- Références symboliques.

Rien de cela n'est implémenté aujourd'hui. L'ordre de priorité de l'utilisateur place cet instrument en 5e position.
