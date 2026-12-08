# V21 — JOINT étape 0 : défaut d'appariement T0 / H5+local, et ordre de la suite (2026-12-08, 0 h)
Note documentaire, conforme à la directive « Préservation des expériences… ».
- Aucune expérience en cours n'est modifiée : JOINT étape 0, CLOSURE/STAB et MLC-S2 A4 se poursuivent selon leurs gels.
- Aucun verdict avant l'application des règles préenregistrées.

## 1. Défaut d'appariement (documenté, protocole inchangé)
Le préenregistrement de l'étape 0 décrit T0 comme « capacité appariée à H3+local, témoin du protocole ». Mais l'architecture principale de JOINT est **H5+local**, qui ajoute à H3+local le descendant, la lecture associative REL et la prédiction conceptuelle.

Mesures `COUT` des journaux de l'étape 0, monde 0, exécutions parallèles :

| | Paramètres alloués | Paramètres actifs | Nœuds par épisode | ms avant + arrière (indicatif, charge parallèle) |
|---|---|---|---|---|
| H5+local | 226 190 | 225 008 | 1 287 | 35–44 |
| T0 | 187 790 | 187 208 | 366 | 23–25 |

Conséquences :
- T0 est conservé tel quel comme **référence historique**, celle du pilote 1, de FLATCTL et de l'étape 0.
- Toute comparaison H5+local − T0 de l'étape 0 sera accompagnée de la mention « non apparié en paramètres actifs (+20 %) ni en calcul ». Elle ne pourra pas être lue comme un effet de l'architecture à ressources égales.
- Le nombre de nœuds du ruban n'est **pas** une mesure suffisante du coût réel : la taille des nœuds varie, et les noyaux matriciels n'ont pas le même coût.

## 2. Contrôle plat supplémentaire (à préparer plus tard ; non implémenté, non lancé)
Objectif : un plat + TREE apparié à H5+local **en paramètres actifs et en coût de calcul mesuré**.
- Paramètres actifs : comptés par la ligne `COUT` (gradient non nul sur 16 épisodes, jumeau), à ±5 %.
- Coût mesuré : temps avant + arrière, **en exécution séquentielle seule** sur la même machine, médiane sur ≥ 200 épisodes après préchauffage, à ±10 %. Rapporter aussi le temps d'inférence.
- Leviers envisagés, sans modifier T0 : largeur dff, nombre de blocs, éventuellement des passes répétées à poids partagés pour apparier le calcul sans ajouter de paramètres.
- Préenregistrement propre requis avant usage dans J0–J5.

## 3. Apprenabilité avant le conjoint (règle de l'étape 0, rappelée)
- J0–J5 ne seront lancés qu'après le rapport de l'étape 0 et l'application de ses règles : maîtrise M_k, exclusion des types non maîtrisés, B_tot.
- Les gradients par objectif × type × groupe de paramètres, et la compatibilité des représentations, seront mesurés avec les outils indépendants de Codex :
  - `GradientDiagnostics.capture/select/pair` ;
  - `RepresentationDiagnostics`, `HcmtIndependentDiagnostics`.
- Ils seront appliqués aux **copies** des points de contrôle `hcmt/joint0/*.bin`, avec une référence de bruit (deux lots indépendants du même type).

## 4. CLOSURE-GEN (conditionnel ; rien n'est préparé avant les résultats définitifs de CLOSURE/STAB)
**Conditions de préparation**, toutes requises :
- CLOSURE/STAB terminé ;
- `analyse.py` appliqué ;
- critère de fermeture satisfait par au moins un bras.

**Distinctions à conserver** :
1. fermeture interne de TREE, que l'entraînement normal induit : TREE consomme ses sorties aux nœuds internes ;
2. réutilisation hors contexte (composé d'un autre épisode) ;
3. réutilisation en position de feuille ;
4. fermeture fonctionnelle vis-à-vis d'**autres** mécanismes.

**Consommateurs à tester**, avec **un consommateur commun** pour unités élémentaires et composées :
- TREE ;
- récupération associative REL ;
- attention conceptuelle ;
- prédicteur conceptuel ;
- niveau supérieur.

**Exigences prévues** :
- transplantations causales à conséquences connues et discriminantes ; modèle constant en échec ;
- chemins TREE **isolés** : la réponse des tâches « autres consommateurs » ne doit pas pouvoir être produite par TREE seul. Cela se vérifie par l'intervention « sans TREE » et par un instrument où TREE n'est pas sur le chemin de la réponse ;
- décodabilité linéaire ≠ utilisation fonctionnelle. L'échec d'une sonde linéaire n'est **pas** une preuve d'absence d'information : CLOSURE montre déjà une sonde de pente à 0,47–0,62 pour SE/SES, alors que la fonction est conservée.

## 5. Ordre
1. Terminer JOINT étape 0, CLOSURE/STAB (local + PC de Gabin) et MLC-S2 A4 sans modification.
2. Appliquer les analyses préenregistrées :
   - `hcmt/closure/analyse.py` ;
   - `mlcs2/pilotA4/analyse.py`, qui distingue les phases avant, pendant et après le retrait de l'aide, et donne la pente après retrait ;
   - l'analyse de l'étape 0.
3. Écrire les rapports.
4. **Aucune nouvelle campagne lourde avant l'analyse complète.**
   - P6-ASSOC, préenregistré, attend cette analyse.
   - Les contrôles plats appariés, l'audit des gradients et CLOSURE-GEN sont préparés ensuite.
5. Codex garde l'instrumentation, la validation numérique et l'optimisation du moteur, isolées des campagnes gelées. Les versions originales sont conservées : classes figées `/tmp/icl-rel76/77/78/81`, sauvegardes des sources.
