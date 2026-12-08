# Addendum — figement de v12 avant la validation COG (2 décembre 2026)
Ne modifie ni hypothèses ni seuils de `docs/ARC3_V12_PREREGISTRATION_2026-12-02.md`.
| Fichier | sha256 |
|---|---|
| `ConceptMemory.java` | `cd2284728a1794a9cb0a9bb3454ed08b92964d868a8d8110bd0ac107db53c788` |
| `ArcAgent.java` | `efbe1c1cd74af0cfa6dc7113a37b845be5d3591069d56078205a5cc24d26e8d4` |
| `ObjectModel.java` | `9fbe98efc3b229fa8075872c8acf73b378dacc71b021b0cfd364e94e3cf906bf` |
| `scripts/cog_gen.py` | `80e5482f9c28c5c406167f6577e98c06bdcb2b7d78baebff7c9759880282ee8f` |
Classes `classes/`, sources `frozen-src/`. Tests unitaires : 19 passent (`ConceptMemoryTest` : induction, abstraction, absence de transfert sans variables, révision).
## Développement (split dev cogc-NN-0..5 ; aucune partie de validation jouée)
Première évaluation (A–D, 96 parties par condition) : benchmark saturé (5,27 niveaux/partie pour toutes les conditions), prédictions de B 99,8 %
(608/609), C 94 %, D 87 % ; seul effet : D −17 actions/partie (IC95 [−39 ; −1]) ; schémas à couleur variable des deux côtés dans 9 parties sur 52.
**Correction faite avant la validation** : l'anti-unification tout-ou-rien est remplacée par la recherche des généralisations cohérentes maximales
(chaque sous-ensemble d'attributs divergents), avec élagage MDL des schémas subsumés ; sur 32 parties de développement : schémas à couleur variable
dans 11 parties sur 14 ; justesse 447/521 (86 %).
## Précisions de mesure fixées avant la validation
- Référence de précision de A pour H2 : 0,5 (A ne prédit pas la réactivité) ; le seuil contraignant reste 0,80.
- H6 non mesurée par ce harnais (déclaré). H4 mesurée par chaînes d'environnements avec fichier de concepts, après la validation principale.
- H8 : non-régression sur les jeux ARC générés et réels de développement, mode `v12-d`.
## Ordre
`val/jobs.txt` : 960 parties A–D (5 graines) + 288 ablations (3 graines ; écart déclaré par rapport à « 5 graines » pour limiter le temps), 7 en parallèle.
