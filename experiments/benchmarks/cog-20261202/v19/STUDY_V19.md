# V19 — Étude préalable : architectures développementales (3 décembre 2026)

**Statut des sources.** Vérifiées au niveau des résumés/notices en ligne (liens en fin de document) ; les textes intégraux n'ont pas tous été relus (Piaget 1936/1952 : seulement via les archives et synthèses secondaires, non vérifié page à page ; Spelke & Kinzler 2007, Oudeyer et al. 2007 : résumés). Toute affirmation ci-dessous est étiquetée : **[E]** résultat expérimental établi, **[T]** théorie psychologique, **[C]** mécanisme computationnel existant, **[H]** hypothèse propre à ce projet.

## 1. Piaget — schèmes, assimilation/accommodation, réactions circulaires
[T] L'intelligence sensorimotrice se construit par coordination de schèmes d'action ; assimilation = application d'un schème à de nouveaux objets, accommodation = modification du schème par l'écart au résultat ; les réactions circulaires (primaires : centrées sur le corps ; secondaires : effets sur les objets ; tertiaires : variation expérimentale des actions) répètent un effet découvert par hasard jusqu'à sa maîtrise ; les schèmes se coordonnent en schèmes plus complexes. [E partiel] La séquence observée n'est pas aussi rigide que les stades l'affirment ; les compétences précoces (permanence de l'objet) apparaissent plus tôt que ne le dit Piaget (critique standard, non revérifiée ici). **Retenu (fonctionnellement, sans prétendre à l'équivalence)** : boucle « effet accidentel → répétition → vérification → maîtrise → coordination ».

## 2. Smith & Gasser (2005) — six leçons
[T/E] Intelligence incarnée : cognition multimodale, développement incrémental, intelligence distribuée dans le monde physique, partenaires sociaux plus mûrs, langage symbolique tardif. **Retenu** : développement incrémental et dépendance à l'expérience sensorimotrice ; **non retenu pour DEV-01** : multimodalité, partenaires sociaux, langage.

## 3. Adolph & Hoch (2019) — développement moteur
[E/T] Les opportunités d'action dépendent du corps (« embodied »), de l'environnement (« embedded »), de la culture (« enculturated ») ; l'acquisition de nouvelles habiletés motrices **ouvre de nouvelles occasions d'apprentissage et déclenche des cascades développementales** (« enabling »). **Retenu** : une compétence acquise élargit l'espace d'exploration atteignable — c'est exactement l'hypothèse H-arch à tester (H).

## 4. Baranes & Oudeyer (2013, Robotics & Autonomous Systems 61:49–73) — SAGG-RIAC
[C/E en robotique] Exploration par buts dans l'espace des tâches (plutôt que des actionneurs), choix des buts par **progrès de compétence** (RIAC) ; plus rapide que l'exploration aléatoire dans l'espace moteur et que le choix aléatoire de buts dans leurs expériences (versions IROS 2010 et RAS). **Retenu** : sélection de buts par progrès d'apprentissage comme *condition D* ; **limite** : leurs résultats portent sur l'apprentissage de modèles inverses de bras redondants, pas sur des hiérarchies de compétences combinatoires.

## 5. Sutton, Precup & Singh (1999) — options
[C] Une option = (ensemble d'initiation, politique intra-option, condition de terminaison) ; un ensemble d'options sur un MDP forme un SMDP ; les options peuvent être fournies ou apprises, et peuvent invoquer d'autres options. **Retenu** : représentation d'une compétence (§8 de la directive) = option avec initiation, politique, terminaison, plus statistiques de maîtrise.

## 6. Motivation intrinsèque, compétences hiérarchiques
- Barto, Singh & Chentanez (2004) [C] : apprentissage intrinsèquement motivé de collections hiérarchiques de compétences ; les compétences acquises deviennent des actions des suivantes (options appelant des options) — proche de H-arch ; résultats sur des mondes en grille de petite taille.
- Oudeyer, Kaplan & Hafner (2007) [C] : IAC, curiosité par progrès d'apprentissage, évite à la fois le trop prévisible et le trop imprévisible ; organisation en étapes observée dans leurs simulations robotiques.
- Spelke & Kinzler (2007) [T/E] : connaissances « centrales » (objets, agents, nombre, géométrie) présentes dès les premiers mois ; **l'enfant ne commence pas sans connaissances** : le développement s'appuie sur des systèmes initiaux.
- Autres mécanismes connus [C], non reconsultés ici : DIAYN (découverte de compétences par information mutuelle), skill chaining (Konidaris & Barto 2009), Go-Explore (exploration par archive d'états), curiosité par erreur de prédiction (Pathak 2017).

## 7. Prédispositions minimales nécessaires à un développement autonome (synthèse [H])
Un développement autonome exige au minimum : (P1) un répertoire d'actions élémentaires ; (P2) une perception qui individualise des entités et des changements ; (P3) une détection de l'événement/de l'effet (écart observation-prédiction) ; (P4) une mémoire des expériences ; (P5) un biais de répétition des effets (réaction circulaire) ; (P6) une représentation **relative à soi** (positions relatives main-entité) — analogue fonctionnel de la proprioception/portée ; (P7) un critère de maîtrise observable ; (P8) un mécanisme d'abstraction d'une séquence réussie en action réutilisable (options). Ces prédispositions sont fournies par le développeur (documentées dans `ARCHITECTURE_V19.md`) ; aucune n'encode de règle d'un mécanisme du monde.

## 8. Ce que cette littérature n'établit pas
Elle n'établit ni que la maîtrise pratique *précède causalement* l'abstraction conceptuelle (corrélations développementales, pas démonstration d'ordre causal sur des mécanismes arbitraires), ni qu'un schéma computationnel particulier est ce que fait l'enfant. H-arch (maîtrise pratique → primitive d'action → composition → nouveaux espaces → cumul) est donc une **hypothèse d'ingénierie** à tester dans nos mondes.

## Sources consultées
- Baranes & Oudeyer : https://arxiv.org/abs/1301.4862 ; https://hal-ensta-paris.archives-ouvertes.fr/hal-00788440
- Smith & Gasser : https://legacy.cs.indiana.edu/ftp/gasser/alife.pdf
- Adolph & Hoch : https://pubmed.ncbi.nlm.nih.gov/30256718/ ; https://pmc.ncbi.nlm.nih.gov/articles/PMC6320716
- Sutton, Precup & Singh : https://people.cs.umass.edu/~barto/courses/cs687/Sutton-Precup-Singh-AIJ99.pdf
- Barto, Singh & Chentanez : https://people.cs.umass.edu/~barto/courses/cs687/barto_sc_ICDL04.pdf
- Oudeyer, Kaplan & Hafner : https://adapt.informatik.hu-berlin.de/pub/papers/ims.pdf
- Spelke & Kinzler : https://pmc.ncbi.nlm.nih.gov/articles/PMC2746564
- Piaget (origines) : https://www.unige.ch/piaget/piaget1936NIE_07 (français, non relu en entier)
