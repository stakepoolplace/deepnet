# STUDY V21 — composition structurée, méta-apprentissage, développement (14 sources)

Niveau de lecture déclaré pour chaque source (aucune affirmation chiffrée n'est donnée si elle n'a pas été lue). Distinction : **démontré** (expérience rapportée), **proposé** (théorie/idée sans système), **adaptation** (notre transposition, non validée).

## A. Mécanismes architecturaux et de composition
| Source | Lu | Démontré | Proposé / limites | Notre adaptation |
|---|---|---|---|---|
| Smolensky 1990, produit tensoriel | **non lu** (accès refusé) ; mathématiques connues de la littérature (liaison = Σ f⊗r ; déliaison exacte si rôles orthonormaux ; dimension multipliée à chaque niveau) | — | — | `Tpr` : propriétés **vérifiées numériquement** par `Bind01Test` (21 contrôles) : exactitude orthonormale (1e-12), interférence ≈ √((n−1)/d) sinon, rôles duaux exacts, croissance 16·8^k |
| Andreas et al. 2016, Neural Module Networks | texte HTML sections 1–6 (+ résumé de 7–8) | formes synthétiques « shapes » : NMN 90,6 % vs 65,3 % (VIS+LSTM) ; VQA test-dev 54,8 vs 53,7 (chiffres VQA à revérifier : colonnes confuses) | agencement fixé par un analyseur externe ; non appris | assemblage par épisode de modules partagés : **non implémenté** ; sert de repère pour L5 |
| Battaglia et al. 2018, Graph Networks | texte jusqu'à §3 (+ résumé) | **aucune** nouvelle expérience (article de position/revue) | message passing n'identifie pas tous les graphes ; récursivité difficile | l'attention complète = couche de graphe complet ; cadre de lecture, pas un mécanisme testé |
| Ellis et al., DreamCoder | résumé + HTML v1 (en partie) ; version 2023 non retrouvée | éveil/sommeil, bibliothèque apprise : 218 tâches de listes ; édition de texte 3,7 % → 79,6 % des problèmes SyGuS 2017 après apprentissage ; autres domaines (LOGO, tours, physique) résumés non vérifiés | domaines à forme symbolique nette ; bruit non traité | `Acq01` (symbolique) reprend l'idée de bibliothèque cumulative, **sans** reproduire l'algorithme (pas de modèle de reconnaissance appris) |
| Hinton, GLOM | résumé + §1–3 | **aucune expérience** (« ne décrit pas un système fonctionnel ») | îlots d'accord, risque d'effondrement non testé | `HLevel` s'en inspire par la généricité entre niveaux, **pas** par l'accord latéral |
| Fisher & Rao, Recursive Neural Programs (arXiv 2206.08462 ; PMC10637337) | résumés/résultats de recherche seulement | MNIST/images : apprentissage de hiérarchies parties-tout avec VAE structurés, 2 niveaux | généralisation à plus de niveaux annoncée, non montrée ici | confirme le choix « 2 niveaux d'abord » ; profondeur fixe |
| Lake & Baroni 2023, MLC (Nature 623:115–121) | **non lu** (accès refusé) ; résumés secondaires | (via sources secondaires) transformeur encodeur-décodeur entraîné sur ≈ 100 000 épisodes générés dynamiquement, évaluation SCAN/COGS + tâche d'instructions humains/machines ; critiques ultérieures : généralisation limitée aux permutations de règles connues | l'ablation « tâche de copie auxiliaire » citée vient d'un travail ultérieur, pas de MLC | `MlcWorld`/`Mlc01` : adaptation (règles variables, familles réservées, identifiabilité, anti-copie) |
| Sutton, Precup & Singh 1999, options | **non lu** (accès refusé) | — | cadre formel des options/SMDP | alimente la notion d'unité d'action temporellement étendue (ACQ-01) ; **non vérifié sur le texte** |

## B. Développement (transposition informatique prudente)
| Source | Lu | Établi (selon ce qui a été lu) | À ne pas affirmer |
|---|---|---|---|
| Sommerville & Woodward 2005 (Cognition) | résumé | tâche de tirer un tissu pour atteindre un jouet : à 12 mois, l'objectif est reconnu ; à 10 mois, lié à la capacité de résoudre soi-même la séquence | pas de stades rigides ; lien perception-action = corrélation |
| Pomiechowska, Bródy, Téglás & Kovács 2024 (PNAS 121(29)) | résumé et communiqués | nourrissons de 12 mois (N = 60) combinent concepts de quantité et de genre appris par des mots nouveaux (temps de regard) | mesure par temps de regard ; pas une preuve de combinatoire générale |
| Dautriche & Chemla 2025 (Commun. Psychol.) | résumé | trois études : application de fonction chez des nourrissons (10–14 mois), avant le langage compositionnel | détails/effets non vérifiés |
| Piantadosi, Palmeri & Aslin 2018 (Infancy 23(3)) | résumé | à 9 mois, pas de composition prédictive d'opérations simples de changement de caractéristique, mais suivi de deux opérations séparées ; lien avec les limites de suivi d'objets | limite d'âge, non universelle |
| Gentner et al. 2011 (PMID 21557743 — non identifié avec certitude) | via sources secondaires | comparaison d'exemples → meilleure généralisation de noms relationnels | identification de l'article non confirmée |
| Annual Review of Developmental Psychology (DOI 10.1146/annurev-devpsych-111124-035338) | **non lu** | — | — |

## Conclusions pour la conception (adaptations, non validées)
1. La liaison rôle/entité (TPR) est mathématiquement exacte avec rôles orthonormaux ; tout gain dépend alors de la capacité dr et d'un biais inductif **fourni**. Les rôles appris sont à tester (BIND-01).
2. Le méta-apprentissage de la composition n'a pas de preuve de productivité (longueur, nouvelles règles) dans les sources lues ; `Mlc01` mesure explicitement DEEP (profondeur) et FAM (familles réservées).
3. La répétition avec variation et la comparaison relationnelle sont supportées par la littérature développementale lue (résumés) ; leur effet pour un réseau est une **hypothèse** testée à contenu identique (D0–D3).
4. La bibliothèque cumulative (DreamCoder) est un principe démontré en synthèse de programmes symboliques ; l'équivalent neuronal reste à construire.
