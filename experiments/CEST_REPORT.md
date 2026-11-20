# Rapport CEST — ce qui marche, ce qui échoue, ce qu'on peut conclure

Protocole : 4 variantes (A RCRN initial, B routeur à 4 contextes prédéfinis, C contextes émergents, D C + mémoire), 5 graines, 24 epochs, mêmes données et budget d'entraînement ; jeux de test à graines fixes exclus par construction de l'entraînement et de la validation ; modèle retenu sur la validation. Détail : `cest_report.md`, `cest_strict_report.md`. Monde SYNTHÉTIQUE (générateur contrôlé), pas du langage naturel.

## Hypothèse 2 — un contexte mémorisé améliore un raisonnement ultérieur sans modifier les poids : SOUTENUE (dans ce monde)
Épisodes de test de convention (l'opérateur n'est donné que dans la démonstration ; hasard = 50 %) :
D avec mémoire **94,3 ± 4,5 %** ; A 47,7, B 46,8, C 46,3 ; D sans mémoire (même modèle) **47,0 %**. Comparaison appariée D/C : 607 épisodes meilleurs, 30 pires (p<1e-4). Poids vérifiés inchangés (CEST-12). Démo : 95 % avec mémoire vs 55 % sans.
Réserves : la « convention » est une information binaire (ADD/SUB) ; il a fallu, après des essais infructueux (D ≈ chance en validation), ajouter une perte auxiliaire contexte→opération et injecter le contexte rappelé dans le sélecteur d'opération. Ces ajouts ont été décidés sur la VALIDATION, mais ils sont adaptés à cette tâche.

## Hypothèse 1 — les contextes émergents apportent un avantage : NON SOUTENUE
Sur le raisonnement IID, A, B, C, D sont tous à ≈ 98–100 % ; la compétence, l'opération, les opérandes, les contrôles négatifs sont à 100 % partout. C n'est pas meilleur que A/B (IID : C pire sur 41 épisodes contre 5, ses ± sont plus larges : une graine instable sur NESTED). Transfert interdomaine (NEW_SURFACE) : 76–83 %, écarts non significatifs. Compositionnel : 33–39 % pour tous (échec commun). Pertinence d'attention : ~98 % avec contexte vs ~96–98 % sans, écart faible (les tâches sont trop faciles pour que le contexte compte). Ce que C fait réellement : il crée des nœuds contextuels (≈ 1,9 par épisode, émergence jugée correcte à ~81 %, composition à partir d'un contexte antérieur observée, voir démo) avec un coût de +18 % de paramètres et +16 % de temps. **Il n'y a pas de gain démontré**; la tâche est résoluble sans contexte émergent.

## Transfert strict physique → temporel : ÉCHEC
Entraînement sur quantités physiques seulement ; test sur heures/durées avec mots abstraits : 0 % (A), 1,3 % (B), 7,7 ± 24 % (C, D ; une seule graine sur trois a réussi). Le transfert entre domaines observé ailleurs (NEW_SURFACE) vient de surfaces nouvelles dans des domaines vus à l'entraînement, pas d'un vrai transfert physique→temps.

## Tests
CEST-01…14 et 16 passent. **CEST-15 : critère d'acceptation 0,50 NON SATISFAIT (0,375) — le test `cest15_acceptance_compositionalGeneralization_NOT_SATISFIED` est volontairement rouge.** Un test distinct `cest15bis_nonDegeneracyFloor` (plancher 0,25) ne vaut pas acceptation. Les tests unitaires (pile, mémoire, registre, gradients) passent ; gradients vérifiés par différences finies, modules A/B sans gradient là où attendu (un seul contexte → softmax trivial).

## Limites
Monde synthétique et facile (IID ≈ 100 %) ; 5 graines ; budgets de paramètres non égalisés (A 130k, B 136k, C 153k, D 163k) ; mémoire allouée rapportée = allocations cumulées, pas un pic ; DJL non utilisé ; aucune compétence apprise automatiquement ; la création d'un nœud contextuel n'est pas une découverte de compétence.

## Conclusion défendable
Le mécanisme « contexte = concept composé et réifié, mémorisable et réutilisable sans mise à jour de poids » fonctionne dans ce monde jouet. Rien ne démontre que les contextes émergents surpassent un contexte fixe, ni qu'ils permettent le transfert inter-domaines ou la généralisation compositionnelle.
