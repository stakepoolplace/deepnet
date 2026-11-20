# Diagnostic — synthèse (détails et tableaux : `transfer_diagnostic.md`)

Modèles A et C, régime physique seulement, 3 graines. Tout est mesuré avec les jeux de test d'origine.

## Ce que le diagnostic établit
1. **Le calcul n'est pas en cause** : l'exécuteur typé donne 100 % sous forçage, y compris sur les heures et durées.
2. **Deux échecs distincts étaient confondus dans le test strict** :
   - *nouveauté de jetons* : sur S1 (chaîne de 1 modificateur, sans distracteur — structure déjà vue à l'entraînement), les MÊMES épisodes avec jetons physiques = 100 % de bout en bout, avec jetons temporels = 0 % (A) / 14 % (C). Cause entièrement attribuable aux jetons.
   - *nouveauté de structure* : sur les chaînes de 2, 0 % même avec jetons physiques ; le modèle du régime principal échoue aussi sur des chaînes physiques de 2 et 3 (nombre de pas correct : 40 % / 8 %) alors qu'il réussit à 100 % des chaînes temporelles de 3. La longueur apprise est liée au domaine où elle a été vue.
3. **Quels jetons ?** Substituer un seul facteur : l'objectif GOAL_ARRIVAL_TIME (structure 40→73 %), les sujets (opération 70→91 %, argument B 44→63 %), les unités (opération 70→87 %). Le jeton de DOMAINE n'a aucun effet (le contexte racine est inutilisé : annuler le bloc de contexte du sélecteur d'opération ne change rien).
4. **Représentations** : le domaine est décodable à 100 % depuis l'embedding d'un fait ; la sonde « rôle modificateur/base » apprise en physique ne transfère pas (58 %, 36–75) ; en revanche l'axe d'opération REL_MINUS−REL_PLUS est largement partagé (cosinus 0,89) et une sonde ADD/SUB apprise en physique transfère (95 %). **L'information d'opération est présente dans les représentations, mais les modules aval ne la lisent pas de façon invariante.**
5. **Gradients/données** : les jetons temporels ne reçoivent AUCUN gradient de la perte de raisonnement (seulement l'ancrage) ; le jeton de domaine temporel n'en reçoit aucun du tout. 100 % des faits modificateurs ont pour sujet AJUSTEMENT/EXPR, et ces sujets ne désignent que des modificateurs : le sujet est un raccourci parfaitement corrélé au rôle. L'occlusion montre que le sélecteur d'opération lit le prédicat (63 % sans lui) et, de façon secondaire, l'unité et le fait B (embedding composite complet).
6. **Hypothèse « représentations trop dépendantes des domaines d'origine »** : SOUTENUE sous la forme précise suivante — non pas un jeton de domaine, mais la lecture, par les modules de décision, d'embeddings composites qui mélangent des jetons propres au domaine (sujet, unité, objectif) avec le mot de relation. Les jetons non vus en raisonnement ont des embeddings non alignés fonctionnellement.

## Limites du diagnostic
Occlusion et substitution sont des interventions de surface (pas une attribution causale complète) ; l'analyse des gradients porte sur la graine 1 de la variante A ; 3 graines ; seul le sens « physique → temporel » est un vrai transfert. Un jeton d'objectif jamais vu (GOAL_ARRIVAL_TIME) n'a aucun sens appris : aucune architecture ne peut en « deviner » le sens sans ancrage — c'est une limite du protocole, pas un défaut corrigeable.
