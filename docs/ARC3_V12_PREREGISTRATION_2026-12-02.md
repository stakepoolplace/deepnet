# Préenregistrement — v12 : construction autonome de concepts (relations à variables) et mémoire sémantique, 2 décembre 2026

Rédigé **avant** toute évaluation de v12 et avant toute partie du benchmark COG par le mécanisme. Répertoire :
`experiments/benchmarks/cog-20261202/` (audits : `AUDIT_CODE.md`, `AUDIT_RESULTS.md` ; spécification du benchmark : `COG_SPEC.md`).
Cadre : mission « construction autonome de concepts et compréhension causale » ; **pas de LLM** (contrainte de la mission) ; v11 reste une
variante séparée. Résultats publiés même s'ils réfutent les hypothèses.

## Hypothèse scientifique testée (non tenue pour acquise)
Une cause commune des limites observées (but, dynamique, exploration) est l'incapacité à abstraire les identités particulières
(couleurs, formes) en variables, à stocker ces abstractions avec leur provenance, et à les réutiliser. Concurrentes (audit des résultats) :
espace de buts fixé à la main ; modèle de dynamique trop étroit (ka59 : but exprimable, dynamique non) ; absence de victoire observée
(5 jeux de validation). Le benchmark COG isole la capacité sans ARC ; ARC n'est évalué qu'après.

## Mécanismes (extension minimale de l'existant ; aucun concept codé)
- **M12-E, journal d'événements** (dans `ObjectModel.observe`) : chaque transition produit des événements : (action, objet visé décrit par des
  **rôles relationnels** sans couleur absolue — rang de taille, forme normalisée, contenance, voisinage, « a répondu aux actions
  précédentes » —, variations d'attributs observées).
- **M12-S, schémas par anti-unification** : deux événements de même signature abstraite dont seules des identités (couleurs) diffèrent sont
  fusionnés en un schéma à variables ; un schéma de **conditionnement** est induit quand l'effet d'une interaction sur un objet de rôle R_B
  change après une interaction sur un objet de rôle R_A (avant : sans effet ; après : effet), avec comptes de confirmations et
  contre-exemples (références aux événements fondateurs). Score MDL : un schéma est conservé s'il réduit la longueur de description du
  journal ; fusion des schémas redondants ; abandon après contre-exemples (révision).
- **M12-M, mémoire sémantique** : registre de schémas `sharedConcepts` persistant entre niveaux ; entre environnements seulement par un fichier
  `ARC_CONCEPT_STORE` écrit en fin de partie et lu au début (contient uniquement les schémas abstraits avec confiances, jamais de trajectoire ni
  de cadre) ; vide à chaque nouvelle série.
- **M12-X, exploration guidée par la compréhension** : la valeur épistémique d'une action (`ArcAgent.epistemic`) ajoute le gain d'information
  attendu d'un schéma : tester l'interaction de rôle R_A quand des objets de rôle R_B sont sans effet ; l'utilité d'un schéma est la réduction
  de l'incertitude sur ses prédictions ; coût = 1 action.
Hors périmètre de cette première étape (déclaré) : E (but fondé sur les concepts) et le raisonnement contrefactuel complet ; ils ne sont
implémentés qu'après validation de B à D.

## Conditions (mission §11) et modes
A = `v9` (architecture actuelle) ; B = `v12-b` (journal + schémas, prédiction seulement) ; C = `v12-c` (B + registre persistant entre
niveaux et environnements) ; D = `v12-d` (C + exploration guidée) ; ablations `-nolog`/`-noanti` (sans anti-unification : schémas à couleurs
absolues), `-nomdl`, `-nostore`. Contrôle de budget : mêmes 2 000 actions et mêmes temps ; coût de calcul rapporté.

## Évaluation
Benchmark COG : familles partitionnées développement / validation / test (voir `COG_SPEC.md`) ; mécanisme développé sur le développement
seulement ; 5 graines indépendantes ; 16 tâches. Puis ARC-AGI-3 (jeux de développement, puis validation, déclarée réutilisée).

## Hypothèses et seuils (fixés avant mesure ; moyennes sur environnements, IC95 % bootstrap apparié)
- **H1 (COG-01/02/15, concept sans prédicat prédéfini, invariance perceptive)** : taux de résolution de D ≥ A + 20 points, IC > 0.
- **H2 (COG-04, interaction jamais observée)** : précision de prédiction de B sur les interactions de test ≥ 0,80 et ≥ A + 0,20.
- **H3 (COG-12, coût d'exploration)** : actions par niveau aux niveaux ≥ 2, D ≤ 0,70 × A (même budget).
- **H4 (COG-08, transfert entre environnements)** : actions du premier niveau d'un environnement inédit, C avec registre issu d'autres
  environnements ≤ 0,80 × C sans registre (`-nostore`).
- **H5 (COG-13/16, analogies trompeuses, transfert négatif)** : taux de faux concepts ≤ 10 % et actions ≤ 1,2 × A.
- **H6 (COG-05, expérience discriminante)** : dans le test à deux hypothèses compatibles, D choisit l'action discriminante au premier essai dans
  ≥ 70 % des cas (A : mesure de référence).
- **H7 (ablation)** : retirer l'anti-unification annule au moins la moitié du gain de H1 ou H4.
- **H8 (non-régression)** : jeux générés et réels de développement ARC : D ≥ 0,95 × A.
## Critères d'échec (mission §13, appliqués tels quels)
Concepts = renommages de prédicats prédéfinis ; connaissances non réutilisables hors de l'environnement d'origine ; gain dû seulement au budget ;
aucun gain de prédiction, d'exploration ni de but ; résultats non robustes aux ablations ; concepts qui dégradent systématiquement.
Un concept est « acquis » seulement si sa réutilisation améliore prédictions ou décisions dans des situations indépendantes de son acquisition.
