# Préenregistrement V21 — ACQ-EXT : intégrer une transformation réellement absente dans un système de composition existant (pilote borné)
Rédigé avant exécution (essai technique de 300 + 60 mises à jour, init 99, monde 5, hors analyse).
- Contrôles : `acqext/selftest-acqext.txt`, 10/10.
- Vérification mathématique : `acqext/verification_monde.txt`.

## Question principale
Une nouvelle unité peut-elle être intégrée dans un système de composition existant sans réapprendre l'intégralité de celui-ci ?

## Instrument (`AcqExt`, classes `/tmp/icl-rel44`)
- 4 objets. Deux générateurs a et b n'agissent que sur 3 objets et engendrent S3 (6 éléments). Le 4ᵉ objet reste fixe.
- **Tout sous-mot d'un mot sur {a, b} reste dans ce sous-groupe** : vérifié, 0 sous-mot hors du sous-groupe sur 20 000 mots. Les 18 autres transformations ne sont donc jamais produites, ni comme résultat final ni comme intermédiaire (correction de l'erratum ACQNET-REP).
- Un générateur c, qui déplace le 4ᵉ objet, est introduit ensuite : ⟨a, b, c⟩ = S4, 24 éléments (vérifié par fermeture).
- Observation : la disposition finale des 4 objets, avec une tête de 4 valeurs par objet. Une prédiction est juste si les 4 images sont justes.
- **Identifiabilité vérifiée** : une seule permutation candidate pour c est cohérente avec les 96 observations d'acquisition (et déjà avec 2).
- Mondes 11, 22, 33, chacun avec son objet fixe et ses générateurs. Graines d'initialisation 1–3, distinctes du monde. 9 exécutions.

## Phases
- **Initiale** : opérateur TREE sur parenthésages aléatoires (référence TREE-01), 8 000 mises à jour, mots sur {a, b} de longueur 1–6. Un tampon de 512 anciennes expériences est conservé.
- **Acquisition** : 96 observations (mots contenant exactement un c : contexte 0–3, c, suite 0–2), 1 500 mises à jour, lot 32.

| Condition | Paramètres mis à jour / données |
|---|---|
| A0 | opérateur et lecture gelés ; plongement de c seul |
| A0r | A0 + lecture (descriptif) |
| A1 | tout, observations d'acquisition seules |
| A2 | tout, avec rejeu du tampon (50 %) |
| A3 | réentraînement complet depuis zéro, anciennes et nouvelles données, 9 500 mises à jour (référence de coût) |
| A4 | référence symbolique : c induit par cohérence avec les observations, table exacte |
| A5 | **oracle diagnostique** : opérateur et lecture gelés, plongement de c optimisé avec une supervision exhaustive privilégiée (mots quelconques sur {a, b, c}). Il dit si une représentation de c **existe** dans l'espace figé. |

## Mesures
Les observations d'acquisition sont exclues des évaluations.
- **Maîtrise** : mots à un c, longueur 2–6.
- **Compositions nouvelles** : 2–3 c, longueur 4–8, états jamais observés à l'acquisition.
- **Conservation** : mots sur {a, b}.
- **Fermeture dans les deux arguments** : u×c3, c3×u, c3×c3, chaque côté contenant c.
- **Parenthésages** : L8 aléatoire, équilibré, gauche.
- **Réutilisation** : macros contenant c, vecteur stocké contre recalcul, avec compositions par usage.
- **Coûts** : mises à jour, exemples, paramètres mis à jour, compositions, temps.

## Critères (unité = exécution)
- **Intégration réussie** pour une condition : maîtrise ≥ 0,90, compositions nouvelles ≥ 0,85, conservation ≥ 0,95, fermeture (3 emplacements) ≥ 0,85, dans ≥ 7/9 exécutions.
- **Contraste principal (1)** : A0 vs A2 (gel contre conjoint avec rejeu), taux d'intégration réussie. A3 sert de référence de coût ; A1 mesure l'oubli. A5 sert à l'interprétation : si A5 échoue, l'échec de A0 tient à l'**espace figé**, pas aux données.
- Toute conclusion porte sur l'**extension des transformations accessibles** dans un domaine fini à lecture prédéfinie (4 objets × 4 positions), et non sur une extension ouverte du domaine conceptuel.
