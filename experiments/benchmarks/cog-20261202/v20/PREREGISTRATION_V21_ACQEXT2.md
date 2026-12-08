# PRÉENREGISTREMENT V21 — ACQ-EXT2 : contenu des expériences vs curriculum pour une extension réelle — 2026-12-06
Directive « Réorganisation développementale… » §5–§7. Protocole indépendant ; `PREREGISTRATION_V21_ACQEXT.md` et ses verdicts restent inchangés.
- Code `fr.rcrn.icl.AcqExt2` (réutilise `AcqExt`, inchangé). Classes `/tmp/icl-rel50` + `/tmp/icl-rel44`.
- Contrôles 20/20 (`acqext2/selftest-acqext2.txt`). Vérification des mondes : `acqext2/verification.txt`.
- Aucun entraînement d'acquisition n'a été lancé avant ce texte.

## Monde, données, transformations tenues à part
- Mondes 11, 22, 33 et initialisations 1–3, comme ACQ-EXT.
- **H** : ensemble de transformations nouvelles tenues à part (|H| = 4, 3, 3 selon le monde).
  - Choix glouton déterministe parmi les éléments nouveaux hors de old·c ∪ c·old, tant que les étapes restent constructibles.
  - **Aucun sous-mot contigu** des expériences d'acquisition (ni du tampon ancien, ni du pool A0 filtré) n'a son produit dans H. Les intermédiaires de tout parenthésage sont donc hors de H, et pas seulement les résultats finaux (vérifié : 0 violation).
  - Évaluation « inédite » : mots non vus sur {a, b, c} dont le produit est dans H.
- **Données enrichies** : ensemble fixe de 183 mots, en 5 étapes (§6).
  - 15 mots « c depuis plusieurs états » (x·c) ;
  - 32 mots « conséquences » (c·y, x·c·y) ;
  - 40 mots « avec des connues » (contexte de 3 à 5) ;
  - 48 mots « avec elle-même » (2 c) ;
  - 48 mots « plusieurs nouvelles et anciennes » (2–3 c, longueur 5–7).
  - c est identifiable dès l'étape 1 (1 candidat cohérent), puis à chaque étape cumulée.
- **A0** : pool initial d'ACQ-EXT (96 mots à un seul c), **filtré** par la contrainte H : 79, 71 et 76 mots restent selon le monde. Déclaré.

## Conditions (base : 8 000 mises à jour sur les anciennes, tampon de 512 mots anciens ; acquisition : 3 000 mises à jour, lot de 16 nouvelles, plus 16 anciennes si rejeu)
| cond | données | ordre | rejeu | paramètres entraînés |
|---|---|---|---|---|
| A0 | initiales filtrées | aléatoire | oui | tous |
| A1 | enrichies | aléatoire | non | tous |
| A1r | enrichies | aléatoire | oui | tous (contrôle ajouté pour séparer ordre et rejeu) |
| A2 | enrichies | curriculum | non | tous |
| A3 | enrichies | curriculum | oui | tous |
| A4 | enrichies + anciennes fraîches | aléatoire, depuis zéro | — | tous, 11 000 mises à jour × 32 |
| A5 | référence symbolique (induction exacte de c sur l'étape 1) | — | — | — |

- **Curriculum** : fenêtres **exclusives**, proportionnelles aux tailles d'étape. Les expositions attendues par expérience sont identiques à l'ordre aléatoire (contrôlé : mêmes ensembles, même exposition moyenne). Le curriculum n'ajoute aucune information.
- **Rejeu** : la quantité d'anciennes rejouées est rapportée (exemples). L'exposition aux nouvelles est identique avec ou sans rejeu.
- **Intégration** (§7 ; mêmes données, ordre et rejeu que A1r) :
  - I_E : plongement de c seul ;
  - I_EH : + lecture ;
  - I_EC1 : + 1re couche de l'opérateur ;
  - I_EC2 : + 2e couche ;
  - I_EC : + opérateur entier, lecture figée ;
  - **I_Eexh** : plongement de c seul, supervision exhaustive hors H, meilleur de 5 redémarrages. C'est une borne atteignable par optimisation dans l'espace figé, **pas** une preuve d'impossibilité.
  - « c seul » (feuille décodée sans composition) sépare la lecture de l'opérateur.

## Mesures
- Mesures d'ACQ-EXT : nouvelle (1 c), compositions 2–3 c, anciennes, fermeture u×c3 / c3×u / c3×c3, L8 aléatoire, équilibré et gauche, réutilisation.
- **Inédites H** : parenthésage aléatoire et pli gauche.
- Apprentissage par étape.
- Coûts : mises à jour, exemples nouveaux et anciens, paramètres mis à jour, compositions, secondes.

## Critères (9 exécutions appariées)
- **Intégration réussie** (critère d'ACQ-EXT inchangé) : nouvelle ≥ 0,90, compositions ≥ 0,85, anciennes ≥ 0,95 et min(fermetures) ≥ 0,85. **Inédites** : H aléatoire ≥ 0,80, rapporté à part.
- **Effet du contenu** (A1r − A0, compositions) : moyenne ≥ 0,20 et ≥ 7/9 positifs.
- **Effet du curriculum à contenu identique** :
  - avec rejeu : A3 − A1r, compositions, moyenne ≥ 0,10 et ≥ 7/9 positifs ;
  - sans rejeu : A2 − A1, mêmes seuils ;
  - |moyenne| < 0,05 → « pas d'effet du curriculum détecté » ; une valeur négative est rapportée comme telle.
- **Effet du rejeu** : A1r − A1 sur les anciennes, descriptif.
- **§7 — composants** :
  - un composant est dit **nécessaire** si son gel abaisse les compositions d'au moins 0,20 par rapport à A1r dans ≥ 7/9 exécutions ;
  - une **adaptation partielle suffit** si I_EC1 ou I_EC2 est à ≤ 0,05 de A1r sur les compositions, avec anciennes ≥ 0,95, dans ≥ 7/9.
- **Généralisation** : inédites H pour A1r et A3.

## Arrêts et limites
- Pilote borné (9 exécutions, locales). Pas de réglage de 3 000 ni de 16/16 sur les résultats.
- Si A1r échoue déjà sur l'apprentissage du contenu (par étape < 0,90), la comparaison des ordres est déclarée peu informative.
- A5 symbolique n'est pas un réseau : c'est une référence de coût.
