# Audit de la révision des connaissances (v12–v15, `ConceptMemory`) — 2 décembre 2026
Sources : code `ConceptMemory.java` (`observeClick`, `rescore`, `propose`, `factorialPlan`, `triedPairs`), 48 rejeux tracés de X00 (`diag/analyze_paradox-output.txt`). Aucun mécanisme correctif n'est ajouté dans v15. Les constats sont mesurés sur le périmètre : famille Key de cogd, condition X00.

| Capacité demandée | Constat | Preuve |
|---|---|---|
| Identifier le concept responsable d'une erreur | **Non** : le plan ne remonte pas son issue au schéma qui l'a déclenché ; seul le journal d'événements (premier clic sur chaque objet) met à jour les comptes | confiance qui monte dans 77 % des échecs de plan |
| Distinguer mauvaise connaissance / mauvaise application (liaison, contexte) | **Non** : un seul couple (ok, échec) ; aucune notion d'instanciation, de liaison ni de contexte | 53 % des plans ont un enabler qui n'est pas un acteur (porte→porte 26 %), 32 % un enabler entièrement joker |
| Modifier le niveau de confiance | **Oui mécaniquement, avec le mauvais signe** : l'échec d'un plan dont le premier clic est sans effet laisse l'antécédent « A a répondu » faux, la prédiction « B inerte » est juste, et le score compte **ok +1** (confirmation par vacuité) | 4 163/5 428 échecs → ok monte ; 159 → échecs montent (2,9 %) ; schémas à 267 ok / 0 échec avec 0 plan réussi |
| Inhiber temporairement une connaissance | **Non** (aucun mécanisme) | 3 schémas abandonnés sur 5 428 échecs |
| Réviser les conditions d'application | **Non** : aucune spécialisation, aucun champ de contexte ; une généralisation se retire seulement par subsomption ou suppression | `ANALYSIS_CONCEPTS.md` (0 schéma à condition) |
| Éviter la répétition d'un plan équivalent | **Dans une vie seulement** : `triedPairs` (une paire par vie) est vidé à chaque reset de vie ; il n'y a pas de mémoire entre vies | 64 % des plans (5 434/8 485) reprennent une paire déjà échouée ; 4 998 vies perdues sur 10 161 ; 83 % des actions dans des vies perdues |
| Réactiver une connaissance quand elle redevient valide | **Sans objet** : il n'y a pas de désactivation ni de contexte | — |

## Correction du modèle du monde vs correction du processus de raisonnement
- **Modèle du monde** (schémas) : seule voie de correction = rescoring du journal. Le journal contient des événements « B au premier clic, enablers = objets ayant répondu » ; le critère « répondu » = tout changement de pixels : il confond effet de B et effets parasites (main, jauge), et compte des négatifs vacuels comme confirmations.
- **Processus de raisonnement** (planification) : aucune correction : la règle « une paire par vie » est un garde-fou statique, pas un apprentissage. Il n'existe pas de variable d'état de raisonnement (confiance du plan, liaison essayée) qui survive à une vie.
- Le défaut central est donc l'**absence de boucle d'attribution** entre l'issue d'un plan et ce qui l'a produit : le plan est un consommateur, jamais une source d'évidence. L'agent n'a pas la possibilité d'apprendre de ses erreurs de raisonnement ; il subit plusieurs fois une même erreur (explication de l'écart précision 97 % / réussite des plans 15,5 %).
Limite : ces mesures concernent X00 ; l'effet de C1/P1 sur ces comptes est mesuré dans v15.
