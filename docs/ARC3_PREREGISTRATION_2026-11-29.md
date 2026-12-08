# Préenregistrement — agent RCRN pour ARC-AGI-3 (29 novembre 2026)

Rédigé avant toute partie jouée par l'agent. Les résultats seront publiés même si les hypothèses sont réfutées.

## Cadre

- 25 jeux publics (`arc-agi`, moteur local après téléchargement), 183 niveaux au total.
- L'agent n'a accès qu'aux observations (grille ≤ 64×64, 16 couleurs, état, niveaux réussis, actions disponibles).
  **Interdit** : cloner ou interroger le moteur du jeu pour simuler ; toute prédiction vient du modèle appris par l'agent.
  Les actions exécutées sont les seules interactions ; RESET compte comme une action.
- Aucune règle spécifique à un jeu. Une même configuration pour les 25 jeux.
- Budget : 2 000 actions par jeu. Graines : 1, 2, 3 (aléas de départage).

## Architecture évaluée

Perception (cellules → objets), permanence des objets (suivi inter-images), apprentissage causal (effets des actions,
objets contrôlés, blocages, effets des clics par classe d'objet), inférence intentionnelle (conditions de réussite
déduites des passages de niveau), puis planification dans le modèle appris et exploration dirigée par la nouveauté.

## Mesures

Niveaux réussis par jeu, actions par niveau réussi, jeux avec au moins un niveau. Référence : agent aléatoire
(actions disponibles tirées uniformément, clics uniformes sur la grille), même budget et mêmes graines.
Le score officiel RHAE (efficacité relative aux humains) n'est pas calculable hors ligne et n'est pas revendiqué.

## Hypothèses et seuils

- **A1** : l'agent complet réussit au moins 2 fois plus de niveaux que l'agent aléatoire (moyenne des 3 graines) et au moins 1 niveau dans au moins 8 jeux.
- **A2** (ablation perception) : remplacer les clics sur objets par des clics uniformes divise par au moins 2 les niveaux réussis dans les jeux à clic.
- **A3** (ablation causale/intentionnelle) : sans modèle causal ni inférence d'intention (exploration par nouveauté seule), l'agent réussit au moins 25 % de niveaux en moins.
- Les seuils ne seront pas modifiés après observation ; une hypothèse non atteinte est rapportée comme réfutée.
