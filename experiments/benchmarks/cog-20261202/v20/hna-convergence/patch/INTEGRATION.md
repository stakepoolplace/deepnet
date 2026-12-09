# Correctifs HNA · Intégration de la version optionnelle

Les six classes du patch sont déjà présentes dans le dépôt de travail `/home/eric/git/deepnet`. Le patch sert à les reprendre sur une autre copie de la même base V22. Il contient uniquement des ajouts de fichiers Java. Les classes et les protocoles expérimentaux historiques sont conservés.

| Ensemble | Classes ajoutées | Choix exposé |
|---|---|---|
| Composition | `HnaOperatorPilot`, `HnaBilinearComposition` | Opérateurs appris et produit ordonné, ou contraction de topologie fournie avec coefficients appris. |
| Routage | `HnaLearnedRoutes` | `LITERALS`, `CLAUSES`, `CLAUSES_PRIOR`. La troisième option ajoute une préférence explicite pour les routes simples. |
| Action | `HnaActionFrame`, `HnaActionFramePilot`, `HnaActionNoopPilot` | `DIRECT` et `DELTA` partagent l'encodeur par rôles. `EXTRA` et `NOOP_MIX` comparent les deux continuations d'entraînement. |

## Application sur une autre copie

La base cible doit contenir les classes V22 déjà livrées, dont `HnaFunctionPilot`, `HnaContinuousWorld`, `HnaReinjectState`, `HnaFactorReferences`, `HnaActionTraining` et `HnaActionRollout`. La seule version Git ne contient pas tous les fichiers locaux de recherche. La copie active possède déjà les ajouts.

Exécuter ces commandes depuis la copie cible.

```bash
git apply --check /home/eric/hna-repair-20261209/patch/0001-hna-operator-routes-action-frame.patch
git apply /home/eric/hna-repair-20261209/patch/0001-hna-operator-routes-action-frame.patch
```

Le patch a été appliqué dans un dossier temporaire, puis les six fichiers ont été comparés octet pour octet aux sources actives. Les classes actives ont passé les tests numériques et les 28 contrôles historiques HNA. Les lanceurs et les checkpoints gelés utilisés pour les résultats sont dans le [dossier de reproduction](../README.md). Le nouvel espace bilinéaire, le biais de parcimonie et le repère par rôles sont optionnels. Les pilotes démontrent leurs effets séparément et conservent les anciens lanceurs.
