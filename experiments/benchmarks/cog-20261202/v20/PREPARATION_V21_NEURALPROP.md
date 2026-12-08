# PRÉPARATION V21 — proposition neuronale des unités — 2026-12-06
Directive « Réorganisation développementale… » §3. Implémentation minimale et tests techniques. **Pas de décision, pas de remplacement** de la référence statistique (variété d'accesseurs), qui reste la référence forte.

## Implémentation (`fr.rcrn.icl.NeuralProp`, classes `/tmp/icl-rel52`)
- **Régularités prédictives** : deux modèles de langage récurrents sur les lettres (plongement 16, RNN tanh 48, lecture), l'un en avant et l'autre en arrière. Ils sont entraînés à prédire la lettre suivante (ou précédente) sur le même corpus de 2 000 flux non délimités que la proposition statistique.
- **Changements de prédictibilité** : le score de frontière après la lettre j est la surprise avant de la lettre j + 1 plus la surprise arrière de la lettre j. Une frontière est posée quand le score dépasse le quantile q = 0,65 du flux (q fixé avant les essais). Les fragments de longueur 2 à 8 sont comptés, et les N plus fréquents sont proposés.
- **Aucune frontière ni identité n'est fournie.** La vérité ne sert qu'à mesurer l'AUC et le rappel.
- **Distinction demandée** :
  - la **découverte** est autonome (modèles appris sans frontières) ;
  - le **mécanisme** de découverte (« frontière au pic de surprise », quantile, comptage) est conçu, **non appris**. Apprendre ce mécanisme (par exemple par méta-apprentissage sur plusieurs mondes, ou en optimisant la proposition par l'utilité fonctionnelle en aval) est l'étape suivante, non implémentée.
- **Sources non encore exploitées** (directive §3) : représentations contextuelles (changement de l'état caché), conséquences observées (expériences T2 de cohérence de SEG-05), réutilisation fonctionnelle (utilité). Elles sont prévues comme scores supplémentaires du même proposeur.

## Contrôles et essai technique (`neuralprop/`, 1 graine, 3 mondes, 1 500 mises à jour, exploratoire)
- Contrôles 5/5 :
  - la perte baisse ;
  - surprises alignées dans les deux sens ;
  - propositions = sous-chaînes du corpus, longueurs 2–8 ;
  - pas d'accès au monde.
- **AUC du score aux vraies frontières** : 0,987 / 0,993 / 0,992, contre 0,46–0,52 pour un modèle non entraîné.
- **Rappel des vrais mots** :

| N | neuronal | statistique (référence) | non entraîné |
|---|---|---|---|
| 15 | 0,27–0,33 | 0,60–0,93 | 0 |
| 30 | 0,53–0,80 | 1,00 | 0,13–0,27 |
| 60 | 0,93–1,00 | 1,00 | 0,33–0,60 |
| 120 | 0,93–1,00 | 1,00 | 0,60–0,73 |

- **Lecture** :
  - la prédictibilité apprise localise presque parfaitement les frontières ;
  - le classement des fragments par fréquence est moins bon que la variété d'accesseurs à petit N ;
  - à N = 60 (budget de SEG-04), la couverture est équivalente dans 2/3 mondes.
- **Suite possible** (à préenregistrer) : SEG-05 avec proposition neuronale (« NEUR ») contre STAT et RAND, avec le même pipeline de sélection.
