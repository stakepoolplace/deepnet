# Protocole V21 (préparé, non gelé, non lancé) — régimes développementaux pour la DÉCOUVERTE d'unités
Objet (directive §8) : déterminer si répétition avec variation, comparaison relationnelle, curriculum, apprentissage conjoint et rejeu facilitent la **découverte des unités**, pas seulement leur composition.

## État de l'apprenabilité (préalable exigé)
- Composition à constituants fournis : apprenable (ABS-03 ; SEG-01 A). D0–D3 y ont été comparés (ABS-03 §4, addendum 2) : seul l'ordre par longueur (D1) aide.
- Découverte des unités : **pas encore apprenable** (SEG-01 négatif). SEG-02 (coût par frontière) est en cours.
- Conformément à la directive, les régimes D0–D3 ne seront comparés pour la découverte qu'une fois qu'un bras SEG atteint au moins (i) dans ≥ 2/3 graines. Sinon, la comparaison porterait sur un instrument non apprenable.

## Pourquoi ces régimes pourraient spécifiquement aider la découverte (hypothèses a priori)
- **D2, répétition avec variation** : même suite de motifs, autres variantes de surface (lettres différentes, même effet). La seule invariance commune aux deux exemples est la suite des mots, ce qui exerce une pression vers la frontière de mot.
- **D3, comparaison par paires minimales** : un seul mot remplacé et la réponse change. Le contraste localise une unité et son effet.
- **D1, curriculum de longueur** : commencer par K = 1 (un seul mot, sans frontière interne nécessaire) puis augmenter.
- **Conjoint** : mélange de tous les K (D0). **Rejeu** : réexposition aux unités acquises (exemples conservés) pendant l'extension.

## Mise en œuvre prévue
- `Seg03` lit le flux `AbsWorld.organize(pool, org)` comme `Abs03` (mêmes unités e1/e2/e3, même pool, mêmes budgets). Une option `rep=n` ajoute un rejeu de n exemples conservés.
- Bras : meilleur bras SEG (F ou F+λ) × {D0, D1, D2L, D3L, D1+rejeu}. Les variantes « L » placent les partenaires dans le lot suivant, puisque l'ordre à l'intérieur d'un lot est sans effet (ABS-03 addendum 2).
- 5 graines, contenu et budget égaux (3 000 maj.), critères SEG-01/02 plus « segments/vrais ».
- Critère de comparaison : Δ ≥ 0,10 sur le F1 des frontières ET sur la mesure (iii) d'unité, avec séparation des graines.
- Contrôles : D2 et D3 fournissent des informations de structure (même suite, paire minimale). Elles sont privilégiées au sens où le concepteur choisit les paires ; l'étiquette de frontière n'est jamais fournie.

## Hypothèse de l'apprentissage conjoint entre niveaux (conservée)
Ne pas imposer « segmentation d'abord, composition ensuite ». Le bras conjoint (F) reste la référence, et les régimes développementaux ne remplacent pas l'apprentissage simultané des niveaux.
