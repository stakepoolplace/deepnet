# Préenregistrement V21 — SEG-01 : segmentation apprise sous l'opérateur de composition d'ABS-03 (pilote borné, exploratoire-préenregistré)
Rédigé avant toute exécution des graines 1–3. Essais pré-gel (graine 99, `seg01/smoke/`, hors analyse) : A K1–8 = 1,00 ; N K6 0,13 ; B K6 0,21 ; D/E/E2/F exécutés seulement 200 mises à jour (test technique). Revue stratégique préalable : `REVUE_STRATEGIQUE_V21_2026-12-06.md` (P1, P3–P5 motivent les mesures ci-dessous).
## Instrument
`AbsWorld(17)` (lexique d'ABS-03), entrée = **lettres seules** (mots de code concaténés, sans séparateur ; BOS/type/ANS retirés ; la fin de séquence est connue). Code `Seg03` (contrôles techniques 17/17 : `seg01/selftest-seg03.txt` — causalité du segmentateur, non-usage des étiquettes hors A, causalité du modèle de lettres de D, gel en E, gradient vers le segmentateur, surapprentissage). Opérateur = celui d'ABS-03 (Mlp(2D,128,D)+lnc, partagé, repli gauche), appliqué à chaque frontière ; segment = cellule récurrente sur les lettres remise à zéro après chaque frontière.
## Conditions (3 000 mises à jour au total, lot 32, graines 1–3)
| Cond. | frontières | information privilégiée |
|---|---|---|
| A | exactes (générateur) | frontières (référence ABS-03) |
| B | largeur fixe 3 | aucune |
| C | aléatoires, taux 0,3 | aucune (taux ≈ vrai taux : choix du concepteur) |
| N | aucune (un seul segment = réseau récurrent sur lettres) | aucune |
| D | statistiques : pic de surprise (> moyenne de la séquence) d'un modèle de lettres causal (600 maj., sans réponse ni étiquette) ; regarde 1 lettre en avant par construction | aucune |
| E | apprises (segmentateur causal, estimateur direct), perte de réponse seule ; opérateur **pré-entraîné 1 500 maj. sur A puis gelé** | frontières pendant le pré-entraînement de l'opérateur |
| E2 | idem E mais tout entraîné conjointement après le pré-entraînement | idem |
| F | apprises, tout conjoint depuis zéro, perte de réponse seule | aucune |
Ablation de fuite (exploratoire, graine 1) : F avec look=1 (lettre suivante visible) et look=2 (moyenne de toute la séquence visible).
## Mesures (évaluations à poids figés, frontières dures)
Exactitude K=1–4 (vus), 5, 6, 8 (inédits) ; paires retenues ; frontières (précision, rappel, F1 hors fin, taux « compatible-grossissement » = aucune fausse frontière, segments prédits/vrais, exactitude par classe d'alignement) ; **FEUILLE_CONTEXTE** (cos du même mot après deux préfixes différents ; mots différents de même effet ; effets différents) ; invariance aux variantes ; substituabilité de motif ; permutation adjacente ; sonde linéaire (secondaire, non informative seule — revue P4).
## Critères (≥ 2/3 graines)
- Validité : A K1–4 ≥ 0,95 et K6, K8 ≥ 0,90 ; N et B K6 ≤ 0,50 (la segmentation est utile à ce budget). Sinon : pas d'interprétation des performances.
- **Unités fonctionnelles découvertes** (par bras D, E, E2, F) : (i) K6 et K8 ≥ 0,90 ; (ii) cos(même mot, préfixes différents) ≥ 0,90 ; (iii) cos(même effet) − cos(effets différents) ≥ 0,50 ; (iv) F1 frontières (K=3) ≥ 0,90 **ou** compatible-grossissement ≥ 0,90. **Frontières du générateur retrouvées** : en plus F1 ≥ 0,90.
- Localisation de l'échec : F1 ≥ 0,90 mais (i) échoue → représentation/composition ; F1 < 0,90 avec grossissement ≥ 0,90 → unités plus grossières (fonctionnellement valides) ; F1 et grossissement < 0,90 → segmentation.
- Comparaisons (descriptives, règle min > max des graines, Δ ≥ 0,10) : E vs E2 (gelé vs conjoint), E2 vs F (pré-entraînement vs zéro), F vs N (segmentation apprise vs pas de segmentation), D vs F (statistique vs fonctionnelle).
- Arrêt : aucune extension (budget, graines, variantes) sans nouveau préenregistrement. Résultat « non découvert » = négatif pour ce pilote, pas réfutation générale.
