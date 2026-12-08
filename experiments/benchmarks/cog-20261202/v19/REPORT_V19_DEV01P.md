# Rapport V19 — DEV-01′ (activation contextuelle, assimilation, accommodation)

Préenregistrement `PREREGISTRATION_V19_DEV01P.md` (hachages `freeze-v19-dev01p.txt`) ; 24 graines nouvelles (201–224) ; sorties `dev01p/dev01p-analysis.txt`, `dev01p/dev01p-extra.txt`. DEV-01 inchangé ; erratum `ERRATUM_V19_DEV01.md`.

## Verdict : le développement cumulatif n'est PAS démontré. Le mécanisme primaire (C1) et le secondaire (E1) ne satisfont pas P1–P5. Composition à plusieurs niveaux non lancée (condition préenregistrée non remplie).
Résultat positif partiel : **le transfert négatif de DEV-01 disparaît** une fois corrigé le défaut d'extension de domaine (A1 − B1 = −0,04 [−0,29 ; +0,21], rapport de coûts 1,00), et la **sélection contextuelle réduit fortement le coût** d'acquisition lorsque la compétence existe (coût médian conditionnel 574 contre 5 297 interactions pour la même graine sans bibliothèque), sans augmenter de façon détectable la fraction de graines qui maîtrisent le but.

| Critère | Résultat | Verdict |
|---|---|---|
| Validité : plafond P | 24/24 | OK |
| Compétence d'allumage acquise en W1 (disponibilité, H-A) | 58 % [38 ; 79] ; sonde W1 0,56 | borne l'effet maximal |
| C1 P1 : C1 − B1 ≥ +0,15 (IC>0) et coût ≤ 0,6 B1 | +0,083 [−0,208 ; +0,375] ; coût 0,15× | non atteint (fraction) ; coût atteint |
| C1 P2 : C1 − Rand | −0,083 [−0,333 ; +0,167] ; coût 0,51× | non atteint |
| C1 P3 conditionnel (n = 14 graines avec compétence) | +0,214 [−0,143 ; +0,571] ; coût médian 574 contre 5 297 | non atteint (IC∋0) |
| C1 P4 non-infériorité (borne basse ≥ −0,15) | borne basse −0,208 | non atteint (échantillon) |
| C1 P5 conservation de W1 | atteint | OK |
| E1 − B1 | −0,167 [−0,458 ; +0,125] ; conditionnel −0,286 | non atteint (dégradation) |
| P6a C1 − A1 | +0,125 [−0,125 ; +0,375] ; coût 0,14× | non atteint |
| P6b D1 − A1 (adaptation) | −0,125 [−0,333 ; +0,083] | non atteint |

## Réponses
1. **Pourquoi la bibliothèque provoquait-elle un transfert négatif ?** Diagnostic (graines 101–124, instruments) : (i) un défaut d'implémentation de l'extension de domaine (erratum) ; (ii) l'absence de la compétence d'allumage dans 42 % des graines (H-A) ; (iii) l'instance correcte était essayée très tôt (médiane < 100 interactions, H-C écartée comme cause principale) ; (iv) restreindre l'espace aux instances correctes ou forcer la bonne instance donnait 75 % de maîtrise : la dilution et la précision du domaine (H-B/H-D) contribuent. Après correctif : plus de transfert négatif mesurable (A1 ≈ B1).
2. **La compétence pertinente était-elle disponible ?** Pour 58 % des graines ; dans les autres, aucun mécanisme de réutilisation ne peut agir.
3. **Reconnaît-il quand une compétence est réutilisable ?** Partiellement : le profil de saisissabilité réduit le coût (0,15×) mais ne rend pas la maîtrise plus fréquente de façon détectable avec n = 24.
4. **Sait-il adapter une compétence ?** Non dans cette implémentation : la mémoire d'échecs avec arguments fixés par succès partiel dégrade (D1 0,375, E1 0,375 contre A1 0,50) ; hypothèse non démontrée : des réfutations erronées (REACH interrompu) et des arguments figés à tort.
5. **Étend-il son domaine sans fausses généralisations ?** L'extension par succès est active après correctif ; la précision des domaines n'a pas été mesurée finement (pas de leurres explicites dans ce monde en dehors de lampe/horloge/portail).
6. **Les compétences accélèrent-elles les acquisitions ?** Le coût diminue nettement (C1), le taux de maîtrise n'augmente pas de façon détectable ; l'accélération ne bat pas la bibliothèque de macros aléatoires en fraction (Rand 0,71) mais la bat en coût médian pour C1 (1 054 contre 2 048). Gain ≠ bénéfice cumulatif démontré.
7. **Nouvelles possibilités ?** Types d'effets contrôlables détectés en W2 : C1 6,7 contre 5,9 (B1) ; P 8,3 ; « ouvrir le portail » ≤ 0,14 pour tous les agents autonomes (P : 0,77). Aucune cascade développementale démontrée.
8. **Composition ?** Non évaluée.
9. **Mécanismes à conserver / remettre en question.** Conserver : détection de contrôlabilité, REACH appris, vérification en situations indépendantes, sélection contextuelle par profil (gain de coût), correction de l'extension de domaine. Remettre en question : l'acquisition de la compétence d'allumage (58 % en 8 000 interactions), la compilation de gabarits à emplacements superflus (2–3 emplacements dans 6/14), l'adaptation par réfutation/arguments partiels, l'unicité d'une compétence par type d'événement.

## Limites
n = 24 (IC larges : seuls des effets ≥ 0,2 seraient détectables) ; monde jouet à un mécanisme ; plusieurs itérations d'instrument sur les graines de pilotage/diagnostic (101–124) avant gel (dont le correctif d'extension) ; critère P1 exige simultanément fraction et coût ; la sélection contextuelle repose sur une propriété (saisissabilité) apprise mais dont l'espace (contextes P4) est fourni par le développeur ; D1/E1 sensibles aux paramètres (3 échecs). Les graines 201–224 deviennent diagnostiques.
