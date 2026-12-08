# CONS-UNIT2 v2 — reconstruction de l'instrument et contrôle de validité — 2026-12-07
Directive « V21 — Première validation expérimentale de HCMT… », §12. Suite de `PREPARATION_V21_CONSUNIT2.md` (v1 : validité de CT non satisfaite ; conservé tel quel). Le verdict de CONS-UNIT (`REPORT_V21_CONSUNIT.md`, **non informatif**) est conservé.

## 1. Instrument (`fr.rcrn.icl.Seg10`, nouveau fichier ; Seg05–Seg09 non modifiés)
Monde changé **W″**, plus exigeant que W′ (Seg09) ; 8 motifs affectés sur 12, 4 non affectés :
| Type | W′ (v1) | W″ (v2) |
|---|---|---|
| (a) invalide | 1 motif (N1, N2 chevauchant cA) | identique |
| (b) subdiviser | 1 motif | identique |
| (c) fusionner | 1 idiome | **2 idiomes** (4 motifs), effets non décomposables |
| (d) contexte | 1 motif, 2 classes | **2 motifs**, **3 classes de contexte** (3 effets distincts par motif) |
- Conserver les anciennes unités crée une difficulté fonctionnelle observable : la bibliothèque de base, même avec des effets réajustés symboliquement, échoue sur a–d (contrôle 8 : par ex. lex 31 : 24, 92, 0, 0 / 300 ; « aucun » 300/300), alors que la bibliothèque oracle de W″ résout exactement tous les types (contrôle 7).
- **Données non réduites** : densité d'événements à l'entraînement inchangée (50 %, comme v1). Plusieurs budgets d'adaptation identiques entre conditions (300, 900, 2 700).
- Conditions **K0–K4** (et K4f), nommées ainsi pour ne pas être confondues avec les partitions réservées C1–C4 : voir `PREREGISTRATION_V21_CONSUNIT2_V2.md`.
- Mesures : exactitude par type, unités affectées (correctes/abandonnées/fausses actives), conservation des non affectées, coûts de réadaptation (maj. jusqu'à 0,90, courbes), de représentation (unités actives, dérive des vecteurs non affectés), de composition (applications de l'opérateur par flux), de l'opérateur (dérive), de réorganisation (opérations, requêtes), réparation structurelle, détection.

## 2. Contrôles techniques : 16/16 sur 3 lexiques (31, 37, 41)
`consunit2/v2/selftest-seg10-lex{31,37,41}.txt` : déterminisme ; équivalence au monde de base sans changement (400/400) ; vérité du générateur (5 × 300) ; événement unique ; changements non triviaux (≥ 30 % par type) ; deux idiomes et deux classes de contexte injectés ; flux ambigus rejetés < 1 % ; structure ; résolubilité symbolique exacte ; échec de l'ancienne bibliothèque réajustée ; partition affectées/non affectées ; opérateur figé et plasticité restreinte vérifiés ; absence de fuite (oracle scellé) ; 6 conditions exécutées avec courbes et coûts ; oracle installé en K4 ; dérive nulle de l'opérateur en K1.

## 3. Contrôle de validité (critères fixés AVANT exécution : `consunit2/v2/CRITERES_VALIDITE.md`)
Lexiques 31, 37, 41 ; initialisation 1 ; construction 3 000 maj. ; K0, K1, K4, K4f jusqu'à 2 700 maj. ; ≈ 20 min murales (2 processus). Synthèse : `consunit2/v2/validite_v2.txt` ; journaux `consunit2/v2/validite_lex*.log`.

Exactitude a / b / c / d / aucun :
| B | K0 (31 ; 37 ; 41) | K4 (31 ; 37 ; 41) |
|---|---|---|
| 300 | 0,46 0,69 0,72 0,47 0,89 ; 0,66 0,64 0,78 0,56 0,94 ; 0,58 0,57 0,76 0,58 0,90 | ≥ 0,93 partout |
| 900 | 0,62 0,81 0,86 0,63 0,96 ; 0,93 0,78 0,89 0,66 0,97 ; 0,65 0,77 0,83 0,79 0,94 | ≥ 0,98 partout |
| 2 700 | 0,78 0,94 0,92 0,82 0,98 ; 0,97 0,87 0,94 0,81 0,98 ; 0,80 0,93 0,92 0,90 0,98 | ≥ 0,98 partout |

| Type | V1 résolubilité (K4 ≥ 0,95, B ≥ 900) | V2 écart K4 − K0 ≥ 0,10 (≥ 2/3) | V3 coût (maj. jusqu'à 0,90 : K4 / K0) | Verdict |
|---|---|---|---|---|
| a invalide | oui | 900 : +0,38/+0,07/+0,35 ; 2 700 : +0,22/+0,03/+0,20 | 150–300 / 750–>2 700 | **informatif** (écart à 900 et 2 700) |
| b subdiviser | oui | 900 : +0,19/+0,22/+0,23 ; 2 700 : +0,06/+0,12/+0,07 (non) | 150 / 1 800–2 550 | **informatif** (écart à 900 ; coût) |
| c fusionner | oui | 900 : +0,14/+0,11/+0,17 ; 2 700 : +0,08/+0,06/+0,08 (non) | 150 / 1 500–1 950 | **informatif** (écart à 900 ; coût) |
| d contexte | oui | 900 : +0,35/+0,33/+0,21 ; 2 700 : +0,16/+0,18/+0,10 | 150–300 / 2 700–>2 700 | **informatif** (écart à 900 et 2 700) |
- V4 (K0 « aucun » ≥ 0,90) : satisfait à 900 et 2 700 ; non satisfait à 300 (lex 31 : 0,89), budget 300 non retenu.
- **Instrument valide : 4/4 types informatifs** (critère : ≥ 2).
- Note : le script exigeait V4 à tous les budgets pour le critère « coût », ce qui le rend faux pour les 4 types (à cause de B = 300) ; le verdict repose sur l'écart et ne change pas. V3 est satisfait pour les 4 types (rapport ≥ 5×).
- **Lecture** : l'adaptation complète (K0) finit par réduire l'écart pour b et c (opérateur qui absorbe la subdivision et les idiomes, comme en v1), mais à un coût en mises à jour 5 à plus de 15 fois plus élevé que la structure correcte (maj. jusqu’à 0,90) ; a et d restent nettement sous l'oracle à 2 700. L'opérateur figé (K1) plafonne à 0,41–0,70 sur a–d et dégrade « aucun » (0,88–0,92).
- **Diagnostic K4f** (oracle + opérateur figé, unités nouvelles seules) : résout a et b mais pas toujours d ni c (lex 37 : b 0,36, d 0,45 ; lex 41 : c 0,47, d 0,62). Avec l'opérateur figé, des unités nouvelles ne s'apprennent pas toujours : limite pour l'interprétation de K2.

## 4. Décision
Validité satisfaite → `PREREGISTRATION_V21_CONSUNIT2_V2.md` **gelé** (empreintes `consunit2/v2/freeze-consunit2v2.txt`) ; pilote décrit (3 lexiques neufs × 2 initialisations × K0–K4f × 3 budgets), **non lancé**. Aucune campagne. Lexiques 31/37/41 désormais diagnostiques.

## 5. Limites
Révision symbolique ; un générateur ; validité sur 1 initialisation × 3 lexiques ; K4f non résoluble partout ; les coûts de réorganisation (requêtes) et d'adaptation (mises à jour) ne sont pas convertis dans une unité commune.
