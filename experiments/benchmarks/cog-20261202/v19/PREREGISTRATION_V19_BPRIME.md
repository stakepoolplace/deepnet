# Préenregistrement V19 — B′ et ablations des prédispositions

Gelé avant exécution. Graines B′ : **701–900** (200) ; ablations : **601–660** (60). Toutes les graines antérieures sont diagnostiques. Verdicts de DEV-01, DEV-01′, DEV-01″ inchangés ; bogue d'affichage des courbes corrigé (`dev01pp/expB_curves_fix.py`, `expB-curves-fixed.txt` : les taux à 1 000 interactions rapportés étaient corrects — A1 0,29, C1 0,70, B1 0,00, Rand 0,01 ; seule la colonne 8 000 comptait les graines censurées). Code : `dev01ppp/` (copie de `dev01pp` ; ajouts : leurres, ablations, garde contre macros sans interaction, abandon de REACH non appris).

## Distinctions (§1) — six phénomènes à ne pas confondre
(1) **réduction du coût d'acquisition** (RMST, coût médian) ; (2) **augmentation du taux de maîtrise** ; (3) **extension des capacités accessibles** (effets contrôlables nouveaux, but « ouvrir ») ; (4) **composition hiérarchique** (non évaluée) ; (5) **développement cumulatif** (démonstré seulement si coût ET taux ET conservation ET non-infériorité aux contrôles) ; (6) **efficacité d'apprentissage** (hypothèse H-eff ci-dessous). 

## Expérience B′ — réutilisation (deux sous-expériences sur les mêmes graines et les mêmes fins de W1)
**B′-plain** (W2 sans leurres, réplication) et **B′-decoys** (W2 avec leurres : *fakepad* = forme du plot de W1, inerte [apparence connue, fonction différente] ; *fakeblock* = bloc saisissable de forme nouvelle qui n'allume pas [fonction partiellement similaire]).
Conditions (même état d'apprentissage W1 pour toutes les conditions d'une graine) : **C1(V0)** développement V0 + bibliothèque conservée + sélection contextuelle ; **C1(Vs)** développement Vs (historique + simplification) + bibliothèque conservée + sélection contextuelle ; **B1** bibliothèque et REACH supprimés (identique pour V0 et Vs par construction : rien n'est conservé ; **B1b** = réplique de B1 avec une autre graine d'aléa, pour estimer le bruit) ; **Rand** macros aléatoires en même nombre que la bibliothèque V0 ; **P** compétences correctes avec domaines (plafond privilégié). Compétences « non pertinentes » : non implémentées (aucune compétence valide hors sujet dans ce monde) ; approchées par Rand.
Dimensionnement : en DEV-01″ (n = 90) l'erreur type d'une différence appariée de fractions était ≈ 0,067 ; n = 200 donne ≈ 0,045 : détection (IC > 0) d'un effet ≥ 0,09–0,13 ; une marge de non-infériorité de 0,10 est vérifiable si l'effet attendu est ≈ +0,08 (borne basse ≈ −0,01).

### Critères historiques (réplication ; B′-plain ; pour C1(V0) et C1(Vs))
B-P1 X − B1 ≥ +0,10 (IC > 0) en fraction maîtrisée ET RMST ≤ 0,7 × B1 ; B-P2 idem contre Rand (≥ +0,10 ; RMST ≤ 0,8) ; B-P3 conditionnel (graines avec compétence d'allumage acquise) ≥ +0,20 (IC > 0) ; B-P4 non-infériorité (≥ −0,05, borne basse ≥ −0,12) ; B-P5 conservation de W1 ≥ 0,8 ; validité P ≥ 0,90.
### Hypothèse distincte « efficacité d'apprentissage » (H-eff ; **ne modifie aucun verdict antérieur**)
Pour X ∈ {C1(V0), C1(Vs)} : RMST(X) ≤ 0,7 × RMST(B1) **et** non-infériorité du taux de maîtrise (borne basse de X − B1 ≥ −0,10) ; idem contre Rand (RMST ≤ 0,8, non-infériorité −0,10).
### Interaction
Interaction simplification × réutilisation = (C1(Vs) − B1) − (C1(V0) − B1), rapportée avec IC (aucun seuil).
### Leurres (B′-decoys) — généralisation des domaines
Fausse généralisation = un leurre figure dans le domaine appris de la compétence d'allumage ; couverture = bloc et plot corrects dans le domaine ; seuils : fausse généralisation ≤ 0,15 **et** couverture ≥ 0,70 (parmi les compétences d'allumage existantes). Hypothèse rapportée : l'avantage de C1 sur B1 est plus faible avec leurres qu'en B′-plain. Une extension systématique du domaine ne vaut pas généralisation.
### Mesures rapportées sans seuil
Disponibilité des compétences utiles ; courbes de maîtrise selon le budget (≤ b et non censuré) ; coût total (acquisition en W1 + W2, graines avec compétence ; développement complet 8 000 + W2 et nombre de transferts de rentabilité) ; coût computationnel (s) ; conservation des anciennes compétences ; résultats Rand ; effets contrôlables en W2 ; « ouvrir le portail » (exploratoire).

## Ablations des prédispositions (séparées de B′ ; 60 graines ; développement W1 seulement, 8 000 interactions)
Conditions × développement (V0, Vs) : **full** (contrôle) ; **no_contact** (tout allumage compte comme « causé » : plus d'attribution par contact au relâchement) ; **abs_coords** (REACH apprend sur (main, cible) absolues au lieu du déplacement relatif signé) ; **nopref** (cible de REACH choisie au hasard parmi les entités de la forme) ; **random_start** (main de départ aléatoire) ; **ctx_action_only** (contrôlabilité avec le seul contexte « action »). Mesures : REACH acquis ; saisie acquise ; allumage **utile** ; rappel de la détection de contrôlabilité (instrument). Critère de « dépendance » : borne haute de la différence appariée avec full ≤ −0,15 sur REACH, saisie ou allumage utile. Rapporté tel quel, sans corriger les prédispositions.
Pilotage (8 graines 650–657, diagnostique) : *abs_coords* REACH 0,25 contre 1,00 (dépendance forte attendue) ; *nopref* allumage utile 0,00 (Vs) ; *B′-decoys* : C1 et C1(Vs) nettement sous B1 (cause identifiée en diagnostic : la règle de domaine « restreindre aux formes connues présentes » est piégée par le leurre de forme connue ; **à mesurer, non à corriger dans B′**).

## Bilan de V19 et cascade
Produit après B′ (`BILAN_V19.md`). La composition (cascade à trois niveaux, ablation des compétences intermédiaires) n'est lancée que si C1 satisfait B-P1…B-P5 en B′-plain **et** les critères de domaine en B′-decoys ; sinon V19 reste référence expérimentale. Aucun seuil modifié a posteriori.
