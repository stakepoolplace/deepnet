# Rapport V19 — DEV-01 (découverte, reproduction, réutilisation de compétences)

Préenregistrement `PREREGISTRATION_V19_DEV01.md` (hachages `freeze-v19-dev01.txt`) ; 24 graines (101–124) ; sortie `dev01-analysis.txt`. Monde minimal synthétique (DevGrid) ; aucune donnée cogd, ARC ou réservée n'a été utilisée.

## Verdict
**Instruments valides ; H1 atteinte ; H2 atteinte ; H3 non atteinte, avec transfert négatif.** Les deux premières capacités (découverte d'effets contrôlables sans but, reproduction volontaire sous forme de compétences) sont obtenues dans ce monde ; la troisième (une compétence acquise facilite une acquisition ultérieure) ne l'est pas : à budget égal, C maîtrise le but W2 dans 21 % des graines contre 83 % pour le même agent sans bibliothèque (Cnolib) et 75 % pour une bibliothèque de macros aléatoires (Crand).

| Mesure | Résultat | Seuil | Verdict |
|---|---|---|---|
| Validité : plafond P maîtrise W2 | 100 % (24/24), sonde 1,00 ; A, B ≈ 0,06 | ≥ 90 % | atteint |
| H1 rappel/faux contrôlables (C) | 0,85 (tp 142/ fn 25) ; 0,00 (fp 0/48) | ≥ 0,75 ; ≤ 0,20 | atteint (A, B : rappel 0,37) |
| H2 REACH / saisie acquis (C) | 100 % / 100 % ; « allumer un plot » 62,5 % ; sonde W1 0,583 [0,412 ; 0,748] | ≥ 75 % ; sonde ≥ 0,5 | atteint (A, B : 0,04) |
| H3 C − Cnolib (fraction maîtrisée) | −0,625 [−0,833 ; −0,375] ; coût médian 12 000 contre 2 036 | ≥ +0,20 ; ratio ≤ 0,6 | non atteint (inverse) |
| H3 C − Crand | −0,542 [−0,750 ; −0,292] | ≥ +0,20 | non atteint (inverse) |
| H3 C − B | +0,208 [0,042 ; 0,375] | ≥ +0,30 | non atteint |
| D − C (exploratoire) | +0,042 [−0,167 ; 0,250] | — | pas de différence |
| But « ouvrir le portail » (exploratoire) | C 0,07 ; Cnolib 0,23 ; P 0,79 | — | non maîtrisé par les agents autonomes |

## Lecture
1. **DEV-01a** : la distinction contrôlable/spontané fonctionne (aucun faux contrôlable sur lampe/horloge ; 1 sur 48 pour D) ; l'exploration aléatoire seule (A, B) ne détecte que 37 % des effets contrôlables, car les événements contrôlables rares (saisie, portage, allumage) exigent des états que le hasard n'atteint pas : les compétences élargissent les phénomènes accessibles (Adolph & Hoch, au sens opérationnel).
2. **DEV-01b** : REACH (apprentissage par essais, ≈ 450–700 interactions) et la compétence de saisie sont acquis dans toutes les graines, vérifiés en situations indépendantes (≥ 4/5) ; la composition « saisir puis porter puis lâcher » (allumage) est acquise dans 62,5 % des graines (79 % pour D) en 8 000 interactions. B (mémoire de trajectoires rejouées) ne reproduit rien dans des situations inédites : la différence C − B en sonde W1 (0,58 contre 0,04) isole le gain de la compétence par rapport à la mémoire.
3. **DEV-01c** : la bibliothèque n'accélère pas l'acquisition ; elle la ralentit. Aucune interprétation « cumulative » n'est donc permise à ce stade.

## Diagnostic post-hoc (non préenregistré ; `posthoc-dev01.txt`)
Sur 8 graines : (a) dans 4/8 la compétence d'allumage n'existe pas à la fin de W1, donc W2 se réduit à Cnolib avec moins de temps ; (b) quand elle existe (105, 107, 108), la compétence fonctionne avec les bons arguments (succès 0,80–0,95 en instrumenté) mais son domaine appris n'est pas étendu aux formes de W2 (classes sans formes de W2 dans 105, 108) : l'agent ne l'a pas instanciée correctement pendant l'exploration ; (c) l'exploration par comptes avec priorité aux nœuds « avancés » épuise le budget dans les nœuds profonds et n'essaie pas les instances de compétences à la racine ; l'ajout de ≈ 25 instanciations à argument libre dilue la recherche ; (d) certaines compétences compilées ont des emplacements superflus (saisie à 2–3 emplacements), signe de gabarits issus de chemins contenant des actions inutiles ; (e) le dédoublonnage « une compétence par type d'événement » empêche de recompiler en W2 une compétence mieux adaptée aux nouvelles formes. Ces causes sont des **défauts de conception de l'exploration à bibliothèque**, pas une réfutation de H-arch : elles n'ont pas été corrigées (aucun seuil ni réglage modifié après observation).

## Limites
Monde jouet à un seul type de mécanisme ; compétences à ≤ 2 niveaux ; prédispositions non négligeables (P4, P5, P6, P7 : contextes de contrôlabilité, coordonnées relatives, attribution par contact, préférence pour entités inchangées) — sans elles la boucle ne fonctionne pas (constaté en pilotage, notamment l'attribution causale : les événements spontanés polluaient les compétences) ; huit itérations d'instrument sur les graines 1–8 avant gel ; pas de test de la composition à plusieurs niveaux (le but « ouvrir » n'est maîtrisé par aucun agent autonome) ; D vs C non distingués dans ce monde (peu d'événements imprévisibles à contraster).
