# V21 — Audit du dépôt : code de raisonnement continu (explication de la divergence)

## Constat
**Existant en V20** (code, tests, pilote — tout est dans `src/main/java/fr/rcrn/icl/`) :
- `LatTransformer.java` : copie instrumentée du `SequenceTransformer` (mêmes paramètres, mêmes noms) avec accès aux logits **et** aux états cachés, entrée continue `forwardEmb`, `softEmbed` (Soft Thinking : softmax tronquée top-n + température, Σ p_k E[k]), `coconut(prefix, n)` (réinjection de l'état caché), `softThinking(prefix, n, topN, τ)`.
- `LatValidation.java` : 11 contrôles techniques (`validation-lat-transformer.txt` : équivalence avec le SequenceTransformer, gradients à travers 2 étapes latentes = différences finies, causalité, stabilité sur 8 étapes…).
- `RelLat.java` : pilote latent T0 (direct) / T3 (COCONUT de bout en bout, sans curriculum) / T4 (jetons de pause) sur la configuration RelFact F3 (`lat/`, `REPORT_V20_RB_DIAG.md` : « sans intérêt », 1 graine, **sous l'ancien réglage d'optimisation lot 8 / lr 2e-3** — voir `ERRATUM_V20_OPTIMISATION.md` : ni réfutation ni confirmation).
- Documents : `STUDY_LAT01.md`, `AUDIT_SEQTRANSFORMER_LAT01.md`, `PROPOSAL_PREREGISTRATION_LAT01.md`, `PROPOSAL_LAT01_TASKS_V2.md`, `ARCHITECTURE_CONCEPTUELLE_V20.md`, `PROPOSAL_PREREGISTRATION_LATCONCEPT.md`.

## Explication de la divergence
Ma réponse « aucun code de raisonnement continu n'existe » était **inexacte et trop large** : elle visait en réalité l'*addendum V21* (interface générique, adaptation aux unités conceptuelles continues, profondeur configurable, intégration aux systèmes associatif/procédural, compatibilité EWC), qui, lui, n'existait pas. Le code V20 existait bien, mais :
1. il était **lié à une seule architecture** (`LatTransformer`, Transformer plat causal, hors de la famille `RelComp2.M` utilisée par COMP4/MEM-01) ;
2. Soft Thinking n'opérait que sur le **vocabulaire de jetons** (aucune version pour des unités conceptuelles continues, que l'addendum demande de distinguer de l'algorithme original) ;
3. aucune **interface générique** : pas de configuration de profondeur (0, 1, 2, 4), pas de désactivation garantie par équivalence, pas d'usage dans CNet, dans les systèmes associatif/procédural ou dans leurs échanges ;
4. pas de test de compatibilité avec `Consolidation` (EWC), la sauvegarde/restauration ou l'interface zRelation/zOperation ;
5. le pilote T0/T3/T4 était un diagnostic isolé (non un instrument qui exige du calcul séquentiel) ; COCONUT avec curriculum et Soft Thinking à l'inférence n'étaient pas implémentés.
Il n'y a donc **pas** de code V20 « perdu » : c'est un défaut de formulation de ma part, corrigé ici. Aucun résultat historique n'est modifié.

## Réutilisation (plutôt que réimplémentation)
`LatTransformer` (inchangé) est réutilisé tel quel pour le Transformer plat ; `LatentReasoning.softMixRows` est testé **égal** à `LatTransformer.softEmbed` ; `rollout` généralise `coconut`/`softThinking` (plan [LATENT | TOKEN], jetons intermédiaires supervisés, curriculum, intervention causale) ; `RelComp4.CNet3` est rendue non finale pour `CNet3Lat` (tours latents supplémentaires réutilisant les poids du dernier tour) ; `Consolidation` et `RelEwc.fdata` servent aux tests de compatibilité EWC.
