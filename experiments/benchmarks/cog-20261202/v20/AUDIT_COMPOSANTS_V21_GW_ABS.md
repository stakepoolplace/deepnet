# Audit des composants Java réutilisables — GW, abstraction, consolidation (2026-12-06)

| Besoin | Composant existant | Réutilisation | Écart / nouveau |
|---|---|---|---|
| Attention multi-têtes, FF, LN, Embedding, Adam, clip | `fr.rcrn.attention.ContextualAttention`, `neural.*`, `neural.ad.*` | utilisés tels quels | — |
| Blocs Transformer, encodeur, pooling à requêtes apprises (`Pool`), FiLM (`Trans`), échanges (`Exch`) | `RelMem.Blk/Enc/Pool/Trans/Exch` | `Blk`, `Enc` réutilisés (spécialistes G*, DNet) ; `Pool` ≈ `GlobalWorkspace.Proposer` (dupliqué à dessein : paramètres indépendants) | — |
| Écriture compétitive/diffusion/persistance, routeur, interventions | **absent** | — | `GlobalWorkspace` (nouveau, générique, indépendant de la tâche) |
| Réflexion continue (Soft Thinking, COCONUT, PAUSE) | `LatentReasoning`, `LatTransformer`, `CNet3Lat` | à brancher sur l'état du workspace (non fait) | état de workspace comme état réinjecté : à concevoir |
| Rejeu | `Replay` (étiquettes seulement) | conservé tel quel (REP-01) | `ReplayDistill` (logits/état figés, 3 stratégies, coûts) |
| EWC / Online EWC | `Consolidation`, `RelEwc` | optionnels, non combinés | R4 non lancé |
| Greffes causales à donneurs stricts | `RelMem.transplant` | schéma repris dans `Gw01.swap` | adaptée aux propositions du workspace |
| Compression / regroupement | `RelComp2.CNet`, `RelComp4.CNet3` (pooling appris sans frontières fournies) | point de départ des unités de niveau 1 | porte de fermeture apprise, perte de conséquence : à écrire (ABS-01) |
| Mémoire épisodique indexable | aucune | `ReplayDistill` stocke entrée+cible+cellule | index/récupération contextuelle pendant l'inférence : non implémenté |
Divergence connue : `LatTransformer` (V20) vs réseaux V21 — voir `AUDIT_RAISONNEMENT_CONTINU_V21.md`.
