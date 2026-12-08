# Audit de SequenceTransformer pour LAT-01 et modifications minimales

| Besoin | SequenceTransformer actuel | Modification minimale (réalisée : `fr.rcrn.icl.LatTransformer`, copie instrumentée aux mêmes paramètres) |
|---|---|---|
| Accéder aux logits | `forward(int[])` retourne les logits [T × V] | conservé (`forwardTokens`, `Out.logits`) |
| Accéder aux états cachés | non exposés (le résultat de `lnf` n'est pas retourné) | `forwardEmb` retourne `Out.hidden` [T × d] (après LayerNorm finale) |
| Injecter un vecteur continu | non : l'entrée est toujours `tok.lookup + pos.lookup` | `forwardEmb(Mat x)` prend directement des entrées continues [T × d] ; `embedTokens`, `positionRow(p)`, `tokenRows` |
| Embeddings pondérés par probabilité | non | `softEmbed(logits, n, τ)` = Σ p_k E[k], p = softmax tronquée aux n meilleurs ; `probs` pour inspection (somme 1) |
| Réinjecter un état caché | non | `coconut(prefix, n)` : h_{T−1} + pos[T] devient l'entrée suivante, n fois |
| Masque causal | oui | conservé ; test : une entrée continue ajoutée en position T ne change aucun logit antérieur (écart 0) |
| Gradients entre étapes latentes | n/a | le ruban `Tape` enregistre toute la chaîne ; test de différences finies à travers 2 étapes (COCONUT et Soft Thinking : erreur relative 3·10⁻⁹) ; **note** : le choix des n meilleurs dans Soft Thinking est discret (pas de gradient à travers la sélection, seulement à travers le mélange) |
| Positions des nouvelles étapes | n/a | étape k ⇒ position T + k (reconstruction manuelle identique) ; `maxLen` borne le nombre d'étapes |
| Action discrète finale | `generate` glouton non restreint | argmax restreint aux actions légales sur les logits de la dernière étape (comme ICL-01a) |
| Dimensions, normes, stabilité | — | norme du mélange ≤ plus grande norme d'embedding (enveloppe convexe, vérifié) ; **écart d'échelle** : état caché (après LayerNorm) ≈ 4,0 contre embedding de jeton moyen ≈ 1,2 (rapport 3,3 sur le modèle de test) : la réinjection brute d'un état caché est hors échelle pour un modèle jamais entraîné ainsi ; 8 étapes latentes : logits finis |
Coût : sans cache clé–valeur, chaque étape latente recalcule la séquence entière (n+1 passes pour n étapes, comme COCONUT) : le coût réel doit être rapporté en passes avant et en secondes. Validation : `LatValidation` (11/11, `validation-lat-transformer.txt`). Aucun entraînement LAT-01 n'a été lancé.
