# Audit de la représentation des plans, de la confiance et de la mémoire des expériences (avant v16) — 2 décembre 2026
Sources : `ConceptMemory.java` (v15), traces `v15/diag`, `v15/diag2`, `v15/AUDIT_REVISION.md`.
| Objet | État dans v15 | Conséquence mesurée |
|---|---|---|
| **Plan** | deux clics (acteur puis cible) tirés d'un schéma ; aucune prémisse explicite ; seule la file de plan existe ; la règle « une paire par vie » est un ensemble `triedPairs` | impossible d'attribuer un échec (A silencieux ? B muet ? contexte ?) ; 63 % des plans visent des carrés de progression de l'interface |
| **Observation de réponse** | « réponse » = n'importe quel changement de pixels | un clic raté qui vide la main ou fait baisser la jauge est une « réponse » |
| **Confiance** | (ok, échecs) d'un schéma recalculé sur le journal ; négatifs vacuels comptés ok ; tous les objets ayant répondu sont « enablers » | confiance qui monte dans 77 % des échecs de plan |
| **Identité d'objet** | appariement par attributs d'apparence (classe) ; aucune notion d'instance ni de profil de comportement | copie de la clé dans l'emplacement de main = même classe qu'une clé ; interface traitée comme objet de jeu |
| **Mémoire des expériences** | journal d'événements (premiers clics) + schémas ; mémoire des plans vidée à chaque vie ; aucune trace de contexte, de résultat attendu/observé, d'hypothèses contredites | 64 % de reprises après échec ; 83 % des actions dans des vies perdues |
| **Révision** | rescoring du journal ; abandon d'un schéma si échecs > ok + 1 | 3 schémas abandonnés sur 5 428 échecs de plan |
Réinitialisation de l'environnement ≠ réinitialisation des connaissances : le moteur appelle `resetLife()` à chaque perte de vie ; v15 y vide l'état de plan, ce qui efface en réalité l'expérience des tentatives. v16 sépare : état de vie (objets ayant répondu, dernier clic) réinitialisé ; connaissances (schémas, profils, liaisons si M) conservées.
