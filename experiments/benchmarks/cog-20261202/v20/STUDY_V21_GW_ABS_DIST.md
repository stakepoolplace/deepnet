# Étude préalable V21 — Global Latent Workspace, abstraction récursive, consolidation fonctionnelle (2026-12-06)

Chaque source est qualifiée : **démontré** (résultat mesuré dans le texte lu) / **proposé** (conceptuel) / **extrapolation** (la nôtre). Couverture de lecture indiquée honnêtement ; les PDF n'ont pas été lisibles par l'outil (octets bruts), seules les versions HTML/PMC l'ont été, souvent tronquées ; les parties non lues ne sont pas exploitées.

## 1. Goyal et al., Shared Global Workspace (arXiv 2103.01197 v2, ICLR 2022)
Lu : résumé + HTML jusqu'au début de §4 (≈ 40 % du texte). Non lus : fin de §4, annexes (hyperparamètres, tables bouncing balls/MultiMNIST/Atari : chiffres non repris).
- **Mécanisme (démontré, équations lues)** : n_m slots de mémoire M ; écriture = attention où Q̃ = M W̃^q, K/V = états des spécialistes R ; `M ← softmax(Q̃(RW̃^e)ᵀ/√d_e)·RW̃^v` (soft) ou top-k des scores pré-softmax (hybride) ; applicable plusieurs fois ; diffusion : chaque spécialiste interroge les slots, mise à jour résiduelle `h_k ← h_k + Σ_j s_kj v̂_j` ; persistance de M d'une étape/couche à l'autre ; nombre de slots ≪ spécialistes (complexité linéaire revendiquée, non mesurée).
- **Résultats lus** : CATER Top-1 : TR 70,83 ± 0,44 ; TR+HSW 71,07 ± 0,04 ; TR+SSW 71,33 ± 0,34 → gain 0,2–0,5 pt ≈ écart-type. Triangles/Sort-of-CLEVR : convergence plus rapide (figures, sans chiffres lus).
- **Limites** : petites échelles ; spécialisation/compositionnalité montrées surtout qualitativement ; aucune intervention causale sur la collaboration ; sensibilité au nombre de slots rapportée seulement via un résumé non vérifié.
- **Pour nous** : fournit write/broadcast/persistance. Ne démontre pas que des modules *collaborent fonctionnellement* → nos interventions (§5 de l'addendum) sont nécessaires.

## 2. VanRullen & Kanai, Deep Learning and the Global Workspace Theory (arXiv 2012.10390 ; PubMed non lisible)
Lu : HTML v2 jusqu'à la fin de §6 ; conclusion/références non lues. **Article de position, aucune expérience.**
- **Proposé** : modules à espaces latents propres + espace latent global amodal appris par traduction non supervisée avec cycle-consistance ; goulot ; attention requête/clé (master key) ; copies internes ; « ignition » = boucles de traduction. Avantages = prédictions (« we predict »).
- **Pour nous** : source du terme GLW, de l'interface par traduction latente et de la cycle-consistance comme objectif *optionnel*. Aucune garantie empirique.

## 3. Recursive Neural Programs (Fisher & Rao, PNAS Nexus 2023, PMC10637337)
Lu : abstract→Results→début Discussion ; Méthodes (éq. 1–2) non lues.
- **Démontré (petits jeux : MNIST, Omniglot, Fashion-MNIST, ETH-80, qualitatif/figures)** : VAE structuré dont un vecteur z^k génère par hypernetworks un RNN d'états et un RNN de politique (transformations affines) ; récursion avec partage de poids entre niveaux ; 3–4 niveaux fixés à l'avance ; MSE meilleure que VAE convolutif (courbes, pas de valeurs lues) ; transfert de primitives.
- **Non démontré** : grammaire générale, plausibilité biologique ; pas de tableaux quantitatifs ni d'ablations lus.
- **Pour nous** : analogie pour « niveau supérieur = programme générant des sous-transformations » ; profondeur fixée (≠ découverte).

## 4. Digging Deeper (Hill et al., arXiv 2603.10084, atelier ICLR 2026)
Lu : corps §1–§6 ; annexes via résumé non vérifiable.
- **Démontré (deux niveaux seulement)** : HiSAE (SAE hiérarchique, top-k puis top-k_s conditionné par le parent) découvre des sous-concepts alignés sur une banque (ROC-AUC 0,79–0,94 ; PK2 0,80/0,79) ; Deep-HiCEM précision de tâche à ≤ 1 pt de HiCEM ; interventions parfois sans effet ou négatives.
- **Limites** : « arbitrairement profond » non testé ; alignement via banque + seuil 0,7 ; pas d'ablation ; 3 graines.
- **Pour nous** : porte parent→enfant ; démarrer à 2 niveaux est cohérent. Concepts d'images/attributs, pas trajectoires.

## 5. Sun et al., Organizing memories for generalization in CLS (Nat Neurosci 2023, PMC10400413)
Lu : abstract, Main, Results (début), légendes figs 1–3 ; Méthodes/Discussion/figs 4–5 non lues.
- **Correction** : l'hippocampe n'y est pas le « teacher » : teacher = environnement linéaire bruité ; student = néocortex ; notebook = Hopfield creux (hippocampe).
- **Démontré par analyse/simulation (modèle linéaire)** : consolider sans régulation surapprend le bruit ; Go-CLS consolide les mémoires *prévisibles* (SNR) via arrêt précoce / estimation de prévisibilité ; l'ajustement aux données d'amnésie est « pas encore concluant ».
- **Pour nous** : justification de ne pas rejouer uniquement les plus fortes erreurs (bruit) et de la sélection par prévisibilité ; modèle linéaire → extrapolation à nos réseaux.

## 6. Dark Experience Replay (Buzzega et al., arXiv 2004.07211)
Lu : HTML jusqu'au début de §4.3 ; §5 (analyse), conclusion, annexes non lues.
- **Démontré** : stocker les logits tout au long de la trajectoire (reservoir sampling), perte MSE sur logits (DER, α) ; DER++ ajoute CE sur étiquettes stockées (β) ; α=β=0,5 stables ; S-CIFAR-10 Class-IL buffer 200 : ER 44,79 ; DER 61,93 ; DER++ 64,88 (10 runs) ; limite avouée : logits biaisés si changement brutal → d'où DER++.
- **Pour nous** : cibles = constantes (détachées) ; coût de stockage des logits à compter ; obsolescence des logits (cibles figées au moment du stockage) non étudiée dans la partie lue.

## 7. Functional Abstraction Models (HAL hal-05523389) — **NON VÉRIFIÉ, NON EXPLOITÉ**
La page et le PDF ont renvoyé une page de blocage anti-robot (Anubis, « Access Denied ») ; ni titre, ni auteurs, ni contenu confirmés. Aucun mécanisme n'est repris. À vérifier par l'utilisateur (ouverture navigateur / fourniture du texte).

## Ce qui est démontré vs nos extrapolations
Démontré : écriture compétitive/diffusion dans un Transformer (gains faibles), hiérarchie de concepts à 2 niveaux (alignement), rejeu avec logits (classification d'images), régulation de la consolidation (modèle linéaire). **Extrapolations (nôtres, non démontrées)** : GLW comme coordination fonctionnelle de modules MEM-01/LAT ; réflexion à module changeant ; abstraction de *trajectoires* en unités réutilisables avec préservation fonctionnelle ; compression récursive apprise de transformations ; distillation de représentations intermédiaires ; rejeu prioritisé par erreur + diversité ; combinaison avec nos résultats négatifs (MEM-01 sans signal, LAT-HOP : seul CUR/DISC).
