# Langage relationnel minimal L1 et induction minimale — spécification (v17, 2 décembre 2026)

Code : `lang/world.py` (perception, traces), `lang/lang.py` (langage, sémantique exécutable, induction). Conçu et réglé **uniquement sur les environnements de développement** (indices 0–5). Gel avant évaluation : voir `PREREGISTRATION_V17.md`.

## 1. Principe de séparation
- **Primitives fournies par le développeur (P)** : perception générique, comparaison de valeurs, ordre, mémoire d'événements, conjonction, quantification existentielle, registre mémoire, appel de concept appris. Aucune ne mentionne clé, porte, main, jeton, interrupteur, barre de progression ou couleur.
- **Connaissances à découvrir (C)** : quels attributs portent la relation, quelles classes d'objets sont actrices/cibles (constantes induites), quelles conditions, quel état latent, quels contre-exemples.

## 2. Perception (P)
Composantes connexes du fond (8-voisinage), attributs : `col`, `shp` (masque exact), `w`, `h`, `n` (pixels), `x`, `y`, plus quatre **invariants géométriques génériques** `shpn` (motif normalisé à l'échelle entière), `shpr` (motif à rotation et échelle près), `ori` (orientation relative), `sz` (échelle). Rangées ≥ 60 ignorées (jauge de budget, qui change à chaque action). Identité d'entité = position (cellule 4 px) ; un état est un ensemble d'entités. Un événement = (état avant, clic sur une entité, état après).
Les invariants sont une extension **de perception**, séparée de l'extension relationnelle par les conditions L0i (invariants seuls) et L1r (relations seules).

## 3. Langage (sémantique exécutable)
Cible : `R(X)` = « l'entité cliquée X change localement ». Une hypothèse est une règle `R(X) <= corps`, conjonction de littéraux sur X et un Y existentiel (Y ≠ X). Sémantique : le corps est vrai ssi ∃Y tel que tous les littéraux sont vrais ; chaque règle porte deux probabilités de feuille (corps vrai/faux, Laplace ½).

| Littéral | L0 (langage actuel) | L1 | Bits |
|---|---|---|---|
| `cX(a,v)`, `cY(a,v)` : constante sur X ou Y | oui (a ∈ col, shp, w, h) | oui, tous attributs | 7 |
| `tX(a,s)`, `tY(a,s)` : seuil sur x ou y | non | oui | 7 |
| `Resp(Y)` : Y a déjà répondu dans la vie | oui | oui | 3 |
| `eq(a,b)` : X.a = Y.b ; `neq(a)` ; `lt(a)` | **non** | oui | 6 ; 4,5 ; 4,5 |
| `NotResp`, `Last`, `Chg1`, `Seen`, `NotSeen` | non | oui | 3 |
| `regEq(Pi,Sigma,a)` : registre latent | non | oui | 9 |
| `Concept(i)` : relation de paires acquise | non | oui (L1-C) | 4 |

**Registre latent** : état hypothétique « dernière entité cliquée satisfaisant Pi », vidé par un clic sur Sigma ; Pi et Sigma sont des constantes induites ; `regEq(a)` : registre non vide et X.a = registre.a. C'est une **hypothèse sur l'état courant** (le registre est recalculé depuis l'historique) distincte de la règle, qui est la connaissance persistante sur la dynamique. La notion de main n'est jamais fournie ; un registre n'est retenu que s'il réduit la longueur de description.

## 4. Mécanisme d'induction (architecture minimale retenue)
Comparaison des approches : l'anti-unification (v12) est contrainte par le langage plat ; l'induction de programmes et la synthèse sont trop larges pour un budget fixé ; on retient **recherche compositionnelle descendante en faisceau + sélection par longueur de description (MDL)**, avec **séparer-et-conquérir** pour traiter plusieurs sous-mécanismes. Quatre propriétés demandées :
- plusieurs hypothèses : 8 meilleures hypothèses d'extensions distinctes par étage, posterior ∝ 2^−MDL, prédiction = moyenne bayésienne (incertitude préservée) ;
- abstraction des identités : les littéraux `eq`/`neq`/`lt` comparent des propriétés, pas des instances ;
- conditions : ajout de littéraux (spécialisation) jusqu'à profondeur 3, retrait par MDL (un littéral inutile coûte des bits) ;
- contre-exemples/révision : le MDL pénalise les exceptions ; l'étage suivant s'applique aux exemples non couverts.
**Budgets fixés a priori** : `EVAL_BUDGET = 12000` évaluations de corps par induction (4000 par étage, 3 étages), faisceau 10, profondeur 3, 8 hypothèses retenues. Complexité = somme des bits des littéraux. Seules les règles dont le corps prédit une réponse plus fréquente sont retenues.

## 5. Composition et réutilisation de concepts (L1-C)
Une règle acquise est abstraite en **squelette** (`abstract_skeleton`) : on conserve la structure relationnelle (`eq/neq/lt` avec attributs, littéraux temporels) et on remplace constantes et paramètres de registre par des fentes liées par les données du nouvel environnement (`instantiate`). La réutilisation consiste à évaluer **en premier** les instanciations des squelettes de la bibliothèque, comme graines du faisceau, sous le même budget. Une réutilisation effective exige que la graine apparaisse dans la règle finale ; une composition exige qu'un squelette ou concept acquis soit un **composant** d'une règle d'un autre type de mécanisme (voir LANG-08), avec contrôle sans bibliothèque et contrôle à recherche élargie.
