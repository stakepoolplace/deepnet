package fr.rcrn.icl;

import java.util.*;
import java.util.function.Predicate;

/**
 * V21 — ACTION-GRAMMAR-01 : instrument (PRÉPARATION ; ARCHITECTURE_V21_ACTION_GRAMMAR.md, PROTOCOL_V21_ACTGRAM01.md). Aucun modèle, aucune expérience.
 *
 * MONDE (graine de monde) : objets anonymes de NKIND genres ; NOBJ objets par scène ; état = main (objet tenu ou −1) + pour chaque objet NF traits binaires et un niveau ℓ ∈ [0, LMAX].
 * Les genres fixent les AFFORDANCES (outil, outil spécial, saisissable, patient), tirées par monde. Trois « couches de progression » L0 → L1 → L2 sur un patient, de TYPES tirés par monde
 * (permutation de DIRECT : main vide ; OUTIL : outil tenu ; ITER : outil tenu, ℓ += 1, le trait n'est posé qu'à ℓ = LMAX : condition de terminaison), chacune écrivant un trait tiré par monde
 * et exigeant le trait de la couche précédente. Actions primitives : GRASP, RELEASE, PROG0..2, JOIN (assemble x fini sur y : y.L2 = 1, consomme x.L0), UNDO (efface L1 et ℓ),
 * SHORTCUT (outil spécial : L0 et L1 en un pas ; séquences équivalentes). Les ré-applications DIRECT/OUTIL sont permises et sans effet (redondance).
 * Relations de grammaire fonctionnelle (privilégiées, diagnostics) : ordre temporel (trace), dépendance causale (lien littéral), dépendance de RESSOURCE (main), dépendance
 * fonctionnelle (ordre imposé dans TOUTES les permutations valides), nécessité, permutabilité, redondance, incompatibilité (menace), équivalence (même état final), hiérarchie (procédures).
 * PROCÉDURES (définies par but, paramétriques) : PREP(y) (L0∧L1), FIN(y) (L2 ; condition d'application y.L1 = 1), MAKE(y) = PREP;FIN, ASSEMBLE(x,y) = MAKE(x); L0(y); JOIN(x,y).
 * LANGAGE (lexiques arbitraires tirés par graine) : constructions dont l'ordre des mots diffère de l'ordre d'exécution (AFTER, BEFORE antéposé, instrument après le patient, passif),
 * relatives (références par propriété, longue distance), but (MAKE), procédures, questions non temporelles (IS). Références résolues dans l'état INITIAL.
 * CONTRÔLE « dépendances détruites » (destroyed = true) : aucune précondition ; chaque (action, genres des arguments) a un effet fixe et indépendant de l'état.
 * Informations privilégiées (jamais fournies au modèle dans les conditions autonomes) : types de couches, traits, affordances, liens, arbres, sémantique des instructions.
 */
public final class ActWorld {
    public static final int NF = 3, LMAX = 3, NKIND = 8, NOBJ = 4, NA = 8, MAXD = 16;
    public static final int GRASP = 0, RELEASE = 1, PROG0 = 2, PROG1 = 3, PROG2 = 4, JOIN = 5, UNDO = 6, SHORT = 7;
    public static final String[] ANAME = { "GRASP", "RELEASE", "PROG0", "PROG1", "PROG2", "JOIN", "UNDO", "SHORTCUT" };
    public static final int T_DIRECT = 0, T_TOOL = 1, T_ITER = 2;
    public static final String[] TNAME = { "DIRECT", "OUTIL", "ITER" };

    public final long seed; public final boolean destroyed;
    public final int[] layerType = { T_DIRECT, T_TOOL, T_ITER }, layerFeat = { 0, 1, 2 };
    public final boolean[] graspable = new boolean[NKIND], tool = new boolean[NKIND], special = new boolean[NKIND], patient = new boolean[NKIND];
    /** (couche, genre patient) retenus hors de TRAIN : nouveaux objets */
    public final int[] holdKind = new int[3];
    /** verbes (types d'action) dont le PASSIF est retenu hors de TRAIN : nouvelles compositions */
    public final int[] holdPassive = new int[2];
    public final int[] kindTok = new int[NKIND], actTok = new int[NA];
    final int[][] dEff; // contrôle détruit : effet fixe (rôle, trait, valeur) par (action, genre0, genre1)

    public ActWorld(long seed, boolean destroyed) {
        this.seed = seed; this.destroyed = destroyed; Random r = new Random(seed * 1_000_003L + 17);
        shuffle(layerType, r); shuffle(layerFeat, r);
        int[] k = new int[NKIND]; for (int i = 0; i < NKIND; i++) k[i] = i; shuffle(k, r);
        tool[k[0]] = tool[k[1]] = true; special[k[2]] = true; for (int i = 3; i < NKIND; i++) patient[k[i]] = true;
        graspable[k[0]] = graspable[k[1]] = graspable[k[2]] = graspable[k[3]] = true;
        int off = r.nextInt(5); for (int l = 0; l < 3; l++) holdKind[l] = k[3 + (off + l) % 5];
        int[] vb = { PROG0, PROG1, PROG2, JOIN }; shuffle(vb, r); holdPassive[0] = vb[0]; holdPassive[1] = vb[1];
        for (int i = 0; i < NKIND; i++) kindTok[i] = i; shuffle(kindTok, r); for (int i = 0; i < NA; i++) actTok[i] = i; shuffle(actTok, r);
        dEff = new int[NA * NKIND * (NKIND + 1)][]; Random rd = new Random(seed * 31 + 99);
        for (int i = 0; i < dEff.length; i++) dEff[i] = new int[] { rd.nextInt(2), rd.nextInt(NF), rd.nextInt(2) };
    }
    static void shuffle(int[] a, Random r) { for (int i = a.length - 1; i > 0; i--) { int j = r.nextInt(i + 1), t = a[i]; a[i] = a[j]; a[j] = t; } }

    // ------------------------------------------------------------------ état, actions
    /** état : s[0] = objet tenu (−1 sinon) ; s[1+o] = masque des traits ; s[1+NOBJ+o] = niveau */
    public static int feat(int[] s, int o, int j) { return (s[1 + o] >> j) & 1; }
    public static int lvl(int[] s, int o) { return s[1 + NOBJ + o]; }
    static void setF(int[] s, int o, int j, int v) { s[1 + o] = v == 1 ? s[1 + o] | (1 << j) : s[1 + o] & ~(1 << j); }
    static void setL(int[] s, int o, int l) { s[1 + NOBJ + o] = l; }
    public static int key(int[] s) { int k = s[0] + 1; for (int o = 0; o < NOBJ; o++) k = (k << 3) | s[1 + o]; for (int o = 0; o < NOBJ; o++) k = (k << 2) | s[1 + NOBJ + o]; return k; }
    public static int[] blank() { int[] s = new int[1 + 2 * NOBJ]; s[0] = -1; return s; }

    public record GA(int type, int a0, int a1) { public String toString() { return ANAME[type] + "(" + a0 + (a1 >= 0 ? "," + a1 : "") + ")"; } }
    public int arity(int type) { if (type == GRASP || type == RELEASE || type == UNDO) return 1; if (type >= PROG0 && type <= PROG2) return layerType[type - PROG0] == T_DIRECT ? 1 : 2; return 2; }
    /** patient d'une action (objet dont les traits changent), −1 sinon */
    public int patientOf(GA g) { if (g.type == GRASP || g.type == RELEASE) return -1; return arity(g.type) == 1 ? g.a0 : g.a1; }
    public static final class Scene { public final int[] kind; public Scene(int[] k) { kind = k.clone(); } }
    public List<GA> grounds(Scene sc) { List<GA> l = new ArrayList<>(); for (int t = 0; t < NA; t++) for (int x = 0; x < NOBJ; x++) if (arity(t) == 1) l.add(new GA(t, x, -1)); else for (int y = 0; y < NOBJ; y++) if (y != x) l.add(new GA(t, x, y)); return l; }

    /** transition ; null = action infaisable dans cet état */
    public int[] step(Scene sc, int[] s, GA g) {
        int[] n = s.clone(); int x = g.a0, y = g.a1; int[] K = sc.kind;
        if (destroyed) { if (arity(g.type) == 2 && (y < 0 || y == x)) return null; int[] e = dEff[(g.type * NKIND + K[x]) * (NKIND + 1) + (y < 0 ? NKIND : K[y])]; int o = e[0] == 1 && y >= 0 ? y : x; setF(n, o, e[1], e[2]); return n; }
        switch (g.type) {
            case GRASP: if (s[0] != -1 || !graspable[K[x]]) return null; n[0] = x; return n;
            case RELEASE: if (s[0] != x) return null; n[0] = -1; return n;
            case PROG0: case PROG1: case PROG2: { int l = g.type - PROG0, lt = layerType[l], p = lt == T_DIRECT ? x : y;
                if (lt == T_DIRECT) { if (s[0] != -1) return null; } else if (y < 0 || x == y || s[0] != x || !tool[K[x]]) return null;
                if (!patient[K[p]]) return null; if (l > 0 && feat(s, p, layerFeat[l - 1]) == 0) return null;
                if (lt == T_ITER) { if (lvl(s, p) >= LMAX) return null; int v = lvl(s, p) + 1; setL(n, p, v); if (v == LMAX) setF(n, p, layerFeat[l], 1); } else setF(n, p, layerFeat[l], 1);
                return n; }
            case JOIN: if (y < 0 || x == y || s[0] != -1 || !patient[K[x]] || !patient[K[y]] || feat(s, x, layerFeat[2]) == 0 || feat(s, y, layerFeat[0]) == 0) return null;
                setF(n, y, layerFeat[2], 1); setF(n, x, layerFeat[0], 0); return n;
            case UNDO: if (s[0] != -1 || !patient[K[x]] || feat(s, x, layerFeat[1]) == 0) return null; setF(n, x, layerFeat[1], 0); setL(n, x, 0); return n;
            case SHORT: if (y < 0 || x == y || s[0] != x || !special[K[x]] || !patient[K[y]] || feat(s, y, layerFeat[0]) == 1) return null;
                setF(n, y, layerFeat[0], 1); setF(n, y, layerFeat[1], 1); if (layerType[0] == T_ITER || layerType[1] == T_ITER) setL(n, y, LMAX); return n;
            default: return null; }
    }
    public int[] exec(Scene sc, int[] s0, List<GA> seq) { int[] s = s0; for (GA g : seq) { s = step(sc, s, g); if (s == null) return null; } return s; }
    /** littéraux de précondition (pour les liens causaux) : {genre, objet, trait, valeur} ; genre 0 = trait, 1 = main tient l'objet, 2 = main vide */
    public List<int[]> preLits(Scene sc, GA g) {
        List<int[]> l = new ArrayList<>(); if (destroyed) return l; int x = g.a0, y = g.a1;
        switch (g.type) {
            case GRASP: l.add(new int[] { 2, -1, 0, 0 }); break;
            case RELEASE: l.add(new int[] { 1, x, 0, 0 }); break;
            case PROG0: case PROG1: case PROG2: { int ly = g.type - PROG0, p = layerType[ly] == T_DIRECT ? x : y; l.add(layerType[ly] == T_DIRECT ? new int[] { 2, -1, 0, 0 } : new int[] { 1, x, 0, 0 }); if (ly > 0) l.add(new int[] { 0, p, layerFeat[ly - 1], 1 }); break; }
            case JOIN: l.add(new int[] { 2, -1, 0, 0 }); l.add(new int[] { 0, x, layerFeat[2], 1 }); l.add(new int[] { 0, y, layerFeat[0], 1 }); break;
            case UNDO: l.add(new int[] { 2, -1, 0, 0 }); l.add(new int[] { 0, x, layerFeat[1], 1 }); break;
            case SHORT: l.add(new int[] { 1, x, 0, 0 }); l.add(new int[] { 0, y, layerFeat[0], 0 }); break; }
        return l; }
    static boolean litHolds(int[] s, int[] L) { return L[0] == 0 ? feat(s, L[1], L[2]) == L[3] : L[0] == 1 ? s[0] == L[1] : s[0] == -1; }

    // ------------------------------------------------------------------ buts, planification (oracle symbolique)
    public static final class Goal { public final int[][] lits; public final boolean handEmpty;
        public Goal(int[][] lits, boolean handEmpty) { this.lits = lits; this.handEmpty = handEmpty; }
        public boolean sat(int[] s) { if (handEmpty && s[0] != -1) return false; for (int[] L : lits) if (feat(s, L[0], L[1]) != L[2]) return false; return true; } }
    /** BFS : plan le plus court vers un état satisfaisant goal ; null si inaccessible en maxD */
    public List<GA> plan(Scene sc, int[] s0, Predicate<int[]> goal, int maxD, Predicate<GA> allowed) {
        if (goal.test(s0)) return new ArrayList<>(); List<GA> G = grounds(sc); HashMap<Integer, int[]> st = new HashMap<>(); HashMap<Integer, Integer> prev = new HashMap<>(), how = new HashMap<>();
        ArrayDeque<Integer> q = new ArrayDeque<>(); int k0 = key(s0); st.put(k0, s0); q.add(k0); HashMap<Integer, Integer> dep = new HashMap<>(); dep.put(k0, 0);
        while (!q.isEmpty()) { int k = q.poll(); int[] s = st.get(k); int d = dep.get(k); if (d >= maxD) continue;
            for (int i = 0; i < G.size(); i++) { GA g = G.get(i); if (allowed != null && !allowed.test(g)) continue; int[] n = step(sc, s, g); if (n == null) continue; int kn = key(n); if (st.containsKey(kn)) continue;
                st.put(kn, n); prev.put(kn, k); how.put(kn, i); dep.put(kn, d + 1);
                if (goal.test(n)) { LinkedList<GA> p = new LinkedList<>(); int c = kn; while (c != k0) { p.addFirst(G.get(how.get(c))); c = prev.get(c); } return new ArrayList<>(p); }
                q.add(kn); } }
        return null; }
    public List<GA> plan(Scene sc, int[] s0, Goal g, Predicate<GA> allowed) { return plan(sc, s0, g::sat, MAXD, allowed); }
    /** tous les plans optimaux (longueur d), au plus cap */
    public List<List<GA>> allOptimal(Scene sc, int[] s0, Predicate<int[]> goal, int d, int cap) { return allOptimal(sc, s0, goal, d, cap, null); }
    public List<List<GA>> allOptimal(Scene sc, int[] s0, Predicate<int[]> goal, int d, int cap, Predicate<GA> allowed) {
        List<GA> G = new ArrayList<>(); for (GA g : grounds(sc)) if (allowed == null || allowed.test(g)) G.add(g);
        List<List<GA>> out = new ArrayList<>(); HashMap<Long, Boolean> memo = new HashMap<>(); dfsOpt(sc, G, s0, goal, d, new ArrayList<>(), out, cap, memo); return out; }
    private boolean canReach(Scene sc, List<GA> G, int[] s, Predicate<int[]> goal, int k, HashMap<Long, Boolean> memo) {
        if (goal.test(s)) return true; if (k == 0) return false; long mk = ((long) key(s) << 5) | k; Boolean b = memo.get(mk); if (b != null) return b;
        boolean r = false; for (GA g : G) { int[] n = step(sc, s, g); if (n != null && canReach(sc, G, n, goal, k - 1, memo)) { r = true; break; } } memo.put(mk, r); return r; }
    private void dfsOpt(Scene sc, List<GA> G, int[] s, Predicate<int[]> goal, int k, List<GA> pre, List<List<GA>> out, int cap, HashMap<Long, Boolean> memo) {
        if (out.size() >= cap) return; if (k == 0) { if (goal.test(s)) out.add(new ArrayList<>(pre)); return; } if (goal.test(s)) return;
        for (GA g : G) { int[] n = step(sc, s, g); if (n == null || !canReach(sc, G, n, goal, k - 1, memo)) continue; pre.add(g); dfsOpt(sc, G, n, goal, k - 1, pre, out, cap, memo); pre.remove(pre.size() - 1); } }

    // ------------------------------------------------------------------ analyse d'un plan : grammaire fonctionnelle (diagnostic privilégié)
    public static final class Analysis {
        public int n, validPerms; public boolean[][] precedes; public boolean[] necessary, identicalWithOther; public int[][] link; // link[j][i] : 0 aucun, 1 causal (trait), 2 ressource (main), 3 chaîne ITER
        public String toString() { return "n=" + n + " permutations_valides=" + validPerms; } }
    public Analysis analyse(Scene sc, int[] s0, List<GA> plan, Predicate<int[]> goal) {
        Analysis a = new Analysis(); int n = plan.size(); a.n = n; a.precedes = new boolean[n][n]; a.necessary = new boolean[n]; a.link = new int[n][n]; a.identicalWithOther = new boolean[n];
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (i != j && plan.get(i).equals(plan.get(j))) a.identicalWithOther[i] = true;
        List<int[]> perms = new ArrayList<>(); permute(sc, s0, plan, goal, new int[n], new boolean[n], 0, s0, perms);
        a.validPerms = perms.size();
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (i != j) { boolean all = !perms.isEmpty(); for (int[] p : perms) if (pos(p, i) > pos(p, j)) { all = false; break; } a.precedes[i][j] = all; }
        for (int i = 0; i < n; i++) { List<GA> red = new ArrayList<>(plan); red.remove(i); List<int[]> pp = new ArrayList<>(); permute(sc, s0, red, goal, new int[n - 1], new boolean[n - 1], 0, s0, pp); a.necessary[i] = pp.isEmpty(); }
        // liens dans l'ordre donné
        List<int[]> states = new ArrayList<>(); int[] s = s0; states.add(s); for (GA g : plan) { s = step(sc, s, g); states.add(s); }
        for (int j = 0; j < n; j++) { for (int[] L : preLits(sc, plan.get(j))) for (int i = j - 1; i >= 0; i--) { if (!litHolds(states.get(i), L) && litHolds(states.get(i + 1), L)) { a.link[j][i] = L[0] == 0 ? 1 : 2; break; } }
            GA g = plan.get(j); if (!destroyed && g.type >= PROG0 && g.type <= PROG2 && layerType[g.type - PROG0] == T_ITER) for (int i = j - 1; i >= 0; i--) if (plan.get(i).type == g.type && patientOf(plan.get(i)) == patientOf(g)) { if (a.link[j][i] == 0) a.link[j][i] = 3; break; } }
        return a; }
    static int pos(int[] p, int i) { for (int k = 0; k < p.length; k++) if (p[k] == i) return k; return -1; }
    private void permute(Scene sc, int[] s0, List<GA> plan, Predicate<int[]> goal, int[] cur, boolean[] used, int d, int[] s, List<int[]> out) {
        if (out.size() > 20000) return; int n = plan.size(); if (d == n) { if (goal.test(s)) out.add(cur.clone()); return; }
        for (int i = 0; i < n; i++) if (!used[i]) { int[] t = step(sc, s, plan.get(i)); if (t == null) continue; used[i] = true; cur[d] = i; permute(sc, s0, plan, goal, cur, used, d + 1, t, out); used[i] = false; } }
    /** redondance : étapes supprimables en conservant la validité (même ordre) */
    public boolean[] redundant(Scene sc, int[] s0, List<GA> seq, Predicate<int[]> goal) { boolean[] r = new boolean[seq.size()];
        for (int i = 0; i < seq.size(); i++) { List<GA> red = new ArrayList<>(seq); red.remove(i); int[] f = exec(sc, s0, red); r[i] = f != null && goal.test(f); } return r; }
    /** incompatibilités (menaces) : actions u faisables à la position k dont l'insertion invalide la suite du plan */
    public List<GA> threats(Scene sc, int[] s0, List<GA> plan, int k, Predicate<int[]> goal) { List<GA> out = new ArrayList<>(); int[] s = exec(sc, s0, plan.subList(0, k));
        for (GA u : grounds(sc)) { int[] t = step(sc, s, u); if (t == null) continue; int[] f = exec(sc, t, plan.subList(k, plan.size())); if (f == null || !goal.test(f)) out.add(u); } return out; }

    // ------------------------------------------------------------------ scènes et buts
    public enum Split { TRAIN, VAL, TEST_NEWOBJ, TEST_COMPO, TEST_LONG }
    /** scène : un outil, au moins deux patients, un quatrième objet (outil spécial, autre outil ou patient) ; dup = deux patients du même genre (références par relative) */
    public Scene scene(Random r, boolean dup) {
        List<Integer> tools = new ArrayList<>(), pats = new ArrayList<>(); int sp = -1; for (int k = 0; k < NKIND; k++) { if (tool[k]) tools.add(k); if (patient[k]) pats.add(k); if (special[k]) sp = k; }
        int[] K = new int[NOBJ]; K[0] = tools.get(r.nextInt(2)); Collections.shuffle(pats, r); K[1] = pats.get(0); K[2] = dup ? pats.get(0) : pats.get(1);
        int c = r.nextInt(3); K[3] = c == 0 ? sp : c == 1 ? tools.get(K[0] == tools.get(0) ? 1 : 0) : pats.get(2); shuffle(K, r); return new Scene(K); }
    /** état initial : progression partielle aléatoire des patients ; les doublons diffèrent au moins par un trait */
    public int[] initial(Scene sc, Random r) {
        for (int tries = 0; tries < 100; tries++) { int[] s = blank();
            for (int o = 0; o < NOBJ; o++) if (patient[sc.kind[o]]) { int stg = r.nextInt(3); for (int l = 0; l < stg; l++) { setF(s, o, layerFeat[l], 1); if (layerType[l] == T_ITER) setL(s, o, LMAX); }
                if (stg < 3 && layerType[stg] == T_ITER && r.nextBoolean()) setL(s, o, 1); }
            if (distinguishable(sc, s)) return s; }
        throw new IllegalStateException("scène indiscernable"); }
    boolean distinguishable(Scene sc, int[] s) { for (int a = 0; a < NOBJ; a++) for (int b = a + 1; b < NOBJ; b++) if (sc.kind[a] == sc.kind[b] && s[1 + a] == s[1 + b]) return false; return true; }
    /** l'action g utilise-t-elle une combinaison (couche, genre patient) retenue ? */
    public boolean usesHoldKind(Scene sc, GA g) { if (g.type < PROG0 || g.type > PROG2) return false; int p = patientOf(g); return p >= 0 && sc.kind[p] == holdKind[g.type - PROG0]; }
    public Predicate<GA> trainAllowed(Scene sc) { return g -> !usesHoldKind(sc, g); }

    // ------------------------------------------------------------------ procédures (hiérarchie définie par but)
    public static final int PR_PREP = 0, PR_FIN = 1, PR_MAKE = 2, PR_ASSEMBLE = 3; public static final String[] PNAME = { "PREP", "FIN", "MAKE", "ASSEMBLE" };
    public int procArity(int p) { return p == PR_ASSEMBLE ? 2 : 1; }
    public static final class Node { public final String label; public final int[] args; public final List<Node> kids = new ArrayList<>(); public final List<GA> steps = new ArrayList<>();
        Node(String l, int... a) { label = l; args = a; } public List<GA> flat() { List<GA> f = new ArrayList<>(steps); for (Node k : kids) f.addAll(k.flat()); return f; }
        public int depth() { int d = 0; for (Node k : kids) d = Math.max(d, k.depth()); return d + 1; }
        public String toString() { return label + Arrays.toString(args) + (kids.isEmpty() ? steps.toString() : kids.toString()); } }
    /** but d'une étape de procédure */
    Predicate<int[]> layerGoal(int y, int l) { return s -> s[0] == -1 && feat(s, y, layerFeat[l]) == 1; }
    /** développement : arbre (feuilles = sous-plans optimaux successifs) ; null si inapplicable (condition d'application ou but inaccessible) */
    public Node expand(Scene sc, int[] s, int p, int x, int y, Predicate<GA> allowed0) {
        Predicate<GA> allowed = allowed0 == null ? ActWorld::semAux : g -> semAux(g) && allowed0.test(g);
        if (!patient[sc.kind[x]] || (p == PR_ASSEMBLE && (y < 0 || y == x || !patient[sc.kind[y]]))) return null;
        Node n = new Node(PNAME[p], p == PR_ASSEMBLE ? new int[] { x, y } : new int[] { x }); int[] cur = s;
        switch (p) {
            case PR_PREP: { for (int l = 0; l < 2; l++) { List<GA> pl = plan(sc, cur, layerGoal(x, l), MAXD, allowed); if (pl == null) return null; Node leaf = new Node("L" + l, x); leaf.steps.addAll(pl); n.kids.add(leaf); cur = exec(sc, cur, pl); }
                if (n.flat().isEmpty()) return null; return n; }
            case PR_FIN: { if (feat(cur, x, layerFeat[1]) == 0 || feat(cur, x, layerFeat[2]) == 1) return null; List<GA> pl = plan(sc, cur, layerGoal(x, 2), MAXD, allowed); if (pl == null) return null; Node leaf = new Node("L2", x); leaf.steps.addAll(pl); n.kids.add(leaf); return n; }
            case PR_MAKE: { if (feat(cur, x, layerFeat[2]) == 1) return null; Node a = feat(cur, x, layerFeat[1]) == 1 ? null : expand(sc, cur, PR_PREP, x, -1, allowed); if (a != null) { n.kids.add(a); cur = exec(sc, cur, a.flat()); }
                Node b = expand(sc, cur, PR_FIN, x, -1, allowed); if (b == null) return null; n.kids.add(b); return n; }
            case PR_ASSEMBLE: { Node a = feat(cur, x, layerFeat[2]) == 1 ? null : expand(sc, cur, PR_MAKE, x, -1, allowed); if (a != null) { n.kids.add(a); cur = exec(sc, cur, a.flat()); } else if (feat(cur, x, layerFeat[2]) == 0) return null;
                if (feat(cur, y, layerFeat[2]) == 1) return null; List<GA> pl = plan(sc, cur, layerGoal(y, 0), MAXD, allowed); if (pl == null) return null; Node l0 = new Node("L0", y); l0.steps.addAll(pl); n.kids.add(l0); cur = exec(sc, cur, pl);
                GA j = new GA(JOIN, x, y); if (step(sc, cur, j) == null) return null; Node jn = new Node("JOIN", x, y); jn.steps.add(j); n.kids.add(jn); return n; }
            default: return null; } }

    // ------------------------------------------------------------------ langage
    /** éléments lexicaux : 8 noms, 6 verbes (PROG0..2, JOIN, UNDO, SHORT), 6 adjectifs (trait × valeur), 4 noms de procédure, 13 mots fonctionnels */
    public static final int NNOUN = 8, NVERB = 6, NADJ = 6, NPROC = 4, NFUN = 13, NITEM = NNOUN + NVERB + NADJ + NPROC + NFUN, LANG_POOL = 64;
    public static final int F_THEN = 0, F_BEFORE = 1, F_AFTER = 2, F_COMMA = 3, F_WITH = 4, F_BY = 5, F_PASS = 6, F_THAT = 7, F_AND = 8, F_MAKE = 9, F_IS = 10, F_YES = 11, F_NO = 12;
    public static int itNoun(int k) { return k; } public static int itVerb(int t) { return NNOUN + (t - PROG0); } public static int itAdj(int j, int v) { return NNOUN + NVERB + 2 * j + v; }
    public static int itProc(int p) { return NNOUN + NVERB + NADJ + p; } public static int itFun(int f) { return NNOUN + NVERB + NADJ + NPROC + f; }
    public static final class Lexicon { public final int[] tok = new int[NITEM]; public final int[] item = new int[LANG_POOL]; public final long seed;
        public Lexicon(long seed) { this.seed = seed; int[] p = new int[LANG_POOL]; for (int i = 0; i < LANG_POOL; i++) p[i] = i; shuffle(p, new Random(seed * 7919 + 3)); Arrays.fill(item, -1); for (int i = 0; i < NITEM; i++) { tok[i] = p[i]; item[p[i]] = i; } } }
    /** clause sémantique : ACT (verbe = type d'action, pat, inst) ; GOAL (pat, trait de couche) ; PROC (procédure, x, y) */
    public static final class Clause { public final int kind, verb, pat, inst, layer; public boolean passive; public int refAdj; // nombre d'adjectifs non distinctifs ajoutés (distance)
        public Clause(int kind, int verb, int pat, int inst, int layer) { this.kind = kind; this.verb = verb; this.pat = pat; this.inst = inst; this.layer = layer; }
        public boolean sameMeaning(Clause o) { return kind == o.kind && verb == o.verb && pat == o.pat && inst == o.inst && layer == o.layer; }
        public String toString() { return (kind == 0 ? ANAME[verb] : kind == 1 ? "MAKE_L" + layer : PNAME[verb]) + "(" + pat + (inst >= 0 ? "," + inst : "") + ")" + (passive ? "p" : ""); } }
    public static final int C_ACT = 0, C_GOAL = 1, C_PROC = 2;
    /** forme : 0 simple/séquence THEN|BEFORE ; 1 « S2 AFTER S1 » ; 2 « AFTER S1 , S2 » ; 3 « BEFORE S2 , S1 » (S1 exécutée d'abord) */
    public static final int FORM_SEQ = 0, FORM_AFTER = 1, FORM_FRONT_AFTER = 2, FORM_FRONT_BEFORE = 3;
    public static final class Instr { public List<Clause> clauses = new ArrayList<>(); public int form, split; public int[] tokens; public int[] finalState; public List<GA> plan; public List<Node> trees = new ArrayList<>();
        public boolean orderMismatch, orderSensitive, copyFails; public int maxDist; public List<Integer> clauseWordOrder = new ArrayList<>(); }

    /** exécution oracle d'une clause depuis s : sous-plan (avec étapes auxiliaires main/outil) ; null si inexécutable ou sans effet */
    /** planification auxiliaire des clauses et procédures : sans JOIN, UNDO ni SHORTCUT (effets secondaires ou dépassement du but), pour une sémantique à état final unique ; ces actions restent exprimables comme verbes */
    public static boolean semAux(GA g) { return g.type != JOIN && g.type != UNDO && g.type != SHORT; }
    public List<GA> clausePlan(Scene sc, int[] s, Clause c, Predicate<GA> allowed0, List<Node> trees) {
        Predicate<GA> allowed = allowed0 == null ? ActWorld::semAux : g -> semAux(g) && allowed0.test(g); List<GA> pl;
        if (c.kind == C_GOAL) { pl = plan(sc, s, layerGoal(c.pat, c.layer), MAXD, allowed); }
        else if (c.kind == C_PROC) { Node n = expand(sc, s, c.verb, c.pat, c.inst, allowed); if (n == null) return null; if (trees != null) trees.add(n); pl = n.flat(); }
        else { GA g = c.verb == JOIN ? new GA(JOIN, c.inst, c.pat) : arity(c.verb) == 1 ? new GA(c.verb, c.pat, -1) : new GA(c.verb, c.inst, c.pat);
            if (allowed0 != null && !allowed0.test(g)) return null;
            boolean iter = c.verb >= PROG0 && c.verb <= PROG2 && layerType[c.verb - PROG0] == T_ITER; // verbe itératif : répéter jusqu'à la terminaison
            List<GA> a = plan(sc, s, t -> step(sc, t, g) != null, MAXD, allowed); if (a == null) return null; pl = new ArrayList<>(a); int[] t = exec(sc, s, pl);
            do { t = step(sc, t, g); if (t == null) return null; pl.add(g); } while (iter && lvl(t, patientOf(g)) < LMAX);
            List<GA> rel = plan(sc, t, u -> u[0] == -1, MAXD, allowed); if (rel == null) return null; pl.addAll(rel); }
        if (pl == null) return null; int[] f = exec(sc, s, pl); if (f == null || key(f) == key(s)) return null; return pl; }
    public List<GA> execClauses(Scene sc, int[] s0, List<Clause> cl, Predicate<GA> allowed, List<Node> trees) { List<GA> all = new ArrayList<>(); int[] s = s0;
        for (Clause c : cl) { List<GA> p = clausePlan(sc, s, c, allowed, trees); if (p == null) return null; all.addAll(p); s = exec(sc, s, p); } return all; }

    // référence : NOM [THAT ADJ (AND ADJ)*] — résolue dans l'état initial
    List<Integer> ref(Scene sc, int[] s0, int o, int extra, Lexicon lx, Random r) {
        List<Integer> t = new ArrayList<>(); t.add(lx.tok[itNoun(sc.kind[o])]); boolean dup = false; for (int b = 0; b < NOBJ; b++) if (b != o && sc.kind[b] == sc.kind[o]) dup = true;
        List<Integer> adjs = new ArrayList<>();
        if (dup) { int other = -1; for (int b = 0; b < NOBJ; b++) if (b != o && sc.kind[b] == sc.kind[o]) other = b; List<Integer> diff = new ArrayList<>(); for (int j = 0; j < NF; j++) if (feat(s0, o, j) != feat(s0, other, j)) diff.add(j); adjs.add(diff.get(r.nextInt(diff.size()))); }
        List<Integer> rest = new ArrayList<>(); for (int j = 0; j < NF; j++) if (!adjs.contains(j)) rest.add(j); Collections.shuffle(rest, r); for (int i = 0; i < extra && i < rest.size(); i++) adjs.add(rest.get(i));
        for (int i = 0; i < adjs.size(); i++) { t.add(lx.tok[itFun(i == 0 ? F_THAT : F_AND)]); t.add(lx.tok[itAdj(adjs.get(i), feat(s0, o, adjs.get(i)))]); } return t; }
    List<Integer> clauseTokens(Scene sc, int[] s0, Clause c, Lexicon lx, Random r) {
        List<Integer> t = new ArrayList<>();
        if (c.kind == C_GOAL) { t.add(lx.tok[itFun(F_MAKE)]); t.addAll(ref(sc, s0, c.pat, c.refAdj, lx, r)); t.add(lx.tok[itAdj(layerFeat[c.layer], 1)]); return t; }
        if (c.kind == C_PROC) { t.add(lx.tok[itProc(c.verb)]); t.addAll(ref(sc, s0, c.pat, c.refAdj, lx, r)); if (c.inst >= 0) { t.add(lx.tok[itFun(F_AND)]); t.addAll(ref(sc, s0, c.inst, 0, lx, r)); } return t; }
        if (!c.passive) { t.add(lx.tok[itVerb(c.verb)]); t.addAll(ref(sc, s0, c.pat, c.refAdj, lx, r)); if (c.inst >= 0) { t.add(lx.tok[itFun(F_WITH)]); t.addAll(ref(sc, s0, c.inst, 0, lx, r)); } }
        else { t.addAll(ref(sc, s0, c.pat, c.refAdj, lx, r)); t.add(lx.tok[itFun(F_PASS)]); t.add(lx.tok[itVerb(c.verb)]); if (c.inst >= 0) { t.add(lx.tok[itFun(F_BY)]); t.addAll(ref(sc, s0, c.inst, 0, lx, r)); } }
        return t; }
    /** réalisation : clauses en ordre d'EXÉCUTION ; split = indice de coupure (S1 = [0, split), S2 = [split, n)) pour les formes 1–3 ; conns = THEN/BEFORE par jointure */
    public int[] realize(Scene sc, int[] s0, List<Clause> cl, int form, int split, Lexicon lx, Random r, List<Integer> wordOrder) {
        List<List<Integer>> parts = new ArrayList<>(); for (Clause c : cl) parts.add(clauseTokens(sc, s0, c, lx, r));
        List<Integer> out = new ArrayList<>(); wordOrder.clear();
        java.util.function.BiConsumer<Integer, Integer> seq = (a, b) -> { for (int i = a; i < b; i++) { if (i > a) out.add(lx.tok[itFun(r.nextBoolean() ? F_THEN : F_BEFORE)]); out.addAll(parts.get(i)); wordOrder.add(i); } };
        int n = cl.size();
        switch (form) { case FORM_SEQ: seq.accept(0, n); break;
            case FORM_AFTER: seq.accept(split, n); out.add(lx.tok[itFun(F_AFTER)]); seq.accept(0, split); break;
            case FORM_FRONT_AFTER: out.add(lx.tok[itFun(F_AFTER)]); seq.accept(0, split); out.add(lx.tok[itFun(F_COMMA)]); seq.accept(split, n); break;
            case FORM_FRONT_BEFORE: out.add(lx.tok[itFun(F_BEFORE)]); seq.accept(split, n); out.add(lx.tok[itFun(F_COMMA)]); seq.accept(0, split); break; }
        return out.stream().mapToInt(x -> x).toArray(); }

    // ------------------------------------------------------------------ analyseur oracle (indépendant de la génération : jetons + lexique + scène + état initial)
    public static final class Parse { public List<Clause> clauses = new ArrayList<>(); public boolean ok = true; public String err = ""; }
    public Parse parse(int[] tok, Lexicon lx, Scene sc, int[] s0) {
        Parse P = new Parse(); int[] it = new int[tok.length]; for (int i = 0; i < tok.length; i++) { it[i] = tok[i] >= 0 && tok[i] < LANG_POOL ? lx.item[tok[i]] : -1; if (it[i] < 0) { P.ok = false; P.err = "jeton hors lexique"; return P; } }
        List<int[]> segs = new ArrayList<>(); // segments [a,b) en ordre d'exécution
        int after = -1, comma = -1; for (int i = 0; i < it.length; i++) { if (it[i] == itFun(F_AFTER)) { if (after >= 0) { P.ok = false; P.err = "AFTER multiple"; return P; } after = i; } if (it[i] == itFun(F_COMMA)) comma = i; }
        boolean front = it.length > 0 && (it[0] == itFun(F_AFTER) || it[0] == itFun(F_BEFORE)) && comma > 0;
        if (front && it[0] == itFun(F_AFTER)) { segs.add(new int[] { 1, comma }); segs.add(new int[] { comma + 1, it.length }); }
        else if (front) { segs.add(new int[] { comma + 1, it.length }); segs.add(new int[] { 1, comma }); }
        else if (after >= 0) { segs.add(new int[] { after + 1, it.length }); segs.add(new int[] { 0, after }); }
        else segs.add(new int[] { 0, it.length });
        for (int[] sg : segs) { int a = sg[0]; for (int i = sg[0]; i <= sg[1]; i++) if (i == sg[1] || it[i] == itFun(F_THEN) || it[i] == itFun(F_BEFORE)) { Clause c = parseClause(it, a, i, sc, s0); if (c == null) { P.ok = false; P.err = "clause " + a + ".." + i; return P; } P.clauses.add(c); a = i + 1; } }
        return P; }
    /** référence [a, b) → objet unique (état initial) ; −1 sinon */
    int resolve(int[] it, int a, int b, Scene sc, int[] s0) {
        if (b <= a || a >= it.length || b > it.length || it[a] >= NNOUN) return -1; int kind = it[a]; List<int[]> adj = new ArrayList<>(); int i = a + 1;
        while (i < b) { if (!((i == a + 1 && it[i] == itFun(F_THAT)) || (i > a + 1 && it[i] == itFun(F_AND)))) return -1; if (i + 1 >= b) return -1; int ad = it[i + 1] - NNOUN - NVERB; if (ad < 0 || ad >= NADJ) return -1; adj.add(new int[] { ad / 2, ad % 2 }); i += 2; }
        int found = -1; for (int o = 0; o < NOBJ; o++) { if (sc.kind[o] != kind) continue; boolean ok = true; for (int[] x : adj) if (feat(s0, o, x[0]) != x[1]) ok = false; if (ok) { if (found >= 0) return -2; found = o; } } return found; }
    /** fin de référence commençant en a : avance tant que (THAT|AND) ADJ */
    static int refEnd(int[] it, int a, int b) { if (a >= b) return b; int i = a + 1; while (i + 1 < b && (it[i] == itFun(F_THAT) || it[i] == itFun(F_AND)) && it[i + 1] >= NNOUN + NVERB && it[i + 1] < NNOUN + NVERB + NADJ) i += 2; return Math.min(i, b); }
    Clause parseClause(int[] it, int a, int b, Scene sc, int[] s0) {
        if (b <= a) return null; int h = it[a];
        if (h == itFun(F_MAKE)) { int e = b - 1; int ad = it[e] - NNOUN - NVERB; if (ad < 0 || ad >= NADJ || ad % 2 != 1) return null; int o = resolve(it, a + 1, e, sc, s0); if (o < 0) return null; int l = -1; for (int k = 0; k < 3; k++) if (layerFeat[k] == ad / 2) l = k; return new Clause(C_GOAL, -1, o, -1, l); }
        if (h >= NNOUN + NVERB + NADJ && h < NNOUN + NVERB + NADJ + NPROC) { int p = h - NNOUN - NVERB - NADJ; int e = refEnd(it, a + 1, b); int x = resolve(it, a + 1, e, sc, s0); if (x < 0) return null; int y = -1;
            if (e < b) { if (it[e] != itFun(F_AND)) return null; y = resolve(it, e + 1, b, sc, s0); if (y < 0) return null; } if ((procArity(p) == 2) != (y >= 0)) return null; return new Clause(C_PROC, p, x, y, -1); }
        if (h >= NNOUN && h < NNOUN + NVERB) { int v = h - NNOUN + PROG0; int e = refEnd(it, a + 1, b); int pat = resolve(it, a + 1, e, sc, s0); if (pat < 0) return null; int inst = -1;
            if (e < b) { if (it[e] != itFun(F_WITH)) return null; inst = resolve(it, e + 1, b, sc, s0); if (inst < 0) return null; } return new Clause(C_ACT, v, pat, inst, -1); }
        if (h < NNOUN) { int e = refEnd(it, a, b); int pat = resolve(it, a, e, sc, s0); if (pat < 0 || e + 1 >= b || it[e] != itFun(F_PASS)) return null; int vi = it[e + 1]; if (vi < NNOUN || vi >= NNOUN + NVERB) return null; int inst = -1;
            if (e + 2 < b) { if (it[e + 2] != itFun(F_BY)) return null; inst = resolve(it, e + 3, b, sc, s0); if (inst < 0) return null; } Clause c = new Clause(C_ACT, vi - NNOUN + PROG0, pat, inst, -1); c.passive = true; return c; }
        return null; }

    // ------------------------------------------------------------------ génération d'instructions
    boolean needsInst(int verb) { return verb == JOIN || verb == SHORT || arity(verb) == 2; }
    Clause randomClause(Scene sc, Random r, boolean allowProc) {
        int u = r.nextInt(4), kind = u < 2 ? C_ACT : u == 2 || !allowProc ? C_GOAL : C_PROC;
        List<Integer> pats = new ArrayList<>(), tools = new ArrayList<>(), sps = new ArrayList<>(); for (int o = 0; o < NOBJ; o++) { if (patient[sc.kind[o]]) pats.add(o); if (tool[sc.kind[o]]) tools.add(o); if (special[sc.kind[o]]) sps.add(o); }
        int pat = pats.get(r.nextInt(pats.size()));
        if (kind == C_GOAL) return new Clause(C_GOAL, -1, pat, -1, r.nextInt(3));
        if (kind == C_PROC) { int p = r.nextInt(4); int y = -1; if (p == PR_ASSEMBLE) { List<Integer> o2 = new ArrayList<>(pats); o2.remove((Integer) pat); y = o2.get(r.nextInt(o2.size())); } return new Clause(C_PROC, p, pat, y, -1); }
        int v = new int[] { PROG0, PROG1, PROG2, JOIN, UNDO, SHORT }[r.nextInt(6)]; int inst = -1;
        if (v == JOIN) { List<Integer> o2 = new ArrayList<>(pats); o2.remove((Integer) pat); inst = o2.get(r.nextInt(o2.size())); }
        else if (v == SHORT) { if (sps.isEmpty()) return null; inst = sps.get(0); }
        else if (arity(v) == 2) inst = tools.get(r.nextInt(tools.size()));
        return new Clause(C_ACT, v, pat, inst, -1); }
    /** instruction d'un split ; null si l'échantillon ne satisfait pas les contraintes (rejet par l'appelant) */
    public Instr instruction(Scene sc, int[] s0, Lexicon lx, Split sp, Random r) {
        boolean longS = sp == Split.TEST_LONG; int n = longS ? 3 : 1 + r.nextInt(2);
        Instr I = new Instr(); for (int i = 0; i < n; i++) { Clause c = randomClause(sc, r, true); if (c == null) return null; c.passive = c.kind == C_ACT && r.nextInt(3) == 0; c.refAdj = longS ? 1 + r.nextInt(2) : r.nextInt(4) == 0 ? 1 : 0; I.clauses.add(c); }
        boolean anyHoldPassive = false; for (Clause c : I.clauses) if (c.passive && (c.verb == holdPassive[0] || c.verb == holdPassive[1])) anyHoldPassive = true;
        if (sp == Split.TEST_COMPO && !anyHoldPassive) { // impose un passif retenu
            Clause c0 = null; for (Clause c : I.clauses) if (c.kind == C_ACT && (c.verb == holdPassive[0] || c.verb == holdPassive[1])) c0 = c; if (c0 == null) return null; c0.passive = true; anyHoldPassive = true; }
        if (sp != Split.TEST_COMPO && anyHoldPassive) return null;
        List<Node> trees = new ArrayList<>(); List<GA> pl = execClauses(sc, s0, I.clauses, null, trees); if (pl == null) return null;
        boolean u = false; for (GA g : pl) if (usesHoldKind(sc, g)) u = true; if ((sp == Split.TEST_NEWOBJ) != u) return null; // sémantique unique (planificateur fixe) ; le split filtre l'échantillon
        I.plan = pl; I.trees = trees; I.finalState = exec(sc, s0, pl);
        I.form = n == 1 ? FORM_SEQ : r.nextInt(4); I.split = n == 1 ? 1 : 1 + r.nextInt(n - 1);
        if (longS && I.form == FORM_SEQ) I.form = FORM_AFTER;
        I.tokens = realize(sc, s0, I.clauses, I.form, I.split, lx, r, I.clauseWordOrder);
        for (int i = 0; i < I.clauseWordOrder.size(); i++) if (I.clauseWordOrder.get(i) != i) I.orderMismatch = true;
        if (n > 1) { List<Clause> rev = new ArrayList<>(I.clauses); Collections.reverse(rev); List<GA> p3 = execClauses(sc, s0, rev, null, null); I.orderSensitive = p3 == null || key(exec(sc, s0, p3)) != key(I.finalState);
            List<Clause> wo = new ArrayList<>(); for (int i : I.clauseWordOrder) wo.add(I.clauses.get(i)); List<GA> p2 = execClauses(sc, s0, wo, null, null); I.copyFails = p2 == null || key(exec(sc, s0, p2)) != key(I.finalState); }
        I.maxDist = maxDependencyDistance(I.tokens, lx);
        return I; }
    /** distance maximale (en jetons) entre un verbe et la tête nominale de son argument le plus éloigné */
    public static int maxDependencyDistance(int[] tok, Lexicon lx) { int best = 0;
        for (int i = 0; i < tok.length; i++) { int t = lx.item[tok[i]]; if (t >= NNOUN && t < NNOUN + NVERB) {
            for (int dir = -1; dir <= 1; dir += 2) for (int j = i + dir; j >= 0 && j < tok.length; j += dir) { int u = lx.item[tok[j]]; if (u == itFun(F_THEN) || u == itFun(F_BEFORE) || u == itFun(F_AFTER) || u == itFun(F_COMMA)) break; if (u < NNOUN) best = Math.max(best, Math.abs(j - i)); } } }
        return best; }

    /** question non temporelle : IS REF ADJ → réponse (état initial) ; renvoie {jetons..., réponse YES/NO en dernier} */
    public int[] query(Scene sc, int[] s0, Lexicon lx, Random r) { int o = r.nextInt(NOBJ); int j = r.nextInt(NF), v = r.nextInt(2); List<Integer> t = new ArrayList<>(); t.add(lx.tok[itFun(F_IS)]); t.addAll(ref(sc, s0, o, r.nextInt(2), lx, r)); t.add(lx.tok[itAdj(j, v)]);
        t.add(feat(s0, o, j) == v ? YES : NO); return t.stream().mapToInt(x -> x).toArray(); }
    public Boolean answerQuery(int[] q, Lexicon lx, Scene sc, int[] s0) { int[] it = new int[q.length]; for (int i = 0; i < q.length; i++) it[i] = lx.item[q[i]]; if (it.length < 3 || it[0] != itFun(F_IS)) return null; int ad = it[it.length - 1] - NNOUN - NVERB; if (ad < 0 || ad >= NADJ) return null;
        int o = resolve(it, 1, it.length - 1, sc, s0); if (o < 0) return null; return feat(s0, o, ad / 2) == ad % 2; }

    // ------------------------------------------------------------------ encodage en jetons (vocabulaire commun)
    public static final int PAD = 0, BOS = 1, SEP = 2, EOS = 3, INFEAS = 4, GOALM = 5, YES = 6, NO = 7, TOK_OBJ = 8, TOK_KIND = TOK_OBJ + NOBJ, TOK_FV = TOK_KIND + NKIND, TOK_LVL = TOK_FV + 2 * NF,
            TOK_HELD = TOK_LVL + LMAX + 1, TOK_ACT = TOK_HELD + NOBJ + 1, TOK_PROC = TOK_ACT + NA, TOK_LANG = TOK_PROC + NPROC, VOCAB = TOK_LANG + LANG_POOL;
    public int[] encState(Scene sc, int[] s) { List<Integer> t = new ArrayList<>(); t.add(TOK_HELD + s[0] + 1);
        for (int o = 0; o < NOBJ; o++) { t.add(TOK_OBJ + o); t.add(TOK_KIND + kindTok[sc.kind[o]]); for (int j = 0; j < NF; j++) t.add(TOK_FV + 2 * j + feat(s, o, j)); t.add(TOK_LVL + lvl(s, o)); } return t.stream().mapToInt(x -> x).toArray(); }
    public int[] encActs(List<GA> seq) { List<Integer> t = new ArrayList<>(); for (GA g : seq) { t.add(TOK_ACT + actTok[g.type]); t.add(TOK_OBJ + g.a0); if (g.a1 >= 0) t.add(TOK_OBJ + g.a1); } return t.stream().mapToInt(x -> x).toArray(); }
    /** décodage d'une suite d'actions (pour évaluer une sortie de modèle) ; null si mal formée */
    public List<GA> decActs(int[] t) { int[] inv = new int[NA]; for (int a = 0; a < NA; a++) inv[actTok[a]] = a; List<GA> out = new ArrayList<>(); int i = 0;
        while (i < t.length) { if (t[i] < TOK_ACT || t[i] >= TOK_ACT + NA) return null; int a = inv[t[i] - TOK_ACT]; int ar = arity(a); if (i + ar >= t.length) return null;
            int x = t[i + 1] - TOK_OBJ; if (x < 0 || x >= NOBJ) return null; int y = -1; if (ar == 2) { if (i + 2 >= t.length) return null; y = t[i + 2] - TOK_OBJ; if (y < 0 || y >= NOBJ) return null; } out.add(new GA(a, x, y)); i += 1 + ar; } return out; }
    public static int[] cat(int[]... xs) { int n = 0; for (int[] x : xs) n += x.length; int[] o = new int[n]; int k = 0; for (int[] x : xs) { System.arraycopy(x, 0, o, k, x.length); k += x.length; } return o; }
    public static int[] lang(int[] t) { int[] o = new int[t.length]; for (int i = 0; i < t.length; i++) o[i] = TOK_LANG + t[i]; return o; }
    public static int[] unlang(int[] t) { int[] o = new int[t.length]; for (int i = 0; i < t.length; i++) o[i] = t[i] - TOK_LANG; return o; }

    /** évaluation fonctionnelle d'une compréhension : la suite produite est-elle exécutable et aboutit-elle à l'état final de l'oracle ? */
    public boolean comprehensionOk(Scene sc, int[] s0, int[] produced, Instr I) { List<GA> p = decActs(produced); if (p == null) return false; int[] f = exec(sc, s0, p); return f != null && key(f) == key(I.finalState); }
    /** évaluation fonctionnelle d'une production : l'instruction produite s'analyse-t-elle, s'exécute-t-elle et aboutit-elle au même état que la démonstration ? */
    public boolean productionOk(Scene sc, int[] s0, int[] producedLang, Lexicon lx, int[] demoFinal) { Parse P = parse(producedLang, lx, sc, s0); if (!P.ok || P.clauses.isEmpty()) return false; List<GA> p = execClauses(sc, s0, P.clauses, null, null); return p != null && key(exec(sc, s0, p)) == key(demoFinal); }
}
