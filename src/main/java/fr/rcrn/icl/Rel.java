package fr.rcrn.icl;

import java.util.*;

/**
 * V20 ICL-01a″ : monde relationnel RelWorld (catégorie D : intégration d'expériences complémentaires). Objets à 3 propriétés (couleur, forme, taille) à valeurs anonymes ; mécanisme caché : une propriété P ;
 * l'interaction (x, y) produit l'effet (anonyme par instance) ssi x.P = y.P. Le contexte contient des expériences (objets, indices d'action, conséquences) ; la requête présente 6 objets de valeurs inédites (disjointes de celles du contexte)
 * dont exactement une paire correspond sur P (et une paire leurre par autre propriété). Catégories : S (une expérience suffit), D (deux réussites complémentaires), N (deux échecs complémentaires), M (réussite + échec), A (ambigu : non évalué par les réseaux).
 * L'énumérateur d'hypothèses (`consistent`) est l'instrument indépendant d'identifiabilité ; il n'est jamais utilisé par les modèles.
 */
public final class Rel {
    public static final int NV = 15, TRAIN_NV = 10, NOBJ = 6, NP = 3;
    public static final int PAD = 0, BOS = 1, GOAL = 2, EXP = 3, QRY = 4, ACT = 5, OK = 6, FAIL = 7, MASKC = 9, EF0 = 10, EFN = 13, IDX0 = 16, VAL0 = 24, VOCAB = VAL0 + NP * NV;
    public static final int[] HYP = { 1, 2, 4 };
    public static int val(int p, int v) { return VAL0 + p * NV + v; }
    private Rel() { }

    public static final class Exp { public int[] x, y; public int ix, iy; public boolean ok; }
    public static final class Inst {
        public String cat; public int P, eff; public boolean decoy, newVals;
        public List<Exp> ctx = new ArrayList<>();
        public int[][] q = new int[NOBJ][]; public int[][] propPair = new int[NP][]; public int[][] ctxVals, qVals;
        public int ai() { return propPair[P][0]; } public int aj() { return propPair[P][1]; }
    }
    public static int match(int[] x, int[] y) { int m = 0; for (int p = 0; p < NP; p++) if (x[p] == y[p]) m |= 1 << p; return m; }
    public static boolean ok(Inst in, int i, int j) { return (match(in.q[i], in.q[j]) >> in.P & 1) == 1; }
    static void shuffle(int[] a, Random r) { for (int i = a.length - 1; i > 0; i--) { int j = r.nextInt(i + 1); int t = a[i]; a[i] = a[j]; a[j] = t; } }

    /** Requête et pools de valeurs. */
    public static Inst base(Random r, boolean newVals) {
        Inst b = new Inst(); b.P = r.nextInt(NP); b.eff = r.nextInt(3); b.newVals = newVals; b.ctxVals = new int[NP][5]; b.qVals = new int[NP][5];
        for (int p = 0; p < NP; p++) {
            int[] perm = new int[TRAIN_NV]; for (int i = 0; i < TRAIN_NV; i++) perm[i] = i; shuffle(perm, r);
            for (int k = 0; k < 5; k++) b.ctxVals[p][k] = perm[k];
            if (newVals) { int[] h = { 10, 11, 12, 13, 14 }; shuffle(h, r); b.qVals[p] = h; } else for (int k = 0; k < 5; k++) b.qVals[p][k] = perm[5 + k];
        }
        int[][] obj = new int[NOBJ][NP];
        for (int p = 0; p < NP; p++) {
            int[] v = b.qVals[p].clone(); shuffle(v, r); int s = v[0]; int[] others = { v[1], v[2], v[3], v[4] };
            for (int k = 0; k < NOBJ; k++) { if (k / 2 == p) obj[k][p] = s; }
            int c = 0; for (int k = 0; k < NOBJ; k++) if (k / 2 != p) obj[k][p] = others[c++];
        }
        int[] perm = { 0, 1, 2, 3, 4, 5 }; shuffle(perm, r);
        for (int k = 0; k < NOBJ; k++) b.q[perm[k]] = obj[k];
        for (int p = 0; p < NP; p++) { int a = perm[2 * p], c = perm[2 * p + 1]; b.propPair[p] = new int[] { Math.min(a, c), Math.max(a, c) }; }
        return b;
    }
    static Exp mk(int m, Inst b, Random r) {
        Exp e = new Exp(); e.x = new int[NP]; e.y = new int[NP];
        for (int p = 0; p < NP; p++) { e.x[p] = b.ctxVals[p][r.nextInt(5)]; if ((m >> p & 1) == 1) e.y[p] = e.x[p]; else { int v; do v = b.ctxVals[p][r.nextInt(5)]; while (v == e.x[p]); e.y[p] = v; } }
        if (r.nextBoolean()) { int[] t = e.x; e.x = e.y; e.y = t; }
        e.ix = r.nextInt(NOBJ); do e.iy = r.nextInt(NOBJ); while (e.iy == e.ix); e.ok = (m >> b.P & 1) == 1; return e;
    }
    /** Remplit le contexte d'une instance selon la catégorie (la requête et P viennent de b). */
    public static Inst withContext(Inst b, String cat, Random r) {
        Inst in = new Inst(); in.cat = cat; in.P = b.P; in.eff = b.eff; in.newVals = b.newVals; in.q = b.q; in.propPair = b.propPair; in.ctxVals = b.ctxVals; in.qVals = b.qVals;
        int[] o = new int[2]; { int c = 0; for (int p = 0; p < NP; p++) if (p != b.P) o[c++] = p; if (r.nextBoolean()) { int t = o[0]; o[0] = o[1]; o[1] = t; } }
        int pm = 1 << b.P, m1 = 1 << o[0], m2 = 1 << o[1]; List<Exp> l = new ArrayList<>();
        switch (cat) {
            case "S": {
                int v = r.nextInt(2); l.add(v == 0 ? mk(pm, b, r) : mk(m1 | m2, b, r)); int f = r.nextInt(3);
                if (f == 1) l.add(mk(0, b, r)); else if (f == 2) l.add(mk(r.nextBoolean() ? m1 : m2, b, r)); break; }
            case "D": l.add(mk(pm | m1, b, r)); l.add(mk(pm | m2, b, r)); if (r.nextDouble() < 0.3) l.add(mk(0, b, r)); break;
            case "N": l.add(mk(m1, b, r)); l.add(mk(m2, b, r)); if (r.nextDouble() < 0.3) l.add(mk(0, b, r)); break;
            case "M": { int a = r.nextBoolean() ? m1 : m2; l.add(mk(pm | a, b, r)); l.add(mk(a, b, r)); break; }
            case "A": l.add(mk(pm | m1, b, r)); if (r.nextDouble() < 0.3) l.add(mk(0, b, r)); break;
            default: throw new IllegalArgumentException(cat);
        }
        Collections.shuffle(l, r); in.ctx = l; return in;
    }
    /** Leurre : un objet d'une expérience du contexte (apparence connue) est copié dans la requête, comme membre d'une paire qui NE correspond PAS sur P. */
    public static void addDecoy(Inst in, Random r) {
        List<Exp> succ = new ArrayList<>(); for (Exp e : in.ctx) if (e.ok) succ.add(e); if (succ.isEmpty()) succ.addAll(in.ctx);
        int[] src = succ.get(r.nextInt(succ.size())).x.clone(); int p1; do p1 = r.nextInt(NP); while (p1 == in.P);
        int c = in.propPair[p1][0], d = in.propPair[p1][1]; int[][] q = new int[NOBJ][]; for (int k = 0; k < NOBJ; k++) q[k] = in.q[k].clone();
        int[] nc = src.clone(); q[c] = nc; q[d][p1] = nc[p1]; in.q = q; in.decoy = true;
    }
    public static Inst gen(String cat, Random r, boolean decoy, boolean newVals) { Inst in = withContext(base(r, newVals), cat, r); if (decoy) addDecoy(in, r); return in; }

    // ---------- instrument indépendant d'identifiabilité (énumération d'hypothèses) ----------
    public static List<Integer> consistent(List<Exp> exps) {
        List<Integer> res = new ArrayList<>();
        for (int h : HYP) { boolean c = true; for (Exp e : exps) if (((match(e.x, e.y) & h) == h) != e.ok) { c = false; break; } if (c) res.add(h); }
        return res;
    }
    public static List<Integer> consistent(Exp e) { return consistent(Collections.singletonList(e)); }
    public static List<int[]> pairs() { List<int[]> l = new ArrayList<>(); for (int i = 0; i < NOBJ; i++) for (int j = i + 1; j < NOBJ; j++) l.add(new int[] { i, j }); return l; }
    /** Pair maximisant la fraction d'hypothèses de `cons` satisfaites ; ties tirés au hasard. */
    public static int[] bestPair(Inst in, List<Integer> cons, Random r) {
        double best = -1; List<int[]> bl = new ArrayList<>();
        for (int[] pr : pairs()) { int m = match(in.q[pr[0]], in.q[pr[1]]); int c = 0; for (int h : cons) if ((m & h) == h) c++; double s = cons.isEmpty() ? 0 : (double) c / cons.size(); if (s > best + 1e-12) { best = s; bl.clear(); } if (Math.abs(s - best) < 1e-12) bl.add(pr); }
        return bl.get(r.nextInt(bl.size()));
    }
    static double jacc(int a, int b) { int i = Integer.bitCount(a & b), u = Integer.bitCount(a | b); return u == 0 ? 1 : (double) i / u; }
    static int[] pick(List<int[]> l, Random r) { return l.get(r.nextInt(l.size())); }
    static int[] byPattern(Inst in, int m, Random r) { double best = -1; List<int[]> bl = new ArrayList<>(); for (int[] pr : pairs()) { double s = jacc(match(in.q[pr[0]], in.q[pr[1]]), m); if (s > best + 1e-12) { best = s; bl.clear(); } if (Math.abs(s - best) < 1e-12) bl.add(pr); } return pick(bl, r); }
    public static final String[] REFS = { "aléatoire", "copie exacte (mêmes objets que la dernière réussite)", "copie adaptée (dernière réussite)", "copie adaptée (première réussite)", "plus proche voisin (réussites)", "fréquence des indices réussis", "association propriétés–réussite (décompte)", "une seule expérience (la dernière)", "une seule expérience (la plus informative)", "inférence exhaustive (ORACLE d'espace d'hypothèses)", "expert (ORACLE, connaît P)" };
    public static int[] ref(int k, Inst in, Random r) {
        List<Exp> succ = new ArrayList<>(); for (Exp e : in.ctx) if (e.ok) succ.add(e);
        switch (k) {
            case 0: return pick(pairs(), r);
            case 1: { if (succ.isEmpty()) return pick(pairs(), r); Exp e = succ.get(succ.size() - 1); for (int[] pr : pairs()) { int[] a = in.q[pr[0]], b = in.q[pr[1]]; if ((Arrays.equals(a, e.x) && Arrays.equals(b, e.y)) || (Arrays.equals(a, e.y) && Arrays.equals(b, e.x))) return pr; } return pick(pairs(), r); }
            case 2: return succ.isEmpty() ? pick(pairs(), r) : byPattern(in, match(succ.get(succ.size() - 1).x, succ.get(succ.size() - 1).y), r);
            case 3: return succ.isEmpty() ? pick(pairs(), r) : byPattern(in, match(succ.get(0).x, succ.get(0).y), r);
            case 4: { double best = -1; List<int[]> bl = new ArrayList<>(); for (int[] pr : pairs()) { int m = match(in.q[pr[0]], in.q[pr[1]]); double s = 0; for (Exp e : succ) s = Math.max(s, jacc(m, match(e.x, e.y))); if (s > best + 1e-12) { best = s; bl.clear(); } if (Math.abs(s - best) < 1e-12) bl.add(pr); } return pick(bl, r); }
            case 5: { Map<Integer, Integer> c = new HashMap<>(); for (Exp e : succ) { int key = Math.min(e.ix, e.iy) * 10 + Math.max(e.ix, e.iy); c.merge(key, 1, Integer::sum); } if (c.isEmpty()) return pick(pairs(), r); int mx = Collections.max(c.values()); List<Integer> ks = new ArrayList<>(); for (Map.Entry<Integer, Integer> en : c.entrySet()) if (en.getValue() == mx) ks.add(en.getKey()); int key = ks.get(r.nextInt(ks.size())); return new int[] { key / 10, key % 10 }; }
            case 6: { int[] sc = new int[NP]; for (Exp e : in.ctx) { int m = match(e.x, e.y); for (int p = 0; p < NP; p++) if ((m >> p & 1) == 1) sc[p] += e.ok ? 1 : -1; } int mx = Math.max(sc[0], Math.max(sc[1], sc[2])); List<int[]> bl = new ArrayList<>(); for (int[] pr : pairs()) { int m = match(in.q[pr[0]], in.q[pr[1]]); for (int p = 0; p < NP; p++) if (sc[p] == mx && (m >> p & 1) == 1) { bl.add(pr); break; } } return bl.isEmpty() ? pick(pairs(), r) : pick(bl, r); }
            case 7: return bestPair(in, consistent(in.ctx.get(in.ctx.size() - 1)), r);
            case 8: { int bi = 0, bs = 99; for (int i = 0; i < in.ctx.size(); i++) { int s = consistent(in.ctx.get(i)).size(); if (s < bs) { bs = s; bi = i; } } return bestPair(in, consistent(in.ctx.get(bi)), r); }
            case 9: return bestPair(in, consistent(in.ctx), r);
            default: return in.propPair[in.P];
        }
    }

    // ---------- tokens ----------
    public static final String[] MODES = { "ALL", "MARK", "STRUCT", "RAW", "MASK", "PERM" };
    static void cons(List<Integer> t, Exp e, boolean ok, int eff, String mode) {
        switch (mode) {
            case "MARK": t.add(ok ? OK : FAIL); break;
            case "STRUCT": t.add(ok ? EF0 + eff : EFN); break;
            case "RAW": for (int p = 0; p < NP; p++) t.add(val(p, e.y[p])); t.add(ok ? EF0 + eff : EFN); break;
            case "MASK": t.add(MASKC); break;
            default: t.add(ok ? OK : FAIL); t.add(ok ? EF0 + eff : EFN);
        }
    }
    /** Préfixe : BOS GOAL eff {EXP x y conséquence}* QRY objets. L'action est exprimée par le contenu des deux objets (ACT x y), jamais par un indice de position. */
    public static void tuple(List<Integer> t, int[] o) { for (int p = 0; p < NP; p++) t.add(val(p, o[p])); }
    public static List<Integer> prefix(Inst in, String mode) { return prefix(in, mode, null); }
    /** Variante qui enregistre l'indice de chaque jeton de conséquence du contexte (cibles de la perte dense des modèles de monde). */
    public static List<Integer> prefix(Inst in, String mode, List<Integer> consPos) { return prefix(in, mode, consPos, null); }
    /** obsPos : indices des jetons de l'objet y de chaque expérience (observation perceptive, cibles de la perte auxiliaire commune à tous les modèles). */
    public static List<Integer> prefix(Inst in, String mode, List<Integer> consPos, List<Integer> obsPos) {
        List<Integer> t = new ArrayList<>(); t.add(BOS); t.add(GOAL); t.add(EF0 + in.eff); int n = in.ctx.size();
        for (int k = 0; k < n; k++) {
            Exp e = in.ctx.get(k); boolean ok = mode.equals("PERM") ? in.ctx.get((k + 1) % n).ok : e.ok; t.add(EXP);
            for (int p = 0; p < NP; p++) t.add(val(p, e.x[p])); for (int p = 0; p < NP; p++) { if (obsPos != null) obsPos.add(t.size()); t.add(val(p, e.y[p])); }
            int c0 = t.size(); cons(t, e, ok, in.eff, mode); if (consPos != null && !mode.equals("MASK")) for (int c = c0; c < t.size(); c++) consPos.add(c);
        }
        t.add(QRY); for (int k = 0; k < NOBJ; k++) for (int p = 0; p < NP; p++) t.add(val(p, in.q[k][p]));
        return t;
    }
    public static int[] arr(List<Integer> l) { int[] a = new int[l.size()]; for (int i = 0; i < a.length; i++) a[i] = l.get(i); return a; }
}
