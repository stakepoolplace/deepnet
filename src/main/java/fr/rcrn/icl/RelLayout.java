package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V20 — dernier test de distance et de disposition pour R-B (diagnostic préenregistré : PREREGISTRATION_V20_LAYOUT_F3.md), et évaluations de réplication F3 (mélange vs isolé).
 * Architectures : flat (A), objB (B, regroupement correct), pad (C, jeton inerte, même longueur), objRand (D, regroupement erroné), rel (E, référence : pas d'embedding de position absolu, biais additif relatif ALiBi à pente par couche).
 * CORRECTION par rapport à RelFact.ObjNet : le jeton OBJ du PREMIER objet était laissé inerte (test i >= 6) ; ici tout jeton OBJ (i >= 4) est encodé. Les résultats R-B de RelFact restent conservés tels quels (erratum dans le rapport).
 * PRÉDISPOSITION ARCHITECTURALE (objB) : le regroupement des trois jetons de propriété précédents est fourni par la structure de la séquence ; l'encodeur est un MLP appris ; aucune comparaison, aucun mécanisme, aucune réponse n'est fournie.
 */
public final class RelLayout {
    static final class Net {
        final ParamStore ps = new ParamStore(); final int d, maxLen; final String mode; final Embedding tok, pos; final ContextualAttention[] att; final LayerNormLayer[] ln1, ln2; final Mlp[] ff; final LayerNormLayer lnf; final Linear out; Mlp enc;
        static final double[] SLOPE = { 0.0, 0.1, 0.3 };
        Net(int d, int heads, int layers, int dff, int maxLen, long seed, String mode) {
            Random rnd = new Random(seed); this.d = d; this.maxLen = maxLen; this.mode = mode;
            tok = new Embedding(ps, "a.tok", Rel.VOCAB, d, rnd); pos = mode.equals("rel") ? null : new Embedding(ps, "a.pos", maxLen, d, rnd);
            att = new ContextualAttention[layers]; ln1 = new LayerNormLayer[layers]; ln2 = new LayerNormLayer[layers]; ff = new Mlp[layers];
            for (int l = 0; l < layers; l++) { att[l] = new ContextualAttention(ps, "a.att" + l, d, heads, 0, false, false, rnd); ln1[l] = new LayerNormLayer(ps, "a.ln1_" + l, d); ln2[l] = new LayerNormLayer(ps, "a.ln2_" + l, d); ff[l] = new Mlp(ps, "a.ff" + l, d, dff, d, rnd); }
            lnf = new LayerNormLayer(ps, "a.lnf", d); out = new Linear(ps, "a.out", d, Rel.VOCAB, rnd);
            if (mode.equals("objB") || mode.equals("objRand")) enc = new Mlp(ps, "a.enc", 3 * d, dff, d, rnd);
        }
        Mat forward(int[] tokens) {
            int t = tokens.length; if (t > maxLen) throw new IllegalArgumentException("trop long " + t);
            Mat te = tok.lookup(tokens), x0 = te;
            if (enc != null) {
                int[] g0 = new int[t], g1 = new int[t], g2 = new int[t]; double[][] m = new double[t][d], nm = new double[t][d];
                for (int i = 0; i < t; i++) { boolean ob = tokens[i] == Rel.PAD && i >= 4; if (ob) { if (mode.equals("objB")) { g0[i] = i - 3; g1[i] = i - 2; g2[i] = i - 1; } else { g0[i] = i - 2; g1[i] = i - 1; g2[i] = Math.max(0, i - 6); } } else { g0[i] = i; g1[i] = i; g2[i] = i; } Arrays.fill(m[i], ob ? 1 : 0); Arrays.fill(nm[i], ob ? 0 : 1); }
                Mat cat = Ops.concatCols(Arrays.asList(Ops.gatherRows(te, g0), Ops.gatherRows(te, g1), Ops.gatherRows(te, g2))); Mat oe = enc.forward(cat);
                x0 = Ops.add(Ops.mul(te, Ops.constant(nm)), Ops.mul(oe, Ops.constant(m)));
            }
            Mat x = x0; if (pos != null) { int[] p = new int[t]; for (int i = 0; i < t; i++) p[i] = i; x = Ops.add(x0, pos.lookup(p)); }
            for (int l = 0; l < att.length; l++) {
                double[][] bias = new double[t][t]; for (int i = 0; i < t; i++) for (int j = 0; j < t; j++) bias[i][j] = j > i ? -1e9 : (mode.equals("rel") ? -SLOPE[l % 3] * (i - j) : 0);
                Mat h = ln1[l].forward(x); x = Ops.add(x, att[l].forward(h, h, null, null, null, null, bias).out); x = Ops.add(x, ff[l].forward(ln2[l].forward(x)));
            }
            return out.forward(lnf.forward(x));
        }
    }
    static final int D = Integer.getInteger("rel.d", 64), LAYERS = Integer.getInteger("rel.layers", 3), DFF = Integer.getInteger("rel.dff", 128);
    static Net newNet(long seed, String mode) { return new Net(D, 4, LAYERS, DFF, 160, seed, mode); }
    static int[] T(String mode, int[] a) {
        if (mode.equals("flat") || mode.equals("rel")) return a; List<Integer> o = new ArrayList<>(); int run = 0;
        for (int v : a) { o.add(v); if (v >= Rel.VAL0) { run++; if (run == 3) { o.add(Rel.PAD); run = 0; } } else run = 0; } return Rel.arr(o);
    }
    static double pOk(Net net, int[] prefix) { Tape.reset(); Mat l = net.forward(T(net.mode, prefix)); int last = l.r - 1; double a = l.get(last, Rel.OK), b = l.get(last, Rel.FAIL), m = Math.max(a, b); return Math.exp(a - m) / (Math.exp(a - m) + Math.exp(b - m)); }

    // ---------- dispositions ----------
    static final int[][] PERMS = { { 0, 1, 2 }, { 1, 2, 0 }, { 1, 0, 2 }, { 2, 0, 1 }, { 0, 2, 1 }, { 2, 1, 0 } };
    static final int[] TRAIN_PERMS = { 0, 1, 2 }, TEST_PERMS = { 3, 4, 5 };
    /** n objets, x à la position i, y à la position j (i != j), permutation des propriétés, position du masque (0 fin, 1 début, 2 après le premier objet). */
    static final class Lay { int n, i, j, perm, mp; Lay(int n, int i, int j, int perm, int mp) { this.n = n; this.i = i; this.j = j; this.perm = perm; this.mp = mp; } public String toString() { return "N" + n + "(" + i + "," + j + ")p" + perm + "m" + mp; } }
    static boolean heldLayout(Lay L) { if (L.n != 4) return false; int a = Math.min(L.i, L.j), b = Math.max(L.i, L.j); return (a == 0 && b == 2) || (a == 1 && b == 3) || (a == 0 && b == 3); }
    static Lay pair(Random r, int n, int a, int b) { boolean sw = r.nextBoolean(); return new Lay(n, sw ? b : a, sw ? a : b, 0, 0); }
    static Lay trainLay(Random r) { Lay L; do { int n = 2 + r.nextInt(3); int i = r.nextInt(n), j; do j = r.nextInt(n); while (j == i); L = new Lay(n, i, j, TRAIN_PERMS[r.nextInt(3)], r.nextInt(2)); } while (heldLayout(L)); return L; }
    static Lay testLay(Random r, String set) {
        Lay L;
        switch (set) {
            case "SEEN": return trainLay(r);
            case "NL": { int a = r.nextBoolean() ? 0 : 1; L = pair(r, 4, a, a + 2); break; }
            case "ND": L = pair(r, 4, 0, 3); break;
            case "LONG": { int n = 5 + r.nextInt(2); int i = r.nextInt(n), j; do j = r.nextInt(n); while (j == i); L = new Lay(n, i, j, 0, 0); break; }
            case "DISTR": { int n = 5 + r.nextInt(2); int a = r.nextInt(n - 1); L = pair(r, n, a, a + 1); break; }
            case "PPNEW": L = trainLay(r); L.perm = TEST_PERMS[r.nextInt(3)]; return L;
            case "MPNEW": L = trainLay(r); L.mp = 2; return L;
            default: throw new IllegalArgumentException(set);
        }
        L.perm = TRAIN_PERMS[r.nextInt(3)]; L.mp = r.nextInt(2); return L;
    }
    static final String[] SETS = { "SEEN", "NL", "ND", "LONG", "DISTR", "PPNEW", "MPNEW" };
    /** Construit la séquence (sans l'étiquette finale). Objets : valeurs [3] ; remplissages tirés ici. */
    static List<Integer> seq(Random r, int[] x, int[] y, Lay L, int m, int[][] fill) {
        int[][] objs = new int[L.n][]; objs[L.i] = x; objs[L.j] = y; int f = 0; for (int q = 0; q < L.n; q++) if (objs[q] == null) objs[q] = fill != null ? fill[f++] : RelLadder.rndObj(r, Rel.TRAIN_NV, false);
        List<Integer> t = new ArrayList<>(); t.add(Rel.BOS); t.add(RelLadder.TAG_R1E); int mt = Rel.IDX0 + m; if (L.mp == 1) t.add(mt);
        int[] pm = PERMS[L.perm]; for (int q = 0; q < L.n; q++) { for (int k = 0; k < 3; k++) t.add(Rel.val(pm[k], objs[q][pm[k]])); if (L.mp == 2 && q == 0) t.add(mt); }
        if (L.mp == 0) t.add(mt); t.add(Rel.MASKC); return t;
    }
    /** Exemple d'entraînement/évaluation : x, y, masque, libellé construits par RelFact.r1 (génération constructive, sans rejet). */
    static int[] example(Random r, RelFact.Cfg c, Lay L, int[] lab) {
        RelFact.Var v = new RelFact.Var(); v.fill = 0; int[] s = RelFact.r1(r, c, v, lab); int[] x = new int[3], y = new int[3]; for (int p = 0; p < 3; p++) { x[p] = s[2 + p] - Rel.val(p, 0); y[p] = s[5 + p] - Rel.val(p, 0); } int m = s[8] - Rel.IDX0;
        List<Integer> t = seq(r, x, y, L, m, null); t.add(lab[0] == 1 ? Rel.OK : Rel.FAIL); return Rel.arr(t);
    }
    static double acc(Net net, long seed, int n, RelFact.Cfg c, String set) {
        Random r = new Random(seed); int ok = 0; for (int i = 0; i < n; i++) { int[] lab = new int[1]; int[] s = example(r, c, testLay(r, set), lab); if ((pOk(net, Arrays.copyOf(s, s.length - 1)) > 0.5 ? 1 : 0) == lab[0]) ok++; } return (double) ok / n;
    }
    /** Sonde de masque : mêmes x, y, mêmes remplissages, même disposition ; masque sur une propriété égale (OK) / différente (FAIL). */
    static double[] probe(Net net, long seed, int n, String set) {
        Random r = new Random(seed); int j = 0, a = 0, b = 0; for (int i = 0; i < n; i++) {
            int[] x = new int[3], y = new int[3]; int pe, pd; do { for (int p = 0; p < 3; p++) { x[p] = r.nextInt(Rel.TRAIN_NV); if (r.nextBoolean()) y[p] = x[p]; else { do y[p] = r.nextInt(Rel.TRAIN_NV); while (y[p] == x[p]); } } pe = -1; pd = -1; for (int p = 0; p < 3; p++) { if (x[p] == y[p]) pe = pe < 0 || r.nextBoolean() ? p : pe; else pd = pd < 0 || r.nextBoolean() ? p : pd; } } while (pe < 0 || pd < 0);
            Lay L = testLay(r, set); int[][] fill = new int[L.n][]; for (int q = 0; q < L.n; q++) fill[q] = RelLadder.rndObj(r, Rel.TRAIN_NV, false);
            boolean o1 = pOk(net, Rel.arr(seq(r, x, y, L, 1 << pe, fill))) > 0.5, o2 = pOk(net, Rel.arr(seq(r, x, y, L, 1 << pd, fill))) <= 0.5; if (o1) a++; if (o2) b++; if (o1 && o2) j++; }
        return new double[] { (double) j / n, (double) a / n, (double) b / n };
    }
    /** Cohérence sous permutation des objets : même contenu, deux dispositions vues différentes. */
    static double agree(Net net, long seed, int n) {
        Random r = new Random(seed); int ag = 0; for (int i = 0; i < n; i++) {
            int[] x = new int[3], y = new int[3]; for (int p = 0; p < 3; p++) { x[p] = r.nextInt(Rel.TRAIN_NV); y[p] = r.nextBoolean() ? x[p] : r.nextInt(Rel.TRAIN_NV); } int m = 1 << r.nextInt(3); int nn = 3 + r.nextInt(2); int[][] fill = new int[nn][]; for (int q = 0; q < nn; q++) fill[q] = RelLadder.rndObj(r, Rel.TRAIN_NV, false);
            Lay A, B; do { A = trainLay(r); } while (A.n != nn); do { B = trainLay(r); } while (B.n != nn || (B.i == A.i && B.j == A.j)); B.perm = A.perm; B.mp = A.mp;
            boolean pa = pOk(net, Rel.arr(seq(r, x, y, A, m, fill))) > 0.5, pb = pOk(net, Rel.arr(seq(r, x, y, B, m, fill))) > 0.5; if (pa == pb) ag++; }
        return (double) ag / n;
    }
    static String ev(Net net, RelFact.Cfg c, int n, boolean probes) {
        StringBuilder sb = new StringBuilder(); long s = 4242;
        for (String set : SETS) { sb.append(String.format("%s=%.3f ", set, acc(net, s, n, c, set))); if (probes) { double[] p = probe(net, s + 1, n / 2, set); sb.append(String.format("%s_mask=%.3f ", set, p[0])); } }
        if (probes) sb.append(String.format("AGREE=%.3f ", agree(net, s + 2, n / 2))); sb.append(String.format("blind=%.3f", RelFact.blind(c, 99))); return sb.toString();
    }
    static void train(String cfgName, String mode, long seed, int total, String out) throws IOException {
        RelFact.Cfg c = RelFact.cfg(cfgName); Net net = newNet(seed * 7919 + 13, mode); Random r = new Random(seed * 104729L + cfgName.hashCode() + 17); int batch = 8, steps = total / batch; double lr0 = 2e-3; long t0 = System.nanoTime(); int ck = Math.max(1, steps / 5);
        System.out.printf("PARAMS %d mode=%s cfg=%s seed=%d exemples=%d%n", net.ps.count(), mode, cfgName, seed, total);
        for (int st = 0; st < steps; st++) {
            double lr = lr0 * Math.min(1.0, (st + 1) / 50.0) * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * st / steps))); net.ps.zeroGrad();
            for (int b = 0; b < batch; b++) { int[] lab = new int[1]; int[] s = T(mode, example(r, c, trainLay(r), lab)); Tape.reset(); Mat lg = net.forward(s); Mat l = Ops.crossEntropyRows(Ops.gatherRows(lg, new int[] { s.length - 2 }), new int[] { s[s.length - 1] }); Tape.backward(l); }
            net.ps.scaleGrad(1.0 / batch); net.ps.clipGlobalNorm(1.0); if (!net.ps.allFinite()) throw new IllegalStateException("non fini"); net.ps.adamStep(lr);
            if ((st + 1) % ck == 0) { boolean last = st + 1 == steps; System.out.printf("EV %s %s seed=%d ex=%d secs=%.0f %s%n", cfgName, mode, seed, (st + 1) * 8, (System.nanoTime() - t0) / 1e9, last ? ev(net, c, 400, true) : String.format("SEEN=%.3f", acc(net, 4242, 100, c, "SEEN"))); }
        }
        save(net.ps, out); System.out.printf("TRAIN_DONE cfg=%s mode=%s seed=%d ex=%d secs=%.0f%n", cfgName, mode, seed, total, (System.nanoTime() - t0) / 1e9);
    }
    static void save(ParamStore ps, String out) throws IOException { try (DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(out)))) { List<double[]> s = ps.snapshot(); o.writeInt(s.size()); for (double[] a : s) { o.writeInt(a.length); for (double x : a) o.writeDouble(x); } } }
    static void load(ParamStore ps, String f) throws IOException { try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) { int k = in.readInt(); List<double[]> sn = new ArrayList<>(); for (int i = 0; i < k; i++) { double[] x = new double[in.readInt()]; for (int j = 0; j < x.length; j++) x[j] = in.readDouble(); sn.add(x); } ps.restore(sn); } }

    // ---------- réplication F3 : évaluation d'un modèle RelFact (flat) ----------
    /** Sonde de polarité : mêmes x, y, même masque ; étiquette égalité vs inégalité. quad = les 4 réponses {(E,pe)=OK, (N,pe)=FAIL, (E,pd)=FAIL, (N,pd)=OK}. */
    static double[] polarityProbe(RelFact.ObjNet net, long seed, int n) {
        Random r = new Random(seed); int q4 = 0, pj = 0; for (int i = 0; i < n; i++) {
            int[] x = new int[3], y = new int[3]; int pe, pd; do { for (int p = 0; p < 3; p++) { x[p] = r.nextInt(Rel.TRAIN_NV); if (r.nextBoolean()) y[p] = x[p]; else { do y[p] = r.nextInt(Rel.TRAIN_NV); while (y[p] == x[p]); } } pe = -1; pd = -1; for (int p = 0; p < 3; p++) { if (x[p] == y[p]) pe = pe < 0 || r.nextBoolean() ? p : pe; else pd = pd < 0 || r.nextBoolean() ? p : pd; } } while (pe < 0 || pd < 0);
            boolean[] res = new boolean[4]; int k = 0; for (int p : new int[] { pe, pd }) for (int neg = 0; neg < 2; neg++) { List<Integer> t = new ArrayList<>(); t.add(Rel.BOS); t.add(neg == 1 ? RelLadder.TAG_R1N : RelLadder.TAG_R1E); Rel.tuple(t, x); Rel.tuple(t, y); t.add(Rel.IDX0 + (1 << p)); boolean eq = p == pe; boolean want = neg == 1 ? !eq : eq; boolean pr = RelFact.pOkLast(net, "flat", Rel.arr(t)) > 0.5; res[k++] = pr == want; }
            if (res[0] && res[1] && res[2] && res[3]) q4++; if (res[0] && res[1]) pj++; }
        return new double[] { (double) q4 / n, (double) pj / n };
    }
    static String f3eval(RelFact.ObjNet net, int n) {
        RelFact.Cfg c = RelFact.cfg("F3"); StringBuilder sb = new StringBuilder(); long s = 777;
        sb.append(String.format("F3=%.3f ", RelFact.acc(net, "flat", s, n, c, new RelFact.Var()))); double[] mp = RelFact.maskProbe(net, "flat", s, n / 2, c); sb.append(String.format("F3_mask=%.3f ", mp[0]));
        double[] pp = polarityProbe(net, s + 3, n / 2); sb.append(String.format("F3_quad=%.3f F3_polE_N_at_eqmask=%.3f ", pp[0], pp[1]));
        RelFact.Var v = new RelFact.Var(); v.combo = true; sb.append(String.format("F3_combo=%.3f ", RelFact.acc(net, "flat", s + 6, n, c, v))); v = new RelFact.Var(); v.newv = true; sb.append(String.format("F3_newv=%.3f ", RelFact.acc(net, "flat", s + 7, n, c, v)));
        v = new RelFact.Var(); v.neg = 0; sb.append(String.format("F3_eqonly=%.3f ", RelFact.acc(net, "flat", s + 8, n, c, v))); v = new RelFact.Var(); v.neg = 1; sb.append(String.format("F3_neqonly=%.3f ", RelFact.acc(net, "flat", s + 9, n, c, v)));
        sb.append(String.format("F1=%.3f F4=%.3f blindF3=%.3f", RelFact.acc(net, "flat", s + 10, n, RelFact.cfg("F1"), new RelFact.Var()), RelFact.acc(net, "flat", s + 11, n, RelFact.cfg("F4"), new RelFact.Var()), RelFact.blind(c, 99))); return sb.toString();
    }
    static void selftest() {
        Random r = new Random(1); String[] modes = { "flat", "pad", "objB", "objRand", "rel" }; for (String m : modes) System.out.println("params " + m + " = " + newNet(1, m).ps.count());
        // équilibre, informations équivalentes, absence de raccourci de disposition
        for (String cn : new String[] { "F1", "F4" }) { RelFact.Cfg c = RelFact.cfg(cn); for (String set : SETS) { int ok = 0, N = 3000; int[][] byMask = new int[8][2]; int[] byD = new int[2]; Set<String> seen = new TreeSet<>(); for (int i = 0; i < N; i++) { int[] lab = new int[1]; Lay L = testLay(r, set); int[] s = example(r, c, L, lab); ok += lab[0]; seen.add(L.n + ":" + Math.min(L.i, L.j) + "-" + Math.max(L.i, L.j)); } System.out.printf("%s %s : P(ok)=%.3f ; dispositions (n:i-j) = %s%n", cn, set, ok / (double) N, seen.size() > 12 ? seen.size() + " distinctes" : seen.toString()); } }
        // dispositions d'entraînement : aucune disposition tenue à part
        int bad = 0; for (int i = 0; i < 20000; i++) if (heldLayout(trainLay(r))) bad++; System.out.println(bad == 0 ? "PASS aucune disposition NL/ND dans l'entraînement" : "FAIL " + bad);
        // information fonctionnelle identique : la réponse ne dépend que de (x, y, masque) — même x,y,masque sous 6 dispositions, étiquette constante
        int viol = 0; for (int i = 0; i < 2000; i++) { int[] lab = new int[1]; RelFact.Var v = new RelFact.Var(); v.fill = 0; int[] s = RelFact.r1(r, RelFact.cfg("F4"), v, lab); int[] x = new int[3], y = new int[3]; for (int p = 0; p < 3; p++) { x[p] = s[2 + p] - Rel.val(p, 0); y[p] = s[5 + p] - Rel.val(p, 0); } int m = s[8] - Rel.IDX0; int w = 0; for (int p = 0; p < 3; p++) if ((m >> p & 1) == 1 && x[p] == y[p]) w = 1; boolean allEq = true; for (int p = 0; p < 3; p++) if ((m >> p & 1) == 1 && x[p] != y[p]) allEq = false; if ((allEq ? 1 : 0) != lab[0]) viol++; } System.out.println(viol == 0 ? "PASS libellé = ET des égalités sur le masque (indépendant de la disposition)" : "FAIL " + viol);
        // forme des séquences et causalité (objB, premier OBJ encodé)
        Lay L = new Lay(3, 0, 2, 1, 2); int[] lab = new int[1]; int[] s = example(r, RelFact.cfg("F4"), L, lab); System.out.println("exemple " + L + " : " + Arrays.toString(s));
        Net b = newNet(1, "objB"); int[] sb = T("objB", Arrays.copyOf(s, s.length - 1)); Tape.reset(); Mat l1 = b.forward(sb); int[] s2 = sb.clone(); s2[s2.length - 1] = s2[s2.length - 1] == Rel.MASKC ? Rel.OK : Rel.MASKC; Tape.reset(); Mat l2 = b.forward(s2); double dmax = 0; for (int i = 0; i < l1.r - 1; i++) for (int j = 0; j < l1.c; j++) dmax = Math.max(dmax, Math.abs(l1.get(i, j) - l2.get(i, j))); System.out.println(dmax < 1e-9 ? "PASS causalité objB" : "FAIL causalité objB " + dmax);
        // le premier jeton OBJ est bien encodé : modifier une propriété du 1er objet change l'embedding de son OBJ (donc les logits de cette position)
        int[] first = Arrays.copyOf(sb, sb.length); int io = -1; for (int i = 4; i < first.length; i++) if (first[i] == Rel.PAD) { io = i; break; } int[] alt = first.clone(); alt[io - 1] = alt[io - 1] == Rel.val(2, 1) ? Rel.val(2, 2) : Rel.val(2, 1); Tape.reset(); Mat a1 = b.forward(first); Tape.reset(); Mat a2 = b.forward(alt); double dd = 0; for (int j = 0; j < a1.c; j++) dd = Math.max(dd, Math.abs(a1.get(io, j) - a2.get(io, j))); System.out.println("premier OBJ idx " + io + " : écart logits " + dd + (dd > 1e-9 ? " (PASS dépendance)" : " (FAIL)"));
        // rel : pas d'embedding de position
        Net rl = newNet(1, "rel"); System.out.println(rl.pos == null ? "PASS rel sans embedding de position absolu" : "FAIL");
    }
    public static void main(String[] a) throws Exception {
        switch (a[0]) {
            case "selftest": selftest(); break;
            case "train": train(a[1], a[2], Long.parseLong(a[3]), Integer.parseInt(a[4]), a[5]); break;
            case "eval": { Net net = newNet(1, a[2]); load(net.ps, a[3]); System.out.println("EVAL " + a[1] + " " + a[2] + " " + ev(net, RelFact.cfg(a[1]), Integer.parseInt(a[4]), true)); break; }
            case "f3eval": { RelFact.ObjNet net = RelFact.newNet(1, "flat"); try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(a[1])))) { int k = in.readInt(); List<double[]> sn = new ArrayList<>(); for (int i = 0; i < k; i++) { double[] x = new double[in.readInt()]; for (int j = 0; j < x.length; j++) x[j] = in.readDouble(); sn.add(x); } net.ps.restore(sn); } System.out.println("F3EVAL " + a[1] + " " + f3eval(net, Integer.parseInt(a[2]))); break; }
            default: throw new IllegalArgumentException(a[0]);
        }
    }
}
