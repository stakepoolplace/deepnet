package fr.rcrn.icl;

import fr.rcrn.evaluation.baseline.SequenceTransformer;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V20 ICL-01a″ — diagnostic développemental (échelle R0–R5, régimes J0/J1/J2, audit des instruments).
 * Tâches (même vocabulaire que Rel) : R0 reconnaissance d'une propriété ; R1 comparaison de deux objets sur un masque de propriétés (égalité / inégalité, distance, valeurs inédites) ;
 * R2 conséquence d'une action quand le mécanisme P est fourni (information privilégiée : instrument diagnostique uniquement) ; R3 identification à partir d'une expérience (catégorie S) ;
 * R4 intégration D/N/M. R5 (leurres, valeurs inédites) n'est évalué qu'en fin d'entraînement. Aucun leurre à l'entraînement dans ce diagnostic (difficulté réduite, instrument).
 */
public final class RelLadder {
    static final int TAG_R0 = 8, TAG_R1E = 14, TAG_R1N = 15, TAG_R2 = 22;
    static final int[] QUOTA = { 10000, 50000, 50000, 60000, 100000 };

    // ---------- helpers ----------
    static boolean held(int a, int b) { return a != b && (a * 3 + b) % 5 == 0; }
    static boolean heldObj(int[] x) { return (x[0] * 7 + x[1] * 3 + x[2]) % 5 == 0; }
    static int[] rndObj(Random r, int nv, boolean wantHeld) { int[] x = new int[3]; do { for (int p = 0; p < 3; p++) x[p] = r.nextInt(nv); } while (heldObj(x) != wantHeld); return x; }

    /** R0 : BOS TAG obj p -> valeur. wantHeld : objets non vus (combinaisons inédites de valeurs connues). */
    static int[] r0(Random r, boolean wantHeld, List<Integer> pos) {
        int[] x = rndObj(r, Rel.TRAIN_NV, wantHeld); int p = r.nextInt(3); List<Integer> t = new ArrayList<>(); t.add(Rel.BOS); t.add(TAG_R0); Rel.tuple(t, x); t.add(Rel.IDX0 + p); t.add(Rel.val(p, x[p]));
        pos.add(t.size() - 2); return Rel.arr(t);
    }
    /** Variante de R1. */
    static final class R1v { boolean combo, newv, neg; int fill = -1, minPop = 1; R1v(boolean c, boolean n, int f, boolean g, int mp) { combo = c; newv = n; fill = f; neg = g; minPop = mp; } }
    static final R1v R1_TRAIN = new R1v(false, false, -1, false, 1);
    /** retourne seq avec label en dernière position ; label dans lab[0] (1 = OK). */
    static final boolean SIMPLE = Boolean.getBoolean("lad.simple"), SHARED = Boolean.getBoolean("lad.shared");
    /** Remappage optionnel « valeur partagée entre propriétés » (la propriété n'est portée que par la position) : R0/R1 uniquement. */
    static int[] rm(int[] t) { if (!SHARED) return t; int[] o = t.clone(); for (int i = 0; i < o.length; i++) if (o[i] >= Rel.VAL0) o[i] = Rel.VAL0 + (o[i] - Rel.VAL0) % Rel.NV; return o; }
    /** Génération sans raccourci marginal : le libellé est tiré d'abord, indépendamment du masque ; y est construit pour le satisfaire (le nombre de propriétés du masque ne prédit pas le libellé). */
    static int[] r1(Random r, R1v v, List<Integer> pos, int[] lab, boolean trainMix) {
        boolean neg = SIMPLE ? false : trainMix ? r.nextDouble() < 0.25 : v.neg; int nv = v.newv ? Rel.NV : Rel.TRAIN_NV; int fill = SIMPLE ? 0 : v.fill >= 0 ? v.fill : r.nextInt(3);
        while (true) {
            boolean wantOk = r.nextBoolean(); int m = SIMPLE ? 1 << r.nextInt(3) : 1 + r.nextInt(7); if (!SIMPLE && Integer.bitCount(m) < v.minPop) continue; int[] mp = new int[3]; int c = 0; for (int p = 0; p < 3; p++) if ((m >> p & 1) == 1) mp[c++] = p;
            int star = mp[r.nextInt(c)]; int[] x = new int[3], y = new int[3];
            for (int p = 0; p < 3; p++) {
                x[p] = r.nextInt(nv); boolean eq;
                if ((m >> p & 1) == 1) { // propriété du masque : « satisfait » = égal (neg faux) ou différent (neg vrai)
                    boolean sat = wantOk ? true : (p == star ? false : r.nextBoolean()); eq = neg ? !sat : sat;
                } else eq = r.nextBoolean();
                if (eq) y[p] = x[p]; else { do y[p] = r.nextInt(nv); while (y[p] == x[p]); }
            }
            boolean anyHeld = false, anyNew = false; for (int p = 0; p < 3; p++) { if (held(x[p], y[p]) || held(y[p], x[p])) anyHeld = true; if (x[p] >= Rel.TRAIN_NV || y[p] >= Rel.TRAIN_NV) anyNew = true; }
            if (v.newv) { if (!anyNew) continue; } else if (anyNew) continue; if (v.combo) { if (!anyHeld) continue; } else if (!v.newv && anyHeld) continue;
            List<Integer> t = new ArrayList<>(); t.add(Rel.BOS); t.add(neg ? TAG_R1N : TAG_R1E); Rel.tuple(t, x); for (int k = 0; k < fill; k++) Rel.tuple(t, rndObj(r, Rel.TRAIN_NV, false)); Rel.tuple(t, y); t.add(Rel.IDX0 + m);
            t.add(wantOk ? Rel.OK : Rel.FAIL); lab[0] = wantOk ? 1 : 0; pos.add(t.size() - 2); return Rel.arr(t);
        }
    }
    /** R2 : BOS TAG IDX(P) q(18) ACT x y -> OK/FAIL. pair : 50 % la bonne paire. */
    static int[] r2(Random r, boolean newv, List<Integer> pos, int[] lab, int[] pairOut) {
        Rel.Inst b = Rel.base(r, newv); List<Integer> t = new ArrayList<>(); t.add(Rel.BOS); t.add(TAG_R2); t.add(Rel.IDX0 + b.P); for (int k = 0; k < Rel.NOBJ; k++) Rel.tuple(t, b.q[k]); t.add(Rel.ACT);
        int[] pr; if (r.nextBoolean()) pr = new int[] { b.ai(), b.aj() }; else { List<int[]> l = Rel.pairs(); do pr = l.get(r.nextInt(l.size())); while (pr[0] == b.ai() && pr[1] == b.aj()); }
        int[] o = RelTool.order(pr[0], pr[1], r); boolean ok = Rel.ok(b, o[0], o[1]); Rel.tuple(t, b.q[o[0]]); Rel.tuple(t, b.q[o[1]]); t.add(ok ? Rel.OK : Rel.FAIL); lab[0] = ok ? 1 : 0; pos.add(t.size() - 2); pairOut[0] = o[0]; pairOut[1] = o[1];
        return Rel.arr(t);
    }
    /** R2 prefix pour l'instance b (sans action), pour le décodage. */
    static List<Integer> r2prefix(Rel.Inst b) { List<Integer> t = new ArrayList<>(); t.add(Rel.BOS); t.add(TAG_R2); t.add(Rel.IDX0 + b.P); for (int k = 0; k < Rel.NOBJ; k++) Rel.tuple(t, b.q[k]); return t; }
    static Rel.Inst gen34(Random r, int task) {
        if (task == 3) return Rel.gen("S", r, false, false);
        double u = r.nextDouble(); return Rel.gen(u < 0.45 ? "D" : u < 0.75 ? "N" : "M", r, false, false);
    }

    static int[] example(int task, Random r, List<Integer> pos) {
        switch (task) {
            case 0: return rm(r0(r, false, pos));
            case 1: return rm(r1(r, R1_TRAIN, pos, new int[1], true));
            case 2: return r2(r, false, pos, new int[1], new int[2]);
            default: { Rel.Inst in = gen34(r, task); String mode = RelTool.TRAIN_MODES[r.nextInt(RelTool.TRAIN_MODES.length)]; return RelTool.policySeq(in, mode, r, pos); }
        }
    }

    // ---------- évaluation ----------
    static double pOkLast(SequenceTransformer net, int[] prefix) { Tape.reset(); Mat l = net.forward(prefix); int last = l.r - 1; double a = l.get(last, Rel.OK), b = l.get(last, Rel.FAIL), m = Math.max(a, b); double ea = Math.exp(a - m), eb = Math.exp(b - m); return ea / (ea + eb); }
    static double evR0(SequenceTransformer net, long seed, int n, boolean wantHeld) {
        Random r = new Random(seed); int c = 0; for (int i = 0; i < n; i++) { List<Integer> pos = new ArrayList<>(); int[] s = r0(r, wantHeld, pos); int[] pre = rm(Arrays.copyOf(s, s.length - 1)); Tape.reset(); Mat l = net.forward(pre); int best = 0; for (int v = 0; v < Rel.VOCAB; v++) if (l.get(pre.length - 1, v) > l.get(pre.length - 1, best)) best = v; if (best == s[s.length - 1]) c++; } return (double) c / n;
    }
    static double evR1(SequenceTransformer net, long seed, int n, R1v v) {
        Random r = new Random(seed); int c = 0; for (int i = 0; i < n; i++) { int[] lab = new int[1]; int[] s = r1(r, v, new ArrayList<>(), lab, false); double p = pOkLast(net, rm(Arrays.copyOf(s, s.length - 1))); if ((p > 0.5 ? 1 : 0) == lab[0]) c++; } return (double) c / n;
    }
    /** Sonde de sensibilité au masque : mêmes x, y ; masque 1 sur une propriété égale (OK), masque 2 sur une propriété différente (FAIL). Retourne {exactitude jointe, exactitude égal, exactitude différent}. Un modèle aveugle au masque a 0 en jointe. */
    static double[] evR1mask(SequenceTransformer net, long seed, int n) {
        Random r = new Random(seed); int j = 0, a = 0, b = 0; for (int i = 0; i < n; i++) {
            int[] x = new int[3], y = new int[3]; int pe, pd; do { for (int p = 0; p < 3; p++) { x[p] = r.nextInt(Rel.TRAIN_NV); if (r.nextBoolean()) y[p] = x[p]; else { do y[p] = r.nextInt(Rel.TRAIN_NV); while (y[p] == x[p]); } } pe = -1; pd = -1; for (int p = 0; p < 3; p++) { if (x[p] == y[p]) pe = pe < 0 || r.nextBoolean() ? p : pe; else pd = pd < 0 || r.nextBoolean() ? p : pd; } } while (pe < 0 || pd < 0);
            boolean ok1 = false, ok2 = false; for (int k = 0; k < 2; k++) { List<Integer> t = new ArrayList<>(); t.add(Rel.BOS); t.add(TAG_R1E); Rel.tuple(t, x); Rel.tuple(t, y); t.add(Rel.IDX0 + (1 << (k == 0 ? pe : pd))); double pk = pOkLast(net, rm(Rel.arr(t))); if (k == 0) ok1 = pk > 0.5; else ok2 = pk <= 0.5; }
            if (ok1) a++; if (ok2) b++; if (ok1 && ok2) j++; }
        return new double[] { (double) j / n, (double) a / n, (double) b / n };
    }
    static double[] evR2(SequenceTransformer net, long seed, int n, boolean newv, int nd) {
        Random r = new Random(seed); int c = 0; for (int i = 0; i < n; i++) { int[] lab = new int[1]; int[] s = r2(r, newv, new ArrayList<>(), lab, new int[2]); double p = pOkLast(net, Arrays.copyOf(s, s.length - 1)); if ((p > 0.5 ? 1 : 0) == lab[0]) c++; }
        int d = 0; Random r2 = new Random(seed + 1); for (int i = 0; i < nd; i++) {
            Rel.Inst b = Rel.base(r2, newv); List<Integer> pre = r2prefix(b); pre.add(Rel.ACT); double bp = -1; int[] bpair = null;
            for (int[] pr : Rel.pairs()) { double p = 0; for (int o = 0; o < 2; o++) { List<Integer> t = new ArrayList<>(pre); int a = o == 0 ? pr[0] : pr[1], bb = o == 0 ? pr[1] : pr[0]; Rel.tuple(t, b.q[a]); Rel.tuple(t, b.q[bb]); p += pOkLast(net, Rel.arr(t)) / 2; } if (p > bp) { bp = p; bpair = pr; } }
            if (bpair[0] == b.ai() && bpair[1] == b.aj()) d++;
        }
        return new double[] { (double) c / n, (double) d / nd };
    }
    static double evPol(SequenceTransformer net, long seed, int n, String cat, boolean decoy, boolean newv, String mode) {
        Random r = new Random(seed); int c = 0; for (int i = 0; i < n; i++) { Rel.Inst in = Rel.gen(cat, r, decoy, newv); int[] g = RelTool.decode(net, Rel.prefix(in, mode), in); if (g[0] == in.ai() && g[1] == in.aj()) c++; } return (double) c / n;
    }
    static double evCF(SequenceTransformer net, long seed, int n) {
        Random r = new Random(seed); int c = 0; for (int i = 0; i < n; i++) { Rel.Inst[] cp = RelTool.cfPair(r); boolean ok = true; for (Rel.Inst in : cp) { int[] g = RelTool.decode(net, Rel.prefix(in, "ALL"), in); if (!(g[0] == in.ai() && g[1] == in.aj())) ok = false; } if (ok) c++; } return (double) c / n;
    }
    static String ev(SequenceTransformer net, boolean full, int np) {
        StringBuilder sb = new StringBuilder(); long s = 777;
        sb.append(String.format("R0=%.3f R0held=%.3f ", evR0(net, s, 300, false), evR0(net, s + 1, 300, true)));
        sb.append(String.format("R1std=%.3f R1combo=%.3f R1newv=%.3f R1far=%.3f R1neg=%.3f R1multi=%.3f ", evR1(net, s, 300, new R1v(false, false, -1, false, 1)), evR1(net, s, 300, new R1v(true, false, -1, false, 1)), evR1(net, s, 300, new R1v(false, true, -1, false, 1)),
                evR1(net, s, 300, new R1v(false, false, 5, false, 1)), evR1(net, s, 300, new R1v(false, false, -1, true, 1)), evR1(net, s, 300, new R1v(false, false, -1, false, 2))));
        double[] mk = evR1mask(net, s, 300); sb.append(String.format("R1mask_joint=%.3f R1mask_eq=%.3f R1mask_diff=%.3f ", mk[0], mk[1], mk[2]));
        double[] a = evR2(net, s, 300, false, np); sb.append(String.format("R2pair=%.3f R2dec=%.3f ", a[0], a[1]));
        sb.append(String.format("R3S=%.3f R4D=%.3f R4N=%.3f R4M=%.3f ", evPol(net, s, np, "S", false, false, "ALL"), evPol(net, s, np, "D", false, false, "ALL"), evPol(net, s, np, "N", false, false, "ALL"), evPol(net, s, np, "M", false, false, "ALL")));
        if (full) {
            double[] b = evR2(net, s, 300, true, np); sb.append(String.format("R2newv_pair=%.3f R2newv_dec=%.3f ", b[0], b[1]));
            sb.append(String.format("D_MASK=%.3f D_PERM=%.3f S_MASK=%.3f M_MASK=%.3f D_decoy=%.3f D_newv=%.3f CFjoint=%.3f", evPol(net, s, np, "D", false, false, "MASK"), evPol(net, s, np, "D", false, false, "PERM"), evPol(net, s, np, "S", false, false, "MASK"), evPol(net, s, np, "M", false, false, "MASK"),
                    evPol(net, s, np, "D", true, false, "ALL"), evPol(net, s, np, "D", false, true, "ALL"), evCF(net, s, np)));
        }
        return sb.toString();
    }

    // ---------- planification des régimes ----------
    static List<Integer> schedule(String reg, Random r, double scale) {
        int[] q = new int[5]; for (int k = 0; k < 5; k++) q[k] = (int) (QUOTA[k] * scale);
        boolean[] use = new boolean[5]; String base = reg;
        switch (reg) { case "CMP": use[0] = use[1] = true; break; case "BASE": use[0] = use[1] = use[2] = true; break; case "R1": use[1] = true; break; case "R2": use[2] = true; break; case "R3": use[3] = true; break; case "INT": use[3] = use[4] = true; break; default: Arrays.fill(use, true); }
        List<Integer> out = new ArrayList<>();
        if (reg.equals("J0")) { for (int k = 0; k < 5; k++) for (int i = 0; i < q[k]; i++) out.add(k); return out; }
        if (reg.equals("J1")) {
            List<List<Integer>> st = new ArrayList<>(); for (int k = 0; k < 5; k++) st.add(new ArrayList<>());
            for (int k = 0; k < 5; k++) for (int i = 0; i < q[k]; i++) { if (k < 4 && r.nextDouble() < 0.3) st.get(k + 1 + r.nextInt(4 - k)).add(k); else st.get(k).add(k); }
            for (List<Integer> l : st) { Collections.shuffle(l, r); out.addAll(l); } return out;
        }
        for (int k = 0; k < 5; k++) if (use[k]) for (int i = 0; i < q[k]; i++) out.add(k);
        Collections.shuffle(out, r); return out;
    }

    static void train(String reg, long seed, double scale, String out) throws IOException {
        SequenceTransformer net = RelTool.newNet(seed * 7919 + 13); if (System.getProperty("lad.init") != null) IclTool.load(net, new File(System.getProperty("lad.init"))); Random r = new Random(seed * 104729L + reg.hashCode()); List<Integer> sch = schedule(reg, r, scale); int batch = 8, steps = sch.size() / batch; double lr0 = 2e-3; long t0 = System.nanoTime();
        double acc = 0; int accN = 0; int[] cnt = new int[5]; int ck = Math.max(1, steps / 10);
        for (int st = 0; st < steps; st++) {
            double lr = lr0 * Math.min(1.0, (st + 1) / 50.0) * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * st / steps))); net.ps.zeroGrad(); double tot = 0;
            for (int b = 0; b < batch; b++) { int task = sch.get(st * batch + b); cnt[task]++; List<Integer> pos = new ArrayList<>(); int[] toks = example(task, r, pos); Tape.reset(); Mat l = RelTool.posLoss(net, toks, pos); tot += l.scalar(); Tape.backward(l); }
            net.ps.scaleGrad(1.0 / batch); net.ps.clipGlobalNorm(1.0); if (!net.ps.allFinite()) throw new IllegalStateException("non fini"); net.ps.adamStep(lr); acc += tot / batch; accN++;
            if ((st + 1) % 200 == 0) { System.out.printf("%s seed=%d pas %d/%d perte %.4f (%.0f s)%n", reg, seed, st + 1, steps, acc / accN, (System.nanoTime() - t0) / 1e9); acc = 0; accN = 0; }
            if ((st + 1) % ck == 0 && st + 1 < steps) System.out.printf("EV %s seed=%d step=%d/%d cnt=%s %s%n", reg, seed, st + 1, steps, Arrays.toString(cnt), ev(net, false, 40));
        }
        IclTool.save(net, new File(out)); System.out.printf("EV %s seed=%d step=%d/%d cnt=%s %s%n", reg, seed, steps, steps, Arrays.toString(cnt), ev(net, true, 60));
        System.out.printf("TRAIN_DONE cond=%s seed=%d scale=%.2f secs=%.0f%n", reg, seed, scale, (System.nanoTime() - t0) / 1e9);
    }

    // ---------- audit ----------
    static int fails = 0;
    static void chk(String name, boolean ok, String detail) { System.out.println((ok ? "PASS " : "FAIL ") + name + (detail.isEmpty() ? "" : " : " + detail)); if (!ok) fails++; }
    static Param tokTable(SequenceTransformer net) { for (Param p : net.ps.all()) if (p.r == Rel.VOCAB && p.c == RelTool.D) return p; throw new IllegalStateException("a.tok"); }
    static double rowNorm(double[] a, int row, int d) { double s = 0; for (int j = 0; j < d; j++) s += a[row * d + j] * a[row * d + j]; return Math.sqrt(s); }

    static void audit() {
        Random r = new Random(5);
        // 1. alignement entrées/cibles (politique et monde)
        boolean al = true; for (int i = 0; i < 300; i++) {
            Rel.Inst in = Rel.gen(new String[] { "S", "D", "N", "M" }[i % 4], r, i % 5 == 0, i % 7 == 0); String mode = RelTool.TRAIN_MODES[i % 4]; List<Integer> pos = new ArrayList<>(); int[] t = RelTool.policySeq(in, mode, r, pos);
            int a0 = -1; for (int k = 0; k < t.length; k++) if (t[k] == Rel.ACT) a0 = k; if (a0 != t.length - 7) { al = false; break; }
            Set<Integer> ps = new HashSet<>(pos); for (int k = a0; k < t.length - 1; k++) if (!ps.contains(k)) al = false;
            // cibles d'action = objets de la requête (dans l'un des deux ordres)
            int[] o1 = Arrays.copyOfRange(t, a0 + 1, a0 + 4), o2 = Arrays.copyOfRange(t, a0 + 4, a0 + 7); List<Integer> e1 = new ArrayList<>(), e2 = new ArrayList<>(); Rel.tuple(e1, in.q[in.ai()]); Rel.tuple(e2, in.q[in.aj()]);
            boolean f1 = Arrays.equals(o1, Rel.arr(e1)) && Arrays.equals(o2, Rel.arr(e2)), f2 = Arrays.equals(o1, Rel.arr(e2)) && Arrays.equals(o2, Rel.arr(e1)); if (!(f1 || f2)) al = false;
            // positions auxiliaires : la cible est une valeur de y d'une expérience
            for (int p : pos) if (p < a0 && !(t[p + 1] >= Rel.VAL0)) al = false;
        }
        chk("alignement politique (positions = jeton précédant la cible ; cibles = objets de l'action ; aux = valeurs y)", al, "");
        boolean aw = true; for (int i = 0; i < 300; i++) {
            Rel.Inst in = Rel.gen(new String[] { "S", "D", "N", "M" }[i % 4], r, false, false); List<Integer> pos = new ArrayList<>(); int[] t = RelTool.worldSeq(in, "ALL", r, pos, true); int n = t.length;
            if (!(t[n - 2] == Rel.OK || t[n - 2] == Rel.FAIL) || !(t[n - 1] >= Rel.EF0 && t[n - 1] <= Rel.EFN)) aw = false; if (!pos.contains(n - 3) || !pos.contains(n - 2)) aw = false;
            for (int p : pos) if (p + 1 >= n) aw = false;
        }
        chk("alignement monde (OK/FAIL puis effet ; positions dans la séquence)", aw, "");
        // 2. cohérence entraînement/inférence
        boolean ci = true; for (int i = 0; i < 300; i++) { Rel.Inst in = Rel.gen("D", r, i % 3 == 0, false); String mode = RelTool.TRAIN_MODES[i % 4]; int[] t = RelTool.policySeq(in, mode, r, new ArrayList<>()); List<Integer> pre = Rel.prefix(in, mode); pre.add(Rel.ACT); for (int k = 0; k < pre.size(); k++) if (t[k] != pre.get(k)) ci = false; }
        chk("cohérence entraînement/inférence (préfixe identique)", ci, "");
        // 3. fuite : position de la bonne paire, requête seule
        int[] hist = new int[15]; int N = 6000; Map<String, Integer> pi = new HashMap<>(); List<int[]> pl = Rel.pairs(); int leak = 0;
        for (int i = 0; i < N; i++) { Rel.Inst in = Rel.gen(new String[] { "S", "D", "N", "M" }[i % 4], r, false, false); for (int k = 0; k < 15; k++) if (pl.get(k)[0] == in.ai() && pl.get(k)[1] == in.aj()) hist[k]++; }
        int mx = 0, mn = N; for (int h : hist) { mx = Math.max(mx, h); mn = Math.min(mn, h); } chk("position de la bonne paire ≈ uniforme (15 paires)", mx < 1.25 * N / 15 && mn > 0.75 * N / 15, "min " + mn + " max " + mx + " attendu " + N / 15);
        int[] pc = new int[3]; for (int i = 0; i < N; i++) { Rel.Inst in = Rel.gen("D", r, false, false); pc[in.P]++; } chk("mécanisme P équilibré", Math.min(pc[0], Math.min(pc[1], pc[2])) > 0.28 * N, Arrays.toString(pc));
        int sameVal = 0; for (int i = 0; i < 2000; i++) { Rel.Inst in = Rel.gen("D", r, false, false); Set<Integer> cv = new HashSet<>(); for (Rel.Exp e : in.ctx) { for (int p = 0; p < 3; p++) { cv.add(Rel.val(p, e.x[p])); cv.add(Rel.val(p, e.y[p])); } } for (int[] o : in.q) for (int p = 0; p < 3; p++) if (cv.contains(Rel.val(p, o[p]))) sameVal++; }
        chk("valeurs de requête disjointes de celles du contexte (aucune copie de jeton possible)", sameVal == 0, "recouvrements " + sameVal);
        // 4. gradients : jusqu'aux jetons de conséquence du contexte ; contribution de chaque perte
        SequenceTransformer net = RelTool.newNet(3); Param tok = tokTable(net); Rel.Inst in = Rel.gen("M", r, false, false); List<Integer> ob = new ArrayList<>(); List<Integer> t = Rel.prefix(in, "MARK", null, ob); t.add(Rel.ACT); int a0 = t.size() - 1; int[] o = { in.ai(), in.aj() }; Rel.tuple(t, in.q[o[0]]); Rel.tuple(t, in.q[o[1]]); int[] toks = Rel.arr(t);
        List<Integer> pa = new ArrayList<>(); for (int k = a0; k < toks.length - 1; k++) pa.add(k); List<Integer> pb = new ArrayList<>(); for (int c : ob) pb.add(c - 1);
        net.ps.zeroGrad(); Tape.reset(); Tape.backward(RelTool.posLoss(net, toks, pa)); double gOK = rowNorm(tok.g, Rel.OK, RelTool.D), gFAIL = rowNorm(tok.g, Rel.FAIL, RelTool.D), gAct = net.ps.gradNorm(); double[] gp = tok.g.clone();
        chk("gradient de la perte d'action atteint les jetons OK/FAIL du contexte (MARK)", gOK > 1e-9 && gFAIL > 1e-9, String.format("‖g(OK)‖=%.3e ‖g(FAIL)‖=%.3e ‖g total‖=%.3e", gOK, gFAIL, gAct));
        net.ps.zeroGrad(); Tape.reset(); Tape.backward(RelTool.posLoss(net, toks, pb)); double gAux = net.ps.gradNorm(), gAuxOK = rowNorm(tok.g, Rel.OK, RelTool.D); double dot = 0, na = 0, nb = 0; for (int i = 0; i < gp.length; i++) { dot += gp[i] * tok.g[i]; na += gp[i] * gp[i]; nb += tok.g[i] * tok.g[i]; }
        chk("perte auxiliaire perceptive : contribution effective", gAux > 1e-9, String.format("‖g aux‖=%.3e (action %.3e) ; cosinus(table jetons) %.3f ; ‖g(OK)‖ par aux=%.3e", gAux, gAct, dot / Math.sqrt(na * nb + 1e-30), gAuxOK));
        // 5. surapprentissage de 16 instances fixes, puis de paires contrefactuelles
        System.out.println("-- surapprentissage (16 instances fixes S/D/N/M, perte d'action seule + aux, 700 pas × 16) --");
        overfit(false); overfit(true);
        System.out.println(fails == 0 ? "AUDIT_OK" : "AUDIT_ECHECS " + fails);
    }
    static void overfit(boolean cf) {
        Random r = new Random(11); List<Rel.Inst> ins = new ArrayList<>(); if (!cf) for (int i = 0; i < 16; i++) ins.add(Rel.gen(new String[] { "S", "D", "N", "M" }[i % 4], r, false, false)); else for (int i = 0; i < 8; i++) for (Rel.Inst x : RelTool.cfPair(r)) ins.add(x);
        SequenceTransformer net = RelTool.newNet(21); int[][] toks = new int[ins.size()][]; List<List<Integer>> ps = new ArrayList<>(); Random fr = new Random(1);
        for (int i = 0; i < ins.size(); i++) { List<Integer> p = new ArrayList<>(); toks[i] = RelTool.policySeq(ins.get(i), "ALL", new Random(100 + i), p); ps.add(p); }
        long t0 = System.nanoTime(); double last = 0;
        for (int st = 0; st < 700; st++) { net.ps.zeroGrad(); double tot = 0; for (int i = 0; i < ins.size(); i++) { Tape.reset(); Mat l = RelTool.posLoss(net, toks[i], ps.get(i)); tot += l.scalar(); Tape.backward(l); } net.ps.scaleGrad(1.0 / ins.size()); net.ps.clipGlobalNorm(1.0); net.ps.adamStep(2e-3 * Math.min(1.0, (st + 1) / 30.0)); last = tot / ins.size(); }
        int c = 0; for (Rel.Inst in : ins) { int[] g = RelTool.decode(net, Rel.prefix(in, "ALL"), in); if (g[0] == in.ai() && g[1] == in.aj()) c++; }
        int j = 0; if (cf) for (int i = 0; i + 1 < ins.size(); i += 2) { boolean a = false, b = false; int[] g0 = RelTool.decode(net, Rel.prefix(ins.get(i), "ALL"), ins.get(i)), g1 = RelTool.decode(net, Rel.prefix(ins.get(i + 1), "ALL"), ins.get(i + 1)); a = g0[0] == ins.get(i).ai() && g0[1] == ins.get(i).aj(); b = g1[0] == ins.get(i + 1).ai() && g1[1] == ins.get(i + 1).aj(); if (a && b) j++; }
        System.out.printf("%s : perte finale %.4f ; décisions correctes %d/%d%s (%.0f s)%n", cf ? "paires contrefactuelles (8 paires, même requête, P différent)" : "instances fixes", last, c, ins.size(), cf ? " ; paires jointes " + j + "/8" : "", (System.nanoTime() - t0) / 1e9);
    }
    static void emb(String wfile) throws IOException {
        SequenceTransformer net = RelTool.newNet(1); IclTool.load(net, new File(wfile)); Param tok = tokTable(net); int d = RelTool.D;
        for (int p = 0; p < 3; p++) { StringBuilder sb = new StringBuilder("propriété " + p + " normes valeurs 0..14 : "); double cs = 0; int n = 0;
            for (int v = 0; v < Rel.NV; v++) sb.append(String.format("%.2f ", rowNorm(tok.v, Rel.val(p, v), d)));
            double cosTr = 0, cosNew = 0; int ct = 0, cn = 0; for (int a = 0; a < Rel.NV; a++) for (int b = a + 1; b < Rel.NV; b++) { double dt = 0; for (int j = 0; j < d; j++) dt += tok.v[Rel.val(p, a) * d + j] * tok.v[Rel.val(p, b) * d + j]; double c = dt / (rowNorm(tok.v, Rel.val(p, a), d) * rowNorm(tok.v, Rel.val(p, b), d)); if (b < 10) { cosTr += c; ct++; } else if (a >= 10) { cosNew += c; cn++; } }
            System.out.println(sb + String.format("| cos moyen entraînées %.3f, inédites %.3f", cosTr / ct, cosNew / cn)); }
    }

    public static void main(String[] a) throws Exception {
        switch (a[0]) {
            case "audit": audit(); break;
            case "train": train(a[1], Long.parseLong(a[2]), Double.parseDouble(a[3]), a[4]); break;
            case "emb": emb(a[1]); break;
            case "eval": { SequenceTransformer net = RelTool.newNet(1); IclTool.load(net, new File(a[1])); System.out.println("EVAL " + ev(net, true, Integer.parseInt(a[2]))); break; }
            default: throw new IllegalArgumentException(a[0]);
        }
    }
}
