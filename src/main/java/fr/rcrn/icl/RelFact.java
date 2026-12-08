package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V20 ICL-01a″ — suite du diagnostic : expérience factorielle sur R1 (F0–F7), architectures R-A (plate), pad (contrôle de longueur), R-B (jeton d'objet appris) et R-B-rand (regroupement erroné),
 * contrôles privilégiés O1–O3, curriculum interne (MIX / CUM / SEQ), R1+R2.
 * PRÉDISPOSITION ARCHITECTURALE (R-B) : le regroupement des trois propriétés en un objet est fourni par la structure de la séquence (un jeton OBJ inséré après chaque triplet) ; le vecteur d'objet est une fonction APPRISE (MLP partagé) des
 * embeddings des trois jetons de propriété précédents ; les jetons de propriété restent accessibles. Ce n'est pas une découverte autonome des objets. Aucune comparaison, aucun mécanisme, aucune réponse n'est fournie.
 */
public final class RelFact {
    // ---------- réseau ----------
    static final class ObjNet {
        final ParamStore ps = new ParamStore(); final int vocab, d, maxLen; final String mode; final Embedding tok, pos; final ContextualAttention[] att; final LayerNormLayer[] ln1, ln2; final Mlp[] ff; final LayerNormLayer lnf; final Linear out; Mlp enc;
        ObjNet(int vocab, int d, int heads, int layers, int dff, int maxLen, long seed, String mode) {
            Random rnd = new Random(seed); this.vocab = vocab; this.d = d; this.maxLen = maxLen; this.mode = mode;
            tok = new Embedding(ps, "a.tok", vocab, d, rnd); pos = new Embedding(ps, "a.pos", maxLen, d, rnd);
            att = new ContextualAttention[layers]; ln1 = new LayerNormLayer[layers]; ln2 = new LayerNormLayer[layers]; ff = new Mlp[layers];
            for (int l = 0; l < layers; l++) { att[l] = new ContextualAttention(ps, "a.att" + l, d, heads, 0, false, false, rnd); ln1[l] = new LayerNormLayer(ps, "a.ln1_" + l, d); ln2[l] = new LayerNormLayer(ps, "a.ln2_" + l, d); ff[l] = new Mlp(ps, "a.ff" + l, d, dff, d, rnd); }
            lnf = new LayerNormLayer(ps, "a.lnf", d); out = new Linear(ps, "a.out", d, vocab, rnd);
            if (mode.equals("objB") || mode.equals("objRand")) enc = new Mlp(ps, "a.enc", 3 * d, dff, d, rnd);
        }
        Mat forward(int[] tokens) {
            int t = tokens.length; if (t > maxLen) throw new IllegalArgumentException("trop long " + t); int[] p = new int[t]; for (int i = 0; i < t; i++) p[i] = i;
            Mat te = tok.lookup(tokens), x0 = te;
            if (enc != null) {
                int[] g0 = new int[t], g1 = new int[t], g2 = new int[t]; double[][] m = new double[t][d], nm = new double[t][d];
                for (int i = 0; i < t; i++) { boolean ob = tokens[i] == Rel.PAD && i >= 6; if (ob) { if (mode.equals("objB")) { g0[i] = i - 3; g1[i] = i - 2; g2[i] = i - 1; } else { g0[i] = i - 2; g1[i] = i - 1; g2[i] = Math.max(0, i - 6); } } else { g0[i] = i; g1[i] = i; g2[i] = i; } Arrays.fill(m[i], ob ? 1 : 0); Arrays.fill(nm[i], ob ? 0 : 1); }
                Mat cat = Ops.concatCols(Arrays.asList(Ops.gatherRows(te, g0), Ops.gatherRows(te, g1), Ops.gatherRows(te, g2))); Mat oe = enc.forward(cat);
                x0 = Ops.add(Ops.mul(te, Ops.constant(nm)), Ops.mul(oe, Ops.constant(m)));
            }
            Mat x = Ops.add(x0, pos.lookup(p)); double[][] causal = new double[t][t]; for (int i = 0; i < t; i++) for (int j = i + 1; j < t; j++) causal[i][j] = -1e9;
            for (int l = 0; l < att.length; l++) { Mat h = ln1[l].forward(x); x = Ops.add(x, att[l].forward(h, h, null, null, null, null, causal).out); x = Ops.add(x, ff[l].forward(ln2[l].forward(x))); }
            return out.forward(lnf.forward(x));
        }
    }
    static final int D = Integer.getInteger("rel.d", 64), LAYERS = Integer.getInteger("rel.layers", 3), DFF = Integer.getInteger("rel.dff", 128);
    static ObjNet newNet(long seed, String mode) { return new ObjNet(Rel.VOCAB, D, 4, LAYERS, DFF, 160, seed, mode); }
    /** Insère un jeton OBJ (PAD) après chaque triplet complet de jetons de valeur consécutifs (modes pad/objB/objRand). */
    static int[] T(String mode, int[] a) {
        if (mode.equals("flat")) return a; List<Integer> o = new ArrayList<>(); int run = 0;
        for (int v : a) { o.add(v); if (v >= Rel.VAL0) { run++; if (run == 3) { o.add(Rel.PAD); run = 0; } } else run = 0; } return Rel.arr(o);
    }
    static double pOkLast(ObjNet net, String mode, int[] prefix) { Tape.reset(); Mat l = net.forward(T(mode, prefix)); int last = l.r - 1; double a = l.get(last, Rel.OK), b = l.get(last, Rel.FAIL), m = Math.max(a, b); double ea = Math.exp(a - m), eb = Math.exp(b - m); return ea / (ea + eb); }

    // ---------- tâches R1 factorielles ----------
    static final class Cfg { final String name; final boolean fixed; final int minPop, maxPop, fill; final boolean negMix; Cfg(String n, boolean f, int a, int b, int fl, boolean g) { name = n; fixed = f; minPop = a; maxPop = b; fill = fl; negMix = g; } }
    static final Cfg[] CFG = { new Cfg("F0", true, 1, 1, 0, false), new Cfg("F1", false, 1, 1, 0, false), new Cfg("F2", false, 1, 1, 2, false), new Cfg("F3", false, 1, 1, 0, true), new Cfg("F4", false, 1, 3, 0, false), new Cfg("F5", false, 1, 3, 2, false), new Cfg("F6", false, 1, 3, 0, true), new Cfg("F7", false, 1, 3, -2, true) };
    static Cfg cfg(String n) { for (Cfg c : CFG) if (c.name.equals(n)) return c; return null; }
    static final class Var { boolean combo, newv; int fill = -9, gap = 0, obs = 0; int neg = -1; }
    static boolean held(int a, int b) { return RelLadder.held(a, b); }
    /** Génération équilibrée : libellé tiré d'abord, indépendamment du masque ; y construit pour le satisfaire. obs : 0 plain ; 1 = O1 (correspondances exactes fournies) ; 2 = O2 (seules les propriétés du masque ont une valeur, les autres = jeton neutre). */
    static int[] r1(Random r, Cfg c, Var v, int[] lab) {
        boolean neg = v.neg >= 0 ? v.neg == 1 : c.negMix && r.nextBoolean(); int nv = v.newv ? Rel.NV : Rel.TRAIN_NV; int fill = v.fill != -9 ? v.fill : c.fill == -2 ? r.nextInt(3) : c.fill; boolean special = v.combo || v.newv;
        boolean wantOk = r.nextBoolean(); int k = c.minPop + r.nextInt(c.maxPop - c.minPop + 1); int m = 0; if (c.fixed) m = 1; else while (Integer.bitCount(m) < k) m |= 1 << r.nextInt(3); int tries = 0;
        while (true) {
            if (++tries > 300) { wantOk = r.nextBoolean(); m = 0; if (c.fixed) m = 1; else while (Integer.bitCount(m) < k) m |= 1 << r.nextInt(3); tries = 0; }
            int[] mp = new int[3]; int cnt = 0; for (int p = 0; p < 3; p++) if ((m >> p & 1) == 1) mp[cnt++] = p; int star = mp[r.nextInt(cnt)]; int[] x = new int[3], y = new int[3]; boolean[] eqv = new boolean[3];
            for (int p = 0; p < 3; p++) {
                x[p] = r.nextInt(nv); boolean eq; if ((m >> p & 1) == 1) { boolean sat = wantOk ? true : (p == star ? false : r.nextBoolean()); eq = neg ? !sat : sat; } else eq = r.nextBoolean(); eqv[p] = eq;
                if (eq) y[p] = x[p]; else { int yy; int g = 0; do { yy = r.nextInt(nv); g++; } while ((yy == x[p] || (!special && (held(x[p], yy) || held(yy, x[p])))) && g < 1000); y[p] = yy; }
            }
            if (!special) { /* construction sans rejet : aucune paire inconnue, aucune valeur inédite */ } else {
                boolean anyHeld = false, anyNew = false; for (int p = 0; p < 3; p++) { if (held(x[p], y[p]) || held(y[p], x[p])) anyHeld = true; if (x[p] >= Rel.TRAIN_NV || y[p] >= Rel.TRAIN_NV) anyNew = true; }
                if (v.newv) { if (!anyNew) continue; } else if (anyNew) continue; if (v.combo) { if (!anyHeld) continue; } else if (!v.newv && anyHeld) continue;
            }
            List<Integer> t = new ArrayList<>(); t.add(Rel.BOS); t.add(neg ? RelLadder.TAG_R1N : RelLadder.TAG_R1E);
            if (v.obs == 2) { for (int p = 0; p < 3; p++) t.add((m >> p & 1) == 1 ? Rel.val(p, x[p]) : Rel.MASKC); } else Rel.tuple(t, x);
            for (int q = 0; q < fill; q++) Rel.tuple(t, RelLadder.rndObj(r, Rel.TRAIN_NV, false)); for (int q = 0; q < v.gap * 3; q++) t.add(Rel.MASKC);
            if (v.obs == 2) { for (int p = 0; p < 3; p++) t.add((m >> p & 1) == 1 ? Rel.val(p, y[p]) : Rel.MASKC); } else Rel.tuple(t, y);
            if (v.obs == 1) for (int p = 0; p < 3; p++) t.add(eqv[p] ? Rel.OK : Rel.FAIL);
            t.add(Rel.IDX0 + m); t.add(wantOk ? Rel.OK : Rel.FAIL); lab[0] = wantOk ? 1 : 0; return Rel.arr(t);
        }
    }
    /** O3 : R2 avec, après la requête, 15 drapeaux (une paire = succès sous P) ; l'action finale reste à décider. */
    static int[] r2o3(Random r, boolean newv, int[] lab) {
        Rel.Inst b = Rel.base(r, newv); List<Integer> t = RelLadder.r2prefix(b); List<int[]> pl = Rel.pairs(); for (int[] pr : pl) t.add(pr[0] == b.ai() && pr[1] == b.aj() ? Rel.OK : Rel.FAIL); t.add(Rel.ACT);
        int[] pr; if (r.nextBoolean()) pr = new int[] { b.ai(), b.aj() }; else do pr = pl.get(r.nextInt(pl.size())); while (pr[0] == b.ai() && pr[1] == b.aj()); int[] o = RelTool.order(pr[0], pr[1], r); boolean ok = Rel.ok(b, o[0], o[1]);
        Rel.tuple(t, b.q[o[0]]); Rel.tuple(t, b.q[o[1]]); t.add(ok ? Rel.OK : Rel.FAIL); lab[0] = ok ? 1 : 0; return Rel.arr(t);
    }
    static int[] r2(Random r, String task, int[] lab) { if (task.equals("O3")) return r2o3(r, false, lab); return RelLadder.r2(r, false, new ArrayList<>(), lab, new int[2]); }
    static int[] example(String task, Random r) {
        Cfg c = cfg(task); int[] lab = new int[1];
        if (c != null) return r1(r, c, new Var(), lab);
        if (task.equals("O1")) { Var v = new Var(); v.obs = 1; return r1(r, cfg("F7"), v, lab); }
        if (task.equals("O2")) { Var v = new Var(); v.obs = 2; return r1(r, cfg("F7"), v, lab); }
        return r2(r, task, lab);
    }

    // ---------- évaluation ----------
    static double acc(ObjNet net, String mode, long seed, int n, Cfg c, Var v) {
        Random r = new Random(seed); int ok = 0; for (int i = 0; i < n; i++) { int[] lab = new int[1]; int[] s = r1(r, c, v, lab); if ((pOkLast(net, mode, Arrays.copyOf(s, s.length - 1)) > 0.5 ? 1 : 0) == lab[0]) ok++; } return (double) ok / n;
    }
    /** Référence « aveugle au masque » : meilleur seuil sur le nombre de propriétés égales (ou différentes), optimisé a posteriori (optimiste). */
    static double blind(Cfg c, long seed) {
        Random r = new Random(seed); int N = 4000; int[][] cnt = new int[2][4]; int[][] tot = new int[2][4]; // [neg][k]
        for (int i = 0; i < N; i++) { int[] lab = new int[1]; int[] s = r1(r, c, new Var(), lab); boolean neg = s[1] == RelLadder.TAG_R1N; int[] x = Arrays.copyOfRange(s, 2, 5), y = Arrays.copyOfRange(s, s.length - 5 - 0, s.length - 2); int e = 0; for (int p = 0; p < 3; p++) if (x[p] == y[p]) e++; int k = neg ? 3 - e : e; cnt[neg ? 1 : 0][k] += lab[0]; tot[neg ? 1 : 0][k]++; }
        // y : les trois jetons avant le masque (cas plain) ; on prend le meilleur seuil global
        double best = 0; for (int th = 0; th <= 4; th++) { int good = 0, all = 0; for (int g = 0; g < 2; g++) for (int k = 0; k < 4; k++) { all += tot[g][k]; good += (k >= th) ? cnt[g][k] : tot[g][k] - cnt[g][k]; } best = Math.max(best, (double) good / all); } return best;
    }
    /** Sonde contrefactuelle de masque : mêmes x, y, masque 1 sur une propriété égale (OK), masque 2 sur une différente (FAIL). {jointe, égal, différent}. */
    static double[] maskProbe(ObjNet net, String mode, long seed, int n, Cfg cf) {
        Random r = new Random(seed); int j = 0, a = 0, b = 0; for (int i = 0; i < n; i++) {
            int[] x = new int[3], y = new int[3]; int pe, pd; do { for (int p = 0; p < 3; p++) { x[p] = r.nextInt(Rel.TRAIN_NV); if (r.nextBoolean()) y[p] = x[p]; else { do y[p] = r.nextInt(Rel.TRAIN_NV); while (y[p] == x[p]); } } pe = -1; pd = -1; for (int p = 0; p < 3; p++) { if (x[p] == y[p]) pe = pe < 0 || r.nextBoolean() ? p : pe; else pd = pd < 0 || r.nextBoolean() ? p : pd; } } while (pe < 0 || pd < 0);
            int fl = cf.fill == -2 ? r.nextInt(3) : cf.fill; boolean o1 = false, o2 = false; for (int k = 0; k < 2; k++) { List<Integer> t = new ArrayList<>(); t.add(Rel.BOS); t.add(RelLadder.TAG_R1E); Rel.tuple(t, x); for (int q = 0; q < fl; q++) Rel.tuple(t, RelLadder.rndObj(r, Rel.TRAIN_NV, false)); Rel.tuple(t, y); t.add(Rel.IDX0 + (1 << (k == 0 ? pe : pd))); double pk = pOkLast(net, mode, Rel.arr(t)); if (k == 0) o1 = pk > 0.5; else o2 = pk <= 0.5; }
            if (o1) a++; if (o2) b++; if (o1 && o2) j++; }
        return new double[] { (double) j / n, (double) a / n, (double) b / n };
    }
    static double[] r2eval(ObjNet net, String mode, String task, long seed, int n, int nd) {
        Random r = new Random(seed); int c = 0; for (int i = 0; i < n; i++) { int[] lab = new int[1]; int[] s = r2(r, task, lab); if ((pOkLast(net, mode, Arrays.copyOf(s, s.length - 1)) > 0.5 ? 1 : 0) == lab[0]) c++; }
        int d = 0; Random q = new Random(seed + 1); for (int i = 0; i < nd; i++) {
            Rel.Inst b = Rel.base(q, false); List<Integer> pre = RelLadder.r2prefix(b); if (task.equals("O3")) for (int[] pr : Rel.pairs()) pre.add(pr[0] == b.ai() && pr[1] == b.aj() ? Rel.OK : Rel.FAIL); pre.add(Rel.ACT); double bp = -1; int[] bpair = null;
            for (int[] pr : Rel.pairs()) { double p = 0; for (int o = 0; o < 2; o++) { List<Integer> t = new ArrayList<>(pre); int a = o == 0 ? pr[0] : pr[1], bb = o == 0 ? pr[1] : pr[0]; Rel.tuple(t, b.q[a]); Rel.tuple(t, b.q[bb]); p += pOkLast(net, mode, Rel.arr(t)) / 2; } if (p > bp) { bp = p; bpair = pr; } }
            if (bpair[0] == b.ai() && bpair[1] == b.aj()) d++; }
        return new double[] { (double) c / n, (double) d / nd };
    }
    static String ev(ObjNet net, String mode, String spec, boolean full, int n) {
        StringBuilder sb = new StringBuilder(); long s = 777; Set<String> tasks = new LinkedHashSet<>(taskList(spec));
        for (String tk : tasks) {
            Cfg c = cfg(tk);
            if (c != null) { sb.append(String.format("%s=%.3f ", tk, acc(net, mode, s, n, c, new Var()))); if (!c.fixed) { double[] mp = maskProbe(net, mode, s, n, c); sb.append(String.format("%s_mask=%.3f ", tk, mp[0])); } }
            else if (tk.equals("O1") || tk.equals("O2")) { Var v = new Var(); v.obs = tk.equals("O1") ? 1 : 2; sb.append(String.format("%s=%.3f ", tk, acc(net, mode, s, n, cfg("F7"), v))); }
            else { double[] a = r2eval(net, mode, tk, s, n, Math.max(20, n / 5)); sb.append(String.format("%s_pair=%.3f %s_dec=%.3f ", tk, a[0], tk, a[1])); }
        }
        if (full) {
            for (Cfg c : CFG) sb.append(String.format("x%s=%.3f ", c.name, acc(net, mode, s + 5, n, c, new Var())));
            for (String tk : new String[] { "F1", "F7" }) { Cfg c = cfg(tk); Var v = new Var(); v.combo = true; sb.append(String.format("%s_combo=%.3f ", tk, acc(net, mode, s + 6, n, c, v))); v = new Var(); v.newv = true; sb.append(String.format("%s_newv=%.3f ", tk, acc(net, mode, s + 7, n, c, v)));
                for (int f : new int[] { 0, 2, 5 }) { v = new Var(); v.fill = f; sb.append(String.format("%s_distr%d=%.3f ", tk, f, acc(net, mode, s + 8, n, c, v))); } for (int g : new int[] { 2, 5 }) { v = new Var(); v.gap = g; v.fill = 0; sb.append(String.format("%s_gap%d=%.3f ", tk, g, acc(net, mode, s + 9, n, c, v))); } }
            for (Cfg c : CFG) sb.append(String.format("blind%s=%.3f ", c.name, blind(c, 99)));
        }
        return sb.toString();
    }

    // ---------- plans d'entraînement ----------
    static List<String> taskList(String spec) { int i = spec.indexOf(':'); String body = i >= 0 ? spec.substring(i + 1) : spec; return Arrays.asList(body.split(",")); }
    static List<String> schedule(String spec, int total, Random r) {
        List<String> tk = taskList(spec); String kind = spec.indexOf(':') >= 0 ? spec.substring(0, spec.indexOf(':')) : "MIX"; int n = tk.size(), q = total / n; List<String> out = new ArrayList<>();
        if (kind.equals("SEQ")) { for (String t : tk) for (int i = 0; i < q; i++) out.add(t); return out; }
        if (kind.equals("CUM")) { List<List<String>> st = new ArrayList<>(); for (int k = 0; k < n; k++) st.add(new ArrayList<>()); for (int k = 0; k < n; k++) for (int i = 0; i < q; i++) { if (k < n - 1 && r.nextDouble() < 0.3) st.get(k + 1 + r.nextInt(n - 1 - k)).add(tk.get(k)); else st.get(k).add(tk.get(k)); } for (List<String> l : st) { Collections.shuffle(l, r); out.addAll(l); } return out; }
        for (String t : tk) for (int i = 0; i < q; i++) out.add(t); Collections.shuffle(out, r); return out;
    }
    static void train(String spec, String mode, long seed, int total, String out) throws IOException {
        ObjNet net = newNet(seed * 7919 + 13, mode); Random r = new Random(seed * 104729L + spec.hashCode()); List<String> sch = schedule(spec, total, r); int batch = 8, steps = sch.size() / batch; double lr0 = 2e-3; long t0 = System.nanoTime(); int ck = Math.max(1, steps / 10);
        System.out.printf("PARAMS %d mode=%s spec=%s seed=%d exemples=%d%n", net.ps.count(), mode, spec, seed, sch.size());
        for (int st = 0; st < steps; st++) {
            double lr = lr0 * Math.min(1.0, (st + 1) / 50.0) * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * st / steps))); net.ps.zeroGrad();
            for (int b = 0; b < batch; b++) { int[] s = T(mode, example(sch.get(st * batch + b), r)); Tape.reset(); Mat lg = net.forward(s); Mat l = Ops.crossEntropyRows(Ops.gatherRows(lg, new int[] { s.length - 2 }), new int[] { s[s.length - 1] }); Tape.backward(l); }
            net.ps.scaleGrad(1.0 / batch); net.ps.clipGlobalNorm(1.0); if (!net.ps.allFinite()) throw new IllegalStateException("non fini"); net.ps.adamStep(lr);
            if ((st + 1) % ck == 0) System.out.printf("EV %s %s seed=%d ex=%d secs=%.0f %s%n", spec, mode, seed, (st + 1) * batch, (System.nanoTime() - t0) / 1e9, ev(net, mode, spec, st + 1 == steps, st + 1 == steps ? 300 : 100));
        }
        try (DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(out)))) { List<double[]> s = net.ps.snapshot(); o.writeInt(s.size()); for (double[] a : s) { o.writeInt(a.length); for (double x : a) o.writeDouble(x); } }
        System.out.printf("TRAIN_DONE spec=%s mode=%s seed=%d ex=%d secs=%.0f%n", spec, mode, seed, sch.size(), (System.nanoTime() - t0) / 1e9);
    }
    static void selftest() {
        ObjNet a = newNet(1, "flat"), b = newNet(1, "objB"), c = newNet(1, "objRand"), p = newNet(1, "pad"); Random r = new Random(1); int[] lab = new int[1]; int[] s = r1(r, cfg("F7"), new Var(), lab);
        System.out.println("params flat/pad/objB/objRand = " + a.ps.count() + "/" + p.ps.count() + "/" + b.ps.count() + "/" + c.ps.count());
        int[] sb = T("objB", s); System.out.println("len plat " + s.length + " objet " + sb.length + " OBJ=" + Arrays.stream(sb).filter(v -> v == Rel.PAD).count());
        Tape.reset(); Mat l = b.forward(sb); System.out.println("forward objB " + l.r + "x" + l.c); Tape.reset(); System.out.println("forward rand " + c.forward(sb).r);
        // causalité : modifier le dernier jeton ne change pas les logits des positions précédentes (mode objB)
        int[] s2 = sb.clone(); s2[s2.length - 1] = s2[s2.length - 1] == Rel.OK ? Rel.FAIL : Rel.OK; Tape.reset(); Mat l2 = b.forward(s2); double dmax = 0; for (int i = 0; i < l.r - 1; i++) for (int j = 0; j < l.c; j++) dmax = Math.max(dmax, Math.abs(l.get(i, j) - l2.get(i, j)));
        System.out.println(dmax < 1e-9 ? "PASS causalité objB (écart " + dmax + ")" : "FAIL causalité objB " + dmax);
        // équilibre et absence de raccourci de masque
        for (Cfg cf : CFG) { int ok = 0; int[][] mk = new int[8][2]; for (int i = 0; i < 6000; i++) { int[] lb = new int[1]; int[] q = r1(r, cf, new Var(), lb); ok += lb[0]; mk[q[q.length - 2] - Rel.IDX0][lb[0]]++; } double dev = 0; for (int m = 1; m < 8; m++) if (mk[m][0] + mk[m][1] > 200) dev = Math.max(dev, Math.abs((double) mk[m][1] / (mk[m][0] + mk[m][1]) - 0.5)); System.out.printf("%s : P(ok)=%.3f ; écart max P(ok|masque)-0,5 = %.3f ; référence aveugle au masque %.3f%n", cf.name, ok / 6000.0, dev, blind(cf, 1)); }
    }
    public static void main(String[] a) throws Exception {
        switch (a[0]) {
            case "selftest": selftest(); break;
            case "eval": { ObjNet net = newNet(1, a[2]); try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(a[3])))) { int k = in.readInt(); List<double[]> sn = new ArrayList<>(); for (int i = 0; i < k; i++) { double[] x = new double[in.readInt()]; for (int j = 0; j < x.length; j++) x[j] = in.readDouble(); sn.add(x); } net.ps.restore(sn); } System.out.println("EVAL " + a[1] + " " + a[2] + " " + ev(net, a[2], a[1], true, Integer.parseInt(a[4]))); break; }
            case "train": train(a[1], a[2], Long.parseLong(a[3]), Integer.parseInt(a[4]), a[5]); break;
            default: throw new IllegalArgumentException(a[0]);
        }
    }
}
