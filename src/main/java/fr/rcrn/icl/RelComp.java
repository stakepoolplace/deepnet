package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V20 — Instrument de composition relation × opération (PROPOSAL_V20_COMPOSITION.md, version Phase 1) : générateur constructif, oracle compositionnel, références non compositionnelles, partitions de la matrice,
 * audits de fuite/raccourci, évaluation d'un Transformer plat (RelLayout.Net, mode flat, disposition fixe).
 * Relations (6) : LT_p (x.p < y.p) et SUC_p (y.p = x.p + 1), p ∈ {0,1,2} — toutes asymétriques, de sorte que chaque opération agit sur chaque relation. Opérations (3) : ID, NEG (inversion), SWP (échange des arguments).
 * Séquence : BOS REL OP x(3) y(3) MASKC étiquette. Aucun opérateur n'est fourni : REL et OP sont des symboles arbitraires (permutation des identités par graine `ren`). Valeurs 0–9 seulement (l'ordre n'est pas apprenable pour des valeurs jamais vues).
 */
public final class RelComp {
    static final String[] RN = { "LT0", "LT1", "LT2", "SUC0", "SUC1", "SUC2" }; static final String[] ON = { "ID", "NEG", "SWP" }; static final int ID = 0, NEG = 1, SWP = 2, NR = 6, NO = 3, NV = 10;
    static int prop(int r) { return r % 3; } static boolean isLT(int r) { return r < 3; }
    static boolean R(int r, int a, int b) { return isLT(r) ? a < b : b == a + 1; }
    static final class Inst { int rel, op, label; int[] x = new int[3], y = new int[3]; String key() { return Arrays.toString(x) + Arrays.toString(y); } }
    /** Oracle compositionnel : relation puis opération, lu sur l'instance. */
    static int oracle(Inst s) { int p = prop(s.rel); int a = s.x[p], b = s.y[p]; boolean v = s.op == ID ? R(s.rel, a, b) : s.op == NEG ? !R(s.rel, a, b) : R(s.rel, b, a); return v ? 1 : 0; }
    // ---------- partitions ----------
    /** S = relations dont la cellule (r, NEG) est tenue à part ; les autres ont (r, SWP) tenue à part. ID n'est jamais tenue à part. */
    static final String[] PN = { "C1", "C2", "C3", "C4", "D1", "D2" };
    static final int[][] PS = { { 0, 1, 5 }, { 2, 3, 4 }, { 0, 2, 4 }, { 1, 3, 5 }, { 0, 3, 4 }, { 1, 2, 5 } };
    static int part(String n) { for (int i = 0; i < PN.length; i++) if (PN[i].equals(n)) return i; throw new IllegalArgumentException(n); }
    static boolean heldNeg(int p, int r) { for (int q : PS[p]) if (q == r) return true; return false; }
    static boolean held(int p, int r, int o) { return o != ID && (o == NEG) == heldNeg(p, r); }
    static List<int[]> cells(int p, boolean heldOnes) { List<int[]> l = new ArrayList<>(); for (int r = 0; r < NR; r++) for (int o = 0; o < NO; o++) if (held(p, r, o) == heldOnes) l.add(new int[] { r, o }); return l; }
    // ---------- génération constructive (libellé tiré en premier, instance construite pour le satisfaire) ----------
    static int[] pairFor(Random r, int rel, boolean v) {
        int a, b;
        if (isLT(rel)) { do { a = r.nextInt(NV); b = r.nextInt(NV); } while ((a < b) != v); return new int[] { a, b }; }
        if (v) { a = r.nextInt(NV - 1); return new int[] { a, a + 1 }; }
        while (true) { if (r.nextBoolean()) { a = r.nextInt(NV); int[] c = { a, a - 1, a + 2 }; b = c[r.nextInt(3)]; } else { a = r.nextInt(NV); b = r.nextInt(NV); } if (b >= 0 && b < NV && b != a + 1) return new int[] { a, b }; }
    }
    static Inst gen(Random r, int rel, int op) {
        boolean lab = r.nextBoolean(); boolean v = op == NEG ? !lab : lab; int[] ab = pairFor(r, rel, v); Inst s = new Inst(); s.rel = rel; s.op = op; int p = prop(rel);
        for (int q = 0; q < 3; q++) { s.x[q] = r.nextInt(NV); s.y[q] = r.nextInt(NV); } if (op == SWP) { s.x[p] = ab[1]; s.y[p] = ab[0]; } else { s.x[p] = ab[0]; s.y[p] = ab[1]; } s.label = lab ? 1 : 0; return s;
    }
    // ---------- encodage ----------
    static int[] relPerm(long ren) { int[] a = { 0, 1, 2, 3, 4, 5, 6, 7 }; if (ren != 0) shuffle(a, new Random(ren)); return a; }
    static int[] opPerm(long ren) { int[] a = { 0, 1, 2, 3 }; if (ren != 0) shuffle(a, new Random(ren * 31 + 7)); return a; }
    static void shuffle(int[] a, Random r) { for (int i = a.length - 1; i > 0; i--) { int j = r.nextInt(i + 1); int t = a[i]; a[i] = a[j]; a[j] = t; } }
    static int[] enc(Inst s, long ren, boolean withLabel) {
        List<Integer> t = new ArrayList<>(); t.add(Rel.BOS); t.add(Rel.IDX0 + relPerm(ren)[s.rel]); t.add(Rel.EF0 + opPerm(ren)[s.op]); for (int p = 0; p < 3; p++) t.add(Rel.val(p, s.x[p])); for (int p = 0; p < 3; p++) t.add(Rel.val(p, s.y[p])); t.add(Rel.MASKC); if (withLabel) t.add(s.label == 1 ? Rel.OK : Rel.FAIL); return Rel.arr(t);
    }
    static Inst dec(int[] t, long ren) {
        Inst s = new Inst(); int[] rp = relPerm(ren), op = opPerm(ren); for (int r = 0; r < NR; r++) if (Rel.IDX0 + rp[r] == t[1]) s.rel = r; for (int o = 0; o < NO; o++) if (Rel.EF0 + op[o] == t[2]) s.op = o; for (int p = 0; p < 3; p++) { s.x[p] = t[3 + p] - Rel.val(p, 0); s.y[p] = t[6 + p] - Rel.val(p, 0); } if (t.length > 10) s.label = t[10] == Rel.OK ? 1 : 0; return s;
    }
    // ---------- jeux de données ----------
    static final class Data { List<Inst> train = new ArrayList<>(), iid = new ArrayList<>(), comp = new ArrayList<>(); List<Inst[]> cfComp = new ArrayList<>(), cfIid = new ArrayList<>(); }
    static Data data(int p, int pool, int nTest) {
        Data d = new Data(); for (int[] c : cells(p, false)) { Random r = new Random(1000 + c[0] * 10 + c[1]); Set<String> keys = new HashSet<>(); while (keys.size() < pool) { Inst s = gen(r, c[0], c[1]); if (keys.add(s.key())) d.train.add(s); }
            Random q = new Random(5000 + c[0] * 10 + c[1]); int k = 0; while (k < nTest) { Inst s = gen(q, c[0], c[1]); if (keys.contains(s.key())) continue; d.iid.add(s); k++; } }
        for (int[] c : cells(p, true)) { Random q = new Random(9000 + c[0] * 10 + c[1]); for (int k = 0; k < nTest; k++) d.comp.add(gen(q, c[0], c[1])); }
        // sondes contrefactuelles : mêmes x, y ; réponse différente entre (r, ID) et (r, o)
        for (int[] c : cells(p, true)) { Random q = new Random(13000 + c[0] * 10 + c[1]); int k = 0; while (k < nTest / 2) { Inst s = gen(q, c[0], c[1]); Inst b = copy(s); b.op = ID; b.label = oracle(b); if (b.label == s.label) continue; d.cfComp.add(new Inst[] { s, b }); k++; } }
        for (int[] c : cells(p, false)) if (c[1] != ID) { Random q = new Random(17000 + c[0] * 10 + c[1]); int k = 0; while (k < nTest / 2) { Inst s = gen(q, c[0], c[1]); Inst b = copy(s); b.op = ID; b.label = oracle(b); if (b.label == s.label) continue; d.cfIid.add(new Inst[] { s, b }); k++; } }
        return d;
    }
    static Inst copy(Inst s) { Inst b = new Inst(); b.rel = s.rel; b.op = s.op; b.label = s.label; b.x = s.x.clone(); b.y = s.y.clone(); return b; }
    // ---------- références non neuronales ----------
    interface Pred { int predict(Inst s); }
    static double acc(Pred pr, List<Inst> l) { int ok = 0; for (Inst s : l) if (pr.predict(s) == s.label) ok++; return l.isEmpty() ? Double.NaN : (double) ok / l.size(); }
    static double[] feat(Inst s, int mode) {
        int p = prop(s.rel); boolean a = R(s.rel, s.x[p], s.y[p]), b = R(s.rel, s.y[p], s.x[p]); double ra = a ? 1 : -1, rb = b ? 1 : -1;
        if (mode == 0) { double[] f = new double[9]; f[s.op] = 1; f[3 + s.op] = ra; f[6 + s.op] = rb; return f; } // LR_SHARED : poids par opération, partagés entre relations
        double[] f = new double[NR * NO * 3]; int c = (s.rel * NO + s.op) * 3; f[c] = 1; f[c + 1] = ra; f[c + 2] = rb; return f; // LR_CELL : poids par cellule
    }
    static double[] fitLR(List<Inst> tr, int mode) { int n = feat(tr.get(0), mode).length; double[] w = new double[n]; int N = tr.size(); double[][] X = new double[N][]; for (int i = 0; i < N; i++) X[i] = feat(tr.get(i), mode); for (int ep = 0; ep < 400; ep++) { double[] g = new double[n]; for (int i = 0; i < N; i++) { double z = 0; for (int j = 0; j < n; j++) z += w[j] * X[i][j]; double pr = 1 / (1 + Math.exp(-z)); double e = pr - tr.get(i).label; for (int j = 0; j < n; j++) g[j] += e * X[i][j]; } for (int j = 0; j < n; j++) w[j] -= 1.0 * g[j] / N; } return w; }
    static Pred lr(List<Inst> tr, int mode) { double[] w = fitLR(tr, mode); return s -> { double[] f = feat(s, mode); double z = 0; for (int j = 0; j < w.length; j++) z += w[j] * f[j]; return z > 0 ? 1 : 0; }; }
    /** Bayes naïf sur les jetons (REL, OP, 6 valeurs positionnelles). */
    static Pred nb(List<Inst> tr) {
        int F = 2 + 6; double[][][] c = new double[F][12][2]; for (Inst s : tr) { int[] f = nbf(s); for (int i = 0; i < F; i++) c[i][f[i]][s.label]++; }
        return s -> { int[] f = nbf(s); double z = 0; for (int i = 0; i < F; i++) z += Math.log((c[i][f[i]][1] + 1) / (c[i][f[i]][0] + 1)); return z > 0 ? 1 : 0; };
    }
    static int[] nbf(Inst s) { return new int[] { s.rel, s.op, s.x[0], s.x[1], s.x[2], s.y[0], s.y[1], s.y[2] }; }
    /** « Vue » par relation : parmi {ρ, ¬ρ, ρ', ¬ρ'}, la meilleure sur les cellules d'entraînement de la relation, appliquée telle quelle à toute cellule de cette relation (non compositionnel : ignore OP). */
    static Pred relView(List<Inst> tr) {
        int[] best = new int[NR]; for (int r = 0; r < NR; r++) { int[] ok = new int[4]; for (Inst s : tr) if (s.rel == r) for (int v = 0; v < 4; v++) if (view(s, v) == s.label) ok[v]++; int b = 0; for (int v = 1; v < 4; v++) if (ok[v] > ok[b]) b = v; best[r] = b; }
        return s -> view(s, best[s.rel]);
    }
    static int view(Inst s, int v) { int p = prop(s.rel); boolean a = R(s.rel, s.x[p], s.y[p]), b = R(s.rel, s.y[p], s.x[p]); boolean r = v == 0 ? a : v == 1 ? !a : v == 2 ? b : !b; return r ? 1 : 0; }
    static final Pred ORACLE = RelComp::oracle;
    static final Pred ORACLE_NO_OP = s -> { Inst b = copy(s); b.op = ID; return oracle(b); };          // relation connue, opération ignorée
    static final Pred ORACLE_NO_REL = s -> s.op == NEG ? 0 : 1;                                       // opération connue, relation ignorée (constante par opération)
    // ---------- réseau ----------
    static double[] evalNet(RelLayout.Net net, Data d, long ren) {
        int ti = 0, ii = 0; for (Inst s : d.train) if (pr(net, s, ren) == s.label) ti++; for (Inst s : d.iid) if (pr(net, s, ren) == s.label) ii++; int ci = 0; for (Inst s : d.comp) if (pr(net, s, ren) == s.label) ci++;
        int jc = 0; for (Inst[] p : d.cfComp) if (pr(net, p[0], ren) == p[0].label && pr(net, p[1], ren) == p[1].label) jc++; int ji = 0; for (Inst[] p : d.cfIid) if (pr(net, p[0], ren) == p[0].label && pr(net, p[1], ren) == p[1].label) ji++;
        return new double[] { (double) ti / d.train.size(), (double) ii / d.iid.size(), (double) ci / d.comp.size(), (double) ji / d.cfIid.size(), (double) jc / d.cfComp.size() };
    }
    static int pr(RelLayout.Net net, Inst s, long ren) { return RelLayout.pOk(net, enc(s, ren, false)) > 0.5 ? 1 : 0; }
    static String evalStr(RelLayout.Net net, Data d, long ren, int p) {
        double[] a = evalNet(net, d, ren); StringBuilder sb = new StringBuilder(String.format("TRAIN=%.3f IID=%.3f COMP=%.3f CF_IID=%.3f CF_COMP=%.3f", a[0], a[1], a[2], a[3], a[4]));
        for (int[] c : cells(p, true)) { List<Inst> l = new ArrayList<>(); for (Inst s : d.comp) if (s.rel == c[0] && s.op == c[1]) l.add(s); int ok = 0; for (Inst s : l) if (pr(net, s, ren) == s.label) ok++; sb.append(String.format(" %s_%s=%.2f", RN[c[0]], ON[c[1]], (double) ok / l.size())); } return sb.toString();
    }
    static void train(String pn, long seed, int total, int pool, long ren, String out) throws IOException {
        int p = part(pn); Data d = data(p, pool, 300); RelLayout.Net net = RelLayout.newNet(seed * 7919 + 13, "flat"); Random r = new Random(seed * 104729L + p); List<Inst> tr = d.train; int batch = 8, steps = total / batch; double lr0 = 2e-3; long t0 = System.nanoTime(); int ck = Math.max(1, steps / 10);
        System.out.printf("PARAMS %d part=%s seed=%d exemples=%d pool/cellule=%d ren=%d cellules entraînement=%d%n", net.ps.count(), pn, seed, total, pool, ren, cells(p, false).size());
        for (int st = 0; st < steps; st++) {
            double lr = lr0 * Math.min(1.0, (st + 1) / 50.0) * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * st / steps))); net.ps.zeroGrad();
            for (int b = 0; b < batch; b++) { Inst s = tr.get(r.nextInt(tr.size())); int[] t = enc(s, ren, true); Tape.reset(); Mat lg = net.forward(t); Mat l = Ops.crossEntropyRows(Ops.gatherRows(lg, new int[] { t.length - 2 }), new int[] { t[t.length - 1] }); Tape.backward(l); }
            net.ps.scaleGrad(1.0 / batch); net.ps.clipGlobalNorm(1.0); if (!net.ps.allFinite()) throw new IllegalStateException("non fini"); net.ps.adamStep(lr);
            if ((st + 1) % ck == 0) System.out.printf("EV %s seed=%d ex=%d secs=%.0f %s%n", pn, seed, (st + 1) * batch, (System.nanoTime() - t0) / 1e9, evalStr(net, d, ren, p));
        }
        RelLayout.save(net.ps, out); System.out.printf("TRAIN_DONE part=%s seed=%d secs=%.0f%n", pn, seed, (System.nanoTime() - t0) / 1e9);
    }
    // ---------- audit de l'instrument ----------
    static int fails = 0, passes = 0;
    static void check(String name, boolean ok, String detail) { if (ok) passes++; else fails++; System.out.println((ok ? "PASS " : "FAIL ") + name + (detail.isEmpty() ? "" : " : " + detail)); }
    static void selftest() {
        // 1. oracle sur cas écrits à la main (indépendants du générateur)
        Inst s = new Inst(); s.rel = 0; s.op = ID; s.x = new int[] { 3, 0, 0 }; s.y = new int[] { 5, 0, 0 }; check("oracle LT0 ID (3<5)=1", oracle(s) == 1, "");
        s.op = NEG; check("oracle LT0 NEG (3<5)=0", oracle(s) == 0, ""); s.op = SWP; check("oracle LT0 SWP (5<3)=0", oracle(s) == 0, "");
        s = new Inst(); s.rel = 4; s.op = ID; s.x = new int[] { 0, 6, 0 }; s.y = new int[] { 0, 7, 0 }; check("oracle SUC1 ID (7=6+1)=1", oracle(s) == 1, ""); s.op = SWP; check("oracle SUC1 SWP (6=7+1)=0", oracle(s) == 0, ""); s.op = NEG; check("oracle SUC1 NEG=0", oracle(s) == 0, "");
        s.x[1] = 4; s.y[1] = 4; s.op = NEG; check("oracle SUC1 NEG (4,4)=1", oracle(s) == 1, ""); s.rel = 1; s.op = ID; check("oracle LT1 ID (4<4)=0", oracle(s) == 0, ""); s.op = NEG; check("oracle LT1 NEG (4,4)=1", oracle(s) == 1, "");
        // 2. générateur = oracle ; équilibre par cellule, par relation, par opération ; indépendance des nuisances
        Random r = new Random(1); int N = 20000; boolean allOr = true; double worstCell = 0, worstNuis = 0; int[][] relOk = new int[NR][2], opOk = new int[NO][2]; int swapDiff = 0, swapTot = 0;
        for (int rel = 0; rel < NR; rel++) for (int op = 0; op < NO; op++) { int pos = 0; int p = prop(rel); int[][][] nu = new int[4][NV][2]; for (int i = 0; i < N; i++) { Inst g = gen(r, rel, op); if (oracle(g) != g.label) allOr = false; pos += g.label; relOk[rel][g.label]++; opOk[op][g.label]++; int k = 0; for (int q = 0; q < 3; q++) if (q != p) { nu[k++][g.x[q]][g.label]++; nu[k++][g.y[q]][g.label]++; } }
            worstCell = Math.max(worstCell, Math.abs(pos / (double) N - 0.5)); for (int k = 0; k < 4; k++) for (int v = 0; v < NV; v++) { int t = nu[k][v][0] + nu[k][v][1]; if (t > 500) worstNuis = Math.max(worstNuis, Math.abs(nu[k][v][1] / (double) t - 0.5) / Math.sqrt(0.25 / t)); } }
        check("générateur : oracle(inst) = étiquette (18 cellules × 20000)", allOr, ""); check("équilibre P(OK) par cellule (écart max)", worstCell < 0.015, String.format("%.4f", worstCell));
        double wr = 0; for (int rel = 0; rel < NR; rel++) wr = Math.max(wr, Math.abs(relOk[rel][1] / (double) (relOk[rel][0] + relOk[rel][1]) - 0.5)); double wo = 0; for (int op = 0; op < NO; op++) wo = Math.max(wo, Math.abs(opOk[op][1] / (double) (opOk[op][0] + opOk[op][1]) - 0.5));
        check("équilibre marginal par relation / par opération", wr < 0.01 && wo < 0.01, String.format("%.4f / %.4f", wr, wo)); check("nuisances (propriétés hors relation) indépendantes de l'étiquette (|z| max sur 720 tests ; seuil de Bonferroni 4,0)", worstNuis < 4.0, String.format("z=%.2f", worstNuis));
        // 3. contrefactuels : ID vs NEG toujours opposées ; ID vs SWP opposées quand ρ(x,y) ≠ ρ(y,x)
        boolean negOpp = true; for (int i = 0; i < 20000; i++) { Inst g = gen(r, r.nextInt(NR), ID); Inst h = copy(g); h.op = NEG; if (oracle(g) == oracle(h)) negOpp = false; } check("ID et NEG toujours opposées sur les mêmes (x, y)", negOpp, "");
        for (int i = 0; i < 20000; i++) { Inst g = gen(r, r.nextInt(NR), ID); Inst h = copy(g); h.op = SWP; swapTot++; if (oracle(g) != oracle(h)) swapDiff++; } check("SWP agit : ID≠SWP sur une fraction substantielle des instances", swapDiff / (double) swapTot > 0.3, String.format("%.3f", swapDiff / (double) swapTot));
        // 4. codage/décodage, renommage
        boolean rt = true; for (long ren : new long[] { 0, 1, 2, 3 }) for (int i = 0; i < 2000; i++) { Inst g = gen(r, r.nextInt(NR), r.nextInt(NO)); Inst h = dec(enc(g, ren, true), ren); if (h.rel != g.rel || h.op != g.op || h.label != g.label || !Arrays.equals(h.x, g.x) || !Arrays.equals(h.y, g.y)) rt = false; } check("encodage/décodage aller-retour (4 renommages)", rt, "");
        boolean noLabelLeak = true; for (int i = 0; i < 2000; i++) { int[] t = enc(gen(r, r.nextInt(NR), r.nextInt(NO)), 0, false); for (int q = 0; q < t.length; q++) if (t[q] == Rel.OK || t[q] == Rel.FAIL) noLabelLeak = false; } check("aucun jeton OK/FAIL avant la requête", noLabelLeak, "");
        // 5. partitions : structure, équilibre, cellules tenues à part absentes de l'entraînement
        for (int p = 0; p < PN.length; p++) { List<int[]> tc = cells(p, false), hc = cells(p, true); int[] hRel = new int[NR], tRel = new int[NR], tOp = new int[NO], hOp = new int[NO]; for (int[] c : hc) { hRel[c[0]]++; hOp[c[1]]++; } for (int[] c : tc) { tRel[c[0]]++; tOp[c[1]]++; }
            boolean ok = hc.size() == 6 && tc.size() == 12; for (int rl = 0; rl < NR; rl++) if (hRel[rl] != 1 || tRel[rl] != 2) ok = false; ok &= tOp[ID] == 6 && hOp[ID] == 0 && tOp[NEG] == 3 && tOp[SWP] == 3 && hOp[NEG] == 3 && hOp[SWP] == 3;
            check("partition " + PN[p] + " : 6 cellules tenues à part (1 par relation, ID jamais), 12 d'entraînement (chaque relation 2 ops dont ID ; NEG et SWP sur 3 relations chacune)", ok, ""); }
        int[][] negCount = new int[NR][1]; for (int p = 0; p < 4; p++) for (int q : PS[p]) negCount[q][0]++; boolean bal = true; for (int rl = 0; rl < NR; rl++) if (negCount[rl][0] != 2) bal = false; check("C1–C4 : chaque relation tenue à part sous NEG dans 2 partitions sur 4 (et sous SWP dans 2)", bal, "");
        int[] dc = new int[NR]; for (int p = 4; p < 6; p++) for (int q : PS[p]) dc[q]++; boolean dbal = true; for (int rl = 0; rl < NR; rl++) if (dc[rl] != 1) dbal = false; boolean disjoint = true; for (int d = 4; d < 6; d++) for (int c = 0; c < 4; c++) if (Arrays.equals(PS[d], PS[c])) disjoint = false; check("D1–D2 (développement) : équilibrées, distinctes de C1–C4", dbal && disjoint, "");
        // 6. jeux de données : exclusion des cellules tenues à part, disjonction instances d'entraînement / IID, tailles
        for (int p = 0; p < PN.length; p++) { Data d = data(p, 2000, 200); boolean noHeld = true; for (Inst g : d.train) if (held(p, g.rel, g.op)) noHeld = false; for (Inst g : d.iid) if (held(p, g.rel, g.op)) noHeld = false; boolean onlyHeld = true; for (Inst g : d.comp) if (!held(p, g.rel, g.op)) onlyHeld = false; Set<String> ks = new HashSet<>(); for (Inst g : d.train) ks.add(g.rel + "|" + g.op + "|" + g.key()); boolean dis = true; for (Inst g : d.iid) if (ks.contains(g.rel + "|" + g.op + "|" + g.key())) dis = false; boolean cfOk = true; for (Inst[] q : d.cfComp) if (q[0].label == q[1].label || oracle(q[0]) != q[0].label || oracle(q[1]) != q[1].label) cfOk = false; int pos = 0; for (Inst g : d.train) pos += g.label;
            check("jeux " + PN[p] + " : train/IID sans cellule tenue à part ; COMP uniquement tenues à part ; IID disjoint de train ; contrefactuels valides ; train équilibré (" + String.format("%.3f", pos / (double) d.train.size()) + ")", noHeld && onlyHeld && dis && cfOk && d.train.size() == 24000 && Math.abs(pos / (double) d.train.size() - 0.5) < 0.01, ""); }
        // 7. références non compositionnelles vs oracle, par partition (IID = cellules vues, instances neuves ; COMP = cellules tenues à part)
        System.out.println("références (IID / COMP) par partition : ORACLE | LR_SHARED (compositionnel, relation fournie) | LR_CELL (mémoriseur par cellule) | NB_TOKENS | REL_VIEW (vue par relation, ignore OP) | ORACLE_NO_OP | ORACLE_NO_REL");
        double worstNonComp = 0, minShared = 1, minOracle = 1; for (int p = 0; p < PN.length; p++) { Data d = data(p, 2000, 1000); Pred pSh = lr(d.train, 0), pCe = lr(d.train, 1), pNb = nb(d.train), pRv = relView(d.train);
            Pred[] ps = { ORACLE, pSh, pCe, pNb, pRv, ORACLE_NO_OP, ORACLE_NO_REL }; StringBuilder sb = new StringBuilder(PN[p] + " :"); double[] ic = new double[ps.length], co = new double[ps.length]; for (int i = 0; i < ps.length; i++) { ic[i] = acc(ps[i], d.iid); co[i] = acc(ps[i], d.comp); sb.append(String.format(" %.2f/%.2f |", ic[i], co[i])); } System.out.println(sb);
            minOracle = Math.min(minOracle, co[0]); minShared = Math.min(minShared, co[1]); for (int i : new int[] { 2, 3, 4, 5, 6 }) worstNonComp = Math.max(worstNonComp, co[i]); }
        check("oracle = 1,00 sur COMP de toutes les partitions", minOracle > 0.9999, ""); check("LR_SHARED (opération partagée, relation fournie) généralise ≥ 0,99 : l'instrument est résoluble par composition", minShared >= 0.99, String.format("%.3f", minShared));
        check("aucune référence non compositionnelle n'excède 0,60 sur COMP (pas de fuite statistique exploitable)", worstNonComp <= 0.60, String.format("max %.3f", worstNonComp));
        System.out.println(fails == 0 ? "SELFTEST_OK (" + passes + " contrôles)" : "SELFTEST_ECHEC (" + fails + " échecs)");
    }
    public static void main(String[] a) throws Exception {
        switch (a[0]) {
            case "selftest": selftest(); break;
            case "train": train(a[1], Long.parseLong(a[2]), Integer.parseInt(a[3]), Integer.parseInt(a[4]), Long.parseLong(a[5]), a[6]); break;
            default: throw new IllegalArgumentException(a[0]);
        }
    }
}
