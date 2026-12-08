package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V20 — suite de l'instrument de composition (PREREGISTRATION_V20_COMP2.md) : diagnostics élémentaires (hors instrument principal), conditions de budget/embedding partagé, première architecture conceptuelle minimale (CNet) et contrôles,
 * interventions causales (transplantation de représentations).
 * CNet : (1) encodeur de tokens (embedding + position + 1 couche d'auto-attention) ; (2) regroupement appris et différentiable : K requêtes apprises (indépendantes du contenu) attendent sur les tokens (cross-attention de type PMA) → K unités ;
 * (3) espace latent de K unités (+ identifiant d'unité appris) et une unité-réponse ; (4) Transformer (2 couches) sur les K+1 unités ; (5) restitution : tête linéaire sur l'unité-réponse.
 * Aucune relation, opération ni frontière sémantique n'est fournie au regroupement dans la condition appris. Modes : learn (regroupement appris), rand (partition fixe ALÉATOIRE de mêmes tailles : contrôle de compression/longueur), impose (partition structurelle fournie
 * {REL},{OP},{x1..x3},{y1..y3} : contrôle diagnostique, prédisposition explicite).
 * L'embedding de valeur partagé entre propriétés (option `shared`) est un biais inductif explicite, pas une abstraction découverte.
 */
public final class RelComp2 {
    static abstract class M { ParamStore ps; abstract Mat logits(int[] tok); int params() { return (int) ps.count(); } }
    static final class FlatM extends M {
        final RelLayout.Net net; FlatM(int d, int layers, int dff, long seed) { net = new RelLayout.Net(d, 4, layers, dff, 160, seed, "flat"); ps = net.ps; }
        Mat logits(int[] tok) { Mat lg = net.forward(tok); return Ops.gatherRows(lg, new int[] { lg.r - 1 }); }
    }
    static final class CNet extends M {
        final int d, K, T, UL; final String mode; final Embedding tok, pos, uid; final ContextualAttention eAtt; final LayerNormLayer eL1, eL2; final Mlp eFf; final Linear kp, vp, head; final Param slotQ, ansQ;
        final ContextualAttention[] uAtt; final LayerNormLayer[] uL1, uL2; final Mlp[] uFf; final double[][] fixedA; final LayerNormLayer lnf;
        CNet(int d, int K, int T, int dff, int UL, String mode, long seed) {
            Random rnd = new Random(seed); ps = new ParamStore(); this.d = d; this.K = K; this.T = T; this.UL = UL; this.mode = mode;
            tok = new Embedding(ps, "c.tok", Rel.VOCAB, d, rnd); pos = new Embedding(ps, "c.pos", 16, d, rnd); uid = new Embedding(ps, "c.uid", K, d, rnd);
            eAtt = new ContextualAttention(ps, "c.eatt", d, 4, 0, false, false, rnd); eL1 = new LayerNormLayer(ps, "c.el1", d); eL2 = new LayerNormLayer(ps, "c.el2", d); eFf = new Mlp(ps, "c.eff", d, dff, d, rnd);
            kp = new Linear(ps, "c.kp", d, d, rnd); vp = new Linear(ps, "c.vp", d, d, rnd); slotQ = ps.add(Param.normal("c.slotQ", K, d, 0.5, rnd)); ansQ = ps.add(Param.normal("c.ansQ", 1, d, 0.3, rnd));
            uAtt = new ContextualAttention[UL]; uL1 = new LayerNormLayer[UL]; uL2 = new LayerNormLayer[UL]; uFf = new Mlp[UL];
            for (int l = 0; l < UL; l++) { uAtt[l] = new ContextualAttention(ps, "c.uatt" + l, d, 4, 0, false, false, rnd); uL1[l] = new LayerNormLayer(ps, "c.ul1_" + l, d); uL2[l] = new LayerNormLayer(ps, "c.ul2_" + l, d); uFf[l] = new Mlp(ps, "c.uff" + l, d, dff, d, rnd); }
            lnf = new LayerNormLayer(ps, "c.lnf", d); head = new Linear(ps, "c.head", d, Rel.VOCAB, rnd); fixedA = mode.equals("learn") ? null : fixedAssign(mode, K, T, seed);
        }
        /** Partition structurelle (impose) ou aléatoire de mêmes tailles (rand) des positions 1..8 en 4 groupes de tailles 1,1,3,3 (K=4 uniquement). Lignes normalisées. */
        static double[][] fixedAssign(String mode, int K, int T, long seed) {
            if (K != 4) throw new IllegalArgumentException("K=4 requis pour impose/rand"); int[] pos = { 1, 2, 3, 4, 5, 6, 7, 8 }; if (mode.equals("rand")) { Random r = new Random(seed * 31 + 5); for (int i = pos.length - 1; i > 0; i--) { int j = r.nextInt(i + 1); int t = pos[i]; pos[i] = pos[j]; pos[j] = t; } }
            int[][] grp = { { pos[0] }, { pos[1] }, { pos[2], pos[3], pos[4] }, { pos[5], pos[6], pos[7] } }; double[][] A = new double[K][T]; for (int k = 0; k < K; k++) for (int p : grp[k]) A[k][p] = 1.0 / grp[k].length; return A;
        }
        Mat encode(int[] tokens) {
            int t = tokens.length; int[] p = new int[t]; for (int i = 0; i < t; i++) p[i] = i; Mat x = Ops.add(tok.lookup(tokens), pos.lookup(p)); double[][] z = new double[t][t];
            Mat h = eL1.forward(x); x = Ops.add(x, eAtt.forward(h, h, null, null, null, null, z).out); return Ops.add(x, eFf.forward(eL2.forward(x)));
        }
        Mat unitsOf(Mat h) {
            Mat V = vp.forward(h); Mat A; if (fixedA != null) A = Ops.constant(fixedA); else A = Ops.softmaxRows(Ops.scale(Ops.matmul(slotQ, Ops.transpose(kp.forward(h))), 1.0 / Math.sqrt(d)));
            return Ops.add(Ops.matmul(A, V), uid.lookup(range(K)));
        }
        Mat readout(Mat units, int patchK, double[] patchRow) {
            if (patchK >= 0) { double[][] nm = new double[K][d], R = new double[K][d]; for (int i = 0; i < K; i++) for (int j = 0; j < d; j++) { nm[i][j] = i == patchK ? 0 : 1; R[i][j] = i == patchK ? patchRow[j] : 0; } units = Ops.add(Ops.mul(units, Ops.constant(nm)), Ops.constant(R)); }
            Mat x = Ops.concatRows(Arrays.asList(units, ansQ)); int n = K + 1; double[][] z = new double[n][n];
            for (int l = 0; l < UL; l++) { Mat h = uL1[l].forward(x); x = Ops.add(x, uAtt[l].forward(h, h, null, null, null, null, z).out); x = Ops.add(x, uFf[l].forward(uL2[l].forward(x))); }
            return head.forward(lnf.forward(Ops.sliceRows(x, K, K + 1)));
        }
        Mat logits(int[] tok) { return readout(unitsOf(encode(tok)), -1, null); }
        /** Assignation moyenne (K×T) pour analyse. */
        double[][] assignment(int[] tokens) { if (fixedA != null) return fixedA; Tape.reset(); Mat h = encode(tokens); Mat A = Ops.softmaxRows(Ops.scale(Ops.matmul(slotQ, Ops.transpose(kp.forward(h))), 1.0 / Math.sqrt(d))); double[][] o = new double[K][A.c]; for (int i = 0; i < K; i++) for (int j = 0; j < A.c; j++) o[i][j] = A.get(i, j); return o; }
    }
    static int[] range(int n) { int[] a = new int[n]; for (int i = 0; i < n; i++) a[i] = i; return a; }
    static M model(String arch, long seed) {
        switch (arch) {
            case "flat": return new FlatM(64, 3, 128, seed * 7919 + 13);
            case "flat5": return new FlatM(48, 5, 96, seed * 7919 + 13);
            case "cnL4": return new CNet(64, 4, 10, 128, 2, "learn", seed * 7919 + 13);
            case "cnR4": return new CNet(64, 4, 10, 128, 2, "rand", seed * 7919 + 13);
            case "cnI4": return new CNet(64, 4, 10, 128, 2, "impose", seed * 7919 + 13);
            case "cnL10": return new CNet(64, 10, 10, 128, 2, "learn", seed * 7919 + 13);
            default: throw new IllegalArgumentException(arch);
        }
    }
    // ---------- exemples ----------
    static final class Ex { int[] tok; int target; int[] cands; }
    static int[] shareVals(int[] t) { int[] o = t.clone(); for (int i = 0; i < o.length; i++) if (o[i] >= Rel.VAL0) o[i] = Rel.VAL0 + (o[i] - Rel.VAL0) % Rel.NV; return o; }
    static Ex fromInst(RelComp.Inst s, boolean shared) { Ex e = new Ex(); e.tok = RelComp.enc(s, 0, false); if (shared) e.tok = shareVals(e.tok); e.target = s.label == 1 ? Rel.OK : Rel.FAIL; e.cands = new int[] { Rel.OK, Rel.FAIL }; return e; }
    /** Diagnostics : IDENT (lire la valeur d'une propriété d'un objet), APPLY (opération sur relation déjà calculée : bits ρ, ρ'). */
    static Ex ident(Random r) { Ex e = new Ex(); int[] x = new int[3], y = new int[3]; for (int p = 0; p < 3; p++) { x[p] = r.nextInt(10); y[p] = r.nextInt(10); } int k = r.nextInt(6); int p = k % 3; int v = k < 3 ? x[p] : y[p]; List<Integer> t = new ArrayList<>(); t.add(Rel.BOS); t.add(Rel.EF0 + 3); for (int q = 0; q < 3; q++) t.add(Rel.val(q, x[q])); for (int q = 0; q < 3; q++) t.add(Rel.val(q, y[q])); t.add(Rel.IDX0 + k); t.add(Rel.MASKC); e.tok = Rel.arr(t); e.target = Rel.val(p, v); e.cands = new int[10]; for (int i = 0; i < 10; i++) e.cands[i] = Rel.val(p, i); return e; }
    static Ex apply(Random r, int[] opOut) {
        int rel = r.nextInt(6), op = r.nextInt(3); RelComp.Inst s = RelComp.gen(r, rel, op); int p = RelComp.prop(rel); boolean a = RelComp.R(rel, s.x[p], s.y[p]), b = RelComp.R(rel, s.y[p], s.x[p]); boolean res = op == RelComp.ID ? a : op == RelComp.NEG ? !a : b;
        Ex e = new Ex(); e.tok = new int[] { Rel.BOS, Rel.IDX0 + rel, Rel.EF0 + op, a ? Rel.OK : Rel.FAIL, b ? Rel.OK : Rel.FAIL, Rel.MASKC, Rel.MASKC, Rel.MASKC, Rel.MASKC, Rel.MASKC }; e.target = res ? Rel.OK : Rel.FAIL; e.cands = new int[] { Rel.OK, Rel.FAIL }; if (opOut != null) opOut[0] = op; return e;
    }
    static int predict(M m, int[] tok, int[] cands) { Tape.reset(); Mat l = m.logits(tok); int best = cands[0]; double bv = -1e300; for (int c : cands) if (l.get(0, c) > bv) { bv = l.get(0, c); best = c; } return best; }
    static double accEx(M m, List<Ex> l) { int ok = 0; for (Ex e : l) if (predict(m, e.tok, e.cands) == e.target) ok++; return (double) ok / l.size(); }
    static List<Integer> sub(int n, int k, Random r) { List<Integer> idx = new ArrayList<>(); for (int i = 0; i < n; i++) idx.add(i); Collections.shuffle(idx, r); return idx.subList(0, Math.min(k, n)); }
    // ---------- entraînement ----------
    interface Src { Ex next(Random r); }
    static void fit(M m, Src src, int total, long seed, String tag, Runnable eval) {
        Random r = new Random(seed * 104729L + tag.hashCode()); int batch = 8, steps = total / batch; double lr0 = 2e-3; long t0 = System.nanoTime(); int ck = Math.max(1, steps / 4);
        System.out.printf("PARAMS %d tag=%s exemples=%d mises_à_jour=%d%n", m.params(), tag, total, steps);
        for (int st = 0; st < steps; st++) {
            double lr = lr0 * Math.min(1.0, (st + 1) / 50.0) * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * st / steps))); m.ps.zeroGrad();
            for (int b = 0; b < batch; b++) { Ex e = src.next(r); Tape.reset(); Mat lg = m.logits(e.tok); Tape.backward(Ops.crossEntropyRows(lg, new int[] { e.target })); }
            m.ps.scaleGrad(1.0 / batch); m.ps.clipGlobalNorm(1.0); if (!m.ps.allFinite()) throw new IllegalStateException("non fini"); m.ps.adamStep(lr);
            if ((st + 1) % ck == 0) { System.out.printf("EV %s ex=%d secs=%.0f ", tag, (st + 1) * batch, (System.nanoTime() - t0) / 1e9); eval.run(); }
        }
        System.out.printf("TRAIN_DONE %s secs=%.0f%n", tag, (System.nanoTime() - t0) / 1e9);
    }
    static List<int[]> cellsOf(String spec) {
        List<int[]> l = new ArrayList<>(); switch (spec) {
            case "CMP0": l.add(new int[] { 0, 0 }); break;
            case "LT_ID": for (int r = 0; r < 3; r++) l.add(new int[] { r, 0 }); break;
            case "SUC_ID": for (int r = 3; r < 6; r++) l.add(new int[] { r, 0 }); break;
            case "REL_ID": for (int r = 0; r < 6; r++) l.add(new int[] { r, 0 }); break;
            case "OP_LT0": for (int o = 0; o < 3; o++) l.add(new int[] { 0, o }); break;
            case "OP_SUC0": for (int o = 0; o < 3; o++) l.add(new int[] { 3, o }); break;
            default: return null;
        } return l;
    }
    /** Diagnostic élémentaire : entraînement en flux frais (aucune répétition). Rapporte exactitude globale et par cellule/opération. */
    static void diag(String task, String arch, long seed, int total, String out) throws IOException {
        M m = model(arch, seed); List<int[]> cs = cellsOf(task); Src src; Runnable ev;
        if (task.equals("IDENT")) { src = RelComp2::ident; List<Ex> te = new ArrayList<>(); Random q = new Random(777); for (int i = 0; i < 600; i++) te.add(ident(q)); ev = () -> System.out.printf("IDENT=%.3f%n", accEx(m, te)); }
        else if (task.equals("APPLY")) { src = r -> apply(r, null); List<Ex> te = new ArrayList<>(); List<Integer> ops = new ArrayList<>(); Random q = new Random(777); for (int i = 0; i < 900; i++) { int[] o = new int[1]; te.add(apply(q, o)); ops.add(o[0]); } ev = () -> { StringBuilder sb = new StringBuilder(String.format("APPLY=%.3f", accEx(m, te))); for (int o = 0; o < 3; o++) { int ok = 0, n = 0; for (int i = 0; i < te.size(); i++) if (ops.get(i) == o) { n++; if (predict(m, te.get(i).tok, te.get(i).cands) == te.get(i).target) ok++; } sb.append(String.format(" %s=%.3f", RelComp.ON[o], (double) ok / n)); } System.out.println(sb); }; }
        else { src = r -> { int[] c = cs.get(r.nextInt(cs.size())); return fromInst(RelComp.gen(r, c[0], c[1]), false); }; List<RelComp.Inst> te = new ArrayList<>(); Random q = new Random(777); for (int i = 0; i < 900; i++) { int[] c = cs.get(i % cs.size()); te.add(RelComp.gen(q, c[0], c[1])); }
            ev = () -> { StringBuilder sb = new StringBuilder(); int ok = 0; Map<String, int[]> by = new TreeMap<>(); for (RelComp.Inst s : te) { Ex e = fromInst(s, false); boolean good = predict(m, e.tok, e.cands) == e.target; if (good) ok++; int[] b = by.computeIfAbsent(RelComp.RN[s.rel] + "_" + RelComp.ON[s.op], k -> new int[2]); b[1]++; if (good) b[0]++; } sb.append(String.format("ACC=%.3f", (double) ok / te.size())); for (Map.Entry<String, int[]> en : by.entrySet()) sb.append(String.format(" %s=%.2f", en.getKey(), (double) en.getValue()[0] / en.getValue()[1])); System.out.println(sb); }; }
        fit(m, src, total, seed, "DIAG:" + task + ":" + arch + ":s" + seed, ev); RelLayout.save(m.ps, out);
    }
    /** Instrument principal sur une partition de développement : arch, budget (exemples), pool par cellule d'entraînement, embedding partagé. */
    static void main_(String pn, String arch, long seed, int total, int pool, boolean shared, String out) throws IOException {
        int p = RelComp.part(pn); if (pn.startsWith("C")) throw new IllegalStateException("partitions confirmatoires interdites dans ce protocole");
        RelComp.Data d = RelComp.data(p, pool, 300); M m = model(arch, seed); List<Ex> tr = new ArrayList<>(); for (RelComp.Inst s : d.train) tr.add(fromInst(s, shared));
        String tag = String.format("MAIN:%s:%s:s%d:pool%d:sh%d", pn, arch, seed, pool, shared ? 1 : 0); Random ev = new Random(4321);
        List<RelComp.Inst> trS = new ArrayList<>(), iiS = new ArrayList<>(), coS = new ArrayList<>(); for (int i : sub(d.train.size(), 2400, ev)) trS.add(d.train.get(i)); for (int i : sub(d.iid.size(), 1200, ev)) iiS.add(d.iid.get(i)); for (int i : sub(d.comp.size(), 1200, ev)) coS.add(d.comp.get(i));
        List<RelComp.Inst[]> cfI = d.cfIid.subList(0, Math.min(600, d.cfIid.size())), cfC = d.cfComp.subList(0, Math.min(600, d.cfComp.size()));
        Runnable evl = () -> System.out.println(mainEval(m, trS, iiS, coS, cfI, cfC, shared));
        fit(m, r -> tr.get(r.nextInt(tr.size())), total, seed, tag, evl); RelLayout.save(m.ps, out);
        System.out.println("FINAL " + mainEval(m, d.train.subList(0, Math.min(4800, d.train.size())), d.iid, d.comp, d.cfIid, d.cfComp, shared)); System.out.println("PATCH " + patchEval(m, p, shared, 300)); if (m instanceof CNet) System.out.println("ASSIGN " + assignStr((CNet) m, d, shared));
    }
    /** Masse moyenne d'attention de chaque unité sur les groupes structurels {BOS,MASKC | REL | OP | x | y} (500 instances d'entraînement) : analyse descriptive du regroupement appris. */
    static String assignStr(CNet c, RelComp.Data d, boolean sh) {
        double[][] g = new double[c.K][5]; int n = 0; for (int i = 0; i < 500; i++) { RelComp.Inst s = d.train.get(i * 37 % d.train.size()); double[][] A = c.assignment(enc(s, sh)); n++; for (int k = 0; k < c.K; k++) { g[k][0] += A[k][0] + A[k][9]; g[k][1] += A[k][1]; g[k][2] += A[k][2]; g[k][3] += A[k][3] + A[k][4] + A[k][5]; g[k][4] += A[k][6] + A[k][7] + A[k][8]; } }
        StringBuilder sb = new StringBuilder("masse par groupe [cue|REL|OP|x|y] : "); for (int k = 0; k < c.K; k++) { sb.append("U").append(k).append("["); for (int j = 0; j < 5; j++) sb.append(String.format(j == 0 ? "%.2f" : "|%.2f", g[k][j] / n)); sb.append("] "); } return sb.toString();
    }
    static String mainEval(M m, List<RelComp.Inst> tr, List<RelComp.Inst> ii, List<RelComp.Inst> co, List<RelComp.Inst[]> cfI, List<RelComp.Inst[]> cfC, boolean sh) {
        double a = accI(m, tr, sh), b = accI(m, ii, sh), c = accI(m, co, sh); int ji = 0, jc = 0; for (RelComp.Inst[] q : cfI) if (okI(m, q[0], sh) && okI(m, q[1], sh)) ji++; for (RelComp.Inst[] q : cfC) if (okI(m, q[0], sh) && okI(m, q[1], sh)) jc++;
        return String.format("TRAIN=%.3f IID=%.3f COMP=%.3f CF_IID=%.3f CF_COMP=%.3f", a, b, c, (double) ji / cfI.size(), (double) jc / cfC.size());
    }
    static boolean okI(M m, RelComp.Inst s, boolean sh) { Ex e = fromInst(s, sh); return predict(m, e.tok, e.cands) == e.target; }
    static double accI(M m, List<RelComp.Inst> l, boolean sh) { int ok = 0; for (RelComp.Inst s : l) if (okI(m, s, sh)) ok++; return (double) ok / l.size(); }
    // ---------- interventions : transplantation de représentations ----------
    /** Flat : passage avant avec capture (ligne de la position cp après chaque couche) et remplacement (couche pl, position pp, ligne pr). */
    static Mat flatFwd(RelLayout.Net net, int[] tokens, List<double[]> cap, int cp, int pl, int pp, double[] pr) {
        int t = tokens.length; int[] p = range(t); Mat x = Ops.add(net.tok.lookup(tokens), net.pos.lookup(p)); double[][] causal = new double[t][t]; for (int i = 0; i < t; i++) for (int j = i + 1; j < t; j++) causal[i][j] = -1e9; int L = net.att.length;
        for (int l = 0; l <= L; l++) {
            if (l == pl) { double[][] nm = new double[t][net.d], R = new double[t][net.d]; for (int i = 0; i < t; i++) for (int j = 0; j < net.d; j++) { nm[i][j] = i == pp ? 0 : 1; R[i][j] = i == pp ? pr[j] : 0; } x = Ops.add(Ops.mul(x, Ops.constant(nm)), Ops.constant(R)); }
            if (cap != null) cap.add(x.copyOfRow(cp)); if (l == L) break;
            Mat h = net.ln1[l].forward(x); x = Ops.add(x, net.att[l].forward(h, h, null, null, null, null, causal).out); x = Ops.add(x, net.ff[l].forward(net.ln2[l].forward(x)));
        }
        Mat lg = net.out.forward(net.lnf.forward(x)); return Ops.gatherRows(lg, new int[] { t - 1 });
    }
    /** Transplantation de l'opération : cible (r, ID) sur des relations r où (r, o) est tenue à part ; donneur (r', o) avec (r', o) vue, r' ≠ r ; on remplace la représentation de la position OP (indice 2) / de l'unité k par celle du donneur.
     *  Succès = la sortie suit l'oracle(r, o, x, y) alors que oracle(r, ID, x, y) diffère. Rapporté par couche (flat) ou par unité (CNet). Contrôle : donneur d'opération ID (la sortie doit rester oracle(r, ID)). */
    static String patchEval(M m, int part, boolean sh, int n) {
        List<int[]> hc = RelComp.cells(part, true); Random r = new Random(2468); StringBuilder sb = new StringBuilder(); int nSites = m instanceof FlatM ? ((FlatM) m).net.att.length + 1 : ((CNet) m).K; int[] succ = new int[nSites], succCtl = new int[nSites]; int tot = 0, base = 0;
        for (int i = 0; i < n; i++) {
            int[] c = hc.get(r.nextInt(hc.size())); RelComp.Inst a; do { a = RelComp.gen(r, c[0], RelComp.ID); RelComp.Inst w = RelComp.copy(a); w.op = c[1]; w.label = RelComp.oracle(w); if (w.label != a.label) { a.label = a.label; break; } } while (true);
            RelComp.Inst want = RelComp.copy(a); want.op = c[1]; want.label = RelComp.oracle(want); List<Integer> rs = new ArrayList<>(); for (int q = 0; q < RelComp.NR; q++) if (q != c[0] && !RelComp.held(part, q, c[1])) rs.add(q); RelComp.Inst dn = RelComp.gen(r, rs.get(r.nextInt(rs.size())), c[1]); RelComp.Inst dc = RelComp.gen(r, rs.get(r.nextInt(rs.size())), RelComp.ID);
            int[] ta = enc(a, sh), td = enc(dn, sh), tc = enc(dc, sh); tot++; Tape.reset(); int target = want.label == 1 ? Rel.OK : Rel.FAIL, orig = a.label == 1 ? Rel.OK : Rel.FAIL; int[] cd = { Rel.OK, Rel.FAIL };
            if (m instanceof FlatM) { RelLayout.Net net = ((FlatM) m).net; List<double[]> cp = new ArrayList<>(), cc = new ArrayList<>(); Tape.reset(); flatFwd(net, td, cp, 2, -1, 0, null); Tape.reset(); flatFwd(net, tc, cc, 2, -1, 0, null);
                for (int l = 0; l < nSites; l++) { Tape.reset(); Mat o = flatFwd(net, ta, null, 0, l, 2, cp.get(l)); if (argmax(o, cd) == target) succ[l]++; Tape.reset(); Mat o2 = flatFwd(net, ta, null, 0, l, 2, cc.get(l)); if (argmax(o2, cd) == orig) succCtl[l]++; } }
            else { CNet cn = (CNet) m; Tape.reset(); Mat ud = cn.unitsOf(cn.encode(td)); Tape.reset(); Mat uc = cn.unitsOf(cn.encode(tc)); double[][] dd = new double[cn.K][], cc2 = new double[cn.K][]; for (int k = 0; k < cn.K; k++) { dd[k] = ud.copyOfRow(k); cc2[k] = uc.copyOfRow(k); }
                for (int k = 0; k < cn.K; k++) { Tape.reset(); Mat ua = cn.unitsOf(cn.encode(ta)); if (argmax(cn.readout(ua, k, dd[k]), cd) == target) succ[k]++; Tape.reset(); Mat ua2 = cn.unitsOf(cn.encode(ta)); if (argmax(cn.readout(ua2, k, cc2[k]), cd) == orig) succCtl[k]++; } }
        }
        for (int l = 0; l < nSites; l++) sb.append(String.format("%s%d:%.2f/%.2f ", m instanceof FlatM ? "L" : "U", l, (double) succ[l] / tot, (double) succCtl[l] / tot)); return "transplantOp(suit donneur / contrôle ID conserve) " + sb;
    }
    static int[] enc(RelComp.Inst s, boolean sh) { int[] t = RelComp.enc(s, 0, false); return sh ? shareVals(t) : t; }
    static int argmax(Mat l, int[] c) { int b = c[0]; for (int x : c) if (l.get(0, x) > l.get(0, b)) b = x; return b; }
    static void selftest() {
        int fails = 0; Random r = new Random(5);
        // diagnostics : étiquettes correctes
        boolean ok = true; for (int i = 0; i < 5000; i++) { Ex e = ident(r); int k = e.tok[8] - Rel.IDX0; int p = k % 3; int v = k < 3 ? e.tok[2 + p] - Rel.val(p, 0) : e.tok[5 + p] - Rel.val(p, 0); if (e.target != Rel.val(p, v) || e.cands.length != 10) ok = false; } fails += rep("IDENT : cible = valeur de la propriété désignée", ok);
        ok = true; int[] cnt = new int[2]; for (int i = 0; i < 20000; i++) { int[] op = new int[1]; Ex e = apply(r, op); boolean a = e.tok[3] == Rel.OK, b = e.tok[4] == Rel.OK; boolean res = op[0] == 0 ? a : op[0] == 1 ? !a : b; if ((res ? Rel.OK : Rel.FAIL) != e.target) ok = false; cnt[e.target == Rel.OK ? 1 : 0]++; } fails += rep("APPLY : cible = opération appliquée aux bits fournis ; P(OK)=" + String.format("%.3f", cnt[1] / 20000.0), ok && Math.abs(cnt[1] / 20000.0 - 0.5) < 0.02);
        ok = true; for (int i = 0; i < 3000; i++) { RelComp.Inst s = RelComp.gen(r, r.nextInt(6), r.nextInt(3)); int[] a = shareVals(RelComp.enc(s, 0, false)), b = RelComp.enc(s, 0, false); for (int q = 3; q < 9; q++) if (a[q] - Rel.VAL0 != (b[q] - Rel.VAL0) % Rel.NV || a[q] >= Rel.VAL0 + Rel.NV) ok = false; if (a[1] != b[1] || a[2] != b[2]) ok = false; } fails += rep("embedding partagé : jetons de valeur ramenés à la propriété 0, REL/OP inchangés", ok);
        // CNet : formes, normalisation des assignations, absence de fuite de la partition, gradient
        for (String mode : new String[] { "learn", "rand", "impose" }) { CNet c = new CNet(64, 4, 10, 128, 2, mode, 1); RelComp.Inst s = RelComp.gen(r, 0, 1); int[] t = RelComp.enc(s, 0, false); Tape.reset(); Mat l = c.logits(t); double[][] A = c.assignment(t); double mn = 1; for (double[] row : A) { double sum = 0; for (double v : row) sum += v; mn = Math.min(mn, Math.abs(sum - 1)); } boolean good = l.r == 1 && l.c == Rel.VOCAB && mn < 1e-6; if (mode.equals("learn")) { double mx = 0; for (double[] row : A) for (double v : row) mx = Math.max(mx, v); good &= mx < 0.9; } fails += rep("CNet " + mode + " : sortie 1×V, lignes d'assignation normalisées (learn : non triviales au départ), params=" + c.params(), good); }
        double[][] I = CNet.fixedAssign("impose", 4, 10, 1), R = CNet.fixedAssign("rand", 4, 10, 1); boolean sz = true; for (int k = 0; k < 4; k++) { int a = 0, b = 0; for (int j = 0; j < 10; j++) { if (I[k][j] > 0) a++; if (R[k][j] > 0) b++; } if (a != b) sz = false; } boolean imp = I[0][1] > 0 && I[1][2] > 0 && I[2][3] > 0 && I[2][5] > 0 && I[3][6] > 0 && I[3][8] > 0; boolean rnd = !Arrays.deepEquals(I, R); fails += rep("impose = structure {REL},{OP},{x},{y} ; rand = mêmes tailles, membres différents", sz && imp && rnd);
        { CNet c = new CNet(64, 4, 10, 128, 2, "learn", 1); RelComp.Inst s = RelComp.gen(r, 1, 2); Ex e = fromInst(s, false); c.ps.zeroGrad(); Tape.reset(); Mat lg = c.logits(e.tok); Tape.backward(Ops.crossEntropyRows(lg, new int[] { e.target })); fails += rep("CNet : gradient non nul jusqu'aux requêtes de regroupement et à l'embedding", c.slotQ.g != null && norm(c.slotQ.g) > 0 && norm(c.tok.E.g) > 0); }
        // transplantation : remplacer par sa propre représentation ne change rien (flat et CNet)
        { FlatM f = new FlatM(64, 3, 128, 3); RelComp.Inst s = RelComp.gen(r, 2, 1); int[] t = RelComp.enc(s, 0, false); List<double[]> cap = new ArrayList<>(); Tape.reset(); Mat a = flatFwd(f.net, t, cap, 2, -1, 0, null); Tape.reset(); Mat b = f.logits(t); double dm = 0; for (int j = 0; j < a.c; j++) dm = Math.max(dm, Math.abs(a.get(0, j) - b.get(0, j))); boolean same = dm < 1e-9; for (int l = 0; l < cap.size(); l++) { Tape.reset(); Mat c2 = flatFwd(f.net, t, null, 0, l, 2, cap.get(l)); for (int j = 0; j < a.c; j++) if (Math.abs(a.get(0, j) - c2.get(0, j)) > 1e-9) same = false; } fails += rep("flat : forward instrumenté = forward ; auto-transplantation = identité", same);
            CNet c = new CNet(64, 4, 10, 128, 2, "learn", 3); Tape.reset(); Mat u = c.unitsOf(c.encode(t)); Tape.reset(); Mat base = c.readout(c.unitsOf(c.encode(t)), -1, null); boolean s2 = true; for (int k = 0; k < 4; k++) { Tape.reset(); Mat u2 = c.unitsOf(c.encode(t)); Mat o = c.readout(u2, k, u2.copyOfRow(k)); for (int j = 0; j < base.c; j++) if (Math.abs(o.get(0, j) - base.get(0, j)) > 1e-9) s2 = false; } fails += rep("CNet : auto-transplantation d'unité = identité", s2); }
        // comptes de paramètres (comparabilité)
        System.out.println("paramètres : flat=" + model("flat", 1).params() + " flat5=" + model("flat5", 1).params() + " cnL4=" + model("cnL4", 1).params() + " cnR4=" + model("cnR4", 1).params() + " cnI4=" + model("cnI4", 1).params() + " cnL10=" + model("cnL10", 1).params());
        // cellules des diagnostics n'utilisent que des cellules vues dans l'instrument principal (pas de cellule C1–C4 évaluée) ; les partitions C* sont refusées par main_
        boolean refused = false; try { main_("C1", "flat", 1, 8, 10, false, "/tmp/x.w"); } catch (IllegalStateException e) { refused = true; } catch (IOException e) { } fails += rep("partitions confirmatoires C1–C4 refusées par le programme d'entraînement", refused);
        System.out.println(fails == 0 ? "SELFTEST_OK" : "SELFTEST_ECHEC " + fails);
    }
    static double norm(double[] g) { double s = 0; for (double v : g) s += v * v; return Math.sqrt(s); }
    static int rep(String name, boolean ok) { System.out.println((ok ? "PASS " : "FAIL ") + name); return ok ? 0 : 1; }
    public static void main(String[] a) throws Exception {
        switch (a[0]) {
            case "selftest": selftest(); break;
            case "diag": diag(a[1], a[2], Long.parseLong(a[3]), Integer.parseInt(a[4]), a[5]); break;
            case "main": main_(a[1], a[2], Long.parseLong(a[3]), Integer.parseInt(a[4]), Integer.parseInt(a[5]), a[6].equals("1"), a[7]); break;
            default: throw new IllegalArgumentException(a[0]);
        }
    }
}
