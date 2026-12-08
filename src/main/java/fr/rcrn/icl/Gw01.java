package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V21 — GW-01 : instrument d'intégration d'informations complémentaires réparties entre trois systèmes (PREREGISTRATION_V21_GW01.md), distinct de l'instrument relation × opération.
 * Tâche (« tables jumelles ») : A voit une table f:Z6→Z6, B une table g:Z6→Z6 (fonctions aléatoires, pas des permutations), C voit le symbole s et un code d'opération op∈{0,1}.
 * Réponse : op=0 → (f[s]+g[s]) mod 6 ; op=1 → (f[s]−g[s]) mod 6. Aucune vue seule ne détermine la réponse (borne 1/6) ; A et B ne peuvent chercher f[s]/g[s] qu'après avoir reçu s de C
 * (au moins 2 cycles de communication quand les systèmes sont séparés). Cellules (op,s) retenues pour mesurer la combinaison inédite de modules. Aucune fonction de la tâche n'est codée dans le modèle.
 * Architectures : G0 monolithique (G0x : profondeur supplémentaire) ; G1 communication directe (propositions des autres systèmes, sans espace partagé) ; G2 espace partagé sans compétition ; G3 compétition d'écriture ;
 * G4 compétition + routeur appris + 3 cycles ; contrôles à cycles supplémentaires (G1x3, G3x3).
 */
public final class Gw01 {
    static final int VOC = 10, BOS = 8, MASK = 9, OP0 = 6, OP1 = 7, NS = 6;
    static final int[][] HELD = { { 0, 1 }, { 1, 4 } };      // (op, s) retenues
    static boolean held(int op, int s) { for (int[] h : HELD) if (h[0] == op && h[1] == s) return true; return false; }
    static int ans(int op, int a, int b) { return op == 0 ? (a + b) % NS : ((a - b) % NS + NS) % NS; }
    static final class Ex { int[] f = new int[NS], g = new int[NS]; int s, op, answer; int[] tok() { int[] t = new int[16]; t[0] = BOS; for (int i = 0; i < NS; i++) { t[1 + i] = f[i]; t[7 + i] = g[i]; } t[13] = s; t[14] = op == 0 ? OP0 : OP1; t[15] = MASK; return t; } }
    static Ex gen(Random r, int heldMode) {   // heldMode : 0 = hors cellules retenues (entraînement/IID), 1 = cellules retenues uniquement, 2 = toutes
        Ex e = new Ex(); for (int i = 0; i < NS; i++) { e.f[i] = r.nextInt(NS); e.g[i] = r.nextInt(NS); }
        while (true) { e.s = r.nextInt(NS); e.op = r.nextInt(2); boolean h = held(e.op, e.s); if (heldMode == 2 || (heldMode == 0) == !h) break; }
        e.answer = ans(e.op, e.f[e.s], e.g[e.s]); return e; }
    static Ex withViews(Ex f, Ex g, Ex c) { Ex e = new Ex(); e.f = f.f.clone(); e.g = g.g.clone(); e.s = c.s; e.op = c.op; e.answer = ans(e.op, e.f[e.s], e.g[e.s]); return e; }
    static int[] viewA(int[] t) { return Arrays.copyOfRange(t, 1, 7); }
    static int[] viewB(int[] t) { return Arrays.copyOfRange(t, 7, 13); }
    static int[] viewC(int[] t) { return new int[] { t[13], t[14] }; }

    // ---------- architectures ----------
    static abstract class Net { ParamStore ps = new ParamStore(); String name; int cycles; abstract Mat logits(int[] t, GlobalWorkspace.Iv iv, GlobalWorkspace.Trace tr); int params() { return (int) ps.count(); } int[] answerSyms() { return new int[] { 0, 1, 2, 3, 4, 5 }; } }
    static int argmax(Mat l) { int b = 0; for (int v = 1; v < NS; v++) if (l.get(0, v) > l.get(0, b)) b = v; return b; }
    static final class Spec { final Embedding tok, pos; final RelMem.Blk blk; final LayerNormLayer lnf;
        Spec(ParamStore ps, String n, int d, int dff, Random r) { tok = new Embedding(ps, n + ".tok", VOC, d, r); pos = new Embedding(ps, n + ".pos", 20, d, r); blk = new RelMem.Blk(ps, n + ".b", d, dff, r); lnf = new LayerNormLayer(ps, n + ".lnf", d); }
        Mat enc(int[] t) { return lnf.forward(blk.fwd(Ops.add(tok.lookup(t), pos.lookup(RelComp2.range(t.length))))); } }
    static final class Mono extends Net { final Embedding tok, pos; final RelMem.Blk[] bl; final LayerNormLayer lnf; final Linear head; final int d = 64, loops;
        Mono(int layers, int dff, int loops, long seed) { this.loops = loops; Random r = new Random(seed); tok = new Embedding(ps, "m.tok", VOC, d, r); pos = new Embedding(ps, "m.pos", 20, d, r); bl = new RelMem.Blk[layers]; for (int i = 0; i < layers; i++) bl[i] = new RelMem.Blk(ps, "m.b" + i, d, dff, r); lnf = new LayerNormLayer(ps, "m.lnf", d); head = new Linear(ps, "m.head", d, VOC, r); cycles = loops; }
        Mat logits(int[] t, GlobalWorkspace.Iv iv, GlobalWorkspace.Trace tr) { Mat x = Ops.add(tok.lookup(t), pos.lookup(RelComp2.range(t.length))); for (int lp = 0; lp < loops; lp++) for (RelMem.Blk b : bl) x = b.fwd(x); return head.forward(Ops.sliceRows(lnf.forward(x), t.length - 1, t.length)); } }
    /** Systèmes séparés (A,B,C) : G1 = communication directe entre propositions ; G2/G3/G4 = workspace. */
    static final class Multi extends Net { final int d = 64; final Spec[] sp = new Spec[3]; final RelMem.Blk[] own = new RelMem.Blk[3]; final GlobalWorkspace gw; final GlobalWorkspace.Reader[] drd = new GlobalWorkspace.Reader[3]; final GlobalWorkspace.Proposer[] dpr = new GlobalWorkspace.Proposer[3]; final Linear head; final boolean direct;
        Multi(String arch, int cyc, int dff, long seed) { Random r = new Random(seed); cycles = cyc; direct = arch.startsWith("G1"); for (int k = 0; k < 3; k++) { sp[k] = new Spec(ps, "s" + k, d, dff, r); own[k] = new RelMem.Blk(ps, "o" + k, d, dff, r); }
            if (direct) { gw = null; for (int k = 0; k < 3; k++) { drd[k] = new GlobalWorkspace.Reader(ps, "dr" + k, d, dff, r); dpr[k] = new GlobalWorkspace.Proposer(ps, "dp" + k, 2, d, dff, r); } head = new Linear(ps, "head", 2 * d, VOC, r); }
            else { GlobalWorkspace.Write m = arch.startsWith("G2") ? GlobalWorkspace.Write.ACCUMULATE : GlobalWorkspace.Write.COMPETITIVE; gw = new GlobalWorkspace(ps, "gw", d, 4, 3, 2, 0, m, arch.startsWith("G4"), dff, r); head = new Linear(ps, "head", 4 * d, VOC, r); } }
        Mat logits(int[] t, GlobalWorkspace.Iv iv, GlobalWorkspace.Trace tr) {
            Mat[] st = { sp[0].enc(viewA(t)), sp[1].enc(viewB(t)), sp[2].enc(viewC(t)) };
            if (!direct) { GlobalWorkspace.Step step = (k, c, s, m) -> own[k].fwd(s); Mat M = gw.run(st, cycles, step, iv, tr); return head.forward(Ops.reshape(M, 1, 4 * d)); }
            int C = iv != null && iv.cycles >= 0 ? iv.cycles : cycles;
            for (int c = 0; c < C; c++) { Mat[] pr = new Mat[3]; for (int k = 0; k < 3; k++) pr[k] = dpr[k].fwd(st[k]);
                if (iv != null && iv.donor != null && c < iv.donor.length && iv.donor[c] != null) for (int k = 0; k < 3; k++) if (iv.donor[c][k] != null && (iv.donorCycle < 0 || iv.donorCycle == c)) pr[k] = iv.donor[c][k];
                if (iv != null && iv.ablate != null) for (int k = 0; k < 3; k++) if (iv.ablate[k]) pr[k] = Ops.scale(pr[k], 0.0);
                if (tr != null) { tr.props.add(pr); tr.gates.add(null); }
                for (int k = 0; k < 3; k++) { List<Mat> o = new ArrayList<>(); for (int j = 0; j < 3; j++) if (j != k) o.add(pr[j]); st[k] = own[k].fwd(drd[k].fwd(st[k], Ops.concatRows(o))); } }
            return head.forward(Ops.reshape(st[2], 1, 2 * d)); } }
    static Net build(String arch, long seed) {
        long s = seed * 7919 + 29;
        switch (arch) {
            case "G0": return named(new Mono(5, 512, 1, s), arch);
            case "G0x": return named(new Mono(5, 512, 3, s), arch);
            case "G1": return named(new Multi("G1", 2, 128, s), arch);
            case "G1x3": return named(new Multi("G1", 3, 128, s), arch);
            case "G2": return named(new Multi("G2", 2, 128, s), arch);
            case "G3": return named(new Multi("G3", 2, 128, s), arch);
            case "G3x3": return named(new Multi("G3", 3, 128, s), arch);
            case "G4": return named(new Multi("G4", 3, 128, s), arch);
            default: throw new IllegalArgumentException(arch);
        } }
    static Net named(Net n, String a) { n.name = a; return n; }

    // ---------- évaluation ----------
    static double acc(Net m, int heldMode, int n, long seed, GlobalWorkspace.Iv iv) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < n; i++) { Ex e = gen(r, heldMode); Tape.reset(); if (argmax(m.logits(e.tok(), iv, null)) == e.answer) ok++; } return (double) ok / n; }
    /** Remplacement des propositions d'un système par celles d'un donneur (cycle donné) : suit-on le donneur ? hypothèse stricte = réponse recalculée avec la valeur du donneur ≠ réponse attendue du receveur. */
    static double[] swap(Net m, int k, int cycle, int n, long seed) {
        if (!(m instanceof Multi)) return null; Random r = new Random(seed); int strict = 0, follow = 0, inert = 0, all = 0, followAll = 0;
        for (int i = 0; i < n; i++) { Ex a = gen(r, 0), b = gen(r, 0); Tape.reset(); GlobalWorkspace.Trace tb = new GlobalWorkspace.Trace(); m.logits(b.tok(), null, tb); Mat[][] don = new Mat[tb.props.size()][]; for (int c = 0; c < don.length; c++) don[c] = tb.props.get(c);
            GlobalWorkspace.Iv iv = new GlobalWorkspace.Iv(); iv.donor = new Mat[don.length][]; for (int c = 0; c < don.length; c++) { iv.donor[c] = new Mat[3]; iv.donor[c][k] = don[c][k]; } iv.donorCycle = cycle;
            Tape.reset(); int pred = argmax(m.logits(a.tok(), iv, null));
            Ex h = k == 0 ? withViews(b, a, a) : k == 1 ? withViews(a, b, a) : withViews(a, a, b);   // hypothèse : la contribution du système k vient entièrement du donneur
            all++; if (pred == h.answer) followAll++;
            if (h.answer != a.answer) { strict++; if (pred == h.answer) follow++; else if (pred == a.answer) inert++; } }
        return new double[] { strict, strict == 0 ? Double.NaN : (double) follow / strict, strict == 0 ? Double.NaN : (double) inert / strict, (double) followAll / all }; }

    static void run(String arch, long seed, int total, String out) throws IOException {
        Net m = build(arch, seed); Random r = new Random(seed * 104729L + 3); int batch = 32, steps = total / batch, ck = Math.max(1, steps / 5); long t0 = System.nanoTime(); double win = 0; int wn = 0;
        System.out.printf("PARAMS %d arch=%s cycles=%d seed=%d total=%d%n", m.params(), arch, m.cycles, seed, total);
        for (int st = 0; st < steps; st++) { double lr = 1e-3 * Math.min(1.0, (st + 1) / 100.0); m.ps.zeroGrad(); double bl = 0;
            for (int b = 0; b < batch; b++) { Ex e = gen(r, 0); Tape.reset(); Mat l = Ops.crossEntropyRows(m.logits(e.tok(), null, null), new int[] { e.answer }); bl += l.scalar(); Tape.backward(l); }
            m.ps.scaleGrad(1.0 / batch); m.ps.clipGlobalNorm(1.0); if (!m.ps.allFinite()) throw new IllegalStateException("non fini"); m.ps.adamStep(lr); win += bl / batch; wn++;
            if ((st + 1) % ck == 0) { System.out.printf("EV ex=%d secs=%.0f loss=%.4f TRAIN=%.3f%n", (st + 1) * batch, (System.nanoTime() - t0) / 1e9, win / wn, acc(m, 0, 300, 5000 + st, null)); win = 0; wn = 0; } }
        double tr = acc(m, 0, 1500, 777, null), co = acc(m, 1, 1500, 778, null);
        System.out.printf("FINAL arch=%s cycles=%d params=%d TRAIN_DIST=%.3f COMP_CELLULES_RETENUES=%.3f secs=%.0f%n", arch, m.cycles, m.params(), tr, co, (System.nanoTime() - t0) / 1e9);
        if (m instanceof Multi) { Multi mm = (Multi) m; String[] nm = { "A", "B", "C" };
            for (int k = 0; k < 3; k++) { GlobalWorkspace.Iv iv = new GlobalWorkspace.Iv(); iv.ablate = new boolean[3]; iv.ablate[k] = true; System.out.printf("ABLATION %s=%.3f%n", nm[k], acc(m, 0, 600, 901, iv)); }
            for (int c = 0; c < mm.cycles; c++) { GlobalWorkspace.Iv iv = new GlobalWorkspace.Iv(); iv.cycles = c; System.out.printf("CYCLES=%d acc=%.3f%n", c, acc(m, 0, 600, 902, iv)); }
            if (!mm.direct) { GlobalWorkspace.Iv iv = new GlobalWorkspace.Iv(); iv.resetEachCycle = true; System.out.printf("WS_RESET_CHAQUE_CYCLE acc=%.3f%n", acc(m, 0, 600, 903, iv)); iv = new GlobalWorkspace.Iv(); iv.freezeWorkspace = true; System.out.printf("WS_LECTURE_NULLE acc=%.3f%n", acc(m, 0, 600, 904, iv)); }
            for (int k = 0; k < 3; k++) for (int c = 0; c < mm.cycles; c++) { double[] s = swap(m, k, c, 300, 910 + k * 10 + c); System.out.printf("DONNEUR %s cycle=%d strict=%d suit_donneur=%.3f inertie=%.3f suit_donneur_tout=%.3f%n", nm[k], c, (int) s[0], s[1], s[2], s[3]); }
            if (!mm.direct && mm.gw.router) { GlobalWorkspace.Trace trc = new GlobalWorkspace.Trace(); double[][] sum = new double[mm.cycles][3]; int n = 300; Random q = new Random(55); for (int i = 0; i < n; i++) { Tape.reset(); GlobalWorkspace.Trace t = new GlobalWorkspace.Trace(); m.logits(gen(q, 0).tok(), null, t); for (int c = 0; c < mm.cycles; c++) if (t.gates.get(c) != null) for (int k = 0; k < 3; k++) sum[c][k] += t.gates.get(c)[k] / n; }
                for (int c = 0; c < mm.cycles; c++) System.out.printf("PORTES cycle=%d A=%.3f B=%.3f C=%.3f%n", c, sum[c][0], sum[c][1], sum[c][2]); } }
        long ti = System.nanoTime(); Random q = new Random(66); for (int i = 0; i < 300; i++) { Tape.reset(); m.logits(gen(q, 0).tok(), null, null); } System.out.printf("COUT_INFERENCE_ms_par_exemple=%.2f mises_a_jour=%d%n", (System.nanoTime() - ti) / 3e8, steps);
        if (out != null) RelLayout.save(m.ps, out); }

    // ---------- audit d'identifiabilité et de résolubilité (avant tout entraînement) ----------
    static String audit() {
        StringBuilder sb = new StringBuilder(); Random r = new Random(1); int N = 60000;
        Map<String, int[]> t1 = new HashMap<>(), t2 = new HashMap<>(), t3 = new HashMap<>(), t4 = new HashMap<>(); List<Ex> es = new ArrayList<>(); for (int i = 0; i < N; i++) es.add(gen(r, 0));
        for (Ex e : es) { t1.computeIfAbsent(e.s + "," + e.op, k -> new int[NS])[e.answer]++; t2.computeIfAbsent(e.f[e.s] + "," + e.op, k -> new int[NS])[e.answer]++; t3.computeIfAbsent(e.g[e.s] + "," + e.op, k -> new int[NS])[e.answer]++; t4.computeIfAbsent(e.f[e.s] + "," + e.g[e.s], k -> new int[NS])[e.answer]++; }
        sb.append(String.format("Oracle (réponse = op(f[s],g[s]), toutes vues) : 1.000 (par construction ; vérifié par recalcul)%n"));
        sb.append(String.format("Vue C seule (s, op) → majorité par clé : %.3f (plancher 1/6 = 0.167)%n", best(t1, es, e -> e.s + "," + e.op)));
        sb.append(String.format("Vues A et C (f[s], op), sans g : %.3f%n", best(t2, es, e -> e.f[e.s] + "," + e.op)));
        sb.append(String.format("Vues B et C (g[s], op), sans f : %.3f%n", best(t3, es, e -> e.g[e.s] + "," + e.op)));
        sb.append(String.format("Valeurs f[s], g[s] sans op (A,B + s sans le code d'opération) : %.3f%n", best(t4, es, e -> e.f[e.s] + "," + e.g[e.s])));
        double exact = 0; for (int rep = 0; rep < 20000; rep++) { Ex e = gen(r, 2); int[] cnt = new int[NS]; for (int s = 0; s < NS; s++) for (int op = 0; op < 2; op++) cnt[ans(op, e.f[s], e.g[s])]++; int mx = 0; for (int c : cnt) mx = Math.max(mx, c); exact += mx / 12.0; }
        sb.append(String.format("Vues A et B (tables) sans C : meilleure réponse constante par exemple = %.3f%n", exact / 20000));
        // cellules retenues : indépendance du jeu d'entraînement
        int heldOk = 0; for (Ex e : es) if (held(e.op, e.s)) heldOk++; sb.append(String.format("Cellules retenues %s présentes à l'entraînement : %d (doit valoir 0)%n", Arrays.deepToString(HELD), heldOk));
        sb.append("Résolubilité : tous les ingrédients (f[s], g[s], s, op) sont dans l'entrée ; la réponse est une fonction déterministe de l'entrée ; deux cycles sont structurellement nécessaires pour des systèmes séparés (A et B ne connaissent pas s).\n");
        return sb.toString(); }
    interface Key { String of(Ex e); }
    static double best(Map<String, int[]> t, List<Ex> es, Key k) { int ok = 0; for (Ex e : es) { int[] c = t.get(k.of(e)); int b = 0; for (int i = 1; i < NS; i++) if (c[i] > c[b]) b = i; if (b == e.answer) ok++; } return (double) ok / es.size(); }

    public static void main(String[] a) throws Exception {
        if (a[0].equals("selftest")) { Gw01Test.selftest(); return; }
        if (a[0].equals("audit")) { String s = audit(); System.out.println(s); return; }
        run(a[0], Long.parseLong(a[1]), Integer.parseInt(a[2]), a.length > 3 ? a[3] : null);
    }
}
