package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V21 — GW-02 : diagnostic du blocage d'apprentissage observé à GW-01 (PREREGISTRATION_V21_GW02.md). Même instrument « tables jumelles » (Gw01), mêmes architectures G0 (monolithique) et G3 (espace de travail compétitif).
 * Régimes : FINAL (supervision de la réponse seule) ; ORACLE (f[s], g[s] fournis : tables constantes, fonction intermédiaire exacte donnée) ; AUX (têtes auxiliaires f[s], g[s] sur les états de A/B, ou sur l'état final pour G0) ;
 * CURR (difficulté des tables : constantes → deux valeurs → arbitraires) ; PRE (préentraînement sur fonctions élémentaires LOOKF/LOOKG/COMBINE puis réponse finale) ; PREFZ (idem, encodeurs gelés pendant le premier tiers de la phase finale).
 * Les fonctions fournies ne sont pas des capacités acquises de façon autonome. CLI : Gw02 selftest | &lt;E1a|E1b|E1c|F&gt; &lt;G0|G3&gt; &lt;graine&gt; &lt;total&gt; [regime=FINAL] [lr=1e-3].
 */
public final class Gw02 {
    static final int NS = Gw01.NS, MASK = Gw01.MASK, BOS = Gw01.BOS;
    static final class Smp { int[] tok; int target; int fs, gs; }
    static Smp fromEx(Gw01.Ex e) { Smp s = new Smp(); s.tok = e.tok(); s.target = e.answer; s.fs = e.f[e.s]; s.gs = e.g[e.s]; return s; }
    static Smp oracle(Gw01.Ex e) { Gw01.Ex o = new Gw01.Ex(); Arrays.fill(o.f, e.f[e.s]); Arrays.fill(o.g, e.g[e.s]); o.s = e.s; o.op = e.op; o.answer = e.answer; return fromEx(o); }
    static Smp stage(Gw01.Ex e, Random r, int levels) { if (levels == 0) return oracle(e); Gw01.Ex o = new Gw01.Ex(); int[] fv = { r.nextInt(NS), r.nextInt(NS) }, gv = { r.nextInt(NS), r.nextInt(NS) }; for (int i = 0; i < NS; i++) { o.f[i] = fv[r.nextInt(2)]; o.g[i] = gv[r.nextInt(2)]; } o.f[e.s] = e.f[e.s]; o.g[e.s] = e.g[e.s]; o.s = e.s; o.op = e.op; o.answer = e.answer; return fromEx(o); }
    static Smp lookF(Gw01.Ex e) { Smp s = fromEx(e); for (int i = 7; i < 13; i++) s.tok[i] = MASK; s.tok[14] = MASK; s.target = e.f[e.s]; return s; }
    static Smp lookG(Gw01.Ex e) { Smp s = fromEx(e); for (int i = 1; i < 7; i++) s.tok[i] = MASK; s.tok[14] = MASK; s.target = e.g[e.s]; return s; }

    /** Réseau instrumenté : sorties de la réponse et états de A/B (ou état final pour G0). */
    static final class Mod { final Gw01.Net net; final Linear auxF, auxG; Mat[] last = new Mat[3]; Mat hid;
        Mod(Gw01.Net net, boolean aux, long seed) { this.net = net; Random r = new Random(seed * 31 + 7); auxF = aux ? new Linear(net.ps, "auxF", 64, NS, r) : null; auxG = aux ? new Linear(net.ps, "auxG", 64, NS, r) : null; }
        Mat logits(int[] t) {
            if (net instanceof Gw01.Mono) { Gw01.Mono m = (Gw01.Mono) net; Mat x = Ops.add(m.tok.lookup(t), m.pos.lookup(RelComp2.range(t.length))); for (int lp = 0; lp < m.loops; lp++) for (RelMem.Blk b : m.bl) x = b.fwd(x); hid = Ops.sliceRows(m.lnf.forward(x), t.length - 1, t.length); return m.head.forward(hid); }
            Gw01.Multi m = (Gw01.Multi) net; Mat[] st = { m.sp[0].enc(Gw01.viewA(t)), m.sp[1].enc(Gw01.viewB(t)), m.sp[2].enc(Gw01.viewC(t)) }; last = new Mat[3];
            GlobalWorkspace.Step step = (k, c, s, mm) -> { Mat o = m.own[k].fwd(s); last[k] = o; return o; }; Mat M = m.gw.run(st, m.cycles, step, null, null); return m.head.forward(Ops.reshape(M, 1, 4 * m.d)); }
        Mat auxLoss0(Smp s) { Tape.reset(); logits(s.tok); return auxLoss(s); }
        Mat auxLoss(Smp s) { Mat hF = net instanceof Gw01.Mono ? hid : Ops.meanRows(last[0]), hG = net instanceof Gw01.Mono ? hid : Ops.meanRows(last[1]); return Ops.add(Ops.crossEntropy(auxF.forward(hF), s.fs), Ops.crossEntropy(auxG.forward(hG), s.gs)); }
        int[] auxPred() { Mat hF = net instanceof Gw01.Mono ? hid : Ops.meanRows(last[0]), hG = net instanceof Gw01.Mono ? hid : Ops.meanRows(last[1]); return new int[] { Gw01.argmax(auxF.forward(hF)), Gw01.argmax(auxG.forward(hG)) }; } }

    static boolean frozen(String name) { return name.startsWith("m.b") || name.startsWith("m.tok") || name.startsWith("m.pos") || name.startsWith("m.lnf") || (name.length() > 1 && name.charAt(0) == 's' && Character.isDigit(name.charAt(1))); }
    static Smp sample(String task, String regime, Random r, double frac) {
        switch (task) { case "E1a": return lookF(Gw01.gen(r, 0)); case "E1b": return lookG(Gw01.gen(r, 0)); case "E1c": return oracle(Gw01.gen(r, 0)); }
        Gw01.Ex e = Gw01.gen(r, 0);
        switch (regime) {
            case "ORACLE": return oracle(e);
            case "CURR": return stage(e, r, frac < 1.0 / 3 ? 0 : frac < 2.0 / 3 ? 1 : 2);
            case "PRE": case "PREFZ": if (frac < 1.0 / 3) { int k = r.nextInt(3); return k == 0 ? lookF(e) : k == 1 ? lookG(e) : oracle(e); } return fromEx(e);
            default: return fromEx(e); } }

    static double acc(Mod m, String task, String regime, int n, long seed, int heldMode) {
        Random r = new Random(seed); int ok = 0; for (int i = 0; i < n; i++) { Smp s; if (task.equals("F")) s = fromEx(Gw01.gen(r, heldMode)); else s = sample(task, "FINAL", r, 1.0); Tape.reset(); if (Gw01.argmax(m.logits(s.tok)) == s.target) ok++; } return (double) ok / n; }

    static void run(String task, String arch, long seed, int total, String regime, double lrMax) {
        boolean aux = regime.equals("AUX"); Mod m = new Mod(Gw01.build(arch, seed), aux, seed); Random r = new Random(seed * 104729L + 3); int batch = 32, steps = total / batch, ck = Math.max(1, steps / 5); long t0 = System.nanoTime(); double win = 0; int wn = 0;
        System.out.printf("PARAMS %d task=%s arch=%s regime=%s seed=%d total=%d lr=%.4f%n", m.net.ps.count(), task, arch, regime, seed, total, lrMax);
        Map<Param, double[]> hold = new HashMap<>();
        for (int st = 0; st < steps; st++) { double frac = (double) st / steps; double lr = lrMax * Math.min(1.0, (st + 1) / 100.0); boolean fz = regime.equals("PREFZ") && frac >= 1.0 / 3 && frac < 2.0 / 3;
            if (fz) for (Param p : m.net.ps.all()) if (frozen(p.name)) hold.put(p, p.v.clone()); m.net.ps.zeroGrad(); double bl = 0;
            for (int b = 0; b < batch; b++) { Smp s = sample(task, regime, r, frac); Tape.reset(); Mat l = Ops.crossEntropyRows(m.logits(s.tok), new int[] { s.target }); if (aux) l = Ops.add(l, m.auxLoss(s)); bl += l.scalar(); Tape.backward(l); }
            m.net.ps.scaleGrad(1.0 / batch); if (!m.net.ps.allFinite()) throw new IllegalStateException("non fini"); String gnorm = ""; if ((st + 1) % ck == 0) gnorm = gradNorms(m); m.net.ps.clipGlobalNorm(1.0); m.net.ps.adamStep(lr);
            if (fz) for (Map.Entry<Param, double[]> en : hold.entrySet()) System.arraycopy(en.getValue(), 0, en.getKey().v, 0, en.getValue().length); win += bl / batch; wn++;
            if ((st + 1) % ck == 0) { System.out.printf("EV ex=%d secs=%.0f loss=%.4f TRAIN=%.3f %s%n", (st + 1) * batch, (System.nanoTime() - t0) / 1e9, win / wn, acc(m, task, regime, 300, 5000 + st, 0), gnorm); win = 0; wn = 0; } }
        double tr = acc(m, task, regime, 1500, 777, 0), co = task.equals("F") ? acc(m, task, regime, 1500, 778, 1) : Double.NaN;
        System.out.printf("FINAL task=%s arch=%s regime=%s params=%d TRAIN_DIST=%.3f COMP_CELLULES_RETENUES=%.3f secs=%.0f%n", task, arch, regime, m.net.ps.count(), tr, co, (System.nanoTime() - t0) / 1e9);
        if (aux) { Random q = new Random(88); int a = 0, b = 0, n = 600; for (int i = 0; i < n; i++) { Smp s = fromEx(Gw01.gen(q, 0)); Tape.reset(); m.logits(s.tok); int[] p = m.auxPred(); if (p[0] == s.fs) a++; if (p[1] == s.gs) b++; } System.out.printf("AUX_ACC f[s]=%.3f g[s]=%.3f%n", (double) a / n, (double) b / n); }
        if (task.equals("F") && m.net instanceof Gw01.Multi) { String[] nm = { "A", "B", "C" }; for (int k = 0; k < 3; k++) { GlobalWorkspace.Iv iv = new GlobalWorkspace.Iv(); iv.ablate = new boolean[3]; iv.ablate[k] = true; System.out.printf("ABLATION %s=%.3f%n", nm[k], Gw01.acc(m.net, 0, 600, 901, iv)); } } }
    static String gradNorms(Mod m) { Map<String, Double> g = new TreeMap<>(); for (Param p : m.net.ps.all()) { String key = p.name.startsWith("s0") ? "A" : p.name.startsWith("s1") ? "B" : p.name.startsWith("s2") ? "C" : p.name.startsWith("gw") ? "gw" : p.name.startsWith("head") || p.name.startsWith("m.head") ? "head" : p.name.startsWith("m.") ? "mono" : "autre"; double s = 0; for (double x : p.g) s += x * x; g.merge(key, s, Double::sum); } StringBuilder sb = new StringBuilder("GRAD"); for (Map.Entry<String, Double> e : g.entrySet()) sb.append(String.format(" %s=%.3g", e.getKey(), Math.sqrt(e.getValue()))); return sb.toString(); }

    public static void main(String[] a) throws Exception {
        if (a[0].equals("selftest")) { Gw02Test.selftest(); return; }
        Map<String, String> o = new HashMap<>(); for (int i = 4; i < a.length; i++) { String[] kv = a[i].split("=", 2); o.put(kv[0], kv[1]); }
        run(a[0], a[1], Long.parseLong(a[2]), Integer.parseInt(a[3]), o.getOrDefault("regime", "FINAL"), Double.parseDouble(o.getOrDefault("lr", "1e-3"))); }
}
