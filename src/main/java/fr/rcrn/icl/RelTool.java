package fr.rcrn.icl;

import fr.rcrn.evaluation.baseline.SequenceTransformer;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/** V20 ICL-01a″ : instruments, références, entraînement (M0 action, M1 conséquence, M2 conjoint, M0S régime « une expérience suffit »), évaluation à poids figés. */
public final class RelTool {
    static final int D = Integer.getInteger("rel.d", 64), HEADS = 4, LAYERS = Integer.getInteger("rel.layers", 3), DFF = Integer.getInteger("rel.dff", 128), MAXLEN = 112;
    static SequenceTransformer newNet(long seed) { return new SequenceTransformer(Rel.VOCAB, D, HEADS, LAYERS, DFF, MAXLEN, seed); }
    static final String[] TRAIN_MODES = { "ALL", "MARK", "STRUCT", "RAW" };

    // ---------- échantillonnage d'entraînement ----------
    static Rel.Inst sample(Random r, String regime) {
        String cat; boolean decoy;
        if (regime.equals("S")) { cat = "S"; decoy = false; }
        else { double u = r.nextDouble(); cat = u < 0.25 ? "S" : u < 0.55 ? "D" : u < 0.75 ? "N" : "M"; decoy = r.nextDouble() < 0.3; }
        return Rel.gen(cat, r, decoy, false);
    }
    static int[] order(int i, int j, Random r) { return r.nextBoolean() ? new int[] { i, j } : new int[] { j, i }; }
    /** Séquence de politique : préfixe + ACT i j (perte sur i, j). from[0] = indice du premier jeton cible. */
    /** Chaque séquence retourne aussi les positions de perte (jeton précédent la cible) : cibles propres à l'objectif du modèle + observations y du contexte (perte auxiliaire perceptive commune à tous les modèles). */
    static int[] policySeq(Rel.Inst in, String mode, Random r, List<Integer> pos) {
        List<Integer> ob = new ArrayList<>(); List<Integer> t = Rel.prefix(in, mode, null, ob); t.add(Rel.ACT); int a0 = t.size() - 1; int[] o = order(in.ai(), in.aj(), r); Rel.tuple(t, in.q[o[0]]); Rel.tuple(t, in.q[o[1]]);
        for (int k = a0; k < t.size() - 1; k++) pos.add(k); for (int c : ob) pos.add(c - 1); return Rel.arr(t);
    }
    static int[] worldSeq(Rel.Inst in, String mode, Random r, List<Integer> pos, boolean dense) {
        List<Integer> cp = new ArrayList<>(), ob = new ArrayList<>(); List<Integer> t = Rel.prefix(in, mode, cp, ob); t.add(Rel.ACT); int[] pr; if (r.nextBoolean()) pr = new int[] { in.ai(), in.aj() }; else { List<int[]> l = Rel.pairs(); do pr = l.get(r.nextInt(l.size())); while (pr[0] == in.ai() && pr[1] == in.aj()); }
        int[] o = order(pr[0], pr[1], r); boolean ok = Rel.ok(in, o[0], o[1]); Rel.tuple(t, in.q[o[0]]); Rel.tuple(t, in.q[o[1]]); if (dense) for (int c : cp) pos.add(c - 1); pos.add(t.size() - 1); pos.add(t.size()); for (int c : ob) pos.add(c - 1);
        t.add(ok ? Rel.OK : Rel.FAIL); t.add(ok ? Rel.EF0 + in.eff : Rel.EFN); return Rel.arr(t);
    }
    static Mat posLoss(SequenceTransformer net, int[] toks, List<Integer> pos) {
        Mat logits = net.forward(toks); int[] ps = new int[pos.size()], tg = new int[pos.size()]; for (int i = 0; i < ps.length; i++) { ps[i] = pos.get(i); tg[i] = toks[ps[i] + 1]; } return Ops.crossEntropyRows(Ops.gatherRows(logits, ps), tg);
    }
    static void train(String model, long seed, int nSeq, String out, double wPol, boolean dense) throws IOException {
        SequenceTransformer net = newNet(seed * 7919 + 13); Random r = new Random(seed * 104729L + model.hashCode()); int batch = 8, steps = nSeq / batch; double lr0 = 2e-3; long t0 = System.nanoTime(); double acc = 0; int accN = 0; int[] from = new int[1];
        String regime = model.equals("M0S") ? "S" : "ALL";
        for (int st = 0; st < steps; st++) {
            double lr = lr0 * Math.min(1.0, (st + 1) / 50.0) * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * st / steps))); net.ps.zeroGrad(); double tot = 0;
            for (int b = 0; b < batch; b++) {
                Rel.Inst in = sample(r, regime); String mode = TRAIN_MODES[r.nextInt(TRAIN_MODES.length)]; boolean pol;
                switch (model) { case "M1": pol = false; break; case "M2": pol = r.nextDouble() < wPol; break; default: pol = true; }
                List<Integer> dn = new ArrayList<>(); int[] toks = pol ? policySeq(in, mode, r, dn) : worldSeq(in, mode, r, dn, dense);
                Tape.reset(); Mat l = posLoss(net, toks, dn); tot += l.scalar(); Tape.backward(l);
            }
            net.ps.scaleGrad(1.0 / batch); net.ps.clipGlobalNorm(1.0); if (!net.ps.allFinite()) throw new IllegalStateException("non fini"); net.ps.adamStep(lr); acc += tot / batch; accN++;
            if ((st + 1) % 100 == 0) { System.out.printf("%s seed=%d pas %d/%d perte %.4f (%.0f s)%n", model, seed, st + 1, steps, acc / accN, (System.nanoTime() - t0) / 1e9); acc = 0; accN = 0; }
        }
        IclTool.save(net, new File(out)); System.out.printf("TRAIN_DONE cond=%s seed=%d nseq=%d wPol=%.2f secs=%.0f%n", model, seed, nSeq, wPol, (System.nanoTime() - t0) / 1e9);
    }

    // ---------- décodage ----------
    /** log P(ACT x y | préfixe) pour la paire (i, j) dans l'ordre donné. */
    static double actLogp(SequenceTransformer net, List<Integer> pre, int i, int j, Rel.Inst in) {
        List<Integer> t = new ArrayList<>(pre); t.add(Rel.ACT); int start = t.size(); Rel.tuple(t, in.q[i]); Rel.tuple(t, in.q[j]); int[] toks = Rel.arr(t); Tape.reset(); Mat l = net.forward(toks); double lp = 0;
        for (int k = start; k < toks.length; k++) { double mx = -1e300; for (int v = 0; v < Rel.VOCAB; v++) mx = Math.max(mx, l.get(k - 1, v)); double z = 0; for (int v = 0; v < Rel.VOCAB; v++) z += Math.exp(l.get(k - 1, v) - mx); lp += l.get(k - 1, toks[k]) - mx - Math.log(z); }
        return lp;
    }
    /** Décision de politique : parmi les 15 actions légales, celle de plus grande vraisemblance (moyenne des deux ordres). */
    static int[] decode(SequenceTransformer net, List<Integer> pre, Rel.Inst in) {
        int[] best = null; double bl = -1e300; for (int[] pr : Rel.pairs()) { double a = actLogp(net, pre, pr[0], pr[1], in), b = actLogp(net, pre, pr[1], pr[0], in); double m = Math.max(a, b), lp = m + Math.log(Math.exp(a - m) + Math.exp(b - m)); if (lp > bl) { bl = lp; best = pr; } } return best;
    }
    static double pOk1(SequenceTransformer net, List<Integer> pre, int i, int j, Rel.Inst in) {
        List<Integer> t = new ArrayList<>(pre); t.add(Rel.ACT); Rel.tuple(t, in.q[i]); Rel.tuple(t, in.q[j]); Tape.reset(); Mat l = net.forward(Rel.arr(t)); int last = l.r - 1; double a = l.get(last, Rel.OK), b = l.get(last, Rel.FAIL); double m = Math.max(a, b); double ea = Math.exp(a - m), eb = Math.exp(b - m); return ea / (ea + eb);
    }
    static double pOk(SequenceTransformer net, List<Integer> pre, int i, int j, Rel.Inst in) { return 0.5 * (pOk1(net, pre, i, j, in) + pOk1(net, pre, j, i, in)); }
    /** Règle de décision générique pour un modèle de monde : exécuter mentalement les 15 actions candidates, choisir celle dont P(succès) prédite est maximale (aucun planificateur privilégié) ; retourne la paire, p de chaque action. */
    static int[] worldDecide(SequenceTransformer net, List<Integer> pre, double[] pk, Rel.Inst in) {
        List<int[]> ps = Rel.pairs(); int bi = 0; for (int k = 0; k < ps.size(); k++) { pk[k] = pOk(net, pre, ps.get(k)[0], ps.get(k)[1], in); if (pk[k] > pk[bi]) bi = k; } return ps.get(bi);
    }

    // ---------- évaluation ----------
    static String js(String k, Object v) { return "\"" + k + "\":" + (v instanceof String ? "\"" + v + "\"" : v); }
    static void eval(String wfile, String model, long seed, String outFile, long instSeed, int n) throws IOException {
        SequenceTransformer net = newNet(1); IclTool.load(net, new File(wfile)); List<double[]> frozen = net.ps.snapshot(); boolean hasPol = !model.equals("M1"), hasWorld = model.equals("M1") || model.equals("M2");
        Random rs = new Random(instSeed); String[] cats = { "S", "D", "N", "M" }; PrintWriter w = new PrintWriter(new FileWriter(outFile)); long t0 = System.nanoTime(); int cnt = 0;
        for (String cat : cats) for (int variant = 0; variant < 3; variant++) for (int q = 0; q < n; q++) {
            Rel.Inst in = Rel.gen(cat, rs, variant == 1, variant == 2); String vname = variant == 0 ? "std" : variant == 1 ? "decoy" : "newv"; String[] modes = variant == 0 ? Rel.MODES : new String[] { "ALL" };
            for (String mode : modes) {
                List<Integer> pre = Rel.prefix(in, mode); String base = js("model", model) + "," + js("seed", seed) + "," + js("cat", cat) + "," + js("var", vname) + "," + js("mode", mode) + "," + js("id", q);
                if (hasPol) { int[] a = decode(net, pre, in); w.println("{" + base + "," + js("rule", "pol") + "," + js("succ", Rel.ok(in, a[0], a[1]) ? 1 : 0) + "," + js("pair", a[0] * 10 + a[1]) + "}"); }
                if (hasWorld) {
                    double[] pk = new double[15]; int[] a = worldDecide(net, pre, pk, in); List<int[]> ps = Rel.pairs(); double ll = 0, pt = 0, pw = 0; int below = 0;
                    for (int k = 0; k < 15; k++) { boolean y = Rel.ok(in, ps.get(k)[0], ps.get(k)[1]); double p = Math.min(1 - 1e-9, Math.max(1e-9, pk[k])); ll += -(y ? Math.log(p) : Math.log(1 - p)) / 15; if (y) pt = pk[k]; else { pw += pk[k] / 14; } }
                    for (int k = 0; k < 15; k++) if (!Rel.ok(in, ps.get(k)[0], ps.get(k)[1]) && pk[k] < pt) below++;
                    w.println("{" + base + "," + js("rule", "world") + "," + js("succ", Rel.ok(in, a[0], a[1]) ? 1 : 0) + "," + js("pair", a[0] * 10 + a[1]) + "," + js("ptrue", pt) + "," + js("pwrong", pw) + "," + js("auc", below / 14.0) + "," + js("ll", ll) + "}");
                }
                cnt++;
            }
        }
        // paires contrefactuelles : même requête, mêmes expériences et mêmes actions de contexte ; seules les conséquences changent (mécanismes différents)
        for (int g = 0; g < n; g++) {
            Rel.Inst[] cf = cfPair(rs); List<Integer> p1 = Rel.prefix(cf[0], "ALL"), p2 = Rel.prefix(cf[1], "ALL"); int[] pa = cf[0].propPair[cf[0].P], pb = cf[1].propPair[cf[1].P]; StringBuilder sb = new StringBuilder("{" + js("model", model) + "," + js("seed", seed) + "," + js("cat", "CF") + "," + js("id", g));
            if (hasPol) { int[] a1 = decode(net, p1, cf[0]), a2 = decode(net, p2, cf[1]); sb.append("," + js("s1", Rel.ok(cf[0], a1[0], a1[1]) ? 1 : 0) + "," + js("s2", Rel.ok(cf[1], a2[0], a2[1]) ? 1 : 0) + "," + js("diff", (a1[0] != a2[0] || a1[1] != a2[1]) ? 1 : 0)); }
            if (hasWorld) sb.append(String.format(Locale.ROOT, ",\"a1c1\":%.5f,\"a1c2\":%.5f,\"a2c1\":%.5f,\"a2c2\":%.5f", pOk(net, p1, pa[0], pa[1], cf[0]), pOk(net, p2, pa[0], pa[1], cf[1]), pOk(net, p1, pb[0], pb[1], cf[0]), pOk(net, p2, pb[0], pb[1], cf[1])));
            w.println(sb + "}");
        }
        // invariance : même requête, même P ; contextes de catégories différentes (S, D, N, M)
        for (int g = 0; g < n; g++) {
            Rel.Inst b = Rel.base(rs, false); StringBuilder sb = new StringBuilder("{" + js("model", model) + "," + js("seed", seed) + "," + js("cat", "INV") + "," + js("id", g));
            if (hasPol) { for (String c : cats) { Rel.Inst in = Rel.withContext(b, c, rs); int[] a = decode(net, Rel.prefix(in, "ALL"), in); sb.append("," + js("p" + c, a[0] * 10 + a[1]) + "," + js("s" + c, Rel.ok(in, a[0], a[1]) ? 1 : 0)); } }
            w.println(sb + "}");
        }
        w.close(); if (!IclTool.snapEq(frozen, net.ps.snapshot())) throw new IllegalStateException("poids modifiés"); System.out.printf("EVAL_DONE %s seed=%d cases=%d secs=%.0f%n", model, seed, cnt, (System.nanoTime() - t0) / 1e9);
    }
    /** Paire contrefactuelle : deux instances partageant requête et expériences (objets, indices) ; P différent donc conséquences différentes. Plan : e1 {π0,π1}, e2 {π1,π2}. */
    static Rel.Inst[] cfPair(Random r) {
        Rel.Inst b = Rel.base(r, false); int[] pi = { 0, 1, 2 }; Rel.shuffle(pi, r); int[] masks = { (1 << pi[0]) | (1 << pi[1]), (1 << pi[1]) | (1 << pi[2]) }; int p = r.nextInt(3), q; do q = r.nextInt(3); while (q == p);
        Rel.Exp[] tmpl = { Rel.mk(masks[0], b, r), Rel.mk(masks[1], b, r) }; boolean sw = r.nextBoolean(); Rel.Inst[] res = new Rel.Inst[2]; int[] Ps = { p, q };
        for (int w = 0; w < 2; w++) {
            Rel.Inst in = new Rel.Inst(); in.cat = "CF"; in.P = Ps[w]; in.eff = b.eff; in.q = b.q; in.propPair = b.propPair; in.ctxVals = b.ctxVals; in.qVals = b.qVals;
            for (int k = 0; k < 2; k++) { Rel.Exp e = new Rel.Exp(); e.x = tmpl[k].x; e.y = tmpl[k].y; e.ix = tmpl[k].ix; e.iy = tmpl[k].iy; e.ok = (masks[k] >> Ps[w] & 1) == 1; in.ctx.add(e); }
            if (sw) Collections.reverse(in.ctx); res[w] = in;
        }
        return res;
    }

    // ---------- références et validation des instruments ----------
    static void refs(long seed, int n, String audit) throws IOException {
        Random r = new Random(seed); String[] cats = { "S", "D", "N", "M", "A" }; PrintWriter pw = audit == null ? null : new PrintWriter(new FileWriter(audit));
        System.out.println("références anti-raccourcis (autonomes : mêmes observations que le Transformer ; ORACLES : inférence exhaustive d'espace d'hypothèses, expert) — succès moyen");
        System.out.print("catégorie\tvariante\tn"); for (String s : Rel.REFS) System.out.print("\t" + s); System.out.println();
        int viol = 0;
        for (String cat : cats) for (int variant = 0; variant < 3; variant++) {
            double[] s = new double[Rel.REFS.length]; double nAll = 0, nSingMax = 0, nMin = 99, lastSuff = 0, firstSuff = 0;
            for (int q = 0; q < n; q++) {
                Rel.Inst in = Rel.gen(cat, r, variant == 1, variant == 2);
                for (int k = 0; k < s.length; k++) { int[] a = Rel.ref(k, in, r); s[k] += Rel.ok(in, a[0], a[1]) ? 1 : 0; }
                int all = Rel.consistent(in.ctx).size(); int mn = 99, mx = 0; for (Rel.Exp e : in.ctx) { int c = Rel.consistent(e).size(); mn = Math.min(mn, c); mx = Math.max(mx, c); }
                int cl = Rel.consistent(in.ctx.get(in.ctx.size() - 1)).size(), cf = Rel.consistent(in.ctx.get(0)).size(); lastSuff += cl == 1 ? 1 : 0; firstSuff += cf == 1 ? 1 : 0; nAll += all; nSingMax += mx; nMin = Math.min(nMin, mn);
                boolean bad;
                switch (cat) { case "S": bad = all != 1 || mn != 1; break; case "A": bad = all != 2; break; default: bad = all != 1 || mn < 2; }
                if (bad) viol++;
                if (pw != null && variant == 0 && q < 50) pw.println(cat + "\tP=" + in.P + "\tcontexte=" + in.ctx.size() + "\thypothèses cohérentes (tout)=" + all + "\tpar expérience seule=" + mn + ".." + mx + "\tdernière suffit=" + (cl == 1) + "\tpremière suffit=" + (cf == 1));
            }
            System.out.printf("%s\t%s\t%d", cat, variant == 0 ? "std" : variant == 1 ? "leurre" : "valeurs inédites", n); for (double x : s) System.out.printf("\t%.3f", x / n); System.out.printf("   | hyp. cohérentes (tout) %.2f ; une seule expérience : max %.2f ; dernière expérience suffit %.2f ; première %.2f%n", nAll / n, nSingMax / n, lastSuff / n, firstSuff / n);
        }
        // équilibres et absence de fuites
        int[] pc = new int[3]; int[] pos = new int[15]; int share = 0, tot = 0; Map<String, int[]> lastOk = new HashMap<>();
        for (int q = 0; q < 6000; q++) { String cat = cats[q % 4]; Rel.Inst in = Rel.gen(cat, r, false, q % 2 == 0); pc[in.P]++; pos[in.ai() * 3 + (in.aj() > 2 ? 2 : in.aj() - 1) % 3 + 0]++; tot++;
            Set<Integer>[] cv = new Set[3]; for (int p = 0; p < 3; p++) cv[p] = new HashSet<>(); for (Rel.Exp e : in.ctx) for (int p = 0; p < 3; p++) { cv[p].add(e.x[p]); cv[p].add(e.y[p]); } boolean sh = false; for (int[] o : in.q) for (int p = 0; p < 3; p++) if (cv[p].contains(o[p])) sh = true; if (sh) share++;
            int[] ex = lastOk.computeIfAbsent(cat, z -> new int[2]); Rel.Exp l = in.ctx.get(in.ctx.size() - 1); ex[0]++; if (l.ok) ex[1]++; }
        System.out.println("équilibre de P : " + Arrays.toString(pc) + " ; part des requêtes dont une valeur apparaît dans le contexte (hors leurre) : " + share + "/" + tot + " ; part de contextes dont la DERNIÈRE expérience est une réussite : " + lastOk.entrySet().stream().map(e -> e.getKey() + "=" + String.format("%.2f", e.getValue()[1] / (double) e.getValue()[0])).sorted().toList());
        System.out.println("violations des contraintes d'identifiabilité (D,N,M : identifiable par l'ensemble, ambigu pour chaque expérience seule ; S : une expérience suffit ; A : 2 hypothèses) : " + viol);
        if (pw != null) pw.close();
    }
    static boolean validate() {
        int fail = 0; Random r = new Random(5);
        Rel.Inst in = Rel.gen("D", r, false, false); List<Integer> all = Rel.consistent(in.ctx); fail += all.size() == 1 ? 0 : 1;
        for (String c : new String[] { "S", "D", "N", "M", "A" }) for (int q = 0; q < 2000; q++) { Rel.Inst x = Rel.gen(c, r, q % 3 == 0, q % 3 == 1);
            List<Integer> cs = Rel.consistent(x.ctx); if (!cs.contains(1 << x.P)) { fail++; System.out.println("vérité exclue " + c); break; }
            if (!c.equals("A") && cs.size() != 1) { fail++; System.out.println("non identifiable " + c); break; } if (c.equals("A") && cs.size() != 2) { fail++; System.out.println("A pas à 2 hypothèses"); break; }
            int[] best = Rel.bestPair(x, cs, r); if (!c.equals("A") && !Rel.ok(x, best[0], best[1])) { fail++; System.out.println("oracle échoue " + c); break; }
            int nm = 0; for (int[] pr : Rel.pairs()) if (Rel.ok(x, pr[0], pr[1])) nm++; if (nm != 1) { fail++; System.out.println("plusieurs paires correctes " + c + " " + nm); break; }
            if (x.decoy) { int[] pp = x.propPair[(x.P + 1) % 3]; } }
        System.out.println(fail == 0 ? "VALIDATION RelWorld : OK" : "VALIDATION RelWorld : ÉCHEC " + fail); return fail == 0;
    }

    public static void main(String[] a) throws Exception {
        switch (a[0]) {
            case "validate": System.exit(validate() ? 0 : 1); break;
            case "refs": refs(Long.parseLong(a[1]), Integer.parseInt(a[2]), a.length > 3 ? a[3] : null); break;
            case "train": train(a[1], Long.parseLong(a[2]), Integer.parseInt(a[3]), a[4], a.length > 5 ? Double.parseDouble(a[5]) : 0.5, a.length > 6 && a[6].equals("dense")); break;
            case "eval": eval(a[1], a[2], Long.parseLong(a[3]), a[4], Long.parseLong(a[5]), Integer.parseInt(a[6])); break;
            default: System.out.println("validate | refs <graine> <n> [audit] | train <M0|M1|M2|M0S> <graine> <n_seq> <sortie> [wPol] | eval <poids> <modèle> <graine> <sortie> <graine_instances> <n>");
        }
    }
}
