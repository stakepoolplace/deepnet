package fr.rcrn.icl;

import fr.rcrn.evaluation.baseline.SequenceTransformer;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/** V20 ICL-01a : validation de SequenceTransformer, débit, audit d'identifiabilité, entraînement et évaluation à poids figés. Usage : voir main. Aucun LLM, aucune bibliothèque externe. */
public final class IclTool {
    static final int D = 64, HEADS = 4, LAYERS = 3, DFF = 128, MAXLEN = 288, KMAX = 4;
    static SequenceTransformer newNet(long seed) { return new SequenceTransformer(Tok.VOCAB, D, HEADS, LAYERS, DFF, MAXLEN, seed); }

    // ================= validation de SequenceTransformer =================
    static int pass = 0, fail = 0;
    static void check(String name, boolean ok, String info) { if (ok) pass++; else fail++; System.out.printf("%-72s %s %s%n", name, ok ? "OK" : "ÉCHEC", info); }
    static double loss(SequenceTransformer m, int[] t, int from) { Tape.reset(); return m.lossFrom(t, from).scalar(); }
    static void validate() {
        Random r = new Random(1);
        SequenceTransformer m = new SequenceTransformer(12, 16, 2, 2, 32, 24, 5);
        int[] t = new int[14]; for (int i = 0; i < t.length; i++) t[i] = r.nextInt(12);
        // 1. masquage causal / absence de fuite : modifier les jetons futurs ne change pas les logits passés
        Tape.reset(); Mat a = m.forward(t); int[] t2 = t.clone(); for (int i = 8; i < t2.length; i++) t2[i] = (t2[i] + 5) % 12; Tape.reset(); Mat b = m.forward(t2);
        double md = 0; for (int i = 0; i < 8; i++) for (int j = 0; j < 12; j++) md = Math.max(md, Math.abs(a.get(i, j) - b.get(i, j)));
        double mdFut = 0; for (int j = 0; j < 12; j++) mdFut = Math.max(mdFut, Math.abs(a.get(13, j) - b.get(13, j)));
        check("masque causal : logits des positions < 8 inchangés si les jetons ≥ 8 changent", md < 1e-12, "écart max " + md + " ; position 13 modifiée : " + (mdFut > 1e-9));
        // 2. gradients : différences finies sur 24 composantes de paramètres
        double worst = 0; Tape.reset(); m.ps.zeroGrad(); Tape.backward(m.lossFrom(t, 3)); List<Param> ps = m.ps.all(); int checked = 0;
        Map<Param, double[]> an = new HashMap<>(); for (Param p : ps) an.put(p, p.g.clone());
        for (int n = 0; n < 24; n++) {
            Param p = ps.get(r.nextInt(ps.size())); int i = r.nextInt(p.v.length); double old = p.v[i], eps = 1e-5; p.v[i] = old + eps; double lp = loss(m, t, 3); p.v[i] = old - eps; double lm = loss(m, t, 3); p.v[i] = old;
            double num = (lp - lm) / (2 * eps), ana = an.get(p)[i]; double rel = Math.abs(num - ana) / Math.max(1e-6, Math.abs(num) + Math.abs(ana)); worst = Math.max(worst, rel); checked++;
        }
        check("gradients analytiques = différences finies (24 composantes)", worst < 1e-4, "erreur relative max " + worst);
        // 3. lossFrom = entropie croisée uniquement sur les positions ≥ from (sans perte sur le prompt)
        Tape.reset(); Mat lg = m.forward(t); int from = 6, n = t.length - 1 - from; double manual = 0;
        for (int i = 0; i < n; i++) { double mx = -1e300; for (int j = 0; j < 12; j++) mx = Math.max(mx, lg.get(from + i, j)); double s = 0; for (int j = 0; j < 12; j++) s += Math.exp(lg.get(from + i, j) - mx); manual += mx + Math.log(s) - lg.get(from + i, t[from + 1 + i]); }
        manual /= n; check("lossFrom = moyenne de l'entropie croisée sur les positions [from, T−2] (aucune perte sur le prompt)", Math.abs(manual - loss(m, t, from)) < 1e-9, "écart " + Math.abs(manual - loss(m, t, from)));
        // 4. le modèle exploite le prompt malgré l'absence de perte : gradient non nul sur l'embedding d'un jeton présent seulement dans le prompt, et les prédictions changent avec le prompt
        int[] u = new int[12]; Arrays.fill(u, 1); u[0] = 11; u[1] = 2; u[2] = 3; u[8] = 4; u[9] = 5; u[10] = 6; u[11] = 7; // jeton 11 seulement en position 0 (prompt)
        Tape.reset(); m.ps.zeroGrad(); Tape.backward(m.lossFrom(u, 8)); double gsum = 0; for (Param p : m.ps.all()) if (p.name.contains("tok")) for (int j = 0; j < 16; j++) gsum += Math.abs(p.g[11 * 16 + j]);
        int[] u2 = u.clone(); u2[0] = 10; double l1 = loss(m, u, 8), l2 = loss(m, u2, 8);
        check("information du prompt exploitée : gradient ≠ 0 sur le jeton du prompt et perte dépendante du prompt", gsum > 1e-10 && Math.abs(l1 - l2) > 1e-9, "|g|=" + gsum + " ; Δperte=" + Math.abs(l1 - l2));
        // 5. décroissance de la perte sur un petit problème contrôlé (cycle déterministe a→b→c→a avec 4 motifs)
        SequenceTransformer s = new SequenceTransformer(12, 32, 2, 2, 64, 24, 11); Random rr = new Random(3); double first = 0, last = 0;
        for (int step = 0; step < 300; step++) {
            s.ps.zeroGrad(); double tot = 0;
            for (int b2 = 0; b2 < 8; b2++) { int[] q = new int[16]; int st = rr.nextInt(12); for (int i = 0; i < q.length; i++) q[i] = (st + 5 * i) % 12; Tape.reset(); Mat l = s.lossFrom(q, 0); tot += l.scalar(); Tape.backward(l); }
            s.ps.scaleGrad(1.0 / 8); s.ps.clipGlobalNorm(1.0); s.ps.adamStep(3e-3); if (step == 0) first = tot / 8; if (step == 299) last = tot / 8;
        }
        check("la perte décroît sur un problème contrôlé (cycle déterministe)", last < 0.3 * first, String.format("%.3f → %.3f", first, last));
        // 6. reproductibilité
        SequenceTransformer m1 = new SequenceTransformer(12, 16, 2, 2, 32, 24, 5), m2 = new SequenceTransformer(12, 16, 2, 2, 32, 24, 5);
        check("reproductibilité : même graine ⇒ mêmes paramètres et même perte", loss(m1, t, 3) == loss(m2, t, 3) && snapEq(m1.ps.snapshot(), m2.ps.snapshot()), "");
        // 7. sauvegarde / rechargement
        try { File f = File.createTempFile("icl", ".w"); save(s, f); SequenceTransformer s2 = new SequenceTransformer(12, 32, 2, 2, 64, 24, 999); load(s2, f); int[] q = new int[16]; for (int i = 0; i < q.length; i++) q[i] = (3 + 5 * i) % 12;
            check("sauvegarde puis rechargement : mêmes logits (écart 0)", loss(s, q, 0) == loss(s2, q, 0), ""); f.delete(); } catch (IOException e) { check("sauvegarde/rechargement", false, e.toString()); }
        // 8. inférence à paramètres gelés : aucun changement de paramètre ni de gradient
        List<double[]> before = s.ps.snapshot(); double[] g0 = new double[0]; for (int i = 0; i < 50; i++) { int[] q = new int[16]; for (int j = 0; j < q.length; j++) q[j] = rr.nextInt(12); Tape.reset(); s.forward(q); }
        check("inférence gelée : paramètres inchangés après 50 passes avant", snapEq(before, s.ps.snapshot()), "");
    }
    /** Point d'entrée de test (JUnit) : nombre de contrôles en échec. */
    public static int runValidation() { pass = 0; fail = 0; validate(); return fail; }
    static boolean snapEq(List<double[]> a, List<double[]> b) { if (a.size() != b.size()) return false; for (int i = 0; i < a.size(); i++) if (!Arrays.equals(a.get(i), b.get(i))) return false; return true; }
    static void save(SequenceTransformer m, File f) throws IOException { try (DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(f)))) { List<double[]> s = m.ps.snapshot(); o.writeInt(s.size()); for (double[] a : s) { o.writeInt(a.length); for (double x : a) o.writeDouble(x); } } }
    static void load(SequenceTransformer m, File f) throws IOException { try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) { int n = in.readInt(); List<double[]> s = new ArrayList<>(); for (int i = 0; i < n; i++) { double[] a = new double[in.readInt()]; for (int j = 0; j < a.length; j++) a[j] = in.readDouble(); s.add(a); } m.ps.restore(s); } }

    // ================= débit =================
    static void bench() {
        SequenceTransformer m = newNet(1); Random r = new Random(2); System.out.println("paramètres : " + m.ps.count() + " ; d=" + D + " couches=" + LAYERS + " têtes=" + HEADS);
        System.out.println("T\tinférence ms/passe\tpas d'entraînement ms (batch 1)\tmémoire Mo (tas utilisé après)\tperte finie\tnorme du gradient");
        for (int T : new int[] { 32, 64, 128, 192, 288 }) {
            int[] t = new int[T]; for (int i = 0; i < T; i++) t[i] = r.nextInt(Tok.VOCAB);
            long a = System.nanoTime(); for (int i = 0; i < 10; i++) { Tape.reset(); m.forward(t); } double inf = (System.nanoTime() - a) / 1e6 / 10;
            a = System.nanoTime(); double gn = 0; boolean fin = true; for (int i = 0; i < 5; i++) { m.ps.zeroGrad(); Tape.reset(); Mat l = m.lossFrom(t, T / 2); fin &= Double.isFinite(l.scalar()); Tape.backward(l); gn = m.ps.gradNorm(); m.ps.clipGlobalNorm(1.0); m.ps.adamStep(1e-4); } double tr = (System.nanoTime() - a) / 1e6 / 5;
            System.gc(); long used = (Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory()) >> 20; System.out.printf("%d\t%.1f\t%.1f\t%d\t%s\t%.3f%n", T, inf, tr, used, fin, gn);
        }
    }

    // ================= audit d'identifiabilité et de fuite =================
    static void audit() {
        Random r = new Random(7); int N = 4000; int[][] cnt = new int[3][MacroWorld.POOL + 1]; Map<String, int[]> byLayout = new HashMap<>(); int[] firstTok = new int[3]; double[] famCnt = new double[3];
        int[][] firstShape = new int[3][MacroWorld.POOL]; int[][] pos = new int[3][MacroWorld.NSH];
        for (int i = 0; i < N; i++) { int f = r.nextInt(3); MacroWorld w = MacroWorld.sample(f, r); w.newLayout(r); famCnt[f]++; firstShape[f][w.layout[0]]++; for (int j = 0; j < w.layout.length; j++) for (int g = 0; g < 1; g++) pos[f][j] += w.layout[j]; }
        // information mutuelle famille × premier jeton de la disposition (devrait être ≈ 0)
        double mi = 0; double tot = 0; for (int f = 0; f < 3; f++) tot += famCnt[f]; double[] ps = new double[MacroWorld.POOL]; for (int s = 0; s < MacroWorld.POOL; s++) for (int f = 0; f < 3; f++) ps[s] += firstShape[f][s] / tot;
        for (int f = 0; f < 3; f++) for (int s = 0; s < MacroWorld.POOL; s++) { double p = firstShape[f][s] / tot; if (p > 0) mi += p * Math.log(p / ((famCnt[f] / tot) * ps[s])) / Math.log(2); }
        System.out.printf("information mutuelle famille × premier jeton de disposition : %.4f bit (biais d'échantillonnage attendu ≈ %.4f)%n", mi, (3 - 1.0) * (MacroWorld.POOL - 1) / (2 * N * Math.log(2)));
        // borne du modèle sans contexte : meilleure séquence fixe sur POSITIONS de disposition (la seule information disponible : formes anonymes, ordre aléatoire), distribution d'entraînement
        int M = 3000; int nAct = MacroWorld.NSH; List<int[]> seqs = new ArrayList<>(); gen(new int[0], 4, nAct, seqs); int[] succ = new int[seqs.size()];
        for (int i = 0; i < M; i++) { int f = r.nextInt(3); MacroWorld w = MacroWorld.sample(f, r); w.newLayout(r);
            for (int k = 0; k < seqs.size(); k++) { MacroWorld w2 = w.cloneState(); for (int a : seqs.get(k)) { if (w2.done()) break; w2.step(a < 0 ? -1 : (a - 1 < w2.layout.length ? w2.layout[a - 1] : -99)); } if (w2.done()) succ[k]++; } }
        int best = 0; for (int k = 1; k < succ.length; k++) if (succ[k] > succ[best]) best = k; System.out.printf("borne du modèle sans information d'instance (meilleure séquence fixe sur positions, ≤ 4 macro-actions, F1–F3) : %.3f (séquence %s)%n", succ[best] / (double) M, Arrays.toString(seqs.get(best)));
        // paires contrefactuelles : mêmes formes, même disposition, mécanismes différents : fraction des séquences (≤ 4) réussissant dans les deux
        int P = 1500, both = 0, onlyOne = 0, tot2 = 0, diffOpt = 0, validPairs = 0; List<int[]> sq = new ArrayList<>(); gen(new int[0], 4, nAct, sq);
        for (int i = 0; i < P; i++) { int f1 = r.nextInt(3), f2 = (f1 + 1 + r.nextInt(2)) % 3; MacroWorld a = MacroWorld.sample(f1, r); MacroWorld b = MacroWorld.sampleOn(f2, a.shapes, r); if (b.shapes[0] == a.shapes[0] && f1 == f2) continue;
            int[] lay = null; for (int tries = 0; tries < 20; tries++) { a.newLayout(r); boolean allReq = true; for (int s : b.shapes) if (b.required(s)) { boolean in = false; for (int x : a.layout) if (x == s) in = true; allReq &= in; } if (allReq) { lay = a.layout.clone(); break; } }
            if (lay == null) continue; b.setLayout(lay); a.setLayout(lay); validPairs++; int[] oa = a.optimal(r), ob = b.optimal(r); if (oa != null && ob != null && !Arrays.equals(oa, ob)) diffOpt++;
            int ca = 0, cb = 0, cab = 0; for (int[] s : sq) { MacroWorld wa = a.cloneState(), wb = b.cloneState(); for (int x : s) { if (!wa.done()) wa.step(x < 0 ? -1 : (x - 1 < lay.length ? lay[x - 1] : -99)); if (!wb.done()) wb.step(x < 0 ? -1 : (x - 1 < lay.length ? lay[x - 1] : -99)); } if (wa.done()) ca++; if (wb.done()) cb++; if (wa.done() && wb.done()) cab++; } both += cab; tot2 += Math.min(ca, cb); }
        System.out.printf("paires contrefactuelles valides : %d ; séquences optimales différentes : %.3f ; fraction des séquences réussissant dans les deux (rapportée au moins fréquent des deux) : %.3f%n", validPairs, diffOpt / (double) Math.max(1, validPairs), both / (double) Math.max(1, tot2));
    }
    static void gen(int[] pre, int maxLen, int nAct, List<int[]> out) { if (pre.length > 0) out.add(pre); if (pre.length >= maxLen) return; for (int a = -1; a < nAct; a++) { if (a == 0) { } int[] n = Arrays.copyOf(pre, pre.length + 1); n[pre.length] = a == -1 ? -1 : a + 1; gen(n, maxLen, nAct, out); } }

    // ================= entraînement =================
    static final String[] CONDS = { "B", "C", "D", "DAD" };
    static void train(String cond, long seed, int nSeq, String outFile) throws IOException {
        SequenceTransformer net = newNet(seed * 7919 + 13); Random r = new Random(seed * 104729L + cond.hashCode()); int batch = 8, steps = nSeq / batch; double lr0 = 2e-3; long t0 = System.nanoTime(); double acc = 0; int accN = 0; int[] from = new int[1];
        for (int st = 0; st < steps; st++) {
            double lr = lr0 * Math.min(1.0, (st + 1) / 50.0) * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * st / steps)));
            net.ps.zeroGrad(); double tot = 0;
            for (int b = 0; b < batch; b++) {
                int fam = r.nextInt(3); MacroWorld w = MacroWorld.sample(fam, r); int k = cond.equals("B") ? 0 : r.nextInt(KMAX + 1);
                List<IclData.Ep> ctx; IclData.Learner L = new IclData.Learner(); IclData.Ep q;
                if (cond.equals("C")) ctx = IclData.demos(w, k, r); else if (cond.equals("D") || cond.equals("DAD")) ctx = IclData.history(w, k, r, L); else ctx = new ArrayList<>();
                w.newLayout(r); q = IclData.run(w, cond.equals("DAD") ? L.plan(w, r) : IclData.expertPlan(w, r));
                int[] pre = IclData.sequence(ctx, q.layout, false, from); List<Integer> t = new ArrayList<>(); for (int x : pre) t.add(x); IclData.body(t, q, false); int[] toks = IclData.arr(t);
                Tape.reset(); Mat l = net.lossFrom(toks, from[0]); tot += l.scalar(); Tape.backward(l);
            }
            net.ps.scaleGrad(1.0 / batch); net.ps.clipGlobalNorm(1.0); if (!net.ps.allFinite()) throw new IllegalStateException("non fini"); net.ps.adamStep(lr); acc += tot / batch; accN++;
            if ((st + 1) % 100 == 0) { System.out.printf("%s seed=%d pas %d/%d perte %.4f (%.0f s)%n", cond, seed, st + 1, steps, acc / accN, (System.nanoTime() - t0) / 1e9); acc = 0; accN = 0; }
        }
        save(net, new File(outFile)); System.out.printf("TRAIN_DONE cond=%s seed=%d nseq=%d secs=%.0f env_steps=%d%n", cond, seed, nSeq, (System.nanoTime() - t0) / 1e9, IclData.STEPS);
    }

    // ================= évaluation en boucle fermée, poids figés =================
    static int argmaxAmong(Mat lg, int row, int[] allowed) { int b = allowed[0]; for (int a : allowed) if (lg.get(row, a) > lg.get(row, b)) b = a; return b; }
    /** Le modèle joue dans `env` (disposition déjà posée) à partir du préfixe de jetons ; les événements viennent de l'environnement. */
    static IclData.Ep act(SequenceTransformer net, MacroWorld env, List<Integer> t, boolean maskEvents) {
        IclData.Ep e = new IclData.Ep(); e.layout = env.layout.clone(); env.reset(); int[] shp = new int[env.layout.length]; for (int i = 0; i < shp.length; i++) shp[i] = Tok.shape(env.layout[i]);
        for (int s = 0; s < MacroWorld.H && !env.done(); s++) {
            if (t.size() + 12 >= MAXLEN) break;
            Tape.reset(); Mat lg = net.forward(IclData.arr(t)); int last = t.size() - 1; int a1 = argmaxAmong(lg, last, new int[] { Tok.ACT_R, Tok.ACT_G }); int a;
            if (a1 == Tok.ACT_G) { t.add(Tok.ACT_G); a = -1; }
            else { t.add(Tok.ACT_R); Tape.reset(); Mat lg2 = net.forward(IclData.arr(t)); int sh = argmaxAmong(lg2, t.size() - 1, shp); t.add(sh); a = sh - Tok.SHAPE0; }
            int[] ev = env.step(a); e.acts.add(new int[] { a }); e.evs.add(ev); if (maskEvents) t.add(Tok.EV_NOTHING); else for (int x : ev) t.add(x);
        }
        e.ok = env.done(); t.add(e.ok ? Tok.OK : Tok.FAIL); return e;
    }
    static boolean evalOne(SequenceTransformer net, MacroWorld env, List<IclData.Ep> ctx, boolean maskEvents, int[] actionsOut) {
        int[] from = new int[1]; int[] pre = IclData.sequence(ctx, env.layout, maskEvents, from); List<Integer> t = new ArrayList<>(); for (int x : pre) t.add(x);
        IclData.Ep e = act(net, env, t, maskEvents); if (actionsOut != null && e.acts.size() > 0) actionsOut[0] = e.acts.get(0)[0]; if (actionsOut != null && e.acts.size() == 0) actionsOut[0] = -9; return e.ok;
    }
    static String jl(String cond, String model, long seed, int inst, int fam, int k, boolean ok, String extra) { return String.format("{\"cond\":\"%s\",\"model\":\"%s\",\"seed\":%d,\"inst\":%d,\"fam\":%d,\"k\":%d,\"ok\":%d%s}", cond, model, seed, inst, fam, k, ok ? 1 : 0, extra); }
    static void eval(String wfile, String model, long seed, String outFile, int nTrainFam, int nF4, int nF12) throws IOException {
        SequenceTransformer net = newNet(1); load(net, new File(wfile)); List<double[]> frozen = net.ps.snapshot(); Random rt = new Random(987654); List<MacroWorld> inst = new ArrayList<>(); List<Integer> fams = new ArrayList<>();
        for (int i = 0; i < nTrainFam; i++) { int f = i % 3; inst.add(MacroWorld.sample(f, rt)); fams.add(f); } for (int i = 0; i < nF4; i++) { inst.add(MacroWorld.sample(MacroWorld.F4, rt)); fams.add(MacroWorld.F4); } for (int i = 0; i < nF12; i++) { inst.add(MacroWorld.sample(MacroWorld.F12, rt)); fams.add(MacroWorld.F12); }
        boolean hist = model.equals("D") || model.equals("DAD"); boolean ctxModel = !model.equals("B"); int K = 3;
        try (PrintWriter out = new PrintWriter(new FileWriter(outFile))) {
            for (int i = 0; i < inst.size(); i++) {
                MacroWorld w = inst.get(i); int fam = fams.get(i); Random r = new Random(1000003L * (i + 1)); // un tirage par instance, identique pour tous les modèles
                w.newLayout(r); int[] qlay = w.layout.clone();
                List<String> conds = new ArrayList<>(Arrays.asList("absent")); if (ctxModel) conds.addAll(Arrays.asList("rel", "irrelevant", "randompol", "alt_env_true", "alt_env_alt", "incompat", "perm", "masked", "k1", "k2", "k4"));
                for (String c : conds) {
                    Random rc = new Random(31L * (i + 1) + c.hashCode()); MacroWorld wc = w.cloneState(); int k = c.equals("k1") ? 1 : c.equals("k2") ? 2 : c.equals("k4") ? 4 : K; List<IclData.Ep> ctx = new ArrayList<>(); boolean mask = false; MacroWorld env = w.cloneState(); env.setLayout(qlay);
                    MacroWorld src = w.cloneState(); IclData.Learner L = new IclData.Learner();
                    switch (c) {
                        case "absent": k = 0; break;
                        case "rel": case "k1": case "k2": case "k4": ctx = hist ? IclData.history(src, k, rc, L) : IclData.demos(src, k, rc); break;
                        case "perm": { List<IclData.Ep> x = hist ? IclData.history(src, k, rc, L) : IclData.demos(src, k, rc); Collections.reverse(x); ctx = x; break; }
                        case "masked": { ctx = hist ? IclData.history(src, k, rc, L) : IclData.demos(src, k, rc); mask = true; break; }
                        case "incompat": ctx = IclData.incompatible(hist ? IclData.history(src, k, rc, L) : IclData.demos(src, k, rc)); break;
                        case "randompol": ctx = IclData.randomEps(src, k, rc); break;
                        case "irrelevant": { MacroWorld o = MacroWorld.sample(rc.nextInt(3), rc); ctx = hist ? IclData.history(o, k, rc, new IclData.Learner()) : IclData.demos(o, k, rc); break; }
                        case "alt_env_true": case "alt_env_alt": { int fa = (fam + 1 + rc.nextInt(2)) % 3; MacroWorld alt = MacroWorld.sampleOn(fa, w.shapes, rc); ctx = hist ? IclData.history(alt, k, rc, new IclData.Learner()) : IclData.demos(alt, k, rc);
                            if (c.equals("alt_env_alt")) { env = alt.cloneState(); boolean has = true; for (int s : alt.shapes) if (alt.required(s)) { boolean in = false; for (int x : qlay) if (x == s) in = true; has &= in; } if (!has) { alt.newLayout(rc); } else alt.setLayout(qlay); env = alt; } break; }
                    }
                    int[] a0 = new int[1]; boolean ok = evalOne(net, env, ctx, mask, a0); out.println(jl(c, model, seed, i, fam, k, ok, ",\"first\":" + a0[0]));
                }
                // adaptation à partir des échecs : tentatives successives avec l'historique propre du modèle (contexte initial vide)
                if (ctxModel) for (int mk = 0; mk < 2; mk++) {
                    boolean maskEv = mk == 1; List<IclData.Ep> own = new ArrayList<>(); Random ra = new Random(77L * (i + 1)); int prevFirst = -9; boolean prevFail = false;
                    for (int att = 0; att < 4; att++) { MacroWorld e2 = w.cloneState(); e2.newLayout(ra); int[] from = new int[1]; int[] pre = IclData.sequence(own, e2.layout, maskEv, from); List<Integer> t = new ArrayList<>(); for (int x : pre) t.add(x);
                        IclData.Ep ep = act(net, e2, t, maskEv); int first = ep.acts.isEmpty() ? -9 : ep.acts.get(0)[0]; out.println(jl(maskEv ? "adapt_masked" : "adapt", model, seed, i, fam, att, ep.ok, ",\"repeat\":" + ((prevFail && first == prevFirst) ? 1 : 0) + ",\"prevfail\":" + (prevFail ? 1 : 0)));
                        own.add(ep); prevFirst = first; prevFail = !ep.ok; }
                }
            }
        }
        if (!snapEq(frozen, net.ps.snapshot())) throw new IllegalStateException("poids modifiés pendant l'évaluation");
        System.out.println("EVAL_DONE " + model + " seed=" + seed + " poids inchangés : oui");
    }

    public static void main(String[] a) throws Exception {
        switch (a[0]) {
            case "validate": validate(); System.out.println("TESTS : " + pass + " OK, " + fail + " échec"); System.exit(fail == 0 ? 0 : 1); break;
            case "bench": bench(); break;
            case "audit": audit(); break;
            case "train": train(a[1], Long.parseLong(a[2]), Integer.parseInt(a[3]), a[4]); break;
            case "eval": eval(a[1], a[2], Long.parseLong(a[3]), a[4], a.length > 5 ? Integer.parseInt(a[5]) : 120, a.length > 6 ? Integer.parseInt(a[6]) : 40, a.length > 7 ? Integer.parseInt(a[7]) : 40); break;
            default: System.out.println("commandes : validate | bench | audit | train <B|C|D|DAD> <graine> <n_seq> <sortie> | eval <poids> <modèle> <graine> <sortie.jsonl>");
        }
    }
}
