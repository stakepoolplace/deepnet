package fr.rcrn.focus.experiments;

import fr.rcrn.focus.*;
import fr.rcrn.focus.experiments.HierarchyWorld.Episode;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.File;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.*;

/**
 * Expériences E1–E4 (pré-enregistrées : experiments/focus/PREREGISTRATION.md). Mesurent des CAPACITÉS du mécanisme sur des mondes structurels
 * sans signification ; ne disent rien de l'utilité d'une abstraction apprise (E5/E6, monde CEST).
 *   java ... FocusExperiments e1e2 | e3e4
 */
public final class FocusExperiments {
    static final int D = 32, NCMD = HierarchyWorld.COMMANDS.length;
    static final long[] SEEDS = { 1, 2, 3 };

    // ------------------------------------------------------------------------------------------------ modèles E1/E2
    interface Model {
        ParamStore ps();
        /** poids d'attention [1 x n] */
        Mat attention(Episode e);
        /** proximité brute rho [1 x n] (null si le modèle n'en a pas) */
        Mat rho(Episode e);
    }

    static Mat zeroQ() { return new Mat(1, D); }

    static boolean[] maskOut(Episode e) {
        boolean[] m = new boolean[e.g().size()];
        Arrays.fill(m, true);
        m[e.focal()] = false;
        return m;
    }

    /** M2 : moteur de zoom. */
    static final class ZoomModel implements Model {
        final ParamStore ps = new ParamStore();
        final Param cmd;
        final ZoomEngine engine;
        final FocusAttention att;

        ZoomModel(long seed) {
            Random r = new Random(seed);
            cmd = ps.add(Param.normal("cmd", NCMD, D, 0.5, r));
            engine = new ZoomEngine(ps, "z", D, 32, 3, 4, r);
            att = new FocusAttention(ps, "att", D, 1e-3, r);
        }

        public ParamStore ps() { return ps; }
        public Mat rho(Episode e) {
            ZoomEngine.Setting s = engine.setting(Ops.gatherRows(cmd, new int[] { e.cmd() }));
            return engine.proximity(e.g(), e.g().oneHot(e.focal()), s);
        }
        public Mat attention(Episode e) { return att.forward(zeroQ(), e.g().embeddings(), rho(e), maskOut(e)).weights; }
    }

    /** M1 / M1+ : « ancien moteur » = biais de relations OBSERVABLES vers la focale, poids appris par commande (1 saut ; M1+ : + 2 sauts fournis à la main). */
    static final class RelFeatureModel implements Model {
        final ParamStore ps = new ParamStore();
        final Param cmd;
        final Linear theta;
        final boolean twoHop;
        final int channels;

        RelFeatureModel(long seed, boolean twoHop) {
            Random r = new Random(seed);
            this.twoHop = twoHop;
            channels = twoHop ? 5 : 3;
            cmd = ps.add(Param.normal("cmd", NCMD, D, 0.5, r));
            theta = new Linear(ps, "theta", D, channels, r);
        }

        public ParamStore ps() { return ps; }
        public Mat rho(Episode e) { return null; }
        public Mat attention(Episode e) {
            int n = e.g().size(), f = e.focal();
            Mat R = new Mat(channels, n);
            for (int j : e.parents().get(f)) R.v[0 * n + j] = 1;
            for (int j : e.children().get(f)) R.v[1 * n + j] = 1;
            for (int j : e.lateral().get(f)) R.v[2 * n + j] = 1;
            if (twoHop) {
                for (int p : e.parents().get(f)) { for (int gp : e.parents().get(p)) R.v[3 * n + gp] = 1; for (int s : e.children().get(p)) if (s != f) R.v[4 * n + s] = 1; }
            }
            Mat scores = Ops.matmul(theta.forward(Ops.gatherRows(cmd, new int[] { e.cmd() })), R);
            Mat m = new Mat(1, n);
            for (int j = 0; j < n; j++) m.v[j] = maskOut(e)[j] ? 0 : -1e9;
            return Ops.softmaxRows(Ops.addRow(scores, m));
        }
    }

    static Mat targetLoss(Mat a, Episode e) {
        Mat ind = new Mat(a.c, 1);
        for (int t : e.target()) ind.v[t] = 1;
        return Ops.scale(Ops.logEps(Ops.matmul(a, ind), 1e-9), -1.0);
    }

    static double top1(Model m, Episode e) {
        Tape.reset();
        Mat a = m.attention(e);
        int best = -1;
        for (int j = 0; j < a.c; j++) if (j != e.focal() && (best < 0 || a.v[j] > a.v[best])) best = j;
        return e.target().contains(best) ? 1 : 0;
    }

    static List<Episode> episodes(long seed, boolean test, int perCmd, int nDomains) {
        Random r = new Random(seed);
        List<Episode> out = new ArrayList<>();
        for (int i = 0; i < perCmd; i++) for (int c = 0; c < NCMD; c++) out.add(HierarchyWorld.sample(r, HierarchyWorld.domain(r.nextInt(nDomains), test), D, c));
        return out;
    }

    static void train(Model m, long seed) {
        List<Episode> tr = episodes(seed * 11, false, 240, 4), val = episodes(seed * 11 + 1, false, 30, 4);
        List<ModelTrainer.Sample> samples = new ArrayList<>();
        for (Episode e : tr) samples.add(() -> targetLoss(m.attention(e), e));
        ModelTrainer.train(m.ps(), samples, 20, 16, 3e-3, 5.0, seed, ps -> { double s = 0; for (Episode e : val) s += top1(m, e); return s / val.size(); }, 2, null);
    }

    static double[] rhoMass(Model m, List<Episode> test) {           // masse de rho sur la cible / masse hors focale, par commande
        double[] sum = new double[NCMD];
        int[] cnt = new int[NCMD];
        for (Episode e : test) {
            Tape.reset();
            Mat rho = m.rho(e);
            double tot = 0, tg = 0;
            for (int j = 0; j < rho.c; j++) if (j != e.focal()) { tot += rho.v[j]; if (e.target().contains(j)) tg += rho.v[j]; }
            sum[e.cmd()] += tot > 0 ? tg / tot : 0;
            cnt[e.cmd()]++;
        }
        for (int c = 0; c < NCMD; c++) sum[c] /= Math.max(1, cnt[c]);
        return sum;
    }

    static double[] top1ByCmd(Model m, List<Episode> test) {
        double[] sum = new double[NCMD];
        int[] cnt = new int[NCMD];
        for (Episode e : test) { sum[e.cmd()] += top1(m, e); cnt[e.cmd()]++; }
        for (int c = 0; c < NCMD; c++) sum[c] /= Math.max(1, cnt[c]);
        return sum;
    }

    static double[] chanceByCmd(List<Episode> test) {
        double[] sum = new double[NCMD];
        int[] cnt = new int[NCMD];
        for (Episode e : test) { sum[e.cmd()] += (double) e.target().size() / (e.g().size() - 1); cnt[e.cmd()]++; }
        for (int c = 0; c < NCMD; c++) sum[c] /= Math.max(1, cnt[c]);
        return sum;
    }

    static String row(String label, List<double[]> perSeed, double extra) {
        StringBuilder sb = new StringBuilder("| " + label + " |");
        double[] all = new double[perSeed.size()];
        for (int c = 0; c < NCMD; c++) {
            double s = 0, mn = 9, mx = -9;
            for (int k = 0; k < perSeed.size(); k++) { double v = perSeed.get(k)[c]; s += v; mn = Math.min(mn, v); mx = Math.max(mx, v); all[k] += v / NCMD; }
            sb.append(String.format(Locale.ROOT, " %.2f (%.2f–%.2f) |", s / perSeed.size(), mn, mx));
        }
        double s = 0;
        for (double v : all) s += v;
        sb.append(String.format(Locale.ROOT, " %.2f |\n", s / all.length));
        return sb.toString();
    }

    static void e1e2() throws Exception {
        List<double[]> mass = new ArrayList<>(), z = new ArrayList<>(), m1 = new ArrayList<>(), m1p = new ArrayList<>(), chance = new ArrayList<>();
        long params2 = 0, params1 = 0, params1p = 0;
        ExecutorService ex = Executors.newFixedThreadPool(3);
        List<Future<double[][]>> fs = new ArrayList<>();
        long[] pc = new long[3];
        for (long seed : SEEDS) fs.add(ex.submit(() -> {
            List<Episode> test = episodes(5900 + seed, true, 100, 4);
            ZoomModel mz = new ZoomModel(seed);
            RelFeatureModel a = new RelFeatureModel(seed, false), b = new RelFeatureModel(seed, true);
            train(mz, seed); train(a, seed); train(b, seed);
            synchronized (pc) { pc[0] = mz.ps.count(); pc[1] = a.ps.count(); pc[2] = b.ps.count(); }
            return new double[][] { rhoMass(mz, test), top1ByCmd(mz, test), top1ByCmd(a, test), top1ByCmd(b, test), chanceByCmd(test) };
        }));
        for (Future<double[][]> f : fs) { double[][] r = f.get(); mass.add(r[0]); z.add(r[1]); m1.add(r[2]); m1p.add(r[3]); chance.add(r[4]); }
        ex.shutdown();
        String head = "| modèle | IN | OUT | OUT2 | SIB | REL | moyenne |\n|---|---|---|---|---|---|---|\n";
        StringBuilder md = new StringBuilder("# E1/E2 — navigation hiérarchique et qualité d'attention (domaines de TEST, plus profonds et plus ramifiés que ceux d'entraînement)\n\n3 graines ; 100 épisodes par commande et par graine ; cellule : moyenne (min–max).\n\n");
        md.append("## E1 — masse de la proximité ρ sur l'ensemble cible (hors focale), politique de zoom apprise\n\n").append(head).append(row("zoom (ρ)", mass, 0)).append(row("hasard (|cible|/(n−1))", chance, 0));
        md.append("\n## E2 — précision top-1 (argmax dans l'ensemble cible)\n\n").append(head).append(row("M0 attention sans focale (uniforme, exact)", chance, 0)).append(row("M1 ancien moteur : relations 1 saut", m1, 0)).append(row("M1+ ancien moteur + traits 2 sauts fournis", m1p, 0)).append(row("M2 zoom", z, 0));
        md.append(String.format("\nParamètres : M1 %d, M1+ %d, M2 %d. Mêmes épisodes, même budget (20 epochs, lot 16, Adam 3e-3).\n", pc[1], pc[2], pc[0]));
        Files.writeString(new File("experiments/focus/e1e2_results.md").toPath(), md.toString());
        System.out.println(md);
    }

    // ------------------------------------------------------------------------------------------------ E3 / E4 : prototypes latents
    static double[][] prototypes(long seed, int k) {
        Random r = new Random(seed);
        double[][] p = new double[k][D];
        for (double[] row : p) for (int j = 0; j < D; j++) row[j] = (r.nextDouble() * 2 - 1) * 0.8;
        return p;
    }

    static Mat noisy(double[] p, Random r, double s) {
        Mat m = new Mat(1, D);
        for (int j = 0; j < D; j++) m.v[j] = p[j] + r.nextGaussian() * s;
        return m;
    }

    record ProtoEpisode(FocusGraph g, Mat activation, boolean coherent, int category, int[] members) { }

    /** 4 constituants actifs + 8 distracteurs. Cohérent : une seule catégorie ; mêlé : deux catégories (2 + 2). */
    static ProtoEpisode protoEpisode(Random r, double[][] protos, boolean coherent) {
        FocusGraph g = new FocusGraph(HierarchyWorld.schema(), D);
        int k = protos.length, a = r.nextInt(k), b = (a + 1 + r.nextInt(k - 1)) % k;
        int[] members = new int[4];
        for (int i = 0; i < 4; i++) members[i] = g.addNode(noisy(protos[(coherent || i < 2) ? a : b], r, 0.15), "m" + i);
        for (int i = 0; i < 8; i++) { int c = r.nextInt(k); g.addNode(noisy(protos[c], r, 0.15), "x" + i); }
        Mat act = new Mat(1, g.size());
        for (int i = 0; i < g.size(); i++) act.v[i] = i < 4 ? 0.2 : 0.2 / 8;
        return new ProtoEpisode(g, act, coherent, a, members);
    }

    static double cos(double[] a, double[] b) {
        double s = 0, na = 0, nb = 0;
        for (int i = 0; i < a.length; i++) { s += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
        return s / (Math.sqrt(na * nb) + 1e-12);
    }

    static int nearest(double[] v, double[][] protos) {
        int best = 0;
        for (int i = 1; i < protos.length; i++) if (cos(v, protos[i]) > cos(v, protos[best])) best = i;
        return best;
    }

    static void e3e4() throws Exception {
        double[] retr = new double[3], base = new double[3], gateAcc = new double[3], valid = new double[3], withMem = new double[3], noMem = new double[3];
        double[] weightsDiff = new double[3], cosP = new double[3], memEdges = new double[3];
        for (int si = 0; si < SEEDS.length; si++) {
            long seed = SEEDS[si];
            ParamStore ps = new ParamStore();
            FocalComposer fc = new FocalComposer(ps, "fc", D, 64, new Random(seed));
            double[][] trainProtos = prototypes(seed * 100, 10), testProtos = prototypes(seed * 100 + 50, 10);   // catégories de test INÉDITES
            Random r = new Random(seed * 3);
            List<ModelTrainer.Sample> samples = new ArrayList<>();
            for (int i = 0; i < 1200; i++) {
                final double[][] epProtos = prototypes(r.nextLong(), 10);          // catégories NEUVES à chaque épisode d'entraînement
                ProtoEpisode e = protoEpisode(r, epProtos, i % 2 == 0);
                samples.add(() -> {
                    FocalComposer.Candidate c = fc.propose(e.g(), e.activation(), 4);
                    Mat gate = Ops.scale(Ops.logEps(e.coherent() ? c.gate() : Ops.sub(ones(), c.gate()), 1e-9), -1.0);
                    if (!e.coherent()) return gate;
                    double[] p = epProtos[e.category()];
                    return Ops.add(gate, Ops.scale(Ops.mse(c.embedding(), Mat.row(p)), 5.0));
                });
            }
            ModelTrainer.train(ps, samples, 15, 16, 3e-3, 5.0, seed, p -> -1.0, 100, null);
            // ---- test E3
            Random rt = new Random(seed * 7 + 1);
            int n = 300, okR = 0, okB = 0, okG = 0, okV = 0, nc = 0;
            for (int i = 0; i < n; i++) {
                boolean coh = i % 2 == 0;
                ProtoEpisode e = protoEpisode(rt, testProtos, coh);
                Tape.reset();
                FocalComposer.Candidate c = fc.propose(e.g(), e.activation(), 4);
                if ((c.gate().v[0] > 0.5) == coh) okG++;
                if (coh) {
                    nc++;
                    if (nearest(c.embedding().v, testProtos) == e.category()) okR++;
                    cosP[si] += cos(c.embedding().v, testProtos[e.category()]) / (n / 2);
                    double[] mean = new double[D];
                    for (int m : c.constituents()) for (int j = 0; j < D; j++) mean[j] += e.g().nodeEmbedding(m).v[j] / 4;
                    if (nearest(mean, testProtos) == e.category()) okB++;
                    int before = e.g().size(), eb = e.g().edges().size();
                    FocalComposer.Created cr = fc.commit(e.g(), c, HierarchyWorld.IS_A, "focale");
                    boolean ok = e.g().size() == before + 1 && e.g().edges().size() == eb + 4 && cr.node() == before;
                    for (int m : c.constituents()) ok &= e.g().edges().stream().anyMatch(ed -> ed.src() == m && ed.dst() == cr.node() && ed.type() == HierarchyWorld.IS_A);
                    if (ok) okV++;
                }
            }
            retr[si] = (double) okR / nc; base[si] = (double) okB / nc; gateAcc[si] = (double) okG / n; valid[si] = (double) okV / nc;
            // ---- test E4 : focale créée dans un épisode de démonstration, rappelée dans un autre, poids figés
            List<double[]> snap = ps.snapshot();
            int ok1 = 0, ok0 = 0, trials = 300;
            for (int i = 0; i < trials; i++) {
                ProtoEpisode demo = protoEpisode(rt, testProtos, true);
                Tape.reset();
                FocalComposer.Candidate c = fc.propose(demo.g(), demo.activation(), 4);
                FocalMemory mem = new FocalMemory(8, D);
                mem.add(c.embedding().detach());
                // épisode ultérieur : même catégorie, d'autres nœuds (4 membres + 8 distracteurs d'autres catégories)
                Random rr = new Random(rt.nextLong());
                FocusGraph g = new FocusGraph(HierarchyWorld.schema(), D);
                int cat = demo.category();
                for (int m = 0; m < 4; m++) g.addNode(noisy(testProtos[cat], rr, 0.15), "m");
                for (int m = 0; m < 8; m++) { int o = (cat + 1 + rr.nextInt(9)) % 10; g.addNode(noisy(testProtos[o], rr, 0.15), "x"); }
                List<Integer> mn = mem.attach(g, HierarchyWorld.SIM, 0.6);
                for (FocusGraph.Edge ed : g.edges()) if (ed.src() == mn.get(0)) memEdges[si] += 1.0 / trials;
                ZoomEngine eng = new ZoomEngine(new ParamStore(), "z", D, 8, 3, 3, new Random(1));
                Mat f = eng.lateral(g, g.oneHot(mn.get(0)));
                int best = -1;
                for (int j = 0; j < 12; j++) if (best < 0 || f.v[j] > f.v[best]) best = j;
                if (best < 4 && f.v[best] > 0) ok1++;
                if (rr.nextInt(12) < 4) ok0++;                          // sans mémoire : aucun indice, choix au hasard
            }
            List<double[]> after = ps.snapshot();
            double diff = 0;
            for (int i = 0; i < snap.size(); i++) for (int j = 0; j < snap.get(i).length; j++) diff += Math.abs(snap.get(i)[j] - after.get(i)[j]);
            withMem[si] = (double) ok1 / trials; noMem[si] = (double) ok0 / trials; weightsDiff[si] = diff;
        }
        StringBuilder md = new StringBuilder("# E3/E4 — création et rappel de focales (mondes à prototypes latents ; catégories de test INÉDITES)\n\n3 graines ; cellule : moyenne (min–max).\n\n");
        md.append("| mesure | valeur |\n|---|---|\n");
        md.append("| E3a retrouve le bon prototype parmi 10 (focale créée) | ").append(cellOf(retr)).append(" |\n");
        md.append("| E3a baseline : moyenne des constituants | ").append(cellOf(base)).append(" |\n");
        md.append("| E3b porte ouverte ↔ jeu cohérent | ").append(cellOf(gateAcc)).append(" |\n");
        md.append("| E3c validité structurelle (nœud + 4 arêtes) | ").append(cellOf(valid)).append(" |\n");
        md.append("| diagnostic : cos(embedding de la focale créée, vrai prototype) | ").append(cellOf(cosP)).append(" |\n");
        md.append("| diagnostic : arêtes de similarité créées par la focale rappelée (moyenne) | ").append(cellOf(memEdges)).append(" |\n");
        md.append("| E4 top-1 AVEC focale mémorisée (poids figés) | ").append(cellOf(withMem)).append(" |\n");
        md.append("| E4 top-1 SANS mémoire (hasard) | ").append(cellOf(noMem)).append(" |\n");
        md.append("| E4 somme des variations de poids avant/après | ").append(String.format(Locale.ROOT, "%.1e", Arrays.stream(weightsDiff).max().getAsDouble())).append(" |\n");
        Files.writeString(new File("experiments/focus/e3e4_results.md").toPath(), md.toString());
        System.out.println(md);
    }

    static Mat ones() { Mat m = new Mat(1, 1); m.v[0] = 1.0; return m; }

    static String cellOf(double[] xs) {
        double s = 0, mn = 9, mx = -9;
        for (double x : xs) { s += x; mn = Math.min(mn, x); mx = Math.max(mx, x); }
        return String.format(Locale.ROOT, "%.2f (%.2f–%.2f)", s / xs.length, mn, mx);
    }

    public static void main(String[] args) throws Exception {
        if (args[0].equals("e1e2")) e1e2(); else e3e4();
    }
}
