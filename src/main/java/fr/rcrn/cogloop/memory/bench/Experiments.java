package fr.rcrn.cogloop.memory.bench;

import fr.rcrn.cogloop.memory.*;

import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;

/** Calibration (validation), selection du type de scorer (validation), test final (10 graines) et analyse des criteres pre-enregistres. */
final class Experiments {
    static final int POP = 12, MU = 4, GENS = 25;
    static final double SIGMA0 = 0.4, DECAY = 0.95;
    static final String[] SIGNALS = Signals.NAMES;

    // ------------------------------------------------------------------ utilitaires
    static Map<String, ProbeSet> valProbes(Data d) {
        Map<String, ProbeSet> m = new LinkedHashMap<>();
        m.put("ID", d.valB.filter("ID")); m.put("TR", d.valB.filter("TR"));
        return m;
    }
    static Map<String, ProbeSet> testProbes(Data d) {
        Map<String, ProbeSet> m = new LinkedHashMap<>();
        m.put("ID", d.testId); m.put("SIZE", d.testSize); m.put("FORM", d.testForm); m.put("TRANSFER", d.testSize.union(d.testForm));
        return m;
    }

    static boolean[] allMask() { boolean[] m = new boolean[Signals.COUNT]; Arrays.fill(m, true); return m; }

    static SaliencyScorer initScorer(String type, boolean[] mask, long seed) {
        if (type.equals("LINEAR")) return SaliencyScorer.Linear.equalWeights(mask);
        int h = Integer.parseInt(type.substring(3));
        return SaliencyScorer.Mlp.random(h, new Random(seed * 31 + 7), 0.5, mask);
    }

    /** Entraine la saillance par ES : fitness = taux de choix optimal moyen sur sondes de meta-validation (valA), sur 2 meta-flux du pool B. */
    static SaliencyScorer trainScorer(Setup su, Data d, long seed, String type, boolean[] mask, double[] fitnessOut) {
        Stream[] meta = { Stream.draw(d.poolB, su, seed * 100 + 1), Stream.draw(d.poolB, su, seed * 100 + 2) };
        Map<String, ProbeSet> probes = Map.of("ALL", d.valA);
        SaliencyScorer sc = initScorer(type, mask, seed);
        Es.Result r = Es.train(sc.params(), POP, MU, GENS, SIGMA0, DECAY, th -> {
            SaliencyScorer c = sc.copy(); c.setParams(th);
            double f = 0;
            for (int i = 0; i < meta.length; i++) {
                Pipeline.Result pr = Pipeline.run(Arm.scored("ES", c, true), su, meta[i], probes, seed * 10 + i);
                f += pr.acc("ALL") - 1e-3 * pr.mse.get("ALL");
            }
            return f / meta.length;
        }, seed * 977 + 3);
        SaliencyScorer out = sc.copy(); out.setParams(r.mean());
        if (fitnessOut != null) { fitnessOut[0] = r.initFitness(); fitnessOut[1] = r.finalFitness(); }
        return out;
    }

    static <T> List<T> parallel(List<Callable<T>> tasks) throws Exception {
        ExecutorService ex = Executors.newFixedThreadPool(MemMain.THREADS);
        try { List<T> out = new ArrayList<>(); for (Future<T> f : ex.invokeAll(tasks)) out.add(f.get()); return out; } finally { ex.shutdown(); }
    }

    // ------------------------------------------------------------------ calibration
    void calibrate(String[] args) throws Exception {
        boolean setB = Boolean.getBoolean("setB");
        Data d = MemMain.load(setB);
        int[] Ks = { 24, 48, 96 }, Ns = { 600, 1200 }; double[] nus = { 0.15, 0.30 };
        int seeds = 5;
        Map<String, ProbeSet> probes = valProbes(d);
        double chanceTR = probes.get("TR").chance(), chanceID = probes.get("ID").chance();
        List<Callable<double[]>> tasks = new ArrayList<>();
        List<String> keys = new ArrayList<>();
        for (int K : Ks) for (int N : Ns) for (double nu : nus) for (int s = 1; s <= seeds; s++) {
            final int fk = K, fn = N; final double fnu = nu; final long fs = s;
            keys.add(K + "," + N + "," + nu + "," + s);
            tasks.add(() -> {
                Setup su = new Setup(); su.k = fk; su.n = fn; su.noise = fnu; su.setB = setB;
                Stream st = Stream.draw(d.poolA, su, fs);
                ProbeSet all = d.valB;
                double[] r = new double[6];
                Pipeline.Result u = Pipeline.run(Arm.uniform(), su, st, probes, fs);
                Pipeline.Result f = Pipeline.run(Arm.fullClean(), su, st, probes, fs);
                Pipeline.Result o = Pipeline.run(Arm.oracle("ORACLE_VAL", Oracle.select(st, fk, all)), su, st, probes, fs);
                r[0] = u.acc("TR"); r[1] = f.acc("TR"); r[2] = o.acc("TR"); r[3] = u.acc("ID"); r[4] = f.acc("ID"); r[5] = o.acc("ID");
                return r;
            });
        }
        List<double[]> res = parallel(tasks);
        StringBuilder csv = new StringBuilder("K,N,noise,seed,uniform_TR,fullclean_TR,oracle_TR,uniform_ID,fullclean_ID,oracle_ID\n");
        for (int i = 0; i < res.size(); i++) { csv.append(keys.get(i)); for (double v : res.get(i)) csv.append(',').append(String.format(Locale.ROOT, "%.4f", v)); csv.append('\n'); }
        Files.writeString(Path.of(MemMain.out, "calibration_runs.csv"), csv);
        StringBuilder md = new StringBuilder("# Calibration (VALIDATION, " + seeds + " graines, jeu de traits " + (setB ? "B" : "A") + ")\n\n");
        md.append(String.format(Locale.ROOT, "Sondes valB : ID %d etats (chance %.3f), TR %d etats (chance %.3f). Pool A : %d decisions.\n\n", probes.get("ID").size(), chanceID, probes.get("TR").size(), chanceTR, d.poolA.total()));
        md.append("| K | N | bruit | UNIFORM TR | FULL_CLEAN TR | ORACLE_VAL TR | ecart | position UNIFORM | marge ORACLE-UNIFORM | eligible | UNIFORM ID | ORACLE ID |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n");
        double bestMargin = -1; int bK = 0, bN = 0; double bNu = 0; String bestLabel = null;
        double fallbackMargin = -9; int fK = 0, fN = 0; double fNu = 0;
        int idx = 0;
        for (int K : Ks) for (int N : Ns) for (double nu : nus) {
            double[] u = new double[seeds], f = new double[seeds], o = new double[seeds], ui = new double[seeds], oi = new double[seeds];
            for (int s = 0; s < seeds; s++, idx++) { double[] r = res.get(idx); u[s] = r[0]; f[s] = r[1]; o[s] = r[2]; ui[s] = r[3]; oi[s] = r[5]; }
            double U = Stats.mean(u), F = Stats.mean(f), O = Stats.mean(o), gap = F - chanceTR, pos = gap > 0 ? (U - chanceTR) / gap : Double.NaN, margin = O - U;
            boolean elig = gap > 0 && pos >= 0.25 && pos <= 0.75 && margin >= 0.05;
            md.append(String.format(Locale.ROOT, "| %d | %d | %.2f | %.3f | %.3f | %.3f | %.3f | %.2f | %.3f | %s | %.3f | %.3f |\n", K, N, nu, U, F, O, gap, pos, margin, elig ? "oui" : "non", Stats.mean(ui), Stats.mean(oi)));
            if (elig && (margin > bestMargin + 1e-12 || (Math.abs(margin - bestMargin) <= 1e-12 && K < bK))) { bestMargin = margin; bK = K; bN = N; bNu = nu; }
            if (margin > fallbackMargin) { fallbackMargin = margin; fK = K; fN = N; fNu = nu; }
        }
        boolean calibrated = bestMargin >= 0;
        if (!calibrated) { bK = fK; bN = fN; bNu = fNu; }
        md.append(String.format(Locale.ROOT, "%n**Cellule choisie : K=%d N=%d bruit=%.2f (%s).**%n", bK, bN, bNu, calibrated ? "eligible selon la regle" : "AUCUNE cellule eligible : cellule de plus grande marge, conclusion NON CALIBREE"));
        Files.writeString(Path.of(MemMain.out, "calibration.md"), md);
        Properties p = new Properties();
        p.setProperty("k", "" + bK); p.setProperty("n", "" + bN); p.setProperty("noise", "" + bNu); p.setProperty("setB", "" + setB); p.setProperty("calibrated", "" + calibrated);
        try (Writer w = Files.newBufferedWriter(Path.of(MemMain.out, "chosen.properties"))) { p.store(w, "calibration (validation uniquement)"); }
        System.out.println(md);
    }

    static Setup chosen() throws IOException {
        Properties p = new Properties();
        try (Reader r = Files.newBufferedReader(Path.of(MemMain.out, "chosen.properties"))) { p.load(r); }
        Setup su = new Setup();
        su.k = Integer.parseInt(p.getProperty("k")); su.n = Integer.parseInt(p.getProperty("n")); su.noise = Double.parseDouble(p.getProperty("noise")); su.setB = Boolean.parseBoolean(p.getProperty("setB"));
        return su;
    }

    // ------------------------------------------------------------------ selection du type de scorer (validation)
    void select(String[] args) throws Exception {
        Setup su = chosen();
        Data d = MemMain.load(su.setB);
        String[] types = { "LINEAR", "MLP4" };
        int seeds = 3;
        Map<String, ProbeSet> probes = valProbes(d);
        List<Callable<double[]>> tasks = new ArrayList<>();
        for (String t : types) for (int s = 1; s <= seeds; s++) {
            final String ft = t; final long fs = 100 + s;
            tasks.add(() -> {
                double[] fit = new double[2];
                SaliencyScorer sc = trainScorer(su, d, fs, ft, allMask(), fit);
                Stream st = Stream.draw(d.poolA, su, fs);
                Pipeline.Result r = Pipeline.run(Arm.scored("L", sc, true), su, st, probes, fs);
                Pipeline.Result u = Pipeline.run(Arm.uniform(), su, st, probes, fs);
                return new double[] { fit[0], fit[1], r.acc("TR"), r.acc("ID"), u.acc("TR"), u.acc("ID") };
            });
        }
        List<double[]> res = parallel(tasks);
        StringBuilder md = new StringBuilder("# Selection du type de scorer (VALIDATION, graines 101-103, jeu valB hors fitness ES)\n\n| type | fitness init (valA) | fitness final (valA) | ACC TR valB | ACC ID valB | UNIFORM TR | UNIFORM ID |\n|---|---|---|---|---|---|---|\n");
        double best = -1; String bt = types[0];
        for (int t = 0; t < types.length; t++) {
            double[] m = new double[6];
            for (int s = 0; s < seeds; s++) for (int j = 0; j < 6; j++) m[j] += res.get(t * seeds + s)[j] / seeds;
            md.append(String.format(Locale.ROOT, "| %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |\n", types[t], m[0], m[1], m[2], m[3], m[4], m[5]));
            double score = (m[2] + m[3]) / 2;
            if (score > best + 1e-12) { best = score; bt = types[t]; }
        }
        md.append("\n**Type retenu : " + bt + "** (moyenne ACC TR+ID sur valB ; egalite -> LINEAR).\n");
        Files.writeString(Path.of(MemMain.out, "scorer_selection.md"), md);
        Properties p = new Properties();
        try (Reader r = Files.newBufferedReader(Path.of(MemMain.out, "chosen.properties"))) { p.load(r); }
        p.setProperty("scorer", bt);
        try (Writer w = Files.newBufferedWriter(Path.of(MemMain.out, "chosen.properties"))) { p.store(w, "calibration + selection (validation uniquement)"); }
        System.out.println(md);
    }

    // ------------------------------------------------------------------ test
    static final String[] COLS = { "ID", "SIZE", "FORM", "TRANSFER" };

    void test(String[] args) throws Exception {
        Setup su = chosen();
        Properties pr = new Properties();
        try (Reader r = Files.newBufferedReader(Path.of(MemMain.out, "chosen.properties"))) { pr.load(r); }
        String type = pr.getProperty("scorer", "LINEAR");
        int seeds = Integer.getInteger("seeds", 10);
        Data d = MemMain.load(su.setB);
        Map<String, ProbeSet> probes = testProbes(d);
        ProbeSet testAll = d.testId.union(d.testSize).union(d.testForm);
        List<Callable<List<String>>> tasks = new ArrayList<>();
        for (int s = 1; s <= seeds; s++) {
            final long fs = s;
            tasks.add(() -> {
                Stream st = Stream.draw(d.poolA, su, fs);
                List<String> rows = new ArrayList<>();
                List<Arm> arms = new ArrayList<>();
                arms.add(Arm.uniform()); arms.add(Arm.fifo());
                arms.add(Arm.single("NOVELTY", Signals.NOVELTY)); arms.add(Arm.single("SURPRISE", Signals.SURPRISE)); arms.add(Arm.single("ERROR_ONLY", Signals.COST));
                arms.add(Arm.scored("FIXED_EQUAL", SaliencyScorer.Linear.equalWeights(allMask()), true));
                SaliencyScorer learned = trainScorer(su, d, fs, type, allMask(), null);
                rows.add(paramRow(fs, "LEARNED_PARAMS", learned));
                arms.add(Arm.scored("SALIENCE_LEARNED", learned, true));
                arms.add(Arm.scored("REPLAY_OFF", learned, false));
                for (int j = 0; j < Signals.COUNT; j++) {
                    boolean[] mk = allMask(); mk[j] = false;
                    SaliencyScorer ab = trainScorer(su, d, fs, type, mk, null);
                    arms.add(Arm.scored("ABL_" + SIGNALS[j], ab, true));
                }
                arms.add(Arm.oracle("ORACLE_VAL", Oracle.select(st, su.k, d.valB)));
                arms.add(Arm.oracle("ORACLE_TEST", Oracle.select(st, su.k, testAll)));
                arms.add(Arm.fullClean());
                for (Arm a : arms) {
                    Pipeline.Result r = Pipeline.run(a, su, st, probes, fs);
                    rows.add(row(fs, a.name, r));
                }
                synchronized (Experiments.class) {
                    try { Files.write(Path.of(MemMain.out, "test_runs.csv"), rows, StandardOpenOption.CREATE, StandardOpenOption.APPEND); } catch (IOException e) { throw new UncheckedIOException(e); }
                }
                System.err.println("seed " + fs + " done");
                return rows;
            });
        }
        Path csv = Path.of(MemMain.out, "test_runs.csv");
        Files.writeString(csv, "arm,seed,acc_ID,acc_SIZE,acc_FORM,acc_TRANSFER,mse_TRANSFER,noiseShare,genuineErrShare,cleanGoodShare,obsErrShare,errPrecision,RN,retained,streamNoise,streamGenuineErr\n");
        parallel(tasks);
        analyze();
    }

    static String paramRow(long seed, String name, SaliencyScorer sc) { return "#" + name + "," + seed + "," + Arrays.toString(sc.params()).replace(",", ";"); }

    static String row(long seed, String arm, Pipeline.Result r) {
        return String.format(Locale.ROOT, "%s,%d,%.4f,%.4f,%.4f,%.4f,%.5f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%.4f,%.4f", arm, seed, r.acc("ID"), r.acc("SIZE"), r.acc("FORM"), r.acc("TRANSFER"), r.mse.get("TRANSFER"),
                r.noiseShare, r.genuineErrShare, r.cleanGoodShare, r.obsErrShare, r.errPrecision, r.rn(), r.retained, r.streamNoiseRate, r.streamGenuineErrRate);
    }

    // ------------------------------------------------------------------ analyse
    static Map<String, Map<String, double[]>> load(Path csv) throws IOException {
        List<String> lines = Files.readAllLines(csv);
        String[] h = lines.get(0).split(",");
        Map<String, Map<String, List<double[]>>> raw = new LinkedHashMap<>();
        for (int i = 1; i < lines.size(); i++) {
            if (lines.get(i).startsWith("#")) continue;
            String[] f = lines.get(i).split(",");
            double[] v = new double[f.length - 1];
            for (int j = 1; j < f.length; j++) v[j - 1] = Double.parseDouble(f[j]);
            raw.computeIfAbsent(f[0], k -> new LinkedHashMap<>()).computeIfAbsent("rows", k -> new ArrayList<>()).add(v);
        }
        Map<String, Map<String, double[]>> out = new LinkedHashMap<>();
        for (var e : raw.entrySet()) {
            List<double[]> rows = e.getValue().get("rows");
            rows.sort(Comparator.comparingDouble(r -> r[0]));
            Map<String, double[]> cols = new LinkedHashMap<>();
            for (int j = 1; j < h.length; j++) { double[] c = new double[rows.size()]; for (int i = 0; i < c.length; i++) c[i] = rows.get(i)[j - 1]; cols.put(h[j], c); }
            out.put(e.getKey(), cols);
        }
        return out;
    }

    static String cmp(Map<String, Map<String, double[]>> m, String a, String b, String col) {
        double[] d = Stats.diff(m.get(a).get(col), m.get(b).get(col));
        int wins = 0; for (double x : d) if (x > 0) wins++;
        return String.format(Locale.ROOT, "%+.4f (ecart-type %.3f ; %d/%d graines > 0 ; p=%.4f)", Stats.mean(d), Stats.sd(d), wins, d.length, Stats.signFlipP(d));
    }
    static double meanDiff(Map<String, Map<String, double[]>> m, String a, String b, String col) { return Stats.mean(Stats.diff(m.get(a).get(col), m.get(b).get(col))); }
    static double p(Map<String, Map<String, double[]>> m, String a, String b, String col) { return Stats.signFlipP(Stats.diff(m.get(a).get(col), m.get(b).get(col))); }

    static void analyze() throws IOException {
        Map<String, Map<String, double[]>> m = load(Path.of(MemMain.out, "test_runs.csv"));
        StringBuilder md = new StringBuilder("# Resultats du test (graines : " + m.get("UNIFORM").get("seed").length + ")\n\n");
        md.append("| bras | ACC TRANSFERT | ecart-type | ACC ID | ACC TAILLE | ACC FORME | MSE TRANSFERT | bruit retenu | erreurs vraies retenues | bonnes propres retenues | erreurs observees retenues | precision des erreurs | RN |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
        for (var e : m.entrySet()) {
            Map<String, double[]> c = e.getValue();
            md.append(String.format(Locale.ROOT, "| %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.4f | %.3f | %.3f | %.3f | %.3f | %.3f | %.2f |\n", e.getKey(), Stats.mean(c.get("acc_TRANSFER")), Stats.sd(c.get("acc_TRANSFER")),
                    Stats.mean(c.get("acc_ID")), Stats.mean(c.get("acc_SIZE")), Stats.mean(c.get("acc_FORM")), Stats.mean(c.get("mse_TRANSFER")), Stats.mean(c.get("noiseShare")),
                    Stats.mean(c.get("genuineErrShare")), Stats.mean(c.get("cleanGoodShare")), Stats.mean(c.get("obsErrShare")), Stats.mean(c.get("errPrecision")), Stats.mean(c.get("RN"))));
        }
        String L = "SALIENCE_LEARNED", T = "acc_TRANSFER";
        md.append("\n## Criteres pre-enregistres (ACC TRANSFERT, differences appariees par graine ; p exact unilateral)\n\n");
        boolean c1 = meanDiff(m, L, "UNIFORM", T) >= 0.03 && p(m, L, "UNIFORM", T) <= 0.05;
        md.append("- C1 LEARNED - UNIFORM (seuil +0,03, p<=0,05) : " + cmp(m, L, "UNIFORM", T) + " -> " + (c1 ? "TIENT" : "NE TIENT PAS") + "\n");
        boolean c2 = true;
        for (String b : new String[] { "FIFO", "NOVELTY", "SURPRISE" }) {
            boolean ok = meanDiff(m, L, b, T) >= 0.02 && p(m, L, b, T) <= 0.05; c2 &= ok;
            md.append("- C2 LEARNED - " + b + " (seuil +0,02, p<=0,05) : " + cmp(m, L, b, T) + " -> " + (ok ? "tient" : "ne tient pas") + "\n");
        }
        md.append("  C2 global : " + (c2 ? "TIENT" : "NE TIENT PAS") + "\n");
        double rnL = Stats.mean(m.get(L).get("RN"));
        double[] dRn = Stats.diff(m.get("SURPRISE").get("RN"), m.get(L).get("RN"));
        boolean c3 = rnL <= 1.25 && Stats.signFlipP(dRn) <= 0.05;
        md.append(String.format(Locale.ROOT, "- C3 RN(LEARNED)=%.2f (<=1,25) ; RN(SURPRISE)-RN(LEARNED) = %+.3f (p=%.4f) ; RN(ERROR_ONLY)=%.2f ; RN(UNIFORM)=%.2f -> %s%n", rnL, Stats.mean(dRn), Stats.signFlipP(dRn), Stats.mean(m.get("ERROR_ONLY").get("RN")), Stats.mean(m.get("UNIFORM").get("RN")), c3 ? "TIENT" : "NE TIENT PAS"));
        boolean c4 = false;
        for (String s : SIGNALS) {
            String a = "ABL_" + s; double drop = -meanDiff(m, a, L, T); double pv = Stats.signFlipP(Stats.diff(m.get(L).get(T), m.get(a).get(T)));
            boolean ok = drop >= 0.015 && pv <= 0.05; c4 |= ok;
            md.append(String.format(Locale.ROOT, "- C4 retrait de %s : ACC %+.4f (LEARNED - ablation : %s)%n", s, drop, cmp(m, L, a, T)));
        }
        md.append("  C4 (au moins un signal dont le retrait coute >= 0,015, p<=0,05) : " + (c4 ? "TIENT" : "NE TIENT PAS (signaux redondants)") + "\n");
        boolean c5 = meanDiff(m, L, "REPLAY_OFF", T) >= 0.03 && p(m, L, "REPLAY_OFF", T) <= 0.05;
        md.append("- C5 LEARNED - REPLAY_OFF (seuil +0,03) : " + cmp(m, L, "REPLAY_OFF", T) + " -> " + (c5 ? "TIENT" : "NE TIENT PAS") + "\n");
        boolean c6 = meanDiff(m, L, "FIXED_EQUAL", T) >= 0.02 && p(m, L, "FIXED_EQUAL", T) <= 0.05;
        md.append("- C6 LEARNED - FIXED_EQUAL (seuil +0,02) : " + cmp(m, L, "FIXED_EQUAL", T) + " -> " + (c6 ? "TIENT" : "NE TIENT PAS") + "\n");
        double u = Stats.mean(m.get("UNIFORM").get(T)), o = Stats.mean(m.get("ORACLE_TEST").get(T)), l = Stats.mean(m.get(L).get(T)), ov = Stats.mean(m.get("ORACLE_VAL").get(T));
        md.append(String.format(Locale.ROOT, "- C7 fraction de l'ecart UNIFORM->ORACLE_TEST comblee : %.2f (UNIFORM %.3f, LEARNED %.3f, ORACLE_VAL %.3f, ORACLE_TEST %.3f, FULL_CLEAN %.3f)%n", (l - u) / (o - u), u, l, ov, o, Stats.mean(m.get("FULL_CLEAN").get(T))));
        md.append("\nAutres comparaisons (ACC TRANSFERT) : ");
        for (String b : new String[] { "ERROR_ONLY", "FIXED_EQUAL" }) md.append("\n- LEARNED - " + b + " : " + cmp(m, L, b, T));
        md.append("\n- ID : LEARNED - UNIFORM : " + cmp(m, L, "UNIFORM", "acc_ID"));
        String verdict = c1 && c2 && c3 ? "SAILLANCE APPRISE UTILE (C1, C2, C3 tiennent)" : c1 ? "PARTIEL (C1 seul)" : "NON DEMONTRE";
        md.append("\n\n**Verdict pre-enregistre : " + verdict + "**\n");
        Files.writeString(Path.of(MemMain.out, "test_summary.md"), md);
        System.out.println(md);
    }

    static void analyzeOnly() throws IOException { analyze(); }
}
