package fr.rcrn.diagnostics;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import fr.rcrn.neural.*;
import fr.rcrn.world.cest.*;
import fr.rcrn.world.cest.GoalGenerator.Cond;
import fr.rcrn.world.cest.GoalGenerator.GoalEpisode;

import java.io.File;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.*;

/**
 * Exécuteur d'ÉVALUATION (aucun entraînement) de la poursuite conditionnée par l'objectif : jeux {@link GoalGenerator} (graines >= 9 400 000),
 * métriques {@link StopMetrics}. Évalue des modèles SAUVEGARDÉS désignés par leur nom de variante (donc B, C, D... dès que leurs fichiers existent),
 * met en cache les résultats par (variante, graine) dans experiments/runs/goal/, ignore les modèles absents, génère un rapport Markdown.
 *
 * Usage :  eval|report|run  [variants=Z0RW,Z0RW-D,Z0] [seeds=1,2,3] [perCell=100] [conds=STD,NEWID,TOPO,NEWID_TOPO] [causal=G-1,G-3,G-8]
 *                           [threads=3] [force=true] [out=experiments/focus/GOAL_BENCHMARK_RESULTS.md]
 * Nom de variante : « Z0RW » -> transfer_Z0RW_physical_seed&lt;graine&gt;.json ; « Z0RW@main » -> transfer_Z0RW_main_... ; « A_INITIAL » -> strict_A_INITIAL_... ;
 * « A+FI » -> transfer_A_FI_physical_... (voir {@link RecursiveBenchmark#modelFile}). Le répertoire des modèles est aussi cherché sous experiments/models/models/ (lien).
 */
public final class GoalBenchmark {
    private GoalBenchmark() { }

    static final int VERSION = 1;
    static final String SEP = "#";
    static final List<String> DEFAULT_VARIANTS = List.of("Z0RW", "Z0RW-D", "Z0");
    static final List<String> DEFAULT_CAUSAL = List.of("G-1", "G-3", "G-8");
    static final List<String> MAIN_METRICS = List.of("e2e", "stopExact", "next", "stop", "premature", "overrun", "A", "B", "branch", "op", "pathExact");

    // ------------------------------------------------------------------------------------------------------ fichiers
    public static File modelFile(String variant, long seed) {
        String base = variant;
        String regime = "physical";
        int at = variant.indexOf('@');
        if (at > 0) { base = variant.substring(0, at); regime = variant.substring(at + 1); }
        File f;
        if (at > 0) f = new File("experiments/models/transfer_" + base.replace("+", "_") + "_" + regime + "_seed" + seed + ".json");
        else f = RecursiveBenchmark.modelFile(base, seed);
        String dir = System.getProperty("goal.modelDir");                                         // surcharge (tests)
        if (dir != null) return new File(dir, f.getName());
        if (f.exists()) return f;
        File alt = new File(f.getParentFile(), "models/" + f.getName());                       // lien experiments/models/models -> dépôt principal (lecture seule)
        return alt.exists() ? alt : f;
    }

    static File cacheFile(String variant, long seed) { return new File(System.getProperty("goal.cacheDir", "experiments/runs/goal"), variant.replace('@', '_') + "_seed" + seed + ".json"); }

    // ------------------------------------------------------------------------------------------------------ évaluation
    public record Config(int perCell, List<Cond> conds, List<String> causalFamilies) {
        Map<String, Object> meta() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("version", VERSION); m.put("perCell", perCell); m.put("baseSeed", GoalGenerator.BASE_SEED);
            List<String> cs = new ArrayList<>(); for (Cond c : conds) cs.add(c.name());
            m.put("conds", cs); m.put("causal", causalFamilies);
            return m;
        }
    }

    /** Résultats plats « cellule#métrique » (+ « .n » = effectif) d'un modèle sur tous les jeux. */
    public static Map<String, Double> evaluate(CestModel m, Map<String, List<GoalEpisode>> tests, Config cfg) {
        Map<String, Double> out = new LinkedHashMap<>();
        for (Map.Entry<String, List<GoalEpisode>> e : tests.entrySet()) {
            if (e.getValue().isEmpty()) continue;
            String[] p = e.getKey().split("\\|");                                                   // cond|dom|fam|Ln
            boolean causal = cfg.causalFamilies().contains(p[2]);
            StopMetrics.run(m, e.getValue(), causal).into(out, e.getKey() + SEP);
        }
        // Agg.into écrit « prefix.clé » : on normalise en « cellule#clé »
        Map<String, Double> norm = new LinkedHashMap<>();
        for (Map.Entry<String, Double> e : out.entrySet()) norm.put(e.getKey().replace(SEP + ".", SEP), e.getValue());
        return norm;
    }

    static Config parse(Map<String, String> a) {
        int per = Integer.parseInt(a.getOrDefault("perCell", String.valueOf(GoalGenerator.PER_CELL)));
        List<Cond> conds = new ArrayList<>();
        for (String s : a.getOrDefault("conds", "STD,NEWID,TOPO,NEWID_TOPO").split(",")) conds.add(Cond.valueOf(s.trim()));
        List<String> causal = List.of(a.getOrDefault("causal", String.join(",", DEFAULT_CAUSAL)).split(","));
        if (a.getOrDefault("causal", "x").equals("none")) causal = List.of();
        return new Config(per, conds, causal);
    }

    public static Map<String, String> args(String[] args) {
        Map<String, String> m = new LinkedHashMap<>();
        for (int i = 1; i < args.length; i++) { int k = args[i].indexOf('='); if (k > 0) m.put(args[i].substring(0, k), args[i].substring(k + 1)); }
        return m;
    }

    public static void main(String[] argv) throws Exception {
        String cmd = argv.length == 0 ? "run" : argv[0];
        Map<String, String> a = args(argv);
        Config cfg = parse(a);
        List<String> variants = List.of(a.getOrDefault("variants", String.join(",", DEFAULT_VARIANTS)).split(","));
        List<Long> seeds = new ArrayList<>();
        for (String s : a.getOrDefault("seeds", "1,2,3").split(",")) seeds.add(Long.parseLong(s.trim()));
        if (cmd.equals("eval") || cmd.equals("run")) eval(variants, seeds, cfg, Integer.parseInt(a.getOrDefault("threads", "3")), a.containsKey("force"));
        if (cmd.equals("report") || cmd.equals("run")) {
            String md = report(variants, seeds, cfg);
            File f = new File(a.getOrDefault("out", "experiments/focus/GOAL_BENCHMARK_RESULTS.md"));
            f.getParentFile().mkdirs();
            Files.writeString(f.toPath(), md);
            System.out.println("rapport : " + f);
        }
    }

    public static void eval(List<String> variants, List<Long> seeds, Config cfg, int threads, boolean force) throws Exception {
        ObjectMapper om = new ObjectMapper();
        Map<String, List<GoalEpisode>> tests = null;
        ExecutorService ex = Executors.newFixedThreadPool(threads);
        List<Future<?>> fs = new ArrayList<>();
        for (String v : variants) for (long seed : seeds) {
            File mf = modelFile(v, seed);
            if (!mf.exists()) { System.out.println("modèle absent, ignoré : " + v + " graine " + seed + " (" + mf + ")"); continue; }
            File cf = cacheFile(v, seed);
            if (!force && cf.exists() && cacheValid(om, cf, cfg)) { System.out.println("en cache : " + v + " graine " + seed); continue; }
            if (tests == null) { long t0 = System.currentTimeMillis(); tests = GoalGenerator.build(cfg.conds(), cfg.perCell()); System.out.println("jeux générés en " + (System.currentTimeMillis() - t0) / 1000 + " s"); }
            final Map<String, List<GoalEpisode>> ts = tests;
            fs.add(ex.submit(() -> {
                long t0 = System.currentTimeMillis();
                CestModel m = CestModelSerializer.load(mf);
                Map<String, Double> r = evaluate(m, ts, cfg);
                Map<String, Object> doc = new LinkedHashMap<>();
                Map<String, Object> meta = cfg.meta();
                meta.put("variant", v); meta.put("seed", seed); meta.put("modelFile", mf.getPath());
                doc.put("meta", meta); doc.put("metrics", r);
                cf.getParentFile().mkdirs();
                om.writeValue(cf, doc);
                System.out.println("évalué " + v + " graine " + seed + " en " + (System.currentTimeMillis() - t0) / 1000 + " s");
                return null;
            }));
        }
        for (Future<?> f : fs) f.get();
        ex.shutdown();
    }

    @SuppressWarnings("unchecked")
    static boolean cacheValid(ObjectMapper om, File cf, Config cfg) {
        try {
            Map<String, Object> d = om.readValue(cf, new TypeReference<LinkedHashMap<String, Object>>() { });
            Map<String, Object> meta = (Map<String, Object>) d.get("meta");
            for (Map.Entry<String, Object> e : cfg.meta().entrySet()) if (!String.valueOf(meta.get(e.getKey())).equals(String.valueOf(e.getValue()))) return false;
            return true;
        } catch (Exception e) { return false; }
    }

    // ------------------------------------------------------------------------------------------------------ rapport
    @SuppressWarnings("unchecked")
    static Map<String, Double> load(String variant, long seed, ObjectMapper om) throws Exception {
        File f = cacheFile(variant, seed);
        if (!f.exists()) return null;
        Map<String, Object> d = om.readValue(f, new TypeReference<LinkedHashMap<String, Object>>() { });
        Map<String, Double> out = new LinkedHashMap<>();
        for (Map.Entry<String, Object> e : ((Map<String, Object>) d.get("metrics")).entrySet()) out.put(e.getKey(), ((Number) e.getValue()).doubleValue());
        return out;
    }

    /** Moyenne pondérée par les effectifs d'une métrique sur les cellules sélectionnées (NaN si aucune). */
    static double pooled(Map<String, Double> r, Collection<Cond> conds, Collection<CestGenerator.Dom> doms, Collection<String> fams, int[] lens, String metric) {
        double s = 0, w = 0;
        for (Cond c : conds) for (CestGenerator.Dom d : doms) for (String f : fams) for (int L : lens) {
            String k = GoalGenerator.cellKey(c, d, f, L) + SEP + metric;
            Double v = r.get(k), n = r.get(k + ".n");
            if (v == null || n == null || v.isNaN()) continue;
            s += v * n; w += n;
        }
        return w == 0 ? Double.NaN : s / w;
    }

    static String fmt(List<Double> perSeed, boolean pct) {
        double mn = Double.MAX_VALUE, mx = -Double.MAX_VALUE, s = 0;
        int n = 0;
        for (Double v : perSeed) { if (v == null || v.isNaN()) continue; mn = Math.min(mn, v); mx = Math.max(mx, v); s += v; n++; }
        if (n == 0) return "n/a";
        double f = pct ? 100 : 1;
        return String.format(Locale.ROOT, pct ? "%.0f (%.0f–%.0f)" : "%.2f (%.2f–%.2f)", f * s / n, f * mn, f * mx);
    }

    static final int[] ALL_L = { 1, 2, 3, 4, 5 };

    static String cell(List<Map<String, Double>> rs, Collection<Cond> c, Collection<CestGenerator.Dom> d, Collection<String> f, int[] lens, String metric) {
        List<Double> v = new ArrayList<>();
        for (Map<String, Double> r : rs) v.add(pooled(r, c, d, f, lens, metric));
        return fmt(v, true);
    }

    public static String report(List<String> variants, List<Long> seeds, Config cfg) throws Exception {
        ObjectMapper om = new ObjectMapper();
        StringBuilder md = new StringBuilder();
        md.append("# Évaluation de la poursuite conditionnée par l'objectif (GoalBenchmark)\n\n");
        md.append("Jeux G-1..G-10 (graines réservées >= ").append(GoalGenerator.BASE_SEED).append(", ").append(cfg.perCell()).append(" épisodes par cellule), métriques indépendantes du modèle. ")
          .append("Toutes les valeurs sont en % : moyenne sur les graines d'entraînement (min–max). Aucun entraînement ici. Définitions : `GOAL_BENCHMARK_README.md`.\n\n");
        Map<String, List<Map<String, Double>>> res = new LinkedHashMap<>();
        for (String v : variants) {
            List<Map<String, Double>> l = new ArrayList<>();
            for (long s : seeds) { Map<String, Double> r = load(v, s, om); if (r != null) l.add(r); }
            if (l.isEmpty()) { md.append("- variante **").append(v).append("** : aucun modèle évalué (absent).\n"); continue; }
            res.put(v, l);
        }
        md.append("\n");
        List<CestGenerator.Dom> doms = GoalGenerator.DOMS;
        // ---- synthèse
        for (Cond c : cfg.conds()) {
            md.append("## Synthèse — condition ").append(c).append(" (").append(describe(c)).append(")\n\nToutes familles, domaines et longueurs confondus.\n\n| variante | graines |");
            for (String m : MAIN_METRICS) md.append(" ").append(m).append(" |");
            md.append("\n|---|---|").append("---|".repeat(MAIN_METRICS.size())).append("\n");
            for (Map.Entry<String, List<Map<String, Double>>> e : res.entrySet()) {
                md.append("| ").append(e.getKey()).append(" | ").append(e.getValue().size()).append(" |");
                for (String m : MAIN_METRICS) md.append(" ").append(cell(e.getValue(), List.of(c), doms, GoalGenerator.FAMILIES, ALL_L, m)).append(" |");
                md.append("\n");
            }
            md.append("\n");
        }
        // ---- détail par variante
        for (Map.Entry<String, List<Map<String, Double>>> e : res.entrySet()) {
            String v = e.getKey();
            List<Map<String, Double>> rs = e.getValue();
            md.append("## Variante ").append(v).append(" (").append(rs.size()).append(" graine(s))\n\n");
            for (Cond c : cfg.conds()) {
                for (CestGenerator.Dom d : doms) {
                    md.append("### ").append(v).append(" — ").append(c).append(" — ").append(d).append(" : réponse finale exacte (e2e) par famille et longueur\n\n| famille | L1 | L2 | L3 | L4 | L5 | toutes L |\n|---|---|---|---|---|---|---|\n");
                    for (String f : GoalGenerator.FAMILIES) {
                        md.append("| ").append(f).append(" |");
                        for (int L : ALL_L) md.append(" ").append(GoalGenerator.applicable(f, L) ? cell(rs, List.of(c), List.of(d), List.of(f), new int[] { L }, "e2e") : "–").append(" |");
                        md.append(" ").append(cell(rs, List.of(c), List.of(d), List.of(f), ALL_L, "e2e")).append(" |\n");
                    }
                    md.append("\n");
                }
                md.append("### ").append(v).append(" — ").append(c).append(" : métriques par famille (domaines et longueurs confondus)\n\n| famille |");
                for (String m : MAIN_METRICS) md.append(" ").append(m).append(" |");
                md.append("\n|---|").append("---|".repeat(MAIN_METRICS.size())).append("\n");
                for (String f : GoalGenerator.FAMILIES) {
                    md.append("| ").append(f).append(" |");
                    for (String m : MAIN_METRICS) md.append(" ").append(cell(rs, List.of(c), doms, List.of(f), ALL_L, m)).append(" |");
                    md.append("\n");
                }
                md.append("\n");
                // robustesse aux distracteurs : écart d'e2e à G-1 (mêmes conditions, tous L)
                md.append("Robustesse (e2e de la famille moins e2e de G-1 à longueurs égales, points de %) : ");
                List<String> parts = new ArrayList<>();
                for (String f : GoalGenerator.FAMILIES) {
                    if (f.equals("G-1")) continue;
                    List<Double> dv = new ArrayList<>();
                    for (Map<String, Double> r : rs) {
                        double a = 0, b = 0, w = 0;
                        for (CestGenerator.Dom d : doms) for (int L = 1; L <= 5; L++) {
                            if (!GoalGenerator.applicable(f, L)) continue;
                            double x = pooled(r, List.of(c), List.of(d), List.of(f), new int[] { L }, "e2e"), y = pooled(r, List.of(c), List.of(d), List.of("G-1"), new int[] { L }, "e2e");
                            if (Double.isNaN(x) || Double.isNaN(y)) continue;
                            a += x; b += y; w++;
                        }
                        dv.add(w == 0 ? Double.NaN : (a - b) / w);
                    }
                    parts.add(f + " " + fmt(dv, true));
                }
                md.append(String.join(" ; ", parts)).append("\n\n");
                // causal
                md.append("### ").append(v).append(" — ").append(c).append(" : dépendance causale aux relations (contrefactuels)\n\n| famille | rename.agree | rename.e2e | perm.followNew | perm.agreeOld | perm.e2eNew | perm.oldAns | add.agree | remove.stop | remove.overrun | move.agree |\n|---|---|---|---|---|---|---|---|---|---|---|\n");
                for (String f : cfg.causalFamilies()) {
                    md.append("| ").append(f).append(" |");
                    for (String m : List.of("cf.rename.agree", "cf.rename.e2e", "cf.perm.followNew", "cf.perm.agreeOld", "cf.perm.e2eNew", "cf.perm.oldAns", "cf.add.agree", "cf.remove.stop", "cf.remove.overrun", "cf.move.agree"))
                        md.append(" ").append(cell(rs, List.of(c), doms, List.of(f), ALL_L, m)).append(" |");
                    md.append("\n");
                }
                md.append("\n");
            }
            // longueur (G-1)
            md.append("### ").append(v).append(" — généralisation à la longueur (G-1, chaîne propre, condition STD si évaluée)\n\n| L | e2e | stopExact | next | stop | A | B | op |\n|---|---|---|---|---|---|---|---|\n");
            Cond c0 = cfg.conds().contains(Cond.STD) ? Cond.STD : cfg.conds().get(0);
            for (int L : ALL_L) {
                md.append("| ").append(L).append(" |");
                for (String m : List.of("e2e", "stopExact", "next", "stop", "A", "B", "op")) md.append(" ").append(cell(rs, List.of(c0), doms, List.of("G-1"), new int[] { L }, m)).append(" |");
                md.append("\n");
            }
            md.append("\nGénéralisation (e2e moyen, G-1, L >= 3) : ").append(cell(rs, List.of(c0), doms, List.of("G-1"), new int[] { 3, 4, 5 }, "e2e")).append("\n\n");
            // ruptures par position
            md.append("Arrêt à la rupture par position k (cf.remove.stop.kK, familles causales, ").append(c0).append(") : ");
            List<String> ks = new ArrayList<>();
            for (int k = 1; k <= 4; k++) ks.add("k=" + k + " " + cell(rs, List.of(c0), doms, cfg.causalFamilies(), ALL_L, "cf.remove.stop.k" + k));
            md.append(String.join(" ; ", ks)).append("\n\n");
        }
        return md.toString();
    }

    static String describe(Cond c) {
        return (c.newIds ? "identifiants NEW inédits" : "jetons d'entraînement") + ", " + (c.novelTopology ? "topologies inédites" : "topologie usuelle");
    }
}
