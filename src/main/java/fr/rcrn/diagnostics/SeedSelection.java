package fr.rcrn.diagnostics;

import fr.rcrn.neural.*;
import fr.rcrn.world.cest.*;

import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.File;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.*;

/**
 * Analyse PRÉ-ENREGISTRÉE (experiments/focus/GOAL_PRIOR_PREREGISTRATION.md) : graine réussie (SS), taux de réussite par bras avec intervalle de Wilson,
 * sélection de la graine sur une validation STRUCTURELLE (graines de base 9 500 000, disjointes du test 9 400 000+) et corrélation de Spearman
 * entre score de validation et score de test. La validation structurelle ne sert QU'À la sélection parmi des modèles déjà entraînés.
 *   java ... SeedSelection validate | report
 */
public final class SeedSelection {
    public static final long VAL_BASE = 9_500_000L;
    static final List<String> FAMS = List.of("G-2a", "G-2b", "G-3", "G-4", "G-5", "G-6", "G-7", "G-8", "G-9");
    static final List<String> SS_FAMS = List.of("G-2a", "G-2b", "G-3", "G-4", "G-5", "G-7", "G-8");
    static final List<CestGenerator.Dom> DOMS = List.of(CestGenerator.Dom.PHYS, CestGenerator.Dom.TEMP_NATIVE);
    /** bras -> libellé de fichier de modèle */
    static final LinkedHashMap<String, String> ARMS = new LinkedHashMap<>();
    static {
        ARMS.put("A", "Z0RW"); ARMS.put("B", "Z0RW-GA"); ARMS.put("B-H", "Z0RW-GAH"); ARMS.put("B-HH", "Z0RW-GAHH"); ARMS.put("O", "Z0RW-RC");
    }

    static File modelFile(String label, long seed) { return new File("experiments/models/transfer_" + label + "_physical_seed" + seed + ".json"); }
    static File testCache(String label, long seed) { return new File("experiments/runs/goal/" + label + "_seed" + seed + ".json"); }
    static File valCache(String label, long seed) { return new File("experiments/runs/goal_val/" + label + "_seed" + seed + ".json"); }

    /** Épisodes de validation structurelle (familles G-2..G-8, STD, longueurs 2 et 3), disjoints par signature de tous les corpus et du test. */
    public static List<CestScenario> validationSet(int perCell) {
        Set<String> taken = new HashSet<>(GoalGenerator.existingSignatures());
        for (List<GoalGenerator.GoalEpisode> l : GoalGenerator.build(List.of(GoalGenerator.Cond.STD), 100).values()) for (GoalGenerator.GoalEpisode e : l) taken.add(GoalGenerator.signature(e.sc()));
        List<CestScenario> out = new ArrayList<>();
        for (CestGenerator.Dom d : DOMS) for (String f : FAMS) for (int L : new int[] { 2, 3 }) {
            if (!GoalGenerator.applicable(f, L)) continue;
            for (GoalGenerator.GoalEpisode e : GoalGenerator.cell(GoalGenerator.Cond.STD, d, f, L, perCell, taken, VAL_BASE)) out.add(e.sc());
        }
        return out;
    }

    static void validate(long[] seeds) throws Exception {
        List<CestScenario> val = validationSet(20);
        System.out.println("validation structurelle : " + val.size() + " épisodes");
        ObjectMapper om = new ObjectMapper();
        ExecutorService ex = Executors.newFixedThreadPool(3);
        List<Future<?>> fs = new ArrayList<>();
        for (String label : ARMS.values()) for (long s : seeds) {
            if (!modelFile(label, s).exists() || valCache(label, s).exists()) continue;
            fs.add(ex.submit(() -> {
                CestModel m = CestModelSerializer.load(modelFile(label, s));
                ChainEval.Agg a = ChainEval.run(m, val, "v");
                Map<String, Double> r = new LinkedHashMap<>();
                r.put("e2e", a.mean("e2e")); r.put("unneeded", a.mean("unneeded")); r.put("premature", a.mean("premature")); r.put("n", (double) val.size());
                valCache(label, s).getParentFile().mkdirs();
                om.writeValue(valCache(label, s), r);
                System.out.println("validation " + label + " graine " + s + " e2e=" + r.get("e2e"));
                return null;
            }));
        }
        for (Future<?> f : fs) f.get();
        ex.shutdown();
    }

    // ---------------------------------------------------------------------------------------------------------- lecture des résultats
    static double wmean(Map<String, Double> m, String dom, List<String> fams, String metric, String cond) {
        double s = 0, w = 0;
        for (String f : fams) for (int L = 1; L <= 5; L++) {
            Double v = m.get(cond + "|" + dom + "|" + f + "|L" + L + "#" + metric), n = m.get(cond + "|" + dom + "|" + f + "|L" + L + "#" + metric + ".n");
            if (v != null && n != null && !v.isNaN() && n > 0) { s += v * n; w += n; }
        }
        return w == 0 ? Double.NaN : s / w;
    }

    record Row(String arm, long seed, double val, double stopPhys, double stopTemp, double g1Phys, double g1Temp, double s1, boolean ss, double testScore) { }

    static Row row(String arm, String label, long seed, ObjectMapper om) throws Exception {
        if (!testCache(label, seed).exists() || !valCache(label, seed).exists()) return null;
        Map<String, Double> t = om.readTree(testCache(label, seed)).get("metrics") == null ? Map.of() : toMap(om.readTree(testCache(label, seed)).get("metrics"));
        Map<String, Double> v = om.readValue(valCache(label, seed), new com.fasterxml.jackson.core.type.TypeReference<LinkedHashMap<String, Double>>() { });
        Map<String, Double> tr = om.readValue(new File("experiments/runs/transfer/physical_" + label + "_seed" + seed + ".json"), new com.fasterxml.jackson.core.type.TypeReference<LinkedHashMap<String, Double>>() { });
        double sp = wmean(t, "PHYS", SS_FAMS, "stopExact", "STD"), st = wmean(t, "TEMP_NATIVE", SS_FAMS, "stopExact", "STD");
        double gp = wmean(t, "PHYS", List.of("G-1"), "e2e", "STD"), gt = wmean(t, "TEMP_NATIVE", List.of("G-1"), "e2e", "STD");
        double s1 = tr.getOrDefault("S1.free", Double.NaN);
        boolean ss = sp >= 0.80 && st >= 0.80 && gp >= 0.95 && gt >= 0.95 && s1 >= 0.90;
        return new Row(arm, seed, v.get("e2e"), sp, st, gp, gt, s1, ss, (sp + st) / 2);
    }

    static Map<String, Double> toMap(com.fasterxml.jackson.databind.JsonNode n) {
        Map<String, Double> m = new HashMap<>();
        n.fields().forEachRemaining(e -> m.put(e.getKey(), e.getValue().asDouble()));
        return m;
    }

    public static double[] wilson(int k, int n) {
        if (n == 0) return new double[] { 0, 0 };
        double z = 1.96, p = (double) k / n, d = 1 + z * z / n, c = p + z * z / (2 * n), h = z * Math.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n));
        return new double[] { (c - h) / d, (c + h) / d };
    }

    static double[] ranks(double[] x) {
        Integer[] idx = new Integer[x.length];
        for (int i = 0; i < idx.length; i++) idx[i] = i;
        Arrays.sort(idx, Comparator.comparingDouble(i -> x[i]));
        double[] r = new double[x.length];
        for (int i = 0; i < idx.length; ) {
            int j = i;
            while (j + 1 < idx.length && x[idx[j + 1]] == x[idx[i]]) j++;
            for (int k = i; k <= j; k++) r[idx[k]] = (i + j) / 2.0 + 1;
            i = j + 1;
        }
        return r;
    }

    public static double spearman(double[] a, double[] b) {
        double[] ra = ranks(a), rb = ranks(b);
        double ma = Arrays.stream(ra).average().orElse(0), mb = Arrays.stream(rb).average().orElse(0), sab = 0, sa = 0, sb = 0;
        for (int i = 0; i < ra.length; i++) { sab += (ra[i] - ma) * (rb[i] - mb); sa += (ra[i] - ma) * (ra[i] - ma); sb += (rb[i] - mb) * (rb[i] - mb); }
        return sa == 0 || sb == 0 ? Double.NaN : sab / Math.sqrt(sa * sb);
    }

    static void report(long[] seeds) throws Exception {
        ObjectMapper om = new ObjectMapper();
        StringBuilder md = new StringBuilder("# Pertinence non compensable, graines multiples et sélection sans fuite (critères pré-enregistrés : GOAL_PRIOR_PREREGISTRATION.md)\n\n");
        md.append("Graine réussie (SS) : arrêt exact ≥ 0,80 (moyenne sur G-2a, G-2b, G-3, G-4, G-5, G-7, G-8) en PHYS ET en TEMP_NATIVE, e2e ≥ 0,95 sur G-1 (longueurs 1–5, les deux domaines), TEMPORAL_RELWORDS S1 ≥ 0,90. Test : banc réservé 9 400 000+, condition STD. Validation structurelle : graines 9 500 000+ (sélection seulement).\n\n");
        Map<String, List<Row>> rows = new LinkedHashMap<>();
        for (Map.Entry<String, String> a : ARMS.entrySet()) {
            List<Row> l = new ArrayList<>();
            for (long s : seeds) { Row r = row(a.getKey(), a.getValue(), s, om); if (r != null) l.add(r); }
            if (!l.isEmpty()) rows.put(a.getKey(), l);
        }
        md.append("## Taux de graines réussies par bras\n\n| bras | graines évaluées | graines réussies | taux | intervalle de Wilson 95 % | arrêt exact PHYS (moy. min–max) | arrêt exact TEMP (moy. min–max) |\n|---|---|---|---|---|---|---|\n");
        Map<String, double[]> ci = new HashMap<>();
        for (Map.Entry<String, List<Row>> e : rows.entrySet()) {
            int k = 0;
            double sp = 0, st = 0, mnP = 9, mxP = -9, mnT = 9, mxT = -9;
            for (Row r : e.getValue()) { if (r.ss()) k++; sp += r.stopPhys(); st += r.stopTemp(); mnP = Math.min(mnP, r.stopPhys()); mxP = Math.max(mxP, r.stopPhys()); mnT = Math.min(mnT, r.stopTemp()); mxT = Math.max(mxT, r.stopTemp()); }
            int n = e.getValue().size();
            double[] w = wilson(k, n);
            ci.put(e.getKey(), new double[] { (double) k / n, w[0], w[1] });
            md.append(String.format(Locale.ROOT, "| %s | %d | %d | %.2f | %.2f–%.2f | %.0f (%.0f–%.0f) | %.0f (%.0f–%.0f) |\n", e.getKey(), n, k, (double) k / n, w[0], w[1], 100 * sp / n, 100 * mnP, 100 * mxP, 100 * st / n, 100 * mnT, 100 * mxT));
        }
        md.append("\n## Détail par graine\n\n| bras | graine | validation structurelle (e2e) | arrêt exact PHYS | arrêt exact TEMP | G-1 e2e PHYS | G-1 e2e TEMP | S1 | SS |\n|---|---|---|---|---|---|---|---|---|\n");
        for (Map.Entry<String, List<Row>> e : rows.entrySet()) for (Row r : e.getValue())
            md.append(String.format(Locale.ROOT, "| %s | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %s |\n", r.arm(), r.seed(), r.val(), r.stopPhys(), r.stopTemp(), r.g1Phys(), r.g1Temp(), r.s1(), r.ss() ? "oui" : "non"));
        md.append("\n## Sélection de la graine sur la validation structurelle (sans fuite) et corrélation validation / test\n\n| bras | graine sélectionnée | validation | score de TEST (moy. arrêt exact PHYS+TEMP) | graine réussie ? | Spearman validation↔test (toutes graines) |\n|---|---|---|---|---|---|\n");
        for (Map.Entry<String, List<Row>> e : rows.entrySet()) {
            Row best = null;
            for (Row r : e.getValue()) if (best == null || r.val() > best.val() + 1e-12) best = r;
            double[] v = e.getValue().stream().mapToDouble(Row::val).toArray(), t = e.getValue().stream().mapToDouble(Row::testScore).toArray();
            md.append(String.format(Locale.ROOT, "| %s | %d | %.2f | %.2f | %s | %.2f |\n", e.getKey(), best.seed(), best.val(), best.testScore(), best.ss() ? "oui" : "non", spearman(v, t)));
        }
        md.append("\n## Verdict des hypothèses pré-enregistrées\n\n");
        double[] a = ci.get("A"), b = ci.get("B"), bh = ci.get("B-H"), bhh = ci.get("B-HH"), o = ci.get("O");
        if (a != null && bh != null) md.append(String.format(Locale.ROOT, "- **H-P1** (taux(B-H) ≥ 0,8 ET taux(A) ≤ 0,3 ET intervalles disjoints) : **%s** [B-H %.2f (%.2f–%.2f), A %.2f (%.2f–%.2f)] ; rejet si taux(B-H) ≤ taux(B) + 0,1 : %s\n", (bh[0] >= 0.8 && a[0] <= 0.3 && bh[1] > a[2]) ? "SOUTENUE" : "NON SOUTENUE", bh[0], bh[1], bh[2], a[0], a[1], a[2], (b != null && bh[0] <= b[0] + 0.1) ? "REJETÉE" : "non rejetée"));
        if (bh != null && bhh != null) md.append(String.format(Locale.ROOT, "- **H-P2** (taux(B-HH) ≥ taux(B-H) + 0,2) : **%s** [B-HH %.2f, B-H %.2f]\n", bhh[0] >= bh[0] + 0.2 ? "SOUTENUE" : "NON SOUTENUE", bhh[0], bh[0]));
        if (o != null) md.append(String.format(Locale.ROOT, "- **H-P3** (plafond : taux(O) ≥ 0,9 ; < 0,8 ⇒ le problème n'est pas l'accès à l'information) : **%s** [taux %.2f]\n", o[0] >= 0.9 ? "SOUTENUE" : (o[0] < 0.8 ? "NON SOUTENUE : l'accès à l'information ne suffit pas" : "intermédiaire"), o[0]));
        if (a != null && b != null) md.append(String.format(Locale.ROOT, "- **H-P4** (taux(A) ≤ 0,2 ET taux(B) ≤ 0,4) : **%s** [A %.2f, B %.2f]\n", (a[0] <= 0.2 && b[0] <= 0.4) ? "CONFIRMÉE" : "ÉCART À L'ATTENTE", a[0], b[0]));
        Files.writeString(new File("experiments/focus/GOAL_PRIOR_RESULTS.md").toPath(), md.toString());
        System.out.println(md);
    }

    public static void main(String[] args) throws Exception {
        long[] seeds = args.length > 1 ? Arrays.stream(args[1].split(",")).mapToLong(Long::parseLong).toArray() : new long[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
        if (args[0].equals("validate")) validate(seeds); else report(seeds);
    }
}
