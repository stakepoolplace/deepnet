package fr.rcrn.diagnostics;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.File;
import java.nio.file.Files;
import java.util.*;

/** Rapport généré du protocole « liaison rôle / entité » : applique les critères du pré-enregistrement tels quels (aucun seuil modifié). */
public final class RoleReport {
    private RoleReport() { }

    static final List<String> COMPOSITE = List.of("cell.IID_V", "cell.COMBO_D", "cell.COMBO_P", "cell.NEWENT_E", "cell.NEWENT_P", "cell.DOM_V", "cell.DOM_NEW", "cell.MIXED", "cell.SIZE", "inv.IID_V.pair", "inv.NEWENT_E.pair");
    static final List<String> NR = List.of("NR.S1.free", "NR.PHYS_IID.free", "NR.NO_COMPUTE.free", "NR.CONTROL_LOOKUP.free");

    static double composite(Map<String, Double> r) { double s = 0; for (String k : COMPOSITE) s += r.get(k); return s / COMPOSITE.size(); }

    static boolean ncHealthy(Map<String, Double> r) {
        return r.get("NR.NO_COMPUTE.free") >= 0.90 && r.get("nc.LOCATE.free") >= 0.80 && r.get("nc.IDENTIFY.free") >= 0.80 && r.get("nc.LOCATE.argA") >= 0.20 && r.get("nc.IDENTIFY.argA") >= 0.20;
    }

    static boolean nonRegression(Map<String, Double> r) {
        return r.get("NR.S1.free") >= 0.90 && r.get("NR.PHYS_IID.free") >= 0.97 && r.get("NR.NO_COMPUTE.free") >= 0.90 && r.get("nc.LOCATE.free") >= 0.80 && r.get("nc.IDENTIFY.free") >= 0.80 && r.get("NR.CONTROL_LOOKUP.free") >= 0.90;
    }

    static boolean bindOk(Map<String, Double> r) {
        if (r.get("cell.IID_V") < 0.97) return false;
        for (String k : COMPOSITE) if (r.get(k) < 0.85) return false;
        return nonRegression(r);
    }

    static double mean(List<Double> l) { double s = 0; for (double x : l) s += x; return l.isEmpty() ? Double.NaN : s / l.size(); }

    static double sd(List<Double> l) { if (l.size() < 2) return Double.NaN; double m = mean(l), s = 0; for (double x : l) s += (x - m) * (x - m); return Math.sqrt(s / (l.size() - 1)); }

    static String wilson(int k, int n) {
        if (n == 0) return "n/a";
        double z = 1.96, p = (double) k / n, den = 1 + z * z / n, c = (p + z * z / (2 * n)) / den, h = z * Math.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / den;
        return String.format(Locale.ROOT, "%d/%d [%.2f ; %.2f]", k, n, Math.max(0, c - h), Math.min(1, c + h));
    }

    /** Test exact de Wilcoxon des signes-rangs (bilatéral, différences nulles écartées, rangs moyens pour les ex aequo), énumération de tous les signes. */
    static double wilcoxonP(List<Double> d0) {
        List<Double> d = new ArrayList<>();
        for (double x : d0) if (Math.abs(x) > 1e-12) d.add(x);
        int n = d.size();
        if (n == 0) return 1.0;
        Integer[] idx = new Integer[n];
        for (int i = 0; i < n; i++) idx[i] = i;
        Arrays.sort(idx, Comparator.comparingDouble(i -> Math.abs(d.get(i))));
        double[] rank = new double[n];
        for (int i = 0; i < n; ) {
            int j = i;
            while (j + 1 < n && Math.abs(Math.abs(d.get(idx[j + 1])) - Math.abs(d.get(idx[i]))) < 1e-12) j++;
            for (int q = i; q <= j; q++) rank[idx[q]] = (i + j) / 2.0 + 1;
            i = j + 1;
        }
        double total = 0, w = 0;
        for (int i = 0; i < n; i++) { total += rank[i]; if (d.get(i) > 0) w += rank[i]; }
        double dev = Math.abs(w - total / 2);
        int hit = 0;
        for (int mask = 0; mask < (1 << n); mask++) {
            double wp = 0;
            for (int i = 0; i < n; i++) if ((mask >> i & 1) == 1) wp += rank[i];
            if (Math.abs(wp - total / 2) >= dev - 1e-9) hit++;
        }
        return (double) hit / (1 << n);
    }

    static Map<Long, Map<String, Double>> load(String label, long[] seeds) throws Exception {
        Map<Long, Map<String, Double>> out = new TreeMap<>();
        for (long s : seeds) {
            File f = new File(RoleBenchmark.DIR, "runs/eval_" + label + "_seed" + s + ".json");
            if (f.exists()) out.put(s, new ObjectMapper().readValue(f, new TypeReference<LinkedHashMap<String, Double>>() { }));
        }
        return out;
    }

    static String c(double x) { return Double.isNaN(x) ? "n/a" : String.format(Locale.ROOT, "%.2f", x); }

    public static void report(long[] seeds) throws Exception {
        Map<String, Map<Long, Map<String, Double>>> data = new LinkedHashMap<>();
        for (RoleBenchmark.Arm a : RoleBenchmark.ARMS.values()) data.put(a.key(), load(a.label(), seeds));
        StringBuilder md = new StringBuilder("# Liaison rôle / entité — résultats (GÉNÉRÉ par `RoleBenchmark report`)\n\nCritères du pré-enregistrement, appliqués sans modification. Effectifs : ");
        for (Map.Entry<String, Map<Long, Map<String, Double>>> e : data.entrySet()) md.append(e.getKey()).append(" ").append(e.getValue().size()).append(" graines ; ");
        md.append("\n\n## 1. Par bras : moyenne ± écart-type [min ; max] par cellule\n\n| bras | n |");
        List<String> cols = new ArrayList<>(COMPOSITE);
        for (String k : List.of("inv.IID_V.flip", "inv.SEEN_D.pair", "inv.MIXED.pair", "cell.SEEN_D", "cell.SEEN_P")) cols.add(k);
        cols.addAll(NR);
        cols.addAll(List.of("nc.LOCATE.argA", "nc.IDENTIFY.argA"));
        for (String k : cols) md.append(" ").append(k).append(" |");
        md.append(" COMPOSITE |\n|---|---|").append("---|".repeat(cols.size() + 1)).append("\n");
        for (Map.Entry<String, Map<Long, Map<String, Double>>> e : data.entrySet()) {
            if (e.getValue().isEmpty()) continue;
            md.append("| ").append(e.getKey()).append(" | ").append(e.getValue().size()).append(" |");
            for (String k : cols) {
                List<Double> l = new ArrayList<>();
                for (Map<String, Double> r : e.getValue().values()) l.add(r.get(k));
                double mn = Collections.min(l), mx = Collections.max(l);
                md.append(String.format(Locale.ROOT, " %.2f ± %.2f [%.2f ; %.2f] |", mean(l), Double.isNaN(sd(l)) ? 0 : sd(l), mn, mx));
            }
            List<Double> cs = new ArrayList<>();
            for (Map<String, Double> r : e.getValue().values()) cs.add(composite(r));
            md.append(String.format(Locale.ROOT, " %.3f ± %.3f |\n", mean(cs), Double.isNaN(sd(cs)) ? 0 : sd(cs)));
        }
        md.append("\n## 2. Par graine : COMPOSITE, BIND-OK, NO_COMPUTE sain, non-régression\n\n| bras | graine | COMPOSITE | BIND-OK | NO_COMPUTE sain | non-régression | cellules < 0,85 |\n|---|---|---|---|---|---|---|\n");
        Map<String, int[]> counts = new LinkedHashMap<>();
        for (Map.Entry<String, Map<Long, Map<String, Double>>> e : data.entrySet()) {
            int[] cnt = new int[3];
            for (Map.Entry<Long, Map<String, Double>> s : e.getValue().entrySet()) {
                Map<String, Double> r = s.getValue();
                List<String> bad = new ArrayList<>();
                for (String k : COMPOSITE) if (r.get(k) < 0.85) bad.add(k + "=" + c(r.get(k)));
                boolean ok = bindOk(r), nc = ncHealthy(r), nrOk = nonRegression(r);
                cnt[0] += ok ? 1 : 0; cnt[1] += nc ? 1 : 0; cnt[2] += nrOk ? 1 : 0;
                md.append(String.format(Locale.ROOT, "| %s | %d | %.3f | %s | %s | %s | %s |\n", e.getKey(), s.getKey(), composite(r), ok ? "oui" : "non", nc ? "oui" : "non", nrOk ? "oui" : "non", bad.isEmpty() ? "—" : String.join(", ", bad)));
            }
            counts.put(e.getKey(), cnt);
        }
        md.append("\n## 3. Taux de graines (intervalle de Wilson 95 %)\n\n| bras | BIND-OK | NO_COMPUTE sain | non-régression |\n|---|---|---|---|\n");
        for (Map.Entry<String, int[]> e : counts.entrySet()) {
            int n = data.get(e.getKey()).size();
            if (n == 0) continue;
            md.append("| ").append(e.getKey()).append(" | ").append(wilson(e.getValue()[0], n)).append(" | ").append(wilson(e.getValue()[1], n)).append(" | ").append(wilson(e.getValue()[2], n)).append(" |\n");
        }
        md.append("\n## 4. Comparaisons appariées par graine (COMPOSITE ; Wilcoxon exact bilatéral)\n\n| comparaison | graines communes | différence moyenne | p | seuil +0,05 atteint |\n|---|---|---|---|---|\n");
        String[][] pairs = { { "RBK", "B2K" }, { "RB", "B2" }, { "RB", "RBd" }, { "RBK", "RB" }, { "B2K", "B2" }, { "RBK", "A2" }, { "RB", "A2" } };
        for (String[] p : pairs) {
            List<Double> d = new ArrayList<>();
            for (Map.Entry<Long, Map<String, Double>> s : data.get(p[0]).entrySet()) {
                Map<String, Double> o = data.get(p[1]).get(s.getKey());
                if (o != null) d.add(composite(s.getValue()) - composite(o));
            }
            if (d.isEmpty()) continue;
            md.append(String.format(Locale.ROOT, "| %s − %s | %d | %+.3f | %.4f | %s |\n", p[0], p[1], d.size(), mean(d), wilcoxonP(d), mean(d) >= 0.05 ? "oui" : "non"));
        }
        md.append("\n## 5. Hypothèses pré-enregistrées\n\n");
        hyp(md, data, counts);
        Files.writeString(new File(RoleBenchmark.DIR, "RESULTS.md").toPath(), md.toString());
        System.out.println(md);
    }

    private static List<Double> comps(Map<Long, Map<String, Double>> m) { List<Double> l = new ArrayList<>(); for (Map<String, Double> r : m.values()) l.add(composite(r)); return l; }

    private static List<Double> diffs(Map<Long, Map<String, Double>> a, Map<Long, Map<String, Double>> b) {
        List<Double> d = new ArrayList<>();
        for (Map.Entry<Long, Map<String, Double>> s : a.entrySet()) { Map<String, Double> o = b.get(s.getKey()); if (o != null) d.add(composite(s.getValue()) - composite(o)); }
        return d;
    }

    private static void hyp(StringBuilder md, Map<String, Map<Long, Map<String, Double>>> data, Map<String, int[]> counts) {
        // H-RB1
        for (String arm : List.of("RB", "RBK")) {
            int n = data.get(arm).size();
            if (n == 0) continue;
            int collapse = 0;
            for (Map<String, Double> r : data.get(arm).values()) if (r.get("nc.LOCATE.argA") < 0.20 || r.get("nc.IDENTIFY.argA") < 0.20) collapse++;
            int need = (int) Math.ceil(0.9 * n);
            boolean ok = counts.get(arm)[1] >= need && collapse == 0;
            md.append(String.format(Locale.ROOT, "- **H-RB1 (%s)** : NO_COMPUTE sain dans %d/%d graines (seuil : ≥ %d), graines avec effondrement du pointeur A : %d (seuil : 0) -> %s. Référence B2 : %d/%d.\n", arm, counts.get(arm)[1], n, need, collapse, ok ? "CONFIRMÉE" : "NON confirmée", counts.get("B2")[1], data.get("B2").size()));
        }
        hypPair(md, "H-RB2", "RBK", "B2K", data);
        hypPair(md, "H-RB3", "RB", "B2", data);
        // H-RB4
        if (!data.get("RBK").isEmpty() && !data.get("B2K").isEmpty()) {
            double sr = sd(comps(data.get("RBK"))), sb = sd(comps(data.get("B2K")));
            double rate = (double) counts.get("RBK")[0] / data.get("RBK").size();
            md.append(String.format(Locale.ROOT, "- **H-RB4 (fiabilité)** : taux BIND-OK de RBK = %.2f (seuil 0,8) ; écart-type du COMPOSITE : RBK %.3f contre B2K %.3f -> %s.\n", rate, sr, sb, (rate >= 0.8 && sr < sb) ? "CONFIRMÉE" : "NON confirmée"));
        }
        // H-RB5
        for (String arm : List.of("RB", "RBK")) {
            if (data.get(arm).isEmpty()) continue;
            StringBuilder sb = new StringBuilder();
            boolean ok = true;
            for (String k : NR) {
                List<Double> a = new ArrayList<>(), b = new ArrayList<>();
                for (Map<String, Double> r : data.get(arm).values()) a.add(r.get(k));
                for (Map<String, Double> r : data.get("B2").values()) b.add(r.get(k));
                boolean here = mean(a) >= mean(b) - 0.02;
                ok &= here;
                sb.append(String.format(Locale.ROOT, "%s %.3f contre B2 %.3f (%s) ; ", k, mean(a), mean(b), here ? "ok" : "ÉCART"));
            }
            md.append("- **H-RB5 (" + arm + ", non-régression en moyenne, tolérance 0,02)** : " + sb + "-> " + (ok ? "CONFIRMÉE" : "NON confirmée") + " ; graines sous les seuils de non-régression : " + (data.get(arm).size() - counts.get(arm)[2]) + " contre B2 " + (data.get("B2").size() - counts.get("B2")[2]) + ".\n");
        }
        md.append("- **H-RB6 (défauts identiques)** : tests JUnit `RoleBindingDefaultsTest` (références capturées avant la modification) ; voir REPORT.md.\n");
        if (!data.get("RB").isEmpty() && !data.get("RBd").isEmpty()) md.append(String.format(Locale.ROOT, "- **H-RB7 (descriptif : protection des mots de relation, RB − RBd)** : %+.3f sur le COMPOSITE (graines communes).\n", mean(diffs(data.get("RB"), data.get("RBd")))));
        if (!data.get("RBK").isEmpty() && !data.get("B2K").isEmpty()) {
            double dk = mean(comps(data.get("RBK"))) - mean(comps(data.get("B2K")));
            md.append(String.format(Locale.ROOT, "- **Clause négative** : COMPOSITE(RBK) − COMPOSITE(B2K) = %+.3f -> %s.\n", dk, dk <= 0.03 && dk >= -0.03 ? "LES DONNÉES SUFFISENT (écart dans ±0,03) : mécanisme non nécessaire sur ce banc" : dk < -0.03 ? "MÉCANISME NUISIBLE sur ce banc" : "écart supérieur à 0,03 en faveur du mécanisme"));
        }
    }

    private static void hypPair(StringBuilder md, String name, String a, String b, Map<String, Map<Long, Map<String, Double>>> data) {
        List<Double> d = diffs(data.get(a), data.get(b));
        if (d.isEmpty()) return;
        double m = mean(d), p = wilcoxonP(d);
        md.append(String.format(Locale.ROOT, "- **%s** (COMPOSITE %s − %s, %d graines appariées) : différence %+.3f, p exact = %.4f (seuils : ≥ +0,05 et p < 0,05) -> %s.\n", name, a, b, d.size(), m, p, (m >= 0.05 && p < 0.05) ? "CONFIRMÉE" : "NON confirmée"));
    }
}
