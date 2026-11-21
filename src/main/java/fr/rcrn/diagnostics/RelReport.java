package fr.rcrn.diagnostics;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.File;
import java.nio.file.Files;
import java.util.*;

/** Analyse PRÉ-ENREGISTRÉE (RELATIONAL_RELIABILITY_PREREGISTRATION.md, § 7 et amendement 1) : SS2 par graine, taux, variabilité, tests exacts de Fisher, hypothèses H-R1..H-R6. */
public final class RelReport {
    private RelReport() { }

    static final List<String> G2 = List.of("G-2a", "G-2b", "G-3", "G-4", "G-5", "G-7", "G-8", "G-9");
    static final List<String> H = List.of("H-1", "H-2", "H-3", "H-4", "H-5", "H-6");
    static final List<String> DOMS = List.of("PHYS", "TEMP_NATIVE");

    static double wm(Map<String, Double> m, String cond, String dom, String fam, String metric) {
        double s = 0, w = 0;
        for (int L = 1; L <= 8; L++) {
            String k = cond + "|" + dom + "|" + fam + "|L" + L + "#" + metric;
            Double v = m.get(k), n = m.get(k + ".n");
            if (v != null && n != null && !v.isNaN() && n > 0) { s += v * n; w += n; }
        }
        return w == 0 ? Double.NaN : s / w;
    }

    static double wm(Map<String, Double> m, String cond, String dom, List<String> fams, String metric) {
        double s = 0, w = 0;
        for (String f : fams) for (int L = 1; L <= 8; L++) {
            String k = cond + "|" + dom + "|" + f + "|L" + L + "#" + metric;
            Double v = m.get(k), n = m.get(k + ".n");
            if (v != null && n != null && !v.isNaN() && n > 0) { s += v * n; w += n; }
        }
        return w == 0 ? Double.NaN : s / w;
    }

    record Row(String arm, long seed, boolean ssG, boolean ss2, double gScore, double hScore, double val, List<String> failed, Map<String, Double> m) { }

    static Row row(String arm, String label, long seed, ObjectMapper om) throws Exception {
        File f = RelBenchmark.evalFile(label, seed);
        if (!f.exists()) return null;
        Map<String, Double> m = om.readValue(f, new TypeReference<LinkedHashMap<String, Double>>() { });
        List<String> failed = new ArrayList<>(), failedH = new ArrayList<>();
        double gs = 0, hs = 0; int gn = 0, hn = 0;
        for (String d : DOMS) {
            double pooled = wm(m, "STD", d, G2, "stopExact");
            if (!(pooled >= 0.80)) failed.add("G-arrêt " + d);
            for (String fam : G2) { double v = wm(m, "STD", d, fam, "stopExact"); if (!(v >= 0.50)) failed.add(fam + " <0,5 " + d); gs += v; gn++; }
            double g1 = wm(m, "STD", d, "G-1", "e2e");
            if (!(g1 >= 0.95)) failed.add("G-1 e2e " + d);
            for (String fam : H) { double v = wm(m, "STD", d, fam, "stopExact"); if (!(v >= 0.70)) failedH.add(fam + " " + d); hs += v; hn++; }
        }
        for (Map.Entry<String, Double> t : Map.of("NR.S1.free", 0.90, "NR.PHYS_IID.free", 0.97, "NR.NO_COMPUTE.free", 0.90, "NR.CONTROL_LOOKUP.free", 0.90).entrySet())
            if (!(m.getOrDefault(t.getKey(), Double.NaN) >= t.getValue())) failed.add(t.getKey().substring(3));
        boolean ssG = failed.isEmpty();
        List<String> all = new ArrayList<>(failed); all.addAll(failedH);
        return new Row(arm, seed, ssG, ssG && failedH.isEmpty(), gs / gn, hs / hn, m.getOrDefault("VAL.e2e", Double.NaN), all, m);
    }

    // ---------------------------------------------------------------------------------------------------------------- statistiques
    static double logFact(int n) { double s = 0; for (int i = 2; i <= n; i++) s += Math.log(i); return s; }
    static double hyp(int a, int b, int c, int d) { int n = a + b + c + d; return Math.exp(logFact(a + b) + logFact(c + d) + logFact(a + c) + logFact(b + d) - logFact(a) - logFact(b) - logFact(c) - logFact(d) - logFact(n)); }

    /** Test exact de Fisher bilatéral : k1/n1 contre k2/n2. */
    public static double fisher(int k1, int n1, int k2, int n2) {
        int a = k1, b = n1 - k1, c = k2, d = n2 - k2;
        double p0 = hyp(a, b, c, d), p = 0;
        int rowA = a + b, colA = a + c, n = n1 + n2;
        for (int x = Math.max(0, colA - (n - rowA)); x <= Math.min(rowA, colA); x++) {
            double px = hyp(x, rowA - x, colA - x, n - rowA - colA + x);
            if (px <= p0 * (1 + 1e-9)) p += px;
        }
        return Math.min(1.0, p);
    }

    static double rateOr0(java.util.function.Function<String, Double> rate, String k) { double v = rate.apply(k); return Double.isNaN(v) ? 0 : v; }

    static double sd(double[] x) { double m = Arrays.stream(x).average().orElse(0), s = 0; for (double v : x) s += (v - m) * (v - m); return x.length > 1 ? Math.sqrt(s / (x.length - 1)) : 0; }

    static String ci(int k, int n) { double[] w = SeedSelection.wilson(k, n); return String.format(Locale.ROOT, "%.2f (%.2f–%.2f)", n == 0 ? 0 : (double) k / n, Math.max(0, w[0]), Math.min(1, w[1])); }

    static void report(long[] seeds) throws Exception {
        ObjectMapper om = new ObjectMapper();
        Map<String, List<Row>> rows = new LinkedHashMap<>();
        for (Map.Entry<String, RelBenchmark.Arm> e : RelBenchmark.ARMS.entrySet()) {
            List<Row> l = new ArrayList<>();
            for (long s : seeds) { Row r = row(e.getKey(), e.getValue().label(), s, om); if (r != null) l.add(r); }
            if (!l.isEmpty()) rows.put(e.getKey(), l);
        }
        StringBuilder md = new StringBuilder("# Fiabiliser l'apprentissage de la pertinence relationnelle — résultats (critères pré-enregistrés : RELATIONAL_RELIABILITY_PREREGISTRATION.md, amendement 1)\n\n");
        md.append("SS2 = (i) arrêt exact ≥ 0,80 poolé sur G-2a..G-9 dans chaque domaine, aucune famille < 0,50, G-1 e2e ≥ 0,95 ; (ii) arrêt exact ≥ 0,70 sur chacune de H-1..H-6 dans chaque domaine ; (iii) S1 ≥ 0,90, IID physique ≥ 0,97, NO_COMPUTE ≥ 0,90, CONTROL_LOOKUP ≥ 0,90. « G seul » = (i) + (iii).\n\n");
        md.append("## Taux de graines satisfaisant tous les critères\n\n| bras | graines | SS2 (G + H + non-régression) | taux SS2 (Wilson 95 %) | G seul | taux G seul | score G moy ± éc.-type (min–max) | score H moy ± éc.-type (min–max) | bimodalité (part hors [0,2 ; 0,8]) |\n|---|---|---|---|---|---|---|---|---|\n");
        Map<String, Integer> k2 = new HashMap<>(), kG = new HashMap<>(), nn = new HashMap<>();
        for (Map.Entry<String, List<Row>> e : rows.entrySet()) {
            List<Row> l = e.getValue();
            int a = (int) l.stream().filter(Row::ss2).count(), b = (int) l.stream().filter(Row::ssG).count(), n = l.size();
            k2.put(e.getKey(), a); kG.put(e.getKey(), b); nn.put(e.getKey(), n);
            double[] g = l.stream().mapToDouble(Row::gScore).toArray(), h = l.stream().mapToDouble(Row::hScore).toArray();
            long bi = Arrays.stream(g).filter(x -> x < 0.2 || x > 0.8).count();
            md.append(String.format(Locale.ROOT, "| %s | %d | %d | %s | %d | %s | %.2f ± %.2f (%.2f–%.2f) | %.2f ± %.2f (%.2f–%.2f) | %.2f |\n", e.getKey(), n, a, ci(a, n), b, ci(b, n),
                    Arrays.stream(g).average().orElse(0), sd(g), Arrays.stream(g).min().orElse(0), Arrays.stream(g).max().orElse(0),
                    Arrays.stream(h).average().orElse(0), sd(h), Arrays.stream(h).min().orElse(0), Arrays.stream(h).max().orElse(0), (double) bi / n));
        }
        md.append("\n## Détail par graine (score G = arrêt exact moyen G-2a..G-9 ; score H = arrêt exact moyen H-1..H-6 ; critères en échec)\n\n| bras | graine | validation structurelle (e2e) | score G | score H | SS2 | critères en échec |\n|---|---|---|---|---|---|---|\n");
        for (List<Row> l : rows.values()) for (Row r : l)
            md.append(String.format(Locale.ROOT, "| %s | %d | %.2f | %.2f | %.2f | %s | %s |\n", r.arm(), r.seed(), r.val(), r.gScore(), r.hScore(), r.ss2() ? "oui" : "non", r.failed().isEmpty() ? "—" : String.join(", ", r.failed())));
        md.append("\n## Mesures séparées (moyennes sur toutes les graines du bras, STD ; PHYS / TEMP_NATIVE)\n\n| bras | arrêt prématuré G-2..G-9 | continuation inutile G-2..G-9 | sélection de branche (G-2..G-8) | e2e G-1 L1–L5 | e2e H-5 (L6–7) | arrêt exact H-4 (densité) | arrêt exact G-2b (distracteurs) |\n|---|---|---|---|---|---|---|---|\n");
        for (Map.Entry<String, List<Row>> e : rows.entrySet()) {
            StringBuilder c = new StringBuilder("| " + e.getKey() + " |");
            for (String[] spec : new String[][] { { "premature", "G2" }, { "overrun", "G2" }, { "branch", "G2" }, { "e2e", "G-1" }, { "e2e", "H-5" }, { "stopExact", "H-4" }, { "stopExact", "G-2b" } }) {
                double[] v = new double[2];
                for (int i = 0; i < 2; i++) {
                    final int di = i;
                    double s = 0; int n = 0;
                    for (Row r : e.getValue()) { double x = spec[1].equals("G2") ? wm(r.m(), "STD", DOMS.get(di), G2, spec[0]) : wm(r.m(), "STD", DOMS.get(di), spec[1], spec[0]); if (!Double.isNaN(x)) { s += x; n++; } }
                    v[i] = n == 0 ? Double.NaN : s / n;
                }
                c.append(String.format(Locale.ROOT, " %.2f / %.2f |", v[0], v[1]));
            }
            md.append(c).append("\n");
        }
        md.append("\n## Généralisation récursive : e2e de G-1 par longueur (PHYS / TEMP_NATIVE, moyenne des graines)\n\n| bras | L1 | L2 | L3 | L4 | L5 |\n|---|---|---|---|---|---|\n");
        for (Map.Entry<String, List<Row>> e : rows.entrySet()) {
            StringBuilder c = new StringBuilder("| " + e.getKey() + " |");
            for (int L = 1; L <= 5; L++) {
                double[] v = new double[2];
                for (int i = 0; i < 2; i++) {
                    double s = 0; int n = 0;
                    for (Row r : e.getValue()) { Double x = r.m().get("STD|" + DOMS.get(i) + "|G-1|L" + L + "#e2e"); if (x != null && !x.isNaN()) { s += x; n++; } }
                    v[i] = n == 0 ? Double.NaN : s / n;
                }
                c.append(String.format(Locale.ROOT, " %.2f / %.2f |", v[0], v[1]));
            }
            md.append(c).append("\n");
        }
        // ------------------------------------------------------------------ hypothèses
        md.append("\n## Comparaisons entre bras (test exact de Fisher bilatéral sur les graines SS2)\n\n| comparaison | taux 1 | taux 2 | p |\n|---|---|---|---|\n");
        String[][] pairs = { { "C", "B2" }, { "D", "B2" }, { "E", "B2" }, { "E", "C" }, { "E", "D" }, { "C", "B3" }, { "C", "Cp" }, { "B2", "A2" } };
        for (String[] p : pairs) if (k2.containsKey(p[0]) && k2.containsKey(p[1]))
            md.append(String.format(Locale.ROOT, "| %s contre %s | %d/%d | %d/%d | %.3f |\n", p[0], p[1], k2.get(p[0]), nn.get(p[0]), k2.get(p[1]), nn.get(p[1]), fisher(k2.get(p[0]), nn.get(p[0]), k2.get(p[1]), nn.get(p[1]))));
        md.append("\n## Verdict des hypothèses pré-enregistrées\n\n");
        java.util.function.Function<String, Double> rate = k -> k2.containsKey(k) ? (double) k2.get(k) / nn.get(k) : Double.NaN;
        if (k2.containsKey("C") && k2.containsKey("B2")) { double p = fisher(k2.get("C"), nn.get("C"), k2.get("B2"), nn.get("B2")); boolean ok = rate.apply("C") >= rate.apply("B2") + 0.3 && p < 0.05; md.append(String.format(Locale.ROOT, "- **H-R1** (C ≥ B2 + 0,3 et p < 0,05) : **%s** [C %.2f, B2 %.2f, p=%.3f]\n", ok ? "SOUTENUE" : "NON SOUTENUE", rate.apply("C"), rate.apply("B2"), p)); }
        if (k2.containsKey("D") && k2.containsKey("B2")) { double p = fisher(k2.get("D"), nn.get("D"), k2.get("B2"), nn.get("B2")); boolean ok = rate.apply("D") >= rate.apply("B2") + 0.3 && p < 0.05; md.append(String.format(Locale.ROOT, "- **H-R2** (D ≥ B2 + 0,3 et p < 0,05) : **%s** [D %.2f, B2 %.2f, p=%.3f]\n", ok ? "SOUTENUE" : "NON SOUTENUE", rate.apply("D"), rate.apply("B2"), p)); }
        if (k2.containsKey("E") && rows.containsKey("E")) {
            double sdE = sd(rows.get("E").stream().mapToDouble(Row::gScore).toArray());
            boolean ok = rate.apply("E") >= Math.max(rateOr0(rate, "C"), rateOr0(rate, "D")) && rate.apply("E") >= 0.8 && sdE <= 0.15;
            md.append(String.format(Locale.ROOT, "- **H-R3** (E ≥ max(C, D), E ≥ 0,8, écart-type du score G ≤ 0,15) : **%s** [E %.2f, C %.2f, D %.2f, écart-type %.2f]\n", ok ? "SOUTENUE" : "NON SOUTENUE", rate.apply("E"), rateOr0(rate, "C"), rateOr0(rate, "D"), sdE));
        }
        StringBuilder r4 = new StringBuilder(); boolean ok4 = true;
        for (String k : List.of("C", "D", "E")) if (k2.containsKey(k)) { double d = Math.abs((double) kG.get(k) / nn.get(k) - rate.apply(k)); ok4 &= d <= 0.2; r4.append(String.format(Locale.ROOT, " %s : G seul %.2f / SS2 %.2f ;", k, (double) kG.get(k) / nn.get(k), rate.apply(k))); }
        md.append("- **H-R4** (taux SS2 cohérent avec G seul, écart ≤ 0,2 pour C, D, E) : **" + (ok4 ? "SOUTENUE" : "NON SOUTENUE") + "** [" + r4 + " ]\n");
        if (k2.containsKey("C") && k2.containsKey("B3") && k2.containsKey("Cp")) {
            double p1 = fisher(k2.get("C"), nn.get("C"), k2.get("B3"), nn.get("B3")), p2 = fisher(k2.get("C"), nn.get("C"), k2.get("Cp"), nn.get("Cp"));
            boolean ok = rate.apply("C") > rate.apply("B3") && rate.apply("C") > rate.apply("Cp") && p1 < 0.05 && p2 < 0.05;
            md.append(String.format(Locale.ROOT, "- **H-R5** (attribution : C meilleur que B2×3 et C′ avec p < 0,05) : **%s** [C %.2f, B2×3 %.2f (p=%.3f), C′ %.2f (p=%.3f)]\n", ok ? "SOUTENUE" : "NON SOUTENUE", rate.apply("C"), rate.apply("B3"), p1, rate.apply("Cp"), p2));
        }
        List<Double> vv = new ArrayList<>(), hh = new ArrayList<>();
        for (List<Row> l : rows.values()) for (Row r : l) { vv.add(r.val()); hh.add(r.hScore()); }
        double rho = SeedSelection.spearman(vv.stream().mapToDouble(x -> x).toArray(), hh.stream().mapToDouble(x -> x).toArray());
        md.append(String.format(Locale.ROOT, "- **H-R6** (Spearman validation structurelle ↔ score H ≥ 0,7, toutes graines de tous les bras) : **%s** [rho = %.2f, n = %d]\n", rho >= 0.7 ? "SOUTENUE" : "NON SOUTENUE", rho, vv.size()));
        // ------------------------------------------------------------------ intégration (INTEGRATION_PREREGISTRATION.md)
        for (String f : List.of("F1", "F2")) if (k2.containsKey(f)) md.append(String.format(Locale.ROOT, "- **H-%s** (taux SS2 ≥ 0,9) : **%s** [%s %d/%d]\n", f, rate.apply(f) >= 0.9 ? "SOUTENUE" : "NON SOUTENUE", f, k2.get(f), nn.get(f)));
        {
            String best = null; double br = -1;
            for (String k : List.of("D", "Cp", "F1", "F2")) if (k2.containsKey(k)) { double v = rate.apply(k); if (v > br + 1e-12) { br = v; best = k; } }
            if (best != null) md.append(String.format(Locale.ROOT, "- **H-F3** (recette recommandée = taux SS2 le plus élevé, à égalité le moins coûteux ; ordre de coût D < F2 < Cp < F1) : **%s** [taux %.2f]%s\n", best, br, br < 0.9 ? " ; aucun bras n'atteint 0,9 : la recommandation reste D (0,80) avec la défaillance NO_COMPUTE connue" : ""));
        }
        // ------------------------------------------------------------------ calcul
        md.append("\n## Coût d'entraînement\n\n| bras | sessions | époques | secondes moyennes (fils parallèles, horloge murale) |\n|---|---|---|---|\n");
        for (Map.Entry<String, RelBenchmark.Arm> e : RelBenchmark.ARMS.entrySet()) {
            double s = 0; int n = 0; Object ses = "?", ep = "?";
            for (long sd : seeds) { File f = RelBenchmark.trainMeta(e.getValue().label(), sd); if (f.exists()) { Map<String, Object> m = om.readValue(f, new TypeReference<LinkedHashMap<String, Object>>() { }); s += ((Number) m.get("train_seconds")).doubleValue(); n++; ses = m.get("sessions"); ep = m.get("epochs"); } }
            if (n > 0) md.append(String.format(Locale.ROOT, "| %s | %s | %s | %.0f |\n", e.getKey(), ses, ep, s / n));
        }
        // ------------------------------------------------------------------ robustesse
        md.append("\n## Graines SS2 : robustesse (identifiants inédits, topologies inédites, contrefactuels)\n\n| bras | graine | arrêt exact G-2..G-9 NEWID | TOPO | NEWID_TOPO | permutation des relations : suit la nouvelle structure | rename : même décision | ajout de concepts sans relation : même décision | relation supprimée : arrêt |\n|---|---|---|---|---|---|---|---|---|\n");
        for (List<Row> l : rows.values()) for (Row r : l) if (r.ss2()) {
            File f = RelBenchmark.robustFile(RelBenchmark.ARMS.get(r.arm()).label(), r.seed());
            if (!f.exists()) { md.append("| " + r.arm() + " | " + r.seed() + " | (non évalué) |||||||\n"); continue; }
            Map<String, Double> m = om.readValue(f, new TypeReference<LinkedHashMap<String, Double>>() { });
            StringBuilder c = new StringBuilder("| " + r.arm() + " | " + r.seed() + " |");
            for (String cond : List.of("NEWID", "TOPO", "NEWID_TOPO")) c.append(String.format(Locale.ROOT, " %.2f / %.2f |", wm(m, cond, "PHYS", G2, "stopExact"), wm(m, cond, "TEMP_NATIVE", G2, "stopExact")));
            for (String cf : List.of("cf.perm.followNew", "cf.rename.agree", "cf.add.agree", "cf.remove.stop")) c.append(String.format(Locale.ROOT, " %.2f / %.2f |", wm(m, "STD", "PHYS", List.of("G-3"), cf), wm(m, "STD", "TEMP_NATIVE", List.of("G-3"), cf)));
            md.append(c).append("\n");
        }
        File out = new File("experiments/focus/RELATIONAL_RELIABILITY_RESULTS.md");
        Files.writeString(out.toPath(), md.toString());
        System.out.println(md);
    }
}
