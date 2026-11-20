package fr.rcrn.diagnostics;

import fr.rcrn.graph.*;
import fr.rcrn.concept.Concept;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.File;
import java.nio.file.Files;
import java.util.*;
import java.util.function.ToDoubleFunction;

/**
 * DIAGNOSTIC de la décision CONTINUER / TERMINER (aucun entraînement ; modèles déjà entraînés, lecture seule).
 *   eval  VARIANTE GRAINE [dom,dom]   : ablations à l'inférence + sondes contrefactuelles -> experiments/focus/stop_diag/VARIANTE_seedN.json
 *   report V1,V2,...                  : tableaux agrégés (moyenne et min-max sur les graines)
 * Les crochets de diagnostic de CestReasoner (diagSkill, diagSkillPending, diagOnResult) sont inactifs par défaut.
 */
public final class StopDiagnostics {
    static final String MODELS = System.getProperty("models.dir", "/home/eric/git/deepnet/experiments/models");
    static final File OUT = new File("experiments/focus/stop_diag");
    static final List<String> DATASETS = List.of("S-1", "S-2", "S-3", "S-4", "S-5", "S-6", "S-7", "S-8", "CF-4");
    /** Conditions : nom -> (blocs annulés pour la décision de compétence, comptage de remplacement). */
    static final List<String> CONDITIONS = List.of("base", "zMix", "goal", "zMix+goal", "pooled", "content", "summary", "summaryIn", "onlySummary", "onlyContent", "all", "oracleReach");

    static File modelFile(String variant, long seed) {
        return new File(MODELS, "transfer_" + variant + "_" + (variant.equals("Z2RW") ? "main" : "physical") + "_seed" + seed + ".json");
    }

    // ------------------------------------------------------------------------------------------------- outils sur le graphe
    static boolean isResult(Concept c) { return c.provenance != null && "SKILL_RESULT".equals(c.provenance.operation()); }

    static boolean consumed(ConceptGraph g, String id) {
        for (String s : g.sources(id, RelationType.DERIVED_FROM)) if (isResult(g.get(s))) return true;
        return false;
    }

    /** Un modificateur est « atteignable » si, en suivant ses arêtes AFTER (éventuellement via des nœuds consommés), on atteint un accumulateur non consommé (arête ABOUT depuis l'objectif). */
    static boolean reaches(ConceptGraph g, String start) {
        Deque<String> q = new ArrayDeque<>(g.targets(start, RelationType.AFTER));
        Set<String> seen = new HashSet<>(q);
        seen.add(start);
        while (!q.isEmpty()) {
            String y = q.poll();
            if (!consumed(g, y) && g.hasRelation("G", y, RelationType.ABOUT)) return true;
            for (String z : g.targets(y, RelationType.AFTER)) if (seen.add(z)) q.add(z);
        }
        return false;
    }

    /** Comptage « oracle » : seuls les modificateurs en attente ATTEIGNABLES depuis l'accumulateur par AFTER (au lieu du comptage global). */
    static final ToDoubleFunction<ConceptGraph> REACH_PENDING = g -> {
        int n = 0;
        for (Concept c : g.concepts()) {
            if (!c.id.startsWith("F") || consumed(g, c.id)) continue;
            if (g.targets(c.id, RelationType.AFTER).isEmpty()) continue;
            if (reaches(g, c.id)) n++;
        }
        return n;
    };

    static void configure(CestReasoner rr, String cond) {
        rr.diagSkill = Set.of();
        rr.diagSkillPending = null;
        switch (cond) {
            case "base" -> { }
            case "zMix" -> rr.diagSkill = Set.of("zMix");
            case "goal" -> rr.diagSkill = Set.of("goal");
            case "zMix+goal" -> rr.diagSkill = Set.of("zMix", "goal");
            case "pooled" -> rr.diagSkill = Set.of("pooled");
            case "content" -> rr.diagSkill = Set.of("content");
            case "summary" -> rr.diagSkill = Set.of("summary");
            case "summaryIn" -> rr.diagSkill = Set.of("summaryIn");
            case "onlySummary" -> rr.diagSkill = Set.of("zMix", "goal", "content");
            case "onlyContent" -> rr.diagSkill = Set.of("zMix", "goal", "summary");
            case "all" -> rr.diagSkill = Set.of("zMix", "goal", "pooled");
            case "oracleReach" -> rr.diagSkillPending = REACH_PENDING;
            default -> throw new IllegalArgumentException(cond);
        }
    }

    // ---------------------------------------------------------------------------------------------------- ablations sur les jeux réservés
    static void ablations(CestReasoner rr, Map<String, List<CestScenario>> tests, CestGenerator.Dom dom, Map<String, Double> out) {
        for (String ds : DATASETS) {
            List<CestScenario> eps = new ArrayList<>();
            if (ds.equals("CF-4")) { for (CestScenario sc : tests.get("CF|" + dom)) { CestScenario c = Counterfactuals.removeRelation(sc, 1); if (c != null) eps.add(c); } }
            else eps = tests.get("S|" + dom + "|" + ds);
            for (String cond : CONDITIONS) {
                configure(rr, cond);
                ChainEval.Agg a = new ChainEval.Agg();
                for (CestScenario sc : eps) {
                    ChainEval.episode(rr, sc, (k, v) -> { if (k.equals("premature") || k.equals("unneeded") || k.equals("e2e") || k.equals("ptrErr") || k.equals("A") || k.equals("B")) a.add(k, v); });
                    Tape.reset();
                    CestReasoner.Episode tf = rr.run(sc, null, CestReasoner.Mode.TF, false);
                    for (CestReasoner.StepTrace st : tf.steps) {
                        boolean compute = ChainEval.computeStep(st.skillGold);
                        boolean ok = ChainEval.computeStep(st.skillPred) == compute;
                        a.add(compute ? "contOk" : "stopOk", ok ? 1 : 0);
                        a.add(compute ? "pContAtCompute" : "pContAtStop", st.pContinue);
                    }
                }
                Tape.reset();
                String p = "abl." + dom + "." + ds + "." + cond + ".";
                for (String k : List.of("premature", "unneeded", "e2e", "ptrErr", "contOk", "stopOk", "pContAtCompute", "pContAtStop", "A", "B")) out.put(p + k, a.mean(k));
            }
        }
        configure(rr, "base");
    }

    // --------------------------------------------------------------------------------------------------------------------- sondes
    static final int PER_CELL = 100;

    static void cell(CestReasoner rr, CestGenerator.Dom dom, int r, StopProbes.Kind kind, int n, String cond, Map<String, Double> out, List<double[]> fit) {
        configure(rr, cond);
        ChainEval.Agg a = new ChainEval.Agg();
        for (int i = 0; i < PER_CELL; i++) {
            StopProbes.Probe pr = StopProbes.build(dom, r, kind, n, 7_000_000L + i * 7919L + dom.ordinal());
            rr.diagOnResult = pr.hook;
            Tape.reset();
            CestReasoner.Episode tf = rr.run(pr.sc, null, CestReasoner.Mode.TF, false);
            CestReasoner.StepTrace st = tf.steps.get(pr.decisionStep);
            double p = st.pContinue;
            boolean cont = ChainEval.computeStep(st.skillPred);
            a.add("pCont", p);
            a.add("pending", pr.pendingGlobal);
            a.add("reach", pr.reachable);
            a.add("contRate", cont ? 1 : 0);
            a.add("decOk", cont == pr.expectContinue ? 1 : 0);
            double lg = st.contLogit;
            a.add("logit", lg);
            if (fit != null) fit.add(new double[] { lg, r, pr.pendingGlobal - r, pr.pendingGlobal });
            Tape.reset();
            ChainEval.episode(rr, pr.sc, (k, v) -> { if (k.equals("premature") || k.equals("unneeded") || k.equals("e2e")) a.add("free." + k, v); });
        }
        rr.diagOnResult = null;
        configure(rr, "base");
        Tape.reset();
        String p = "probe." + dom + "." + cond + ".r" + r + "." + kind + ".n" + n + ".";
        for (String k : List.of("pending", "reach", "pCont", "contRate", "decOk", "logit", "free.premature", "free.unneeded", "free.e2e")) out.put(p + k, a.mean(k));
    }

    /** Moindres carrés ordinaires : y = c0 + c1 x1 + c2 x2 (+ R²). */
    static double[] ols(List<double[]> d, int i1, int i2) {
        double[][] A = new double[3][4];
        for (double[] row : d) {
            double[] x = { 1, row[i1], row[i2] };
            for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) A[i][j] += x[i] * x[j]; A[i][3] += x[i] * row[0]; }
        }
        for (int i = 0; i < 3; i++) {
            int piv = i;
            for (int k = i + 1; k < 3; k++) if (Math.abs(A[k][i]) > Math.abs(A[piv][i])) piv = k;
            double[] t = A[i]; A[i] = A[piv]; A[piv] = t;
            for (int k = 0; k < 3; k++) if (k != i) { double f = A[k][i] / A[i][i]; for (int j = i; j < 4; j++) A[k][j] -= f * A[i][j]; }
        }
        double[] c = { A[0][3] / A[0][0], A[1][3] / A[1][1], A[2][3] / A[2][2] };
        double mean = 0, ssT = 0, ssR = 0;
        for (double[] row : d) mean += row[0];
        mean /= d.size();
        for (double[] row : d) { double pred = c[0] + c[1] * row[i1] + c[2] * row[i2]; ssT += (row[0] - mean) * (row[0] - mean); ssR += (row[0] - pred) * (row[0] - pred); }
        return new double[] { c[0], c[1], c[2], ssT == 0 ? Double.NaN : 1 - ssR / ssT };
    }

    static void probes(CestReasoner rr, CestGenerator.Dom dom, Map<String, Double> out) {
        for (String cond : List.of("base", "oracleReach")) {
            // une seule modification (n = 1) de chaque type, au point où il ne reste aucun modificateur pertinent (r = 0) puis un seul (r = 1)
            for (int r : new int[] { 0, 1 }) for (StopProbes.Kind k : StopProbes.Kind.values()) {
                if (k == StopProbes.Kind.NONE) cell(rr, dom, r, k, 0, cond, out, null);
                else cell(rr, dom, r, k, k == StopProbes.Kind.CYCLE ? 2 : 1, cond, out, null);
            }
            // nombre de modificateurs restants à pertinence fixée : concurrents 0..3 à r = 0
            for (StopProbes.Kind k : List.of(StopProbes.Kind.COMPETING, StopProbes.Kind.ISOLATED, StopProbes.Kind.DIST2_ACC, StopProbes.Kind.PLAIN)) for (int n = 2; n <= 3; n++) cell(rr, dom, 0, k, n, cond, out, null);
            // plan factoriel pertinents (r = 0..3) x concurrents (n = 0..3), ajusté par régression logistique-linéaire sur le logit de P(CONTINUER)
            List<double[]> fit = new ArrayList<>();
            for (int r = 0; r <= 3; r++) for (int n = 0; n <= 3; n++) cell(rr, dom, r, n == 0 ? StopProbes.Kind.NONE : StopProbes.Kind.COMPETING, n, cond, out, fit);
            double[] c = ols(fit, 1, 2);
            String p = "fit." + dom + "." + cond + ".";
            out.put(p + "intercept", c[0]); out.put(p + "perRelevant", c[1]); out.put(p + "perCompeting", c[2]); out.put(p + "R2", c[3]);
            // idem sur les sondes isolées (aucune arête AFTER : non comptées) : n modificateurs sans relation
            List<double[]> fit2 = new ArrayList<>();
            for (int r = 0; r <= 3; r++) for (int n = 0; n <= 3; n++) cell(rr, dom, r, n == 0 ? StopProbes.Kind.NONE : StopProbes.Kind.ISOLATED, n, cond, out, fit2);
            double[] c2 = ols(fit2, 1, 2);
            out.put(p + "iso.perRelevant", c2[1]); out.put(p + "iso.perIsolated", c2[2]); out.put(p + "iso.R2", c2[3]);
        }
    }

    static void eval(String variant, long seed, List<CestGenerator.Dom> doms) throws Exception {
        CestModel m = CestModelSerializer.load(modelFile(variant, seed));
        CestReasoner rr = new CestReasoner(m);
        Map<String, List<CestScenario>> tests = RecursiveTests.build();
        Map<String, Double> out = new LinkedHashMap<>();
        for (CestGenerator.Dom d : doms) { ablations(rr, tests, d, out); probes(rr, d, out); }
        OUT.mkdirs();
        new ObjectMapper().writerWithDefaultPrettyPrinter().writeValue(new File(OUT, variant + "_seed" + seed + "_" + String.join("-", doms.stream().map(Enum::name).toList()) + ".json"), out);
        System.out.println("écrit " + variant + " seed " + seed + " (" + out.size() + " mesures)");
    }

    // --------------------------------------------------------------------------------------------------------------------- rapport
    @SuppressWarnings("unchecked")
    static Map<String, Double> load(String v, long s) throws Exception {
        File[] fs = OUT.listFiles((d, n) -> n.startsWith(v + "_seed" + s + "_") && n.endsWith(".json"));
        if (fs == null || fs.length == 0) return null;
        Map<String, Double> out = new LinkedHashMap<>();
        for (File f : fs) {
          Map<String, Object> raw = new ObjectMapper().readValue(Files.readString(f.toPath()), Map.class);
          for (Map.Entry<String, Object> e : raw.entrySet()) out.put(e.getKey(), e.getValue() instanceof Number n ? n.doubleValue() : Double.parseDouble(e.getValue().toString()));
        }
        return out;
    }

    static String cellOf(List<Map<String, Double>> rs, String key, boolean pct) {
        double lo = Double.MAX_VALUE, hi = -Double.MAX_VALUE, sum = 0;
        int n = 0;
        for (Map<String, Double> r : rs) { Double v = r.get(key); if (v == null || v.isNaN()) continue; lo = Math.min(lo, v); hi = Math.max(hi, v); sum += v; n++; }
        if (n == 0) return "n/a";
        return pct ? String.format(Locale.ROOT, "%.0f%% (%.0f–%.0f)", 100 * sum / n, 100 * lo, 100 * hi) : String.format(Locale.ROOT, "%.2f (%.2f–%.2f)", sum / n, lo, hi);
    }

    static void report(List<String> variants, List<CestGenerator.Dom> doms) throws Exception {
        StringBuilder md = new StringBuilder("# Tableaux bruts de la décision CONTINUER / TERMINER (généré par StopDiagnostics report)\n\nChaque cellule : moyenne sur les graines disponibles (min–max entre graines). Aucune valeur n'est calculée hors des exécutions réelles.\n");
        for (String v : variants) {
            List<Map<String, Double>> rs = new ArrayList<>();
            StringBuilder seeds = new StringBuilder();
            for (long s = 1; s <= 3; s++) { Map<String, Double> r = load(v, s); if (r != null) { rs.add(r); seeds.append(s).append(' '); } }
            if (rs.isEmpty()) continue;
            md.append("\n## ").append(v).append(" (graines : ").append(seeds.toString().trim()).append(")\n");
            for (CestGenerator.Dom d : doms) {
                md.append("\n### ").append(v).append(" / ").append(d).append(" — ablations de la décision de compétence : continuation inutile (e2e entre parenthèses ; arrêt prématuré en dessous)\n\n| condition |");
                for (String ds : DATASETS) md.append(' ').append(ds).append(" |");
                md.append("\n|---|").append("---|".repeat(DATASETS.size())).append("\n");
                for (String c : CONDITIONS) {
                    md.append("| ").append(c).append(" |");
                    for (String ds : DATASETS) {
                        String p = "abl." + d + "." + ds + "." + c + ".";
                        md.append(' ').append(cellOf(rs, p + "unneeded", true)).append(" (e2e ").append(cellOf(rs, p + "e2e", true)).append("; prém. ").append(cellOf(rs, p + "premature", true)).append(") |");
                    }
                    md.append("\n");
                }
                md.append("\nForçage (TF) : taux de décision correcte à l'arrêt (stopOk) / à une étape de calcul (contOk), P(CONTINUER) moyenne aux étapes d'arrêt de référence.\n\n| condition |");
                for (String ds : DATASETS) md.append(' ').append(ds).append(" |");
                md.append("\n|---|").append("---|".repeat(DATASETS.size())).append("\n");
                for (String c : CONDITIONS) {
                    md.append("| ").append(c).append(" |");
                    for (String ds : DATASETS) {
                        String p = "abl." + d + "." + ds + "." + c + ".";
                        md.append(" stop ").append(cellOf(rs, p + "stopOk", true)).append("; cont ").append(cellOf(rs, p + "contOk", true)).append("; P(cont|arrêt) ").append(cellOf(rs, p + "pContAtStop", false)).append(" |");
                    }
                    md.append("\n");
                }
                for (String cond : List.of("base", "oracleReach")) {
                    md.append("\n#### ").append(v).append(" / ").append(d).append(" — sondes (").append(cond).append(") au point de décision (étape 1, après la 1re opération)\n\n| r | type | n | en attente | P(CONTINUER) | décision correcte (TF) | libre : continuation inutile | libre : arrêt prématuré | libre : e2e |\n|---|---|---|---|---|---|---|---|---|\n");
                    List<String> keys = new ArrayList<>();
                    for (String k : rs.get(0).keySet()) if (k.startsWith("probe." + d + "." + cond + ".") && k.endsWith(".pCont") ) keys.add(k);
                    for (String k : keys) {
                        String base = k.substring(0, k.length() - "pCont".length());
                        String[] parts = k.substring(("probe." + d + "." + cond + ".").length()).split("\\.");
                        md.append("| ").append(parts[0]).append(" | ").append(parts[1]).append(" | ").append(parts[2].substring(1)).append(" | ")
                                .append(cellOf(rs, base + "pending", false)).append(" | ").append(cellOf(rs, base + "pCont", false)).append(" | ").append(cellOf(rs, base + "decOk", true)).append(" | ")
                                .append(cellOf(rs, base + "free.unneeded", true)).append(" | ").append(cellOf(rs, base + "free.premature", true)).append(" | ").append(cellOf(rs, base + "free.e2e", true)).append(" |\n");
                    }
                    String p = "fit." + d + "." + cond + ".";
                    md.append("\nRégression du logit de P(CONTINUER) (plan factoriel r = 0..3 × n = 0..3) : concurrents (chaîne concurrente, n en attente) : intercept ").append(cellOf(rs, p + "intercept", false))
                            .append(" ; par modificateur pertinent restant ").append(cellOf(rs, p + "perRelevant", false)).append(" ; par modificateur concurrent ").append(cellOf(rs, p + "perCompeting", false)).append(" ; R² ").append(cellOf(rs, p + "R2", false))
                            .append("\n\nIdem avec n modificateurs ISOLÉS (sans arête AFTER) : par pertinent ").append(cellOf(rs, p + "iso.perRelevant", false)).append(" ; par isolé ").append(cellOf(rs, p + "iso.perIsolated", false)).append(" ; R² ").append(cellOf(rs, p + "iso.R2", false)).append("\n");
                }
            }
        }
        Files.writeString(new File(OUT, "tables.md").toPath(), md.toString());
        System.out.println("écrit " + new File(OUT, "tables.md"));
    }

    public static void main(String[] a) throws Exception {
        List<CestGenerator.Dom> doms = new ArrayList<>();
        String domArg = a.length > 3 ? a[3] : "PHYS,TEMP_NATIVE";
        for (String s : domArg.split(",")) doms.add(CestGenerator.Dom.valueOf(s));
        if (a[0].equals("eval")) eval(a[1], Long.parseLong(a[2]), doms);
        else report(Arrays.asList(a[1].split(",")), doms);
    }
}
