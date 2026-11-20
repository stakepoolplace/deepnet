package fr.rcrn.diagnostics;

import fr.rcrn.evaluation.CestMetrics;
import fr.rcrn.evaluation.CestTraining;
import fr.rcrn.neural.*;
import fr.rcrn.world.cest.*;

import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.File;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.*;

/**
 * Comparaison PRÉ-ENREGISTRÉE (experiments/diagnostics/PREREGISTRATION.md) de l'évolution minimale de RCRN :
 * A, C (baselines déjà entraînées) contre A+SM, A+FI, A+FI+SM — même données, mêmes 24 epochs, n=500, graines 1-3.
 *   run physical : entraîne en régime PHYSICAL_ONLY et évalue le transfert étage par étage (S1..S4)
 *   run main     : entraîne en régime principal (non-régression, compositionnel)
 *   report       : tableau + verdict des critères P1..P4
 */
public final class TransferBenchmark {
    record Spec(String label, boolean factored, double mask) { }

    static final List<Spec> NEW = List.of(new Spec("A+SM", false, 0.3), new Spec("A+FI", true, 0.0), new Spec("A+FI+SM", true, 0.3));
    static final long[] SEEDS = { 1, 2, 3 };
    static final int N = 500, EPOCHS = 24;

    static File cache(String label, String regime, long seed) { return new File("experiments/runs/transfer/" + regime + "_" + label.replace("+", "_") + "_seed" + seed + ".json"); }

    static void putStages(Map<String, Double> m, String p, Stages s) {
        m.put(p + ".n", (double) s.episodes);
        m.put(p + ".argA", s.ptrA()); m.put(p + ".argB", s.ptrB()); m.put(p + ".structure", s.skill()); m.put(p + ".op", s.op());
        m.put(p + ".compute", s.compute()); m.put(p + ".free", s.free()); m.put(p + ".steps", s.stepCount());
    }

    static Map<String, List<CestScenario>> subsets(CestData data) {
        Map<String, List<CestScenario>> out = new LinkedHashMap<>();
        for (String k : List.of("S1", "S2", "S3", "S4")) out.put(k, new ArrayList<>());
        List<CestScenario> all = TransferDiagnostics.scen(data.tests.get("TEMPORAL_RELWORDS"));
        for (CestScenario sc : all) {
            int nm = 0;
            for (CestFact f : sc.facts) if (ScenarioSwap.isModifier(f)) nm++;
            boolean dist = nm > sc.depth;
            out.get(sc.depth == 1 ? (dist ? "S2" : "S1") : (dist ? "S4" : "S3")).add(sc);
        }
        out.put("ALL", all);
        return out;
    }

    /** Évalue un modèle PHYSICAL_ONLY : étages sur tous les sous-ensembles + contrôles. */
    static Map<String, Double> evalPhysical(CestModel m, CestData data) {
        Map<String, Double> r = new LinkedHashMap<>();
        for (Map.Entry<String, List<CestScenario>> e : subsets(data).entrySet()) putStages(r, e.getKey(), Stages.run(m, e.getValue(), Set.of()));
        List<CestScenario> phys = TransferDiagnostics.only(TransferDiagnostics.scen(data.tests.get("IID")), "EXPLICIT", "IMPLICIT_PHYS");
        putStages(r, "PHYS_IID", Stages.run(m, phys, Set.of()));
        List<CestScenario> physImpl = TransferDiagnostics.only(phys, "IMPLICIT_PHYS");
        putStages(r, "PHYS_WITH_TEMPORAL_TOKENS", Stages.run(m, ScenarioSwap.swapAll(physImpl, ScenarioSwap.FACTORS, false), Set.of()));
        putStages(r, "NO_COMPUTE", Stages.run(m, TransferDiagnostics.only(TransferDiagnostics.scen(data.tests.get("IID")), "NO_COMPUTE"), Set.of()));
        putStages(r, "CONTROL_LOOKUP", Stages.run(m, TransferDiagnostics.scen(data.tests.get("CONTROL_LOOKUP")), Set.of()));
        r.put("params", (double) m.parameterCount());
        return r;
    }

    static Map<String, Double> evalMain(CestModel m, CestData data) {
        Map<String, Double> r = new LinkedHashMap<>();
        for (String t : List.of("IID", "NEW_SURFACE", "COMPOSITIONAL", "CONTROL_LOOKUP", "CONTROL_COMPUTE")) r.put(t + ".free", CestMetrics.evaluate(m, data.tests.get(t), true, false).endToEnd());
        putStages(r, "COMPOSITIONAL", Stages.run(m, TransferDiagnostics.scen(data.tests.get("COMPOSITIONAL")), Set.of()));
        r.put("params", (double) m.parameterCount());
        return r;
    }

    static Map<String, Double> runOne(Spec sp, String regime, long seed) throws Exception {
        ObjectMapper om = new ObjectMapper();
        File f = cache(sp.label(), regime, seed);
        if (f.exists()) return om.readValue(f, new com.fasterxml.jackson.core.type.TypeReference<LinkedHashMap<String, Double>>() { });
        CestConfig cfg = new CestConfig();
        cfg.variant = CestConfig.Variant.A_INITIAL;
        cfg.seed = seed;
        cfg.factored = sp.factored();
        cfg.slotMask = sp.mask();
        CestModel m = new CestModel(cfg);
        CestData.Regime rg = regime.equals("physical") ? CestData.Regime.PHYSICAL_ONLY : CestData.Regime.MAIN;
        CestData data = new CestData(seed, N, rg);
        long t0 = System.nanoTime();
        CestTraining.train(m, data, EPOCHS, true, null);
        CestModelSerializer.save(m, new File("experiments/models/transfer_" + sp.label().replace("+", "_") + "_" + regime + "_seed" + seed + ".json"));
        Map<String, Double> r = regime.equals("physical") ? evalPhysical(m, data) : evalMain(m, data);
        r.put("train_seconds", (System.nanoTime() - t0) / 1e9);
        f.getParentFile().mkdirs();
        om.writeValue(f, r);
        System.out.println("terminé " + sp.label() + " " + regime + " graine " + seed);
        return r;
    }

    public static void main(String[] args) throws Exception {
        String task = args[0];
        if (task.equals("report")) { report(); return; }
        String regime = task.equals("physical") ? "physical" : "main";
        ExecutorService ex = Executors.newFixedThreadPool(8);
        List<Future<?>> fs = new ArrayList<>();
        for (Spec sp : NEW) for (long seed : SEEDS) fs.add(ex.submit(() -> runOne(sp, regime, seed)));
        for (Future<?> f : fs) f.get();
        ex.shutdown();
    }

    // ------------------------------------------------------------------------------------------------ rapport
    static List<Map<String, Double>> baseline(String label, long[] seeds) throws Exception {
        List<Map<String, Double>> out = new ArrayList<>();
        CestConfig.Variant v = label.equals("A") ? CestConfig.Variant.A_INITIAL : CestConfig.Variant.C_EMERGENT;
        for (long s : seeds) out.add(evalPhysical(CestModelSerializer.load(new File("experiments/models/strict_" + v + "_seed" + s + ".json")), new CestData(s, N, CestData.Regime.PHYSICAL_ONLY)));
        return out;
    }

    static List<Map<String, Double>> loadRuns(String label, String regime) throws Exception {
        List<Map<String, Double>> out = new ArrayList<>();
        ObjectMapper om = new ObjectMapper();
        for (long s : SEEDS) out.add(om.readValue(cache(label, regime, s), new com.fasterxml.jackson.core.type.TypeReference<LinkedHashMap<String, Double>>() { }));
        return out;
    }

    static double mean(List<Map<String, Double>> rs, String k) { double s = 0; for (Map<String, Double> r : rs) s += r.get(k); return s / rs.size(); }

    static String cell(List<Map<String, Double>> rs, String k) {
        double mn = 9, mx = -9, s = 0;
        for (Map<String, Double> r : rs) { double v = r.get(k); mn = Math.min(mn, v); mx = Math.max(mx, v); s += v; }
        return String.format(Locale.ROOT, "%.0f (%.0f–%.0f)", 100 * s / rs.size(), 100 * mn, 100 * mx);
    }

    static void report() throws Exception {
        Map<String, List<Map<String, Double>>> res = new LinkedHashMap<>();
        res.put("A", baseline("A", SEEDS));
        res.put("C", baseline("C", SEEDS));
        for (Spec sp : NEW) res.put(sp.label(), loadRuns(sp.label(), "physical"));
        StringBuilder md = new StringBuilder("# Évolution minimale de RCRN : résultats (critères pré-enregistrés)\n\nRégime physique seul, 3 graines, mêmes données/budget (24 epochs, n=500). Cellules : % moyen (min–max). Jeux de test d'origine inchangés.\n\n");
        md.append("## Étages sur S1 (chaîne de 1, sans distracteur modificateur — critère principal)\n\n| modèle | paramètres | argument A | argument B | structure | opération | calcul | bout-en-bout |\n|---|---|---|---|---|---|---|---|\n");
        for (Map.Entry<String, List<Map<String, Double>>> e : res.entrySet())
            md.append(String.format(Locale.ROOT, "| %s | %.0f | %s | %s | %s | %s | %s | %s |\n", e.getKey(), e.getValue().get(0).get("params"), cell(e.getValue(), "S1.argA"), cell(e.getValue(), "S1.argB"), cell(e.getValue(), "S1.structure"), cell(e.getValue(), "S1.op"), cell(e.getValue(), "S1.compute"), cell(e.getValue(), "S1.free")));
        for (String sub : List.of("S2", "S3", "S4", "ALL")) {
            md.append("\n## Bout-en-bout et étages sur ").append(sub).append(sub.equals("ALL") ? " (TEMPORAL_RELWORDS complet, métrique d'origine)" : "").append("\n\n| modèle | argument A | argument B | structure | opération | bout-en-bout |\n|---|---|---|---|---|---|\n");
            for (Map.Entry<String, List<Map<String, Double>>> e : res.entrySet())
                md.append(String.format("| %s | %s | %s | %s | %s | %s |\n", e.getKey(), cell(e.getValue(), sub + ".argA"), cell(e.getValue(), sub + ".argB"), cell(e.getValue(), sub + ".structure"), cell(e.getValue(), sub + ".op"), cell(e.getValue(), sub + ".free")));
        }
        md.append("\n## Contrôles (non-régression, anti-raccourci)\n\n| modèle | physique IID (bout-en-bout) | NO_COMPUTE | CONTROL_LOOKUP | physique AVEC jetons temporels (sens inverse) |\n|---|---|---|---|---|\n");
        for (Map.Entry<String, List<Map<String, Double>>> e : res.entrySet())
            md.append(String.format("| %s | %s | %s | %s | %s |\n", e.getKey(), cell(e.getValue(), "PHYS_IID.free"), cell(e.getValue(), "NO_COMPUTE.free"), cell(e.getValue(), "CONTROL_LOOKUP.free"), cell(e.getValue(), "PHYS_WITH_TEMPORAL_TOKENS.free")));

        // verdicts pré-enregistrés
        md.append("\n## Verdict des critères pré-enregistrés\n\n");
        double bestBase = Math.max(mean(res.get("A"), "S1.free"), mean(res.get("C"), "S1.free"));
        for (Spec sp : NEW) {
            List<Map<String, Double>> r = res.get(sp.label());
            double s1 = mean(r, "S1.free");
            boolean p1 = s1 >= 0.60 && s1 >= bestBase + 0.40;
            boolean p2 = mean(r, "S1.argA") >= 0.90 && mean(r, "S1.argB") >= 0.90 && mean(r, "S1.structure") >= 0.90 && mean(r, "S1.op") >= 0.90 && mean(r, "S1.compute") >= 0.999;
            boolean p3 = mean(r, "PHYS_IID.free") >= 0.97;
            md.append(String.format(Locale.ROOT, "- **%s** : P1 (S1 ≥ 0,60 et ≥ meilleure baseline %.2f + 0,40) %s [S1 = %.2f] ; P2 (étages ≥ 0,90) %s ; P3 (IID physique ≥ 0,97) %s [%.2f]\n", sp.label(), bestBase, p1 ? "SATISFAIT" : "NON SATISFAIT", s1, p2 ? "SATISFAIT" : "NON SATISFAIT", p3 ? "SATISFAIT" : "NON SATISFAIT", mean(r, "PHYS_IID.free")));
        }
        double sa = mean(res.get("A"), "S1.free"), sm = mean(res.get("A+SM"), "S1.free"), fi = mean(res.get("A+FI"), "S1.free"), both = mean(res.get("A+FI+SM"), "S1.free");
        md.append(String.format(Locale.ROOT, "- **P4 attribution** : SM %+.2f (%s) ; FI %+.2f (%s) ; synergie %+.2f (%s) (seuil 0,10 chacun)\n", sm - sa, sm - sa >= 0.10 ? "contribue" : "ne contribue pas", fi - sa, fi - sa >= 0.10 ? "contribue" : "ne contribue pas", both - Math.max(sm, fi), both - Math.max(sm, fi) >= 0.10 ? "synergie" : "pas de synergie"));
        // non-régression en régime principal (baselines A, C : benchmark CEST déjà exécuté, mêmes graines/données/budget)
        md.append("\n## Non-régression en régime principal (jeux de test d'origine, bout-en-bout libre, %)\n\n| modèle | IID | NEW_SURFACE | COMPOSITIONAL (critère CEST-15 = 50) | CONTROL_LOOKUP | CONTROL_COMPUTE |\n|---|---|---|---|---|---|\n");
        ObjectMapper om = new ObjectMapper();
        for (String v : List.of("A_INITIAL", "C_EMERGENT")) {
            List<Map<String, Double>> rs = new ArrayList<>();
            for (long sd : SEEDS) {
                com.fasterxml.jackson.databind.JsonNode n = om.readTree(new File("experiments/runs/cest/MAIN_" + v + "_seed" + sd + "_n500_e24.json")).get("m");
                Map<String, Double> r = new LinkedHashMap<>();
                for (String t : List.of("IID", "NEW_SURFACE", "COMPOSITIONAL", "CONTROL_LOOKUP", "CONTROL_COMPUTE")) r.put(t + ".free", n.get(t + ".end_to_end").asDouble());
                rs.add(r);
            }
            md.append(String.format("| %s | %s | %s | %s | %s | %s |\n", v.substring(0, 1), cell(rs, "IID.free"), cell(rs, "NEW_SURFACE.free"), cell(rs, "COMPOSITIONAL.free"), cell(rs, "CONTROL_LOOKUP.free"), cell(rs, "CONTROL_COMPUTE.free")));
        }
        for (Spec sp : NEW) {
            List<Map<String, Double>> rs = loadRuns(sp.label(), "main");
            md.append(String.format("| %s | %s | %s | %s | %s | %s |\n", sp.label(), cell(rs, "IID.free"), cell(rs, "NEW_SURFACE.free"), cell(rs, "COMPOSITIONAL.free"), cell(rs, "CONTROL_LOOKUP.free"), cell(rs, "CONTROL_COMPUTE.free")));
        }
        for (Spec sp : NEW) md.append(String.format(Locale.ROOT, "- P3 régime principal, %s : IID ≥ 0,97 → %s [%.3f]\n", sp.label(), mean(loadRuns(sp.label(), "main"), "IID.free") >= 0.97 ? "SATISFAIT" : "NON SATISFAIT", mean(loadRuns(sp.label(), "main"), "IID.free")));
        Files.writeString(new File("experiments/diagnostics/evolution_results.md").toPath(), md.toString());
        System.out.println(md);
    }
}
