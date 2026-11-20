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
    record Spec(String label, boolean factored, double mask, boolean zoom, boolean emergence, boolean memory, double nameDropout, boolean recursive, boolean activeSet, boolean structure, boolean vector, boolean goalAttention, boolean jointStop, double relEps, double focusEps, boolean reachCount) {
        Spec(String label, boolean factored, double mask, boolean zoom, boolean emergence, boolean memory, double nameDropout, boolean recursive, boolean activeSet, boolean structure, boolean vector) { this(label, factored, mask, zoom, emergence, memory, nameDropout, recursive, activeSet, structure, vector, false, false, 1e-3, 1e-3, false); }
        Spec(String label, boolean factored, double mask, boolean zoom, boolean emergence, boolean memory, double nameDropout, boolean recursive, boolean activeSet, boolean structure, boolean vector, boolean goalAttention, boolean jointStop) { this(label, factored, mask, zoom, emergence, memory, nameDropout, recursive, activeSet, structure, vector, goalAttention, jointStop, 1e-3, 1e-3, false); }
        Spec(String label, boolean factored, double mask) { this(label, factored, mask, false, false, false, 0.0, false, false, true, false, false, false, 1e-3, 1e-3, false); }
        Spec(String label, boolean factored, double mask, boolean zoom, boolean emergence, boolean memory, double nameDropout) { this(label, factored, mask, zoom, emergence, memory, nameDropout, false, false, true, false, false, false, 1e-3, 1e-3, false); }
        Spec(String label, boolean factored, double mask, boolean zoom, boolean emergence, boolean memory, double nameDropout, boolean recursive) { this(label, factored, mask, zoom, emergence, memory, nameDropout, recursive, false, true, false, false, false, 1e-3, 1e-3, false); }
        Spec(String label, boolean factored, double mask, boolean zoom, boolean emergence, boolean memory, double nameDropout, boolean recursive, boolean activeSet) { this(label, factored, mask, zoom, emergence, memory, nameDropout, recursive, activeSet, true, false, false, false, 1e-3, 1e-3, false); }
    }

    static final List<Spec> NEW = List.of(new Spec("A+SM", false, 0.3), new Spec("A+FI", true, 0.0), new Spec("A+FI+SM", true, 0.3));
    static final List<Spec> ZOOM = List.of(new Spec("Z0", false, 0, true, false, false, 0.5), new Spec("Z0-p0", false, 0, true, false, false, 0.0), new Spec("Z2", false, 0, true, true, true, 0.5));
    static final List<Spec> V3 = List.of(new Spec("Z0R", false, 0, true, false, false, 0.5, true), new Spec("Z2R", false, 0, true, true, true, 0.5, true));
    static final List<Spec> V4 = List.of(new Spec("Z0RW", false, 0, true, false, false, 0.5, true, true), new Spec("Z2RW", false, 0, true, true, true, 0.5, true, true));
    /** Amendement 6 : Z0RW entraîné avec des modificateurs distracteurs dans le corpus physique (suffixe -D du libellé). */
    static final List<Spec> DIST = List.of(new Spec("Z0RW-D", false, 0, true, false, false, 0.5, true, true));
    /** Protocole récursif : canaux de la pensée réifiée. B = ni structure ni vecteur ; C = les deux ; V = vecteur seul (A = Z0RW = structure seule, existante). */
    static final List<Spec> REIF = List.of(new Spec("Z0RW-N", false, 0, true, false, false, 0.5, true, true, false, false), new Spec("Z0RW-SV", false, 0, true, false, false, 0.5, true, true, true, true), new Spec("Z0RW-V", false, 0, true, false, false, 0.5, true, true, false, true));
    /** Sélection et arrêt conditionnés par l'objectif : B = attention conditionnée par l'objectif ; C = sélection conjointe NEXT/STOP ; D = B + C (pré-enregistrement GOAL_CONDITIONED_STOP). */
    static final Spec SPEC_B = new Spec("Z0RW-GA", false, 0, true, false, false, 0.5, true, true, true, false, true, false);
    static final Spec SPEC_C = new Spec("Z0RW-JS", false, 0, true, false, false, 0.5, true, true, true, false, false, true);
    static final Spec SPEC_D = new Spec("Z0RW-GAJS", false, 0, true, false, false, 0.5, true, true, true, false, true, true);
    static final List<Spec> GOAL_BC = List.of(SPEC_B, SPEC_C);
    static final List<Spec> GOAL_D = List.of(SPEC_D);
    /** Pertinence non compensable (pré-enregistrement GOAL_PRIOR) : B-H = lecture de l'objectif à a priori quasi dur ; B-HH = idem pour toutes les attentions ; O = plafond (compteur d'atteignabilité). */
    static final Spec SPEC_BH = new Spec("Z0RW-GAH", false, 0, true, false, false, 0.5, true, true, true, false, true, false, 1e-9, 1e-3, false);
    static final Spec SPEC_BHH = new Spec("Z0RW-GAHH", false, 0, true, false, false, 0.5, true, true, true, false, true, false, 1e-9, 1e-9, false);
    static final Spec SPEC_O = new Spec("Z0RW-RC", false, 0, true, false, false, 0.5, true, true, true, false, false, false, 1e-3, 1e-3, true);
    static final Spec SPEC_A = new Spec("Z0RW", false, 0, true, false, false, 0.5, true, true, true, false, false, false, 1e-3, 1e-3, false);
    static final List<Spec> PRIOR_NEW = List.of(SPEC_BH, SPEC_BHH, SPEC_O);
    static final List<Spec> PRIOR_BASE = List.of(SPEC_A, SPEC_B);
    /** Graines d'ENTRAÎNEMENT (propriété -Dseeds=1,2,... ; défaut 1,2,3). */
    static final long[] TRAIN_SEEDS = java.util.Arrays.stream(System.getProperty("seeds", "1,2,3").split(",")).mapToLong(x -> Long.parseLong(x.trim())).toArray();
    static String regimeOverride = null;
    static List<Spec> fixP() { List<Spec> l = new ArrayList<>(List.of(ZOOM.get(0), ZOOM.get(2))); l.addAll(V3); l.addAll(V4); return l; }
    static List<Spec> fixM() { List<Spec> l = new ArrayList<>(List.of(ZOOM.get(0), ZOOM.get(2))); l.addAll(V4); return l; }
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
        // jeu NATIVE (mots BEFORE_BY / AFTER_BY) et contrôles d'ontologie
        List<CestScenario> nat = TransferDiagnostics.scen(data.extraTests.get("TEMPORAL_NATIVE"));
        for (Map.Entry<String, fr.rcrn.world.cest.CestOntology> oe : Map.of("std", fr.rcrn.world.cest.CestOntology.standard(), "swapped", fr.rcrn.world.cest.CestOntology.build(true, false), "dropped", fr.rcrn.world.cest.CestOntology.build(false, true)).entrySet())
            putStages(r, "NATIVE_" + oe.getKey(), Stages.run(m, nat, Set.of(), oe.getValue()));
        r.put("params", (double) m.parameterCount());
        return r;
    }

    static Map<String, Double> evalMain(CestModel m, CestData data) {
        Map<String, Double> r = new LinkedHashMap<>();
        for (String t : List.of("IID", "NEW_SURFACE", "COMPOSITIONAL", "CONTROL_LOOKUP", "CONTROL_COMPUTE")) r.put(t + ".free", CestMetrics.evaluate(m, data.tests.get(t), true, false).endToEnd());
        putStages(r, "COMPOSITIONAL", Stages.run(m, TransferDiagnostics.scen(data.tests.get("COMPOSITIONAL")), Set.of()));
        CestMetrics.Result cv = CestMetrics.evaluate(m, data.tests.get("CONVENTION"), true, false);
        r.put("CONVENTION.reuse", cv.contextReuse());
        r.put("CONVENTION.reuse_no_memory", CestMetrics.evaluate(m, data.tests.get("CONVENTION"), false, false).contextReuse());
        r.put("IID.context_nodes", CestMetrics.evaluate(m, data.tests.get("IID"), true, false).contextNodes);
        r.put("params", (double) m.parameterCount());
        return r;
    }

    /** Configuration d'un Spec (extraite de runOne : réutilisée par RelBenchmark). */
    static CestConfig configOf(Spec sp, long seed) {
        CestConfig cfg = new CestConfig();
        cfg.variant = CestConfig.Variant.A_INITIAL;
        cfg.seed = seed;
        cfg.factored = sp.factored();
        cfg.slotMask = sp.mask();
        cfg.zoom = sp.zoom(); cfg.zoomEmergence = sp.emergence(); cfg.zoomMemory = sp.memory(); cfg.nameDropout = sp.nameDropout(); cfg.recursive = sp.recursive(); cfg.activeSet = sp.activeSet(); cfg.resultStructure = sp.structure(); cfg.resultVector = sp.vector(); cfg.goalAttention = sp.goalAttention(); cfg.jointStop = sp.jointStop(); cfg.relEps = sp.relEps(); cfg.focusEps = sp.focusEps(); cfg.reachCount = sp.reachCount();
        return cfg;
    }

    static Map<String, Double> runOne(Spec sp, String regime, long seed) throws Exception {
        ObjectMapper om = new ObjectMapper();
        File f = cache(sp.label(), regime, seed);
        if (f.exists()) return om.readValue(f, new com.fasterxml.jackson.core.type.TypeReference<LinkedHashMap<String, Double>>() { });
        CestConfig cfg = configOf(sp, seed);
        CestModel m = new CestModel(cfg);
        CestData.Regime rg = regime.equals("physical") ? (sp.label().endsWith("-D") ? CestData.Regime.PHYSICAL_ONLY_DISTRACTORS : CestData.Regime.PHYSICAL_ONLY) : CestData.Regime.MAIN;
        CestData data = new CestData(seed, N, rg);
        long t0 = System.nanoTime();
        CestTraining.train(m, data, EPOCHS, true, null);
        CestModelSerializer.save(m, new File("experiments/models/transfer_" + sp.label().replace("+", "_") + "_" + regime + "_seed" + seed + ".json"));
        Map<String, Double> r = regime.equals("physical") ? evalPhysical(m, data) : evalMain(m, data);
        if (sp.zoom()) {                                           // V3b : mêmes poids, jetons non familiers anonymisés au test
            m.cfg.unfamiliarAnon = true;
            Map<String, Double> u = regime.equals("physical") ? evalPhysical(m, data) : evalMain(m, data);
            m.cfg.unfamiliarAnon = false;
            for (Map.Entry<String, Double> e : u.entrySet()) r.put("U_" + e.getKey(), e.getValue());
        }
        r.put("train_seconds", (System.nanoTime() - t0) / 1e9);
        f.getParentFile().mkdirs();
        om.writeValue(f, r);
        System.out.println("terminé " + sp.label() + " " + regime + " graine " + seed);
        return r;
    }

    public static void main(String[] args) throws Exception {
        String task = args[0];
        if (task.equals("report")) { report(); return; }
        if (task.equals("zreport")) { zreport(); return; }
        if (task.equals("vreport")) { vreport(); return; }
        if (task.equals("zsmoke")) {                                   // mesure de vitesse uniquement (aucun résultat d'étude)
            CestConfig cfg = new CestConfig();
            cfg.variant = CestConfig.Variant.A_INITIAL; cfg.seed = 1; cfg.zoom = true; cfg.zoomEmergence = args.length > 1; cfg.zoomMemory = args.length > 1; cfg.nameDropout = 0.5;
            CestModel m = new CestModel(cfg);
            CestData data = new CestData(1, 60, CestData.Regime.PHYSICAL_ONLY);
            long t0 = System.nanoTime();
            CestTraining.train(m, data, 2, true, null);
            System.out.printf("params=%d ; 2 epochs n=60 : %.1f s ; inférence S1 : ", m.parameterCount(), (System.nanoTime() - t0) / 1e9);
            long t1 = System.nanoTime();
            Stages st = Stages.run(m, subsets(data).get("S1"), Set.of());
            System.out.printf("%.2f s pour %d épisodes%n", (System.nanoTime() - t1) / 1e9, st.episodes);
            return;
        }
        boolean z = task.startsWith("z");
        if (task.equals("dphysical")) { regimeOverride = "physical"; }
        if (task.equals("fphysical")) regimeOverride = "physical";
        if (task.equals("fmain")) regimeOverride = "main";
        String regime = task.endsWith("physical") ? "physical" : "main";
        System.out.println("TÂCHE " + task + " ; RÉGIME " + regime + " ; graines " + java.util.Arrays.toString(TRAIN_SEEDS));
        ExecutorService ex = Executors.newFixedThreadPool(8);
        List<Future<?>> fs = new ArrayList<>();
        for (Spec sp : (task.equals("pnewphysical") ? PRIOR_NEW : task.equals("pbasephysical") ? PRIOR_BASE : task.equals("gphysical") ? GOAL_BC : task.equals("g2physical") ? GOAL_D : task.equals("rphysical") ? REIF : task.equals("dphysical") ? DIST : task.equals("fphysical") ? fixP() : task.equals("fmain") ? fixM() : task.startsWith("w") ? V4 : task.startsWith("v") ? V3 : z ? ZOOM : NEW)) for (long seed : TRAIN_SEEDS) fs.add(ex.submit(() -> runOne(sp, regime, seed)));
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

    // ------------------------------------------------------------------------------------------------ rapport du moteur de zoom (E5, E6, E3c, E4c)
    static List<Map<String, Double>> baselineFile(String file, long[] seeds) throws Exception {
        List<Map<String, Double>> out = new ArrayList<>();
        for (long sd : seeds) out.add(evalPhysical(CestModelSerializer.load(new File(file.replace("%s", String.valueOf(sd)))), new CestData(sd, N, CestData.Regime.PHYSICAL_ONLY)));
        return out;
    }

    static void zreport() throws Exception {
        Map<String, List<Map<String, Double>>> res = new LinkedHashMap<>();
        res.put("A", baselineFile("experiments/models/strict_A_INITIAL_seed%s.json", SEEDS));
        res.put("C", baselineFile("experiments/models/strict_C_EMERGENT_seed%s.json", SEEDS));
        res.put("A+FI", baselineFile("experiments/models/transfer_A_FI_physical_seed%s.json", SEEDS));
        for (Spec sp : ZOOM) res.put(sp.label(), loadRuns(sp.label(), "physical"));
        StringBuilder md = new StringBuilder("# E5 — transfert physique → temporel avec le moteur de zoom (critères pré-enregistrés)\n\nRégime physique seul, 3 graines, 24 epochs, n = 500. Cellule : % moyen (min–max). Ontologie de fond fournie à tous les épisodes des variantes Z ; les baselines A, C, A+FI n'utilisent pas d'ontologie.\n\n");
        md.append("## Étages sur S1 de TEMPORAL_RELWORDS (jeu d'origine ; critère principal)\n\n| modèle | paramètres | argument A | argument B | structure | opération | calcul | bout-en-bout |\n|---|---|---|---|---|---|---|---|\n");
        for (Map.Entry<String, List<Map<String, Double>>> e : res.entrySet())
            md.append(String.format(Locale.ROOT, "| %s | %.0f | %s | %s | %s | %s | %s | %s |\n", e.getKey(), e.getValue().get(0).get("params"), cell(e.getValue(), "S1.argA"), cell(e.getValue(), "S1.argB"), cell(e.getValue(), "S1.structure"), cell(e.getValue(), "S1.op"), cell(e.getValue(), "S1.compute"), cell(e.getValue(), "S1.free")));
        md.append("\n## Bout-en-bout libre sur les autres sous-ensembles et le jeu complet\n\n| modèle | S2 | S3 | S4 | TEMPORAL_RELWORDS complet |\n|---|---|---|---|---|\n");
        for (Map.Entry<String, List<Map<String, Double>>> e : res.entrySet())
            md.append(String.format("| %s | %s | %s | %s | %s |\n", e.getKey(), cell(e.getValue(), "S2.free"), cell(e.getValue(), "S3.free"), cell(e.getValue(), "S4.free"), cell(e.getValue(), "ALL.free")));
        md.append("\n## P4 — la décision suit-elle le graphe ? TEMPORAL_NATIVE (mots BEFORE_BY / AFTER_BY ; jeu nouveau)\n\nPrécision de l'OPÉRATION (forçage) et bout-en-bout libre, selon l'ontologie fournie au moment du test. Les baselines n'utilisent pas l'ontologie : ces colonnes sont identiques pour elles.\n\n| modèle | opération, ontologie correcte | opération, ontologie PERMUTÉE | opération, ontologie SUPPRIMÉE (jetons temporels) | libre, correcte | libre, permutée | libre, supprimée |\n|---|---|---|---|---|---|---|\n");
        for (Map.Entry<String, List<Map<String, Double>>> e : res.entrySet())
            md.append(String.format("| %s | %s | %s | %s | %s | %s | %s |\n", e.getKey(), cell(e.getValue(), "NATIVE_std.op"), cell(e.getValue(), "NATIVE_swapped.op"), cell(e.getValue(), "NATIVE_dropped.op"), cell(e.getValue(), "NATIVE_std.free"), cell(e.getValue(), "NATIVE_swapped.free"), cell(e.getValue(), "NATIVE_dropped.free")));
        md.append("\n## Contrôles (non-régression, anti-raccourci)\n\n| modèle | physique IID | NO_COMPUTE | CONTROL_LOOKUP | physique AVEC jetons temporels |\n|---|---|---|---|---|\n");
        for (Map.Entry<String, List<Map<String, Double>>> e : res.entrySet())
            md.append(String.format("| %s | %s | %s | %s | %s |\n", e.getKey(), cell(e.getValue(), "PHYS_IID.free"), cell(e.getValue(), "NO_COMPUTE.free"), cell(e.getValue(), "CONTROL_LOOKUP.free"), cell(e.getValue(), "PHYS_WITH_TEMPORAL_TOKENS.free")));
        md.append("\n## Verdict des critères pré-enregistrés (E5)\n\n");
        double bestBase = Math.max(Math.max(mean(res.get("A"), "S1.free"), mean(res.get("C"), "S1.free")), mean(res.get("A+FI"), "S1.free"));
        for (Spec sp : ZOOM) {
            List<Map<String, Double>> r = res.get(sp.label());
            double s1 = mean(r, "S1.free");
            boolean p1 = s1 >= 0.60 && s1 >= bestBase + 0.40;
            boolean p2 = mean(r, "S1.argA") >= 0.90 && mean(r, "S1.argB") >= 0.90 && mean(r, "S1.structure") >= 0.90 && mean(r, "S1.op") >= 0.90 && mean(r, "S1.compute") >= 0.999;
            boolean p3 = mean(r, "PHYS_IID.free") >= 0.97;
            double okOp = mean(r, "NATIVE_std.op"), swOp = mean(r, "NATIVE_swapped.op");
            md.append(String.format(Locale.ROOT, "- **%s** : P1 (S1 ≥ 0,60 et ≥ meilleure baseline %.2f + 0,40) %s [S1 = %.2f] ; P2 (étages ≥ 0,90) %s ; P3 (IID physique ≥ 0,97) %s [%.2f] ; P4 (opération NATIVE : correcte ≥ 0,90, permutée ≤ 0,30, écart ≥ 0,50) %s [correcte %.2f, permutée %.2f, écart %.2f]\n", sp.label(), bestBase, p1 ? "SATISFAIT" : "NON SATISFAIT", s1, p2 ? "SATISFAIT" : "NON SATISFAIT", p3 ? "SATISFAIT" : "NON SATISFAIT", mean(r, "PHYS_IID.free"),
                    (p1 && okOp >= 0.90 && swOp <= 0.30 && okOp - swOp >= 0.50) ? "SATISFAIT" : (p1 ? "NON SATISFAIT" : "NON ÉVALUABLE (P1 non satisfait)"), okOp, swOp, okOp - swOp));
        }
        double z0 = mean(res.get("Z0"), "S1.free"), z0p0 = mean(res.get("Z0-p0"), "S1.free");
        md.append(String.format(Locale.ROOT, "- **P5 attribution** : anonymisation des feuilles S1(Z0) − S1(Z0-p0) = %+.2f (%s, seuil 0,10)\n", z0 - z0p0, z0 - z0p0 >= 0.10 ? "contribue" : "ne contribue pas"));
        // E6 / E3c / E4c : régime principal
        md.append("\n# E6 / E3c / E4c — régime principal (non-régression, composition, focales)\n\n| modèle | IID | NEW_SURFACE | COMPOSITIONAL (critère CEST-15 = 50) | CONTROL_LOOKUP | CONTROL_COMPUTE | nœuds contextuels / épisode IID |\n|---|---|---|---|---|---|---|\n");
        ObjectMapper om = new ObjectMapper();
        for (String v : List.of("A_INITIAL", "C_EMERGENT", "D_EMERGENT_MEMORY")) {
            List<Map<String, Double>> rs = new ArrayList<>();
            for (long sd : SEEDS) {
                com.fasterxml.jackson.databind.JsonNode n = om.readTree(new File("experiments/runs/cest/MAIN_" + v + "_seed" + sd + "_n500_e24.json")).get("m");
                Map<String, Double> r = new LinkedHashMap<>();
                for (String t : List.of("IID", "NEW_SURFACE", "COMPOSITIONAL", "CONTROL_LOOKUP", "CONTROL_COMPUTE")) r.put(t + ".free", n.get(t + ".end_to_end").asDouble());
                r.put("ctx", n.get("IID.context_nodes").asDouble());
                rs.add(r);
            }
            md.append(String.format(Locale.ROOT, "| %s | %s | %s | %s | %s | %s | %.2f |\n", v.substring(0, 1), cell(rs, "IID.free"), cell(rs, "NEW_SURFACE.free"), cell(rs, "COMPOSITIONAL.free"), cell(rs, "CONTROL_LOOKUP.free"), cell(rs, "CONTROL_COMPUTE.free"), mean(rs, "ctx")));
        }
        for (Spec sp : ZOOM) {
            File f = cache(sp.label(), "main", 1);
            if (!f.exists()) continue;
            List<Map<String, Double>> rs = loadRuns(sp.label(), "main");
            md.append(String.format(Locale.ROOT, "| %s | %s | %s | %s | %s | %s | %.2f |\n", sp.label(), cell(rs, "IID.free"), cell(rs, "NEW_SURFACE.free"), cell(rs, "COMPOSITIONAL.free"), cell(rs, "CONTROL_LOOKUP.free"), cell(rs, "CONTROL_COMPUTE.free"), mean(rs, "IID.context_nodes")));
        }
        File f2 = cache("Z2", "main", 1);
        if (f2.exists()) {
            List<Map<String, Double>> rs = loadRuns("Z2", "main");
            md.append("\n## E4c — réutilisation d'un contexte en session de convention (poids figés ; D déjà mesuré : 94,3 % avec mémoire, 47,0 % sans)\n\n| modèle | réutilisation AVEC mémoire | SANS mémoire (ablation) |\n|---|---|---|\n");
            md.append(String.format("| Z2 | %s | %s |\n", cell(rs, "CONVENTION.reuse"), cell(rs, "CONVENTION.reuse_no_memory")));
            double wm = mean(rs, "CONVENTION.reuse"), nm = mean(rs, "CONVENTION.reuse_no_memory");
            md.append(String.format(Locale.ROOT, "\nCritère E4c : avec mémoire ≥ 0,90 → %s [%.3f] ; sans mémoire ≤ 0,60 → %s [%.3f]\n", wm >= 0.90 ? "SATISFAIT" : "NON SATISFAIT", wm, nm <= 0.60 ? "SATISFAIT" : "NON SATISFAIT", nm));
        }
        Files.writeString(new File("experiments/focus/e5_e6_results.md").toPath(), md.toString());
        System.out.println(md);
    }

    // ------------------------------------------------------------------------------------------------ rapport V3
    static List<Spec> allV() { List<Spec> l = new ArrayList<>(V3); l.addAll(V4); l.addAll(DIST); return l; }

    static boolean has(String label, String regime) { return cache(label, regime, 3).exists(); }

    static void vreport() throws Exception {
        Map<String, List<Map<String, Double>>> res = new LinkedHashMap<>();
        res.put("A", baselineFile("experiments/models/strict_A_INITIAL_seed%s.json", SEEDS));
        res.put("A+FI", baselineFile("experiments/models/transfer_A_FI_physical_seed%s.json", SEEDS));
        for (Spec sp : ZOOM) if (has(sp.label(), "physical")) res.put(sp.label() + " (v2 reproduite)", loadRuns(sp.label(), "physical"));
        for (Spec sp : allV()) if (has(sp.label(), "physical")) res.put(sp.label(), loadRuns(sp.label(), "physical"));
        StringBuilder md = new StringBuilder("# V3 — raisonnement récursif et jetons non familiers (critères pré-enregistrés, amendement 3)\n\nPhysique seul, 3 graines, 24 epochs, n = 500. Cellule : % moyen (min–max).\n\n");
        md.append("## Longueur de chaîne et jeux complets (bout-en-bout libre)\n\n| modèle | paramètres | S1 | S3 (chaîne 2) | S4 (chaîne 2 + distracteur) | TEMPORAL_RELWORDS complet | TEMPORAL_NATIVE complet |\n|---|---|---|---|---|---|---|\n");
        for (Map.Entry<String, List<Map<String, Double>>> e : res.entrySet())
            md.append(String.format(Locale.ROOT, "| %s | %.0f | %s | %s | %s | %s | %s |\n", e.getKey(), e.getValue().get(0).get("params"), cell(e.getValue(), "S1.free"), cell(e.getValue(), "S3.free"), cell(e.getValue(), "S4.free"), cell(e.getValue(), "ALL.free"), cell(e.getValue(), "NATIVE_std.free")));
        md.append("\n## Étages sur TEMPORAL_NATIVE complet (forçage), selon l'ontologie fournie au test\n\n| modèle | argument A | argument B | structure | opération (correcte) | opération PERMUTÉE | opération SUPPRIMÉE | calcul |\n|---|---|---|---|---|---|---|---|\n");
        for (Map.Entry<String, List<Map<String, Double>>> e : res.entrySet())
            md.append(String.format("| %s | %s | %s | %s | %s | %s | %s | %s |\n", e.getKey(), cell(e.getValue(), "NATIVE_std.argA"), cell(e.getValue(), "NATIVE_std.argB"), cell(e.getValue(), "NATIVE_std.structure"), cell(e.getValue(), "NATIVE_std.op"), cell(e.getValue(), "NATIVE_swapped.op"), cell(e.getValue(), "NATIVE_dropped.op"), cell(e.getValue(), "NATIVE_std.compute")));
        md.append("\n## V3b — jetons non familiers anonymisés au test (mêmes poids)\n\n| modèle | S1 sans / avec | S3 sans / avec | NATIVE complet sans / avec | physique IID sans / avec |\n|---|---|---|---|---|\n");
        for (Spec sp : allV()) { if (!has(sp.label(), "physical")) continue; List<Map<String, Double>> r = res.get(sp.label()); md.append(String.format("| %s | %s / %s | %s / %s | %s / %s | %s / %s |\n", sp.label(), cell(r, "S1.free"), cell(r, "U_S1.free"), cell(r, "S3.free"), cell(r, "U_S3.free"), cell(r, "NATIVE_std.free"), cell(r, "U_NATIVE_std.free"), cell(r, "PHYS_IID.free"), cell(r, "U_PHYS_IID.free"))); }
        md.append("\n## Contrôles\n\n| modèle | physique IID | NO_COMPUTE | CONTROL_LOOKUP | physique AVEC jetons temporels |\n|---|---|---|---|---|\n");
        for (Map.Entry<String, List<Map<String, Double>>> e : res.entrySet())
            md.append(String.format("| %s | %s | %s | %s | %s |\n", e.getKey(), cell(e.getValue(), "PHYS_IID.free"), cell(e.getValue(), "NO_COMPUTE.free"), cell(e.getValue(), "CONTROL_LOOKUP.free"), cell(e.getValue(), "PHYS_WITH_TEMPORAL_TOKENS.free")));
        md.append("\n## Verdict des critères pré-enregistrés (physique seul)\n\n");
        for (Spec sp : allV()) { if (!has(sp.label(), "physical")) continue;
            List<Map<String, Double>> r = res.get(sp.label());
            boolean r1 = mean(r, "S3.free") >= 0.5 && mean(r, "S4.free") >= 0.5;
            boolean r2 = mean(r, "ALL.free") >= 0.6 && mean(r, "NATIVE_std.free") >= 0.6;
            boolean r3 = mean(r, "NATIVE_std.argA") >= 0.9 && mean(r, "NATIVE_std.argB") >= 0.9 && mean(r, "NATIVE_std.structure") >= 0.9 && mean(r, "NATIVE_std.op") >= 0.9 && mean(r, "NATIVE_std.compute") >= 0.999;
            boolean r4 = mean(r, "NATIVE_std.op") >= 0.9 && mean(r, "NATIVE_swapped.op") <= 0.3;
            double minS1 = 9; for (Map<String, Double> m : r) minS1 = Math.min(minS1, m.get("S1.free"));
            boolean r5 = mean(r, "S1.free") >= 0.95 && minS1 >= 0.90 && mean(r, "PHYS_IID.free") >= 0.97;
            boolean r7 = minS1 >= 0.90 && Math.abs(mean(r, "U_S1.free") - mean(r, "S1.free")) <= 0.02 + 1e-9 || (mean(r, "U_S1.free") >= mean(r, "S1.free") - 0.02);
            md.append(String.format(Locale.ROOT, "- **%s** : R1 (S3 ≥ 0,5 et S4 ≥ 0,5) %s [S3 %.2f, S4 %.2f] ; R2 (RELWORDS ≥ 0,6 et NATIVE ≥ 0,6) %s [%.2f, %.2f] ; R3 (étages NATIVE ≥ 0,9) %s ; R4 (op correcte ≥ 0,9 / permutée ≤ 0,3) %s [%.2f / %.2f] ; R5 (S1 ≥ 0,95, min ≥ 0,90, IID phys ≥ 0,97) %s [S1 %.2f, min %.2f] ; R7 (aucune graine S1 < 0,90 ; V3b ne dégrade pas) %s\n",
                    sp.label(), r1 ? "SATISFAIT" : "NON SATISFAIT", mean(r, "S3.free"), mean(r, "S4.free"), r2 ? "SATISFAIT" : "NON SATISFAIT", mean(r, "ALL.free"), mean(r, "NATIVE_std.free"), r3 ? "SATISFAIT" : "NON SATISFAIT", r4 ? "SATISFAIT" : "NON SATISFAIT", mean(r, "NATIVE_std.op"), mean(r, "NATIVE_swapped.op"), r5 ? "SATISFAIT" : "NON SATISFAIT", mean(r, "S1.free"), minS1, (minS1 >= 0.90 && r7) ? "SATISFAIT" : "NON SATISFAIT"));
        }
        if (has("Z0RW", "physical") && has("Z0", "physical")) md.append(String.format(Locale.ROOT, "- **Attribution V4 (réécriture complète)** : S3(Z0RW) − S3(Z0 v2 reproduite) = %+.2f ; S3(Z0RW) − S3(Z0R, V3a) = %+.2f (seuil 0,20)\n", mean(res.get("Z0RW"), "S3.free") - mean(res.get("Z0 (v2 reproduite)"), "S3.free"), mean(res.get("Z0RW"), "S3.free") - mean(res.get("Z0R"), "S3.free")));
        if (has("Z0", "physical") && has("Z0R", "physical")) md.append(String.format(Locale.ROOT, "- **Attribution V3a** : S3(Z0R) − S3(Z0 v2 reproduite) = %+.2f (seuil 0,20)\n", mean(res.get("Z0R"), "S3.free") - mean(res.get("Z0 (v2 reproduite)"), "S3.free")));
        if (has("Z0RW", "main")) {
            md.append("\n# Régime principal (non-régression, composition, rappel)\n\n| modèle | IID sans / avec V3b | NEW_SURFACE | COMPOSITIONAL (CEST-15 = 50) | CONTROL_LOOKUP | rappel AVEC mémoire | SANS mémoire |\n|---|---|---|---|---|---|---|\n");
            List<Spec> all = new ArrayList<>();
            for (Spec sp : ZOOM) if (has(sp.label(), "main")) all.add(sp);
            all.addAll(allV());
            for (Spec sp : all) {
                if (!has(sp.label(), "main")) continue;
                List<Map<String, Double>> r = loadRuns(sp.label(), "main");
                boolean u = r.get(0).containsKey("U_IID.free");
                md.append(String.format("| %s | %s / %s | %s | %s | %s | %s | %s |\n", sp.label(), cell(r, "IID.free"), u ? cell(r, "U_IID.free") : "n/a", cell(r, "NEW_SURFACE.free"), cell(r, "COMPOSITIONAL.free"), cell(r, "CONTROL_LOOKUP.free"), cell(r, "CONVENTION.reuse"), cell(r, "CONVENTION.reuse_no_memory")));
            }
            for (Spec sp : allV()) if (has(sp.label(), "main")) {
                List<Map<String, Double>> r = loadRuns(sp.label(), "main");
                md.append(String.format(Locale.ROOT, "- **%s** : R5 (IID principal ≥ 0,97) %s [%.3f] ; R6 (COMPOSITIONAL ≥ 0,50) %s [%.3f]\n", sp.label(), mean(r, "IID.free") >= 0.97 ? "SATISFAIT" : "NON SATISFAIT", mean(r, "IID.free"), mean(r, "COMPOSITIONAL.free") >= 0.5 ? "SATISFAIT" : "NON SATISFAIT", mean(r, "COMPOSITIONAL.free")));
            }
        }
        Files.writeString(new File("experiments/focus/v3_results.md").toPath(), md.toString());
        System.out.println(md);
    }
}
