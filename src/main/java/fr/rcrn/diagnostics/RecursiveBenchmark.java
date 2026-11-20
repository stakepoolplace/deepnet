package fr.rcrn.diagnostics;

import fr.rcrn.context.ContextMemory;
import fr.rcrn.math.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.File;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.*;

/**
 * Évaluation PRÉ-ENREGISTRÉE (experiments/focus/RECURSIVE_GENERALIZATION_PREREGISTRATION.md) : longueur de chaîne, sélection par les relations,
 * contrefactuels, réification et interventions causales, réutilisation de focales. Aucun entraînement ici : on évalue des modèles sauvegardés.
 *   eval | report
 */
public final class RecursiveBenchmark {
    static final long[] SEEDS = { 1, 2, 3 };
    static final List<String> LENGTH_VARIANTS = List.of("A_INITIAL", "A+FI", "Z0", "Z0R", "Z0RW", "Z0RW-D", "Z0RW-N", "Z0RW-SV", "Z0RW-V");
    static final List<CestGenerator.Dom> SEL_DOMS = List.of(CestGenerator.Dom.PHYS, CestGenerator.Dom.TEMP_NATIVE);
    static final List<String> IV_MODES = List.of("NONE", "VEC_ZERO", "VEC_RANDOM", "STRUCT_REMOVE", "STRUCT_SWAP", "BOTH");

    static File modelFile(String variant, long seed) {
        return switch (variant) {
            case "A_INITIAL" -> new File("experiments/models/strict_A_INITIAL_seed" + seed + ".json");
            case "A+FI" -> new File("experiments/models/transfer_A_FI_physical_seed" + seed + ".json");
            case "Z2RW" -> new File("experiments/models/transfer_Z2RW_main_seed" + seed + ".json");
            default -> new File("experiments/models/transfer_" + variant + "_physical_seed" + seed + ".json");
        };
    }

    static File cacheFile(String variant, long seed) { return new File("experiments/runs/recursive/" + variant + "_seed" + seed + ".json"); }

    // ----------------------------------------------------------------------------------------------------------------- évaluation d'un modèle
    static Map<String, Double> evaluate(String variant, long seed, Map<String, List<CestScenario>> tests) throws Exception {
        CestModel m = CestModelSerializer.load(modelFile(variant, seed));
        CestReasoner rr = new CestReasoner(m);
        Map<String, Double> out = new LinkedHashMap<>();
        if (variant.equals("Z2RW")) { memory(m, seed, out); return out; }
        // 1. longueur 1..5, par domaine
        for (CestGenerator.Dom d : RecursiveTests.DOMS) for (int L = 1; L <= 5; L++) ChainEval.run(m, tests.get("L|" + d + "|" + L), "x").into(out, "L." + d + "." + L);
        // 2. sélection par les relations
        for (CestGenerator.Dom d : SEL_DOMS) for (String f : RecursiveTests.FAMILIES) ChainEval.run(m, tests.get("S|" + d + "|" + f), "x").into(out, "S." + d + "." + f);
        // 3. contrefactuels
        for (CestGenerator.Dom d : SEL_DOMS) counterfactuals(rr, tests.get("CF|" + d), d.toString(), out);
        // 4. réification et interventions (variantes à moteur de zoom)
        if (m.cfg.zoom) for (CestGenerator.Dom d : SEL_DOMS) reification(m, rr, tests.get("IV|" + d), d.toString(), out);
        return out;
    }

    static void put(Map<String, Double> out, String k, ChainEval.Agg a, String ak) { out.put(k, a.mean(ak)); }

    static void counterfactuals(CestReasoner rr, List<CestScenario> base, String dom, Map<String, Double> out) {
        ChainEval.Agg cf = new ChainEval.Agg();
        long seed = 5;
        for (CestScenario sc : base) {
            List<String> orig = ChainEval.decisions(rr, sc, null);
            // CF-1 : permuter les identités sans changer les relations
            CestScenario c1 = Counterfactuals.renameSubjects(sc);
            if (c1 != null) cf.add("CF1.agree", ChainEval.decisions(rr, c1, null).equals(orig) ? 1 : 0);
            // CF-2 : permuter les relations sans changer les concepts
            CestScenario c2 = Counterfactuals.permuteRelations(sc);
            if (c2 != null) {
                List<String> d2 = ChainEval.decisions(rr, c2, null);
                int same = 0, nb = 0, correctNew = 0;
                for (int i = 0; i < Math.min(d2.size(), orig.size()) && i < c2.gold.size() - 1; i++) {
                    String bNew = d2.get(i).split("\\|")[2], bOld = orig.get(i).split("\\|")[2];
                    nb++;
                    if (bNew.equals(bOld)) same++;
                }
                ChainEval.Agg a2 = new ChainEval.Agg();
                ChainEval.episode(rr, c2, a2, "x");
                cf.add("CF2.B", a2.mean("x.B"));
                cf.add("CF2.agreeOrig", nb == 0 ? 0 : (double) same / nb);
            }
            // CF-3 : ajouter des concepts sans relation pertinente
            CestScenario c3 = Counterfactuals.addUnrelated(sc, 2, seed++);
            cf.add("CF3.agree", ChainEval.freeAnswer(rr, c3).equals(ChainEval.freeAnswer(rr, sc)) ? 1 : 0);
            // CF-4 : supprimer une relation essentielle
            CestScenario c4 = Counterfactuals.removeRelation(sc, 1);
            if (c4 != null) cf.add("CF4.stop", ChainEval.freeComputeSteps(rr, c4) == 1 ? 1 : 0);
        }
        cf.into(out, "CF." + dom);
    }

    static void reification(CestModel m, CestReasoner rr, List<CestScenario> eps, String dom, Map<String, Double> out) {
        ChainEval.Agg ra = new ChainEval.Agg();
        List<double[]> firstEmb = new ArrayList<>();
        // ---- Expériences A et B : propriétés de la pensée réifiée, réutilisation comme argument
        for (CestScenario sc : eps) {
            Tape.reset();
            CestReasoner.Episode ep = rr.run(sc, null, CestReasoner.Mode.TF, false);
            for (int k = 0; k < ep.resultIds.size(); k++) {
                String id = ep.resultIds.get(k);
                var c = ep.graph.get(id);
                boolean finite = true;
                for (double x : c.embedding.v) finite &= !Double.isNaN(x) && !Double.isInfinite(x);
                ra.add("finite", finite ? 1 : 0);
                if (k == 0) firstEmb.add(c.embedding.v.clone());
                ra.add("prov", (c.provenance != null && "SKILL_RESULT".equals(c.provenance.operation()) && !c.provenance.sources().isEmpty()) ? 1 : 0);
                ra.add("derived", ep.graph.targets(id, fr.rcrn.graph.RelationType.DERIVED_FROM).isEmpty() ? 0 : 1);
                if (k == 0 && m.cfg.resultStructure) ra.add("relInherit", ep.graph.hasRelation("G", id, fr.rcrn.graph.RelationType.ABOUT) ? 1 : 0);
                TypedValue v = ep.values.get(id);
                if (v != null && v.kind() != ValueKind.BOOLEAN) {
                    List<String> exp = MathematicalConceptEncoder.resultSlots(v);
                    int[] dec = m.composer.decodeSlots(c.embedding);
                    ra.add("slotNUM", m.encoder.nameOf(dec[2]).equals(exp.get(2)) ? 1 : 0);
                    ra.add("slotUNIT", m.encoder.nameOf(dec[3]).equals(exp.get(3)) ? 1 : 0);
                }
                // récupérable par l'attention : masse du pointeur A sur ce résultat à l'étape où la trace de référence l'utilise
                for (int t = 0; t < ep.steps.size() && t < sc.gold.size(); t++) {
                    if (sc.gold.get(t).a == GoldStep.resultRef(k) && t < ep.pointerNodes.size()) {
                        int pos = ep.pointerNodes.get(t).indexOf(id);
                        if (pos >= 0) { double mass = ep.pointerAWeights.get(t)[pos]; ra.add("attnMass", mass); ra.add("attnOk", mass >= 0.9 ? 1 : 0); }
                        ra.add("reuseA", ep.steps.get(t).aOk ? 1 : 0);
                    }
                }
            }
        }
        ra.into(out, "RA." + dom);
        double sd = 0;
        if (firstEmb.size() > 1) { int d = firstEmb.get(0).length; for (int j = 0; j < d; j++) { double mu = 0, vr = 0; for (double[] e : firstEmb) mu += e[j] / firstEmb.size(); for (double[] e : firstEmb) vr += (e[j] - mu) * (e[j] - mu) / firstEmb.size(); sd += Math.sqrt(vr) / d; } }
        out.put("RA." + dom + ".embStd", sd);
        // ---- Expérience C : interventions causales sur la pensée réifiée, puis restauration
        Map<String, List<List<String>>> traces = new LinkedHashMap<>();
        for (String mode : IV_MODES) traces.put(mode, new ArrayList<>());
        List<List<String>> restored = new ArrayList<>();
        Map<String, Integer> e2e = new HashMap<>();
        for (CestScenario sc : eps) {
            for (String mode : IV_MODES) {
                ZoomBinding.Intervention iv = new ZoomBinding.Intervention(ZoomBinding.Mode.valueOf(mode), 1);
                traces.get(mode).add(ChainEval.decisions(rr, sc, iv));
                if (ChainEval.freeCorrect(rr, sc, iv)) e2e.merge(mode, 1, Integer::sum);
            }
            restored.add(ChainEval.decisions(rr, sc, null));                           // RESTAURATION : de nouveau sans intervention
        }
        int n = eps.size();
        for (String mode : IV_MODES) {
            int changed = 0;
            for (int i = 0; i < n; i++) {
                List<String> c = traces.get("NONE").get(i), x = traces.get(mode).get(i);
                boolean diff = c.size() != x.size();
                for (int t = 1; t < Math.min(c.size(), x.size()); t++) diff |= !c.get(t).equals(x.get(t));
                if (diff) changed++;
            }
            out.put("RC." + dom + "." + mode + ".change", (double) changed / n);
            out.put("RC." + dom + "." + mode + ".e2e", (double) e2e.getOrDefault(mode, 0) / n);
        }
        int same = 0;
        for (int i = 0; i < n; i++) if (restored.get(i).equals(traces.get("NONE").get(i))) same++;
        out.put("RC." + dom + ".restore", (double) same / n);
    }

    // ----------------------------------------------------------------------------------------------------------------- réutilisation entre épisodes (D)
    static void memory(CestModel m, long seed, Map<String, Double> out) {
        CestData data = new CestData(seed, 500, CestData.Regime.MAIN);
        List<CestSession> sessions = data.tests.get("CONVENTION");
        List<double[]> before = m.ps.snapshot();
        CestReasoner rr = new CestReasoner(m);
        CestGenerator gen = new CestGenerator(9_300_000L + seed);
        ChainEval.Agg a = new ChainEval.Agg();
        int idx = 0;
        for (CestSession s : sessions) {
            CestScenario demo = s.episodes.get(0), test = s.episodes.get(1);
            boolean temporal = false;
            for (CestFact f : demo.facts) temporal |= f.predicate.equals(CestVocabulary.AT_TIME);
            boolean isNew = CestVocabulary.EVENTS_NEW.contains(demo.facts.get(0).subject) || CestVocabulary.PHYS_NEW.containsKey(demo.facts.get(0).subject);
            for (CestFact f : demo.facts) isNew |= CestVocabulary.EVENTS_NEW.contains(f.subject) || CestVocabulary.PHYS_NEW.containsKey(f.subject) || CestVocabulary.ROLES_NEW.contains(f.subject);
            String surf = isNew ? "NEW" : "TRAIN";
            CestGenerator.Surface sf = isNew ? CestGenerator.Surface.NEW : CestGenerator.Surface.TRAIN;
            Operation conv = demo.conventionOp;
            Operation opp = conv == Operation.ADD ? Operation.SUB : Operation.ADD;
            // M0 intacte, M1 désactivée
            Tape.reset();
            a.add("M0." + surf, runSessionCorrect(rr, s, true));
            Tape.reset();
            a.add("M1." + surf, runSessionCorrect(rr, s, false));
            // M2 : concept non pertinent (focale issue d'un calcul explicite sans rapport avec la convention)
            ContextMemory mem2 = new ContextMemory(m.cfg.memoryCapacity, m.cfg.d);
            Tape.reset();
            rr.run(gen.explicit(CestGenerator.Surface.TRAIN), mem2, CestReasoner.Mode.FREE, false);
            a.add("M2." + surf + ".stored", mem2.size());
            Tape.reset();
            a.add("M2." + surf, rr.run(test, mem2, CestReasoner.Mode.FREE, false).correct ? 1 : 0);
            // M3 : focale correcte mais retirée de ses relations avec le graphe
            ContextMemory mem3 = new ContextMemory(m.cfg.memoryCapacity, m.cfg.d);
            Tape.reset();
            rr.run(demo, mem3, CestReasoner.Mode.FREE, false);
            rr.memoryLinks = false;
            Tape.reset();
            a.add("M3." + surf, rr.run(test, mem3, CestReasoner.Mode.FREE, false).correct ? 1 : 0);
            rr.memoryLinks = true;
            // M4 : contenu modifié (focale construite à la démonstration d'une convention OPPOSÉE)
            ContextMemory mem4 = new ContextMemory(m.cfg.memoryCapacity, m.cfg.d);
            Tape.reset();
            rr.run(gen.conventionDemo(sf, temporal, opp), mem4, CestReasoner.Mode.FREE, false);
            Tape.reset();
            a.add("M4." + surf, rr.run(test, mem4, CestReasoner.Mode.FREE, false).correct ? 1 : 0);
            idx++;
        }
        a.into(out, "M");
        List<double[]> after = m.ps.snapshot();
        double diff = 0;
        for (int i = 0; i < before.size(); i++) for (int j = 0; j < before.get(i).length; j++) diff += Math.abs(before.get(i)[j] - after.get(i)[j]);
        out.put("M.weightsDiff", diff);
    }

    static double runSessionCorrect(CestReasoner rr, CestSession s, boolean useMemory) {
        List<CestReasoner.Episode> eps = rr.runSession(s, CestReasoner.Mode.FREE, useMemory, false);
        return eps.get(1).correct ? 1 : 0;
    }

    // ----------------------------------------------------------------------------------------------------------------- exécution
    public static void main(String[] args) throws Exception {
        if (args[0].equals("report")) { report(); return; }
        Map<String, List<CestScenario>> tests = RecursiveTests.build();
        ObjectMapper om = new ObjectMapper();
        List<String> variants = new ArrayList<>(LENGTH_VARIANTS);
        variants.add("Z2RW");
        ExecutorService ex = Executors.newFixedThreadPool(8);
        List<Future<?>> fs = new ArrayList<>();
        for (String v : variants) for (long seed : SEEDS) {
            if (!modelFile(v, seed).exists()) { System.out.println("modèle absent : " + modelFile(v, seed)); continue; }
            fs.add(ex.submit(() -> {
                File cf = cacheFile(v, seed);
                if (cf.exists()) return null;
                Map<String, Double> r = evaluate(v, seed, tests);
                cf.getParentFile().mkdirs();
                om.writeValue(cf, r);
                System.out.println("évalué " + v + " graine " + seed);
                return null;
            }));
        }
        for (Future<?> f : fs) f.get();
        ex.shutdown();
    }

    // ----------------------------------------------------------------------------------------------------------------- rapport
    static List<Map<String, Double>> load(String variant) throws Exception {
        List<Map<String, Double>> out = new ArrayList<>();
        ObjectMapper om = new ObjectMapper();
        for (long s : SEEDS) { File f = cacheFile(variant, s); if (f.exists()) out.add(om.readValue(f, new com.fasterxml.jackson.core.type.TypeReference<LinkedHashMap<String, Double>>() { })); }
        return out;
    }

    static double mean(List<Map<String, Double>> rs, String k) { double s = 0; int n = 0; for (Map<String, Double> r : rs) { Double v = r.get(k); if (v != null && !v.isNaN()) { s += v; n++; } } return n == 0 ? Double.NaN : s / n; }

    static String cell(List<Map<String, Double>> rs, String k) {
        double mn = 9, mx = -9, s = 0;
        int n = 0;
        for (Map<String, Double> r : rs) { Double v = r.get(k); if (v == null || v.isNaN()) continue; mn = Math.min(mn, v); mx = Math.max(mx, v); s += v; n++; }
        return n == 0 ? "n/a" : String.format(Locale.ROOT, "%.0f (%.0f–%.0f)", 100 * s / n, 100 * mn, 100 * mx);
    }

    /** Moyenne pondérée sur les longueurs 1..5 d'une clé « dec.kK » (poids = effectifs). */
    static double pooled(Map<String, Double> r, String dom, String key) {
        double s = 0, w = 0;
        for (int L = 1; L <= 5; L++) { Double v = r.get("L." + dom + "." + L + "." + key), n = r.get("L." + dom + "." + L + "." + key + ".n"); if (v != null && n != null && !v.isNaN()) { s += v * n; w += n; } }
        return w == 0 ? Double.NaN : s / w;
    }

    static String pooledCell(List<Map<String, Double>> rs, String dom, String key) {
        double mn = 9, mx = -9, s = 0;
        int n = 0;
        for (Map<String, Double> r : rs) { double v = pooled(r, dom, key); if (Double.isNaN(v)) continue; mn = Math.min(mn, v); mx = Math.max(mx, v); s += v; n++; }
        return n == 0 ? "n/a" : String.format(Locale.ROOT, "%.0f (%.0f–%.0f)", 100 * s / n, 100 * mn, 100 * mx);
    }

    static void report() throws Exception {
        StringBuilder md = new StringBuilder("# Résultats — généralisation récursive, sélection relationnelle, réification, réutilisation\n\nCritères : `RECURSIVE_GENERALIZATION_PREREGISTRATION.md`. 3 graines ; cellule : % moyen (min–max) ; 100 épisodes INÉDITS par cellule (graines réservées).\n\n");
        Map<String, List<Map<String, Double>>> res = new LinkedHashMap<>();
        for (String v : LENGTH_VARIANTS) { List<Map<String, Double>> l = load(v); if (!l.isEmpty()) res.put(v, l); }
        md.append("## A. Longueur de chaîne (entraînement : 1 transformation) — bout-en-bout libre\n\n");
        for (CestGenerator.Dom d : RecursiveTests.DOMS) {
            md.append("### ").append(d).append("\n\n| variante | 1 étape | 2 étapes | 3 étapes | 4 étapes | 5 étapes |\n|---|---|---|---|---|---|\n");
            for (Map.Entry<String, List<Map<String, Double>>> e : res.entrySet()) { md.append("| ").append(e.getKey()).append(" |"); for (int L = 1; L <= 5; L++) md.append(" ").append(cell(e.getValue(), "L." + d + "." + L + ".e2e")).append(" |"); md.append("\n"); }
            md.append("\n");
        }
        for (String v : List.of("Z0RW", "Z0RW-D")) if (res.containsKey(v)) {
            md.append("### Détail par longueur — ").append(v).append(" (TEMP_NATIVE)\n\n| longueur | étape exacte | argument A | argument B | opération | décision CONT./TERM. | nb d'étapes exact | arrêt prématuré | continuation inutile | dépendances valides | erreur de pointeur |\n|---|---|---|---|---|---|---|---|---|---|---|\n");
            for (int L = 1; L <= 5; L++) { String p = "L.TEMP_NATIVE." + L + "."; md.append(String.format("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n", L, cell(res.get(v), p + "stepExact"), cell(res.get(v), p + "A"), cell(res.get(v), p + "B"), cell(res.get(v), p + "op"), cell(res.get(v), p + "decision"), cell(res.get(v), p + "stepsExact"), cell(res.get(v), p + "premature"), cell(res.get(v), p + "unneeded"), cell(res.get(v), p + "deps"), cell(res.get(v), p + "ptrErr"))); }
            md.append("\nDécision CONTINUER/TERMINER par indice d'étape (toutes longueurs) : ");
            for (int k = 1; k <= 5; k++) md.append(String.format("étape %d : %s ; ", k, pooledCell(res.get(v), "TEMP_NATIVE", "dec.k" + k)));
            md.append("\n\n");
        }
        // verdicts L1-L3
        md.append("### Verdict des critères (variante A = Z0RW)\n\n");
        if (res.containsKey("Z0RW")) {
            List<Map<String, Double>> a = res.get("Z0RW");
            for (CestGenerator.Dom d : RecursiveTests.DOMS) {
                boolean ok = true;
                StringBuilder det = new StringBuilder();
                for (int L = 1; L <= 5; L++) { double v = mean(a, "L." + d + "." + L + ".e2e"); double thr = L <= 3 ? 0.70 : 0.50; ok &= v >= thr; det.append(String.format(Locale.ROOT, "L%d=%.2f ", L, v)); }
                md.append("- L1 (e2e ≥ 0,70 aux longueurs 1–3, ≥ 0,50 aux longueurs 4–5) sur ").append(d).append(" : **").append(ok ? "SATISFAIT" : "NON SATISFAIT").append("** [").append(det).append("]\n");
            }
            boolean decOk = true;
            double[] dec = new double[6];
            for (int k = 1; k <= 5; k++) { double s = 0; int n = 0; for (Map<String, Double> r : a) { double v = pooled(r, "TEMP_NATIVE", "dec.k" + k); if (!Double.isNaN(v)) { s += v; n++; } } dec[k] = n == 0 ? Double.NaN : s / n; decOk &= dec[k] >= 0.95; }
            boolean flat = true;
            for (int k = 3; k <= 5; k++) flat &= dec[k] >= dec[2] - 0.05;
            md.append(String.format(Locale.ROOT, "- L2 (décision ≥ 0,95 à chaque indice 1–5 ; indices 3–5 ≥ indice 2 − 0,05) : **%s** [%.2f %.2f %.2f %.2f %.2f]\n", (decOk && flat) ? "SATISFAIT" : "NON SATISFAIT", dec[1], dec[2], dec[3], dec[4], dec[5]));
            for (String ctl : List.of("Z0RW-N", "Z0", "A_INITIAL")) if (res.containsKey(ctl))
                md.append(String.format(Locale.ROOT, "- L3 (contrôle %s à la longueur 3, TEMP_NATIVE ≤ 0,30) : **%s** [%.2f contre A %.2f]\n", ctl, mean(res.get(ctl), "L.TEMP_NATIVE.3.e2e") <= 0.30 ? "SATISFAIT" : "NON SATISFAIT", mean(res.get(ctl), "L.TEMP_NATIVE.3.e2e"), mean(a, "L.TEMP_NATIVE.3.e2e")));
            md.append(String.format(Locale.ROOT, "- Rejet de « récursion apprise » si A < 0,50 à la longueur 3 : %s [%.2f]\n", mean(a, "L.TEMP_NATIVE.3.e2e") < 0.5 ? "REJETÉE" : "non rejetée", mean(a, "L.TEMP_NATIVE.3.e2e")));
        }
        // B. sélection
        md.append("\n## B. Sélection par les relations (longueurs 2 et 3 mélangées) — bout-en-bout libre\n\n");
        for (CestGenerator.Dom d : SEL_DOMS) {
            md.append("### ").append(d).append("\n\n| variante | S-1 propre | S-2 + 1 distracteur | S-3 + distracteurs/sans rapport | S-4 chaînes concurrentes | S-5 branche fausse plus courte | S-6 branche fausse plus longue | S-7 relations transversales | S-8 cycles |\n|---|---|---|---|---|---|---|---|---|\n");
            for (String v : List.of("Z0RW", "Z0RW-D", "Z0RW-N", "Z0", "A_INITIAL")) if (res.containsKey(v)) { md.append("| ").append(v).append(" |"); for (String f : RecursiveTests.FAMILIES) md.append(" ").append(cell(res.get(v), "S." + d + "." + f + ".e2e")).append(" |"); md.append("\n"); }
            md.append("\nErreur de pointeur (mauvaise branche / distracteur choisi) :\n\n| variante | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 |\n|---|---|---|---|---|---|---|---|---|\n");
            for (String v : List.of("Z0RW", "Z0RW-D")) if (res.containsKey(v)) { md.append("| ").append(v).append(" |"); for (String f : RecursiveTests.FAMILIES) md.append(" ").append(cell(res.get(v), "S." + d + "." + f + ".ptrErr")).append(" |"); md.append("\n"); }
            md.append("\n");
        }
        for (String v : List.of("Z0RW", "Z0RW-D")) if (res.containsKey(v)) {
            List<Map<String, Double>> r = res.get(v);
            for (CestGenerator.Dom d : SEL_DOMS) {
                double s1 = mean(r, "S." + d + ".S-1.e2e");
                StringBuilder sb = new StringBuilder();
                boolean s2 = true;
                for (String f : List.of("S-2", "S-3", "S-4", "S-5", "S-6")) { double x = mean(r, "S." + d + "." + f + ".e2e"); s2 &= x >= 0.60; sb.append(String.format(Locale.ROOT, "%s=%.2f ", f, x)); }
                boolean s4 = mean(r, "S." + d + ".S-7.e2e") >= s1 - 0.10 && mean(r, "S." + d + ".S-8.e2e") >= s1 - 0.10;
                md.append(String.format(Locale.ROOT, "- **%s / %s** : S1 (S-1 ≥ 0,70) %s [%.2f] ; S2 (S-2..S-6 ≥ 0,60 ; ne s'applique qu'à Z0RW-D) %s [%s] ; S4 (S-7, S-8 ≥ S-1 − 0,10) %s\n", v, d, s1 >= 0.7 ? "SATISFAIT" : "NON SATISFAIT", s1, s2 ? "SATISFAIT" : "NON SATISFAIT", sb, s4 ? "SATISFAIT" : "NON SATISFAIT"));
            }
        }
        if (res.containsKey("Z0RW")) md.append(String.format(Locale.ROOT, "- **S3 (hypothèse du raccourci : Z0RW sans corpus à distracteurs, S-2 ≤ 0,30)** : TEMP_NATIVE %.2f, PHYS %.2f → %s\n", mean(res.get("Z0RW"), "S.TEMP_NATIVE.S-2.e2e"), mean(res.get("Z0RW"), "S.PHYS.S-2.e2e"), (mean(res.get("Z0RW"), "S.TEMP_NATIVE.S-2.e2e") <= 0.30) ? "hypothèse SOUTENUE" : "hypothèse REJETÉE (Z0RW ne dépend pas du raccourci sur S-2)"));
        md.append("\n## B'. Tests contrefactuels (sans réentraînement)\n\n| variante | domaine | CF-1 identités permutées : accord de la trace | CF-2 relations permutées : B conforme à la NOUVELLE structure | CF-2 : accord avec la sélection d'ORIGINE | CF-3 concepts sans relation ajoutés : conclusion stable | CF-4 relation supprimée : arrêt à la rupture |\n|---|---|---|---|---|---|---|\n");
        for (String v : List.of("Z0RW", "Z0RW-D", "Z0RW-N", "Z0", "A_INITIAL")) if (res.containsKey(v)) for (CestGenerator.Dom d : SEL_DOMS)
            md.append(String.format("| %s | %s | %s | %s | %s | %s | %s |\n", v, d, cell(res.get(v), "CF." + d + ".CF1.agree"), cell(res.get(v), "CF." + d + ".CF2.B"), cell(res.get(v), "CF." + d + ".CF2.agreeOrig"), cell(res.get(v), "CF." + d + ".CF3.agree"), cell(res.get(v), "CF." + d + ".CF4.stop")));
        for (String v : List.of("Z0RW", "Z0RW-D")) if (res.containsKey(v)) for (CestGenerator.Dom d : SEL_DOMS) {
            List<Map<String, Double>> r = res.get(v);
            md.append(String.format(Locale.ROOT, "- **%s / %s** : CF-1 ≥ 0,95 %s [%.2f] ; CF-2 (≥ 0,80 et ≤ 0,30) %s [%.2f / %.2f] ; CF-3 ≥ 0,95 %s [%.2f] ; CF-4 ≥ 0,70 %s [%.2f]\n", v, d,
                    mean(r, "CF." + d + ".CF1.agree") >= 0.95 ? "SATISFAIT" : "NON SATISFAIT", mean(r, "CF." + d + ".CF1.agree"),
                    (mean(r, "CF." + d + ".CF2.B") >= 0.80 && mean(r, "CF." + d + ".CF2.agreeOrig") <= 0.30) ? "SATISFAIT" : "NON SATISFAIT", mean(r, "CF." + d + ".CF2.B"), mean(r, "CF." + d + ".CF2.agreeOrig"),
                    mean(r, "CF." + d + ".CF3.agree") >= 0.95 ? "SATISFAIT" : "NON SATISFAIT", mean(r, "CF." + d + ".CF3.agree"),
                    mean(r, "CF." + d + ".CF4.stop") >= 0.70 ? "SATISFAIT" : "NON SATISFAIT", mean(r, "CF." + d + ".CF4.stop")));
        }
        // C. réification
        md.append("\n## C. Réification et réutilisation\n\n### Expériences A et B — propriétés de la pensée réifiée (TEMP_NATIVE, forçage)\n\n| variante | embedding fini | variance inter-épisodes (écart-type moyen) | emplacement NUM décodable | emplacement UNITÉ décodable | provenance | dépendances DERIVED | relations héritées | masse d'attention sur le résultat | attention ≥ 0,9 | résultat utilisé comme argument A (exact) |\n|---|---|---|---|---|---|---|---|---|---|---|\n");
        for (String v : List.of("Z0RW", "Z0RW-N", "Z0RW-SV", "Z0RW-V")) if (res.containsKey(v)) { String p = "RA.TEMP_NATIVE."; md.append(String.format(Locale.ROOT, "| %s | %s | %.3f | %s | %s | %s | %s | %s | %s | %s | %s |\n", v, cell(res.get(v), p + "finite"), mean(res.get(v), "RA.TEMP_NATIVE.embStd"), cell(res.get(v), p + "slotNUM"), cell(res.get(v), p + "slotUNIT"), cell(res.get(v), p + "prov"), cell(res.get(v), p + "derived"), cell(res.get(v), p + "relInherit"), cell(res.get(v), p + "attnMass"), cell(res.get(v), p + "attnOk"), cell(res.get(v), p + "reuseA"))); }
        md.append("\n### Expérience C — interventions causales sur la pensée réifiée (forçage ; changement = au moins une décision ≠ contrôle aux étapes suivant la création du résultat ; e2e = bout-en-bout libre sous intervention)\n\n");
        for (CestGenerator.Dom d : SEL_DOMS) {
            md.append("### ").append(d).append("\n\n| variante | NONE e2e | vecteur annulé : changement / e2e | vecteur incompatible : changement / e2e | structure retirée : changement / e2e | structure d'un autre fait : changement / e2e | vecteur incompatible + structure autre : changement / e2e | restauration identique |\n|---|---|---|---|---|---|---|---|\n");
            for (String v : List.of("Z0RW", "Z0RW-N", "Z0RW-SV", "Z0RW-V")) if (res.containsKey(v)) {
                md.append("| ").append(v).append(" | ").append(cell(res.get(v), "RC." + d + ".NONE.e2e")).append(" |");
                for (String mode : List.of("VEC_ZERO", "VEC_RANDOM", "STRUCT_REMOVE", "STRUCT_SWAP", "BOTH")) md.append(" ").append(cell(res.get(v), "RC." + d + "." + mode + ".change")).append(" / ").append(cell(res.get(v), "RC." + d + "." + mode + ".e2e")).append(" |");
                md.append(" ").append(cell(res.get(v), "RC." + d + ".restore")).append(" |\n");
            }
            md.append("\n");
        }
        for (String v : List.of("Z0RW", "Z0RW-SV", "Z0RW-V")) if (res.containsKey(v)) {
            double vec = Math.max(mean(res.get(v), "RC.TEMP_NATIVE.VEC_ZERO.change"), mean(res.get(v), "RC.TEMP_NATIVE.VEC_RANDOM.change"));
            double st = Math.max(mean(res.get(v), "RC.TEMP_NATIVE.STRUCT_REMOVE.change"), mean(res.get(v), "RC.TEMP_NATIVE.STRUCT_SWAP.change"));
            md.append(String.format(Locale.ROOT, "- **%s** : changement maximal par intervention VECTEUR %.2f ; par intervention STRUCTURE %.2f\n", v, vec, st));
        }
        if (res.containsKey("Z0RW") && res.containsKey("Z0RW-V") && res.containsKey("Z0RW-SV")) {
            double vc = Math.max(mean(res.get("Z0RW-SV"), "RC.TEMP_NATIVE.VEC_ZERO.change"), mean(res.get("Z0RW-SV"), "RC.TEMP_NATIVE.VEC_RANDOM.change")), vv = Math.max(mean(res.get("Z0RW-V"), "RC.TEMP_NATIVE.VEC_ZERO.change"), mean(res.get("Z0RW-V"), "RC.TEMP_NATIVE.VEC_RANDOM.change"));
            md.append(String.format(Locale.ROOT, "- R-H1 (A : structure ≥ 0,50, vecteur ≤ 0,05) : %s ; R-H2 (V : e2e longueur 2 ≥ 0,70 ET vecteur incompatible ≥ 0,50) : %s [e2e %.2f ; changement %.2f] ; rejet « vecteur utilisé » (vecteur < 0,05 pour C ET V) : %s [C %.2f, V %.2f]\n",
                    (Math.max(mean(res.get("Z0RW"), "RC.TEMP_NATIVE.STRUCT_REMOVE.change"), mean(res.get("Z0RW"), "RC.TEMP_NATIVE.STRUCT_SWAP.change")) >= 0.5 && Math.max(mean(res.get("Z0RW"), "RC.TEMP_NATIVE.VEC_ZERO.change"), mean(res.get("Z0RW"), "RC.TEMP_NATIVE.VEC_RANDOM.change")) <= 0.05) ? "SATISFAIT" : "NON SATISFAIT",
                    (mean(res.get("Z0RW-V"), "L.TEMP_NATIVE.2.e2e") >= 0.70 && mean(res.get("Z0RW-V"), "RC.TEMP_NATIVE.VEC_RANDOM.change") >= 0.5) ? "SATISFAIT" : "NON SATISFAIT", mean(res.get("Z0RW-V"), "L.TEMP_NATIVE.2.e2e"), mean(res.get("Z0RW-V"), "RC.TEMP_NATIVE.VEC_RANDOM.change"),
                    (vc < 0.05 && vv < 0.05) ? "VECTEUR NON UTILISÉ (énoncé rejeté)" : "au moins un canal vectoriel est utilisé", vc, vv));
        }
        // D. mémoire
        List<Map<String, Double>> d = load("Z2RW");
        if (!d.isEmpty()) {
            md.append("\n## D. Réutilisation entre épisodes (Z2RW, jeu CONVENTION d'origine, poids figés)\n\n| condition | surface connue (TRAIN) | surface différente (NEW) |\n|---|---|---|\n");
            for (String c : List.of("M0", "M1", "M2", "M3", "M4")) md.append(String.format("| %s | %s | %s |\n", switch (c) { case "M0" -> "M0 mémoire intacte"; case "M1" -> "M1 mémoire désactivée"; case "M2" -> "M2 concept NON pertinent (calcul explicite sans rapport)"; case "M3" -> "M3 relations modifiées (focale sans lien avec le graphe)"; default -> "M4 contenu modifié (convention OPPOSÉE)"; }, cell(d, "M." + c + ".TRAIN"), cell(d, "M." + c + ".NEW")));
            double m0 = (mean(d, "M.M0.TRAIN") + mean(d, "M.M0.NEW")) / 2, m1 = (mean(d, "M.M1.TRAIN") + mean(d, "M.M1.NEW")) / 2, m2 = (mean(d, "M.M2.TRAIN") + mean(d, "M.M2.NEW")) / 2, m3 = (mean(d, "M.M3.TRAIN") + mean(d, "M.M3.NEW")) / 2, m4 = (mean(d, "M.M4.TRAIN") + mean(d, "M.M4.NEW")) / 2;
            md.append(String.format(Locale.ROOT, "\nSomme des variations de poids : %.1e (doit être 0).\n\n- M-H1 : M0 ≥ 0,85 **%s** [%.2f] ; M1 ≤ 0,60 **%s** [%.2f] ; M2 ≤ 0,60 **%s** [%.2f] ; M3 ≤ 0,60 **%s** [%.2f] ; M4 ≤ 0,30 **%s** [%.2f]\n- Rejet (M2 ou M3 ≥ 0,80) : %s\n", mean(d, "M.weightsDiff"),
                    m0 >= 0.85 ? "SATISFAIT" : "NON SATISFAIT", m0, m1 <= 0.60 ? "SATISFAIT" : "NON SATISFAIT", m1, m2 <= 0.60 ? "SATISFAIT" : "NON SATISFAIT", m2, m3 <= 0.60 ? "SATISFAIT" : "NON SATISFAIT", m3, m4 <= 0.30 ? "SATISFAIT" : "NON SATISFAIT", m4, (m2 >= 0.80 || m3 >= 0.80) ? "OUI : le gain ne vient pas du concept rappelé" : "non"));
        }
        Files.writeString(new File("experiments/focus/RECURSIVE_GENERALIZATION_RESULTS.md").toPath(), md.toString());
        System.out.println(md);
    }
}
