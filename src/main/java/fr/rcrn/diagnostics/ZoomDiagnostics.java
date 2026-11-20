package fr.rcrn.diagnostics;

import fr.rcrn.evaluation.CestMetrics;
import fr.rcrn.neural.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.nio.file.Files;
import java.util.*;

/** Diagnostic des échecs résiduels du moteur de zoom (lecture seule : aucun réglage n'en est tiré sans nouveau pré-enregistrement). */
public final class ZoomDiagnostics {
    static final long[] SEEDS = { 1, 2, 3 };

    static Set<String> familiar(CestData data) {
        Set<String> t = new HashSet<>();
        for (CestSession s : data.train) for (CestScenario e : s.episodes) {
            for (CestFact f : e.facts) { t.add(f.subject); t.add(f.predicate); t.add(f.unitConcept); }
            t.add(e.goalConcept); t.add(e.goalSubject); t.add(e.domain);
        }
        return t;
    }

    public static void main(String[] args) throws Exception {
        if (args.length > 0 && args[0].equals("families")) { families(); return; }
        StringBuilder md = new StringBuilder("# Diagnostic des échecs résiduels du moteur de zoom\n\n");
        // (1) structure : quelle décision de compétence échoue (indice de pas) et que prédit-on ?
        md.append("## 1. Décision de compétence sur S1 (physique seul) : précision par indice de pas\n\nS1 = 2 pas de référence : pas 1 = ARITHMETIC, pas 2 = LOOKUP.\n\n| modèle | graine | pas 1 | pas 2 | prédit au pas 1 | prédit au pas 2 |\n|---|---|---|---|---|---|\n");
        for (String lab : List.of("Z0", "Z2", "Z0-p0")) for (long s : SEEDS) {
            CestModel m = CestModelSerializer.load(new File("experiments/models/transfer_" + lab + "_physical_seed" + s + ".json"));
            CestData data = new CestData(s, 500, CestData.Regime.PHYSICAL_ONLY);
            List<CestScenario> s1 = TransferBenchmark.subsets(data).get("S1");
            Stages st = Stages.run(m, s1, Set.of());
            Map<String, Integer> p1 = new TreeMap<>(), p2 = new TreeMap<>();
            CestReasoner rr = new CestReasoner(m);
            for (CestScenario sc : s1) { Tape.reset(); List<CestReasoner.StepTrace> tr = rr.run(sc, null, CestReasoner.Mode.TF, false).steps; if (tr.size() > 0) p1.merge(tr.get(0).skillPred, 1, Integer::sum); if (tr.size() > 1) p2.merge(tr.get(1).skillPred, 1, Integer::sum); }
            md.append(String.format(Locale.ROOT, "| %s | %d | %.2f | %.2f | %s | %s |\n", lab, s, st.stepAcc(0, 1), st.stepAcc(1, 1), p1, p2));
        }
        // (2) hypothèse « jetons non familiers » : les traiter au test comme des jetons anonymisés
        md.append("\n## 2. Hypothèse : les jetons jamais vus en raisonnement perturbent la lecture. Test SANS réentraînement : les traiter comme anonymisés (même traitement que le masquage d'identité de l'entraînement)\n\n| modèle | graine | S1 libre | S1 structure | S1 opération | NATIVE opération | NATIVE libre | NATIVE structure |\n|---|---|---|---|---|---|---|---|\n");
        for (String lab : List.of("Z0", "Z2")) for (long s : SEEDS) {
            CestModel m = CestModelSerializer.load(new File("experiments/models/transfer_" + lab + "_physical_seed" + s + ".json"));
            CestData data = new CestData(s, 500, CestData.Regime.PHYSICAL_ONLY);
            Set<String> fam = familiar(data);
            Set<String> unf = new HashSet<>();
            for (String t : m.encoder.names()) if (!fam.contains(t) && !t.startsWith("NUM_")) unf.add(t);
            List<CestScenario> s1 = TransferBenchmark.subsets(data).get("S1"), nat = TransferDiagnostics.scen(data.extraTests.get("TEMPORAL_NATIVE"));
            for (boolean on : new boolean[] { false, true }) {
                Set<String> u = on ? unf : Set.of();
                Stages a = Stages.run(m, s1, Set.of(), null, u), b = Stages.run(m, nat, Set.of(), null, u);
                md.append(String.format(Locale.ROOT, "| %s %s | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |\n", lab, on ? "(non familiers anonymisés)" : "(référence)", s, a.free(), a.skill(), a.op(), b.op(), b.free(), b.skill()));
            }
        }
        md.append("\n## 2b. TEMPORAL_NATIVE par profondeur et par opération attendue (Z0, ontologie correcte)\n\n| graine | sous-ensemble | n | opération | structure | argument B | libre |\n|---|---|---|---|---|---|---|\n");
        for (long s : SEEDS) {
            CestModel m = CestModelSerializer.load(new File("experiments/models/transfer_Z0_physical_seed" + s + ".json"));
            CestData data = new CestData(s, 500, CestData.Regime.PHYSICAL_ONLY);
            List<CestScenario> nat = TransferDiagnostics.scen(data.extraTests.get("TEMPORAL_NATIVE"));
            Map<String, List<CestScenario>> parts = new LinkedHashMap<>();
            for (CestScenario sc : nat) {
                int nm = 0; for (CestFact f : sc.facts) if (ScenarioSwap.isModifier(f)) nm++;
                String op = sc.gold.get(0).op.name();
                parts.computeIfAbsent("chaîne " + sc.depth + (nm > sc.depth ? " + distracteur modificateur" : "") + ", op " + op, k -> new ArrayList<>()).add(sc);
            }
            for (Map.Entry<String, List<CestScenario>> e : new TreeMap<>(parts).entrySet()) {
                Stages st = Stages.run(m, e.getValue(), Set.of());
                md.append(String.format(Locale.ROOT, "| %d | %s | %d | %.2f | %.2f | %.2f | %.2f |\n", s, e.getKey(), st.episodes, st.op(), st.skill(), st.ptrB(), st.free()));
            }
        }
        // (3) coût de l'anonymisation en régime principal : quelle famille perd ?
        md.append("\n## 3. Régime principal : réussite par famille (IID), Z0 (anonymisation 0,5) contre Z0-p0\n\n| modèle | graine | EXPLICIT | IMPLICIT_PHYS | IMPLICIT_TEMP | NESTED | NO_COMPUTE |\n|---|---|---|---|---|---|---|\n");
        for (String lab : List.of("Z0", "Z0RW", "Z2RW")) for (long s : SEEDS) {
            File fm = new File("experiments/models/transfer_" + lab + "_main_seed" + s + ".json");
            if (!fm.exists()) continue;
            CestModel m = CestModelSerializer.load(fm);
            CestData data = new CestData(s, 500, CestData.Regime.MAIN);
            CestMetrics.Result r = CestMetrics.evaluate(m, data.tests.get("IID"), true, false);
            md.append(String.format(Locale.ROOT, "| %s | %d | %.2f | %.2f | %.2f | %.2f | %.2f |\n", lab, s, r.family("EXPLICIT"), r.family("IMPLICIT_PHYS"), r.family("IMPLICIT_TEMP"), r.family("NESTED"), r.family("NO_COMPUTE")));
        }
        // (4) composition : où échoue Z0 / Z2 / A sur COMPOSITIONAL ?
        md.append("\n## 4. COMPOSITIONAL (régime principal) : étages par indice de pas (forçage)\n\n| modèle | graine | pas | n | argument A | argument B | compétence | opération |\n|---|---|---|---|---|---|---|---|\n");
        for (String lab : List.of("Z0", "Z2")) {
            long s = 1;
            File fm4 = new File("experiments/models/transfer_" + lab + "_main_seed" + s + ".json");
            if (!fm4.exists()) continue;
            CestModel m = CestModelSerializer.load(fm4);
            CestData data = new CestData(s, 500, CestData.Regime.MAIN);
            Stages st = Stages.run(m, TransferDiagnostics.scen(data.tests.get("COMPOSITIONAL")), Set.of());
            for (int t = 0; t < 5; t++) if (st.byStep[t][0] > 0) md.append(String.format(Locale.ROOT, "| %s | %d | %d | %d | %.2f | %.2f | %.2f | %.2f |\n", lab, s, t + 1, st.byStep[t][0], st.stepAcc(t, 2), st.stepAcc(t, 3), st.stepAcc(t, 1), st.stepAcc(t, 4)));
        }
        Files.writeString(new File("experiments/focus/zoom_failure_diagnostic.md").toPath(), md.toString());
        System.out.println(md);
    }

    static void families() throws Exception {
        StringBuilder md = new StringBuilder("## IID du régime principal : réussite par famille\n\n| modèle | graine | EXPLICIT | IMPLICIT_PHYS | IMPLICIT_TEMP | NESTED | NO_COMPUTE |\n|---|---|---|---|---|---|---|\n");
        for (String lab : List.of("Z0", "Z0RW", "Z2RW")) for (long s : SEEDS) {
            File fm = new File("experiments/models/transfer_" + lab + "_main_seed" + s + ".json");
            if (!fm.exists()) continue;
            CestMetrics.Result r = CestMetrics.evaluate(CestModelSerializer.load(fm), new CestData(s, 500, CestData.Regime.MAIN).tests.get("IID"), true, false);
            md.append(String.format(Locale.ROOT, "| %s | %d | %.2f | %.2f | %.2f | %.2f | %.2f |\n", lab, s, r.family("EXPLICIT"), r.family("IMPLICIT_PHYS"), r.family("IMPLICIT_TEMP"), r.family("NESTED"), r.family("NO_COMPUTE")));
        }
        System.out.println(md);
    }
}
