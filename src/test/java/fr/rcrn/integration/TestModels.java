package fr.rcrn.integration;

import fr.rcrn.evaluation.*;
import fr.rcrn.neural.*;
import fr.rcrn.world.*;

import java.util.*;

/** Modèles entraînés UNE fois par exécution des tests (graines fixes, reproductibles). */
public final class TestModels {
    private TestModels() { }

    private static RcrnModel temporal;
    private static ExperimentData temporalData;
    private static ContextModel context, contextNoAttention;
    private static PlanningModel planning;
    private static KnowledgeModel knowledge;

    public static synchronized ExperimentData temporalData() {
        if (temporalData == null) temporalData = new ExperimentData(7, 500);
        return temporalData;
    }

    public static synchronized RcrnModel temporal() {
        if (temporal == null) {
            RcrnConfig cfg = new RcrnConfig();
            cfg.seed = 7;
            RcrnModel m = new RcrnModel(cfg);
            ExperimentData d = temporalData();
            List<ModelTrainer.Sample> samples = new ArrayList<>(ModelTrainer.temporalSamples(m, d.train));
            for (TemporalScenario s : d.exposure) samples.add(() -> TemporalGrounding.loss(m, s));
            ModelTrainer.train(m.ps, samples, 20, cfg.batchSize, cfg.lr, cfg.clipNorm, 7,
                    ps -> EvaluationMetrics.temporal(m, d.validation).accuracy(), 2, null);
            temporal = m;
        }
        return temporal;
    }

    public static synchronized ContextModel context(boolean contextual) {
        ContextModel cached = contextual ? context : contextNoAttention;
        if (cached == null) {
            RcrnConfig cfg = new RcrnConfig();
            cfg.seed = 7;
            if (!contextual) { cfg.useRelations = false; cfg.useContext = false; }
            ContextModel cm = new ContextModel(cfg);
            Random rnd = new Random(7);
            List<String[]> combos = new ArrayList<>();
            for (String v : List.of("VOITURE", "TAXI")) for (String c : ContextWorld.CONTEXTS) combos.add(new String[] { v, c });
            combos.add(new String[] { "BUS", ContextWorld.OUTSIDE });
            List<ModelTrainer.Sample> ss = new ArrayList<>();
            for (int i = 0; i < 600; i++) {
                String[] cb = combos.get(rnd.nextInt(combos.size()));
                List<String> cand = ContextModel.candidates(rnd);
                Set<String> rel = new HashSet<>(ContextWorld.RELEVANT.get(cb[1]));
                ss.add(() -> cm.loss(cb[0], cb[1], cand, rel));
            }
            ModelTrainer.train(cm.ps, ss, 40, 16, cfg.lr, cfg.clipNorm, 7, null, 100, null);
            if (contextual) context = cm; else contextNoAttention = cm;
            cached = cm;
        }
        return cached;
    }

    public static synchronized PlanningModel planning() {
        if (planning == null) {
            RcrnConfig cfg = new RcrnConfig();
            cfg.seed = 7;
            PlanningModel pm = new PlanningModel(cfg);
            List<PlanningDataset.Sample> samples = PlanningDataset.build(PlanningDataset.scenarios(107, 250, ScenarioGenerator.Split.TRAIN));
            List<ModelTrainer.Sample> ss = new ArrayList<>();
            for (PlanningDataset.Sample s : samples) ss.add(() -> pm.imitationLoss(s.scenario(), s.state(), s.optimal()));
            ModelTrainer.train(pm.ps, ss, 20, cfg.batchSize, cfg.lr, cfg.clipNorm, 7, null, 100, null);
            planning = pm;
        }
        return planning;
    }

    public static synchronized KnowledgeModel knowledge() {
        if (knowledge == null) {
            RcrnConfig cfg = new RcrnConfig();
            cfg.seed = 7;
            KnowledgeModel km = new KnowledgeModel(cfg);
            List<ConflictData.Pair> pairs = ConflictData.generate(57, 3000);
            List<ModelTrainer.Sample> ss = new ArrayList<>();
            for (ConflictData.Pair p : pairs) if (!ConflictData.heldOut(p))
                ss.add(() -> fr.rcrn.neural.ad.Ops.bceLogits(km.conflictLogit(km.proposition(p.a()), km.proposition(p.b())), new double[] { p.conflict() ? 1 : 0 }));
            ModelTrainer.train(km.ps, ss.subList(0, Math.min(1500, ss.size())), 30, 16, cfg.lr, cfg.clipNorm, 7, null, 100, null);
            knowledge = km;
        }
        return knowledge;
    }
}
