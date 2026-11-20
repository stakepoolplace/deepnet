package fr.rcrn.evaluation.baseline;

import fr.rcrn.concept.*;
import fr.rcrn.evaluation.EvaluationMetrics;
import fr.rcrn.graph.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.TemporalReasoner;
import fr.rcrn.world.*;

import java.util.*;

/** Baselines du raisonnement temporel : A (Transformer séquentiel, direct ou chaîne de pensée) et B (graphe statique). */
public final class TemporalBaselines {
    private TemporalBaselines() { }

    // =========================================================== A : Transformer séquentiel
    public static SequenceTransformer newA(TemporalTokens tk, int d, int heads, int layers, int dff, long seed) {
        return new SequenceTransformer(tk.size(), d, heads, layers, dff, TemporalTokens.MAX_LEN, seed);
    }

    public static List<ModelTrainer.Sample> samplesA(SequenceTransformer a, TemporalTokens tk, List<TemporalScenario> sc, boolean cot) {
        List<ModelTrainer.Sample> out = new ArrayList<>();
        for (TemporalScenario s : sc) {
            int[] full = tk.full(s, cot);
            int from = tk.input(s).length - 1;      // la prédiction commence au jeton SEP
            out.add(() -> a.lossFrom(full, from));
        }
        return out;
    }

    /** Exposition au vocabulaire d'un autre domaine SANS supervision de raisonnement : modèle de langue sur l'entrée. */
    public static List<ModelTrainer.Sample> exposureA(SequenceTransformer a, TemporalTokens tk, List<TemporalScenario> sc) {
        List<ModelTrainer.Sample> out = new ArrayList<>();
        for (TemporalScenario s : sc) {
            int[] in = tk.input(s);
            out.add(() -> a.lossFrom(in, 0));
        }
        return out;
    }

    public static EvaluationMetrics.Temporal evaluateA(SequenceTransformer a, TemporalTokens tk, List<TemporalScenario> sc, boolean cot) {
        EvaluationMetrics.Temporal t = new EvaluationMetrics.Temporal();
        t.n = sc.size();
        t.correctFlags = new boolean[t.n];
        long t0 = System.nanoTime();
        for (int i = 0; i < t.n; i++) {
            TemporalScenario s = sc.get(i);
            List<Integer> gen = a.generate(tk.input(s), 12, tk.id(TemporalTokens.END));
            boolean ok = tk.answer(gen, cot) == TemporalOracle.solve(s);
            t.correctFlags[i] = ok;
            if (ok) t.correct++;
            if (s.depth >= 2) t.deepN++;
            t.avgSteps += gen.size();
        }
        t.avgSteps /= t.n;
        t.inferenceMillis = (System.nanoTime() - t0) / 1e6 / t.n;
        Tape.reset();
        return t;
    }

    // ===================================================== B : réseau à graphe STATIQUE
    /**
     * Même encodeur, même moteur de composition, mêmes relations structurelles (REQUIRES), mêmes têtes de lecture que
     * RCRN, mais AUCUNE réification : la réponse est calculée en une passe par un regroupement pondéré (somme à portes)
     * des durées requises, puis lue sur l'ancre. Aucun concept nouveau n'est créé.
     */
    public static final class StaticGraphModel {
        public final RcrnConfig cfg;
        public final ParamStore ps = new ParamStore();
        public final ConceptEncoder encoder;
        public final ConceptComposer composer;
        private final Mlp gate, readout;
        private final Linear phi;
        public final TemporalReasoner heads;

        public StaticGraphModel(RcrnConfig cfg) {
            this.cfg = cfg;
            Random rnd = new Random(cfg.seed);
            encoder = new ConceptEncoder(ps, cfg.d, WorldVocabulary.entries(), rnd);
            composer = new ConceptComposer(ps, encoder, cfg.hidden, rnd);
            gate = new Mlp(ps, "b.gate", 2 * cfg.d + 1, cfg.hidden, 1, rnd);
            phi = new Linear(ps, "b.phi", cfg.d, cfg.d, rnd);
            readout = new Mlp(ps, "b.readout", 3 * cfg.d, cfg.hidden, TemporalReasoner.HOURS, rnd);
            heads = new TemporalReasoner(ps, cfg.d, cfg.hidden, rnd);
        }

        public static final class Result { public Mat loss; public int answer; public int nodes; }

        public Result run(TemporalScenario sc, boolean train) {
            ConceptGraph g = new ConceptGraph();
            List<Mat> losses = new ArrayList<>();
            ConceptComposer.Composed a = composer.composeNames(List.of(sc.anchorEvent, WorldVocabulary.AT_TIME, WorldVocabulary.hour(sc.anchorHour)));
            Concept anchor = new Concept("A0", sc.anchorEvent, ConceptType.PROPOSITION, EpistemicStatus.FACT, a.embedding);
            g.add(anchor);
            if (train) {
                losses.add(Ops.scale(LossFunctions.composition(composer, encoder, a, List.of(sc.anchorEvent, WorldVocabulary.AT_TIME, WorldVocabulary.hour(sc.anchorHour))), 0.5));
                losses.add(Ops.scale(Ops.crossEntropy(heads.hourLogits(a.embedding), sc.anchorHour), 0.5));
            }
            ConceptComposer.Composed gc = composer.composeNames(List.of(sc.goalConcept(), sc.anchorEvent, sc.domain));
            Mat goalVec = gc.embedding;
            Concept goal = new Concept("G", sc.goalConcept(), ConceptType.ABSTRACTION, EpistemicStatus.GOAL, goalVec);
            g.add(goal);
            Mat pooled = null;
            for (int i = 0; i < sc.facts.size(); i++) {
                TemporalScenario.DurationFact f = sc.facts.get(i);
                List<String> names = List.of(f.role, WorldVocabulary.HAS_DURATION, WorldVocabulary.dur(f.duration));
                ConceptComposer.Composed c = composer.composeNames(names);
                Concept dn = new Concept("D" + i, f.role, ConceptType.PROPOSITION, EpistemicStatus.FACT, c.embedding);
                g.add(dn);
                if (f.required) g.relate("G", dn.id, RelationType.REQUIRES);
                if (train) {
                    losses.add(Ops.scale(LossFunctions.composition(composer, encoder, c, names), 0.5));
                    losses.add(Ops.scale(Ops.crossEntropy(heads.durationLogits(c.embedding), f.duration), 0.5));
                }
                double req = g.hasRelation("G", dn.id, RelationType.REQUIRES) ? 1 : 0;
                Mat gt = Ops.sigmoid(gate.forward(Ops.concatCols(List.of(c.embedding, goalVec, Mat.row(req)))));       // [1x1]
                Mat contrib = Ops.matmul(gt, Ops.tanh(phi.forward(c.embedding)));                                       // [1xd]
                pooled = pooled == null ? contrib : Ops.add(pooled, contrib);
            }
            Mat logits = readout.forward(Ops.concatCols(List.of(a.embedding, pooled, goalVec)));
            if (train) losses.add(Ops.crossEntropy(logits, sc.answer()));
            Result r = new Result();
            r.answer = TemporalReasoner.argmax(logits);
            r.nodes = g.nodeCount();
            if (train) r.loss = LossFunctions.sum(losses);
            return r;
        }

        public List<ModelTrainer.Sample> samples(List<TemporalScenario> sc) {
            List<ModelTrainer.Sample> out = new ArrayList<>();
            for (TemporalScenario s : sc) out.add(() -> run(s, true).loss);
            return out;
        }

        /** Exposition au vocabulaire d'un autre domaine : uniquement les pertes d'ancrage (composition + lecture de valeur). */
        public List<ModelTrainer.Sample> exposure(List<TemporalScenario> sc) {
            List<ModelTrainer.Sample> out = new ArrayList<>();
            for (TemporalScenario s : sc) out.add(() -> {
                List<Mat> l = new ArrayList<>();
                List<String> an = List.of(s.anchorEvent, WorldVocabulary.AT_TIME, WorldVocabulary.hour(s.anchorHour));
                ConceptComposer.Composed a = composer.composeNames(an);
                l.add(LossFunctions.composition(composer, encoder, a, an));
                l.add(Ops.crossEntropy(heads.hourLogits(a.embedding), s.anchorHour));
                for (TemporalScenario.DurationFact f : s.facts) {
                    List<String> nm = List.of(f.role, WorldVocabulary.HAS_DURATION, WorldVocabulary.dur(f.duration));
                    ConceptComposer.Composed c = composer.composeNames(nm);
                    l.add(LossFunctions.composition(composer, encoder, c, nm));
                    l.add(Ops.crossEntropy(heads.durationLogits(c.embedding), f.duration));
                }
                return LossFunctions.sum(l);
            });
            return out;
        }

        public EvaluationMetrics.Temporal evaluate(List<TemporalScenario> sc) {
            EvaluationMetrics.Temporal t = new EvaluationMetrics.Temporal();
            t.n = sc.size();
            t.correctFlags = new boolean[t.n];
            long t0 = System.nanoTime();
            for (int i = 0; i < t.n; i++) {
                Tape.reset();
                Result r = run(sc.get(i), false);
                boolean ok = r.answer == TemporalOracle.solve(sc.get(i));
                t.correctFlags[i] = ok;
                if (ok) t.correct++;
                if (sc.get(i).depth >= 2) t.deepN++;
                t.avgNodes += r.nodes;
            }
            t.avgNodes /= t.n;
            t.inferenceMillis = (System.nanoTime() - t0) / 1e6 / t.n;
            Tape.reset();
            return t;
        }
    }
}
