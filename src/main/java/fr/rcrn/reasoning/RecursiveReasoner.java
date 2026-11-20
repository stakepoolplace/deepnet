package fr.rcrn.reasoning;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.concept.*;
import fr.rcrn.graph.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.world.TemporalScenario;
import fr.rcrn.world.WorldVocabulary;

import java.util.*;

/**
 * Boucle de raisonnement récursif sur un graphe de concepts. À chaque cycle :
 *   1. activation des concepts pertinents (attention contextuelle, pointeur « opérande temporel ») ;
 *   2. interaction : second pointeur « opérande de durée » conditionné par le premier ;
 *   3. proposition candidate : composition neuronale (opérande temporel + durée + opération) ;
 *   4. évaluation neuronale de la proposition ;
 *   5. réification : la pensée devient un NOUVEAU concept du graphe (embedding calculé, aucun poids modifié) ;
 *   6. mise à jour du graphe (arêtes DERIVED_FROM) et du contrôleur récurrent ;
 *   7. le pointeur « durée » désigne <NULL> quand plus rien n'est à composer : arrêt.
 * Aucune verbalisation : les pensées sont des identifiants de concepts et des vecteurs.
 */
public final class RecursiveReasoner {
    private final RcrnModel m;

    public RecursiveReasoner(RcrnModel model) { this.m = model; }

    public static final class Result {
        public Mat loss;                       // null en inférence
        public final List<Thought> thoughts = new ArrayList<>();
        public int answer;
        public ConceptGraph graph;
        public boolean stoppedByNull;
        public boolean reusedDerived;
    }

    private static final String GOAL = "G", NULL_ID = "N0", ANCHOR = "A0";

    public Result run(TemporalScenario sc, boolean train) {
        RcrnConfig cfg = m.cfg;
        ConceptGraph g = new ConceptGraph();
        List<Mat> losses = new ArrayList<>();
        Result res = new Result();
        res.graph = g;
        Random rnd = m.rnd;

        // ---------------------------------------------------------- faits (composés par le réseau)
        Concept anchor = addFact(g, ANCHOR, sc.anchorEvent, WorldVocabulary.AT_TIME, WorldVocabulary.hour(sc.anchorHour), losses, train);
        if (train) losses.add(LossFunctions.weighted(Ops.crossEntropy(m.temporal.hourLogits(anchor.embedding), sc.anchorHour), 0.5));
        Map<TemporalScenario.DurationFact, String> idOf = new IdentityHashMap<>();
        List<String> durIds = new ArrayList<>();
        for (int i = 0; i < sc.facts.size(); i++) {
            TemporalScenario.DurationFact f = sc.facts.get(i);
            Concept d = addFact(g, "D" + i, f.role, WorldVocabulary.HAS_DURATION, WorldVocabulary.dur(f.duration), losses, train);
            idOf.put(f, d.id);
            durIds.add(d.id);
            if (train) losses.add(LossFunctions.weighted(Ops.crossEntropy(m.temporal.durationLogits(d.embedding), f.duration), 0.5));
        }
        ConceptComposer.Composed gc = m.composer.composeNames(List.of(sc.goalConcept(), sc.anchorEvent, sc.domain));
        Concept goal = new Concept(GOAL, sc.goalConcept(), ConceptType.ABSTRACTION, EpistemicStatus.GOAL, gc.embedding);
        g.add(goal);
        Concept nul = new Concept(NULL_ID, WorldVocabulary.NULL, ConceptType.ABSTRACTION, EpistemicStatus.FACT, m.encoder.embed(WorldVocabulary.NULL));
        g.add(nul);

        // ------------------------------------- relations STRUCTURELLES fournies par le générateur (non prédites)
        List<TemporalScenario.DurationFact> chain = sc.requiredInChainOrder();
        RelationType orderRel = sc.direction == TemporalScenario.Direction.BACKWARD ? RelationType.BEFORE : RelationType.AFTER;
        String tip = ANCHOR;
        for (TemporalScenario.DurationFact f : chain) {
            String id = idOf.get(f);
            g.relate(GOAL, id, RelationType.REQUIRES);
            g.relate(id, tip, orderRel);
            tip = id;
        }

        Mat ctx = m.encoder.embed(sc.domain);
        Mat goalVec = goal.embedding;
        // Mémoire du raisonnement : le GRAPHE (consommé/dérivé/relations). L'état récurrent est optionnel (variante C0).
        Mat state = cfg.useRecurrentState ? Ops.tanh(m.ctrlInit.forward(Ops.concatCols(List.of(goalVec, ctx)))) : new Mat(1, cfg.d);

        Concept timeTip = anchor;
        int done = 0, steps = 0;
        for (int step = 1; step <= cfg.maxSteps; step++) {
            List<Concept> order = g.concepts();
            boolean[] mask = new boolean[order.size()];
            for (int j = 0; j < mask.length; j++) mask[j] = !order.get(j).id.equals(GOAL);
            Mat K = embeddings(order);

            // ---- pointeur 1 : opérande temporel
            Mat q1 = m.queryTime.forward(Ops.concatCols(List.of(state, goalVec)));
            ContextualAttention.Result r1 = m.attnTime.forward(q1, K, features(g, order, null), ctx, goalVec, mask);
            Concept timeOp;
            if (train) {
                timeOp = timeTip;
                losses.add(Ops.nll(r1.weights, indexOf(order, timeOp.id)));
            } else {
                timeOp = order.get(argmax(r1.weights, mask));
            }
            String tipDur = tipDuration(timeOp);

            // ---- pointeur 2 : opérande de durée (ou <NULL> = terminer)
            Mat q2 = m.queryDuration.forward(Ops.concatCols(List.of(state, goalVec, timeOp.embedding)));
            ContextualAttention.Result r2 = m.attnDuration.forward(q2, K, features(g, order, tipDur), ctx, goalVec, mask);
            steps++;
            Concept durOp;
            double conf;
            if (train) {
                String goldId = done < chain.size() ? idOf.get(chain.get(done)) : NULL_ID;
                losses.add(Ops.nll(r2.weights, indexOf(order, goldId)));
                durOp = g.get(goldId);
                conf = r2.weights.v[indexOf(order, goldId)];
            } else {
                int a = argmax(r2.weights, mask);
                durOp = order.get(a);
                conf = r2.weights.v[a];
            }
            if (durOp.id.equals(NULL_ID)) { res.stoppedByNull = true; break; }

            // ---- opération, composition, évaluation
            double before = g.hasRelation(durOp.id, tipDur, RelationType.BEFORE) ? 1 : 0;
            double after = g.hasRelation(durOp.id, tipDur, RelationType.AFTER) ? 1 : 0;
            int goldOp = sc.direction == TemporalScenario.Direction.BACKWARD ? TemporalReasoner.SUB : TemporalReasoner.ADD;
            Mat opLogits = m.temporal.operationLogits(timeOp.embedding, durOp.embedding, before, after);
            int op = goldOp;
            if (train) losses.add(LossFunctions.weighted(Ops.crossEntropy(opLogits, goldOp), 0.5));
            else op = TemporalReasoner.argmax(opLogits);

            // candidats multiples en inférence : on évalue les meilleurs et on garde le plus plausible
            if (!train && cfg.useEvaluator && cfg.evaluatorCandidates > 1) {
                Concept best = chooseByEvaluation(g, order, mask, r2.weights, timeOp, tipDur, state);
                if (best != null) {
                    durOp = best;
                    before = g.hasRelation(durOp.id, tipDur, RelationType.BEFORE) ? 1 : 0;
                    after = g.hasRelation(durOp.id, tipDur, RelationType.AFTER) ? 1 : 0;
                    op = TemporalReasoner.argmax(m.temporal.operationLogits(timeOp.embedding, durOp.embedding, before, after));
                }
            }
            String opName = op == TemporalReasoner.SUB ? WorldVocabulary.BEFORE_BY : WorldVocabulary.AFTER_BY;
            ConceptComposer.Composed prop = m.composer.compose(List.of(timeOp.id, durOp.id),
                    List.of(timeOp.embedding, durOp.embedding, m.encoder.embed(opName)));
            Mat emb = m.reifier.project(prop);
            Mat hourLogits = m.temporal.hourLogits(emb);
            int decoded = TemporalReasoner.argmax(hourLogits);
            Mat plausLogit = m.evaluator.logit(emb, timeOp.embedding, durOp.embedding);
            if (train) {
                losses.add(Ops.crossEntropy(hourLogits, sc.gold.get(done).resultHour));
                losses.add(LossFunctions.weighted(Ops.bceLogits(plausLogit, new double[] { 1.0 }), 0.3));
                Concept wrong = wrongDuration(g, durIds, durOp.id, rnd);
                if (wrong != null) {
                    ConceptComposer.Composed pw = m.composer.compose(List.of(timeOp.id, wrong.id),
                            List.of(timeOp.embedding, wrong.embedding, m.encoder.embed(opName)));
                    Mat wl = m.evaluator.logit(m.reifier.project(pw), timeOp.embedding, wrong.embedding);
                    losses.add(LossFunctions.weighted(Ops.bceLogits(wl, new double[] { 0.0 }), 0.3));
                }
            }
            double plaus = 1.0 / (1.0 + Math.exp(-plausLogit.v[0]));
            Concept c = m.reifier.commit(g, prop, emb, ConceptType.PROPOSITION,
                    "PENSEE_" + step, "COMPOSE_TEMPORAL", step, EpistemicStatus.HYPOTHESIS, plaus);
            c.decodedValue = decoded;
            c.subject = timeOp.id; c.predicate = opName; c.object = durOp.id;
            boolean reused = timeOp.isDerived();
            res.reusedDerived |= reused;
            res.thoughts.add(new Thought(step, timeOp.id, durOp.id, op == TemporalReasoner.SUB, c.id, decoded, conf, plaus, reused));
            timeTip = c;
            if (cfg.useRecurrentState) state = Ops.tanh(m.ctrlUpdate.forward(Ops.concatCols(List.of(state, emb))));
            done++;
        }
        if (res.thoughts.isEmpty()) res.answer = TemporalReasoner.argmax(m.temporal.hourLogits(anchor.embedding));
        else res.answer = res.thoughts.get(res.thoughts.size() - 1).decodedValue();
        if (train) {
            Mat sum = LossFunctions.sum(losses);
            res.loss = Ops.scale(sum, 1.0 / Math.max(1, steps));
        }
        return res;
    }

    // ------------------------------------------------------------------ utilitaires
    private Concept addFact(ConceptGraph g, String id, String subject, String pred, String object, List<Mat> losses, boolean train) {
        List<String> names = List.of(subject, pred, object);
        ConceptComposer.Composed c = m.composer.composeNames(names);
        if (train) losses.add(LossFunctions.weighted(LossFunctions.composition(m.composer, m.encoder, c, names), 0.5));
        Concept f = new Concept(id, subject + ":" + object, ConceptType.PROPOSITION, EpistemicStatus.FACT, c.embedding);
        f.subject = subject; f.predicate = pred; f.object = object;
        g.add(f);
        return f;
    }

    private Mat embeddings(List<Concept> order) {
        List<Mat> rows = new ArrayList<>();
        for (Concept c : order) rows.add(c.embedding);
        return Ops.concatRows(rows);
    }

    private static int indexOf(List<Concept> order, String id) {
        for (int i = 0; i < order.size(); i++) if (order.get(i).id.equals(id)) return i;
        throw new IllegalStateException("nœud introuvable : " + id);
    }

    /** Dernière durée consommée par la dérivation qui a produit ce concept (l'ancre pour un fait de départ). */
    private static String tipDuration(Concept timeOp) {
        if (timeOp.provenance != null && timeOp.provenance.sources().size() >= 2) return timeOp.provenance.sources().get(1);
        return timeOp.id;
    }

    /** Caractéristiques OBSERVABLES du graphe (relations typées, provenance) : rel[r][0][j]. */
    private double[][][] features(ConceptGraph g, List<Concept> order, String tipDurId) {
        int nk = order.size();
        double[][][] rel = new double[RcrnModel.NREL][1][nk];
        for (int j = 0; j < nk; j++) {
            Concept c = order.get(j);
            rel[0][0][j] = g.hasRelation(GOAL, c.id, RelationType.REQUIRES) ? 1 : 0;
            rel[1][0][j] = c.isDerived() ? 1 : 0;
            rel[2][0][j] = g.sources(c.id, RelationType.DERIVED_FROM).isEmpty() ? 0 : 1;
            rel[3][0][j] = c.id.equals(NULL_ID) ? 1 : 0;
            if (tipDurId != null) {
                rel[4][0][j] = g.hasRelation(c.id, tipDurId, RelationType.BEFORE) ? 1 : 0;
                rel[5][0][j] = g.hasRelation(c.id, tipDurId, RelationType.AFTER) ? 1 : 0;
            }
        }
        return rel;
    }

    private static int argmax(Mat row, boolean[] mask) {
        int b = -1;
        for (int j = 0; j < row.c; j++) if (mask[j] && (b < 0 || row.v[j] > row.v[b])) b = j;
        return b;
    }

    private Concept wrongDuration(ConceptGraph g, List<String> durIds, String correctId, Random rnd) {
        List<String> others = new ArrayList<>();
        for (String id : durIds) if (!id.equals(correctId)) others.add(id);
        if (others.isEmpty()) return null;
        return g.get(others.get(rnd.nextInt(others.size())));
    }

    /** Évalue les meilleurs candidats d'opérande de durée et retourne le plus plausible (null = garder l'argmax). */
    private Concept chooseByEvaluation(ConceptGraph g, List<Concept> order, boolean[] mask, Mat w, Concept timeOp,
                                       String tipDur, Mat state) {
        Integer[] idx = new Integer[order.size()];
        for (int i = 0; i < idx.length; i++) idx[i] = i;
        Arrays.sort(idx, (a, b) -> Double.compare(w.v[b], w.v[a]));
        Concept bestC = null;
        double bestScore = -1;
        int taken = 0;
        for (int k = 0; k < idx.length && taken < m.cfg.evaluatorCandidates; k++) {
            Concept c = order.get(idx[k]);
            if (!mask[idx[k]] || c.id.equals(NULL_ID)) continue;
            taken++;
            double before = g.hasRelation(c.id, tipDur, RelationType.BEFORE) ? 1 : 0;
            double after = g.hasRelation(c.id, tipDur, RelationType.AFTER) ? 1 : 0;
            int op = TemporalReasoner.argmax(m.temporal.operationLogits(timeOp.embedding, c.embedding, before, after));
            String opName = op == TemporalReasoner.SUB ? WorldVocabulary.BEFORE_BY : WorldVocabulary.AFTER_BY;
            ConceptComposer.Composed pr = m.composer.compose(List.of(timeOp.id, c.id), List.of(timeOp.embedding, c.embedding, m.encoder.embed(opName)));
            Mat emb = m.reifier.project(pr);
            double plaus = 1.0 / (1.0 + Math.exp(-m.evaluator.logit(emb, timeOp.embedding, c.embedding).v[0]));
            double score = w.v[idx[k]] * plaus;
            if (score > bestScore) { bestScore = score; bestC = c; }
        }
        return bestC;
    }
}
