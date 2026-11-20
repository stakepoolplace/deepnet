package fr.rcrn.neural;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.concept.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.world.*;

import java.util.*;

/**
 * Planificateur neuronal d'actions. Les faits d'état, les faits du but et les actions sont des concepts COMPOSÉS par le
 * réseau (prédicat/schéma + arguments). Chaque action candidate interroge l'état par attention contextuelle (biais
 * de relation : partage d'arguments) puis est notée ; le validateur (WorldSimulator) décide de l'exécutabilité, pas le réseau.
 */
public final class PlanningModel {
    public static final int NREL_STATE = 2, NREL_GOAL = 1;
    public final RcrnConfig cfg;
    public final ParamStore ps = new ParamStore();
    public final ConceptEncoder encoder;
    public final ConceptComposer composer;
    private final ContextualAttention attnState, attnGoal;
    private final Mlp scorer;

    public PlanningModel(RcrnConfig cfg) {
        this.cfg = cfg;
        Random rnd = new Random(cfg.seed);
        encoder = new ConceptEncoder(ps, cfg.d, WorldVocabulary.entries(), rnd);
        composer = new ConceptComposer(ps, encoder, cfg.hidden, rnd);
        attnState = new ContextualAttention(ps, "plan.state", cfg.d, cfg.heads, NREL_STATE, cfg.useRelations, cfg.useContext, rnd);
        attnGoal = new ContextualAttention(ps, "plan.goal", cfg.d, cfg.heads, NREL_GOAL, cfg.useRelations, cfg.useContext, rnd);
        scorer = new Mlp(ps, "plan.score", 4 * cfg.d, cfg.hidden, 1, rnd);
    }

    public long parameterCount() { return ps.count(); }

    private Mat embedFact(Fact f, Map<Fact, Mat> cache) {
        return cache.computeIfAbsent(f, k -> {
            List<String> names = new ArrayList<>();
            names.add(k.pred());
            names.addAll(k.args());
            return composer.composeNames(names).embedding;
        });
    }

    private Mat embedAction(GroundAction a) {
        List<String> names = new ArrayList<>();
        names.add(a.schema());
        names.addAll(a.args());
        return composer.composeNames(names).embedding;
    }

    private static boolean share(Collection<String> a, Collection<String> b) {
        for (String x : a) if (b.contains(x)) return true;
        return false;
    }

    /** Logits [1 × nActions] sur toutes les actions instanciées du scénario (applicables ou non). */
    public Mat scoreActions(PlanningScenario sc, WorldState st) {
        Map<Fact, Mat> cache = new HashMap<>();
        List<Fact> facts = new ArrayList<>(st.facts());
        List<Mat> fe = new ArrayList<>(), ge = new ArrayList<>(), ae = new ArrayList<>();
        for (Fact f : facts) fe.add(embedFact(f, cache));
        for (Fact f : sc.goal) ge.add(embedFact(f, cache));
        for (GroundAction a : sc.actions) ae.add(embedAction(a));
        Mat K = Ops.concatRows(fe), G = Ops.concatRows(ge), Q = Ops.concatRows(ae);
        int nA = sc.actions.size(), nF = facts.size(), nG = sc.goal.size();
        Set<String> goalEntities = new HashSet<>();
        for (Fact f : sc.goal) goalEntities.addAll(f.args());

        double[][][] relS = new double[NREL_STATE][nA][nF], relG = new double[NREL_GOAL][nA][nG];
        for (int a = 0; a < nA; a++) {
            List<String> args = sc.actions.get(a).args();
            for (int f = 0; f < nF; f++) {
                relS[0][a][f] = share(args, facts.get(f).args()) ? 1 : 0;
                relS[1][a][f] = share(goalEntities, facts.get(f).args()) ? 1 : 0;
            }
            for (int g = 0; g < nG; g++) relG[0][a][g] = share(args, sc.goal.get(g).args()) ? 1 : 0;
        }
        Mat goalVec = Ops.meanRows(G);
        Mat domain = encoder.embed(sc.domain);
        Mat ctxS = attnState.forward(Q, K, relS, domain, goalVec, null).out;
        Mat ctxG = attnGoal.forward(Q, G, relG, domain, goalVec, null).out;
        Mat in = Ops.concatCols(List.of(Q, ctxS, ctxG, Ops.repeatRows(goalVec, nA)));
        return Ops.transpose(scorer.forward(in));            // [1 × nA]
    }

    /** Perte d'imitation (cibles douces : distribution uniforme sur les premières actions optimales). */
    public Mat imitationLoss(PlanningScenario sc, WorldState st, List<GroundAction> optimal) {
        Mat logits = scoreActions(sc, st);
        double[][] t = new double[1][sc.actions.size()];
        for (GroundAction a : optimal) t[0][sc.actions.indexOf(a)] = 1.0 / optimal.size();
        return Ops.softCrossEntropyRows(logits, t);
    }

    public int bestAction(PlanningScenario sc, WorldState st) {
        Mat l = scoreActions(sc, st);
        int b = 0;
        for (int j = 1; j < l.c; j++) if (l.v[j] > l.v[b]) b = j;
        return b;
    }
}
