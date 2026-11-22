package fr.rcrn.cogloop.guide;

import fr.rcrn.cogloop.ctrl.Blind;
import fr.rcrn.cogloop.ctrl.CtrlAgent;
import fr.rcrn.cogloop.ctrl.CtrlNet;
import fr.rcrn.cogloop.diag.DiagIO;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.GreedyAgent;
import fr.rcrn.cogloop.env.agent.SearchAgent;

import java.io.PrintWriter;
import java.util.*;

/**
 * Evaluation. Usage : GuideMain <jeu> <variantes,...> <seedFrom> <seedTo> <fichier.csv>
 * Variantes sans modele : GREEDY, B84ORIG, B100, B300, DEFAULT, GREEDY_PRIORITY ; par modele : RANDOM, NET, NET_PRUNE3, POLICY (politique brute), NOIDLE (CONTROLE NON APPRIS).
 * Budget des recherches guidees : 84 evaluations, plafond dur. Le jeu TEST exige -Dguide.test=true (une seule fois, apres un verdict de validation favorable).
 */
public final class GuideMain {
    static final int BUDGET = 84;
    public static void main(String[] a) throws Exception {
        String set = a[0]; List<String> vars = Arrays.asList(a[1].split(",")); int s0 = Integer.parseInt(a[2]), s1 = Integer.parseInt(a[3]); String file = a[4];
        if (set.equals("TEST") && !Boolean.getBoolean("guide.test")) throw new IllegalStateException("TEST interdit sans -Dguide.test=true (pre-enregistrement : une seule evaluation, apres verdict favorable)");
        List<Instance> inst = DiagIO.sets().get(set);
        try (PrintWriter w = DiagIO.txt(GuideIO.OUT.resolve(file))) {
            w.println(GuideIO.header());
            for (String v : vars) {
                boolean perModel = List.of("RANDOM", "NET", "NET_PRUNE3", "POLICY", "NOIDLE").contains(v);
                for (int s = perModel ? s0 : 0; s <= (perModel ? s1 : 0); s++) {
                    long t0 = System.currentTimeMillis();
                    final CtrlNet net = perModel && !v.equals("RANDOM") ? GuideIO.model(s) : null;
                    final int seed = s;
                    List<GuideIO.Row> rows = GuideIO.run(set, inst, v, s, in -> make(v, net, seed));
                    for (var r : rows) w.println(GuideIO.csv(r));
                    w.flush();
                    long ok = rows.stream().filter(GuideIO.Row::success).count();
                    System.out.printf("%s %-16s modele %2d : %d/%d = %.3f (%d s)%n", set, v, s, ok, rows.size(), (double) ok / rows.size(), (System.currentTimeMillis() - t0) / 1000);
                }
            }
        }
    }

    static Agent make(String v, CtrlNet net, int seed) {
        return switch (v) {
            case "GREEDY" -> new GreedyAgent();
            case "B84ORIG" -> new SearchAgent(84);
            case "B100" -> new SearchAgent(100);
            case "B300" -> new SearchAgent(300);
            case "DEFAULT" -> new GuidedSearchAgent(BUDGET, Rankers.defaultOrder(), true, false);
            case "GREEDY_PRIORITY" -> new GuidedSearchAgent(BUDGET, Rankers.greedyPriority(), true, false);
            case "RANDOM" -> new RandomSeeded(seed);
            case "NET" -> new GuidedSearchAgent(BUDGET, new Rankers.NetRanker(net, "NET", 0), true, true);
            case "NET_PRUNE3" -> new GuidedSearchAgent(BUDGET, new Rankers.NetRanker(net, "NET_PRUNE3", 3), true, true);
            case "POLICY" -> Blind.wrap(new CtrlAgent(net, "POLICY"));
            case "NOIDLE" -> new NoIdlePolicy(net, "NOIDLE", true);
            default -> throw new IllegalArgumentException(v);
        };
    }

    /** RANDOM : la graine du modele fixe l'ordre aleatoire (appariement avec NET) ; le Ranker est fabrique a begin() pour utiliser la graine de l'agent = graine du modele. */
    static final class RandomSeeded implements Agent {
        private final int seed; private GuidedSearchAgent inner;
        RandomSeeded(int seed) { this.seed = seed; }
        @Override public String name() { return "GSEARCH_B84_RANDOM"; }
        @Override public void begin(Statement st, long agentSeed) { inner = new GuidedSearchAgent(BUDGET, Rankers.random(), true, false); inner.begin(st, seed); }
        @Override public Action act(Observation obs) { return inner.act(obs); }
        @Override public long evaluations() { return inner.evaluations(); }
        @Override public Map<String, Object> diagnostics() { return inner.diagnostics(); }
    }
}
