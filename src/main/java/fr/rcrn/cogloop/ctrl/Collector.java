package fr.rcrn.cogloop.ctrl;

import fr.rcrn.cogloop.env.*;

import java.util.*;

/** Collecte d'episodes etiquetes (ENTRAINEMENT seulement). Expert = le solveur en ligne agit ; Politique = le reseau agit (DAgger). */
public final class Collector {
    private Collector() {}

    public static final int MAX_STEPS = 120;

    /** Episode expert : le solveur en ligne (etiquette) choisit aussi l'action executee. */
    public static List<Step> expert(Instance in, boolean useGoal, long labelBudget) {
        final List<Step> out = new ArrayList<>();
        Agent a = new Agent() {
            StepBuilder sb; Statement st;
            @Override public String name() { return "EXPERT"; }
            @Override public void begin(Statement s, long seed) { st = s; sb = new StepBuilder(s, useGoal); }
            @Override public Action act(Observation obs) {
                Step step = sb.build(Blind.of(obs));
                if (out.size() >= MAX_STEPS) return Action.WAIT;
                Teacher.label(st, obs.state(), sb, step, labelBudget);
                out.add(step);
                int idx = step.target == null ? firstValid(step) : Teacher.firstAction(step);
                Action act = sb.decode(idx);
                sb.record(act);
                return act;
            }
        };
        Episode.run(in.scenario, in.id, a, 1L, Renderer.Paraphrases.TRAIN, 7001L);
        return out;
    }

    static int firstValid(Step s) { for (int j = 0; j < s.valid.length; j++) if (s.valid[j]) return j; return 0; }

    /** Episode de politique (DAgger) : le reseau agit (argmax), l'etiquette vient du solveur depuis l'etat visite. */
    public static List<Step> policy(Instance in, CtrlNet net, long labelBudget) {
        final List<Step> out = new ArrayList<>();
        final Observation[] cur = new Observation[1];
        final CtrlAgent[] ag = new CtrlAgent[1];
        ag[0] = new CtrlAgent(net, "DAGGER").chooser((step, lg) -> {
            int best = -1;
            for (int j = 0; j < lg.length; j++) if (step.valid[j] && (best < 0 || lg[j] > lg[best])) best = j;
            best = Math.max(best, 0);
            if (out.size() < MAX_STEPS) {
                Teacher.label(in.scenario.statement, cur[0].state(), ag[0].builder(), step, labelBudget);
                out.add(step);
            }
            return best;
        });
        Agent wrapper = new Agent() {
            @Override public String name() { return "DAGGER"; }
            @Override public void begin(Statement s, long seed) { ag[0].begin(s, seed); }
            @Override public Action act(Observation obs) { cur[0] = obs; return ag[0].act(Blind.of(obs)); }
        };
        Episode.run(in.scenario, in.id, wrapper, 1L, Renderer.Paraphrases.TRAIN, 7001L);
        return out;
    }
}
