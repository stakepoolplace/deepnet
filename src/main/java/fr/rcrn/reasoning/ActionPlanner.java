package fr.rcrn.reasoning;

import fr.rcrn.neural.PlanningModel;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.world.*;

import java.util.ArrayList;
import java.util.List;

/**
 * Planificateur d'actions : le RÉSEAU propose, à chaque pas, l'action la plus plausible parmi les actions instanciées du
 * scénario ; le VALIDATEUR (simulateur) vérifie ensuite les préconditions et applique les effets. Les deux décisions sont
 * enregistrées séparément pour pouvoir mesurer ce que le réseau a réellement appris.
 */
public final class ActionPlanner {
    /** Un pas : action proposée par le réseau et verdict du validateur. */
    public record Step(GroundAction proposed, boolean executable) { }

    public static final class Plan {
        public final List<Step> steps = new ArrayList<>();
        public boolean goalReached;
        /** Toutes les actions proposées étaient exécutables. */
        public boolean valid = true;
    }

    private final PlanningModel model;

    public ActionPlanner(PlanningModel model) { this.model = model; }

    public Plan plan(PlanningScenario sc, int maxSteps) {
        Plan p = new Plan();
        WorldState st = sc.initial;
        for (int i = 0; i < maxSteps && !WorldSimulator.goalReached(st, sc.goal); i++) {
            Tape.reset();
            GroundAction a = sc.actions.get(model.bestAction(sc, st));
            boolean ok = WorldSimulator.applicable(st, a);
            p.steps.add(new Step(a, ok));
            if (!ok) { p.valid = false; break; }
            st = WorldSimulator.apply(st, a);
        }
        p.goalReached = p.valid && WorldSimulator.goalReached(st, sc.goal);
        Tape.reset();
        return p;
    }
}
