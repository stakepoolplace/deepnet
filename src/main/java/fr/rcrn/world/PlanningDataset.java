package fr.rcrn.world;

import java.util.*;

/** Échantillons de planification : (scénario, état courant, premières actions optimales) le long d'un plan optimal. */
public final class PlanningDataset {
    public record Sample(PlanningScenario scenario, WorldState state, List<GroundAction> optimal) { }

    private PlanningDataset() { }

    public static List<Sample> build(List<PlanningScenario> scenarios) {
        List<Sample> out = new ArrayList<>();
        for (PlanningScenario sc : scenarios) {
            WorldState st = sc.initial;
            List<GroundAction> plan = sc.optimalPlan();
            for (GroundAction step : plan) {
                List<GroundAction> opt = WorldSimulator.optimalFirstActions(st, sc.goal, sc.actions, 12);
                if (opt.isEmpty()) break;
                out.add(new Sample(sc, st, opt));
                st = WorldSimulator.apply(st, step);
            }
        }
        return out;
    }

    public static List<PlanningScenario> scenarios(long seed, int n, ScenarioGenerator.Split split) {
        ScenarioGenerator g = new ScenarioGenerator(seed);
        List<PlanningScenario> out = new ArrayList<>();
        while (out.size() < n) {
            PlanningScenario s = g.any(split);
            if (s.solvable() && s.optimalLength > 0) out.add(s);
        }
        return out;
    }
}
