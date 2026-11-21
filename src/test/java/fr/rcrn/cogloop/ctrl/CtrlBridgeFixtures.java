package fr.rcrn.cogloop.ctrl;

import fr.rcrn.cogloop.env.*;

import java.util.*;

/** Fixture publique (utilisee par les tests du pont) : a -> b -> c ; d independant ; ressource r (cap 1) ; stock s (1). */
public final class CtrlBridgeFixtures {
    private CtrlBridgeFixtures() {}
    public static Statement tiny(int deadline, List<String> goal) {
        List<TaskSpec> t = List.of(
            new TaskSpec("a", List.of(), List.of(new Mode(2, new int[]{1})), new int[]{1}, new int[]{0}),
            new TaskSpec("b", List.of("a"), List.of(new Mode(1, new int[]{1}), new Mode(3, new int[]{0})), new int[]{0}, new int[]{0}),
            new TaskSpec("c", List.of("b"), List.of(new Mode(1, new int[]{1})), new int[]{0}, new int[]{1}),
            new TaskSpec("d", List.of(), List.of(new Mode(1, new int[]{1})), new int[]{0}, new int[]{0}));
        return new Statement(List.of(new ResourceSpec("r", 1)), List.of(new StockSpec("s", 1)), t, goal, deadline);
    }
}
