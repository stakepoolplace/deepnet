package fr.rcrn.cogloop.env.agent;

import fr.rcrn.cogloop.env.*;
import java.util.*;

/**
 * Controle (a') : aleatoire "focalise" (reference non planche). Uniforme parmi {START legaux de taches de la fermeture de l'objectif, WAIT} ;
 * en surcharge, ABORT uniforme. Il connait la fermeture de l'objectif mais ni l'ordre, ni les durees, ni l'anticipation.
 */
public final class RandomFocusedAgent implements Agent {
    private Random rng; private Statement st;
    @Override public String name() { return "RANDOM_FOCUSED"; }
    @Override public void begin(Statement s, long seed) { st = s; rng = new Random(seed * 104729 + 7); }
    @Override public Action act(Observation obs) {
        Set<String> need = Needs.needed(st, obs.state());
        List<Action> l = new ArrayList<>();
        for (Action a : obs.legalActions()) {
            if (a.type() == ActionType.ABORT && (obs.state().overcommitted() || !need.contains(a.task()))) l.add(a);
            else if (a.type() == ActionType.START && need.contains(a.task())) l.add(a);
        }
        if (!obs.state().overcommitted()) l.add(Action.WAIT);
        return l.get(rng.nextInt(l.size()));
    }
}
