package fr.rcrn.cogloop.env.agent;

import fr.rcrn.cogloop.env.*;
import java.util.*;

/** Controle (a) : action uniformement tiree parmi les actions legales (WAIT compte pour une). Ne connait pas l'objectif. */
public final class RandomValidAgent implements Agent {
    private Random rng;
    @Override public String name() { return "RANDOM_VALID"; }
    @Override public void begin(Statement s, long seed) { rng = new Random(seed * 7919 + 13); }
    @Override public Action act(Observation obs) {
        List<Action> l = obs.legalActions();
        return l.get(rng.nextInt(l.size()));
    }
}
