package fr.rcrn.cogloop.ctrl;

import fr.rcrn.cogloop.env.*;

/**
 * Separation appris/calcule : le controleur n'a acces qu'a (temps, nouveau tick, evenements). L'etat exact et le masque de legalite
 * sont REMPLACES par des pieges qui levent une exception.
 */
public final class Blind {
    private Blind() {}

    public static Observation of(Observation o) {
        return new Observation(o.time, o.newTick, o.events, null,
                () -> { throw new IllegalStateException("legalActions() interdit au controleur"); }, null, 0L);
    }

    /** Agent aveugle enveloppant un agent : toute lecture de state()/legalActions() par le controleur est impossible (state() = null). */
    public static Agent wrap(Agent inner) {
        return new Agent() {
            @Override public String name() { return inner.name(); }
            @Override public void begin(Statement s, long seed) { inner.begin(s, seed); }
            @Override public Action act(Observation obs) { return inner.act(of(obs)); }
            @Override public long evaluations() { return inner.evaluations(); }
            @Override public java.util.Map<String, Object> diagnostics() { return inner.diagnostics(); }
        };
    }
}
