package fr.rcrn.cogloop.env;

import java.util.*;
import java.util.function.Supplier;

/**
 * Ce que l'agent recoit a chaque decision : temps, evenements survenus depuis la derniere decision (exogenes + accuses de ses actions),
 * et l'etat exact. L'etat est reconstructible a partir de (Statement + flux d'evenements) : voir StateTracker.
 */
public final class Observation {
    public final int time;
    public final boolean newTick;
    public final List<Event> events;
    private final StateView state;
    private final Supplier<List<Action>> legal;
    private final Renderer.Paraphrases paraphrases;
    private final long renderSeed;

    public Observation(int time, boolean newTick, List<Event> events, StateView state, Supplier<List<Action>> legal,
                       Renderer.Paraphrases paraphrases, long renderSeed) {
        this.time = time; this.newTick = newTick; this.events = List.copyOf(events); this.state = state; this.legal = legal;
        this.paraphrases = paraphrases; this.renderSeed = renderSeed;
    }
    public StateView state() { return state; }
    /** Actions legales (masque derive de l'etat ; ne dit rien de leur utilite). */
    public List<Action> legalActions() { return legal.get(); }
    /** Rendu structure (une ligne par evenement). */
    public List<String> structuredLines() { List<String> l = new ArrayList<>(); for (Event e : events) l.add(Renderer.structured(e)); return l; }
    /** Rendu textuel (paraphrases deterministes choisies dans l'ensemble de l'episode). */
    public List<String> textLines() {
        List<String> l = new ArrayList<>();
        for (int i = 0; i < events.size(); i++) l.add(Renderer.text(events.get(i), Renderer.paraphraseIndex(paraphrases, renderSeed, events.get(i), i)));
        return l;
    }
}
