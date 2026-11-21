package fr.rcrn.cogloop.bridge;

import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.state.*;

import java.util.*;

/**
 * Reconstruit une {@link StateView} UNIQUEMENT a partir du contenu de {@link CognitiveState} (faits horodates + but actif) et de
 * l'enonce, en rejouant les faits dans l'ordre d'observation (incremental : un curseur sur le pas d'observation). C'est la seule
 * porte d'entree du controleur vers l'etat du monde : tout ce qu'il « sait » vit dans la memoire structuree.
 * Le but de la vue est celui du BUT ACTIF de l'etat cognitif (un but remplace le precedent, les faits restent).
 */
public final class StateReader {
    private final Statement st;
    private final StateTracker tracker;
    private int cursor = -1;
    private int rejectedFacts = 0;

    public StateReader(Statement st) { this.st = st; this.tracker = new StateTracker(st); }

    public StateView view(CognitiveState s, int time) {
        List<FactItem> fresh = new ArrayList<>();
        for (FactItem f : s.facts()) if (f.step() > cursor && EventCodec.isEventFact(f.proposition())) fresh.add(f);
        fresh.sort(Comparator.comparingInt(FactItem::step));
        for (FactItem f : fresh) {
            cursor = Math.max(cursor, f.step());
            Event e = EventCodec.decode(f.proposition());
            if (e.type == EventType.ACTION_REJECTED) { rejectedFacts++; continue; }
            tracker.observe(e.time, List.of(e));
        }
        tracker.observe(time, List.of());
        StateView v = tracker.view();
        List<String> g = EventBridge.goalTasks(s);
        return new StateView(v.time(), v.deadline(), v.done(), v.voided(), v.running(), v.stock(), v.capacity(), v.usage(), g, v.overcommitted(), v.delays(), v.restoreAt());
    }
    public int rejectedFacts() { return rejectedFacts; }
}
