package fr.rcrn.world.cest;

import java.util.ArrayList;
import java.util.List;

/** Suite d'épisodes partageant une mémoire de contextes (jamais des poids) : le 1er peut construire un contexte réutilisé ensuite. */
public final class CestSession {
    public final List<CestScenario> episodes = new ArrayList<>();
    public final String label;

    public CestSession(String label) { this.label = label; }

    public static CestSession single(CestScenario s) {
        CestSession c = new CestSession(s.family);
        c.episodes.add(s);
        return c;
    }
}
