package fr.rcrn.cogloop.env;

import java.util.List;

/**
 * Tache : prerequis (ids), modes d'execution, consommation (au demarrage) et production (a la terminaison) de stocks,
 * indexees comme Statement.stocks.
 */
public record TaskSpec(String id, List<String> prerequisites, List<Mode> modes, int[] consumes, int[] produces) {
    public TaskSpec {
        prerequisites = List.copyOf(prerequisites);
        modes = List.copyOf(modes);
        consumes = consumes.clone();
        produces = produces.clone();
        if (modes.isEmpty()) throw new IllegalArgumentException("aucun mode");
    }
    @Override public int[] consumes() { return consumes.clone(); }
    @Override public int[] produces() { return produces.clone(); }
}
