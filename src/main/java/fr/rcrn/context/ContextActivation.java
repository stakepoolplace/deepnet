package fr.rcrn.context;

import java.util.*;

/** Niveaux d'activation courants des contextes (plusieurs contextes peuvent être actifs simultanément ; ils décroissent). */
public final class ContextActivation {
    private final Map<String, Double> levels = new LinkedHashMap<>();

    public void set(String id, double level) { levels.put(id, Math.max(0.0, Math.min(1.0, level))); }
    public double level(String id) { return levels.getOrDefault(id, 0.0); }
    public void decay(double factor) { levels.replaceAll((k, v) -> v * factor); }
    public void remove(String id) { levels.remove(id); }

    /** Identifiants dont l'activation dépasse le seuil, du plus actif au moins actif. */
    public List<String> active(double threshold) {
        List<String> out = new ArrayList<>();
        for (Map.Entry<String, Double> e : levels.entrySet()) if (e.getValue() > threshold) out.add(e.getKey());
        out.sort((a, b) -> Double.compare(levels.get(b), levels.get(a)));
        return out;
    }
}
