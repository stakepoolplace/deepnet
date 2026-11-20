package fr.rcrn.world;

/**
 * ORACLE / VALIDATEUR déterministe du raisonnement temporel. Il sert à produire les cibles d'entraînement et à
 * vérifier les résultats ; il n'est JAMAIS appelé par le moteur neuronal pendant l'inférence.
 */
public final class TemporalOracle {
    private TemporalOracle() { }

    public static int apply(int hour, int duration, boolean subtract) { return subtract ? hour - duration : hour + duration; }

    public static int solve(TemporalScenario s) {
        int h = s.anchorHour;
        for (TemporalScenario.DurationFact f : s.requiredInChainOrder())
            h = apply(h, f.duration, s.direction == TemporalScenario.Direction.BACKWARD);
        return h;
    }

    public static String format(int hour) { return String.format("%02d:00", hour); }
}
