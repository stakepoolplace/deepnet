package fr.rcrn.cogloop.memory;

/** Quatre signaux de priorite mesurables (analogues fonctionnels, pas des emotions). Valeurs dans [0,1]. */
public record Signals(double surprise, double utility, double novelty, double cost) {
    public static final int SURPRISE = 0, UTILITY = 1, NOVELTY = 2, COST = 3, COUNT = 4;
    public static final String[] NAMES = { "surprise", "utilite", "nouveaute", "cout" };
    public double[] vector() { return new double[] { surprise, utility, novelty, cost }; }
}
