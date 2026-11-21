package fr.rcrn.cogloop.memory.bench;

/** Element du pool : decision d'un agent source avec traits et etiquette PROPRE (regret brut). L'etiquette propre n'est jamais donnee a la memoire. */
public record Decision(String source, String instanceId, int step, double[] sit, double[] goal, double[] dec, double utility, int regret) {
    public double cleanY() { return regret / (double) Labeler.R; }
}
