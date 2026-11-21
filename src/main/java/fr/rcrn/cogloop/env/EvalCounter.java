package fr.rcrn.cogloop.env;

/** Compteur d'evaluations de l'executeur (une evaluation = un appel simule apply(START/ABORT) ou waitTick sur une copie de planification). */
public final class EvalCounter {
    public long count;
    public final long budget;
    public EvalCounter(long budget) { this.budget = budget; }
    public boolean exhausted() { return count >= budget; }
}
