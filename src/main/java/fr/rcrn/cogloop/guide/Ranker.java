package fr.rcrn.cogloop.guide;

import fr.rcrn.cogloop.env.Action;
import fr.rcrn.cogloop.env.Observation;
import fr.rcrn.cogloop.env.Statement;

/**
 * Source d'ordre pour la recherche guidee. Separation appris/calcule : un Ranker ne recoit JAMAIS l'etat exact, les actions legales ni le solveur ;
 * seulement l'enonce (faits statiques), et a chaque decision l'observation AVEUGLE ({@code Blind.of(obs)} : temps, nouveau tick, evenements).
 */
public interface Ranker {
    String name();
    void begin(Statement st, long seed);
    /** Appele a CHAQUE decision avec l'observation aveugle (le reseau y fait sa passe avant ; les controles sans reseau ne font rien). */
    default void observe(Observation blind) {}
    /** Ordre a appliquer au plan courant (null = ordre par defaut du solveur). */
    GuidedSolver.Ranking rank();
    /** Action effectivement executee a cette decision (pour l'etat recurrent / le pas suivant). */
    default void executed(Action a) {}
    default boolean isNet() { return false; }
    default long passes() { return 0; }
    default long cpuNanos() { return 0; }
    /** Logit du reseau pour une action (NaN si pas de reseau ou pas de passe disponible). */
    default double logit(Action a) { return Double.NaN; }
}
