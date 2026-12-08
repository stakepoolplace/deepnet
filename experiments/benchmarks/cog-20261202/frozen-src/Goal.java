package fr.rcrn.arc;

import java.util.*;

/** Intentional-inference model used by the cognitive map (v4 GoalModel, v5 GoalGrammar): the value of a state is its inferred
 * closeness to the goal (higher = closer). phi is the model's description of a masked frame. */
public interface Goal {
    boolean active();
    int version();
    double value(double[] phi);
    void see(double[] phi);
    double[] phi(int[][] masked);
    /** Reverse replay after a level completion: observed distance of each state to the state that preceded the win. */
    void onWin(Map<String,Integer> dist, Map<String,double[]> phis);
    /** v8: same, with the description of the observed frame of the completed level (null if not observed). */
    default void onWin(Map<String,Integer> dist, Map<String,double[]> phis, double[] won) { onWin(dist, phis); }
    void newLevel();
    void markDynamic(int colour);
    String describe();
    /** A state whose simple actions were all tried without completing the level (v5 falsification). */
    default void notGoal(String key, double[] phi) {}
    /** A new attempt (life) starts (v5 Thompson sampling over goal hypotheses). */
    default void newAttempt() {}
    /** Predicate satisfied (phi describes a goal state) under the pursued hypothesis, if the model can tell. */
    default boolean satisfied(double[] phi) { return false; }
    /** Description of an imagined frame sufficient for value() and satisfied() (default: the full description). */
    default double[] phiForValue(int[][] masked) { return phi(masked); }
}
