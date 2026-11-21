package fr.rcrn.cogloop.env;

import java.util.List;

/** Resultat d'un episode. constraintRespecting = succes ET zero action rejetee. */
public record EpisodeResult(String instanceId, String agent, long agentSeed, String status, boolean success, int finishTime, int deadline,
                            int decisionSteps, int startActions, int abortActions, int waits, int rejected, long evaluations,
                            boolean hasInterruption, boolean hasGoalChange, List<LogEntry> log) {
    public record LogEntry(int time, Action action, boolean accepted, String reason) {}
    public boolean constraintRespecting() { return success && rejected == 0; }
    /** Cout en actions : START + ABORT (les WAIT sont comptes a part). */
    public int actionCost() { return startActions + abortActions; }
}
