package fr.rcrn.cogloop.env;

/** Types d'evenements. Exogenes (scenario) : RESOURCE_DOWN, TASK_CANCELLED, TASK_DELAYED, GOAL_CHANGE. Derives de l'executeur : le reste. */
public enum EventType {
    RESOURCE_DOWN(true, 1), TASK_CANCELLED(true, 2), TASK_DELAYED(true, 3), GOAL_CHANGE(true, 4),
    RESOURCE_UP(false, 0), TASK_STARTED(false, 5), TASK_COMPLETED(false, 5), TASK_ABORTED(false, 5), ACTION_REJECTED(false, 6);

    public final boolean exogenous;
    /** Ordre de traitement au sein d'un tick pour les evenements exogenes. */
    public final int order;
    EventType(boolean exogenous, int order) { this.exogenous = exogenous; this.order = order; }
    public boolean interruption() { return this == RESOURCE_DOWN || this == TASK_CANCELLED || this == TASK_DELAYED; }
}
