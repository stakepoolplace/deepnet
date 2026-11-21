package fr.rcrn.cogloop.env;

/** Action de l'agent : START(tache, mode), ABORT(tache en cours : libere les ressources, perd le progres et les consommations), WAIT (fin du tick). */
public record Action(ActionType type, String task, int mode) {
    public static final Action WAIT = new Action(ActionType.WAIT, null, -1);
    public static Action start(String task, int mode) { return new Action(ActionType.START, task, mode); }
    public static Action abort(String task) { return new Action(ActionType.ABORT, task, -1); }
    @Override public String toString() {
        return switch (type) { case START -> "START " + task + " mode " + mode; case ABORT -> "ABORT " + task; case WAIT -> "WAIT"; };
    }
}
