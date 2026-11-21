package fr.rcrn.cogloop.env;

/** Un mode d'execution d'une tache : duree (>=1) et demande en ressources renouvelables (indexee comme Statement.resources). */
public record Mode(int duration, int[] demand) {
    public Mode {
        if (duration < 1) throw new IllegalArgumentException("duree < 1");
        demand = demand.clone();
    }
    @Override public int[] demand() { return demand.clone(); }
}
