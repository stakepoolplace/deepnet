package fr.rcrn.neural.ad;

/**
 * Accès en lecture/restauration aux moments d'Adam d'un {@link Param} (V21, audit Codex R2) : permet un gel EXACT (valeurs ET moments inchangés)
 * et l'isolement d'un groupe de paramètres lors d'un pas d'Adam global, sans modifier {@link Param} ni {@link ParamStore}.
 * L'horloge de correction de biais de {@link ParamStore#adamStep} reste globale (limite documentée).
 */
public final class AdamState {
    private AdamState() { }
    /** copie {valeurs, m1, m2}. */
    public static double[][] save(Param p) { return new double[][] { p.v.clone(), p.m1.clone(), p.m2.clone() }; }
    /** restaure {valeurs, m1, m2} copiés par {@link #save}. */
    public static void restore(Param p, double[][] s) { System.arraycopy(s[0], 0, p.v, 0, p.v.length); System.arraycopy(s[1], 0, p.m1, 0, p.m1.length); System.arraycopy(s[2], 0, p.m2, 0, p.m2.length); }
    public static double m1(Param p, int i) { return p.m1[i]; }
    public static double m2(Param p, int i) { return p.m2[i]; }
}
