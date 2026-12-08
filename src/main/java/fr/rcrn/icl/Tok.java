package fr.rcrn.icl;

/** Jetons. Aucune information d'instance : formes anonymisées (jetons de pool), aucune étiquette de famille, aucun numéro d'épisode ou d'entité. */
public final class Tok {
    public static final int BOS = 0, EP = 1, OK = 2, FAIL = 3, ACT_R = 4, ACT_G = 5, EV_HANDON = 6, EV_GRIP = 7, EV_LIT = 8, EV_DROP = 9, EV_NOTHING = 10, SEP = 11, SHAPE0 = 16;
    public static final int VOCAB = SHAPE0 + MacroWorld.POOL;
    private Tok() { }
    public static int shape(int s) { return SHAPE0 + s; }
    public static boolean isShape(int t) { return t >= SHAPE0; }
}
