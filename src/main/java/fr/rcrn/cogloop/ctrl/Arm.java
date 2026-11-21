package fr.rcrn.cogloop.ctrl;

/** Bras experimentaux : memes parametres, memes donnees, meme budget ; seul l'interrupteur change. */
public enum Arm {
    /** Controleur complet : vecteur d'objectif + gate appris sur les emplacements de memoire de travail. */
    FULL(true, true),
    /** Ablation : l'objectif est retire (drapeau de but des noeuds, vecteur d'objectif, nombre de buts : tous a zero). */
    NO_GOAL(false, true),
    /** Ablation : le gate appris est remplace par une constante 0,5 (integration lente non selective, sans parametre de gate). */
    NO_GATE(true, false);

    public final boolean useGoal, useGate;
    Arm(boolean useGoal, boolean useGate) { this.useGoal = useGoal; this.useGate = useGate; }
}
