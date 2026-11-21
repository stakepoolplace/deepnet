package fr.rcrn.cogloop.memory.bench;

import fr.rcrn.cogloop.memory.RetentionPolicy;
import fr.rcrn.cogloop.memory.SaliencyScorer;

import java.util.function.Supplier;

/** Un bras experimental : politique de retention + scorer (ou null) + rejeu actif/inactif + options (flux propre, memoire illimitee, selection d'oracle). */
public final class Arm {
    public final String name;
    public final Supplier<RetentionPolicy> policy;
    public final SaliencyScorer scorer;
    public final boolean replay, clean, unlimited;
    public final boolean[] oracleKeep;

    public Arm(String name, Supplier<RetentionPolicy> policy, SaliencyScorer scorer, boolean replay, boolean clean, boolean unlimited, boolean[] oracleKeep) {
        this.name = name; this.policy = policy; this.scorer = scorer; this.replay = replay; this.clean = clean; this.unlimited = unlimited; this.oracleKeep = oracleKeep;
    }
    public static Arm uniform() { return new Arm("UNIFORM", RetentionPolicy.Reservoir::new, null, true, false, false, null); }
    public static Arm fifo() { return new Arm("FIFO", RetentionPolicy.Fifo::new, null, true, false, false, null); }
    public static Arm single(String name, int idx) { return new Arm(name, RetentionPolicy.TopScore::new, new SaliencyScorer.Single(idx), true, false, false, null); }
    public static Arm scored(String name, SaliencyScorer sc, boolean replay) { return new Arm(name, RetentionPolicy.TopScore::new, sc, replay, false, false, null); }
    public static Arm fullClean() { return new Arm("FULL_CLEAN", RetentionPolicy.Fifo::new, null, true, true, true, null); }
    public static Arm oracle(String name, boolean[] keep) { return new Arm(name, RetentionPolicy.TopScore::new, null, true, true, false, keep); }
}
