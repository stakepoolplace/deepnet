package fr.rcrn.cogloop.diag;

import fr.rcrn.cogloop.ctrl.Blind;
import fr.rcrn.cogloop.ctrl.Step;
import fr.rcrn.cogloop.ctrl.StepBuilder;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.neural.ad.Tape;

import java.util.*;

/**
 * Politique (argmax des logits bien formes) sur un {@link DiagNet}, avec crochets de diagnostic. Meme boucle de decision que CtrlAgent
 * (sans le registre de contexte, qui ne rebranche pas sur la decision : teste par equivalence des actions).
 * Le reseau ne lit que {@code Blind.of(obs)} ; le crochet recoit l'observation COMPLETE (diagnostic seulement).
 */
public final class PolicyAgent implements Agent {
    /** Crochet appele avant l'action : observation complete, pas, sorties du reseau, indice choisi. Peut retourner un indice impose (>= 0) ou -1. */
    public interface Hook { int onDecision(Observation fullObs, Step step, DiagNet.Out out, int chosen); }

    private final DiagNet net; private final String name; private final Hook hook;
    private StepBuilder sb; private DiagNet.Rec rec; private boolean exhausted; private int passes;
    public PolicyAgent(DiagNet net, String name, Hook hook) { this.net = net; this.name = name; this.hook = hook; }
    public StepBuilder builder() { return sb; }
    @Override public String name() { return name; }
    @Override public void begin(Statement st, long seed) { sb = new StepBuilder(st, net.arm.useGoal); rec = null; exhausted = false; passes = 0; }
    @Override public long evaluations() { return passes; }

    @Override public Action act(Observation full) {
        if (exhausted) return Action.WAIT;
        Step st;
        try { st = sb.build(Blind.of(full)); }
        catch (IllegalStateException ex) { exhausted = true; return Action.WAIT; }
        Tape.reset();
        DiagNet.Out o = net.forward(st, rec);
        passes++;
        double[] lg = o.logits.v;
        int best = -1;
        for (int j = 0; j < lg.length; j++) if (st.valid[j] && (best < 0 || lg[j] > lg[best])) best = j;
        if (best < 0) best = 0;
        if (hook != null) { int f = hook.onDecision(full, st, o, best); if (f >= 0) best = f; }
        rec = new DiagNet.Rec(); rec.s = o.next.s.detach(); rec.mem = o.next.mem.detach();
        Action a = sb.decode(best);
        sb.record(a);
        return a;
    }
}
