package fr.rcrn.cogloop.guide;

import fr.rcrn.cogloop.ctrl.Blind;
import fr.rcrn.cogloop.ctrl.CtrlNet;
import fr.rcrn.cogloop.ctrl.Step;
import fr.rcrn.cogloop.ctrl.StepBuilder;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.Needs;
import fr.rcrn.neural.ad.Tape;

import java.util.*;

/**
 * CONTROLE NON APPRIS (jamais un resultat du reseau) : politique argmax du reseau (meme boucle que CtrlAgent, observation aveugle pour le reseau),
 * avec une regle CALCULEE par l'executeur : si l'argmax est WAIT alors qu'un START d'une tache NECESSAIRE est legal, l'executeur le remplace par
 * le START necessaire legal le mieux classe par le reseau. Utilise l'etat exact (hors du reseau). Si {@code enabled=false} : politique brute.
 */
public final class NoIdlePolicy implements Agent {
    private final CtrlNet net; private final String name; private final boolean enabled;
    private StepBuilder sb; private CtrlNet.Rec rec; private Statement st; private boolean exhausted; private int passes, overrides;
    public NoIdlePolicy(CtrlNet net, String name, boolean enabled) { this.net = net; this.name = name; this.enabled = enabled; }
    @Override public String name() { return name; }
    @Override public void begin(Statement s, long seed) { st = s; sb = new StepBuilder(s, net.arm.useGoal); rec = null; exhausted = false; passes = 0; overrides = 0; }
    @Override public long evaluations() { return passes; }
    @Override public Map<String, Object> diagnostics() { return Map.of("passes", passes, "overrides", overrides); }

    @Override public Action act(Observation full) {
        if (exhausted) return Action.WAIT;
        Step step;
        try { step = sb.build(Blind.of(full)); } catch (IllegalStateException ex) { exhausted = true; return Action.WAIT; }
        Tape.reset();
        CtrlNet.Out o = net.forward(step, rec); passes++;
        double[] lg = o.logits.v;
        int best = -1;
        for (int j = 0; j < lg.length; j++) if (step.valid[j] && (best < 0 || lg[j] > lg[best])) best = j;
        if (best < 0) best = 0;
        if (enabled && best == 0) {
            StateView v = full.state();
            Set<String> need = Needs.needed(st, v);
            int alt = -1;
            for (int i = 0; i < st.tasks().size(); i++) {
                if (!need.contains(st.tasks().get(i).id())) continue;
                for (int m = 0; m < st.tasks().get(i).modes().size(); m++) {
                    int j = Step.startIndex(i, m);
                    if (!step.valid[j] || Needs.startRejection(st, v, st.tasks().get(i).id(), m) != null) continue;
                    if (alt < 0 || lg[j] > lg[alt]) alt = j;
                }
            }
            if (alt >= 0) { best = alt; overrides++; }
        }
        rec = new CtrlNet.Rec(); rec.s = o.next.s.detach(); rec.mem = o.next.mem.detach();
        Action a = sb.decode(best); sb.record(a);
        return a;
    }
}
