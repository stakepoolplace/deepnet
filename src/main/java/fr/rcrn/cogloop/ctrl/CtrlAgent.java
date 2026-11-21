package fr.rcrn.cogloop.ctrl;

import fr.rcrn.cogloop.bridge.EventCodec;
import fr.rcrn.cogloop.env.Action;
import fr.rcrn.cogloop.env.ActionType;
import fr.rcrn.cogloop.env.Agent;
import fr.rcrn.cogloop.env.Observation;
import fr.rcrn.cogloop.env.Statement;
import fr.rcrn.cogloop.state.FactItem;
import fr.rcrn.cogloop.state.Proposition;
import fr.rcrn.cogloop.state.SourceKind;
import fr.rcrn.cogloop.state.SourceRef;
import fr.rcrn.cogloop.state.Thought;
import fr.rcrn.cogloop.state.Verification;
import fr.rcrn.cogloop.state.VerificationState;
import fr.rcrn.concept.EpistemicStatus;
import fr.rcrn.context.CognitiveContext;
import fr.rcrn.context.ContextStack;
import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Tape;

import java.util.*;

/**
 * Agent controleur (inference) : un passage avant du reseau par decision, action = argmax des logits non masques (deterministe).
 * L'etat vient du pont (flux -> CognitiveState -> StateReader). ContextStack = limites et integrite des mises a jour de contexte
 * CHOISIES par le gate appris (empiler/remplacer/conserver) ; il ne rebranche pas sur les decisions.
 * A utiliser sous {@link Blind#wrap(Agent)} : il ne lit de toute facon ni state() ni legalActions().
 */
public final class CtrlAgent implements Agent {
    private final CtrlNet net;
    private final String name;
    private StepBuilder sb;
    private CtrlNet.Rec rec;
    private ContextStack ledger;
    private Thought pending;
    private int passes, updates, verified, refuted, ctxSteps;
    private double gateSum; private long gateCount;
    private boolean exhausted = false;
    private int lastIdx = -1, lastFactCount = 0, factsLost = 0;
    /** Hook optionnel (collecte DAgger) : appele avec le pas construit AVANT le choix ; peut imposer l'action. */
    public interface Chooser { int choose(Step step, double[] logits); }
    private Chooser chooser;

    public CtrlAgent(CtrlNet net, String name) { this.net = net; this.name = name; }
    public CtrlAgent chooser(Chooser c) { this.chooser = c; return this; }
    public StepBuilder builder() { return sb; }

    @Override public String name() { return name; }
    @Override public void begin(Statement st, long seed) {
        sb = new StepBuilder(st, net.arm.useGoal);
        rec = null; pending = null; exhausted = false; passes = updates = verified = refuted = ctxSteps = 0; lastFactCount = 0; factsLost = 0; gateSum = 0; gateCount = 0;
        CognitiveContext root = new CognitiveContext("ctx:root", new Mat(1, 1), List.of(), List.of(), "root", EpistemicStatus.GOAL, 1.0, 0);
        ledger = new ContextStack(root, net.slots + 1, 1_000_000);
    }

    @Override public Action act(Observation obs) {
        if (exhausted) return Action.WAIT;
        Step st;
        try { st = sb.build(obs); }
        catch (IllegalStateException ex) { exhausted = true; return Action.WAIT; }   // limite de ressources de CognitiveState : l'integrite prime, l'episode se poursuit sans decision
        int fc = sb.bridge().state().factCount();
        if (fc < lastFactCount) factsLost++;
        lastFactCount = fc;
        settleHypothesis(obs);
        Tape.reset();
        CtrlNet.Out o = net.forward(st, rec);
        passes++;
        double[] lg = o.logits.v;
        int best = -1;
        for (int j = 0; j < lg.length; j++) if (st.valid[j] && (best < 0 || lg[j] > lg[best])) best = j;
        if (best < 0) best = 0;
        if (chooser != null) best = chooser.choose(st, lg);
        // memoire de travail : etat detache, mises a jour de contexte consignees avec limites
        rec = new CtrlNet.Rec(); rec.s = o.next.s.detach(); rec.mem = o.next.mem.detach();
        double gmin = 1;
        for (double g : o.gates.v) { gmin = Math.min(gmin, g); gateSum += g; gateCount++; }
        ctxSteps++;
        if (gmin < 0.5) {
            updates++;
            try {
                if (ledger.depth() >= net.slots + 1) ledger.pop(ctxSteps);
                ledger.push(new CognitiveContext("ctx:" + ctxSteps, new Mat(1, 1), List.of(), List.of(ledger.peek().conceptId), "gate", EpistemicStatus.HYPOTHESIS, 1 - gmin, ctxSteps), ctxSteps, gmin);
            } catch (IllegalStateException ex) { /* limite ou cycle refuse : l'integrite prime, la mise a jour numerique reste */ }
        } else ledger.keep(ctxSteps);
        Action a = sb.decode(best);
        lastIdx = best;
        sb.record(a);
        if (a.type() == ActionType.START) {
            double conf = 1.0 / (1.0 + Math.exp(-o.hypo.v[best - 1]));
            try { pending = sb.bridge().state().propose(new Proposition(a.task(), "startable", "m" + a.mode() + "@t" + obs.time), new SourceRef("ctrl", SourceKind.DERIVATION), conf); }
            catch (IllegalStateException ex) { pending = null; }
        } else pending = null;
        return a;
    }

    /** Verification de l'hypothese precedente par les FAITS observes (accuse ou rejet) : verificateur, jamais source de la decision. */
    private void settleHypothesis(Observation obs) {
        if (pending == null) return;
        final Proposition p = pending.proposition();
        final String task = p.subject();
        Verification v = sb.bridge().state().verify(pending.id(), (prop, state) -> {
            for (FactItem f : state.facts()) {
                if (!f.proposition().subject().equals(task)) continue;
                String pr = f.proposition().predicate();
                String at = prop.object().substring(prop.object().indexOf('@') + 1);   // t<time>
                String m = prop.object().substring(1, prop.object().indexOf('@'));
                if (pr.equals(EventCodec.P_STARTED) && f.proposition().object().startsWith(at.replace("t", "t=") + ";m=" + m + ";")) return new Verification(VerificationState.VERIFIED, List.of(f.conceptId()), "demarrage observe");
                if (pr.equals(EventCodec.P_REJECTED) && f.proposition().object().startsWith(at.replace("t", "t=") + ";") && f.proposition().object().contains(";m=" + m + ";"))
                    return new Verification(VerificationState.REFUTED, List.of(f.conceptId()), "rejet observe");
            }
            return new Verification(VerificationState.UNVERIFIABLE, List.of(), "ni accuse ni rejet");
        });
        if (v.state() == VerificationState.VERIFIED) verified++; else if (v.state() == VerificationState.REFUTED) refuted++;
        pending = null;
    }

    @Override public long evaluations() { return passes; }
    @Override public Map<String, Object> diagnostics() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("passes", passes); m.put("contextUpdates", updates); m.put("hypothesesVerified", verified); m.put("hypothesesRefuted", refuted);
        m.put("resourceExhausted", exhausted ? 1 : 0); m.put("factsLost", factsLost); m.put("goalChanges", sb.bridge().goalChanges());
        m.put("meanGate", gateCount == 0 ? Double.NaN : gateSum / gateCount); m.put("ledgerDepth", ledger.depth()); m.put("ledgerTransitions", ledger.transitions().size());
        return m;
    }
}
