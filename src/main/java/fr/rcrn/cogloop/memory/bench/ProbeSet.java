package fr.rcrn.cogloop.memory.bench;

import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.memory.EpisodeRecord;

import java.util.*;
import java.util.function.ToDoubleFunction;

/**
 * Sondes : etats de futures instances inedites avec TOUS leurs candidats (START legaux + WAIT, <= 8) et le regret VRAI (propre).
 * Seuls les etats non triviaux sont retenus (au moins un candidat de regret 0 et un > 0).
 */
public final class ProbeSet {
    public record Probe(String family, String instanceId, double[][] x, int[] regret) {
        public int size() { return x.length; }
    }
    public final List<Probe> probes;
    public ProbeSet(List<Probe> p) { probes = List.copyOf(p); }

    public static final int MAX_CAND = 8;

    public static ProbeSet build(List<Instance> instances, String family, int perInstance, long seed, boolean setB) {
        List<Probe> out = new ArrayList<>();
        Random rng = new Random(seed);
        for (int k = 0; k < instances.size(); k++) {
            Instance in = instances.get(k);
            String source = k % 2 == 0 ? Pool.GREEDY : Pool.SEARCH;
            out.addAll(forInstance(in, family, source, perInstance, rng, setB));
        }
        return new ProbeSet(out);
    }

    private record Snap(ExecState st, StateView view, List<Action> cands) {}

    private static List<Probe> forInstance(Instance in, String family, String source, int per, Random rng, boolean setB) {
        Scenario sc = in.scenario;
        ExecState st = ExecState.initial(sc);
        List<Event> pending = st.beginTick();
        Agent ag = Pool.agent(source);
        ag.begin(sc.statement, rng.nextLong());
        List<Snap> snaps = new ArrayList<>();
        boolean newTick = true;
        for (int step = 0; step < Pool.MAX_DECISIONS && st.outcome() == ExecState.Outcome.ONGOING; step++) {
            Observation obs = new Observation(st.t, newTick, pending, st.view(), st::legalActions, Renderer.Paraphrases.ALL, 0);
            List<Action> cands = new ArrayList<>();
            for (Action a : st.legalActions()) if (a.type() != ActionType.ABORT) cands.add(a);
            if (cands.size() >= 2) snaps.add(new Snap(st.copy(), obs.state(), cands));
            Action a = ag.act(obs);
            ExecState.StepResult r = st.apply(a == null ? Action.WAIT : a);
            pending = r.events();
            newTick = r.valid() && (a == null || a.type() == ActionType.WAIT);
        }
        Collections.shuffle(snaps, rng);
        List<Probe> out = new ArrayList<>();
        for (Snap s : snaps) {
            if (out.size() >= per) break;
            List<Action> cands = new ArrayList<>(s.cands);
            if (cands.size() > MAX_CAND) { Collections.shuffle(cands, rng); cands = new ArrayList<>(cands.subList(0, MAX_CAND)); }
            Integer best = Labeler.bestBefore(s.st);
            int[] reg = new int[cands.size()]; boolean ok = true;
            for (int i = 0; i < reg.length; i++) { reg[i] = Labeler.regret(s.st, best, cands.get(i)); if (reg[i] < 0) { ok = false; break; } }
            if (!ok) continue;
            boolean zero = false, pos = false;
            for (int g : reg) { if (g == 0) zero = true; else pos = true; }
            if (!(zero && pos)) continue;
            double[][] x = new double[cands.size()][];
            for (int i = 0; i < x.length; i++) {
                Features.Vec f = Features.of(sc.statement, s.view, cands.get(i), setB);
                x[i] = new EpisodeRecord("p", f.sit(), f.goal(), f.dec(), 0, 0, new EpisodeRecord.Provenance("probe", in.id, 0, 0)).vector();
            }
            out.add(new Probe(family, in.id, x, reg));
        }
        return out;
    }

    /** Taux de choix optimal d'un predicteur de consequence (argmin ; egalite -> plus petit indice). */
    public double accuracy(ToDoubleFunction<double[]> predictor) {
        if (probes.isEmpty()) return Double.NaN;
        int ok = 0;
        for (Probe p : probes) {
            int best = 0; double bv = Double.MAX_VALUE;
            for (int i = 0; i < p.x().length; i++) { double v = predictor.applyAsDouble(p.x()[i]); if (v < bv - 1e-12) { bv = v; best = i; } }
            if (p.regret()[best] == 0) ok++;
        }
        return ok / (double) probes.size();
    }

    /** MSE du predicteur sur le regret propre normalise. */
    public double mse(ToDoubleFunction<double[]> predictor) {
        double s = 0; int n = 0;
        for (Probe p : probes) for (int i = 0; i < p.x().length; i++) { double d = predictor.applyAsDouble(p.x()[i]) - p.regret()[i] / (double) Labeler.R; s += d * d; n++; }
        return n == 0 ? Double.NaN : s / n;
    }

    /** Taux de choix optimal d'un agent qui choisit au hasard uniforme parmi les candidats. */
    public double chance() {
        double s = 0;
        for (Probe p : probes) { int z = 0; for (int g : p.regret()) if (g == 0) z++; s += z / (double) p.regret().length; }
        return probes.isEmpty() ? Double.NaN : s / probes.size();
    }

    public ProbeSet union(ProbeSet o) { List<Probe> l = new ArrayList<>(probes); l.addAll(o.probes); return new ProbeSet(l); }
    public ProbeSet filter(String family) { List<Probe> l = new ArrayList<>(); for (Probe p : probes) if (p.family().equals(family)) l.add(p); return new ProbeSet(l); }
    public int size() { return probes.size(); }
}
