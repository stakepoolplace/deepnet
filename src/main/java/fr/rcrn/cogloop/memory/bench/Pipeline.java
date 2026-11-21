package fr.rcrn.cogloop.memory.bench;

import fr.rcrn.cogloop.memory.*;

import java.util.*;

/**
 * Execute un bras sur un flux : ecriture (signaux -> saillance -> retention), rejeu hors ligne par blocs et final (budget identique pour tous les bras),
 * puis evaluation sur les sondes. Seul l'evaluateur voit les etiquettes propres et l'indicateur de bruit.
 */
public final class Pipeline {
    private Pipeline() {}

    public static final class Result {
        public final Map<String, Double> acc = new LinkedHashMap<>(), mse = new LinkedHashMap<>();
        public double noiseShare, genuineErrShare, cleanGoodShare, obsErrShare, errPrecision, streamNoiseRate, streamGenuineErrRate, streamObsErrRate;
        public int retained;
        public double rn() { return streamNoiseRate > 0 ? noiseShare / streamNoiseRate : Double.NaN; }
        public double acc(String k) { return acc.get(k); }
    }

    public static Result run(Arm arm, Setup su, Stream stream, Map<String, ProbeSet> probes, long seed) {
        AssociativeModel model = new AssociativeModel(stream.d[0].sit().length + stream.d[0].goal().length + stream.d[0].dec().length, su.hidden, su.keyDim, seed * 7 + 1);
        int cap = arm.unlimited ? stream.size() : su.k;
        EpisodicMemory mem = new EpisodicMemory(cap, arm.policy.get(), seed * 17 + 3);
        ReplayConsolidator rep = new ReplayConsolidator(arm.replay, su.replayBatch, su.replayRefs, su.lr, seed * 13 + 5);
        SaliencyScorer.Standardizer std = new SaliencyScorer.Standardizer();
        for (int i = 0; i < stream.size(); i++) {
            if (arm.oracleKeep == null || arm.oracleKeep[i]) {
                EpisodeRecord r = stream.record(i, arm.clean);
                double score = 0;
                if (arm.scorer != null) {
                    double[] sig = SignalComputer.compute(r, mem.entries(), model).vector();
                    score = arm.scorer.score(std.apply(sig));
                    std.update(sig);
                }
                mem.offer(r, score);
            }
            if ((i + 1) % su.blockSize == 0) rep.replay(model, mem, su.stepsPerBlock);
        }
        rep.replay(model, mem, su.finalSteps);
        Result res = new Result();
        List<EpisodicMemory.Entry> es = mem.entries();
        java.util.function.ToDoubleFunction<double[]> pred = x -> model.predict(x, es);
        int hits = 0, n = 0;
        for (Map.Entry<String, ProbeSet> e : probes.entrySet()) { res.acc.put(e.getKey(), e.getValue().accuracy(pred)); res.mse.put(e.getKey(), e.getValue().mse(pred)); }
        composition(res, stream, mem);
        return res;
    }

    private static void composition(Result r, Stream s, EpisodicMemory mem) {
        int n = s.size(), sn = 0, sg = 0, so = 0;
        for (int i = 0; i < n; i++) {
            if (s.noise[i]) sn++;
            if (!s.noise[i] && s.d[i].regret() > 0) sg++;
            if (s.observed[i] > 0) so++;
        }
        r.streamNoiseRate = sn / (double) n; r.streamGenuineErrRate = sg / (double) n; r.streamObsErrRate = so / (double) n;
        int m = mem.size(), nz = 0, ge = 0, good = 0, oe = 0, oeGen = 0;
        for (EpisodicMemory.Entry e : mem.entries()) {
            int i = (int) e.record().provenance.streamIndex();
            boolean gen = !s.noise[i] && s.d[i].regret() > 0;
            if (s.noise[i]) nz++;
            if (gen) ge++;
            if (!s.noise[i] && s.d[i].regret() == 0) good++;
            if (e.record().consequence > 0) { oe++; if (gen) oeGen++; }
        }
        r.retained = m;
        if (m > 0) { r.noiseShare = nz / (double) m; r.genuineErrShare = ge / (double) m; r.cleanGoodShare = good / (double) m; r.obsErrShare = oe / (double) m; }
        r.errPrecision = oe > 0 ? oeGen / (double) oe : Double.NaN;
    }
}
