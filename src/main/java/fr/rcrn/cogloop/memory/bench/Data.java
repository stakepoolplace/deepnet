package fr.rcrn.cogloop.memory.bench;

import fr.rcrn.cogloop.env.*;

import java.util.*;
import java.util.concurrent.*;

/** Jeux du banc : pool d'entrainement A (flux d'evaluation) et B (meta-flux), sondes de validation A (fitness ES) et B (calibration/selection), sondes de test. */
public final class Data {
    public static final double SLACK = 0.5;
    public Stream.PoolData poolA, poolB;
    public ProbeSet valA, valB, testId, testSize, testForm;
    public final Set<Long> trainSigs = new HashSet<>(), valSigs = new HashSet<>(), testSigs = new HashSet<>();
    public List<Instance> trainInstances;

    public static Data build(int nPoolA, int nPoolB, int probeInstances, int perInstance, boolean setB, int threads) throws Exception {
        Data d = new Data();
        d.trainInstances = Datasets.train(nPoolA + nPoolB, SLACK, d.trainSigs);
        ExecutorService ex = Executors.newFixedThreadPool(threads);
        try {
            d.poolA = pool(ex, d.trainInstances.subList(0, nPoolA), 1, setB);
            d.poolB = pool(ex, d.trainInstances.subList(nPoolA, nPoolA + nPoolB), 2, setB);
            Set<Long> forb = new HashSet<>(d.trainSigs);
            List<Instance> vaId = gen(Split.VALIDATION, Datasets.SEED_VAL, 20_000, probeInstances, 5, 7, SLACK, forb, d.valSigs, Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND);
            List<Instance> vaIn = gen(Split.VALIDATION, Datasets.SEED_VAL, 21_000, probeInstances / 2, 6, 8, SLACK, forb, d.valSigs, Family.INTREE);
            List<Instance> vaSz = gen(Split.VALIDATION, Datasets.SEED_VAL, 22_000, probeInstances / 2, 8, 9, SLACK, forb, d.valSigs, Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND);
            List<Instance> vbId = gen(Split.VALIDATION, Datasets.SEED_VAL, 30_000, probeInstances, 5, 7, SLACK, forb, d.valSigs, Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND);
            List<Instance> vbIn = gen(Split.VALIDATION, Datasets.SEED_VAL, 31_000, probeInstances / 2, 6, 8, SLACK, forb, d.valSigs, Family.INTREE);
            List<Instance> vbSz = gen(Split.VALIDATION, Datasets.SEED_VAL, 32_000, probeInstances / 2, 8, 9, SLACK, forb, d.valSigs, Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND);
            Set<Long> forbT = new HashSet<>(forb); forbT.addAll(d.valSigs);
            List<Instance> tId = gen(Split.TEST, Datasets.SEED_TEST, 60_000, probeInstances, 5, 7, SLACK, forbT, d.testSigs, Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND);
            List<Instance> tSz = gen(Split.TEST, Datasets.SEED_TEST, 61_000, probeInstances, 8, 9, SLACK, forbT, d.testSigs, Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND);
            List<Instance> tFo = gen(Split.TEST, Datasets.SEED_TEST, 62_000, probeInstances, 6, 8, SLACK, forbT, d.testSigs, Family.LATTICE, Family.SKIP);
            List<Future<ProbeSet>> f = new ArrayList<>();
            f.add(ex.submit(() -> ProbeSet.build(vaId, "ID", perInstance, 11, setB).union(ProbeSet.build(concat(vaIn, vaSz), "TR", perInstance, 12, setB))));
            f.add(ex.submit(() -> ProbeSet.build(vbId, "ID", perInstance, 13, setB).union(ProbeSet.build(concat(vbIn, vbSz), "TR", perInstance, 14, setB))));
            f.add(ex.submit(() -> ProbeSet.build(tId, "ID", perInstance, 15, setB)));
            f.add(ex.submit(() -> ProbeSet.build(tSz, "SIZE", perInstance, 16, setB)));
            f.add(ex.submit(() -> ProbeSet.build(tFo, "FORM", perInstance, 17, setB)));
            d.valA = f.get(0).get(); d.valB = f.get(1).get(); d.testId = f.get(2).get(); d.testSize = f.get(3).get(); d.testForm = f.get(4).get();
        } finally { ex.shutdown(); }
        return d;
    }

    private static <T> List<T> concat(List<T> a, List<T> b) { List<T> l = new ArrayList<>(a); l.addAll(b); return l; }

    private static List<Instance> gen(Split sp, long seed, int offset, int count, int lo, int hi, double slack, Set<Long> forbidden, Set<Long> out, Family... fam) {
        Generator.Spec spec = new Generator.Spec(sp).sizes(lo, hi).slack(slack).families(fam);
        List<Instance> l = new ArrayList<>();
        Set<Long> forb = new HashSet<>(forbidden); forb.addAll(out);
        for (int i = 0; i < count; i++) { Instance in = Generator.generate(spec, seed, offset + i, forb); forb.add(in.signature); out.add(in.signature); l.add(in); }
        return l;
    }

    private static Stream.PoolData pool(ExecutorService ex, List<Instance> inst, long seed, boolean setB) throws Exception {
        Map<String, List<Decision>> m = new LinkedHashMap<>();
        for (String src : new String[] { Pool.SEARCH, Pool.GREEDY, Pool.RANDOM }) {
            int chunks = 12, per = (inst.size() + chunks - 1) / chunks;
            List<Future<List<Decision>>> fs = new ArrayList<>();
            for (int c = 0; c < chunks; c++) {
                final int lo = c * per, hi = Math.min(inst.size(), lo + per);
                if (lo >= hi) continue;
                final long sd = seed * 1000 + c;
                fs.add(ex.submit(() -> Pool.build(inst.subList(lo, hi), src, sd, setB)));
            }
            List<Decision> all = new ArrayList<>();
            for (Future<List<Decision>> f : fs) all.addAll(f.get());
            m.put(src, all);
        }
        return new Stream.PoolData(m);
    }
}
