package fr.rcrn.cogloop.memory.bench;

/** Parametres du banc (K, N, bruit) et du budget d'entrainement (identique pour tous les bras). */
public final class Setup {
    public int k = 48, n = 1200;
    public double noise = 0.30;
    public int blockSize = 200, stepsPerBlock = 30, finalSteps = 150, replayBatch = 24, replayRefs = 48;
    public double lr = 0.01;
    public int hidden = 16, keyDim = 8;
    public boolean setB = false;
    public double shareSearch = 0.40, shareGreedy = 0.25;   // reste = RANDOM_VALID
    public Setup copy() {
        Setup s = new Setup();
        s.k = k; s.n = n; s.noise = noise; s.blockSize = blockSize; s.stepsPerBlock = stepsPerBlock; s.finalSteps = finalSteps; s.replayBatch = replayBatch;
        s.replayRefs = replayRefs; s.lr = lr; s.hidden = hidden; s.keyDim = keyDim; s.setB = setB; s.shareSearch = shareSearch; s.shareGreedy = shareGreedy;
        return s;
    }
    @Override public String toString() { return "K=" + k + " N=" + n + " noise=" + noise + " blocks=" + blockSize + "x" + stepsPerBlock + "+" + finalSteps + " setB=" + setB; }
}
