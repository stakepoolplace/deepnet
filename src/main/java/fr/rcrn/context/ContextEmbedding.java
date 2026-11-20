package fr.rcrn.context;

import fr.rcrn.neural.ad.Mat;

/** Utilitaires sur les embeddings de contexte : validité (forme, valeurs finies) et similarité cosinus. */
public final class ContextEmbedding {
    private ContextEmbedding() { }

    public static boolean isValid(Mat m, int d) {
        if (m == null || m.r != 1 || m.c != d) return false;
        for (double x : m.v) if (Double.isNaN(x) || Double.isInfinite(x)) return false;
        return true;
    }

    public static double cosine(Mat a, Mat b) {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.v.length; i++) { dot += a.v[i] * b.v[i]; na += a.v[i] * a.v[i]; nb += b.v[i] * b.v[i]; }
        return na == 0 || nb == 0 ? 0 : dot / Math.sqrt(na * nb);
    }
}
