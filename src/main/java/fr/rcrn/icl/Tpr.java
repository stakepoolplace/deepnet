package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — BIND-01 : liaison de variables (Smolensky 1990 : produit tensoriel ; Plate 1995 : HRR). Primitives génériques dérivables : liaison/déliaison par produit tensoriel
 * (rôles orthonormaux fournis = biais inductif explicite, ou appris), liaison/déliaison par convolution circulaire (HRR). Aucun rôle sémantique n'est défini ici : les rôles sont des vecteurs.
 * Dimension d'un tenseur récursif : df · dr^profondeur (voir {@link #dimRecursive}).
 */
public final class Tpr {
    /** S = Σ_i f_i ⊗ r_i  [df × dr] ; F [n × df], R [n × dr]. */
    static Mat bind(Mat F, Mat R) { return Ops.matmul(Ops.transpose(F), R); }
    /** Déliaison : S · r^T ([df × 1]) renvoyé en ligne [1 × df] ; exacte si les rôles sont orthonormaux et r est l'un d'eux. */
    static Mat unbind(Mat S, Mat r) { return Ops.transpose(Ops.matmul(S, Ops.transpose(r))); }
    /** Rôles duaux (pseudo-inverse) pour des rôles non orthonormaux linéairement indépendants : D = (R R^T)^{-1} R ; lignes de D = rôles duaux. Calcul numérique (non dérivable), utilisé pour les références. */
    static double[][] dual(double[][] R) { int n = R.length, d = R[0].length; double[][] G = new double[n][n]; for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (int k = 0; k < d; k++) G[i][j] += R[i][k] * R[j][k]; double[][] Gi = inv(G); double[][] D = new double[n][d]; for (int i = 0; i < n; i++) for (int k = 0; k < d; k++) for (int j = 0; j < n; j++) D[i][k] += Gi[i][j] * R[j][k]; return D; }
    static double[][] inv(double[][] A) { int n = A.length; double[][] M = new double[n][2 * n]; for (int i = 0; i < n; i++) { System.arraycopy(A[i], 0, M[i], 0, n); M[i][n + i] = 1; }
        for (int c = 0; c < n; c++) { int p = c; for (int r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r; double[] t = M[c]; M[c] = M[p]; M[p] = t; double pv = M[c][c]; for (int k = 0; k < 2 * n; k++) M[c][k] /= pv; for (int r = 0; r < n; r++) if (r != c) { double f = M[r][c]; for (int k = 0; k < 2 * n; k++) M[r][k] -= f * M[c][k]; } }
        double[][] I = new double[n][n]; for (int i = 0; i < n; i++) System.arraycopy(M[i], n, I[i], 0, n); return I; }
    /** Rôles orthonormaux (Gram-Schmidt de gaussiennes) : n ≤ d. */
    static double[][] orthonormal(int n, int d, long seed) { if (n > d) throw new IllegalArgumentException("n > d"); Random r = new Random(seed); double[][] Q = new double[n][d]; for (int i = 0; i < n; i++) { double[] v = new double[d]; for (int k = 0; k < d; k++) v[k] = r.nextGaussian(); for (int j = 0; j < i; j++) { double dot = 0; for (int k = 0; k < d; k++) dot += v[k] * Q[j][k]; for (int k = 0; k < d; k++) v[k] -= dot * Q[j][k]; } double nn = 0; for (double x : v) nn += x * x; nn = Math.sqrt(nn); for (int k = 0; k < d; k++) Q[i][k] = v[k] / nn; } return Q; }
    static double[][] randomUnit(int n, int d, long seed) { Random r = new Random(seed); double[][] Q = new double[n][d]; for (int i = 0; i < n; i++) { double nn = 0; for (int k = 0; k < d; k++) { Q[i][k] = r.nextGaussian(); nn += Q[i][k] * Q[i][k]; } nn = Math.sqrt(nn); for (int k = 0; k < d; k++) Q[i][k] /= nn; } return Q; }
    // ---- HRR (convolution circulaire) ----
    /** matrice circulante C(r) telle que a · C(r) = a ⊛ r (convolution circulaire) pour a en ligne. */
    static double[][] circ(double[] r) { int d = r.length; double[][] C = new double[d][d]; for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) C[i][(i + j) % d] = r[j]; return C; }
    static Mat hrrBind(Mat a, double[] r) { return Ops.matmul(a, Ops.constant(circ(r))); }
    static Mat hrrUnbind(Mat s, double[] r) { return Ops.matmul(s, Ops.transpose(Ops.constant(circ(r)))); }   // corrélation circulaire = approximation de l'inverse
    static long dimRecursive(int df, int dr, int depth) { long d = df; for (int i = 0; i < depth; i++) d *= dr; return d; }
}
