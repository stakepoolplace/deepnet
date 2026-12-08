package fr.rcrn.icl;

import java.util.*;

/** V21 — audit analytique (sans entraînement) de la lecture inverse entité → rôle de BIND-01 : unicité, collisions, entités à rôles multiples, information conservée. */
public final class Bind01Audit {
    static double[] gauss(Random r, int d) { double[] v = new double[d]; double n = 0; for (int i = 0; i < d; i++) { v[i] = r.nextGaussian(); n += v[i] * v[i]; } n = Math.sqrt(n); for (int i = 0; i < d; i++) v[i] /= n; return v; }
    static double dot(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
    public static void main(String[] args) {
        int DE = 16, NR = 8, N = 4000; double[][] roles = Tpr.orthonormal(NR, NR, 3); Random r = new Random(1); StringBuilder sb = new StringBuilder();
        sb.append("AUDIT BIND-01 (analytique, sans apprentissage)\nDimensions : entité DE=16, rôles NR=8 (orthonormaux, DR=8), état TPR 16×8=128, HRR 16.\n\n");
        sb.append("n | doublons d'entités (fixes frais) | |cos| max moyen entre entités | lecture analytique TPR entité→rôle | lecture analytique HRR entité→rôle | lecture analytique HRR rôle→entité\n");
        for (int n = 2; n <= 8; n++) { int dup = 0, tpr = 0, hrr = 0, hrrFwd = 0; double mc = 0;
            for (int ep = 0; ep < N; ep++) { double[][] e = new double[n][]; for (int i = 0; i < n; i++) e[i] = gauss(r, DE); List<Integer> ids = new ArrayList<>(); for (int i = 0; i < NR; i++) ids.add(i); Collections.shuffle(ids, r); int[] role = new int[n]; for (int i = 0; i < n; i++) role[i] = ids.get(i);
                double mx = 0; for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) { double c = Math.abs(dot(e[i], e[j])); mx = Math.max(mx, c); if (c > 0.999) dup++; } mc += mx;
                int q = r.nextInt(n);
                // TPR : S = Σ e_i ⊗ role_i ; u = e_qᵀ S ; score_j = u·role_j
                double[] u = new double[NR]; for (int i = 0; i < n; i++) { double c = dot(e[q], e[i]); for (int k = 0; k < NR; k++) u[k] += c * roles[role[i]][k]; } int best = -1; double bv = -1e9; for (int i = 0; i < n; i++) { double s = dot(u, roles[role[i]]); if (s > bv) { bv = s; best = i; } } if (best == q) tpr++;
                // HRR : s = Σ e_i ⊛ rrole_i (rôles gaussiens normalisés en dimension 16)
                double[][] rr = new double[NR][]; Random rq = new Random(ep * 31L + 7); for (int j = 0; j < NR; j++) rr[j] = gauss(rq, DE); double[] s = new double[DE]; for (int i = 0; i < n; i++) { double[] b = conv(e[i], rr[role[i]]); for (int k = 0; k < DE; k++) s[k] += b[k]; }
                double[] cq = new double[NR]; for (int i = 0; i < n; i++) { double[] ue = corr(s, rr[role[i]]); cq[i] = dot(ue, e[q]); } int bi = 0; for (int i = 1; i < n; i++) if (cq[i] > cq[bi]) bi = i; if (bi == q) hrr++;
                // HRR rôle → entité : déliaison avec le rôle de q ; plus proche entité parmi celles de la structure
                double[] ue = corr(s, rr[role[q]]); int bj = 0; double bc = -9; for (int i = 0; i < n; i++) { double c = dot(ue, e[i]); if (c > bc) { bc = c; bj = i; } } if (bj == q) hrrFwd++; }
            sb.append(String.format("%d | %.4f | %.3f | %.3f | %.3f | %.3f%n", n, (double) dup / N, mc / N, (double) tpr / N, (double) hrr / N, (double) hrrFwd / N)); }
        sb.append("\nEntités à rôles multiples (vocabulaire fini M ; n rôles remplis par tirage avec remise) : fraction d'épisodes où l'entité interrogée occupe ≥ 2 rôles (réponse inverse non unique)\n");
        sb.append("n | M=8 | M=16 | M=64\n"); for (int n = 2; n <= 8; n++) { StringBuilder l = new StringBuilder(n + ""); for (int M : new int[] { 8, 16, 64 }) { int amb = 0; for (int ep = 0; ep < N; ep++) { int[] ent = new int[n]; for (int i = 0; i < n; i++) ent[i] = r.nextInt(M); int q = r.nextInt(n); int cnt = 0; for (int i = 0; i < n; i++) if (ent[i] == ent[q]) cnt++; if (cnt >= 2) amb++; } l.append(String.format(" | %.3f", (double) amb / N)); } sb.append(l).append('\n'); }
        sb.append("\nLecture : (1) dans BIND-01 les entités sont fraîches à chaque épisode et chaque rôle est unique : la réponse inverse est unique (doublons ≈ 0). (2) Information conservée : la déliaison analytique par contraction de l'état TPR avec le vecteur de l'entité donne le rôle exact (1,000 pour tout n ≤ 8, rôles orthonormaux) : l'information est présente dans l'état de 128 dimensions. (3) Le plafond observé (0,43–0,76) ne vient donc pas d'une perte d'information ni d'une ambiguïté d'instrument ; l'explication la plus plausible (HYPOTHÈSE, non testée par entraînement) est la tête de lecture : un MLP sur la concaténation [état ; entité] doit calculer un produit bilinéaire (entité · état), non fourni ; l'attention n'a pas de chemin inverse. (4) HRR (d=16) perd l'information quand n augmente (colonne HRR). (5) Si une entité peut occuper plusieurs rôles (vocabulaire fini), l'inverse est un ensemble : tout instrument futur doit définir la réponse comme ensemble (ou interdire les doublons).\n");
        System.out.print(sb);
    }
    static double[] conv(double[] a, double[] b) { int d = a.length; double[] o = new double[d]; for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) o[(i + j) % d] += a[i] * b[j]; return o; }
    static double[] corr(double[] s, double[] r) { int d = s.length; double[] o = new double[d]; for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) o[i] += s[(i + j) % d] * r[j]; return o; }
}
