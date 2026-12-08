package fr.rcrn.icl;

import java.util.*;

/**
 * V21 — HCMT-01 : instrument séquentiel multi-échelle (directive « Convergence architecturale » §20). PROTOCOL_V21_HCMT01.md.
 * Jetons entiers ; unités fonctionnelles = mots multi-jetons (réalisations tirées par monde, code sans préfixe → segmentation unique mais NON marquée).
 * Chaque unité fonctionnelle (fid ∈ [0, NF)) possède :
 *  - une fonction affine sur Z6 (x → s·x + b, s ∈ {1, 5}) : les 12 fonctions affines sont réparties aléatoirement sur les 12 fid (non commutatives en général) ;
 *  - un attribut par contexte (3 contextes × 3 valeurs, partitions équilibrées et différentes selon le contexte ; triplets distincts → identité conservée) ;
 *  - 1 ou 2 réalisations (synonymes : 4 fid ont deux mots → substituabilité).
 * Types d'épisodes (kind) :
 *  COMP       BOS x0 w1 … wk Q                         → état final (composition fonctionnelle, ordre pertinent)
 *  ASSOC      BOS (k v SEP | d SEP)* kq Q              → fid de la valeur associée à kq (associations nouvelles à chaque épisode, au niveau des UNITÉS)
 *  CTX        BOS CTXc p SEP u1 … un Q                 → fid du seul candidat partageant avec p l'attribut du contexte c
 *  ASSOC_COMP BOS (k v SEP)* x0 kq1 … kqn Q            → composition des fonctions ASSOCIÉES aux clés (récupération + composition)
 * Splits : TRAIN, VAL (même distribution), TEST_COMBOS (bigrammes fonctionnels et paires (contexte, sonde) retenus, jamais en TRAIN),
 *  TEST_STRUCT (structures plus longues), NEW_REALIZ (mêmes fonctions/attributs, nouvelles réalisations), NEW_WORLD (monde entièrement indépendant).
 * Informations PRIVILÉGIÉES (à ne jamais fournir au modèle dans les conditions autonomes) : unitEnds, unitIds, wordIds, conceptTargets, fseq, kind.
 * state = conséquence fonctionnelle observée (cible d'un objectif de conséquences ; supervision intermédiaire à déclarer).
 */
public final class HcmtWorld {
    public enum Split { TRAIN, VAL, TEST_COMBOS, TEST_STRUCT, NEW_REALIZ, NEW_WORLD }

    public static final int NL = 16, NS = 6, NF = 12, NW = 16, NCTX = 3, NATT = 3;
    public static final int TOK_STATE = 16, BOS = 22, Q = 23, SEP = 24, CTX0 = 25, VOCAB = 28;
    public static final String COMP = "COMP", ASSOC = "ASSOC", CTX = "CTX", ASSOC_COMP = "ASSOC_COMP";
    public static final String[] KINDS = { COMP, ASSOC, CTX, ASSOC_COMP };
    /** bornes de structure (TRAIN/VAL/NEW_* ; TEST_STRUCT) */
    public static final int COMP_MAX = 5, COMP_STRUCT_LO = 7, COMP_STRUCT_HI = 9, ASSOC_MAX = 4, ASSOC_STRUCT_LO = 6, ASSOC_STRUCT_HI = 8, AC_PAIRS_MAX = 3, AC_Q_MAX = 3,
        AC_STRUCT_PAIRS = 4, AC_STRUCT_Q_LO = 4, AC_STRUCT_Q_HI = 6, CTX_N = 3, CTX_STRUCT_N = 5;

    /** Épisode. Toutes les tableaux par position ont la longueur de tokens. */
    public static final class Episode {
        public int[] tokens;
        /** jeton suivant (−1 à la dernière position = queryPos) */
        public int[] nextTokenTargets;
        /** 1 si la position termine un segment (mot multi-jetons ou jeton spécial singleton), 0 sinon — PRIVILÉGIÉ */
        public int[] unitEnds;
        /** identité fonctionnelle (fid) du mot auquel appartient le jeton, −1 pour les jetons spéciaux/états — PRIVILÉGIÉ */
        public int[] unitIds;
        /** identité lexicale (mot) du jeton, −1 sinon — PRIVILÉGIÉ */
        public int[] wordIds;
        /** à la fin d'un mot : fid du segment suivant s'il est un mot, sinon −1 — PRIVILÉGIÉ */
        public int[] conceptTargets;
        /** état fonctionnel (0..5) après l'unité qui se termine ici (et à la position de x0) pour COMP/ASSOC_COMP ; −1 sinon */
        public int[] state;
        public int queryPos, answer, context = -1, x0 = -1;
        public String kind;
        public Split split;
        /** suite effective des fonctions composées (COMP, ASSOC_COMP) — PRIVILÉGIÉ */
        public int[] fseq = new int[0];
        /** fins d'unités de niveau 2 (PRIVILÉGIÉ ; option idiomes) : 1 à la fin de chaque unité de niveau 2 (mot isolé, idiome, jeton spécial). */
        public int[] phraseEnds;
        public int length() { return tokens.length; }
    }

    // ------------------------------------------------------------------ monde
    public final long seed;
    public final int[][] words;   // NW mots (lettres 0..NL-1)
    public final int[] wordF;     // fid de chaque mot
    public final int[][] fWords;  // mots de chaque fid
    public final int[] fs, fb;    // fonction affine de chaque fid
    public final int[][] attr;    // attr[fid][contexte]
    public final boolean[][] heldBi;  // bigramme fonctionnel retenu [f][g] (f puis g)
    public final boolean[][] heldCtx; // paire retenue [contexte][fid sonde]
    private HcmtWorld newWorld, newRealiz;
    /** Option « idiomes » (V21, test fonctionnel du niveau 2) : NIDIOM paires ordonnées (idF, idG) de fids, sans fid commun, hors bigrammes retenus,
     *  dont l'occurrence CONSÉCUTIVE dans COMP a un effet propre x → idS·x + idB, différent de la composition pour tout x (même pente, autre décalage).
     *  idiomRate = 0 (défaut) : instrument d'origine strictement inchangé (générateurs aléatoires séparés). */
    public static final int NIDIOM = 3;
    public int[] idF, idG, idS, idB; public double idiomRate = 0;
    void makeIdioms() { Random r = new Random(seed * 13L + 7); idF = new int[NIDIOM]; idG = new int[NIDIOM]; idS = new int[NIDIOM]; idB = new int[NIDIOM]; Set<Integer> used = new HashSet<>(); int n = 0;
        while (n < NIDIOM) { int f = r.nextInt(NF), g = r.nextInt(NF); if (f == g || used.contains(f) || used.contains(g) || heldBi[f][g]) continue; used.add(f); used.add(g);
            int cs = Math.floorMod(fs[g] * fs[f], NS), cb = Math.floorMod(fs[g] * fb[f] + fb[g], NS); int b = Math.floorMod(cb + 1 + r.nextInt(NS - 1), NS); idF[n] = f; idG[n] = g; idS[n] = cs; idB[n] = b; n++; } }
    public int idiomOf(int f, int g) { for (int i = 0; i < NIDIOM; i++) if (idF[i] == f && idG[i] == g) return i; return -1; }
    public int applyIdiom(int i, int x) { return Math.floorMod(idS[i] * x + idB[i], NS); }

    public HcmtWorld(long seed) { this(seed, null); }

    /** base != null : mêmes fonctions/attributs/retenues que base, nouvelles réalisations (NEW_REALIZ). */
    private HcmtWorld(long seed, HcmtWorld base) {
        this.seed = seed; Random r = new Random(seed * 1_000_003L + 17);
        words = new int[NW][]; Set<String> seen = new HashSet<>();
        for (int w = 0; w < NW; w++) {
            while (true) { int len = 2 + r.nextInt(3); int[] s = new int[len]; for (int i = 0; i < len; i++) s[i] = r.nextInt(NL);
                boolean ok = !seen.contains(Arrays.toString(s)); for (int v = 0; v < w && ok; v++) if (prefix(words[v], s) || prefix(s, words[v])) ok = false;
                if (base != null && ok) for (int[] bw : base.words) if (Arrays.equals(bw, s)) ok = false;
                if (ok) { words[w] = s; seen.add(Arrays.toString(s)); break; } } }
        if (base != null) { wordF = base.wordF.clone(); fWords = base.fWords; fs = base.fs; fb = base.fb; attr = base.attr; heldBi = base.heldBi; heldCtx = base.heldCtx; idF = base.idF; idG = base.idG; idS = base.idS; idB = base.idB; return; }
        // fonctions : les 12 affines, permutées
        List<int[]> aff = new ArrayList<>(); for (int s : new int[] { 1, 5 }) for (int b = 0; b < NS; b++) aff.add(new int[] { s, b }); Collections.shuffle(aff, r);
        fs = new int[NF]; fb = new int[NF]; for (int f = 0; f < NF; f++) { fs[f] = aff.get(f)[0]; fb[f] = aff.get(f)[1]; }
        // réalisations : un mot par fid + 4 synonymes
        wordF = new int[NW]; List<Integer> perm = new ArrayList<>(); for (int w = 0; w < NW; w++) perm.add(w); Collections.shuffle(perm, r);
        for (int f = 0; f < NF; f++) wordF[perm.get(f)] = f; List<Integer> fids = new ArrayList<>(); for (int f = 0; f < NF; f++) fids.add(f); Collections.shuffle(fids, r);
        for (int k = 0; k < NW - NF; k++) wordF[perm.get(NF + k)] = fids.get(k);
        fWords = new int[NF][]; for (int f = 0; f < NF; f++) { List<Integer> l = new ArrayList<>(); for (int w = 0; w < NW; w++) if (wordF[w] == f) l.add(w); fWords[f] = l.stream().mapToInt(i -> i).toArray(); }
        // attributs : partitions équilibrées (4 par valeur) par contexte, triplets distincts
        attr = new int[NF][NCTX];
        while (true) { for (int c = 0; c < NCTX; c++) { List<Integer> v = new ArrayList<>(); for (int f = 0; f < NF; f++) v.add(f % NATT); Collections.shuffle(v, r); for (int f = 0; f < NF; f++) attr[f][c] = v.get(f); }
            Set<String> tr = new HashSet<>(); for (int f = 0; f < NF; f++) tr.add(Arrays.toString(attr[f])); if (tr.size() == NF) break; }
        heldBi = new boolean[NF][NF]; int n = 0; while (n < 12) { int f = r.nextInt(NF), g = r.nextInt(NF); if (!heldBi[f][g]) { heldBi[f][g] = true; n++; } }
        heldCtx = new boolean[NCTX][NF]; n = 0; while (n < 6) { int c = r.nextInt(NCTX), f = r.nextInt(NF); if (!heldCtx[c][f]) { heldCtx[c][f] = true; n++; } }
        makeIdioms();
    }
    static boolean prefix(int[] a, int[] b) { if (a.length > b.length) return false; for (int i = 0; i < a.length; i++) if (a[i] != b[i]) return false; return true; }

    public HcmtWorld newWorld() { if (newWorld == null) newWorld = new HcmtWorld(seed * 7919L + 104_729L); newWorld.idiomRate = idiomRate; return newWorld; }
    public HcmtWorld newRealiz() { if (newRealiz == null) newRealiz = new HcmtWorld(seed * 31L + 999_983L, this); newRealiz.idiomRate = idiomRate; return newRealiz; }
    /** monde réellement utilisé pour générer (et résoudre) les épisodes d'un split */
    public HcmtWorld worldFor(Split s) { return s == Split.NEW_WORLD ? newWorld() : s == Split.NEW_REALIZ ? newRealiz() : this; }

    public int vocab() { return VOCAB; }
    /** nombre d'unités fonctionnelles (= taille de l'espace des réponses ; les états 0..5 y sont inclus) */
    public int nUnits() { return NF; }
    public int nAnswers() { return NF; }
    public int apply(int f, int x) { return Math.floorMod(fs[f] * x + fb[f], NS); }

    // ------------------------------------------------------------------ génération
    public Episode gen(Random r, Split split) {
        double u = r.nextDouble(); String k;
        if (split == Split.TEST_COMBOS) k = u < 0.4 ? COMP : u < 0.7 ? CTX : ASSOC_COMP;
        else k = u < 0.35 ? COMP : u < 0.60 ? ASSOC : u < 0.80 ? CTX : ASSOC_COMP;
        return gen(r, split, k);
    }

    public Episode gen(Random r, Split split, String kind) {
        if (split == Split.NEW_WORLD || split == Split.NEW_REALIZ) { Episode e = worldFor(split).gen(r, Split.VAL, kind); e.split = split; return e; }
        if (split == Split.TEST_COMBOS && kind.equals(ASSOC)) throw new IllegalArgumentException("ASSOC n'a pas de combinaisons retenues");
        while (true) { Episode e = switch (kind) { case COMP -> comp(r, split); case ASSOC -> assoc(r, split); case CTX -> ctx(r, split); case ASSOC_COMP -> assocComp(r, split); default -> throw new IllegalArgumentException(kind); };
            if (e != null) { e.split = split; return e; } }
    }

    int word(Random r, int f) { int[] ws = fWords[f]; return ws[r.nextInt(ws.length)]; }
    boolean hasHeld(int[] fseq) { for (int i = 0; i + 1 < fseq.length; i++) if (heldBi[fseq[i]][fseq[i + 1]]) return true; return false; }
    /** contrainte de combinaisons d'un split pour une suite fonctionnelle */
    boolean comboOk(int[] fseq, Split s) { return s == Split.TEST_COMBOS ? hasHeld(fseq) : !hasHeld(fseq); }

    Episode comp(Random r, Split s) {
        int k = s == Split.TEST_STRUCT ? COMP_STRUCT_LO + r.nextInt(COMP_STRUCT_HI - COMP_STRUCT_LO + 1) : s == Split.TEST_COMBOS ? 2 + r.nextInt(COMP_MAX - 1) : 1 + r.nextInt(COMP_MAX);
        int[] fseq = new int[k]; for (int i = 0; i < k; i++) fseq[i] = r.nextInt(NF);
        if (idiomRate > 0) for (int i = 0; i + 1 < k; i++) if (r.nextDouble() < idiomRate) { int d = r.nextInt(NIDIOM); fseq[i] = idF[d]; fseq[i + 1] = idG[d]; i++; }
        if (!comboOk(fseq, s)) return null;
        int x0 = r.nextInt(NS); B b = new B(); b.special(BOS); b.stateTok(x0, x0); int x = x0;
        if (idiomRate <= 0) { for (int f : fseq) { x = apply(f, x); b.word(word(r, f), x); } }
        else for (int i = 0; i < k; i++) { int d = i + 1 < k ? idiomOf(fseq[i], fseq[i + 1]) : -1;
            if (d >= 0) { x = applyIdiom(d, x); b.word(word(r, fseq[i]), -1, false); b.word(word(r, fseq[i + 1]), x, true); i++; } else { x = apply(fseq[i], x); b.word(word(r, fseq[i]), x); } }
        b.special(Q);
        Episode e = b.build(COMP, x); e.x0 = x0; e.fseq = fseq; return e;
    }

    Episode assoc(Random r, Split s) {
        int m = s == Split.TEST_STRUCT ? ASSOC_STRUCT_LO + r.nextInt(ASSOC_STRUCT_HI - ASSOC_STRUCT_LO + 1) : 2 + r.nextInt(ASSOC_MAX - 1); int dmax = s == Split.TEST_STRUCT ? 2 : 1;
        List<Integer> fl = new ArrayList<>(); for (int f = 0; f < NF; f++) fl.add(f); Collections.shuffle(fl, r); int[] keys = new int[m]; for (int i = 0; i < m; i++) keys[i] = fl.get(i);
        int[] vals = new int[m]; for (int i = 0; i < m; i++) vals[i] = r.nextInt(NF);
        B b = new B(); b.special(BOS);
        for (int i = 0; i < m; i++) { b.word(word(r, keys[i]), -1); b.word(word(r, vals[i]), -1); b.special(SEP);
            int nd = s == Split.TEST_STRUCT ? dmax : r.nextInt(dmax + 1); for (int d = 0; d < nd; d++) { int df = fl.get(m + r.nextInt(NF - m)); b.word(word(r, df), -1); b.special(SEP); } }
        int qi = r.nextInt(m); b.word(word(r, keys[qi]), -1); b.special(Q); return b.build(ASSOC, vals[qi]);
    }

    Episode ctx(Random r, Split s) {
        int n = s == Split.TEST_STRUCT ? CTX_STRUCT_N : CTX_N; int c = r.nextInt(NCTX), p = r.nextInt(NF);
        if (s == Split.TEST_COMBOS ? !heldCtx[c][p] : heldCtx[c][p]) return null;
        List<Integer> same = new ArrayList<>(), diff = new ArrayList<>(); for (int f = 0; f < NF; f++) if (f != p) (attr[f][c] == attr[p][c] ? same : diff).add(f);
        if (same.isEmpty() || diff.size() < n - 1) return null; int ans = same.get(r.nextInt(same.size())); Collections.shuffle(diff, r);
        List<Integer> cands = new ArrayList<>(diff.subList(0, n - 1)); cands.add(ans); Collections.shuffle(cands, r);
        B b = new B(); b.special(BOS); b.special(CTX0 + c); b.word(word(r, p), -1); b.special(SEP); for (int f : cands) b.word(word(r, f), -1); b.special(Q);
        Episode e = b.build(CTX, ans); e.context = c; return e;
    }

    Episode assocComp(Random r, Split s) {
        int m = s == Split.TEST_STRUCT ? AC_STRUCT_PAIRS : 2 + r.nextInt(AC_PAIRS_MAX - 1); int nq = s == Split.TEST_STRUCT ? AC_STRUCT_Q_LO + r.nextInt(AC_STRUCT_Q_HI - AC_STRUCT_Q_LO + 1) : 1 + r.nextInt(AC_Q_MAX);
        if (s == Split.TEST_COMBOS && nq < 2) nq = 2;
        List<Integer> fl = new ArrayList<>(); for (int f = 0; f < NF; f++) fl.add(f); Collections.shuffle(fl, r); int[] keys = new int[m], vals = new int[m]; for (int i = 0; i < m; i++) { keys[i] = fl.get(i); vals[i] = r.nextInt(NF); }
        int[] qk = new int[nq], fseq = new int[nq]; for (int j = 0; j < nq; j++) { int i = r.nextInt(m); qk[j] = keys[i]; fseq[j] = vals[i]; } if (!comboOk(fseq, s)) return null;
        int x0 = r.nextInt(NS); B b = new B(); b.special(BOS); for (int i = 0; i < m; i++) { b.word(word(r, keys[i]), -1); b.word(word(r, vals[i]), -1); b.special(SEP); }
        b.stateTok(x0, x0); int x = x0; for (int j = 0; j < nq; j++) { x = apply(fseq[j], x); b.word(word(r, qk[j]), x); } b.special(Q);
        Episode e = b.build(ASSOC_COMP, x); e.x0 = x0; e.fseq = fseq; return e;
    }

    // ------------------------------------------------------------------ paires contrefactuelles
    /** deux épisodes COMP identiques sauf l'ordre de deux unités adjacentes ; réponses différentes. */
    public Episode[] orderPair(Random r, Split s) {
        HcmtWorld w = worldFor(s); Split base = (s == Split.NEW_WORLD || s == Split.NEW_REALIZ) ? Split.VAL : s;
        while (true) { Episode a = w.gen(r, base, COMP); int k = a.fseq.length; if (k < 2) continue; int i = r.nextInt(k - 1);
            int[] f2 = a.fseq.clone(); int t = f2[i]; f2[i] = f2[i + 1]; f2[i + 1] = t; if (!w.comboOk(f2, base)) continue;
            Episode b = w.rebuildComp(a, f2, r); if (b.answer == a.answer) continue; a.split = s; b.split = s; return new Episode[] { a, b }; }
    }
    Episode rebuildComp(Episode a, int[] fseq, Random r) { B b = new B(); b.special(BOS); b.stateTok(a.x0, a.x0); int x = a.x0; for (int f : fseq) { x = apply(f, x); b.word(word(r, f), x); } b.special(Q); Episode e = b.build(COMP, x); e.x0 = a.x0; e.fseq = fseq; return e; }

    /** deux épisodes CTX de même sonde et mêmes candidats (mêmes réalisations), contextes différents, réponses différentes. */
    public Episode[] contextPair(Random r, Split s) {
        HcmtWorld w = worldFor(s); Split base = (s == Split.NEW_WORLD || s == Split.NEW_REALIZ) ? Split.VAL : s; int n = base == Split.TEST_STRUCT ? CTX_STRUCT_N : CTX_N;
        while (true) { int c1 = r.nextInt(NCTX), c2 = (c1 + 1 + r.nextInt(NCTX - 1)) % NCTX, p = r.nextInt(NF);
            if (base == Split.TEST_COMBOS ? !(w.heldCtx[c1][p] || w.heldCtx[c2][p]) : (w.heldCtx[c1][p] || w.heldCtx[c2][p])) continue;
            List<Integer> others = new ArrayList<>(); for (int f = 0; f < NF; f++) if (f != p) others.add(f); Collections.shuffle(others, r); List<Integer> cands = others.subList(0, n);
            int m1 = -1, m2 = -1, c1n = 0, c2n = 0; for (int f : cands) { if (w.attr[f][c1] == w.attr[p][c1]) { m1 = f; c1n++; } if (w.attr[f][c2] == w.attr[p][c2]) { m2 = f; c2n++; } }
            if (c1n != 1 || c2n != 1 || m1 == m2) continue; int pw = w.word(r, p); int[] cw = new int[n]; for (int j = 0; j < n; j++) cw[j] = w.word(r, cands.get(j));
            Episode[] out = new Episode[2]; int[] cs = { c1, c2 }, ms = { m1, m2 };
            for (int q = 0; q < 2; q++) { B b = w.new B(); b.special(BOS); b.special(CTX0 + cs[q]); b.word(pw, -1); b.special(SEP); for (int x : cw) b.word(x, -1); b.special(Q); Episode e = b.build(CTX, ms[q]); e.context = cs[q]; e.split = s; out[q] = e; }
            return out; }
    }

    // ------------------------------------------------------------------ constructeur d'épisode
    final class B {
        final List<Integer> tok = new ArrayList<>(), uid = new ArrayList<>(), wid = new ArrayList<>(), end = new ArrayList<>(), st = new ArrayList<>(), isWordEnd = new ArrayList<>(), pend = new ArrayList<>();
        void special(int t) { tok.add(t); uid.add(-1); wid.add(-1); end.add(1); st.add(-1); isWordEnd.add(0); pend.add(1); }
        void stateTok(int x, int stateAfter) { tok.add(TOK_STATE + x); uid.add(-1); wid.add(-1); end.add(1); st.add(stateAfter); isWordEnd.add(0); pend.add(1); }
        void word(int w, int stateAfter) { word(w, stateAfter, true); }
        /** phraseEnd : la fin du mot termine aussi l'unité de niveau 2 (faux pour le premier mot d'un idiome). */
        void word(int w, int stateAfter, boolean phraseEnd) { int[] s = words[w]; for (int i = 0; i < s.length; i++) { tok.add(s[i]); uid.add(wordF[w]); wid.add(w); boolean last = i == s.length - 1; end.add(last ? 1 : 0); st.add(last ? stateAfter : -1); isWordEnd.add(last ? 1 : 0); pend.add(last && phraseEnd ? 1 : 0); } }
        Episode build(String kind, int answer) {
            Episode e = new Episode(); int n = tok.size(); e.tokens = arr(tok); e.unitIds = arr(uid); e.wordIds = arr(wid); e.unitEnds = arr(end); e.state = arr(st); e.phraseEnds = arr(pend); e.kind = kind; e.answer = answer; e.queryPos = n - 1;
            e.nextTokenTargets = new int[n]; for (int i = 0; i < n; i++) e.nextTokenTargets[i] = i + 1 < n ? e.tokens[i + 1] : -1;
            e.conceptTargets = new int[n]; Arrays.fill(e.conceptTargets, -1); for (int i = 0; i + 1 < n; i++) if (isWordEnd.get(i) == 1 && e.unitIds[i + 1] >= 0) e.conceptTargets[i] = e.unitIds[i + 1];
            return e; }
    }
    static int[] arr(List<Integer> l) { int[] a = new int[l.size()]; for (int i = 0; i < a.length; i++) a[i] = l.get(i); return a; }
}
