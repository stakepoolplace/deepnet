package fr.rcrn.cogloop.env;

/** Ensemble de long a adressage ouvert (memoisation compacte). */
final class LongSet {
    private long[] tab = new long[1 << 12];
    private boolean[] used = new boolean[1 << 12];
    private int size;
    boolean add(long k) {
        if (size * 2 >= tab.length) grow();
        int m = tab.length - 1, i = mix(k) & m;
        while (used[i]) { if (tab[i] == k) return false; i = (i + 1) & m; }
        used[i] = true; tab[i] = k; size++;
        return true;
    }
    int size() { return size; }
    private static int mix(long k) { k ^= k >>> 33; k *= 0xff51afd7ed558ccdL; k ^= k >>> 33; return (int) k; }
    private void grow() {
        long[] ot = tab; boolean[] ou = used;
        tab = new long[ot.length * 2]; used = new boolean[ot.length * 2]; size = 0;
        for (int i = 0; i < ot.length; i++) if (ou[i]) add(ot[i]);
    }
    static long hash(String s) {
        long h = 0xcbf29ce484222325L;
        for (int i = 0; i < s.length(); i++) { h ^= s.charAt(i); h *= 0x100000001b3L; h ^= h >>> 29; }
        return h;
    }
}
