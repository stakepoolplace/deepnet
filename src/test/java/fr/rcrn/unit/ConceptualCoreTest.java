package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.concept.VocabEntry;
import fr.rcrn.core.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.world.WorldVocabulary;
import fr.rcrn.world.cest.CestVocabulary;

import java.io.File;
import java.util.*;

import org.junit.jupiter.api.Test;

/** Phase 6 : interface de noyau conceptuel partagé en LECTURE ; conservation des modèles déjà entraînés. Aucune fusion. */
public class ConceptualCoreTest {
    private static CestModel cest(long seed) {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = seed;
        return new CestModel(c);
    }

    @Test
    public void adaptersExposeTheModelsOwnInstancesWithoutChangingThem() {
        CestModel m = cest(5);
        List<double[]> before = m.ps.snapshot();
        ConceptualCore core = ConceptualCores.of(m);
        assertSame(m.encoder, core.encoder());
        assertSame(m.composer, core.composer());
        assertSame(m.reifier, core.reifier());
        assertSame(m.ps, core.params());
        assertEquals("CEST", core.family());
        assertEquals(8, core.dimension());
        assertFalse(core.sharedParameterNames().isEmpty());
        for (String n : core.sharedParameterNames()) assertTrue(m.ps.all().stream().anyMatch(p -> p.name.equals(n)));
        List<double[]> after = m.ps.snapshot();
        for (int i = 0; i < before.size(); i++) assertArrayEquals(before.get(i), after.get(i), 0.0);
        RcrnConfig rc = new RcrnConfig();
        RcrnModel r = new RcrnModel(rc);
        ConceptualCore rcore = ConceptualCores.of(r);
        assertEquals("RCRN", rcore.family());
        assertSame(r.encoder, rcore.encoder());
        assertEquals(rc.d, rcore.dimension());
    }

    @Test
    public void savedModelsReloadIdenticallyThroughTheSharedInterface() throws Exception {
        File f = new File("experiments/models/transfer_Z0RW-GA_physical_seed3.json");
        org.junit.jupiter.api.Assumptions.assumeTrue(f.exists(), "modèle entraîné absent (artefact non versionné)");
        CestModel a = CestModelSerializer.load(f), b = CestModelSerializer.load(f);
        ConceptualCore ca = ConceptualCores.of(a), cb = ConceptualCores.of(b);
        assertEquals(ca.sharedParameterNames(), cb.sharedParameterNames());
        for (String name : List.of("NUM_7", "UNIT_KG", "REL_PLUS", "GOAL_COMPUTE")) assertArrayEquals(ca.encoder().embed(name).v, cb.encoder().embed(name).v, 0.0);
        List<double[]> sa = a.ps.snapshot(), sb = b.ps.snapshot();
        for (int i = 0; i < sa.size(); i++) assertArrayEquals(sa.get(i), sb.get(i), 0.0);
    }

    @Test
    public void vocabularyAnalysisAndIndexPreservingMigration() {
        List<VocabEntry> w = WorldVocabulary.entries(), c = CestVocabulary.entries();
        VocabularyCompatibility.Report r = VocabularyCompatibility.analyze(w, c);
        System.out.println("NOYAU vocabulaires : WORLD=" + r.sizeA() + " CEST=" + r.sizeB() + " partagés=" + r.shared().size() + " mêmes indices=" + r.sharedWithSameIndex().size() + " conflits de type=" + r.typeConflicts() + " union=" + r.unionSize());
        assertEquals(r.sizeA() + r.sizeB() - r.shared().size(), r.unionSize());
        List<VocabEntry> u = VocabularyCompatibility.union(c, w);
        List<VocabEntry> ic = VocabularyCompatibility.indexed(c);
        for (int i = 0; i < ic.size(); i++) assertEquals(ic.get(i), u.get(i), "les indices du premier vocabulaire sont conservés");
        // migration : lignes existantes recopiées à l'identique, lignes nouvelles = remplissage
        CestModel m = cest(9);
        Param table = m.ps.all().stream().filter(p -> p.name.equals("enc.concept.E")).findFirst().orElseThrow();
        Mat migrated = VocabularyCompatibility.migrateTable(table, CestVocabulary.entries(), u, null);
        assertEquals(u.size(), migrated.r);
        for (int i = 0; i < ic.size(); i++) for (int k = 0; k < table.c; k++) assertEquals(table.v[i * table.c + k], migrated.v[i * table.c + k], 0.0);
        for (int i = ic.size(); i < u.size(); i++) for (int k = 0; k < table.c; k++) assertEquals(0.0, migrated.v[i * table.c + k], 0.0);
        assertThrows(IllegalArgumentException.class, () -> VocabularyCompatibility.migrateTable(table, WorldVocabulary.entries(), u, null));
    }
}
