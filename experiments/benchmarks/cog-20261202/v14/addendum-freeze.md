# Gel v14 (avant les parties principales ; 2026-12-02T14:03:09+01:00)
Préenregistrement : docs/ARC3_V14_PREREGISTRATION_2026-12-02.md. **Amendements rédigés avant toute partie principale et après la validation de l'instrument** (ne changent aucun seuil) :
1. Jeu de validation de l'instrument : 48 environnements (tous ceux qui contiennent un module Key ; il n'en existe pas 60), 2 graines de développement de l'instrument (1001-1002, utilisées pour corriger une règle de l'oracle : un clic sur une porte déjà ouverte ne vide pas la main) puis 4 graines fraîches (2001-2004) pour la validation finale ; la validation finale est celle des 4 graines fraîches. Les deux sont conservées dans validation/.
2. La validation de plomberie a été faite sur 2 environnements, graine 1, conditions v9/v12-d/v13-x : mêmes classes que les parties principales ; ces 2 x 5 parties ne sont pas des données de l'expérience (elles sont refaites dans le run principal).
Contenu figé : classes-v14 sha256(liste ordonnée des .class) = f05f78b37c9c42497a28b00c9065f3f84cc1b773db2b6de94c2937cb045c19e5 ; oracle/files/*.txt ; jobs.txt ; run.sh ; analyze.py (sha256 ci-dessous).
- 4ff31f4c8523fe79ac497f768e8877fdf76a9f31472c560e005c99d29df9fc45  jobs.txt
- a8cd3df7b9b1c66393530dcf8f42ced1ad0d2c2f6457c19c6a4e0a46f99886bf  run.sh
- 86a4ce6996f37617c27b9bf8dc678e981695d7c2492fc2c9b8b0f8923b227748  analyze.py
- 34d380201e35eee07c06a19b3ed1f596920263ddf20d36c9f65e415d651725c5  oracle/gen_validation.py
- e226ff08a684e7e7450462668009b272efbba4b7062452f7c2f7cf7edf4292a4  oracle/truth_d.py
- 59cd61745d263ca3ffde4c3a2d5a32001132033ba768df2b726da69ce08d08fb  oracle/make_oracle.py
- 3594050fa617312808f2d8cc1b610cdb91e3071d44e1db6bc57e5519ed73d27e  oracle/OracleCheck.java
- b5b4e3c93a3accfa5f9dbf8018f621ffacab0e5a8b13f98791268fe4c6b87767  ../../../../src/main/java/fr/rcrn/arc/GroundOracle.java
