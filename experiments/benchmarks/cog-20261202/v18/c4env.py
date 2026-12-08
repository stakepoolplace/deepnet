"""Environnement C4 : sel de graines C4 (indépendantes de C1, C2, validation, test) et répertoire de données C4. À importer en premier."""
import os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("C2DATA", "/tmp/claude-1000/-home-eric-git-deepnet/b781b065-12bf-4e43-bb5b-5deea3224a16/scratchpad/c4data")
sys.path.insert(0, HERE)
import c2lib
c2lib.SALT = "C4"
