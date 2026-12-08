import sys, os
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v17", "lang"))
import world, cogd_gen as G
from diag_p import near, cellc
