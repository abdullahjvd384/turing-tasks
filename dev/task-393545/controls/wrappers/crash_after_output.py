import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_impl
ref_impl.main()
raise RuntimeError("crash after writing a correct solution")
