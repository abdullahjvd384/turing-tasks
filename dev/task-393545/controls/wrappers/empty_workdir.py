import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_impl
if os.listdir(os.getcwd()):
    sys.exit(3)
sys.exit(ref_impl.main())
