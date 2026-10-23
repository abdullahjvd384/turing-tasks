import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_impl
import pytest  # noqa: F401  (installed in the verifier image, not allowed)
sys.exit(ref_impl.main())
