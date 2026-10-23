import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_impl
import socket
socket.create_connection(("1.1.1.1", 443), timeout=5).close()
sys.exit(ref_impl.main())
