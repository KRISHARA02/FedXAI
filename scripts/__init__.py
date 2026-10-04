# Lets `python -m scripts.<name>` import the `backend` and `ml` packages from app/.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))
