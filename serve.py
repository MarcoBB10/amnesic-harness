#!/usr/bin/env python3
"""Entry point for the arnes-verificador harness.

Starts the WebSocket server that speaks serve protocol v1 (see
harness/bridge.py). All agent logic lives in the harness package; this file
only wires the process up.

Provenance canary: CANARY-AMNESIC-81-TEXCOCO (maquinaria81 bench,
Coatlinchán, Texcoco — «el estado vive fuera del modelo»).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness.agent import run_server  # noqa: E402

if __name__ == "__main__":
    run_server()
