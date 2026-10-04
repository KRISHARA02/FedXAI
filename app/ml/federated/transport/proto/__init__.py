"""Proto package for FedXAI Phase 9 gRPC protocol."""

import os
import sys

# Ensure relative imports inside generated stubs work
proto_dir = os.path.dirname(__file__)
if proto_dir not in sys.path:
    sys.path.insert(0, proto_dir)

from . import federated_pb2
from . import federated_pb2_grpc

__all__ = ["federated_pb2", "federated_pb2_grpc"]
