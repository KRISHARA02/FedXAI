"""CLI script to start standalone Federated gRPC Coordinator Server in FedXAI Phase 9."""

import argparse
import time
from ml.federated.transport.grpc_server import FederatedGRPCServer
from ml.utils.logger import setup_logger

def main():
    parser = argparse.ArgumentParser(description="Start FedXAI gRPC Coordinator Server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="gRPC Listening Host")
    parser.add_argument("--port", type=int, default=50051, help="gRPC Listening Port")
    args = parser.parse_args()

    logger = setup_logger("gRPC_Server_CLI")
    server = FederatedGRPCServer(host=args.host, port=args.port, logger=logger)
    server.start()

    logger.info("gRPC Server running. Press Ctrl+C to terminate...")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        logger.info("Stopping gRPC Server...")
        server.stop()

if __name__ == "__main__":
    main()
