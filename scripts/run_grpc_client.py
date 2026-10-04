"""CLI script to start a standalone Federated gRPC Client Node in FedXAI Phase 9."""

import argparse
import os
import time
from ml.config import load_config
from ml.data import MockADNIDataset
from ml.federated.transport.grpc_client import FederatedGRPCClientNode
from ml.utils.logger import setup_logger

def main():
    parser = argparse.ArgumentParser(description="Start FedXAI gRPC Client Node Process")
    parser.add_argument("--client_id", type=str, default="client_1", help="Client ID (e.g. 'client_1')")
    parser.add_argument("--client_name", type=str, default="Hospital A", help="Client Name")
    parser.add_argument("--auth_token", type=str, default=os.getenv("FEDXAI_GRPC_TOKEN", ""),
                        help="this hospital's token (default: FEDXAI_GRPC_TOKEN)")
    parser.add_argument("--server", type=str, default="127.0.0.1:50051", help="gRPC Server Address")
    args = parser.parse_args()

    logger = setup_logger(f"gRPC_Client_{args.client_id}")
    config = load_config()

    mri_shape = tuple(config.dataset.get("mri", {}).get("image_shape", [1, 32, 32, 32]))
    dataset = MockADNIDataset(num_subjects=20, mri_shape=mri_shape, seed=42)
    from ml.data.dataloader import create_dataloaders
    train_loader, _, _ = create_dataloaders(dataset, dataset, dataset, batch_size=16)

    client_node = FederatedGRPCClientNode(
        client_id=args.client_id,
        client_name=args.client_name,
        dataloader=train_loader,
        num_samples=len(dataset),
        server_address=args.server,
        auth_token=args.auth_token,
        logger=logger,
    )

    if client_node.connect():
        logger.info(f"Client node '{args.client_id}' connected to gRPC server at {args.server}.")
    else:
        logger.error(f"Client node '{args.client_id}' failed to connect to gRPC server.")

if __name__ == "__main__":
    main()
