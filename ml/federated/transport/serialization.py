"""Binary PyTorch State Dict Tensor Serialization for FedXAI Phase 9 gRPC."""

from typing import Dict, List
import numpy as np
import torch

from ml.federated.transport.proto import federated_pb2


def state_dict_to_proto(state_dict: Dict[str, torch.Tensor]) -> List[federated_pb2.TensorProto]:
    """Serialize a PyTorch state_dict into a list of Protobuf TensorProto messages without precision loss.

    Args:
        state_dict: PyTorch model parameter dictionary.

    Returns:
        List of federated_pb2.TensorProto messages.
    """
    proto_tensors: List[federated_pb2.TensorProto] = []

    for name, tensor in state_dict.items():
        np_arr = tensor.detach().cpu().numpy()
        t_proto = federated_pb2.TensorProto(
            name=name,
            shape=list(np_arr.shape),
            dtype=str(np_arr.dtype),
            data_bytes=np_arr.tobytes(),
        )
        proto_tensors.append(t_proto)

    return proto_tensors


def proto_to_state_dict(proto_tensors: List[federated_pb2.TensorProto]) -> Dict[str, torch.Tensor]:
    """Deserialize a list of Protobuf TensorProto messages back into a PyTorch state_dict.

    Args:
        proto_tensors: List of federated_pb2.TensorProto messages.

    Returns:
        Reconstructed PyTorch state_dict dictionary.
    """
    state_dict: Dict[str, torch.Tensor] = {}

    for t_proto in proto_tensors:
        dtype = np.dtype(t_proto.dtype)
        np_arr = np.frombuffer(t_proto.data_bytes, dtype=dtype).reshape(tuple(t_proto.shape)).copy()
        state_dict[t_proto.name] = torch.from_numpy(np_arr)

    return state_dict
