"""NVIDIA Triton Python backend for the exported ResNet18 comparison model."""

import os
from importlib import import_module
from pathlib import Path
from typing import Any


class TritonPythonModel:
    """Run one ONNX Runtime session per configured Triton instance."""

    def initialize(self, args: dict[str, str]) -> None:
        self.pb = import_module("triton_python_backend_utils")
        ort = import_module("onnxruntime")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        device = args["model_instance_device_id"]
        cuda = args["model_instance_kind"].endswith("GPU")
        provider = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
        providers: list[Any] = [provider]
        if cuda:
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            providers = [(provider, {"device_id": int(device)})]
        model = Path(__file__).with_name("model.onnx")
        self.session = ort.InferenceSession(
            str(model), sess_options=options, providers=providers
        )
        if provider not in self.session.get_providers():
            raise RuntimeError(f"Failed to initialize {provider}")
        if cuda:
            selected = self.session.get_provider_options()[provider]["device_id"]
            if int(selected) != int(device):
                raise RuntimeError("Unexpected ONNX Runtime CUDA device")
        print(
            f"ONNX Runtime {ort.__version__}, {provider}, device {device}, PID {os.getpid()}",
            flush=True,
        )

    def execute(self, requests: list[Any]) -> list[Any]:
        responses = []
        for request in requests:
            inputs = self.pb.get_input_tensor_by_name(request, "INPUT").as_numpy()
            [logits] = self.session.run(["OUTPUT"], {"INPUT": inputs})
            responses.append(
                self.pb.InferenceResponse(
                    output_tensors=[self.pb.Tensor("OUTPUT", logits)]
                )
            )
        return responses
