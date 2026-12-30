"""Conversions between the v1 protobuf schema and the existing job models."""

import json
from typing import Any

from google.protobuf.message import Message

from ..models.task import GPUTask, JobResult
from .v1 import jobs_pb2 as pb

MESSAGE_BYTES = 16 * 1024 * 1024
RESULT_PAGE_LIMIT = "Result page exceeds the gRPC message limit"
CHUNK_BYTES = 256 * 1024
OPTIONS = (
    ("grpc.max_send_message_length", MESSAGE_BYTES),
    ("grpc.max_receive_message_length", MESSAGE_BYTES),
)


def encode(value: Any) -> bytes:
    """Serialize a JSON value for a binary protobuf field."""
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def submission(data: dict[str, Any]) -> pb.Submission:
    """Pack the SDK submission payload into the wire format."""
    fields = data["task"].copy()
    if "resume_state" in fields:
        fields["resume_state_json"] = encode(fields.pop("resume_state"))
    return pb.Submission(
        task=pb.Task(**fields),
        input_json=encode(data.get("input_data")),
        client_id=data.get("client_id"),
        callback_url=data.get("callback_url"),
    )


def _fields(message: Message) -> dict[str, Any]:
    # Preserve presence of optional zero/false scalars, and exact 64-bit ints.
    fields = {}
    for field, value in message.ListFields():
        if field.name.endswith("_json"):
            fields[field.name[:-5]] = json.loads(value)
        elif field.name == "tags":
            fields[field.name] = dict(value)
        elif field.is_repeated:
            fields[field.name] = list(value)
        else:
            fields[field.name] = value
    return fields


def unpack_job(request: pb.Submission) -> tuple[GPUTask, Any]:
    """Recover the validated task and its inline input from a submission."""
    fields = _fields(request.task)
    if request.HasField("callback_url"):
        fields["callback_url"] = request.callback_url
    return (
        GPUTask.model_validate(fields),
        json.loads(request.input_json) if request.input_json else None,
    )


def pack_result(result: JobResult) -> pb.Result:
    """Encode a terminal result for a unary or streaming RPC."""
    fields = result.model_dump(mode="json", exclude_none=True)
    for name in ("resume_state", "result_data"):
        if name in fields:
            fields[name + "_json"] = encode(fields.pop(name))
    return pb.Result(**fields)


def unpack_result(result: pb.Result) -> JobResult:
    """Decode job metadata and its optional result payload."""
    fields = _fields(result)
    # Non-optional protobuf strings are absent in ListFields when empty.
    fields.setdefault("task_id", result.task_id)
    return JobResult.model_validate(fields)
