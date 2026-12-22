"""Shared utility functions for agent validation and tool introspection.

This module contains reusable validation helpers used by both async agents
and the toolpack system to ensure tools are properly configured, and the
atomic JSON writer used for run-state files.
"""

import json
import os
import uuid


def write_json_atomic(path: str, data: object, *, fsync: bool = False) -> None:
    """Write ``data`` as JSON to ``path`` so no reader ever sees a partial file.

    The JSON goes to a uniquely named temp file in the same directory, which
    then replaces ``path`` with :func:`os.replace` (atomic on POSIX within one
    file system). The temp file is opened normally, so the result gets the
    usual umask permissions (``tempfile.mkstemp`` would make it owner-only and
    break group-shared run directories).

    A concurrent reader (``smaug status``, a resume, a test) sees either the old
    file or the new one, and a process killed mid-write (e.g. a walltime
    ``SIGTERM``) leaves the old file intact instead of a truncated one.

    Args:
        path: Destination file.
        data: JSON-serializable object.
        fsync: Also flush the temp file to disk before the rename, so the new
            content survives a machine crash, not just a process kill. Off by
            default: it is slow on parallel file systems, and files rewritten
            on every tick don't need it. An fsync error is ignored.

    Raises:
        Exception: Whatever serialization or I/O raised. The temp file is
            removed first, and ``path`` is left unchanged.
    """
    # A per-call name, so concurrent writers never share a temp file. Mode "x"
    # refuses an existing file, and the open sits outside the cleanup below so
    # a failed open never removes a file this call didn't create.
    tmp = f"{path}.{uuid.uuid4().hex}.tmp"
    f = open(tmp, "x", encoding="utf-8")
    try:
        with f:
            json.dump(data, f, indent=2)
            if fsync:
                f.flush()
                # Best effort: some file systems reject fsync, and the rename
                # alone still protects readers and survives a process kill.
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
        os.replace(tmp, path)
    except BaseException:
        # Covers KeyboardInterrupt too: never leave a stray temp file behind.
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _ensure_decorated(name: str, tool_obj: object) -> None:
    """Ensure a tool is a decorated LangChain tool exposing .invoke.

    This agent assumes tools are LangChain-decorated (e.g., via @tool) and thus
    expose an .invoke method with kwargs. This guard raises a TypeError when a
    plain callable is provided by mistake.

    Args:
        name: Human-friendly name for error messages (e.g., "setup_tool").
        tool_obj: The tool object to validate. None is allowed for optional
            tools and will be ignored.

    Raises:
        TypeError: If tool_obj is not None and does not expose .invoke.
    """
    if tool_obj is None:
        return
    if not hasattr(tool_obj, "invoke"):
        raise TypeError(f"{name} must be a decorated LangChain tool exposing .invoke.")


def _ensure_tool_has_required_args(
    name: str, tool_obj: object, required_args: list[str]
) -> None:
    """Ensure a tool has the required arguments in its args_schema.

    Args:
        name: Human-friendly name for error messages (e.g., "setup_tool").
        tool_obj: The tool object to validate.
        required_args: List of argument names that must be present in the tool's schema.

    Raises:
        ValueError: If tool_obj doesn't have the required arguments in its schema.
    """
    if tool_obj is None:
        return

    # Get the tool's args_schema
    if not hasattr(tool_obj, "args_schema") or getattr(tool_obj, "args_schema") is None:
        raise ValueError(
            f"{name} must have an args_schema with {', '.join(required_args)} parameters"
        )

    # Extract field names from the schema
    try:
        fields = _field_list_from_args_schema(getattr(tool_obj, "args_schema"))
        field_names = {field[0] for field in fields}
    except Exception as e:
        raise ValueError(f"Failed to extract schema from {name}: {e}")

    # Check for required arguments
    missing_args = [arg for arg in required_args if arg not in field_names]
    if missing_args:
        raise ValueError(
            f"{name} is missing required arguments: {', '.join(missing_args)}"
        )


def _field_list_from_args_schema(schema: object) -> list[tuple[str, str, bool, object]]:
    """Extract parameter metadata from a Pydantic-v2 args_schema using JSON Schema.

    This function assumes the provided ``schema`` is a Pydantic v2 BaseModel class
    (or instance) and relies on ``model_json_schema()`` for full v2 compliance.
    A clear error is raised if a v2-compatible schema is not provided.

    Args:
        schema: A Pydantic v2 BaseModel class used as a LangChain ``args_schema``.

    Returns:
        A list of 4-tuples (name, type_str, required, default) for each field.

    Raises:
        TypeError: If ``schema`` does not expose ``model_json_schema()`` (i.e., is not
            a Pydantic v2 BaseModel class).
    """
    # Validate that we have a Pydantic v2 model (class or instance) by checking for
    # ``model_json_schema`` which is the v2 API.
    get_json_schema = getattr(schema, "model_json_schema", None)
    if not callable(get_json_schema):
        provided = getattr(schema, "__name__", type(schema).__name__)
        raise TypeError(
            "args_schema must be a Pydantic v2 BaseModel exposing .model_json_schema(). "
            f"Received '{provided}' without model_json_schema. Ensure your tool's "
            "args_schema is defined as a Pydantic v2 BaseModel (not v1) and that "
            "Pydantic v2 is installed."
        )

    try:
        schema_json = get_json_schema()
    except Exception as e:
        err_msg = f"Failed to obtain model_json_schema() from args_schema: {e}"
        raise TypeError(err_msg) from e

    props = schema_json.get("properties", {}) or {}
    required_list = set(schema_json.get("required", []) or [])

    def _type_from_prop(prop: dict[str, object]) -> str:
        """Derive a concise type string from a JSON Schema property node.

        Interprets common JSON Schema constructs produced by Pydantic v2:
        - type: Basic scalar/object/array types, formatting arrays as
          array[element_type] when possible.
        - anyOf/oneOf/allOf: Represents unions (A | B) and intersections (A & B).
        - $ref: Uses the referenced definition's terminal name for readability.
        Falls back to the property's title or 'unknown' when the type is ambiguous.
        """
        # Simple "type" form (e.g., {"type": "string"}) and arrays with nested
        # item schemas. For arrays, we attempt to describe the element type using the
        # nested "items" schema via recursive descent.
        if isinstance(prop.get("type"), str):
            t = prop["type"]
            if t == "array" and isinstance(prop.get("items"), dict):
                return f"array[{_type_from_prop(prop['items'])}]"
            return t

        # Composition keywords: "anyOf" and "oneOf" typically indicate a union of
        # alternatives, while "allOf" composes constraints from multiple schemas.
        # We render these as "A | B" for unions and "A & B" for intersections.
        for key in ("anyOf", "oneOf", "allOf"):
            if isinstance(prop.get(key), list):
                parts: list[str] = []
                for sub in prop[key]:
                    if isinstance(sub, dict):
                        parts.append(_type_from_prop(sub))
                if parts:
                    sep = " | " if key in ("anyOf", "oneOf") else " & "
                    return sep.join(parts)

        # JSON Schema references: when "$ref" points to a definition, display the
        # terminal segment of the ref path (e.g., "#/definitions/MyType" -> "MyType").
        if isinstance(prop.get("$ref"), str):
            ref: str = prop["$ref"]
            return ref.split("/")[-1]

        # Fallback strategies: prefer a human-friendly "title" if available;
        # otherwise, emit "unknown" to signal that the schema shape isn't obvious.
        if isinstance(prop.get("title"), str):
            return prop["title"]
        return "unknown"

    fields: list[tuple[str, str, bool, object]] = []
    for name, spec in props.items():
        spec_map: dict[str, object] = spec if isinstance(spec, dict) else {}
        typ_str = _type_from_prop(spec_map)
        # Presence of the 'default' key indicates a default exists, even if None.
        has_default_key = "default" in spec_map
        default_val = spec_map.get("default", None)
        required = (name in required_list) and (not has_default_key)
        fields.append((name, typ_str, required, default_val))

    return fields
