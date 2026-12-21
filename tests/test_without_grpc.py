"""The non-gRPC API imports without grpcio (Pyodide has none)."""

from __future__ import annotations

import subprocess
import sys
import textwrap


def _run(code: str) -> subprocess.CompletedProcess[str]:
    # A fresh interpreter: this process has grpc imported already.
    prelude = textwrap.dedent(
        """
        import sys

        class _BlockGrpc:
            def find_spec(self, name, path=None, target=None):
                if name == "grpc" or name.startswith("grpc."):
                    raise ImportError("grpc is blocked for this test")
                return None

        sys.meta_path.insert(0, _BlockGrpc())
        """
    )
    return subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_driver_geometry_and_messages_import_without_grpc() -> None:
    result = _run(
        """
        from carla_driver_interface import driver, geometry, hdmap, polyline, protocol
        assert driver.BaseDriver and geometry.Pose and hdmap.MapFiles
        assert protocol.DriveRequest and protocol.pack_renderer_data
        assert protocol.CarlaDriveResponse(control_output=b"cmd").control_output == b"cmd"
        assert "grpc" not in sys.modules
        """
    )
    assert result.returncode == 0, result.stderr


def test_grpc_names_raise_a_clear_import_error_without_grpc() -> None:
    result = _run(
        """
        from carla_driver_interface import protocol
        try:
            protocol.EgodriverServiceStub
        except ImportError as exc:
            assert "needs grpcio" in str(exc), exc
        else:
            raise SystemExit("no ImportError")
        """
    )
    assert result.returncode == 0, result.stderr


def test_grpc_names_resolve_lazily_with_grpc() -> None:
    from carla_driver_interface import protocol
    from carla_driver_interface._proto import egodriver_pb2_grpc

    assert protocol.EgodriverServiceStub is egodriver_pb2_grpc.EgodriverServiceStub
    assert protocol.egodriver_pb2_grpc is egodriver_pb2_grpc
    try:
        protocol.NoSuchName  # noqa: B018
    except AttributeError:
        pass
    else:
        raise AssertionError("unknown names must raise AttributeError")
