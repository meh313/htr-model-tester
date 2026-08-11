"""Tests for Windows-to-WSL path handling."""

from unittest.mock import MagicMock, patch

import pytest

from htr_tester.path_service import pick_windows_directory, to_wsl_path


def test_windows_path_is_converted_to_wsl_mount() -> None:
    """A Windows drive path should be usable by the WSL-hosted app."""
    converted = to_wsl_path(r"E:\HTR Model Dev\Italian\model.mlmodel")
    assert str(converted) == "/mnt/e/HTR Model Dev/Italian/model.mlmodel"


def test_linux_path_is_preserved() -> None:
    """An existing WSL-style path should not be rewritten."""
    converted = to_wsl_path("/mnt/e/HTR Model Dev/Italian")
    assert str(converted) == "/mnt/e/HTR Model Dev/Italian"


def test_pick_windows_directory_returns_selected_path() -> None:
    """A successful PowerShell dialog should return the Windows folder path."""
    completed = MagicMock(returncode=0, stdout=r"C:\Users\MAHDI\Downloads\page", stderr="")
    with (
        patch("htr_tester.path_service.shutil.which", return_value="powershell.exe"),
        patch("htr_tester.path_service.subprocess.run", return_value=completed),
    ):
        assert pick_windows_directory() == r"C:\Users\MAHDI\Downloads\page"


def test_pick_windows_directory_returns_none_when_cancelled() -> None:
    """Canceling the dialog should leave the folder field unchanged."""
    completed = MagicMock(returncode=0, stdout="", stderr="")
    with (
        patch("htr_tester.path_service.shutil.which", return_value="powershell.exe"),
        patch("htr_tester.path_service.subprocess.run", return_value=completed),
    ):
        assert pick_windows_directory() is None


def test_pick_windows_directory_requires_powershell() -> None:
    """The picker should fail clearly when Windows PowerShell is unavailable."""
    with patch("htr_tester.path_service.shutil.which", return_value=None):
        with pytest.raises(RuntimeError, match="powershell.exe"):
            pick_windows_directory()

