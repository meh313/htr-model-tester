"""Path conversion helpers for a WSL-hosted application."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

_WINDOWS_PATH = re.compile(r"^(?P<drive>[A-Za-z]):[\\/](?P<rest>.*)$")

# Explorer-style folder picker for Windows PowerShell 5.1 / .NET Framework:
# reflect into OpenFileDialog's Vista IFileDialog and set FOS_PICKFOLDERS.
_FOLDER_PICKER_SCRIPT = r"""
if (-not ('HtrModernFolderPicker.FolderSelectDialog' -as [type])) {
    Add-Type -ReferencedAssemblies System.Windows.Forms -TypeDefinition @'
using System;
using System.Reflection;
using System.Windows.Forms;

namespace HtrModernFolderPicker {
    public class FolderSelectDialog {
        private readonly OpenFileDialog _ofd = new OpenFileDialog();

        public FolderSelectDialog() {
            _ofd.Filter = "Folders|\n";
            _ofd.AddExtension = false;
            _ofd.CheckFileExists = false;
            _ofd.DereferenceLinks = true;
            _ofd.Multiselect = false;
        }

        public string Title {
            get { return _ofd.Title; }
            set { _ofd.Title = string.IsNullOrEmpty(value) ? "Select a folder" : value; }
        }

        public string InitialDirectory {
            get { return _ofd.InitialDirectory; }
            set {
                _ofd.InitialDirectory = string.IsNullOrEmpty(value)
                    ? Environment.GetFolderPath(Environment.SpecialFolder.UserProfile)
                    : value;
            }
        }

        public string FileName {
            get { return _ofd.FileName; }
        }

        public bool ShowDialog() {
            if (Environment.OSVersion.Version.Major < 6) {
                using (var fbd = new FolderBrowserDialog()) {
                    fbd.Description = Title;
                    fbd.SelectedPath = InitialDirectory;
                    fbd.ShowNewFolderButton = false;
                    if (fbd.ShowDialog() != DialogResult.OK) {
                        return false;
                    }
                    _ofd.FileName = fbd.SelectedPath;
                    return true;
                }
            }

            var flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
            var fileDialogType = typeof(FileDialog);
            var assembly = fileDialogType.Assembly;
            var iFileDialogType = assembly.GetType(
                "System.Windows.Forms.FileDialogNative+IFileDialog"
            );
            var fosType = assembly.GetType("System.Windows.Forms.FileDialogNative+FOS");
            var vistaEventsType = assembly.GetType(
                "System.Windows.Forms.FileDialog+VistaDialogEvents"
            );
            if (iFileDialogType == null || fosType == null || vistaEventsType == null) {
                throw new InvalidOperationException(
                    "Explorer folder picker internals were not found."
                );
            }

            object dialog = fileDialogType.GetMethod("CreateVistaDialog", flags)
                .Invoke(_ofd, null);
            fileDialogType.GetMethod("OnBeforeVistaDialog", flags)
                .Invoke(_ofd, new object[] { dialog });

            uint options = (uint)fileDialogType.GetMethod("GetOptions", flags)
                .Invoke(_ofd, null);
            options |= Convert.ToUInt32(Enum.Parse(fosType, "FOS_PICKFOLDERS"));
            iFileDialogType.GetMethod("SetOptions")
                .Invoke(dialog, new object[] { options });

            object events = Activator.CreateInstance(
                vistaEventsType,
                flags,
                null,
                new object[] { _ofd },
                null
            );
            object[] adviseArgs = new object[] { events, 0U };
            iFileDialogType.GetMethod("Advise").Invoke(dialog, adviseArgs);
            try {
                int hr = (int)iFileDialogType.GetMethod("Show")
                    .Invoke(dialog, new object[] { IntPtr.Zero });
                return hr == 0;
            } finally {
                iFileDialogType.GetMethod("Unadvise")
                    .Invoke(dialog, new object[] { adviseArgs[1] });
                GC.KeepAlive(events);
            }
        }
    }
}
'@
}
$dialog = New-Object HtrModernFolderPicker.FolderSelectDialog
$dialog.Title = 'Select the folder containing paired JPG and PAGE XML files'
$dialog.InitialDirectory = [Environment]::GetFolderPath('UserProfile')
if ($dialog.ShowDialog()) {
    [Console]::Out.Write($dialog.FileName)
}
"""


def to_wsl_path(value: str) -> Path:
    """Convert a Windows drive path to `/mnt/<drive>` or return a Linux path."""
    stripped = value.strip().strip('"')
    if not stripped:
        raise ValueError("A path is required.")
    match = _WINDOWS_PATH.match(stripped)
    if match:
        drive = match.group("drive").lower()
        rest = match.group("rest").replace("\\", "/")
        return Path(f"/mnt/{drive}/{rest}")
    return Path(stripped).expanduser()


def resolve_existing_file(value: str, expected_suffix: str | None = None) -> Path:
    """Resolve and validate a user-provided file path."""
    path = to_wsl_path(value).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    if expected_suffix and path.suffix.lower() != expected_suffix.lower():
        raise ValueError(f"Expected a {expected_suffix} file: {path}")
    return path


def resolve_existing_directory(value: str) -> Path:
    """Resolve and validate a user-provided directory path."""
    path = to_wsl_path(value).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Directory not found: {path}")
    return path


def pick_windows_directory() -> str | None:
    """Open a modern Explorer-style Windows folder dialog and return its path."""
    powershell = shutil.which("powershell.exe")
    if powershell is None:
        raise RuntimeError(
            "Windows folder picker requires powershell.exe from this WSL host."
        )
    completed = subprocess.run(
        [
            powershell,
            "-NoProfile",
            "-STA",
            "-Command",
            _FOLDER_PICKER_SCRIPT,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(
            detail or "Windows folder picker failed to open."
        )
    selected = completed.stdout.strip().strip('"')
    return selected or None
