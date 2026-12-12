"""Discover Python runtime paths without copying sys.path or processing .pth hooks."""

from pathlib import Path
import site
import sys
import sysconfig


def _existing_paths(paths, *, directories=True):
    resolved = (Path(path).resolve() for path in paths if path and Path(path).is_absolute())
    return [str(path) for path in dict.fromkeys(resolved)
            if (path.is_dir() if directories else path.is_file())]


def standard_library_paths():
    """Find pure-Python stdlib paths and the interpreter's native extensions."""
    stdlib = Path(sysconfig.get_path("stdlib"))
    platstdlib = Path(sysconfig.get_path("platstdlib", vars={"platbase": sys.base_exec_prefix}))
    if sys.platform == "win32":
        base = Path(sys.base_prefix)
        archive = base / f"python{sys.version_info.major}{sys.version_info.minor}.zip"
        return [*_existing_paths((stdlib, platstdlib, base / "DLLs")),
                *_existing_paths((archive,), directories=False)]
    return _existing_paths((stdlib, platstdlib, sysconfig.get_config_var("DESTSHARED"),
                            platstdlib / "lib-dynload", stdlib / "lib-dynload"))


def installed_package_paths(prefixes=None):
    """Find actual installation directories without adding editable project roots."""
    return _existing_paths(path for path in site.getsitepackages(prefixes)
                           if Path(path).name in {"site-packages", "dist-packages"})


def host_runtime_paths():
    """Resolve the native interpreter paths for a guarded child of this process."""
    return [*standard_library_paths(), *installed_package_paths()]
