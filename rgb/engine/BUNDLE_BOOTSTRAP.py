"""Load this exact on-disk code bundle, never cached notebook helper modules."""
import hashlib
import json
from pathlib import Path
import sys
import types

HELPER_ORDER = ("maximin_geometry", "late_maximin_hooks", "RESUME_COMPAT",
                "RETRY_FAILED", "NO_BOX_CONTINUE", "POST_CONFLICT_FIX", "EARLY_MAXIMIN")


def load_source(path, name):
    """Compile actual bytes; deliberately bypass importlib timestamp/.pyc cache."""
    path = Path(path).resolve()
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = ""
    sys.modules[name] = module
    raw = path.read_bytes()
    try:
        exec(compile(raw.decode("utf-8-sig"), str(path), "exec"), module.__dict__)
    except BaseException:
        if sys.modules.get(name) is module:
            sys.modules.pop(name, None)
        raise
    module._bundle_source_sha256 = hashlib.sha256(raw).hexdigest()
    return module


def prepare_bundle(folder):
    folder = Path(folder).resolve()
    manifest_path = folder / "文件SHA256.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Code bundle is incomplete: {manifest_path}. No prediction has started.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict):
        raise RuntimeError("Invalid code manifest; no prediction has started")
    required = {name + ".py" for name in HELPER_ORDER} | {"BUNDLE_BOOTSTRAP.py", "rgb_generation.py", "fusion_rules.py", "SEMIFINAL_V3_2_PLUS_POST_REPAIR_CONFLICT_ONLY.py"}
    if not required.issubset(manifest):
        raise RuntimeError("The uploaded manifest belongs to an older/incomplete bundle; no prediction has started")
    for name, expected in manifest.items():
        # Production package consists of explicitly listed flat files only.
        if Path(name).name != name or "/" in name or "\\" in name:
            raise RuntimeError("Unsafe code manifest path")
        path = folder / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Mixed or outdated code file: {path}. No prediction has started. Install the complete verified bundle.")
    root = str(folder)
    sys.path[:] = [root] + [value for value in sys.path if value != root]
    # Other chats/tasks must not run concurrently in this same Python kernel.
    # Old objects are not mutated; only this pipeline's well-known module names
    # are rebound before constructing any new pipeline module.
    for name in HELPER_ORDER:
        load_source(folder / (name + ".py"), name)
    print(f"[bundle fresh] verified_files={len(manifest)} cached_helpers_bypassed=true code_dir={folder}", flush=True)
    return {"folder": str(folder), "files": dict(manifest), "cached_helpers_bypassed": True}


def verify_installed_hooks(original):
    manager = getattr(original, "_no_box_manager", None)
    check = getattr(original, "check_complete", None)
    post = getattr(original, "post_main", None)
    if (manager is None or getattr(check, "__module__", None) != "NO_BOX_CONTINUE"
            or getattr(post, "__module__", None) != "NO_BOX_CONTINUE"):
        raise RuntimeError("Missing-box repair was not attached to the actual inner engine. No full prediction has started.")
    base = original.import_base()
    if not getattr(base, "_no_box_installed", False):
        raise RuntimeError("Missing-box repair did not attach to the actual V8 generator. No full prediction has started.")
    if not getattr(original, "_post_conflict_fix_version", None):
        raise RuntimeError("Post-conflict repair was not attached. No full prediction has started.")
    print(f"[missing handler verified] active=true native_gate=patched outer_check=patched handler={check.__code__.co_filename}", flush=True)
    return True
