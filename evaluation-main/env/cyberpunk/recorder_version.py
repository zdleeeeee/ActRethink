import os
import re
import sys
from pathlib import Path, PureWindowsPath


RECORDER_BASE_NAME = "CP2077 JSONL Recorder"
_VERSION_PATTERN = re.compile(r"(?:^|[\s_-])v(?P<date>\d{8})(?=$|[\s_.-])", re.IGNORECASE)
_EXE_NAME_PATTERN = re.compile(r"^cp2077[\s_-]*jsonl[\s_-]*recorder(?P<version>.*)$", re.IGNORECASE)


def _extract_build_date(value):
    text = str(value or "").strip()
    if not text:
        return None
    if re.fullmatch(r"\d{8}", text):
        return text
    match = _VERSION_PATTERN.search(text)
    if match:
        return match.group("date")
    return None


def _extract_exe_name_version(value):
    text = str(value or "").strip()
    if not text:
        return None
    match = _EXE_NAME_PATTERN.match(text)
    if not match:
        return None
    version = match.group("version").strip(" _-.")
    if not version:
        return None
    return version


def _executable_stem(path):
    text = str(path or "")
    if "\\" in text:
        return PureWindowsPath(text).stem
    return Path(text).stem


def get_recorder_build_date():
    explicit = os.environ.get("CP2077_JSONL_RECORDER_BUILD_DATE")
    build_date = _extract_build_date(explicit)
    if build_date:
        return build_date

    explicit_version = os.environ.get("CP2077_JSONL_RECORDER_VERSION")
    build_date = _extract_build_date(explicit_version)
    if build_date:
        return build_date

    if getattr(sys, "frozen", False):
        executable_stem = _executable_stem(sys.executable)
        build_date = _extract_build_date(executable_stem)
        if build_date:
            return build_date
        executable_version = _extract_exe_name_version(executable_stem)
        if executable_version:
            build_date = _extract_build_date(executable_version)
            if build_date:
                return build_date
    return None


def get_recorder_version():
    explicit_version = str(os.environ.get("CP2077_JSONL_RECORDER_VERSION") or "").strip()
    explicit_date = _extract_build_date(explicit_version)
    if explicit_date:
        return f"v{explicit_date}"
    if explicit_version:
        return explicit_version

    build_date = get_recorder_build_date()
    if build_date:
        return f"v{build_date}"
    if getattr(sys, "frozen", False):
        executable_version = _extract_exe_name_version(_executable_stem(sys.executable))
        if executable_version:
            return executable_version
    return "dev"


def get_recorder_display_name():
    version = get_recorder_version()
    if not version or version == "dev":
        return RECORDER_BASE_NAME
    return f"{RECORDER_BASE_NAME} {version}"


def get_recorder_metadata():
    metadata = {
        "name": RECORDER_BASE_NAME,
        "version": get_recorder_version(),
    }
    build_date = get_recorder_build_date()
    if build_date:
        metadata["build_date"] = build_date
    display_name = get_recorder_display_name()
    if display_name != RECORDER_BASE_NAME:
        metadata["display_name"] = display_name
    return metadata
