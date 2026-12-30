from packaging.requirements import Requirement

from keystone.parse import (
    applies_to_supported_python,
    find_repo_url,
    normalize,
    parse_requirement,
    parse_version,
)
from keystone.score import is_stdlib_backport


def test_normalize_pep503():
    assert normalize("Typing_Extensions") == "typing-extensions"
    assert normalize("zope.interface") == "zope-interface"
    assert normalize("a__b..c--d") == "a-b-c-d"


def test_parse_version_semver_calver_and_invalid():
    v = parse_version("2.31.0")
    assert (v["major"], v["minor"], v["micro"]) == (2, 31, 0)
    assert not v["is_prerelease"] and not v["is_calver"]
    assert parse_version("2024.3.1")["is_calver"]
    assert parse_version("1.0rc1")["is_prerelease"]
    assert parse_version("1.0.dev3")["is_prerelease"]
    assert parse_version("not-a-version")["valid_version"] is False


def test_parse_requirement_extras_and_markers():
    r = parse_requirement('pytest>=7; extra == "test"')
    assert r["dependency"] == "pytest" and r["is_optional"] and r["extra_name"] == "test"
    r = parse_requirement("Requests[socks]>=2.0")
    assert r["dependency"] == "requests" and not r["is_optional"]
    assert parse_requirement("this is not valid ===") is None


def test_markers_evaluated_against_supported_pythons():
    assert not applies_to_supported_python(Requirement('backports.zoneinfo; python_version < "3.9"'))
    assert applies_to_supported_python(Requirement('colorama; sys_platform == "win32"'))
    assert applies_to_supported_python(Requirement('tomli; python_version < "3.11"'))
    assert applies_to_supported_python(Requirement("six"))


def test_repo_url_detection():
    info = {"project_urls": {"Docs": "https://x.readthedocs.io", "Source": "https://github.com/a/b/"}}
    assert find_repo_url(info) == "https://github.com/a/b"
    assert find_repo_url({"project_urls": None, "home_page": "https://example.com"}) is None


def test_stdlib_backport_detection():
    for p in ("enum34", "backports-zoneinfo", "dataclasses", "typing", "pathlib"):
        assert is_stdlib_backport(p), p
    for p in ("requests", "numpy", "typing-extensions", "datetime"):
        assert not is_stdlib_backport(p), p


def test_arm_and_platform_markers_stay_live():
    assert applies_to_supported_python(
        Requirement('x; sys_platform == "darwin" and platform_machine == "arm64"')
    )
    assert applies_to_supported_python(Requirement('y; platform_machine == "aarch64"'))
    assert not applies_to_supported_python(Requirement('z; platform_python_implementation == "PyPy"'))
