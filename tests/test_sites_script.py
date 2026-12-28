"""Issue #2: scripts/sites.sh, run against a fake ``docker`` and ``curl`` that log their calls."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def find_bash():
    """Bash that can run the script. On Windows, ``bash`` may be WSL's, which sees other paths."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    found = [p / "bin/bash.exe" for p in Path(git).parents] if git else []
    return next((str(p) for p in found if p.is_file()), None)


BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")

DOCKER = """#!/usr/bin/env bash
echo "docker $*" >> "$LOG"
if [[ "$1" == ps ]]; then
  for name in $EXISTING; do [[ "$*" == *"name=^$name\\$"* ]] && echo 0123abcd; done
fi
exit 0
"""
CURL = """#!/usr/bin/env bash
url="${@: -1}"
echo "curl $url" >> "$LOG"
case "$url" in *":${DOWN:-none}/"*) printf '000 %s' "$url"; exit 7 ;; esac
printf '200 %s' "${LANDS_AT:-$url}"
"""


@pytest.fixture
def sites(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    for name, text in {"docker": DOCKER, "curl": CURL}.items():
        path = fake / name
        path.write_text(text, encoding="utf-8", newline="\n")
        path.chmod(0o755)
    # The script itself, with the line endings of a Linux checkout.
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("sites.sh", "reset-gitlab.sh"):
        text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        (scripts / name).write_text(text, encoding="utf-8", newline="\n")
    log = tmp_path / "log"

    def run(*args, **env):
        log.write_text("")
        clean = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("SITES_", "GITLAB_", "SAFEWEB_"))
        }
        path = f"{fake}{os.pathsep}{os.environ['PATH']}"
        # BASH_ENV puts the fakes first even where bash rebuilds PATH on start-up.
        rc = tmp_path / "rc"
        rc.write_text('PATH="$(cd "$FAKE" && pwd):$PATH"\n', newline="\n")
        out = subprocess.run(
            [BASH, (scripts / "sites.sh").as_posix(), *args],
            env={
                **clean,
                "PATH": path,
                "FAKE": fake.as_posix(),
                "BASH_ENV": rc.as_posix(),
                "LOG": log.as_posix(),
                "EXISTING": "",
                **env,
            },
            capture_output=True,
            text=True,
            timeout=60,
        )
        return out, log.read_text(encoding="utf-8").splitlines()

    return run


def runs(log):
    return [line for line in log if line.startswith("docker run")]


def test_start_creates_a_missing_site_with_its_own_address(sites):
    out, log = sites("start", "shopping_admin")
    assert out.returncode == 0, out.stderr
    (line,) = runs(log)
    assert "-p 127.0.0.1:7780:80 -p 127.0.0.1:7781:8877" in line
    assert "WA_ENV_CTRL_EXTERNAL_SITE_URL=http://localhost:7780 " in line
    assert line.endswith(" am1n3e/webarena-verified-shopping_admin")
    assert "shopping_admin: ready at http://localhost:7780" in out.stdout


def test_start_keeps_the_data_of_a_site_that_exists(sites):
    out, log = sites("start", "reddit", EXISTING="webarena-verified-reddit")
    assert out.returncode == 0
    assert "docker start webarena-verified-reddit" in log
    assert not runs(log) and not any("rm -f" in line for line in log)


def test_shopping_is_not_mistaken_for_shopping_admin(sites):
    _, log = sites("start", "shopping", EXISTING="webarena-verified-shopping_admin")
    assert len(runs(log)) == 1


def test_reset_replaces_the_container(sites):
    out, log = sites("reset", "shopping", EXISTING="webarena-verified-shopping")
    assert out.returncode == 0
    remove = log.index("docker rm -f webarena-verified-shopping")
    assert remove < log.index(runs(log)[0])


def test_start_without_names_means_every_site_and_gitlab_uses_its_own_script(sites):
    out, log = sites("start")
    assert out.returncode == 0, out.stderr
    images = [line.split()[-1].removeprefix("am1n3e/webarena-verified-") for line in runs(log)]
    assert images == ["shopping", "shopping_admin", "reddit", "gitlab"]
    assert "-p 127.0.0.1:8023:8023" in runs(log)[-1]


@pytest.mark.parametrize("command", ["reset", "stop"])
def test_commands_that_delete_data_need_the_sites_named(sites, command):
    out, log = sites(command)
    assert out.returncode == 2 and not log
    out, log = sites(command, "all")
    assert out.returncode == 0
    assert sum(line.startswith("docker rm -f") for line in log) == 4


@pytest.mark.parametrize("args", [(), ("restart",), ("reset", "shopping", "gitlb")])
def test_a_wrong_command_or_name_does_nothing(sites, args):
    out, log = sites(*args)
    assert out.returncode == 2 and not log


def test_status_reports_a_site_that_does_not_answer(sites):
    out, log = sites("status", "shopping", "reddit", DOWN="9999")
    assert out.returncode == 1
    assert "shopping: ready" in out.stdout and "reddit: no answer" in out.stdout
    assert not any(line.startswith("docker") for line in log)


def test_a_shop_that_redirects_elsewhere_is_not_ready(sites):
    out, _ = sites("start", "shopping", SITES_TIMEOUT="0", LANDS_AT="http://localhost:65365/")
    assert out.returncode == 1 and "did not answer" in out.stderr


def test_host_and_bind_can_be_changed(sites):
    _, log = sites("start", "reddit", "gitlab", SITES_HOST="lab.test", SITES_BIND="0.0.0.0")
    assert "-p 0.0.0.0:9999:80" in runs(log)[0] and "=http://lab.test:9999 " in runs(log)[0]
    assert "-p 0.0.0.0:8023:8023" in runs(log)[1]
