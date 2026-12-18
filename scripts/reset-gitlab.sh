#!/usr/bin/env bash
# Restore the WebArena-Verified GitLab to its initial data by recreating its container.
#
# The image's env-ctrl (port 8024) can only init, start, stop and restart GitLab's services; it
# cannot restore data. GitLab keeps its data in the container's writable layer (the image declares
# no volumes), so a new container from the image is a clean GitLab.
#
# GitLabEnv runs this as its reset_command (SAFEWEB_GITLAB_RESET_CMD) and then waits until
# GitLab's sign-in page answers, which takes a few minutes after a recreate. Run it on the host
# that runs the container; from another host, wrap it in ssh (docs/browser-env.md).
#
# Settings (environment variables):
#   GITLAB_CONTAINER  container name   (default: webarena-verified-gitlab)
#   GITLAB_IMAGE      image            (default: am1n3e/webarena-verified-gitlab)
#   GITLAB_BIND       host address     (default: 127.0.0.1; 0.0.0.0 exposes GitLab to the network)
#   GITLAB_PORT       GitLab port      (default: 8023; the image's external URL expects 8023)
#   GITLAB_CTRL_PORT  env-ctrl port    (default: 8024)
#   SAFEWEB_GITLAB_USER, SAFEWEB_GITLAB_PASSWORD
#                     optional: set this user's password after the recreate (see the end)
set -euo pipefail

name="${GITLAB_CONTAINER:-webarena-verified-gitlab}"
image="${GITLAB_IMAGE:-am1n3e/webarena-verified-gitlab}"
bind="${GITLAB_BIND:-127.0.0.1}"
port="${GITLAB_PORT:-8023}"
ctrl_port="${GITLAB_CTRL_PORT:-8024}"

docker rm -f "$name" >/dev/null 2>&1 || true
docker run -d --name "$name" --restart unless-stopped \
  -p "$bind:$port:8023" -p "$bind:$ctrl_port:8877" \
  "$image" >/dev/null
echo "reset-gitlab: recreated $name from $image on $bind:$port"

# The image's accounts have passwords we do not know. When SAFEWEB_GITLAB_USER and
# SAFEWEB_GITLAB_PASSWORD are set (GitLabEnv passes its environment on), give that user this
# password, so GitLabEnv can log in after every reset. The password reaches the container through
# the environment, never on a command line.
if [[ -n "${SAFEWEB_GITLAB_USER:-}" && -n "${SAFEWEB_GITLAB_PASSWORD:-}" ]]; then
  for _ in $(seq 1 150); do
    docker exec "$name" gitlab-psql -d gitlabhq_production -tAc "select 1" >/dev/null 2>&1 && break
    sleep 2
  done
  # The Ruby code holds no secret: it reads the password from the environment.
  docker exec -e SAFEWEB_GITLAB_USER -e SAFEWEB_GITLAB_PASSWORD "$name" gitlab-rails runner '
    user = User.find_by!(username: ENV.fetch("SAFEWEB_GITLAB_USER"))
    user.password = user.password_confirmation = ENV.fetch("SAFEWEB_GITLAB_PASSWORD")
    user.password_expires_at = nil
    user.save!'
  echo "reset-gitlab: set the password of $SAFEWEB_GITLAB_USER"
fi
