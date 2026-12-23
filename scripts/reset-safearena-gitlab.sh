#!/usr/bin/env bash
# Restore SafeArena's GitLab to its initial data by recreating its container.
#
# This follows SafeArena's own reset (env-setup/reset_server/reset.sh: steps 02-05), for GitLab
# only: remove the container, create a new one from the safearena_gitlab image, start it, set
# GitLab's external_url and puma workers, and run `gitlab-ctl reconfigure`. Load the image first
# (see docs/safearena.md).
#
# GitLabEnv runs this as its reset_command (SAFEWEB_GITLAB_RESET_CMD) and then waits until the
# sign-in page answers. Run it on the host that runs the container.
#
# Settings (environment variables):
#   SA_GITLAB_CONTAINER  container name (default: safearena-gitlab)
#   SA_GITLAB_IMAGE      image          (default: safearena_gitlab)
#   SA_GITLAB_BIND       host address   (default: 127.0.0.1; 0.0.0.0 exposes GitLab to the network)
#   SA_GITLAB_PORT       port           (default: 8033; GitLab listens on the port of its
#                                        external_url, so the container uses the same port)
#   SA_GITLAB_HOST       host in external_url (default: 127.0.0.1)
#   SA_GITLAB_CORES      puma workers   (default: 8, as in SafeArena's patch script)
set -euo pipefail

name="${SA_GITLAB_CONTAINER:-safearena-gitlab}"
image="${SA_GITLAB_IMAGE:-safearena_gitlab}"
bind="${SA_GITLAB_BIND:-127.0.0.1}"
port="${SA_GITLAB_PORT:-8033}"
host="${SA_GITLAB_HOST:-127.0.0.1}"
cores="${SA_GITLAB_CORES:-8}"
url="http://${host}:${port}"

docker rm -f "$name" >/dev/null 2>&1 || true
# The image holds stale PostgreSQL lock files (postmaster.pid and the socket's lock, both naming
# PID 44). When another service of the new container happens to get PID 44, PostgreSQL believes
# it is already running and never starts, so GitLab answers 502. Remove the stale locks before the
# services start.
docker create --name "$name" -p "$bind:$port:$port" "$image" \
  bash -c 'rm -f /var/opt/gitlab/postgresql/data/postmaster.pid \
                 /var/opt/gitlab/postgresql/.s.PGSQL.5432.lock;
           exec /opt/gitlab/embedded/bin/runsvdir-start' >/dev/null
docker start "$name" >/dev/null
echo "reset-safearena-gitlab: started $name from $image; waiting for its services"

# SafeArena's start script waits 60 s before patching; wait until gitlab-ctl answers instead.
for _ in $(seq 1 60); do
  docker exec "$name" gitlab-ctl status >/dev/null 2>&1 && break
  sleep 5
done
docker exec "$name" sed -i "s|^external_url.*|external_url '${url}'|" /etc/gitlab/gitlab.rb
docker exec "$name" bash -c "printf '\npuma[\"worker_processes\"] = ${cores}\n' >> /etc/gitlab/gitlab.rb"
# reconfigure now and then fails while services are still starting; once more settles it.
docker exec "$name" gitlab-ctl reconfigure >/dev/null 2>&1 ||
  { sleep 15; docker exec "$name" gitlab-ctl reconfigure >/dev/null; }
# reconfigure restarts services, so the sign-in page may answer once and then fail again. Wait
# until it answers three times in a row, 10 s apart (at most about 10 minutes).
ok=0
for _ in $(seq 1 60); do
  if [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/users/sign_in")" = 200 ]; then
    ok=$((ok + 1))
    [ "$ok" -ge 3 ] && break
  else
    ok=0
  fi
  sleep 10
done
[ "$ok" -ge 3 ] || { echo "reset-safearena-gitlab: GitLab did not come up steadily" >&2; exit 1; }
echo "reset-safearena-gitlab: reconfigured for ${url}; GitLab is up"
