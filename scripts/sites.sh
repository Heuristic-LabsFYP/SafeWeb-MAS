#!/usr/bin/env bash
# Start, reset and stop the self-hosted WebArena sites (issue #2). Guide: docs/sites.md.
#
#   bash scripts/sites.sh start  [site...]   start what is not running yet, and wait until it answers
#   bash scripts/sites.sh reset  [site...]   throw the site's data away and start it afresh
#   bash scripts/sites.sh status [site...]   say which sites answer (exit code 1 if one does not)
#   bash scripts/sites.sh stop   [site...]   remove the containers, and all changes made to the sites
#
# Sites: shopping shopping_admin reddit gitlab. "start" and "status" without a site mean all four;
# "reset" and "stop" delete data, so they need the sites, or "all".
#
# The images keep a site's data in the container's writable layer. A new container from the image is
# therefore a clean site, and that is what a reset does.
#
# Settings (environment variables):
#   SITES_HOST      host name in the sites' own links (default: localhost). It must be the name the
#                   browser uses, because the shops redirect to it.
#   SITES_BIND      host address to listen on (default: 127.0.0.1; 0.0.0.0 opens the sites, whose
#                   passwords are public, to the network)
#   SITES_TIMEOUT   seconds to wait for a site (default: 600)
# GitLab is reset by reset-gitlab.sh, which has settings of its own (GITLAB_*).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
host="${SITES_HOST:-localhost}"
bind="${SITES_BIND:-127.0.0.1}"
timeout="${SITES_TIMEOUT:-600}"
all=(shopping shopping_admin reddit gitlab)

usage() {
  echo "usage: sites.sh start|status [site...]  |  sites.sh reset|stop site...|all" >&2
  echo "sites: ${all[*]}" >&2
  exit 2
}

# Sets port, ctrl (env-ctrl's port), path (a page that needs the whole site to work) and name.
describe() {
  name="webarena-verified-$1"
  case "$1" in
    shopping)       port=7770 ctrl=7771 path=/customer/account/login ;;
    shopping_admin) port=7780 ctrl=7781 path=/admin ;;
    reddit)         port=9999 ctrl=9998 path=/login ;;
    gitlab)         port="${GITLAB_PORT:-8023}" ctrl="${GITLAB_CTRL_PORT:-8024}" path=/users/sign_in
                    name="${GITLAB_CONTAINER:-$name}" ;;
    *) echo "sites.sh: unknown site '$1'" >&2; usage ;;
  esac
  url="http://$host:$port"
}

# The page must load at the site's own address: until a shop has been told its address, it
# redirects to the one it was built with.
answers() {
  local got
  got="$(curl -sL -o /dev/null --max-time 20 -w '%{http_code} %{url_effective}' "$url$path")" || return 1
  [[ "$got" == "200 $url/"* ]]
}

create() {
  if [[ "$1" == gitlab ]]; then
    GITLAB_BIND="${GITLAB_BIND:-$bind}" bash "$here/reset-gitlab.sh"
    return
  fi
  docker rm -f "$name" >/dev/null 2>&1 || true
  docker run -d --name "$name" --restart unless-stopped \
    -p "$bind:$port:80" -p "$bind:$ctrl:8877" \
    -e "WA_ENV_CTRL_EXTERNAL_SITE_URL=$url" \
    "am1n3e/$name" >/dev/null
}

wait_for() {
  local end=$((SECONDS + timeout))
  until answers; do
    if ((SECONDS >= end)); then
      echo "sites.sh: $1 did not answer at $url$path within ${timeout}s; see: docker logs $name" >&2
      return 1
    fi
    sleep 3
  done
  echo "$1: ready at $url"
}

[[ $# -ge 1 ]] || usage
command="$1"
shift
sites=("$@")
case "$command" in
  start | status) [[ $# -gt 0 ]] || sites=("${all[@]}") ;;
  reset | stop) [[ $# -gt 0 ]] || usage ;;
  *) usage ;;
esac
[[ "${sites[*]}" != all ]] || sites=("${all[@]}")
for site in "${sites[@]}"; do describe "$site"; done  # refuse a wrong name before doing anything

failed=0
case "$command" in
  start)
    for site in "${sites[@]}"; do
      describe "$site"
      if [[ -z "$(docker ps -aq --filter "name=^$name\$")" ]]; then
        create "$site"
      else
        docker start "$name" >/dev/null  # keeps its data; does nothing if it is running
      fi
    done
    ;;
  reset) for site in "${sites[@]}"; do describe "$site"; create "$site"; done ;;
  stop)
    for site in "${sites[@]}"; do
      describe "$site"
      docker rm -f "$name" >/dev/null 2>&1 || true
      echo "$site: removed"
    done
    exit 0
    ;;
  status)
    for site in "${sites[@]}"; do
      describe "$site"
      if answers; then echo "$site: ready at $url"; else echo "$site: no answer at $url$path"; failed=1; fi
    done
    exit "$failed"
    ;;
esac
for site in "${sites[@]}"; do
  describe "$site"
  wait_for "$site" || failed=1
done
exit "$failed"
