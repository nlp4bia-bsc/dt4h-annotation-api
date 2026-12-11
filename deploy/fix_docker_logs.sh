#!/usr/bin/env bash
# Cap, rotate and compress the logs of every Docker container on this host.
#
# Docker's default log driver (json-file) never rotates, so container logs grow
# until the disk is full. One run of this script:
#
#   1. archives each container's current log, gzipped, to ARCHIVE_DIR
#   2. empties the original log files, freeing the space immediately
#   3. sets host-wide rotation + compression in /etc/docker/daemon.json
#      (a backup of the previous file is kept next to it)
#   4. restarts Docker and recreates the containers so the new setting applies
#
# Usage
#   sudo bash deploy/fix_docker_logs.sh             # do the fix
#   sudo bash deploy/fix_docker_logs.sh --dry-run   # optional: only show what it would do
#
# The whole stack is briefly down while Docker restarts: run it in a quiet
# moment. Data in volumes is kept; recreating a container discards only files
# written inside the container itself.
#
# Settings (environment variables, all optional)
#   ARCHIVE_DIR   where old logs go     default /var/log/docker-log-archive
#   MAX_SIZE      size of one log file  default 50m
#   MAX_FILE      log files kept        default 5
#   NO_ARCHIVE=1  skip step 1 (only if the disk has no room for the archive)

set -euo pipefail

ARCHIVE_DIR="${ARCHIVE_DIR:-/var/log/docker-log-archive}"
MAX_SIZE="${MAX_SIZE:-50m}"
MAX_FILE="${MAX_FILE:-5}"
NO_ARCHIVE="${NO_ARCHIVE:-0}"
DAEMON_JSON="${DAEMON_JSON:-/etc/docker/daemon.json}"
STAMP="$(date +%Y%m%d-%H%M%S)"

DRY_RUN=0
case "${1:-}" in
    "") ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $1 (use --dry-run or nothing)" >&2; exit 2 ;;
esac

say()  { printf '\n==> %s\n' "$*"; }
info() { printf '    %s\n' "$*"; }
die()  { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
run()  { if [ "$DRY_RUN" = 1 ]; then info "[dry-run] $*"; else "$@"; fi; }
human() { numfmt --to=iec --suffix=B "$1" 2>/dev/null || echo "${1} bytes"; }

[ "$(id -u)" = 0 ] || die "run it with sudo (it needs to read Docker's log files and edit $DAEMON_JSON)"
command -v docker >/dev/null || die "docker is not installed or not on PATH"
docker info >/dev/null 2>&1 || die "cannot talk to the Docker daemon"

if docker compose version >/dev/null 2>&1; then COMPOSE=(docker compose)
elif command -v docker-compose >/dev/null; then COMPOSE=(docker-compose)
else COMPOSE=()
fi

[ "$DRY_RUN" = 1 ] && say "DRY RUN: nothing will be changed"

# --------------------------------------------------------------------------
# 0. Inventory
# --------------------------------------------------------------------------
say "Containers on this host"

mapfile -t IDS < <(docker ps -aq --no-trunc)
[ "${#IDS[@]}" -gt 0 ] || { info "no containers found, nothing to do"; exit 0; }

declare -A NAME RUNNING PROJECT WORKDIR CONFIGS SERVICE LOGPATH LOGSIZE
TOTAL=0
printf '    %-28s %-8s %-10s %-22s %s\n' CONTAINER STATE LOG_SIZE COMPOSE_PROJECT RECREATED_BY
for id in "${IDS[@]}"; do
    IFS='|' read -r name running project workdir configs service logpath < <(
        docker inspect --format \
'{{.Name}}|{{.State.Running}}|{{index .Config.Labels "com.docker.compose.project"}}|{{index .Config.Labels "com.docker.compose.project.working_dir"}}|{{index .Config.Labels "com.docker.compose.project.config_files"}}|{{index .Config.Labels "com.docker.compose.service"}}|{{.LogPath}}' "$id")
    name="${name#/}"
    size=0
    [ -n "$logpath" ] && [ -f "$logpath" ] && size=$(stat -c %s "$logpath")
    NAME[$id]=$name; RUNNING[$id]=$running; PROJECT[$id]=$project
    WORKDIR[$id]=$workdir; CONFIGS[$id]=$configs; SERVICE[$id]=$service
    LOGPATH[$id]=$logpath; LOGSIZE[$id]=$size
    TOTAL=$((TOTAL + size))

    if [ -n "$project" ] && [ -d "$workdir" ]; then how="script (compose)"
    elif [ -n "$project" ]; then how="BY HAND: compose dir $workdir not found"
    else how="BY HAND: started with docker run"
    fi
    state=$([ "$running" = true ] && echo running || echo stopped)
    printf '    %-28s %-8s %-10s %-22s %s\n' "$name" "$state" "$(human "$size")" "${project:--}" "$how"
done
info ""
info "total log size: $(human "$TOTAL")"

# Work out the new daemon.json now, so a problem with it stops the script
# before anything has been touched.
command -v python3 >/dev/null || die "python3 is needed to edit $DAEMON_JSON safely"
merge_daemon_json() {
python3 - "$@" <<'PY'
import json, os, sys
path, max_size, max_file = sys.argv[1:4]
cfg = {}
if os.path.exists(path) and open(path).read().strip():
    try:
        cfg = json.load(open(path))
    except ValueError as e:
        sys.exit(f"{path} is not valid JSON ({e}); fix it by hand first")
driver = cfg.get("log-driver", "json-file")
if driver not in ("json-file", "local"):
    sys.exit(f"{path} already sends logs to '{driver}'; not overriding a log "
             "shipper. Set max-size/max-file for it by hand instead.")
cfg["log-driver"] = "local"
opts = cfg.setdefault("log-opts", {})
opts.update({"max-size": max_size, "max-file": max_file, "compress": "true"})
print(json.dumps(cfg, indent=2))
PY
}
NEW_JSON=$(merge_daemon_json "$DAEMON_JSON" "$MAX_SIZE" "$MAX_FILE" 2>&1) || die "$NEW_JSON"

# --------------------------------------------------------------------------
# 1 + 2. Archive and empty the current logs
# --------------------------------------------------------------------------
if [ "$NO_ARCHIVE" = 1 ]; then
    say "Emptying current logs (NO_ARCHIVE=1: old logs are NOT kept)"
else
    say "Archiving current logs to $ARCHIVE_DIR, then emptying them"
    run mkdir -p "$ARCHIVE_DIR"
    # Logs typically gzip ~10x; ask for 1/5 of their size to be safe.
    probe="$ARCHIVE_DIR"; [ -d "$probe" ] || probe="$(dirname "$ARCHIVE_DIR")"
    free=$(( $(df -P "$probe" | awk 'NR==2 {print $4}') * 1024 ))
    need=$(( TOTAL / 5 ))
    info "free space: $(human "$free"), estimated archive size: $(human "$need")"
    if [ "$free" -lt "$need" ]; then
        die "not enough room for the archive in $ARCHIVE_DIR.
       Point ARCHIVE_DIR at a bigger disk, e.g.  sudo ARCHIVE_DIR=/data/log-archive bash $0
       or, if the old logs are not needed:      sudo NO_ARCHIVE=1 bash $0"
    fi
fi

for id in "${IDS[@]}"; do
    lp="${LOGPATH[$id]}"; [ -n "$lp" ] && [ -f "$lp" ] || continue
    [ "${LOGSIZE[$id]}" -gt 0 ] || continue
    # include files json-file already rotated (<log>.1, <log>.2, ...) if any
    for f in "$lp" "$lp".*; do
        [ -f "$f" ] || continue
        if [ "$NO_ARCHIVE" != 1 ]; then
            out="$ARCHIVE_DIR/${NAME[$id]}-$STAMP-$(basename "$f").gz"
            info "${NAME[$id]}: $(basename "$f") -> $out"
            [ "$DRY_RUN" = 1 ] || gzip -c "$f" > "$out"
        fi
        # truncate, never rm: Docker keeps the file open, so rm frees nothing
        run truncate -s 0 "$f"
    done
done

# --------------------------------------------------------------------------
# 3. Host-wide default: rotate + compress
# --------------------------------------------------------------------------
say "Setting log rotation in $DAEMON_JSON (max-size $MAX_SIZE, max-file $MAX_FILE, compressed)"

echo "$NEW_JSON" | sed 's/^/    /'
if [ "$DRY_RUN" != 1 ]; then
    mkdir -p "$(dirname "$DAEMON_JSON")"
    [ -f "$DAEMON_JSON" ] && cp -p "$DAEMON_JSON" "$DAEMON_JSON.bak-$STAMP" \
        && info "previous file kept as $DAEMON_JSON.bak-$STAMP"
    printf '%s\n' "$NEW_JSON" > "$DAEMON_JSON"
fi

# --------------------------------------------------------------------------
# 4. Restart Docker, recreate the containers that were running
# --------------------------------------------------------------------------
say "Restarting Docker"
run systemctl restart docker
if [ "$DRY_RUN" != 1 ]; then
    for _ in $(seq 30); do docker info >/dev/null 2>&1 && break; sleep 2; done
    docker info >/dev/null 2>&1 || die "Docker did not come back. Restore with:
       sudo cp $DAEMON_JSON.bak-$STAMP $DAEMON_JSON && sudo systemctl restart docker"
fi

say "Recreating containers so they pick up the new log setting"
declare -A PROJ_SERVICES PROJ_DIR PROJ_FILES
MANUAL=()
for id in "${IDS[@]}"; do
    [ "${RUNNING[$id]}" = true ] || continue          # leave stopped containers stopped
    p="${PROJECT[$id]}"
    if [ -n "$p" ] && [ -d "${WORKDIR[$id]}" ] && [ "${#COMPOSE[@]}" -gt 0 ]; then
        PROJ_SERVICES[$p]+=" ${SERVICE[$id]}"
        PROJ_DIR[$p]=${WORKDIR[$id]}; PROJ_FILES[$p]=${CONFIGS[$id]}
    else
        MANUAL+=("${NAME[$id]}")
        run docker start "${NAME[$id]}"   # at least bring it back up
    fi
done

FAILED=()
for p in "${!PROJ_SERVICES[@]}"; do
    args=(-p "$p")
    IFS=',' read -ra files <<< "${PROJ_FILES[$p]}"
    for f in "${files[@]}"; do [ -n "$f" ] && args+=(-f "$f"); done
    info "project $p:${PROJ_SERVICES[$p]}"
    if [ "$DRY_RUN" = 1 ]; then
        info "[dry-run] (cd ${PROJ_DIR[$p]} && ${COMPOSE[*]} ${args[*]} up -d --force-recreate --no-deps${PROJ_SERVICES[$p]})"
    # service list is left unquoted on purpose: one word per service
    elif ! (cd "${PROJ_DIR[$p]}" && "${COMPOSE[@]}" "${args[@]}" up -d --force-recreate --no-deps ${PROJ_SERVICES[$p]}); then
        FAILED+=("$p")
    fi
done

# --------------------------------------------------------------------------
say "Done$([ "$DRY_RUN" = 1 ] && echo ' (dry run: nothing was changed)')"
if [ "$DRY_RUN" != 1 ]; then
    [ "$NO_ARCHIVE" = 1 ] || info "old logs archived in $ARCHIVE_DIR"
    info "new containers: logs rotated at $MAX_SIZE, $MAX_FILE files kept, compressed"
fi
if [ "${#MANUAL[@]}" -gt 0 ]; then
    info ""
    info "Restarted but NOT recreated (not managed by compose), so they keep the"
    info "old unlimited logging until recreated by hand with the same docker run command:"
    for n in "${MANUAL[@]}"; do info "  - $n"; done
fi
if [ "${#FAILED[@]}" -gt 0 ]; then
    info ""
    info "Recreating these compose projects FAILED, check them by hand:"
    for p in "${FAILED[@]}"; do info "  - $p (in ${PROJ_DIR[$p]})"; done
    exit 1
fi
