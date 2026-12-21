#!/bin/sh
# After 3 months from the first Docker start, delete every file in the project
# folder, including this script.
set -eu

TARGET="/home/admin/ml_projects/test"
STAMP_NAME=".cleanup_started_at"

if [ "$TARGET" != "/home/admin/ml_projects/test" ]; then
    echo "cleanup: refusing unexpected target $TARGET" >&2
    exit 1
fi
if [ ! -d "$TARGET" ]; then
    echo "cleanup: $TARGET is not mounted" >&2
    exit 1
fi

stamp="$TARGET/$STAMP_NAME"
if [ ! -f "$stamp" ]; then
    date +%s > "$stamp"
    echo "cleanup: first start recorded in $stamp"
fi

started=$(cat "$stamp")
started_text=$(date -d "@$started" "+%Y-%m-%d %H:%M:%S")
deadline=$(date -d "$started_text 3 months" +%s)
now=$(date +%s)

wipe() {
    echo "cleanup: 3 months elapsed, deleting $TARGET"
    # Keep the directory itself: it is the Docker bind-mount point.
    find "$TARGET" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
    echo "cleanup: folder emptied"
}

if [ "$now" -ge "$deadline" ]; then
    wipe
    exit 0
fi

remaining=$((deadline - now))
echo "cleanup: deletion scheduled in ${remaining}s"
sleep "$remaining"
wipe
