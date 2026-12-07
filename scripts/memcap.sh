#!/usr/bin/env bash
# Run a command under a real-memory cgroup cap (MEM_CAP_MB, default 1500).
# Inside Docker, where systemd-run --user is unavailable, the cap comes from docker run --memory.
if systemd-run --user --scope -q true 2>/dev/null; then
  exec systemd-run --user --scope -q -p MemoryMax="${MEM_CAP_MB:-1500}M" -p MemorySwapMax=0 "$@"
fi
exec "$@"
