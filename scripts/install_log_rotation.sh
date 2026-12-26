#!/bin/bash
set -eu
# Explicit operator-run installation; never part of motion admission.
pkg_dir="$(cd "$(dirname "$0")/.." && pwd)"
command -v logrotate >/dev/null || { echo 'Install logrotate first: sudo apt-get install logrotate'; exit 1; }
config=$(mktemp)
trap 'rm -f "$config"' EXIT
cat > "$config" <<EOF
"$pkg_dir/logs/*.log" {
    size 10M
    rotate 4
    missingok
    notifempty
    copytruncate
    compress
    delaycompress
    su $(id -un) $(id -gn)
}
EOF
sudo install -m 644 "$config" /etc/logrotate.d/limo_home_guard
cat > "$config" <<'EOF'
#!/bin/sh
/usr/sbin/logrotate /etc/logrotate.d/limo_home_guard
EOF
sudo install -m 755 "$config" /etc/cron.hourly/limo_home_guard_logs
echo 'Installed hourly rotation: 10MiB threshold, four backups per file. copytruncate may lose a small concurrent-write window.'
