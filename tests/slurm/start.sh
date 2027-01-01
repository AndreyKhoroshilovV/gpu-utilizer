#!/bin/bash
# Single-use test cluster. The daemon user and the submitting user are distinct.
set -euo pipefail

wait_for() {
    local deadline=$((SECONDS+20))
    while (( SECONDS < deadline )); do
        if "$@" >/dev/null 2>&1; then return; fi
        sleep 0.25
    done
    echo "Timed out waiting for $*" >&2
    tail -n 25 /tmp/*.log >&2
    exit 1
}

install -d -o munge -g munge /run/munge
install -d -o mysql -g mysql /run/mysqld
install -d -o slurm -g slurm /var/lib/slurm/slurmctld /var/lib/slurm/slurmd
mungekey --force
chown munge:munge /etc/munge/munge.key
runuser -u munge -- munged
redis-server --bind 127.0.0.1 --save "" --daemonize yes
wait_for redis-cli ping
mariadbd --user=mysql --skip-networking >/tmp/mysql.log 2>&1 &
wait_for mariadb-admin ping
mariadb <<'SQL'
CREATE DATABASE slurm_acct_db;
CREATE USER 'slurm'@'localhost' IDENTIFIED VIA unix_socket;
GRANT ALL ON slurm_acct_db.* TO 'slurm'@'localhost';
SQL

node=$(hostname)
cat >/etc/slurm/slurm.conf <<EOF
ClusterName=trial
SlurmctldHost=$node
SlurmUser=slurm
AuthType=auth/munge
StateSaveLocation=/var/lib/slurm/slurmctld
SlurmdSpoolDir=/var/lib/slurm/slurmd
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
Prolog=/opt/cluster/prolog.sh
JobAcctGatherType=jobacct_gather/none
AccountingStorageType=accounting_storage/slurmdbd
AccountingStorageHost=$node
AccountingStoreFlags=job_comment
MinJobAge=5
SelectType=select/cons_tres
SelectTypeParameters=CR_CPU
GresTypes=gpu
$(slurmd -C | head -1 | sed 's/RealMemory=.*/RealMemory=1024/') Gres=gpu:1 State=UNKNOWN
PartitionName=debug Nodes=ALL Default=YES State=UP MaxTime=10
EOF
# No privileged container or cgroup mount. The single GRES file is synthetic.
echo CgroupPlugin=disabled >/etc/slurm/cgroup.conf
echo 'Name=gpu Count=1 File=/dev/null' >/etc/slurm/gres.conf
cat >/etc/slurm/slurmdbd.conf <<EOF
AuthType=auth/munge
DbdHost=$node
SlurmUser=slurm
StorageType=accounting_storage/mysql
StorageHost=localhost
StorageUser=slurm
StorageLoc=slurm_acct_db
EOF
chown slurm /etc/slurm/slurmdbd.conf
chmod 600 /etc/slurm/slurmdbd.conf
slurmdbd -D >/tmp/slurmdbd.log 2>&1 &
wait_for timeout 3 sacctmgr -n list cluster
sacctmgr -i add cluster trial
sacctmgr -i add account jobs cluster=trial
sacctmgr -i add user tester account=jobs cluster=trial
slurmctld -D >/tmp/slurmctld.log 2>&1 &
wait_for timeout 3 scontrol show config
slurmd -D >/tmp/slurmd.log 2>&1 &
node_idle() { sinfo -Nh | grep -qw idle; }
wait_for node_idle
sinfo --version

# Slurm clears the submitting environment. Instrument the actual entry points
# on both sides of sbatch and merge the independent process data at the end.
export COVERAGE_RCFILE=/opt/cluster/coverage.ini
mkdir /opt/cluster/bin
for entry in /opt/venv/bin/gpu-util /opt/cluster/cpu_agent.py; do
    launcher=/opt/cluster/bin/$(basename "$entry")
    printf '#!/bin/sh\nexec /opt/venv/bin/coverage run --rcfile=%s %s "$@"\n' \
        "$COVERAGE_RCFILE" "$entry" >"$launcher"
    chmod +x "$launcher"
done
runuser -u tester -- env GPU_UTILIZER_SLURM_TEST=1 PATH="/opt/cluster/bin:$PATH" \
    coverage run /opt/venv/bin/pytest -c /build/pyproject.toml -p no:cacheprovider \
    -q -rs /opt/cluster/test_slurm_cluster.py "$@"
runuser -u tester -- coverage combine -q
runuser -u tester -- coverage json -o - | \
    runuser -u tester -- python /build/scripts/check_coverage.py --slurm-integration
