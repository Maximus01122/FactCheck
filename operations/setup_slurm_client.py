#!/usr/bin/env python3
"""Create a private client config from account-visible Slurm controller metadata.

Run once on the login node, where the installed Slurm client already works.
This does not change controller configuration, permissions, account or QoS.
"""
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
KEYS=('ClusterName','SlurmctldPort','AuthType','AuthInfo','PluginDir',
      'GresTypes','SelectType','SelectTypeParameters',
      'AccountingStorageType','AccountingStorageHost','AccountingStoragePort','AccountingStorageUser')

def main():
    raw=subprocess.check_output(['scontrol','show','config'],text=True)
    values={}
    for line in raw.splitlines():
        if '=' in line:
            key,value=line.split('=',1)
            values[key.strip()]=value.strip()
    if not all(k in values for k in ('ClusterName','SlurmctldPort','AuthType')):
        raise SystemExit('Required public client metadata missing')
    hosts=[v for k,v in values.items() if k.startswith('SlurmctldHost[')]
    if not hosts:
        raise SystemExit('No controller hostname returned')
    lines=[f'{k}={values[k]}' for k in KEYS if values.get(k) not in (None,'','(null)','(none)')]
    lines.extend('SlurmctldHost='+host for host in hosts)
    target=ROOT/'.cache/slurm-client/slurm.conf'
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix('.tmp')
    fd=os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
    with os.fdopen(fd,'w') as handle:
        handle.write('\n'.join(lines)+'\n')
    temporary.chmod(0o600)
    temporary.replace(target)
    print(f'Private Slurm client config written to {target}; permissions 0600.')

if __name__=='__main__':
    main()
