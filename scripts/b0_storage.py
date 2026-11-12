"""Local runtime validation and bounded, separately executed result archiving."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import uuid


def save(path, value):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def require_local_directory(path, *, mountinfo=None):
    """Inspect Linux mount metadata, without probing a potentially dead NFS."""
    mounts=mountinfo if mountinfo is not None else Path('/proc/self/mountinfo').read_text()
    def check(candidate):
        matches=[]
        for line in mounts.splitlines():
            fields, filesystem=line.split(' - ',1)
            mount=Path(re.sub(r'\\([0-7]{3})',lambda m:chr(int(m[1],8)),fields.split()[4]))
            if candidate==mount or mount in candidate.parents:
                matches.append((len(mount.parts),filesystem.split()[0]))
        kind=max(matches)[1] if matches else 'unknown'
        if kind not in {'ext4','ext3','ext2','xfs','btrfs','zfs','overlay'}:
            raise ValueError(f'run-dir must use a local filesystem (found {kind}): {candidate}; '
                             'use local NVMe for --run-dir and --archive-dir for NFS')
    absolute=Path(os.path.abspath(path))
    check(absolute)
    # Also reject a local-looking symlink that points to a remote mount.
    check(absolute.resolve())


def archive_run(source, destination, *, timeout=300.):
    """Run only after releasing GPU services. Never delete local evidence.

    A child alone touches the destination. The local lock is inherited by rsync,
    so even an unkillable NFS D-state process prevents overlapping archive jobs.
    """
    source=Path(source).resolve()
    destination=Path(os.path.abspath(destination))  # Do not stat the remote path here.
    if source==destination or source in destination.parents or destination in source.parents:
        raise ValueError('archive and runtime directories must be separate, non-nested paths')
    require_local_directory(source)
    with (source/'archive.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return {'status':'archive_pending','reason':'previous archive process still holds local lock'}
        origin=source/'.archive_origin.json'
        if not origin.exists():
            save(origin,{'run_id':str(uuid.uuid4()),'runtime_dir':str(source)})
        command=[sys.executable,str(Path(__file__).resolve()),'--copy-worker',
                 str(source),str(destination),str(lock.fileno())]
        with (source/'archive.log').open('a') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                                   pass_fds=(lock.fileno(),),start_new_session=True)
            try:
                code=child.wait(timeout=timeout)
                result={'status':'archived' if code==0 else 'archive_error','returncode':code}
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                try: os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError: pass
                try: child.wait(timeout=1.)
                except subprocess.TimeoutExpired: pass  # Never block on a dead NFS mount.
                result={'status':'archive_pending','reason':'archive deadline or interruption; local data retained'}
        result.update(destination=str(destination),runtime_dir=str(source),pid=child.pid,
                      updated_at=datetime.now(timezone.utc).isoformat())
        save(source/'archive_status.json',result)
        return result


def copy_worker(source, destination, lock_fd):
    source=Path(source);destination=Path(destination)
    expected=json.loads((source/'.archive_origin.json').read_text())
    destination.mkdir(parents=True,exist_ok=True)
    # Recheck canonical paths in the isolated child, including remote symlinks.
    resolved=destination.resolve()
    if source==resolved or source in resolved.parents or resolved in source.parents:
        raise ValueError('archive destination overlaps runtime directory')
    identity=destination/'.archive_origin.json'
    if identity.exists():
        if json.loads(identity.read_text())!=expected:
            raise ValueError('archive belongs to another run')
    elif any(destination.iterdir()):
        raise ValueError('refusing to merge into a nonempty unrelated archive')
    else:
        save(identity,expected)
    (destination/'archive_complete.json').unlink(missing_ok=True)
    command=['rsync','-a','--delay-updates','--partial-dir=.rsync-partial']
    for name in ('suite.lock','archive.lock','archive.log','archive_status.json','archive_complete.json'):
        command+=['--exclude',name]
    command+=['--',str(source)+'/',str(destination)+'/']
    code=subprocess.call(command,pass_fds=(lock_fd,))
    if code==0:
        save(destination/'archive_complete.json',dict(expected,completed_at=datetime.now(timezone.utc).isoformat()))
    return code


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--copy-worker':
        return copy_worker(sys.argv[2],sys.argv[3],int(sys.argv[4]))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True,type=Path)
    parser.add_argument('--archive-dir',required=True,type=Path)
    parser.add_argument('--timeout',type=float,default=300.)
    args=parser.parse_args()
    if not 0<args.timeout<float('inf'): parser.error('timeout must be finite and positive')
    # Same lock as the suite: never archive a run while it is being mutated.
    require_local_directory(args.run_dir)
    with (args.run_dir/'suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=archive_run(args.run_dir,args.archive_dir,timeout=args.timeout)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['status']=='archived' else 1


if __name__=='__main__':raise SystemExit(main())
