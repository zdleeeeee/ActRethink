import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import b0_storage as storage


class Tests(unittest.TestCase):
    def test_local_guard_uses_longest_mount_and_handles_spaces(self):
        mounts='1 0 0:1 / / rw - ext4 /dev/root rw\n2 1 0:2 / /public1 rw - nfs host:/data rw\n3 1 0:3 / /local\\040disk rw - xfs /dev/nvme rw\n'
        storage.require_local_directory('/local disk/experiments',mountinfo=mounts)
        with self.assertRaisesRegex(ValueError,'local filesystem'):
            storage.require_local_directory('/public1/zed/b0',mountinfo=mounts)
        # Component boundaries: /public123 is on ext4, not the NFS mount.
        storage.require_local_directory('/public123',mountinfo=mounts)

    def test_archive_copies_and_refuses_unrelated_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'local';dst=Path(tmp)/'archive';src.mkdir()
            (src/'execution.jsonl').write_text('original')
            result=storage.archive_run(src,dst,timeout=10)
            self.assertEqual(result['status'],'archived')
            self.assertEqual((dst/'execution.jsonl').read_text(),'original')
            self.assertTrue((dst/'archive_complete.json').is_file())
            (src/'execution.jsonl').write_text('updated')
            self.assertEqual(storage.archive_run(src,dst,timeout=10)['status'],'archived')
            self.assertEqual((dst/'execution.jsonl').read_text(),'updated')
            other=Path(tmp)/'unrelated';other.mkdir();(other/'precious').write_text('keep')
            self.assertEqual(storage.archive_run(src,other,timeout=10)['status'],'archive_error')
            self.assertEqual((other/'precious').read_text(),'keep')

    def test_suite_exports_after_run_and_checks_local_before_constructing_suite(self):
        from unittest.mock import patch, Mock
        import run_b0_suite as suite
        with tempfile.TemporaryDirectory() as tmp:
            order=[]
            instance=Mock()
            instance.run.side_effect=lambda:order.append('services_released')
            def archive(*args,**kwargs):
                order.append('archive')
                return {'status':'archived'}
            with patch.object(suite,'Suite',return_value=instance),patch.object(storage,'archive_run',side_effect=archive):
                self.assertEqual(suite.main(['--run-dir',tmp,'--archive-dir',tmp+'-remote']),0)
            self.assertEqual(order,['services_released','archive'])
            with patch.object(suite,'Suite') as constructor,patch.object(storage,'require_local_directory',side_effect=ValueError('local filesystem required')):
                with self.assertRaises(SystemExit): suite.main(['--run-dir',tmp])
                constructor.assert_not_called()

    def test_suite_will_not_mutate_source_of_a_still_running_archive(self):
        import fcntl
        from unittest.mock import patch
        import run_b0_suite as suite
        with tempfile.TemporaryDirectory() as tmp:
            with (Path(tmp)/'archive.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with patch.object(suite,'Suite') as constructor:
                    with self.assertRaises(BlockingIOError): suite.main(['--run-dir',tmp])
                    constructor.assert_not_called()

    def test_archive_timeout_keeps_source_and_returns_promptly(self):
        import time
        from unittest.mock import patch
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'local';src.mkdir();(src/'video.mp4').write_bytes(b'evidence')
            real_popen=subprocess.Popen
            def slow(command,**kwargs):
                return real_popen([sys.executable,'-c','import time; time.sleep(30)'],**kwargs)
            start=time.monotonic()
            with patch.object(storage.subprocess,'Popen',side_effect=slow):
                result=storage.archive_run(src,Path(tmp)/'remote',timeout=.1)
            self.assertLess(time.monotonic()-start,3)
            self.assertEqual(result['status'],'archive_pending')
            self.assertEqual((src/'video.mp4').read_bytes(),b'evidence')

if __name__=='__main__':unittest.main()
