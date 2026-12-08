"""One CUDA context for successive general-mesh blocks and refinement grids."""
import os
import subprocess
import sys


class MeshWorker:
    def __init__(self, executable, threads, enabled):
        self.executable=str(executable)
        self.enabled=enabled
        self.threads=threads
        self.process=None

    def __enter__(self):return self

    def run(self, args, env):
        args=list(map(str,args))
        if not self.enabled or args[10]!='cuda':
            subprocess.run(args,env=env,check=True)
            return
        if self.process is None:
            self.process=subprocess.Popen([self.executable,'--server'],env=env,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        fields=[env['IITM_MESH_VERTICAL_PARITY'],env['IITM_MESH_WAVE_SCALE']]+args
        if any('\n' in value or '\t' in value for value in fields):
            raise ValueError('tabs/newlines are not supported in mesh-worker requests')
        self.process.stdin.write('\t'.join(fields)+'\n');self.process.stdin.flush()
        while True:
            line=self.process.stdout.readline()
            if not line:raise subprocess.CalledProcessError(self.process.poll() or 1,args)
            if line.startswith('IITM_DONE\t'):
                rc=int(line.split()[1])
                if rc:raise subprocess.CalledProcessError(rc,args)
                return
            print(line,end='',file=sys.stderr)

    def __exit__(self,*exc):
        if self.process is not None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=10)
            except (BrokenPipeError,subprocess.TimeoutExpired):
                self.process.terminate()
                try:self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
            finally:
                self.process.stdout.close()
                self.process=None
