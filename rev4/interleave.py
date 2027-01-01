from pathlib import Path
import time,sys,subprocess
t=time.monotonic()
while not Path('results/pretrain/pretrain_B_seed53000.json').exists():
 if time.monotonic()-t>900:raise TimeoutError()
 time.sleep(3)
time.sleep(6)
subprocess.run([sys.executable,'-B','-u','links.py','classical0'],check=True)
Path('work/reserve_link').rename('work/link_done')

