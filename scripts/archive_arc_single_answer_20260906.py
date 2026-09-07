import subprocess,time,pathlib
host='ubuntu@192.222.56.189'
ssh=['ssh','-i','/home/jcole75/.ssh/tpu_key',host]
root='/lambda/nfs/east-3/arc2026-drm/runs/opencode_singledev_20260906'
while True:
 s=subprocess.check_output(ssh+['systemctl show arc-opencode-singledev-20260906.service -p ActiveState --value'],text=True).strip()
 if s not in ('active','activating','deactivating'):break
 time.sleep(30)
subprocess.run(['mountpoint','-q','/media/jcole75/8T'],check=True)
dest=pathlib.Path('/media/jcole75/8T/arc2026-runs/arc-single-answer-20260906');dest.mkdir(exist_ok=True)
subprocess.run(['rsync','-a','--bwlimit=10240','-e','ssh -i /home/jcole75/.ssh/tpu_key',host+':'+root+'/',str(dest)+'/'],check=True)
