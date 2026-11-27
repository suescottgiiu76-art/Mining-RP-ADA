from pathlib import Path
import sys,os,json,time
ROOT=Path(__file__).resolve().parents[2]
CODE=Path(__file__).resolve().parent
BASE=ROOT/'04_实验/初始化控制与负迁移诊断'
B1=ROOT/'04_实验/路线A_域适应算法改进'
ORIGIN=ROOT/'04_实验/Mining_ADA_HLJ_CUG_跨省验证'
RUN=ROOT/'04_实验/Mining_RP_ADA_正式实验'
MULTI=ROOT/'04_实验/初始化多种子与漂移机制'
OLD=ROOT/'04_实验/正式实验第一阶段'
D0=ROOT/'04_实验/D0方法验证'
MIC=ROOT/'04_实验/负迁移机制与MIC实验'
PHASE1=ROOT/'03_代码/phase1'
sys.path.insert(1,str(PHASE1))
from runtime_guard import avoid_blocked_windows_wmi
avoid_blocked_windows_wmi()
from freeze import js,sha,read_csv,write_csv
def load(p):
 return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def manifest(domain,split):
 root=ORIGIN if domain=='CUG' else OLD
 return root/f'清单/{domain}_{split}.csv'
def source_rows(src,split):return read_csv(manifest(src,split))
def target_domain(source):return {'CUG':'MineCan','MineCan':'CUG'}[source]
def target_rows(src):
 ds=target_domain(src)
 rr=read_csv(manifest(ds,'target_train_images_ONLY'))
 assert all(set(r)<=set(['dataset','sample_id','official_split','image_path','width','height','image_sha256','pixel_sha256']) for r in rr)
 return rr
def policy():return load(RUN/'协议.json')
def init_path(source,kind,seed=20261111):
 if source=='CUG':
  assert kind=='S0' and seed==20261111
  return ORIGIN/f'运行/S0_CUG_s{seed}/末轮学生.pt'
 return OLD/f'运行/S0_{source}_s{seed}/最优.pt'

# 本阶段局部I/O防护；原phase1文件及历史实验源码保持不变。
def _replace_retry(tmp,dest):
 import threading
 tries=0;start=time.monotonic()
 while True:
  try:
   os.replace(tmp,dest)
   if tries:
    # 只记录真正发生的文件替换重试，不将其计为训练更新或GPU计算。
    with (RUN/'文件替换重试.jsonl').open('a',encoding='utf-8') as log:
     log.write(json.dumps({'time':time.time(),'pid':os.getpid(),'destination':str(dest),'retries':tries,'wait_seconds':time.monotonic()-start,'outcome':'success'},ensure_ascii=False)+'\n')
   return
  except PermissionError:
   tries+=1
   if time.monotonic()-start>=8.:
    raise
   time.sleep(min(.02*tries,.2))

def js(p,d):
 import threading
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 assert RUN.resolve() in p.resolve().parents,'只允许本阶段派生输出使用新写入器'
 tmp=p.with_name(p.name+f'.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp')
 with tmp.open('w',encoding='utf-8',newline='') as f:
  json.dump(d,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
 _replace_retry(tmp,p)

def safe_checkpoint(path,data):
 import torch,threading
 path=Path(path);assert RUN.resolve() in path.resolve().parents
 tmp=path.with_name(path.name+f'.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp')
 torch.save(data,tmp);_replace_retry(tmp,path)

def reference_path(source,seed):
 return MIC/f'源参照/{source}/target_margin.npz' if seed==20261111 else MULTI/f'源参照/{source}_s{seed}/target_margin.npz'
