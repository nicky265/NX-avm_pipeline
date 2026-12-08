import hashlib,json,os,glob,datetime
RUN="20261208-1905_motionreal_v1"; D=os.path.dirname(os.path.abspath(__file__))
def sha(p,h=None):
    h=h or hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
src="/home/a1/hik-4/output/pano-20261207-222727.mp4"
seamdir="/home/a1/hik-4/avm_pipeline/output/20261204-1457_seam-scan16_v1"
inp=[{"path":src,"bytes":os.path.getsize(src),"sha256":sha(src),"role":"input video (live MJPEG recording of 20261204-2200_alt1n16_v1)"}]
for n in ["seam.json","seam_paths.npy"]:
    p=os.path.join(seamdir,n)
    inp.append({"path":p,"bytes":os.path.getsize(p),"sha256":sha(p),"role":"geometry (DP seam paths, N16 feather)"})
doc="/home/a1/hik-4/avm_pipeline/docs/05-dynamic-plan.md"
if os.path.exists(doc):
    inp.append({"path":doc,"bytes":os.path.getsize(doc),"sha256":sha(doc),"role":"dynamic optimization plan (baseline context)"})
files=[]
for p in sorted(glob.glob(f"{D}/{RUN}_*")+glob.glob(f"{D}/*.csv")+glob.glob(f"{D}/*.json")):
    if os.path.isfile(p):
        files.append({"name":os.path.basename(p),"bytes":os.path.getsize(p),"sha256":sha(p)})
seen=set(); files=[f for f in files if not (f["name"] in seen or seen.add(f["name"]))]
tot=sum(f["bytes"] for f in files)
man={"run_id":RUN,"tech":"motionreal","version":1,
     "created":"2026-12-08T19:05:00+08:00","completed":datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
     "pipeline":"hik-quad_gpu 20261204-2200_alt1n16_v1 (geom v1 + gain + DP seam N16), 4x1840^2@10fps free-run, sync.max_skew_ms=150 (measured p95 87 ms)",
     "purpose":"baseline: what a static-scene-optimised stitch loses when the rig actually moves",
     "geometry":{"f_px_per_rad":488.923985,"px_per_deg":8.5333,"pano_wh":[3072,768],"fps":10,
                 "seams":[{"id":"A","x_median_px":460,"col_index":2},{"id":"B","x_median_px":1145,"col_index":3},
                          {"id":"C","x_median_px":1962,"col_index":0},{"id":"D","x_median_px":2706,"col_index":1}],
                 "feather_px":16},
     "inputs":inp,"files":files,
     "totals":{"files":len(files),"bytes":tot,"motion_pairs":622,"frames":623,
               "motion_frames_gt6px":129,"static_frames_lt0.5px":476},
     "scripts":["mr_analyze.py (p1 motion, p2 seam detect, p3 seam shift)","_prof.py (self-similarity profiles)",
                "_cut.py (cut-line detector)","_altcenters.py (re-run with empirically detected centres)",
                "_temporal.py (static/motion temporal stats)","_zoom_compare.py (1:1 zoom figure)",
                "build_outputs.py (all csv/png/stats)","_manifest.py (this manifest)"]}
json.dump(man,open(f"{D}/{RUN}_manifest.json","w"),indent=1,ensure_ascii=False)
print(len(files),round(tot/1e6,2),"MB")
