from pathlib import Path
import numpy as np,json,hashlib,sys,csv,argparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
def score(gt,pred,u,tol_um=.36075,pixel_um=.12025):
 gt=np.asarray(gt,float).reshape(-1,2);pred=np.asarray(pred,float).reshape(-1,2)
 if pixel_um<=0 or tol_um<0:raise ValueError("invalid scale/tolerance")
 h,w=u.shape
 for a in [gt,pred]:
  if not np.isfinite(a).all() or np.any(a<0) or np.any(a[:,0]>=w) or np.any(a[:,1]>=h):raise ValueError("invalid coordinates")
 pairs=[]
 if len(gt) and len(pred):
  d=cdist(gt,pred)*pixel_um
  penalty=(max(len(gt),len(pred))+1)*(tol_um+1)
  i,j=linear_sum_assignment(np.where(d<=tol_um+1e-12,d,penalty))
  pairs=[(int(x),int(y),float(d[x,y])) for x,y in zip(i,j) if d[x,y]<=tol_um+1e-12]
 used={x[1] for x in pairs}
 ignored=[]
 for j,(x,y) in enumerate(pred):
  if j not in used:
   # Half-pixel nearest-neighbour sampling with valid image-edge clipping.
   xi=min(w-1,int(np.floor(x+.5)));yi=min(h-1,int(np.floor(y+.5)))
   if u[yi,xi]:ignored.append(j)
 tp=len(pairs);fp=len(pred)-tp-len(ignored);fn=len(gt)-tp
 return dict(TP=tp,FP=fp,FN=fn,ignored=len(ignored),precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,pairs=pairs,ignored_indices=ignored)
def tests():
 u=np.zeros((20,20),bool);u[10,10]=True;res=[]
 cases=[
 ("perfect",[[2,2]],[[2,2]],(1,0,0,0)),
 ("miss",[[2,2]],[],(0,0,1,0)),
 ("false_positive",[],[[2,2]],(0,1,0,0)),
 ("both_empty",[],[],(0,0,0,0)),
 ("duplicate_prediction",[[2,2]],[[2,2],[2,2]],(1,1,0,0)),
 ("U_ignore",[[2,2]],[[2,2],[10,10]],(1,0,0,1)),
 ("match_before_U",[[10,10]],[[10,10]],(1,0,0,0)),
 ("U_does_not_erase_FN",[[10,10]],[],(0,0,1,0)),
 ("exact_tolerance",[[2,2]],[[5,2]],(1,0,0,0)),
 ("outside_tolerance",[[2,2]],[[5.001,2]],(0,1,1,0)),
 ("global_assignment",[[2,2],[5,2]],[[3,2],[0,2]],(2,0,0,0)),
 ("valid_subpixel_edge",[],[[19.9,19.9]],(0,1,0,0))]
 for name,g,p,expect in cases:
  r=score(g,p,u);assert tuple(r[k] for k in ["TP","FP","FN","ignored"])==expect,name
  res.append(dict(test=name,status="PASS"))
 for val in [[np.nan,1],[-1,1],[20,1]]:
  try:score([], [val],u)
  except ValueError:res.append(dict(test="reject_"+str(val),status="PASS"))
  else:raise AssertionError("invalid accepted")
 assert score([],[],u)["F1"] is None
 return res
if __name__=="__main__":
 ap=argparse.ArgumentParser();ap.add_argument("--self-test",action="store_true");ap.add_argument("--input-json");ap.add_argument("--output");args=ap.parse_args()
 if args.self_test:result=tests()
 else:
  data=json.loads(Path(args.input_json).read_text());u=np.zeros(data["shape"],bool)
  for x,y in data.get("U_pixels_xy",[]):u[y,x]=True
  result=score(data["gt_xy"],data["prediction_xy"],u,data.get("tolerance_um",.36075),data.get("pixel_um",.12025))
 txt=json.dumps(result,indent=2,allow_nan=False)
 if args.output:Path(args.output).write_text(txt)
 print(txt)