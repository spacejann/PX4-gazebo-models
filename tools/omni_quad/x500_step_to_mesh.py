"""Tessellate the X500 V2 STEP, drop the parts the gimbal clamps replace, write STL in the model frame.
Model frame (FLU): x_m = -x_step (camera bracket forward), y_m = z_step, z_m = y_step."""
import sys, struct, numpy as np, json
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_Label
from OCP.OCP.collections import Sequence_TDF_Label as Seq
from OCP.TDataStd import TDataStd_Name
from OCP.TopLoc import TopLoc_Location
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopoDS import TopoDS
from OCP.BRep import BRep_Tool
from OCP.IFSelect import IFSelect_RetDone
step, out_stl, out_json = sys.argv[1:4]
LIN=float(sys.argv[4]) if len(sys.argv)>4 else 0.5
ANG=float(sys.argv[5]) if len(sys.argv)>5 else 0.5
VIS_SKIP=('GB70','LM-M3','ZSLM','NILONG','M3-1','M25-6','PCB','TOU-XT60','X500-TAO')
DROP = {'HMX5V-ZUO-DJ-MUJU','HMX5V-DIGAI-DIANJIZUO-MUJU','BAN-DJ-DIAN-F2','DJ-2216-KV880',
        'GB70-M25-6','GB70-M25-10','GB70-M25-12','GB70-M3-6'}
doc=TDocStd_Document(TCollection_ExtendedString("d")); r=STEPCAFControl_Reader(); r.SetNameMode(True)
assert r.ReadFile(step)==IFSelect_RetDone; r.Transfer(doc)
st=XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
def name(l):
    a=TDataStd_Name(); return a.Get().ToExtString() if l.FindAttribute(TDataStd_Name.GetID_s(),a) else '?'
leaves=[]   # (partname, shape with global location)
def walk(l, loc):
    lab=l
    if st.IsReference_s(l):
        ref=TDF_Label(); st.GetReferredShape_s(l,ref); lab=ref
        loc=loc.Multiplied(st.GetLocation_s(l))
    kids=Seq(); st.GetComponents_s(lab,kids)
    if len(kids)==0:
        s=st.GetShape_s(lab).Moved(loc); leaves.append((name(lab),s))
    else:
        for i in range(1,len(kids)+1): walk(kids.Value(i),loc)
roots=Seq(); st.GetFreeShapes(roots)
for i in range(1,len(roots)+1): walk(roots.Value(i),TopLoc_Location())
M=np.array([[-1,0,0],[0,0,1],[0,1,0]],float)   # step -> model (rows: x_m,y_m,z_m)
tris_all=[]; parts={}
for nm,s in leaves:
    if nm in DROP: continue
    BRepMesh_IncrementalMesh(s,LIN,False,ANG,True)
    T=[]
    ex=TopExp_Explorer(s,TopAbs_FACE)
    while ex.More():
        f=TopoDS.Face(ex.Current()); L=TopLoc_Location(); tri=BRep_Tool.Triangulation_s(f,L)
        if tri is not None:
            tr=L.Transformation(); rev=f.Orientation()==TopAbs_REVERSED
            P=np.array([[tri.Node(k).Transformed(tr).X(),tri.Node(k).Transformed(tr).Y(),tri.Node(k).Transformed(tr).Z()] for k in range(1,tri.NbNodes()+1)])
            for k in range(1,tri.NbTriangles()+1):
                a,b,c=tri.Triangle(k).Get()
                if rev: b,c=c,b
                T.append(P[[a-1,b-1,c-1]])
        ex.Next()
    if not T: continue
    T=np.array(T)@M.T
    parts.setdefault(nm,[]).append(T)
    if not nm.startswith(VIS_SKIP): tris_all.append(T)
T=np.concatenate(tris_all)
def write(path,T):
    n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); n/=np.linalg.norm(n,axis=1)[:,None]+1e-12
    with open(path,'wb') as fh:
        fh.write(b'X500 V2 frame (Holybro STEP) without motor mounts/motors, model frame FLU, mm'.ljust(80,b' '))
        fh.write(struct.pack('<I',len(T)))
        rec=np.zeros(len(T),dtype=np.dtype([('n','<3f4'),('v','<9f4'),('a','<u2')])); rec['n']=n; rec['v']=T.reshape(-1,9); fh.write(rec.tobytes())
write(out_stl,T)
def props(T):
    v0,v1,v2=T[:,0],T[:,1],T[:,2]; dv=np.einsum('ij,ij->i',v0,np.cross(v1,v2))/6; V=dv.sum()
    c=(dv[:,None]*(v0+v1+v2)/4).sum(0)/V
    S=np.zeros((3,3))
    for i in range(3):
        for j in range(3):
            S[i,j]=(dv*(2*(v0[:,i]*v0[:,j]+v1[:,i]*v1[:,j]+v2[:,i]*v2[:,j])+v0[:,i]*v1[:,j]+v1[:,i]*v0[:,j]+v0[:,i]*v2[:,j]+v2[:,i]*v0[:,j]+v1[:,i]*v2[:,j]+v2[:,i]*v1[:,j])).sum()/20
    S-=V*np.outer(c,c); I=np.trace(S)*np.eye(3)-S
    return V,c,I
summary={}
for nm,L in parts.items():
    TT=np.concatenate(L); V,c,I=props(TT); mn=TT.reshape(-1,3).min(0); mx=TT.reshape(-1,3).max(0)
    summary[nm]=dict(count=len(L),volume_mm3=round(float(V),1),centroid_mm=c.round(3).tolist(),inertia_per_density_mm5=I.round(1).tolist(),min_mm=mn.round(2).tolist(),max_mm=mx.round(2).tolist())
json.dump(summary,open(out_json,'w'),indent=1)
print('triangles',len(T)); print('bbox',T.reshape(-1,3).min(0).round(1),T.reshape(-1,3).max(0).round(1))
tube=np.concatenate(parts['HMX5V-GUAN-DINGWEI']).reshape(-1,3)
q=tube[(tube[:,0]>0)&(tube[:,1]>0)]; r=(q[:,0]+q[:,1])/np.sqrt(2)
print('tube end radius (outer face along arm) mm',r.max().round(2),' tube axis z mm',((tube[:,2].min()+tube[:,2].max())/2).round(2),'tube radius',((tube[:,2].max()-tube[:,2].min())/2).round(2))
print('tube start radius mm', r.min().round(2))
for k,v in sorted(summary.items(),key=lambda kv:-abs(kv[1]['volume_mm3'])): print(k,v['count'],round(v['volume_mm3']/1000,2))
