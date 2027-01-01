"""Drivable surface on the finished file: every road from wall to wall or to the edge of the seal, drops beyond it, the drivers' line, and the way from every pit place to the road, a point each 25 cm across and 50 cm along. Lists holes, and steps between neighbours beyond the road's own slope; a slope to a lower carriageway counts as steps too, so look at the places. Exit 1 = somewhere it falls by more than a metre.
python src/surface.py [finished EVO track folder]; without one: the build in out2/ac."""
import os,sys,re,pickle; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from hits import *; import line; import numpy as np, struct
from pathlib import Path
from scipy.spatial import cKDTree
sys.path.insert(0,'C:/Projects/scenic-drive-nz/src'); [sys.modules.pop(m,None) for m in ('paths',)]; import check_ac
D=Path(__file__).parents[1]/('out2/original' if os.environ.get('ORIGINAL') else 'out2/ac'); DATA=Path('C:/Data/spaghetti-nz-2'); 
def evo(d):
    """Solid faces of a finished EVO track folder: ground, walls."""
    from kspkg import message; import pathlib
    def load(p,k): m=message(k)(); m.ParseFromString(p.read_bytes()); return m
    out={0:[],1:[]}
    for o in [*load(d/f'{d.name}.scene','SceneData').scene_actors,*load(d/'containers/layout_freeroam.scene','SceneData').scene_actors]:             # once for all layouts (src/share.py), or in older builds in every layout
        if not (o.actor.HasField('static_mesh') and o.actor.static_mesh.surface_id): continue
        m=o.actor.static_mesh; l=load(d/pathlib.PureWindowsPath(m.mesh_path).relative_to(f'content/tracks/{d.name}'),'MeshData').lods[0]; q=o.transform; assert max(map(abs,(q.position.x,q.position.y,q.position.z,q.rotation.x,q.rotation.y,q.rotation.z)))<1e-6,o.name; T=np.array(l.positions,'f8').reshape(-1,3)[np.array(l.indices)].reshape(-1,3,3); out[m.surface_id=='WALL'].append(T[:,:,[0,2,1]]*(1,-1,1))
    print('EVO surface:',len(out[0]),'ground pieces,',len(out[1]),'walls'); return np.concatenate(out[0]),np.concatenate(out[1])


if len(sys.argv)>1: GF,WF=evo(Path(sys.argv[1]))
else: me=check_ac.read(D/'spaghetti_nz/spaghetti_nz.kn5')[4]; F=lambda pat:np.concatenate([(V[I][:,:,[0,2,1]]*(1,-1,1)).astype(float) for n,V,I,*_ in me if re.match(pat,n)]); GF,WF=F(r'\d+(ROAD|YARD|GRASS|PITS)'),F(r'\d+WALL')
H=Hit(GF); W=solid_points(WF); W3=cKDTree(W); RR=pickle.load(open(DATA/'roads2.pkl','rb')); du,dv=.5,.25
def strip(c,h,x,lo,hi):
    """c: points each .5 m; returns offsets, reached (no wall between the middle and the point), height over the plane"""
    t=np.gradient(c,axis=0); t/=np.maximum(np.hypot(*t.T),1e-9)[:,None]; n=np.c_[-t[:,1],t[:,0]]; v=np.arange(-np.ceil(lo.max()/dv),np.ceil(hi.max()/dv)+1)*dv; P=c[:,None]+n[:,None]*v[None,:,None]; Z=h[:,None]+x[:,None]*v; q=np.c_[P.reshape(-1,2),Z.ravel()]
    e=H(q,-6.,2.5).reshape(Z.shape); inside=(v>=-lo[:,None]-1e-6)&(v<=hi[:,None]+1e-6); wall=(W3.query(q+(0,0,.45),distance_upper_bound=.3)[0]<.3).reshape(Z.shape); m=int(np.argmin(abs(v))); ok=np.ones_like(wall)
    ok[:,m:]=np.cumsum(wall[:,m:],1)==0; ok[:,:m+1]=(np.cumsum(wall[:,m::-1],1)==0)[:,::-1]; return v,P,inside&ok,e
def fine(a,s,u): return np.stack([np.interp(u,s,a[:,k]) for k in range(a.shape[1])],1) if a.ndim>1 else np.interp(u,s,a)
def judge(name,v,P,ok,e,s0=0.,lane=None):
    hole=ok&(np.isnan(e)|(e<-.5)); al=ok[1:]&ok[:-1]&~np.isnan(e[1:])&~np.isnan(e[:-1]); ac=ok[:,1:]&ok[:,:-1]&~np.isnan(e[:,1:])&~np.isnan(e[:,:-1]); d1=np.where(al,abs(np.diff(e,axis=0)),0); d2=np.where(ac,abs(np.diff(e,axis=1)),0); return hole,d1,d2
tot=0; HO=[]; ST=[]
for k,r in enumerate(RR):
    s=np.arange(len(r['c']))*2.; u=np.arange(0,s[-1]+.01,du); c=fine(r['c'],s,u); h=fine(r['h'],s,u); x=fine(r['x'],s,u); w=fine(r['w'],s,u)/2; lw=fine(r['lw'],s,u)/2 if 'lw' in r else w-1.; v,P,ok,e=strip(c,h,x,w,w); tot+=ok.sum(); hole,d1,d2=judge(k,v,P,ok,e)
    for i,j in np.argwhere(hole): HO.append((k,u[i],v[j],lw[i]-abs(v[j]),e[i,j],*P[i,j]))
    for d,ax in ((d1,0),(d2,1)):
        for i,j in np.argwhere(d>.03): ST.append((d[i,j],k,u[i],v[j],lw[i]-abs(v[j]),*P[i,j],ax))
HO=np.array(HO).reshape(-1,7); ST=np.array(ST); print(f'{tot/1e6:.2f} million points on {len(RR)} roads; list of road keys {list(RR[0])}')
def groups(A,xy,f):
    if not len(A): return []
    from scipy.sparse.csgraph import connected_components
    l=connected_components(cKDTree(A[:,xy]).sparse_distance_matrix(cKDTree(A[:,xy]),2.))[1]; return [A[l==i] for i in range(l.max()+1)]
g=groups(HO,[5,6],0); g.sort(key=lambda a:-a[:,3].max()); print('HOLES',len(HO),'points,',len(g),'places; in a lane:',sum(a[:,3].max()>0 for a in g)); [print('   road %d at %.0f m, %.1f m2, reaches %.2f m into the lane, deep %s, at %d %d'%(a[0,0],a[:,1].min(),len(a)*du*dv,a[:,3].max(),'none found' if np.isnan(a[:,4]).any() else '%.1f'%-a[:,4].min(),*a[:,5:7].mean(0))) for a in g[:14]]
deep=[a for a in g if np.isnan(a[:,4]).any() or a[:,4].min()<-1.]; print('of these deeper than a metre or without anything below:',len(deep))
# past the seal: where a car could go over the edge
o=np.arange(-1.,3.01,.2); res=[]
for k,r in enumerate(RR):
    s=np.arange(len(r['c']))*2.; u=np.arange(0,s[-1]+.01,.5); c=fine(r['c'],s,u); n=fine(r['n'],s,u); h,x,w=(fine(r[q],s,u) for q in 'hxw')
    for sd in (1,-1):
        v=sd*(w[:,None]/2+o); q=np.concatenate([c[:,None]+n[:,None]*v[...,None],(h[:,None]+x[:,None]*v)[...,None]],2).reshape(-1,3); e=H(q,-15.,2.5).reshape(v.shape); W_=np.zeros(len(q),bool); cand=np.repeat((np.isnan(e)|(e<-2.)).any(1),len(o))
        if not cand.any(): continue
        for z in (.45,.65,.85): W_[cand]|=W3.query(q[cand]+(0,0,z),distance_upper_bound=.22)[0]<.22
        W_=W_.reshape(v.shape); fall=np.isnan(e)|(e<-2.); a=np.where(fall.any(1),fall.argmax(1),99); b=np.where(W_.any(1),W_.argmax(1),99); bad=(a<99)&(b>=a); bad=np.convolve(bad,np.ones(3),'same')>1
        for g in np.split(np.flatnonzero(bad),np.flatnonzero(np.diff(np.flatnonzero(bad))>3)+1):
            if len(g)<2: continue
            j=g[len(g)//2]; res.append(((g[-1]-g[0])*.5+.5,k,'left' if sd>0 else 'right',u[g[0]],u[g[-1]],o[a[g].min()],float(np.nanmin(e[g])) if np.isfinite(e[g]).any() else -99,*c[j].round().tolist()))
res.sort(reverse=True); go=[q for q in res if q[0]>=1.5]; print('OPEN DROPS of more than 2 m within 3 m of the seal, no barrier or one under 45 cm before them:',len(go),'of 1.5 m or longer'); [print('   %.1f m, road %d %s %.1f to %.1f m, falls %.1f m past the seal, deep %.1f, at %d %d'%q) for q in res]
for nm,B in (('inside a lane',ST[ST[:,4]>0]),('shoulders',ST[ST[:,4]<=0])):
    g=groups(B,[5,6],0); g.sort(key=lambda a:-a[:,0].max()); print('STEPS over 3 cm,',nm,len(B),'pairs,',len(g),'places'); [print('   %.0f cm, road %d at %.0f m, %.2f m inside the lane edge, %s, at %d %d'%(a[:,0].max()*100,a[a[:,0].argmax(),1],a[a[:,0].argmax(),2],a[a[:,0].argmax(),4],'along' if a[a[:,0].argmax(),7]==0 else 'across',*a[a[:,0].argmax(),5:7])) for a in g[:14]]
# the tour, line +- limits; ways out of the pit places; the pit lane
for nm_ in ('tour','ramps'):
    q=np.load(DATA/f'{nm_}.npz'); p=q['line']; s=np.arange(len(p))*2.; u=np.arange(0,s[-1],du); v,P,ok,e=strip(fine(p,s,u),fine(q['z'],s,u),fine(q['x'],s,u),fine(q['R'],s,u)+1.,fine(q['L'],s,u)+1.); hole,d1,d2=judge(nm_,v,P,ok,e); i=np.unravel_index(d1.argmax(),d1.shape); j=np.unravel_index(d2.argmax(),d2.shape); print(nm_.upper()+', limits + 1 m: %d points, holes %d, largest step along %.1f cm at %.0f m offset %.1f, across %.1f cm at %.0f m offset %.1f'%(ok.sum(),hole.sum(),d1.max()*100,u[i[0]],v[i[1]],d2.max()*100,u[j[0]],v[j[1]]))
for lay in ('freeroam','ramps','grafton'):
    dm=check_ac.read(D/f'spaghetti_nz/start_{lay}.kn5')[3]; b=(D/f'spaghetti_nz/{lay}/ai/fast_lane.ai').read_bytes(); n=struct.unpack_from('<4i',b)[1]; L=np.frombuffer(b,[('p','<3f4'),('d','<f4'),('i','<i4')],n,16)['p'][:,[0,2,1]]*(1,-1,1); b=(D/f'spaghetti_nz/{lay}/ai/pit_lane.ai').read_bytes(); m=struct.unpack_from('<4i',b)[1]; Q=np.frombuffer(b,[('p','<3f4'),('d','<f4'),('i','<i4')],m,16)['p'][:,[0,2,1]]*(1,-1,1)
    worst=(0,); holes=0; cnt=0
    def way(A,name):
        global worst,holes,cnt
        s=np.r_[0,np.cumsum(np.hypot(*np.diff(A[:,:2],axis=0).T))]; u=np.arange(0,s[-1],du); c=fine(A,s,u); t=np.gradient(c[:,:2],axis=0); t/=np.hypot(*t.T)[:,None]; nn=np.c_[-t[:,1],t[:,0]]; o=np.arange(-1.25,1.26,dv); PP=c[:,None,:2]+nn[:,None]*o[None,:,None]; e=H(np.c_[PP.reshape(-1,2),np.repeat(c[:,2],len(o))],-6.,2.5).reshape(len(u),-1); Z=e; holes+=int(np.isnan(Z).sum()); cnt+=Z.size
        for ax in (0,1):
            d=np.diff(Z,axis=ax); d=d-np.nanmedian(d); a=np.nanmax(abs(d)); k=np.unravel_index(np.nanargmax(abs(d)),d.shape)
            if a>worst[0]: worst=(a,name,PP[k].round(1).tolist())
    for k,M in dm.items():
        if '_PIT_' not in k: continue
        a=np.array([M[3,0],-M[3,2],M[3,1]]); f=np.array([M[2,0],-M[2,2]]); T=L if lay!='grafton' else Q; i=int(np.hypot(*(T[:,:2]-a[:2]).T).argmin()); e=T[(i+ (15 if lay!='grafton' else 8))%len(T)] if lay!='grafton' else T[min(i+8,len(T)-1)]; m1=np.r_[a[:2]+f*6,(a[2]+e[2])/2]; w=np.linspace(0,1,40)[:,None]; way(a*(1-w)**2+2*m1*w*(1-w)+e*w*w,k)
    print(lay,'pit places to the road:',cnt,'points, holes',holes,', largest step %.1f cm'%(worst[0]*100),worst[1:])
    worst=(0,); holes=0; cnt=0; E=L[int(np.hypot(*(L[:,:2]-Q[-1,:2]).T).argmin())]
    if lay=='grafton': way(Q,'pit lane'); print('pit lane:',cnt,'points, holes',holes,'largest step %.1f cm'%(worst[0]*100),worst[1:],'end to line %.1f m'%np.hypot(*(E-Q[-1])[:2]))

sys.exit(bool(deep) or bool(go))
