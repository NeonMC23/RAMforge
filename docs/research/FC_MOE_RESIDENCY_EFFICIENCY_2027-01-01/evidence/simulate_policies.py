#!/usr/bin/env python3
import struct, math, collections, sys, statistics, heapq
from pathlib import Path
sys.path.insert(0,'/var/tmp/ramforge-moe-residency-evidence')
ns={}
exec(open('/var/tmp/ramforge-moe-residency-evidence/analyze_trace.py').read().split('def main():')[0],ns)
read_trace=ns['read_trace']; f32=ns['f32']; TRACE=ns['TRACE']
n_layer,n_used,groups,records=read_trace(TRACE)
g=groups[0]; layers=g['layers']; n_expert=g['n_expert']; expert_bytes=g['expert_bytes']; N=len(layers)
# record info
recs=[]
for idx,(il,nu,ids) in enumerate(records):
    ntok=len(ids)//nu; uniq=sorted(set(ids))
    recs.append({'idx':idx,'il':il,'n_used':nu,'n_tok':ntok,'ids':ids,'uniq':uniq,'phase':'prompt' if ntok>1 else 'decode'})

def rec_stats(ms,phases=('prompt','decode')):
    out={p:{'hits':0,'misses':0,'bytes':0,'lookups':0} for p in phases}
    for r,m in ms:
        p=r['phase']; out[p]['lookups']+=1; out[p]['misses']+=m; out[p]['bytes']+=m*expert_bytes
        # hit count = unique - misses only if cache path active; for bypass prompt we'll count as not cache path?
    return out

def eval_per_record(hits):
    ph={p:{'hits':0,'misses':0,'bytes':0,'active_lookups':0} for p in ('prompt','decode')}
    for r,h,m,active in hits:
        p=r['phase']
        if not active: continue
        ph[p]['active_lookups']+=1; ph[p]['hits']+=h; ph[p]['misses']+=m; ph[p]['bytes']+=m*expert_bytes
    return ph

# 1) Native ClassLRU parameter sweep half-life
class Native:
    def __init__(self,layers,n_expert,n_slots,half_life=128.0):
        self.n_expert=n_expert; self.n_slots=n_slots; self.half_life=half_life
        self.slot_map={il:[n_slots]*n_expert for il in layers}; self.key_of=[-1]*n_slots
        self.prev=[s-1 for s in range(n_slots)]; self.next=[s+1 if s+1<n_slots else -1 for s in range(n_slots)]
        self.head=[0]+[-1]*7; self.tail=[n_slots-1]+[-1]*7; self.list_of=[0]*n_slots
        self.crf={}; self.last_use={}; self.clock={il:0 for il in layers}; self.seen=[0]*n_expert; self.seen_gen=0
    def move(self,s,c):
        frm=self.list_of[s]
        if frm==c and s==self.tail[frm]: return
        prev,nxt,head,tail=self.prev,self.next,self.head,self.tail
        if prev[s]>=0: nxt[prev[s]]=nxt[s]
        else: head[frm]=nxt[s]
        if nxt[s]>=0: prev[nxt[s]]=prev[s]
        else: tail[frm]=prev[s]
        prev[s]=tail[c]; nxt[s]=-1
        if tail[c]>=0: nxt[tail[c]]=s
        else: head[c]=s
        tail[c]=s; self.list_of[s]=c
    def class_of(self,key): return min(7,int(f32(math.log2(self.crf[key]))))
    def use(self,il,key):
        crf=self.crf.get(key,0.0)
        if crf==0.0: v=0.0
        else: v=f32(crf*f32(2.0**f32(f32(-(self.clock[il]-self.last_use[key]))/f32(self.half_life))))
        self.crf[key]=f32(v+1.0); self.last_use[key]=self.clock[il]
    def is_sel(self,il,key): return key>=0 and key//self.n_expert==il and self.seen[key%self.n_expert]==self.seen_gen
    def victim(self,il):
        res=-1; res_score=-1.0
        for c in range(8):
            s=self.head[c]
            while s>=0 and self.is_sel(il,self.key_of[s]): s=self.next[s]
            if s<0: continue
            key=self.key_of[s]
            if key<0: return s
            score=math.ldexp(float(self.clock[key//self.n_expert]-self.last_use[key]),-c)
            if score>res_score: res,res_score=s,score
        if res<0: raise RuntimeError('no victim')
        return res
    def step(self,r):
        il=r['il']; ids=r['ids']; n_used=r['n_used']; n_tok=len(ids)//n_used
        self.seen_gen+=1; seen,gen=self.seen,self.seen_gen; uniq=[]
        for e in ids:
            if seen[e]!=gen: seen[e]=gen; uniq.append(e)
        if len(uniq)>self.n_slots: return None
        misses=[]
        for e in uniq:
            key=il*self.n_expert+e; self.use(il,key)
            if self.slot_map[il][e]<self.n_slots: self.move(self.slot_map[il][e],self.class_of(key))
            else: misses.append(e)
        for e in sorted(misses):
            s=self.victim(il); old=self.key_of[s]
            if old>=0: self.slot_map[old//self.n_expert][old%self.n_expert]=self.n_slots
            key=il*self.n_expert+e; self.key_of[s]=key; self.slot_map[il][e]=s; self.move(s,self.class_of(key))
        self.clock[il]+=n_tok
        return len(uniq)-len(misses),len(misses)

print('=== native CRF half-life sweep (shared 253 slots, includes prompt)')
for hl in [1,4,8,16,32,64,128,256,512,1024,4096]:
    st=Native(layers,n_expert,253,hl); res=[]
    for r in recs:
        h,m=st.step(r); res.append((r,h,m,True))
    ph=eval_per_record(res)
    print('hl',hl,'decode hits/misses/hr/GiB',ph['decode']['hits'],ph['decode']['misses'],round(ph['decode']['hits']/max(1,ph['decode']['hits']+ph['decode']['misses'])*100,1),round(ph['decode']['bytes']/2**30,2))

# 2) Global LRU shared cache
class LRU:
    def __init__(self,n_slots,bypass_prompt=False,bypass_large=False):
        self.n_slots=n_slots; self.order=collections.OrderedDict(); self.bypass_prompt=bypass_prompt; self.bypass_large=bypass_large
    def step(self,r):
        il=r['il']; uniq=r['uniq']
        if (self.bypass_prompt and r['phase']=='prompt') or (self.bypass_large and len(uniq)>self.n_slots):
            return 0,0,False
        if len(uniq)>self.n_slots: return 0,0,False
        hits=0; miss=0
        for e in uniq:
            key=(il,e)
            if key in self.order:
                hits+=1; self.order.move_to_end(key)
            else:
                miss+=1; self.order[key]=None
                if len(self.order)>self.n_slots: self.order.popitem(last=False)
        return hits,miss,True

print('=== global LRU shared 253')
for bp in [False,True]:
    st=LRU(253,bypass_prompt=bp); res=[]
    for r in recs:
        h,m,a=st.step(r); res.append((r,h,m,a))
    ph=eval_per_record(res)
    print('bypass_prompt',bp,'decode',ph['decode']['hits'],ph['decode']['misses'],round(ph['decode']['hits']/max(1,ph['decode']['hits']+ph['decode']['misses'])*100,1),round(ph['decode']['bytes']/2**30,2),'prompt_active',ph['prompt']['active_lookups'])

# 3) Per-layer fixed partitions with LRU or native CRF? First simple per-layer LRU with quota allocation.
# Quota allocation schemes: equal 9/9/... and remaining; proportional to unique count, proportional to frequency? We know trace ideal only for evaluation.
def per_layer_lru(quotas, bypass_prompt=False, mode='lru'):
    orders={il:collections.OrderedDict() for il in layers}; stats=[]
    for r in recs:
        il=r['il']; uniq=r['uniq']; q=quotas[il]
        if (bypass_prompt and r['phase']=='prompt') or len(uniq)>q:
            stats.append((r,0,0,False)); continue
        hits=0; miss=0; o=orders[il]
        for e in uniq:
            if e in o:
                hits+=1; o.move_to_end(e)
            else:
                miss+=1; o[e]=None
                if len(o)>q: o.popitem(last=False)
        stats.append((r,hits,miss,True))
    return eval_per_record(stats)

quotas={il:253//N for il in layers}
for il in layers[:253%N]: quotas[il]+=1
print('=== per-layer fixed equal quotas',sum(quotas.values()),set(quotas.values()))
for bp in [False,True]:
    ph=per_layer_lru(quotas,bypass_prompt=bp)
    print('bypass_prompt',bp,'prompt',ph['prompt'],'decode',ph['decode'],'hr',round(ph['decode']['hits']/max(1,ph['decode']['hits']+ph['decode']['misses'])*100,1),'GiB',round(ph['decode']['bytes']/2**30,2))
# weighted quotas by observed decode frequency top? We'll derive offline frequency based on whole trace (oracle) for upper bound
freq=collections.Counter()
for r in recs:
    if r['phase']=='decode':
        for e in r['uniq']: freq[(r['il'],e)]+=1
# allocate slots greedily to layer based on marginal? Instead test quotas proportional to layer unique counts / decode selection counts / antichain
per_layer_uniq=collections.Counter({il:len(set(e for r in recs if r['phase']=='decode' and r['il']==il for e in r['uniq'])) for il in layers})
for label,weights in [('uniq_freq',{il:max(1,per_layer_uniq[il]) for il in layers}),('selected_count',{il:sum(1 for r in recs if r['phase']=='decode' and r['il']==il) for il in layers})]:
    tot=sum(weights.values()); q={}; rem=253
    # floor proportional first
    for il in layers:
        q[il]=max(1,(253*weights[il])//tot)
    while sum(q.values())<253:
        # increase layer with largest deficit
        il=max(layers,key=lambda x: 253*weights[x]/tot - q[x] + 1e-9); q[il]+=1
    while sum(q.values())>253:
        il=max(layers,key=lambda x: q[x]-(253*weights[x]/tot)); q[il]-=1
    for bp in [False,True]:
        ph=per_layer_lru(q,bypass_prompt=bp)
        print('quota',label,'sum',sum(q.values()),'minmax',min(q.values()),max(q.values()),'bypass',bp,'decode',round(ph['decode']['hits']/max(1,ph['decode']['hits']+ph['decode']['misses'])*100,1),ph['decode']['hits'],ph['decode']['misses'],'GiB',round(ph['decode']['bytes']/2**30,2))
# 4) Oracle Belady shared cache decode only (start with empty, skip prompt? measure upper bound)
def belady(n_slots,skip_prompt=True,start_after_prompt=False):
    # create sequence of unique access events for decode (per lookup unique keys)
    events=[]
    for ridx,r in enumerate(recs):
        if skip_prompt and r['phase']=='prompt': continue
        for e in r['uniq']: events.append((r['il'],e,ridx))
    # next use precompute
    nextuse=[10**9]*len(events); last={}
    for i in range(len(events)-1,-1,-1):
        key=(events[i][0],events[i][1]); nextuse[i]=last.get(key,10**9); last[key]=i
    cache={}; where={}
    hits=miss=0; miss_bytes=0; hit_recs={}; miss_recs={}
    for i,(il,e,ridx) in enumerate(events):
        key=(il,e); r=recs[ridx]
        if key in cache:
            hits+=1; hit_recs[ridx]=hit_recs.get(ridx,0)+1
            # update heap entry for this key
            heapq.heappush(where[key],(nextuse[i],i))
            while where[key] and where[key][0][1]!=i: heapq.heappop(where[key])
        else:
            miss+=1; miss_recs[ridx]=miss_recs.get(ridx,0)+1
            if len(cache)>=n_slots:
                # find key with farthest next use among cache; use lazy heap of (-nextuse? actually max)
                # simple scan for simulation sizes small
                victim=max(cache,key=lambda k: cache[k][0])
                del cache[victim]; del where[victim]
            cache[key]=[nextuse[i],i]; where[key]=[(nextuse[i],i)]
            heapq.heappush(where[key],(nextuse[i],i))
    return hits,miss,miss*expert_bytes

print('=== oracle Belady decode-only (prompt skipped, empty start)')
for nsl in [253,281,512,1024,2048]:
    h,m,b=belady(nsl)
    # compare naive empty start native with prompt skipped
    print('slots',nsl,'hits',h,'misses',m,'hr',round(h/(h+m)*100,1),'GiB',round(b/2**30,2))
