#!/usr/bin/env python3
import struct, math, collections, sys, heapq
sys.path.insert(0,'/var/tmp/ramforge-moe-residency-evidence')
ns={}; exec(open('/var/tmp/ramforge-moe-residency-evidence/analyze_trace.py').read().split('def main():')[0],ns)
read_trace=ns['read_trace']; f32=ns['f32']; TRACE=ns['TRACE']
n_layer,n_used,groups,records=read_trace(TRACE)
g=groups[0]; layers=g['layers']; n_expert=g['n_expert']; expert_bytes=g['expert_bytes']; N=len(layers); mb=1024*1024; gib=2**30
recs=[]
for idx,(il,nu,ids) in enumerate(records):
    ntok=len(ids)//nu; uniq=sorted(set(ids))
    recs.append({'idx':idx,'il':il,'n_used':nu,'n_tok':ntok,'ids':ids,'uniq':uniq,'phase':'prompt' if ntok>1 else 'decode'})

def summarize(ms):
    out={p:{'hits':0,'misses':0,'bytes':0,'lookups':0} for p in ('prompt','decode')}
    for r,h,m in ms:
        p=r['phase']; out[p]['hits']+=h; out[p]['misses']+=m; out[p]['bytes']+=m*expert_bytes; out[p]['lookups']+=1
    return out
def line(name,ph,extra=''):
    d=ph['decode']; p=ph['prompt']; hr=100*d['hits']/max(1,d['hits']+d['misses'])
    print(f"{name}: decode hits {d['hits']} misses {d['misses']} hr {hr:.1f}% bytes {d['bytes']/gib:.2f}GiB prompt h/m {p['hits']}/{p['misses']} {extra}")

# native ClassLRU exact
class Native:
    def __init__(self,n_slots,half_life=128.0,bypass_prompt=False):
        self.n_slots=n_slots; self.half_life=half_life; self.bypass_prompt=bypass_prompt; self.n_expert=n_expert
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
        il=r['il']; ids=r['ids']; n_tok=r['n_tok']; uniq=r['uniq']
        if self.bypass_prompt and r['phase']=='prompt': return 0,0,False
        if len(uniq)>self.n_slots: return 0,0,False
        self.seen_gen+=1; seen,gen=self.seen,self.seen_gen; u=[]
        for e in ids:
            if seen[e]!=gen: seen[e]=gen; u.append(e)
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
        return len(uniq)-len(misses),len(misses),True

print('=== Native ClassLRU capacities / bypass prompt')
for nsl in [253,281,336,512,1024]:
    for bp in [False,True]:
        st=Native(nsl,bypass_prompt=bp); out=[]
        for r in recs:
            h,m,a=st.step(r)
            if not a: h,m=0,len(r['uniq'])
            out.append((r,h,m))
        # for bypass false all active; bypass true prompt h/m counted but inactive? summarize counts prompt misses; okay
        line(f'native slots={nsl} bypass_prompt={bp}',summarize(out))

# compute native with prompt skipped state (decode only fresh) same as bypass true clean start
# Analyze re-miss after eviction vs cold misses native 253 (full trace)
class NativeLog(Native):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw); self.seen_ever=set(); self.re_miss=0; self.cold_miss=0; self.re_miss_bytes=0; self.cold_bytes=0
        self.per_layer_evict=collections.Counter(); self.per_layer_miss=collections.Counter()
    def step(self,r):
        il=r['il']; ids=r['ids']; n_tok=r['n_tok']; uniq=r['uniq']
        misses_before=set(e for e in uniq if (il,e) in self.seen_ever and self.slot_map[il][e]>=self.n_slots)
        never=set(e for e in uniq if (il,e) not in self.seen_ever)
        h,m,a=super().step(r)
        # count per unique miss classification using actual misses computed pre-use (approx okay)
        active_miss=[e for e in uniq if (il,e) in self.seen_ever] # not exact; redo below maybe
        for e in uniq: self.seen_ever.add((il,e))
        return h,m,a
st=NativeLog(253); out=[]
for r in recs:
    h,m,a=st.step(r); out.append((r,h,m))
line('native253 full',summarize(out))

# Recompute classification by instrumenting a fresh native simulation: count miss if key in seen_ever before this step, using miss set acquired from plan before updating? We'll emulate by checking membership before step and whether hit
st=Native(253); seen_ever=set(); cold=0; remiss=0; cold_b=0; remiss_b=0; counts=collections.Counter()
for r in recs:
    il=r['il']; uniq=r['uniq']; n_tok=r['n_tok']
    pre_cached=set(e for e in uniq if st.slot_map[il][e]<253)
    pre_seen=set(e for e in uniq if (il,e) in seen_ever)
    h,m,_=st.step(r)
    miss=[e for e in uniq if e not in pre_cached]
    for e in miss:
        key=(il,e)
        if key in seen_ever: remiss+=1; remiss_b+=expert_bytes
        else: cold+=1; cold_b+=expert_bytes
        seen_ever.add(key)
print(f'native253 misses: cold {cold} ({cold_b/gib:.2f}GiB) re-miss(evicted) {remiss} ({remiss_b/gib:.2f}GiB) total {cold+remiss}')
# distribution of misses per decode token
miss_per_tok=collections.Counter(); h_per_tok=collections.Counter(); tok=0
st=Native(253)
for r in recs:
    h,m,a=st.step(r)
    if r['phase']=='decode':
        miss_per_tok[m]+=1; h_per_tok[h]+=1; tok+=1
print('misses/token min/max/mean',min(miss_per_tok),max(miss_per_tok),round(sum(k*v for k,v in miss_per_tok.items())/tok,2),'hist',dict(sorted(miss_per_tok.items())[:8]),'...',dict(sorted(miss_per_tok.items())[-5:]))

# Per-layer independent caches with fixed quotas (requires quota >= max uniq per layer per active record; for decode max uniq=10; prompt bypass)
def per_layer_cache(total_slots, mode='crf', bypass_prompt=True, half_life=128.0):
    # allocate quotas: if total_slots<N*10, cannot give all >=10; return None unless allow min<10?
    if total_slots < N*10: return None
    base=total_slots//N; extra=total_slots%N
    quotas={il:base+(1 if i<extra else 0) for i,il in enumerate(layers)}
    # each layer native-like shared only itself -> own Native instance with nslots=quota, but Native uses global key indices; okay separate instances
    caches={il:Native(quotas[il],half_life) for il in layers}
    # monkey use only records for that layer; Native's n_expert etc okay; its slot_map includes all layers but we call one layer
    out=[]
    for r in recs:
        il=r['il']; c=caches[il]
        if bypass_prompt and r['phase']=='prompt':
            out.append((r,0,len(r['uniq']))); continue
        h,m,a=c.step(r)
        if not a: h,m=0,len(r['uniq'])
        out.append((r,h,m))
    return summarize(out)
print('=== per-layer partitioned ClassLRU (prompt bypass)')
for nsl in [280,281,308,336,420,504,560]:
    ph=per_layer_cache(nsl)
    if ph: line(f'per-layer crf slots={nsl}',ph)
print('=== per-layer partitioned LRU (prompt bypass)')
class PerLayerLRU:
    def __init__(self,total_slots):
        self.q={il:total_slots//N+(1 if i<total_slots%N else 0) for i,il in enumerate(layers)}
        self.st={il:collections.OrderedDict() for il in layers}
    def step(self,r):
        if r['phase']=='prompt': return 0,0,False
        il=r['il']; q=self.q[il]; o=self.st[il]; uniq=r['uniq']
        if len(uniq)>q: return 0,len(uniq),False
        h=m=0
        for e in uniq:
            if e in o: h+=1; o.move_to_end(e)
            else:
                m+=1; o[e]=None
                if len(o)>q: o.popitem(last=False)
        return h,m,True
for nsl in [280,281,336,512]:
    pl=PerLayerLRU(nsl); out=[]
    for r in recs:
        h,m,a=pl.step(r); out.append((r,h,m))
    line(f'per-layer lru slots={nsl}',summarize(out))

# Belady optimal shared cache: all events (unique per lookup) including prompt or decode-only with prompt prefix? Compute exact with future-use map
def belady(n_slots, include_prompt=True, start_full_prompt=False):
    # Build event list of unique keys per record; for prompt include all unique keys as events in same order
    ev=[]
    for ridx,r in enumerate(recs):
        if r['phase']=='prompt' and not include_prompt: continue
        for e in r['uniq']: ev.append((ridx,r['il'],e,r['phase']))
    # next use position per event
    nextpos=[10**9]*len(ev); last={}
    for i in range(len(ev)-1,-1,-1):
        key=(ev[i][1],ev[i][2]); nextpos[i]=last.get(key,10**9); last[key]=i
    # cache dict key -> nextpos; max-heap via heap with lazy invalidation
    cache={}; heap=[]  # (-nextpos, key, version/currentpos)
    curpos={}
    hits=misses=0; miss_bytes=0; phase_counts={p:[0,0] for p in ('prompt','decode')}
    for i,(ridx,il,e,phase) in enumerate(ev):
        key=(il,e)
        if key in cache:
            hits+=1; cache[key]=nextpos[i]; heapq.heappush(heap,(-nextpos[i],key))
            phase_counts[phase][0]+=1
        else:
            misses+=1; miss_bytes+=expert_bytes; phase_counts[phase][1]+=1
            if len(cache)>=n_slots:
                # pop max nextpos valid entry not being current? current key not in cache; victim can be any existing
                while heap:
                    negp,k=heapq.heappop(heap)
                    if k in cache and cache[k]==-negp:
                        del cache[k]; break
            cache[key]=nextpos[i]; heapq.heappush(heap,(-nextpos[i],key))
    return hits,misses,miss_bytes,phase_counts
print('=== Belady oracle upper bounds (include prompt events)')
for nsl in [253,281,512]:
    h,m,b,pc=belady(nsl,include_prompt=True)
    print(f'belady include_prompt slots={nsl}: hits {h} misses {m} hr {100*h/(h+m):.1f}% bytes {b/gib:.2f}GiB phase {pc}')
print('=== Belady decode only (empty after skipped prompt)')
for nsl in [253,281,512]:
    h,m,b,pc=belady(nsl,include_prompt=False)
    print(f'belady decode_only slots={nsl}: hits {h} misses {m} hr {100*h/(h+m):.1f}% bytes {b/gib:.2f}GiB phase {pc}')

# token-to-token overlap and per-layer top-K coverage
by_tok=collections.defaultdict(lambda: collections.defaultdict(set))
tokidx=-1
for r in recs:
    if r['phase']=='decode':
        tokidx+=1
        by_tok[tokidx][r['il']]=set(r['uniq'])
overlaps=[]
for i in range(1,tokidx+1):
    ov=sum(len(by_tok[i][il]&by_tok[i-1][il]) for il in layers)
    overlaps.append(ov)
print('consecutive token selected-expert overlap (sum layers): mean',round(sum(overlaps)/len(overlaps),2),'min',min(overlaps),'max',max(overlaps),'out of',28*10)
# per-layer top10 frequency coverage of decode occurrences
coverage=[]
for il in layers:
    c=collections.Counter()
    for t in by_tok:
        c.update(by_tok[t][il])
    total=sum(c.values()); top10=sum(x for _,x in c.most_common(10)); top20=sum(x for _,x in c.most_common(20));
    coverage.append((il,total,len(c),round(top10/total*100,1),round(top20/total*100,1)))
print('per-layer top10 coverage mean',round(sum(x[3] for x in coverage)/N,1),'min',min(x[3] for x in coverage),'max',max(x[3] for x in coverage))
print('per-layer top20 coverage mean',round(sum(x[4] for x in coverage)/N,1),'min',min(x[4] for x in coverage),'max',max(x[4] for x in coverage))
# Print per layer top coverage details
for x in coverage: print('cov',x)
