#!/usr/bin/env python3
import struct, math, sys, collections, json
from pathlib import Path

TRACE=Path(sys.argv[1] if len(sys.argv)>1 else '/var/tmp/ramforge-moe-residency-evidence/traces/acceptance_balanced.mct')

def f32(x): return struct.unpack('<f', struct.pack('<f', x))[0]

def read_trace(path):
    data=path.read_bytes(); assert data[:4]==b'MCT1'
    pos=4
    def take(fmt):
        nonlocal pos
        v=struct.unpack_from('<'+fmt,data,pos); pos+=struct.calcsize('<'+fmt); return v
    n_layer,n_expert_used,n_group=take('3I')
    groups=[]
    for _ in range(n_group):
        dev,n_expert,n_layers=take('3I')
        layers=list(take(f'{n_layers}I'))
        split,split_sum=take('2d')
        host_bytes,dev_host_bytes,align=take('3Q')
        (n_tensors,)=take('I')
        nb2=list(take(f'{n_tensors}Q'))
        groups.append({'dev':dev,'n_expert':n_expert,'layers':layers,'split':split,'split_sum':split_sum,'host_bytes':host_bytes,'dev_host_bytes':dev_host_bytes,'align':align,'nb2':nb2,'expert_bytes':sum(nb2)})
    records=[]
    while pos<len(data):
        il,n_used,n_ids=struct.unpack_from('<3i',data,pos); pos+=12
        ids=struct.unpack_from(f'<{n_ids}i',data,pos); pos+=4*n_ids
        records.append((il,n_used,ids))
    assert pos==len(data)
    return n_layer,n_expert_used,groups,records

def alloc_size(g,n,n_zero=0):
    align=g['align']
    def pad(x): return (x+align-1)//align*align
    return sum(pad(nb2*(n+n_zero+1)) for nb2 in g['nb2'])

def n_slots_for(g,size_bytes,n_zero=0):
    # native exact budget calc: size*d.split/split_sum*g.host_bytes/d.host_bytes
    budget=int(float(size_bytes)*g['split']/g['split_sum']*float(g['host_bytes'])/float(g['dev_host_bytes']))
    if alloc_size(g,0,n_zero)>budget: return 0
    lo,hi=0,len(g['layers'])*g['n_expert']
    while lo<hi:
        mid=(lo+hi+1)//2
        if alloc_size(g,mid,n_zero)<=budget: lo=mid
        else: hi=mid-1
    return lo

class ClassLRU:
    N_CLASS=8; CRF_HALF_LIFE=128.0
    def __init__(self,layers,n_expert,n_slots,half_life=128.0):
        self.n_expert=n_expert; self.n_slots=n_slots; self.layers=set(layers)
        self.slot_map={il:[n_slots]*n_expert for il in layers}
        self.key_of=[-1]*n_slots
        self.prev=[s-1 for s in range(n_slots)]
        self.next=[s+1 if s+1<n_slots else -1 for s in range(n_slots)]
        self.head=[0]+[-1]*(self.N_CLASS-1); self.tail=[n_slots-1]+[-1]*(self.N_CLASS-1)
        self.list_of=[0]*n_slots; self.n_filled=0
        self.crf={}; self.last_use={}; self.clock={il:0 for il in layers}
        self.seen=[0]*n_expert; self.seen_gen=0
        self.half_life=half_life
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
    def class_of(self,key):
        return min(self.N_CLASS-1,int(f32(math.log2(self.crf[key]))))
    def use(self,il,key):
        crf=self.crf.get(key,0.0)
        if crf==0.0: v=0.0
        else:
            x=f32(f32(-(self.clock[il]-self.last_use[key]))/f32(self.half_life))
            v=f32(crf*f32(2.0**x))
        self.crf[key]=f32(v+1.0); self.last_use[key]=self.clock[il]
    def is_selected(self,il,key):
        return key>=0 and key//self.n_expert==il and self.seen[key%self.n_expert]==self.seen_gen
    def victim(self,il):
        res=-1; res_score=-1.0
        for c in range(self.N_CLASS):
            s=self.head[c]
            while s>=0 and self.is_selected(il,self.key_of[s]): s=self.next[s]
            if s<0: continue
            key=self.key_of[s]
            if key<0: return s
            score=math.ldexp(float(self.clock[key//self.n_expert]-self.last_use[key]),-c)
            if score>res_score: res,res_score=s,score
        if res<0: raise RuntimeError('no victim')
        return res
    def plan(self,il,ids,n_used):
        self.seen_gen+=1; seen,gen=self.seen,self.seen_gen; uniq=[]
        for e in ids:
            if seen[e]!=gen: seen[e]=gen; uniq.append(e)
        if len(uniq)>self.n_slots: return None
        slots=self.slot_map[il]; n_slots=self.n_slots; misses=[]
        for e in uniq:
            key=il*self.n_expert+e; self.use(il,key)
            if slots[e]<n_slots: self.move(slots[e],self.class_of(key))
            else: misses.append(e)
        evicted=[]
        for e in sorted(misses):
            s=self.victim(il)
            old=self.key_of[s]
            if old>=0:
                evicted.append((old//self.n_expert, old%self.n_expert))
                self.slot_map[old//self.n_expert][old%self.n_expert]=n_slots
            else: self.n_filled+=1
            key=il*self.n_expert+e; self.key_of[s]=key; slots[e]=s
            self.move(s,self.class_of(key))
        self.clock[il]+=len(ids)//n_used
        return len(misses),evicted

def main():
    n_layer,n_expert_used,groups,records=read_trace(TRACE)
    size_bytes=848994688
    g=groups[0]
    nslots=n_slots_for(g,size_bytes)
    print('trace',TRACE.name,'bytes',TRACE.stat().st_size,'n_layer',n_layer,'n_expert_used',n_expert_used,'groups',len(groups),'layers',g['layers'])
    print('group n_expert',g['n_expert'],'expert_bytes',g['expert_bytes'],'host_bytes',g['host_bytes'],'dev_host_bytes',g['dev_host_bytes'],'align',g['align'],'n_slots_at_baseline',nslots)
    # record composition
    rec_tokens=collections.Counter()
    for il,nu,ids in records: rec_tokens[len(ids)//nu]+=1
    print('records',len(records),'token_length_hist',dict(sorted(rec_tokens.items())))
    # per-layer record count and unique experts
    per_layer=collections.defaultdict(lambda: {'recs':0,'prompt_recs':0,'decode_recs':0,'unique_all':set(),'unique_prompt':set(),'unique_decode':set(),'counts':collections.Counter()})
    for idx,(il,nu,ids) in enumerate(records):
        ntok=len(ids)//nu
        io=len(records) if False else idx
        d=per_layer[il]; d['recs']+=1
        if ntok>1:
            d['prompt_recs']+=1; d['unique_prompt'].update(ids); d['counts'].update(ids)
        else:
            d['decode_recs']+=1; d['unique_decode'].update(ids); d['counts'].update(ids)
        d['unique_all'].update(ids)
    print('per-layer summary:')
    print('layer recs prompt decode uniq_all uniq_prompt uniq_decode')
    for il in sorted(per_layer):
        d=per_layer[il]
        print(il,d['recs'],d['prompt_recs'],d['decode_recs'],len(d['unique_all']),len(d['unique_prompt']),len(d['unique_decode']))
    print('overall unique all',len(set().union(*(d['unique_all'] for d in per_layer.values()))),'max possible',n_layer*g['n_expert'])
    print('all-per-layer unique sum',sum(len(d['unique_all']) for d in per_layer.values()))
    # decode reuse stats per (il,e): request occurrences and gap in lookup records/tokens
    last={}; freq=collections.Counter(); gaps=collections.Counter(); reuse=0; occ=0
    # per layer sequence of uniq selections per decode record
    token_index=0
    for idx,(il,nu,ids) in enumerate(records):
        ntok=len(ids)//nu
        uniq=sorted(set(ids))
        for e in uniq:
            key=(il,e); freq[key]+=1; occ+=1
            if key in last:
                reuse+=1; gaps[token_index-last[key]]+=1
            last[key]=token_index
        if ntok==1: token_index+=1
        else: token_index+=0  # prompt doesn't count as decode token index? use record index below separately
    print('decode-unique occurrences',occ,'reuse events',reuse,'unique keys',len(freq))
    # frequency hist
    hist=collections.Counter(freq.values())
    print('freq hist top',sorted(hist.items())[:20],'max',max(freq.values()))
    # frequency by layer top counts
    for il in sorted(per_layer):
        vals=[freq[(il,e)] for e in per_layer[il]['unique_all']]
        print('freq layer',il,'selected_occ',sum(vals),'unique',len(vals),'max',max(vals),'mean',round(sum(vals)/len(vals),2))
    # simulate native
    sim=ClassLRU(g['layers'],g['n_expert'],nslots)
    hits=collections.Counter(); misses=collections.Counter(); ev_by_requester=collections.Counter(); evict_target_layer=collections.Counter(); cross=0; same=0
    tok_i=0
    for idx,(il,nu,ids) in enumerate(records):
        ntok=len(ids)//nu
        uniq=sorted(set(ids)); miss=[e for e in uniq if sim.slot_map[il][e]>=sim.n_slots]
        # we can compute evictions only inside plan; call and inspect
        res=sim.plan(il,ids,nu)
        if res is None: print('plan failed'); break
        m,ev=res
        # hits = uniq-m? per expert occur count? Native hit/miss counts distinct expert per lookup (uniq count)
        hits[il]+=len(uniq)-m; misses[il]+=m; ev_by_requester[il]+=len(ev)
        for oly,oe in ev:
            evict_target_layer[oly]+=1
            if oly==il: same+=1
            else: cross+=1
        tok_i+=ntok
    print('sim total hits',sum(hits.values()),'misses',sum(misses.values()),'hit_rate',round(sum(hits.values())/(sum(hits.values())+sum(misses.values()))*100,2),'evictions',same+cross,'same_layer',same,'cross_layer',cross)
    print('sim per layer: layer hits misses evict_caused')
    for il in sorted(hits):
        print(il,hits[il],misses[il],ev_by_requester[il])
    # hit/miss separated prompt vs decode by rerun
    sim2=ClassLRU(g['layers'],g['n_expert'],nslots)
    ph={'prompt':[0,0],'decode':[0,0]}
    for idx,(il,nu,ids) in enumerate(records):
        ntok=len(ids)//nu
        uniq=sorted(set(ids)); m_ev=sim2.plan(il,ids,nu); m=m_ev[0]
        p='prompt' if ntok>1 else 'decode'
        ph[p][0]+=len(uniq)-m; ph[p][1]+=m
    print('phase hits/misses',ph)

if __name__=='__main__': main()
