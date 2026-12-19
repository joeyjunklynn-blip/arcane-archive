import io,json,struct,uuid,time,urllib.request,os,datetime,gzip
from pathlib import Path
import numpy as np
from PIL import Image
H={'User-Agent':'ArcaneArchiveArtwork/1.0 (personal card scanner)','Accept':'application/json'}
def get(url):
    for i in range(4):
        try:
            time.sleep(.12)
            with urllib.request.urlopen(urllib.request.Request(url,headers=H),timeout=90) as r:return r.read()
        except Exception:
            if i==3:raise
            time.sleep(2**i)
def decode(b):
    assert b[:22]==b'CBIX\x01\x00'+b'py-v1'.ljust(16,b'\0')
    n=struct.unpack_from('<I',b,32)[0];p=36+32*n;cols=[]
    for _ in range(3):
        k=struct.unpack_from('<I',b,p)[0];p+=4;cols.append(b[p:p+k].decode().split('\n'));p+=k
    assert p==len(b) and all(len(c)==n for c in cols)
    return [(b[36+16*i:52+16*i],b[36+16*n+16*i:52+16*n+16*i],*(c[i] for c in cols)) for i in range(n)]
def encode(rows,date):
    return b'CBIX\x01\x00'+b'py-v1'.ljust(16,b'\0')+date.encode()+struct.pack('<I',len(rows))+b''.join(r[0] for r in rows)+b''.join(r[1] for r in rows)+b''.join(struct.pack('<I',len(s))+s for s in ('\n'.join(r[i] for r in rows).encode() for i in (2,3,4)))
def weights(n):
    a=np.arange(64)[:,None]*n/64;b=np.arange(n)[None,:];return np.maximum(0,np.minimum(a+n/64,b+1)-np.maximum(a,b))/(n/64)
B=np.cos(np.pi*np.arange(8)[:,None]*(np.arange(64)+.5)/64)*np.sqrt(np.array([1]+[2]*7)[:,None]/64)
def fingerprint(im,art):
    w,h=im.size
    if art:im=im.crop((int(w*.09),int(h*.11),int(w*.91),int(h*.56)))
    a=np.asarray(im.convert('RGB'),dtype=float)@np.array([.299,.587,.114]);h,w=a.shape
    c=(B@weights(h)@a@weights(w).T@B.T).ravel();bits=c>np.sort(c[1:])[31];return np.packbits(bits,bitorder='little').tobytes()
def front_image(c):
    if c.get('image_status') in ('missing','placeholder'):
        return None
    return c.get('image_uris',{}).get('normal') or next((f.get('image_uris',{}).get('normal') for f in c.get('card_faces',[]) if f.get('image_uris',{}).get('normal')),None)

def key(c): return uuid.UUID(c['id']).bytes
def identity(c): return c.get('oracle_id') or c.get('name')
def is_paper(c): return 'paper' in c.get('games',[]) and not c.get('digital',False)
def release_rank(c): return -int(c.get('released_at','0000-00-00').replace('-','') or 0)

def plan(cards, rows, retry_ids=()):
    # Each unrepresented playable paper identity first. Favor recent English
    # printings within the identity, but keep every printing eligible.
    covered={identity(c) for c in cards if key(c) in rows and is_paper(c)}
    names={c['name'] for c in cards if key(c) in rows and is_paper(c)}
    retry_ids=set(retry_ids)
    todo=[c for c in cards if key(c) not in rows and front_image(c)]
    def order(c):
        return (not is_paper(c),c.get('lang')!='en',release_rank(c),c['id'])
    todo.sort(key=order)
    first=[]; rest=[]; seen=set(covered)
    for c in todo:
        ident=identity(c)
        if is_paper(c) and (ident not in seen or c['name'] not in names):
            first.append(c);seen.add(ident);names.add(c['name'])
        else:rest.append(c)
    return first+rest

def coverage(cards, rows):
    paper=[c for c in cards if is_paper(c)]
    identities={identity(c):c['name'] for c in paper}
    present={identity(c) for c in paper if key(c) in rows}
    pending=[c for c in cards if key(c) not in rows and front_image(c)]
    unavailable=[c['id'] for c in cards if key(c) not in rows and not front_image(c)]
    return dict(pending=len(pending),unavailable=len(unavailable),
      unavailableIds=unavailable, paperPrintings=len(paper),
      indexedPaperPrintings=sum(key(c) in rows for c in paper),
      paperIdentities=len(identities),indexedPaperIdentities=len(present),
      paperNames=len({c['name'] for c in paper}),indexedPaperNames=len({c['name'] for c in paper if key(c) in rows}),
      missingPaperNames=sorted({c['name'] for c in paper}-{c['name'] for c in paper if key(c) in rows}),
      missingPaperIdentityNames=sorted(identities[i] for i in identities.keys()-present),
      paperIdentityCoverageComplete=present==set(identities),
      frontPrintingCoverageComplete=not pending and not unavailable)

def update_rows(cards,rows,limit,fetch=get,retry_ids=()):
    errors=[];added=0
    ordered=plan(cards,rows,retry_ids)
    retry_ids=set(retry_ids)
    fresh=[c for c in ordered if c['id'] not in retry_ids]; retries=[c for c in ordered if c['id'] in retry_ids]
    retry_budget=min(len(retries),max(1,limit//10)) if limit>1 or not fresh else 0
    chosen=fresh[:limit-retry_budget]+retries[:retry_budget]
    chosen+=retries[retry_budget:retry_budget+max(0,limit-len(chosen))]
    for c in chosen:
        try:
            im=Image.open(io.BytesIO(fetch(front_image(c)))).convert('RGB')
            if min(im.size)<64:raise ValueError('Reference image too small')
            rows[key(c)]=(key(c),fingerprint(im,False)+fingerprint(im,True),c['name'],c['set'],c['collector_number'])
            added+=1
        except Exception as e:
            errors.append({'id':c['id'],'reason':str(e)[:160]})
    return added,errors

def run():
    path=Path('artwork-index.bin');previous=path.read_bytes();old=decode(previous);rows={r[0]:r for r in old}
    meta=next(x for x in json.loads(get('https://api.scryfall.com/bulk-data'))['data'] if x['type']=='all_cards');date=meta['updated_at'][:10]
    assert date>=previous[22:32].decode()
    raw=get(meta.get('jsonl_download_uri') or meta['download_uri']);raw=gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw
    cards=json.loads(raw) if raw.lstrip().startswith(b'[') else list(json.loads(l) for l in raw.splitlines() if l.strip())
    limit=max(1,int(os.environ.get('ARTWORK_BATCH','1500')))
    try: retry_ids=json.loads(Path('artwork-index-status.json').read_text()).get('retryIds',[])
    except (OSError,ValueError): retry_ids=[]
    added,errors=update_rows(cards,rows,limit,retry_ids=retry_ids)
    still_missing={c['id'] for c in cards if key(c) not in rows and front_image(c)}
    retry_ids=sorted((set(retry_ids)|{e['id'] for e in errors})&still_missing)
    stats=coverage(cards,rows)
    out=encode(list(rows.values()),date if not stats['pending'] else previous[22:32].decode())
    assert decode(out)==list(rows.values());assert all(rows[r[0]]==r for r in old)
    # Build and validate before publication. GitHub publishes all three files in one commit.
    status=dict(sourceDate=date,count=len(rows),added=added,failedThisRun=len(errors),failureExamples=errors[:50],retryIds=retry_ids,
       coverage='partial' if stats['pending'] or stats['unavailable'] else 'available front images',
       sha256=__import__('hashlib').sha256(out).hexdigest(),**stats)
    if added:
        Path('artwork-index-previous.bin').write_bytes(previous)
        path.write_bytes(out)
    else:
        # No new images: do not replace the last working index or previous fallback.
        status['sha256']=__import__('hashlib').sha256(previous).hexdigest()
    Path('artwork-index-status.json').write_text(json.dumps(status,indent=2))
if __name__=='__main__':run()
