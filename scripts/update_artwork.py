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
def run():
    path=Path('artwork-index.bin');old=decode(path.read_bytes());rows={r[0]:r for r in old}
    meta=next(x for x in json.loads(get('https://api.scryfall.com/bulk-data'))['data'] if x['type']=='all_cards');date=meta['updated_at'][:10]
    assert date>=path.read_bytes()[22:32].decode()
    raw=get(meta.get('jsonl_download_uri') or meta['download_uri']);raw=gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw
    cards=json.loads(raw) if raw.lstrip().startswith(b'[') else (json.loads(l) for l in raw.splitlines() if l.strip())
    missing=[];pending=0;added=0;limit=int(os.environ.get('ARTWORK_BATCH','1500'))
    for c in cards:
        key=uuid.UUID(c['id']).bytes
        if key in rows:continue
        uri=c.get('image_uris',{}).get('normal') or next((f.get('image_uris',{}).get('normal') for f in c.get('card_faces',[]) if f.get('image_uris',{}).get('normal')),None)
        if not uri or c.get('image_status') in ('missing','placeholder'):
            missing.append(c['id']);continue
        if added>=limit:pending+=1;continue
        im=Image.open(io.BytesIO(get(uri))).convert('RGB');rows[key]=(key,fingerprint(im,False)+fingerprint(im,True),c['name'],c['set'],c['collector_number']);added+=1
    out=encode(list(rows.values()),date if not pending else path.read_bytes()[22:32].decode());assert decode(out)==list(rows.values());assert all(rows[r[0]]==r for r in old)
    Path('artwork-index-previous.bin').write_bytes(path.read_bytes());path.write_bytes(out)
    Path('artwork-index-status.json').write_text(json.dumps(dict(sourceDate=date,count=len(rows),added=added,pending=pending,unavailable=len(missing),unavailableIds=missing,coverage='partial' if pending or missing else 'available front images',sha256=__import__('hashlib').sha256(out).hexdigest()),indent=2))
if __name__=='__main__':run()
