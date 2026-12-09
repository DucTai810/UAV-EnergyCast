"""Read public ZIP metadata/members with strict in-memory transfer bounds."""
import struct,zlib,binascii,hashlib
import httpx


def partial(url,start,end,limit):
    header=f'bytes={start}-{end}' if start is not None else f'bytes=-{end}'
    with httpx.Client(follow_redirects=True,timeout=45) as client:
        with client.stream('GET',url,headers={'Range':header}) as r:
            if r.status_code!=206:raise ValueError(f'Partial response required, got {r.status_code}')
            data=bytearray()
            for chunk in r.iter_bytes():
                if len(data)+len(chunk)>limit:raise ValueError('Bounded transfer exceeded')
                data.extend(chunk)
            return bytes(data),r.headers.get('content-range')


def directory(url):
    tail,cr=partial(url,None,65536,131072);i=tail.rfind(b'PK\x05\x06')
    if i<0:raise ValueError('Regular ZIP EOCD absent')
    e=struct.unpack_from('<4s4H2LH',tail,i);size,offset=e[5],e[6]
    if size>16*1024*1024 or offset==0xffffffff:raise ValueError('ZIP64/large directory requires a separate protocol')
    raw,_=partial(url,offset,offset+size-1,16*1024*1024);cursor=0;entries=[]
    while cursor<len(raw):
        if raw[cursor:cursor+4]!=b'PK\x01\x02':raise ValueError('Central directory signature')
        v=struct.unpack_from('<4s6H3L5H2L',raw,cursor)
        name=raw[cursor+46:cursor+46+v[10]].decode('utf-8' if v[3]&2048 else 'cp437')
        entries.append(dict(name=name,flags=v[3],method=v[4],crc=v[7],compressed_bytes=v[8],uncompressed_bytes=v[9],offset=v[16]))
        cursor+=46+v[10]+v[11]+v[12]
    return entries,dict(content_range=cr,directory_sha256=hashlib.sha256(raw).hexdigest(),tail_sha256=hashlib.sha256(tail).hexdigest())


def member(url,e,max_uncompressed=64*1024*1024):
    if e['flags']&1 or e['compressed_bytes']>32*1024*1024 or e['uncompressed_bytes']>max_uncompressed:raise ValueError('Encrypted/oversized member')
    head,_=partial(url,e['offset'],e['offset']+29,30)
    v=struct.unpack('<4s5H3L2H',head)
    if v[0]!=b'PK\x03\x04':raise ValueError('Local header')
    start=e['offset']+30+v[-2]+v[-1]
    compressed,_=partial(url,start,start+e['compressed_bytes']-1,32*1024*1024)
    if e['method']==8:
        decoder=zlib.decompressobj(-15);raw=decoder.decompress(compressed,max_uncompressed+1)
        if len(raw)>max_uncompressed or decoder.unconsumed_tail:raise ValueError('Decompression limit')
        raw+=decoder.flush()
    elif e['method']==0:raw=compressed
    else:raise ValueError('Unsupported ZIP compression')
    if len(raw)!=e['uncompressed_bytes'] or binascii.crc32(raw)&0xffffffff!=e['crc']:raise ValueError('Member length/CRC')
    return raw
