#!/usr/bin/env python3
"""List (2 args) or extract one member (4 args) of a remote zip via HTTP range requests.
Usage: remote_zip.py <https url> <size> [<member> <out>]"""
import sys, io, zipfile, urllib.request
URL=sys.argv[1]
if not URL.startswith('https://'):
    sys.exit('only https URLs are supported')
class R(io.RawIOBase):
    def __init__(s):
        s.size=int(sys.argv[2]); s.pos=0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s,o,w=0):
        s.pos = o if w==0 else (s.pos+o if w==1 else s.size+o); return s.pos
    def read(s,n=-1):
        if n<0: n=s.size-s.pos
        if n==0 or s.pos>=s.size: return b''
        e=min(s.pos+n,s.size)-1
        req=urllib.request.Request(URL,headers={'User-Agent':'Mozilla/5.0','Range':f'bytes={s.pos}-{e}'})
        d=urllib.request.urlopen(req).read()  # nosec B310 - https checked above
        s.pos+=len(d)
        return d
    def readinto(s,b):
        d=s.read(len(b)); b[:len(d)]=d; return len(d)
z=zipfile.ZipFile(io.BufferedReader(R(),buffer_size=8<<20))
if len(sys.argv)<4:
    for i in z.infolist(): print(i.filename,i.file_size,i.compress_type)
else:
    with z.open(sys.argv[3]) as f, open(sys.argv[4],'wb') as o:
        while True:
            b=f.read(16<<20)
            if not b: break
            o.write(b)
