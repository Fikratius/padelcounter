"""Read the public PadelTracker100 ZIP directory and bounded video prefixes.
Reject servers without HTTP Range; never fetch the 7.1 GB archive wholesale.
"""
import io,json,re,sys,time,urllib.request,zipfile,hashlib
from pathlib import Path
import cv2 as cv
from importlib.machinery import SourceFileLoader

URL='https://zenodo.org/records/14653706/files/padel-data-labels.zip?download=1'
class RangeFile(io.RawIOBase):
    def __init__(self,url,limit=160*1024**2):
        self.url=url;self.pos=0;self.size=0;self.limit=limit;self.transferred=0;self.cache={};self.block=4*1024**2
        req=urllib.request.Request(url,headers={'Range':'bytes=0-0','User-Agent':'SWOOSH-research-benchmark/1.0'})
        with urllib.request.urlopen(req,timeout=12) as res:
            m=re.fullmatch(r'bytes 0-0/(\d+)',res.headers.get('Content-Range',''))
            if res.status!=206 or not m:raise ValueError('server did not honor byte range')
            self.size=int(m[1]);res.read(2);self.transferred=1
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=(offset if whence==0 else self.pos+offset if whence==1 else self.size+offset)
        if self.pos<0:raise ValueError('negative offset')
        return self.pos
    def fetch(self,k):
        if k in self.cache:return self.cache[k]
        lo=k*self.block;hi=min(self.size,lo+self.block)-1;length=hi-lo+1
        if self.transferred+length>self.limit:raise ValueError('range transfer budget exhausted')
        req=urllib.request.Request(self.url,headers={'Range':f'bytes={lo}-{hi}','User-Agent':'SWOOSH-research-benchmark/1.0'})
        with urllib.request.urlopen(req,timeout=15) as res:
            if res.status!=206 or res.headers.get('Content-Range','')!=f'bytes {lo}-{hi}/{self.size}':raise ValueError('unexpected byte range')
            b=res.read(length+1)
        if len(b)!=length:raise ValueError('truncated range')
        self.transferred+=length
        if len(self.cache)>=8:self.cache.pop(next(iter(self.cache)))
        self.cache[k]=b;return b
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,max(0,self.size-self.pos))
        if n>self.limit:raise ValueError('read budget exceeded')
        out=bytearray()
        while n:
            k,off=divmod(self.pos,self.block);b=self.fetch(k);part=b[off:off+n]
            if not part:raise ValueError('empty range')
            out.extend(part);self.pos+=len(part);n-=len(part)
        return bytes(out)
def main(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    result={'url':URL,'status':'not_started','sources':[],'limitations':['Only bounded prefixes, not full matches','No calibration or verified 3D; no full scoring test','Video labels are not injected into predictions']}
    try:
        f=RangeFile(URL)
        with zipfile.ZipFile(f) as z:
            infos=z.infolist();videos=[i for i in infos if i.filename.lower().endswith(('.mp4','.mov','.mkv')) and not i.filename.startswith('__MACOSX/')]
            result['archiveMembers']=len(infos);result['videoMembers']=[{'name':i.filename,'bytes':i.file_size,'method':i.compress_type} for i in videos]
            result['annotationMembers']=[i.filename for i in infos if i.filename.lower().endswith(('.json','.csv'))][:100]
            probe=SourceFileLoader('video_probe',str(Path(__file__).with_name('external-video-probe.py'))).load_module()
            for gender,tag in [('f','finalf'),('m','finalm')]:
                rows=[i for i in videos if tag in i.filename.lower()]
                if not rows:
                    result['sources'].append({'id':'wpt-2022-final-'+gender,'status':'not_found_in_archive'});continue
                i=min(rows,key=lambda a:a.file_size);temp=out/'prefix.tmp.mp4'
                row={'id':'wpt-2022-final-'+gender,'member':i.filename,'fullSize':i.file_size}
                try:
                    cap=40*1024**2
                    with z.open(i) as member, temp.open('wb') as dst:
                        data=member.read(min(i.file_size,cap));dst.write(data)
                    row['prefixBytes']=len(data);row['prefixSha256']=hashlib.sha256(data).hexdigest()
                    # MP4 with metadata at end cannot be decoded from a compressed prefix.
                    # For stored ZIP members only, obtain tail metadata without downloading middle.
                    if i.compress_type==zipfile.ZIP_STORED and i.file_size>cap:
                        with z.open(i) as member:
                            tail_len=min(8*1024**2,i.file_size-cap)
                            # ZipExtFile.seek can stream through the whole member; direct stored offset.
                            f.seek(i.header_offset);head=f.read(30)
                            import struct
                            name_len,extra_len=struct.unpack_from('<HH',head,26)
                            data_offset=i.header_offset+30+name_len+extra_len
                            f.seek(data_offset+i.file_size-tail_len);tail=f.read(tail_len)
                        with temp.open('r+b') as dst:dst.seek(i.file_size-tail_len);dst.write(tail)
                        row['tailBytes']=len(tail)
                    r=probe.inspect(temp,limit=300)
                    framepath=out/(row['id']+'-2d.json')
                    framepath.write_text(json.dumps({'id':row['id'],'frames':r.pop('frames'),'calibration':None,'status':'unvalidated_pixels'}))
                    row.update(r)
                except Exception as e:row.update(status='blocked',reason=str(e))
                finally:temp.unlink(missing_ok=True)
                result['sources'].append(row)
        result['transferredBytes']=f.transferred;result['status']='archive_inspected'
    except Exception as e:result.update(status='blocked',reason=str(e))
    (out/'wpt-prefix-report.json').write_text(json.dumps(result,indent=2))
    print('WPT_PREFIX '+json.dumps(result))
if __name__=='__main__':main(sys.argv[1])
