// Streaming prefilter for native PLAI 1080p footage, converted to 960x540
// planar YUV444 after masking. No audio, no interleaved timestamps or labels.
// Candidate centres are in half-resolution pixels. Each line is one frame.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

constexpr int W=960,H=540,N=W*H;
using Frame = std::array<unsigned char,N*3>;
static Frame ring[4];
struct Blob {
    double quality,x,y;
    int a,b,u,v;
    bool operator<(const Blob &q) const {return quality>q.quality;}
};

static bool inside(int x,int y) {
    return x>=3 && x<W-3 && y>=3 && y<H-3 &&
        !(x<337 && y<153) && !(x>=623 && y<83) &&
        std::abs(x-474) < 192+0.85*y;
}

static std::vector<Blob> detect(const Frame &f,const Frame &old) {
    static std::array<unsigned char,N> mark{};
    std::vector<int> indices;
    // Cheap luma/chroma gates first. Score-coloured surfaces are blacked
    // out before downsampling and are excluded again here.
    for(int y=3;y<H-3;y++) {
        int left=std::max(3, int(474-193-.85*y)),right=W-3;
        if(y<153) left=std::max(left,337);
        if(y<83) right=623;
        for(int i=y*W+left;i<y*W+right;i++) {
            if(f[i]<84 || f[i+N]>125 || f[i+2*N]>157) continue;
            if(f[i]-old[i]<13 && old[i+N]-f[i+N]<10) continue;
            if(!inside(i%W,y))continue;
            mark[i]=1;
            indices.push_back(i);
        }
    }
    std::vector<Blob> hits;
    std::vector<int> todo;
    for(int i:indices) {
        if(!mark[i])continue;
        todo.clear();todo.push_back(i);mark[i]=0;
        int minx=W,miny=H,maxx=0,maxy=0,light=0,u=255,v=0,contrast=0;
        double xs=0,ys=0,total=0;
        for(size_t j=0;j<todo.size();j++) {
            int k=todo[j], x=k%W,y=k/W;
            for(int d:{-W-1,-W,-W+1,-1,1,W-1,W,W+1}) {
                if(mark[k+d]){mark[k+d]=0;todo.push_back(k+d);}
            }
            int dy=f[k]-old[k],du=old[k+N]-f[k+N];
            double w=std::max(1,dy+du+120-f[k+N]);
            xs+=(x+.5)*w;ys+=(y+.5)*w;total+=w;
            minx=std::min(minx,x);maxx=std::max(maxx,x);
            miny=std::min(miny,y);maxy=std::max(maxy,y);
            u=std::min(u,(int)f[k+N]);v+=f[k+2*N];
            light=std::max(light,(int)f[k]);contrast=std::max(contrast,dy+du);
        }
        int a=maxx-minx+1,b=maxy-miny+1;
        v/=todo.size();
        if(std::max(a,b)>26 || (u>118 && light<123) || contrast<17)continue;
        double q=light-1.9*u+.5*contrast-.65*std::abs(v-124)
                  -2*std::abs(a-b)-23*(todo.size()==1);
        hits.push_back({q,xs/total,ys/total,a,b,u,v});
    }
    std::sort(hits.begin(),hits.end());
    if(hits.size()>16) hits.resize(16);
    return hits;
}

int main() {
    for(int i=0;;++i) {
        auto &frame=ring[i%4];
        auto n=fread(frame.data(),1,frame.size(),stdin);
        if(!n && feof(stdin))return i?0:1;
        if(n!=frame.size())return 2;
        auto hits=detect(frame,ring[std::max(i-3,0)%4]);
        printf("%d",i);
        for(auto &p:hits)
            printf(" %.1f %.2f %.2f %d %d %d %d",p.quality,p.x,p.y,p.a,p.b,p.u,p.v);
        puts("");
    }
}
