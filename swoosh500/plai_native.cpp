// Native resolution spot proposals from the masked 720x360 rear crop only.
// Each record is a measured component. No extrapolated or filled centres.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

constexpr int W=720, H=360, N=W*H, R=3;
using Frame=std::array<unsigned char,N+N/2>;
static Frame ring[2*R+1];
static std::array<unsigned char,N> diff;
struct Spot {
    double score,x,y;
    int w,h,count,peak,blue,red,contrast,colour,background,noise,dominance,area,near,hoop;
};

static int chroma(int i) {
    return N + i/W/2*(W/2) + (i%W)/2;
}

static void measure(int t,const Frame &a,const Frame &b,const Frame &c) {
    std::vector<int> cells;
    for (int y=4;y<H-4;++y) {
        int l=(y<308?76:4), r=(y<166?644:W-4);
        for (int i=W*y+l;i<W*y+r;++i) {
            int d=b[i]-std::max(a[i],c[i]);
            if (b[i]<59 || d<9) continue;
            diff[i]=d;
            cells.push_back(i);
        }
    }
    std::vector<Spot> spots;
    std::vector<int> todo;
    for (int i:cells) {
        if (!diff[i]) continue;
        todo.clear();todo.push_back(i);diff[i]=0;
        int x0=W,x1=0,y0=H,y1=0,peak=0,contrast=0,blue=255,red=0,colour=-255,area=0;
        double sx=0,sy=0,weight=0;
        for (size_t j=0;j<todo.size();++j) {
            int k=todo[j];
            for (int d:{-W-1,-W,-W+1,-1,1,W-1,W,W+1}) {
                if (diff[k+d]) {
                    diff[k+d]=0;
                    todo.push_back(k+d);
                }
            }
            int x=k%W,y=k/W,uv=chroma(k);
            x0=std::min(x0,x);x1=std::max(x1,x);y0=std::min(y0,y);y1=std::max(y1,y);
            int m=b[k]-std::max(a[k],c[k]);
            int u=std::min(a[uv],c[uv])-b[uv];
            double v=m+std::max(0,u);
            weight+=v;sx+=v*x;sy+=v*y;
            peak=std::max(peak,int(b[k]));
            contrast=std::max(contrast,m);
            blue=std::min(blue,int(b[uv]));
            red+=b[uv+N/4];
            colour=std::max(colour,u);
            area+=m>24;
        }
        int width=x1-x0+1,height=y1-y0+1,n=int(todo.size());
        if (std::max(width,height)>27 || contrast<15 || peak<68) continue;
        int background=0,noise=0,count=0,high=0,dynamic=0,hoop=0;
        for (int y=y0-4;y<=y1+4;++y) for (int x=x0-4;x<=x1+4;++x) {
            if (x>=x0-1 && x<=x1+1 && y>=y0-1 && y<=y1+1) continue;
            int k=W*y+x;
            background+=b[k];
            noise+=std::abs(a[k]-c[k])>23;
            dynamic+=std::abs(b[k]-a[k])+std::abs(b[k]-c[k])>48;
            hoop+=b[k]>peak-8;
            high=std::max(high,b[k]-std::max(a[k],c[k]));
            ++count;
        }
        background/=count;noise=100*noise/count;dynamic=100*dynamic/count;hoop=100*hoop/count;
        double score=contrast+.7*(peak-background)+.5*colour+std::max(0,119-blue)
                     -.65*noise-.4*dynamic-.6*hoop-2*std::abs(width-height)-12*(n==1);
        spots.push_back({score,sx/weight,sy/weight,width,height,n,peak,blue,red/n,
                         contrast,colour,background,noise,contrast-high,area,dynamic,hoop});
    }
    std::stable_sort(spots.begin(),spots.end(),[](Spot a, Spot b){return a.score>b.score;});
    if (spots.size()>12) spots.resize(12);
    std::printf("%d",t);
    for (auto &s:spots)
        std::printf(" %.2f %.2f %.2f %d %d %d %d %d %d %d %d %d %d %d %d %d %d",
                    s.score,s.x,s.y,s.w,s.h,s.count,s.peak,s.blue,s.red,s.contrast,s.colour,
                    s.background,s.noise,s.dominance,s.area,s.near,s.hoop);
    std::puts("");
}

int main() {
    int n=0;
    for (;;++n) {
        auto &frame=ring[n%7];
        size_t got=std::fread(frame.data(),1,frame.size(),stdin);
        if (!got && std::feof(stdin)) break;
        if (got!=frame.size()) return 2;
        if (n<R) continue;
        if (n<2*R) std::printf("%d\n",n-R);
        else measure(n-R,ring[(n-2*R)%7],ring[(n-R)%7],frame);
    }
    for (int i=std::max(0,n-R);i<n;i++) std::printf("%d\n",i);
    return n && !std::ferror(stdout) ? 0 : 1;
}
