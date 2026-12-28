// Moving compact highlights on masked 960 x 540 planar YUV444 video.
// A simultaneous increase relative to both temporal neighbours reduces
// ghosts from shoes and court lines. Motion blur can erase all chroma.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

constexpr int W=960, H=540, N=W*H, R=3;
using Image=std::array<unsigned char,3*N>;
static Image ring[2*R+1];
static std::array<unsigned char,N> mask, change;
struct Hit {
    double score,x,y;
    int width,height,n,peak,u,v,contrast,ringMean,noise,colour,fall;
};

static void detect(int index,const Image &a,const Image &b,const Image &c) {
    std::vector<int> selected;
    // The ball may be only one or two luminance samples wide at the back.
    for(int y=2;y<H-2;y++) {
        int width=std::min(487,211+int(.9*y));
        int lo=std::max(y<153?337:2,474-width);
        int hi=std::min(y<83?623:W-2,475+width);
        for(int k=W*y+lo;k<W*y+hi;k++) {
            int motion=b[k]-std::max(a[k],c[k]);
            change[k]=std::min(255,std::abs(b[k]-a[k])+std::abs(b[k]-c[k]));
            if(b[k]<79 || motion<14 || b[k+N]>146 || b[k+2*N]>183)continue;
            selected.push_back(k);
            mask[k]=1;
        }
    }
    std::vector<int> pix;
    std::vector<Hit> spots;
    for(int k:selected) {
        if(!mask[k])continue;
        mask[k]=0;
        pix.clear();
        pix.push_back(k);
        int x0=W,y0=H,x1=0,y1=0,peak=0,u=255,v=0,contrast=0,colour=-255,fall=-255;
        double vx=0,vy=0,w=0;
        for(size_t m=0;m<pix.size();m++) {
            int i=pix[m],x=i%W,y=i/W;
            for(int d:{-W-1,-W,-W+1,-1,1,W-1,W,W+1}) {
                if(mask[i+d]) {mask[i+d]=0;pix.push_back(i+d);}
            }
            int dy=b[i]-std::max(a[i],c[i]);
            int du=std::min(a[i+N],c[i+N])-b[i+N];
            double weight=dy+std::max(0,du);
            vx+=x*weight; vy+=y*weight; w+=weight;
            peak=std::max(peak,int(b[i]));
            u=std::min(u,int(b[i+N])); v+=b[i+2*N];
            colour=std::max(colour,du);
            fall=std::max(fall,b[i]-std::min(a[i],c[i]));
            contrast=std::max(contrast,dy);
            x0=std::min(x,x0); x1=std::max(x,x1);
            y0=std::min(y,y0); y1=std::max(y,y1);
        }
        int sx=x1-x0+1,sy=y1-y0+1,n=int(pix.size());
        if(std::max(sx,sy)>28 || contrast<22 || peak<89)continue;
        v/=n;
        double x=vx/w,y=vy/w;
        int border=0,noise=0,ct=0;
        for(int j=std::max(0,y0-4);j<=std::min(H-1,y1+4);j++)
            for(int i=std::max(0,x0-4);i<=std::min(W-1,x1+4);i++) {
                if(i>=x0-1 && i<=x1+1 && j>=y0-1 && j<=y1+1) continue;
                border+=b[j*W+i];
                noise+=change[j*W+i]>54;
                ct++;
            }
        noise=100*noise/ct;
        border/=ct;
        double score=contrast+.45*(peak-border)-noise-2*std::abs(sx-sy)
                     +1.3*std::max(0,119-u)+.45*colour-20*(n==1);
        spots.push_back({score,x,y,sx,sy,n,peak,u,v,contrast,border,noise,colour,fall});
    }
    std::stable_sort(spots.begin(),spots.end(),[](Hit a,Hit b){return a.score>b.score;});
    if(spots.size()>18)spots.resize(18);
    std::printf("%d",index);
    for(auto &p:spots)
        std::printf(" %.1f %.2f %.2f %d %d %d %d %d %d %d %d %d %d %d",
                    p.score,p.x,p.y,p.width,p.height,p.n,p.peak,p.u,p.v,
                    p.contrast,p.ringMean,p.noise,p.colour,p.fall);
    std::puts("");
}

int main() {
    int n=0;
    for(;;n++) {
        auto &img=ring[n%7];
        size_t amount=std::fread(img.data(),1,img.size(),stdin);
        if(!amount && std::feof(stdin))break;
        if(amount!=img.size())return 2;
        if(n<R)continue;
        if(n<2*R)std::printf("%d\n",n-R);
        else detect(n-R,ring[(n-2*R)%7],ring[(n-R)%7],img);
    }
    // No future samples are fabricated at the right edge.
    for(int j=std::max(0,n-R);j<n;j++)std::printf("%d\n",j);
    return n && !std::ferror(stdout)?0:1;
}
