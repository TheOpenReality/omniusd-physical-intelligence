// Small CPU reference for the reset frame of the fixed 640 x 480 head camera.
// Each input vertex is projected to u, v and inverse depth. Sample pixel centers.
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void front(double *depth, const double *p, const int32_t *f, int n) {
    for (int i = 0; i < n; ++i) {
        const double *a=p+3*f[3*i], *b=p+3*f[3*i+1], *c=p+3*f[3*i+2];
        if (a[2] <= 0 || b[2] <= 0 || c[2] <= 0) continue;
        int x0=std::max(0,(int)std::ceil(std::min({a[0],b[0],c[0]})));
        int x1=std::min(639,(int)std::floor(std::max({a[0],b[0],c[0]})));
        if (x1 < x0) continue;
        int y0=std::max(0,(int)std::ceil(std::min({a[1],b[1],c[1]})));
        int y1=std::min(479,(int)std::floor(std::max({a[1],b[1],c[1]})));
        if (y1 < y0) continue;
        double bx=b[0]-a[0], by=b[1]-a[1], cx=c[0]-a[0], cy=c[1]-a[1];
        double det=bx*cy-by*cx;
        if (std::abs(det)<1.e-10) continue;
        for (int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++) {
            double s=((x-a[0])*cy-(y-a[1])*cx)/det;
            double t=(bx*(y-a[1])-by*(x-a[0]))/det;
            if (s<0 || t<0 || s+t>1) continue;
            auto &d=depth[640*y+x];
            d=std::max(d,(1-s-t)*a[2]+s*b[2]+t*c[2]);
        }
    }
}
