// Translucent living cells: volumetric interior, thin membranes integrated analytically, depth of field.
typedef float<3> f3;
static inline float dot(f3 a, f3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline f3 mk(float x, float y, float z) { f3 r = {x, y, z}; return r; }
static inline f3 norm(f3 a) { return a * rsqrt(dot(a, a) + 1e-20f); }
static inline float sat(float x) { return clamp(x, 0.0f, 1.0f); }
static inline float ss(float a, float b, float x) { float t = sat((x - a) / (b - a)); return t*t*(3 - 2*t); }
static inline float fmix(float a, float b, float t) { return a + (b - a)*t; }
static inline f3 mix3(f3 a, f3 b, float t) { return a + (b - a)*t; }
static inline float frac_(float x) { return x - floor(x); }
static inline float hash(unsigned int x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return (x >> 8) * 5.9604645e-8f; }
static inline float tanhf(float x) { x = clamp(x, -4.0f, 4.0f); float x2 = x*x; return clamp(x*(27 + x2)/(27 + 9*x2), -1.0f, 1.0f); }
// mean density of a unit-integral shell (sech^2 profile, width s) along a segment where the distance runs a -> b
static inline float shell(float a, float b, float s) { float d = b - a; float ta = tanhf(a/s), tb = tanhf(b/s); if (abs(d) < .02f*s) return (1 - ta*ta)/(2*s); return (tb - ta)/(2*d); }
#pragma ignore warning(perf)
static inline float vol(const uniform float * uniform V, uniform int c, f3 p) {
    const uniform int N = 128; p = p*N; float fx = floor(p.x), fy = floor(p.y), fz = floor(p.z); int ix = (int)fx, iy = (int)fy, iz = (int)fz; float u = p.x - fx, v = p.y - fy, w = p.z - fz;
    int x0 = ix & 127; int x1 = (ix + 1) & 127; int y0 = iy & 127; int y1 = (iy + 1) & 127; int z0 = iz & 127; int z1 = (iz + 1) & 127;
    #define V_(a,b,d) V[(((d)*N + (b))*N + (a))*4 + c]
    float a = fmix(fmix(V_(x0,y0,z0), V_(x1,y0,z0), u), fmix(V_(x0,y1,z0), V_(x1,y1,z0), u), v), b = fmix(fmix(V_(x0,y0,z1), V_(x1,y0,z1), u), fmix(V_(x0,y1,z1), V_(x1,y1,z1), u), v);
    return fmix(a, b, w);
}
// organelle volume in cell-local space [-1.06,1.06]^3: x mitochondria distance, y vesicle distance, z reticulum, w granules
struct Org { float m, v, e, g; };
#pragma ignore warning(perf)
static Org organ(const uniform float * uniform T, f3 q) {
    const uniform int N = 128; Org o; f3 p = (q*(1.0f/2.12f) + .5f)*(N - 1); p.x = clamp(p.x, 0.0f, N - 1.01f); p.y = clamp(p.y, 0.0f, N - 1.01f); p.z = clamp(p.z, 0.0f, N - 1.01f);
    int x = (int)p.x, y = (int)p.y, z = (int)p.z; float u = p.x - x, v = p.y - y, w = p.z - z; int b = ((z*N + y)*N + x)*4; const uniform int X = 4, Y = N*4, Z = N*N*4; float r[4];
    for (uniform int c = 0; c < 4; c++) r[c] = fmix(fmix(fmix(T[b+c], T[b+X+c], u), fmix(T[b+Y+c], T[b+X+Y+c], u), v), fmix(fmix(T[b+Z+c], T[b+X+Z+c], u), fmix(T[b+Y+Z+c], T[b+X+Y+Z+c], u), v), w);
    o.m = r[0]; o.v = r[1]; o.e = r[2]; o.g = r[3]; return o;
}
struct Scene { const uniform float * uniform C; int n; const uniform int * uniform G; int GN, K; float gm, gs; float k; const uniform float * uniform V; const uniform float * uniform T; const uniform float * uniform LG; int LN; float lm, ls; float bumpA, bumpF; float wallr; float hollow; };
struct Tis { float D, wall, sep; int id; float d1; f3 c; float r; };
#pragma ignore warning(perf)
static Tis tissue(uniform Scene &S, f3 p) {
    Tis o; float gx = clamp((p.x - S.gm)*S.gs, 0.0f, S.GN - 1.0f), gy = clamp((p.y - S.gm)*S.gs, 0.0f, S.GN - 1.0f), gz = clamp((p.z - S.gm)*S.gs, 0.0f, S.GN - 1.0f); int gi = (((int)gz*S.GN + (int)gy)*S.GN + (int)gx)*S.K;
    float acc = 0, b1 = 1e9, b2 = 1e9, mn = 1e9; int i1 = 0, i2 = 0; float ik = 1/S.k;
    for (uniform int q = 0; q < S.K; q++) {
        int id = S.G[gi + q]; if (id >= 0) { int b = id*16; float dx = p.x - S.C[b], dy = p.y - S.C[b+1], dz = p.z - S.C[b+2], r = S.C[b+3]; float d = sqrt(dx*dx + dy*dy + dz*dz) - r; float e = exp(clamp(-d*ik, -60.0f, 60.0f)); acc += e; mn = min(mn, d);
            if (d < b1) { b2 = b1; i2 = i1; b1 = d; i1 = id; } else if (d < b2) { b2 = d; i2 = id; } }
    }
    o.D = acc > 1e-20f ? -S.k*log(acc) : mn; o.id = i1; o.d1 = b1; o.wall = (b2 - b1)*.5f; int b = i1*16, e = i2*16; o.c = mk(S.C[b], S.C[b+1], S.C[b+2]); o.r = S.C[b+15];   // full radius; the surface uses C[3], which is smaller while two daughters overlap
    f3 c2 = mk(S.C[e], S.C[e+1], S.C[e+2]); f3 dc = c2 - o.c; o.sep = b2 < 1e8 ? sqrt(dot(dc, dc))/(o.r + S.C[e+15]) : 0; return o;
}
static inline float bump(uniform Scene &S, f3 p) { return (vol(S.V, 0, p*S.bumpF) - .5f)*S.bumpA; }
static f3 envir(f3 d, f3 L, f3 Kc) {                           // dark-field stage: glow around the lamp, deep blue elsewhere
    float u = sat(d.y*.5f + .5f), m = sat(dot(d, L)*.5f + .5f); float g = pow(m, 7.0f), g2 = pow(m, 46.0f);
    return mk(.0010f, .0048f, .0115f) + mk(.0022f, .0185f, .034f)*(u*u) + mk(.014f, .092f, .125f)*g + mk(.20f, .40f, .44f)*g2;
}
static inline float hg(float c, float g) { float q = 1 + g*g - 2*g*c; return (1 - g*g)/(12.566f*q*sqrt(q)); }
#pragma ignore warning(perf)
static float lightAt(uniform Scene &S, f3 p) {
    uniform int N = S.LN; float x = clamp((p.x - S.lm)*S.ls, 0.0f, N - 1.01f), y = clamp((p.y - S.lm)*S.ls, 0.0f, N - 1.01f), z = clamp((p.z - S.lm)*S.ls, 0.0f, N - 1.01f); int i = (int)x, j = (int)y, k = (int)z; float u = x - i, v = y - j, w = z - k; int b = (k*N + j)*N + i;
    return fmix(fmix(fmix(S.LG[b], S.LG[b+1], u), fmix(S.LG[b+N], S.LG[b+N+1], u), v), fmix(fmix(S.LG[b+N*N], S.LG[b+N*N+1], u), fmix(S.LG[b+N*N+N], S.LG[b+N*N+N+1], u), v), w);
}
// optical thickness towards the lamp, coarse
export void bake_light(uniform float out[], uniform int N, uniform int y0, uniform int y1, uniform float lm, uniform float lstep, const uniform float C[], uniform int n, const uniform int G[], uniform int GN, uniform int K, uniform float gm, uniform float gs, uniform float k, const uniform float L_[3], uniform float dens, uniform float hollow) {
    uniform Scene S; S.C = C; S.n = n; S.G = G; S.GN = GN; S.K = K; S.gm = gm; S.gs = gs; S.k = k; f3 L = mk(L_[0], L_[1], L_[2]);
    for (uniform int z = y0; z < y1; z++) foreach (y = 0 ... N, x = 0 ... N) {
        f3 p = mk(lm + x*lstep, lm + y*lstep, lm + z*lstep); float tau = 0, st = .05f; float t = st*.5f;
        for (uniform int q = 0; q < 22; q++) { f3 a = p + L*t; Tis h = tissue(S, a); float inn = ss(.02f, -.06f*h.r - .02f, h.D); tau += inn*st*dens*(1 + 2.2f*ss(.50f, .36f, (h.d1 + S.C[h.id*16+3])/h.r)); t += st; st *= 1.09f; }
        out[(z*N + y)*N + x] = tau;
    }
}
struct Lum { f3 L; f3 Kc; f3 fill; };
static f3 lit(uniform Lum &U, f3 alb, float tau, float ph, float up) { f3 T = mk(exp(-tau*.42f), exp(-tau*1.05f), exp(-tau*1.95f)); return alb*(U.Kc*(T*(.90f*ph) + mk(.10f, .07f, .05f)) + U.fill*(.30f + .70f*up)*(.45f + .55f*exp(-tau*.6f))); }

// the hero organism (one or many cells)
static void hero(uniform Scene &S, uniform Lum &U, f3 o, f3 d, float t0, float t1, float jit, f3 &col, f3 &Tr) {
    float t = t0; f3 dd = d; f3 p = o + d*t; Tis a = tissue(S, p); a.D += bump(S, p); float mu = dot(d, (varying f3)U.L); float ph = .80f*hg(mu, .55f) + .20f*hg(mu, -.1f); ph *= 12.566f; int crossings = 0; bool first = true; unsigned int rn = (unsigned int)(jit*16777215.0f)*2654435761;
    for (uniform int i = 0; i < 230; i++) {
        if (t > t1 || Tr.y < .03f) break;
        float rs = a.r; float gap = a.D;
        if (gap > .010f*rs) { t += max(gap*.88f, .006f*rs); f3 np = o + dd*t; Tis b = tissue(S, np); b.D += bump(S, np); 
            if (b.D <= .010f*rs && crossings < 3) {               // wet surface: highlight and environment reflection
                float e = .006f*max(rs, .25f); f3 n = norm(mk(tissue(S, np + mk(e,0,0)).D + bump(S, np + mk(e,0,0)) - b.D, tissue(S, np + mk(0,e,0)).D + bump(S, np + mk(0,e,0)) - b.D, tissue(S, np + mk(0,0,e)).D + bump(S, np + mk(0,0,e)) - b.D));
                float c = sat(-dot(n, dd)); float F = .020f + .98f*pow(1 - c, 5.0f); F = min(F, .55f); f3 r = dd - n*(2*dot(dd, n)); f3 ev = envir(r, U.L, U.Kc);
                f3 h = norm((varying f3)U.L - dd); float nh = sat(dot(n, h)); float sp = pow(nh, 260.0f)*20 + pow(nh, 40.0f)*1.2f; f3 L2 = norm(mk(-.55f, .75f, -.45f)); float n2 = sat(dot(n, norm(L2 - dd))); sp = sp*.055f; float sq = pow(n2, 420.0f)*.9f;
                col = col + Tr*(ev*F*1.6f + U.Kc*sp*.6f + mk(.55f, .85f, 1.0f)*sq*.22f); Tr = Tr*(1 - F*.8f); crossings++;
                float eta = 1/1.055f; float ci = c; float k2 = 1 - eta*eta*(1 - ci*ci); dd = norm(dd*eta + n*(eta*ci - sqrt(max(k2, 0.0f)))); }
            a = b; p = np; continue; }
        rn = rn*1664525 + 1013904223; float rj = (rn >> 8)*5.9604645e-8f; float ds = (.036f*rs + .011f*sat(1.35f - rs)) * (.62f + .76f*rj); first = false; f3 np = o + dd*0; np = p + dd*ds; Tis b = tissue(S, np); b.D += bump(S, np);
        f3 m = (p + np)*.5f; Tis h = a; f3 q = (m - h.c)*(1/h.r); int bi = h.id*16;
        #pragma ignore warning(perf)
        f3 nc = mk(S.C[bi+8], S.C[bi+9], S.C[bi+10]);
        #pragma ignore warning(perf)
        float nr = S.C[bi+11], cond = S.C[bi+12], sd = S.C[bi+13], hue = S.C[bi+14];
        #pragma ignore warning(perf)
        float ca = S.C[bi+4], sa = S.C[bi+5], cb = S.C[bi+6], sb = S.C[bi+7];
        f3 qr = mk(q.x*ca - q.z*sa, q.y, q.x*sa + q.z*ca); qr = mk(qr.x, qr.y*cb - qr.z*sb, qr.y*sb + qr.z*cb);
        float in_ = ss(.0f, -.03f, a.D/rs);
        // --- components: extinction per unit length and scattering colour
        float tm = .115f*shell(a.D/rs, b.D/rs, .010f)*ds/rs; float mw = ss(.30f, .62f, a.sep); float tw = a.id == b.id ? .062f*mw*in_*shell(a.wall/rs, b.wall/rs, .011f)*ds/rs*2 : .062f*mw*in_*.5f;
        Org g = organ(S.T, qr); float wn = vol(S.V, 0, qr*.62f + sd); f3 qn = q - nc; float dn0 = sqrt(dot(qn, qn)) - nr - (wn - .5f)*.10f*nr; float dn = dn0;
        f3 qn1 = (np - h.c)*(1/h.r) - nc; float dnb = sqrt(dot(qn1, qn1)) - nr - (wn - .5f)*.10f*nr; f3 qn2 = (p - h.c)*(1/h.r) - nc; float dna = sqrt(dot(qn2, qn2)) - nr - (wn - .5f)*.10f*nr;
        float tn = .16f*(1 - cond)*in_*shell(dna, dnb, .013f)*ds/rs; float ni = ss(.015f, -.03f, dn);
        float chroma = vol(S.V, 2, qr*(1.5f + .9f*cond) + sd*1.7f), chr2 = vol(S.V, 3, qr*1.1f + sd); float nd = ni*(fmix(.55f, .20f, cond) + fmix(1.5f, 5.5f, cond)*ss(fmix(.50f, .56f, cond), fmix(.74f, .72f, cond), chroma*.62f + chr2*.38f)); f3 no = qn - mk(.30f, .12f, -.10f)*nr; float nuo = ss(.36f*nr, .25f*nr, sqrt(dot(no, no)))*(1 - cond);
        float outn = (1 - ni)*in_; float edge = ss(.0f, .11f, -a.D/rs)*ss(.0f, .06f, a.wall/rs + (1 - mw));
        float mi = ss(.012f, -.012f, g.m)*outn*edge, ve = ss(.010f, -.010f, g.v)*outn*edge, er = g.e*outn*edge, gr = ss(.60f, .86f, g.g)*outn*edge; float cy = .085f*in_;
        float un = ds/rs*1.0f; float t1_ = tm + tw, t2 = tn, t3 = nd*un*.62f, t4 = nuo*un*2.6f, t5 = mi*un*2.9f, t6 = ve*un*4.0f, t7 = er*un*.60f, t8 = (gr*1.15f + .07f*g.g*outn)*un, t9 = cy*un;
        float tt = t1_ + t2 + t3 + t4 + t5 + t6 + t7 + t8 + t9;
        if (tt > 1e-6f) {
            f3 cn = mix3(mk(.60f, .26f, 1.0f), mk(1.0f, .30f, .34f), hue); f3 c = mk(.72f, .93f, 1.0f)*t1_ + mk(.80f, .72f, 1.0f)*t2 + cn*t3 + mk(1.0f, .55f, .62f)*t4 + mk(1.0f, .40f, .10f)*t5 + mk(1.0f, .80f, .38f)*t6 + mk(.34f, .62f, .82f)*t7 + mk(.95f, .86f, .50f)*t8 + mk(.40f, .74f, .80f)*t9;
            float tau = lightAt(S, m); float limb = .72f + 2.3f*ss(-.09f, .0f, a.D/rs); f3 e = lit(U, c*(1/tt), tau, ph*limb, sat(.5f + .5f*q.y)); float al = 1 - exp(-tt); col = col + Tr*e*al; Tr = Tr*(1 - al*mk(.58f, .74f, .86f)); }
        a = b; p = np; t += ds;
    }
}
// small drifting microbes: capsules / spheres
static void microbe(const uniform float * uniform V, uniform Lum &U, f3 o, f3 d, f3 c, float r, f3 ax, float hl, float sd, f3 hue, float t0, float t1, float jit, f3 &col, f3 &Tr) {
    float st = (t1 - t0)/26; float t = t0 + st*jit; float mu = dot(d, (varying f3)U.L); float ph = (.80f*hg(mu, .55f) + .2f*hg(mu, -.1f))*12.566f; float pd = 1e9; float ir = 1/r; bool hit = false;
    for (uniform int i = 0; i < 27; i++) {
        f3 p = o + d*(t - st) - c; float a = clamp(dot(p, ax), -hl, hl); f3 q = p - ax*a; float D = (sqrt(dot(q, q)) - r)*ir; 
        if (i > 0) { float in_ = ss(.0f, -.10f, min(D, pd) + .03f); float sh = .085f*shell(pd, D, .040f)*st*ir; f3 l = p*ir*.38f + sd;
            if (in_ > 0 || sh > .001f) { float n = in_ > 0 ? vol(V, 2, l) : 0, n2 = in_ > 0 ? vol(V, 0, l*.8f) : 0; float gr = ss(.55f, .80f, n), nu = ss(.50f, .75f, n2)*ss(-.12f, -.45f, D); f3 nq = (p - ax*(clamp(dot(p, ax), -hl*.55f, hl*.55f)))*ir - mk(.22f*sin(sd*7.0f), .22f*sin(sd*11.0f), .22f*sin(sd*5.0f))*(hl > 0 ? 0.0f : 1.0f); float nn_ = (hl > 0 ? .50f : .40f); float nb = in_ > 0 ? ss(nn_ + .05f, nn_ - .06f, sqrt(dot(nq, nq)) + (n2 - .5f)*.5f) : 0; nu = nb*(.45f + 1.1f*n);
                float un = st*ir*in_; float tt = sh + un*(.040f + .50f*gr + .95f*nu);
                f3 cc = mix3(mk(.75f, .95f, 1.0f), hue, .55f)*sh + (hue*.040f)*un + mix3(hue, mk(1.0f, .82f, .45f), .45f)*(.50f*gr*un) + mix3(hue*mk(1.0f, .62f, .55f), mk(1.0f, .45f, .22f), .45f)*(.95f*nu*un); float dl = max(-D, 0.0f); float al = 1 - exp(-tt); float ti = (1 - dot(q, (varying f3)U.L)*ir*.8f)*.35f*dl; col = col + Tr*lit(U, cc*(1/max(tt, 1e-6f)), max(ti, 0.0f), ph*(.55f + 2.1f*ss(-.16f, .0f, D)), sat(.5f + .5f*q.y*ir))*al; Tr = Tr*(1 - al*mk(.60f, .70f, .78f));
                if (!hit && D < 0) { hit = true; f3 nn = norm(q); float cc2 = sat(-dot(nn, d)); float F = .02f + .5f*pow(1 - cc2, 5.0f); f3 h = norm((varying f3)U.L - d); float sp = pow(sat(dot(nn, h)), 120.0f)*.5f; col = col + Tr*(envir(d - nn*(2*dot(d, nn)), U.L, U.Kc)*F + U.Kc*sp*.12f); } } }
        pd = D; t += st;
    }
}
export void cell_rows(uniform float out[], uniform int W, uniform int H, uniform int y0, uniform int y1, uniform int spp, uniform int frame, const uniform float cam[12], uniform float tanf, uniform float focus, uniform float apert,
                      const uniform float C[], uniform int n, const uniform int G[], uniform int GN, uniform int K, uniform float gm, uniform float gs, uniform float k, const uniform float LG[], uniform int LN, uniform float lm, uniform float ls,
                      const uniform float V[], const uniform float T[], const uniform float Bd[4], const uniform float M[], uniform int nm, const uniform float L_[3], const uniform float Kc[3], const uniform float fill[3], uniform float murk, uniform float bumpA, uniform float bumpF) {
    uniform Scene S; S.C = C; S.n = n; S.G = G; S.GN = GN; S.K = K; S.gm = gm; S.gs = gs; S.k = k; S.V = V; S.T = T; S.LG = LG; S.LN = LN; S.lm = lm; S.ls = ls; S.bumpA = bumpA; S.bumpF = bumpF; uniform Lum U; U.L.x = L_[0]; U.L.y = L_[1]; U.L.z = L_[2]; U.Kc.x = Kc[0]; U.Kc.y = Kc[1]; U.Kc.z = Kc[2]; U.fill.x = fill[0]; U.fill.y = fill[1]; U.fill.z = fill[2];
    f3 O = mk(cam[0], cam[1], cam[2]), X = mk(cam[3], cam[4], cam[5]), Y = mk(cam[6], cam[7], cam[8]), Z = mk(cam[9], cam[10], cam[11]);
    foreach_tiled (j = y0 ... y1, i = 0 ... W) {
        f3 sum = mk(0,0,0); unsigned int base = ((unsigned int)i)*1973 + ((unsigned int)j)*9277 + frame*26699;
        for (uniform int s = 0; s < spp; s++) {
            unsigned int sd = base + s*7919; float r1 = hash(sd), r2 = hash(sd + 77777), r3 = hash(sd + 1234567); float rr = (s + hash(base + 555))/spp; float th = 6.2831853f*frac_((float)s*.61803399f + hash(base + 999)); float ra = sqrt(rr)*apert;
            float u = ((i + r1)/W*2 - 1)*tanf*W/H, v = (1 - (j + r2)/H*2)*tanf; f3 dir = Z + X*u + Y*v; f3 fp = O + dir*focus; f3 o = O + X*(cos(th)*ra) + Y*(sin(th)*ra); f3 d = norm(fp - o);
            f3 col = mk(0,0,0), Tr = mk(1,1,1); float last = 0; float th0 = 1e9, th1 = 0; 
            if (n > 0) { f3 oc = o - mk(Bd[0], Bd[1], Bd[2]); float b = dot(oc, d), c = dot(oc, oc) - Bd[3]*Bd[3]; float h = b*b - c; if (h > 0) { h = sqrt(h); th0 = max(-b - h, .02f); th1 = -b + h; if (th1 < 0) th0 = 1e9; } }
            bool heroDone = th0 > 1e8;
            for (uniform int q = 0; q < 7; q++) {
                float best = 1e9, bend = 0; int bi = -1;
                for (uniform int m = 0; m < nm; m++) { uniform int b = m*16; float ox = o.x - M[b], oy = o.y - M[b+1], oz = o.z - M[b+2]; uniform float R = M[b+3]*1.12f + M[b+7]; float B = ox*d.x + oy*d.y + oz*d.z, Cc = ox*ox + oy*oy + oz*oz - R*R; float h = B*B - Cc; if (h > 0) { h = sqrt(h); float t0 = -B - h; if (t0 > last && t0 < best && t0 > .05f) { best = t0; bend = -B + h; bi = m; } } }
                if (!heroDone && th0 <= best) { float tr = exp(-murk*th0); f3 c2 = mk(0,0,0), T2 = mk(1,1,1); hero(S, U, o, d, th0, th1, r3, c2, T2); f3 bgd = envir(d, U.L, U.Kc); col = col + Tr*(c2*tr + bgd*(1 - T2)*(1 - tr)); Tr = Tr*T2; last = th0; heroDone = true; }
                else if (bi >= 0) {
                    int b = bi*16; f3 c2 = mk(0,0,0), T2 = mk(1,1,1); float tr = exp(-murk*best);
                    #pragma ignore warning(perf)
                    { f3 mc = mk(M[b], M[b+1], M[b+2]), ax = mk(M[b+4], M[b+5], M[b+6]), hu = mk(M[b+9], M[b+10], M[b+11]); microbe(V, U, o, d, mc, M[b+3], ax, M[b+7], M[b+8], hu, best, bend, r3, c2, T2); }
                    f3 bgd = envir(d, U.L, U.Kc); col = col + Tr*(c2*tr + bgd*(1 - T2)*(1 - tr)); Tr = Tr*T2; last = best; }
                else break;
                if (Tr.y < .02f) break;
            }
            col = col + Tr*envir(d, U.L, U.Kc); sum = sum + col;
        }
        sum = sum*(1.0f/spp); uniform int stride = W*3;
        #pragma ignore warning(perf)
        out[j*stride + i*3] = sum.x;
        #pragma ignore warning(perf)
        out[j*stride + i*3 + 1] = sum.y;
        #pragma ignore warning(perf)
        out[j*stride + i*3 + 2] = sum.z;
    }
}
