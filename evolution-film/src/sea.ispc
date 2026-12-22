// Ocean, clouds and underwater light. Compiled with ISPC, driven from Python one block of rows at a time.
typedef float<3> f3;
static inline float dot(f3 a, f3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline f3 mk(float x, float y, float z) { f3 r = {x, y, z}; return r; }
static inline f3 norm(f3 a) { return a * rsqrt(dot(a, a) + 1e-20f); }
static inline float sat(float x) { return clamp(x, 0.0f, 1.0f); }
static inline float ss(float a, float b, float x) { float t = sat((x - a) / (b - a)); return t*t*(3 - 2*t); }
static inline float fmix(float a, float b, float t) { return a + (b - a)*t; }
static inline f3 mix3(f3 a, f3 b, float t) { return a + (b - a)*t; }
static inline f3 exp3(f3 a) { return mk(exp(a.x), exp(a.y), exp(a.z)); }
static inline f3 reflect3(f3 i, f3 n) { return i - n*(2*dot(i, n)); }
static inline float frac(float x) { return x - floor(x); }
static inline float hash(unsigned int x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return (x >> 8) * 5.9604645e-8f; }

// ------------------------------------------------------------------ 3D noise volume (128^3 x 4, tiling)
static inline float vol(const uniform float * uniform V, uniform int c, float x, float y, float z) {
    const uniform int N = 128; x *= N; y *= N; z *= N;
    float fx = floor(x), fy = floor(y), fz = floor(z); int ix = (int)fx, iy = (int)fy, iz = (int)fz; float u = x - fx, v = y - fy, w = z - fz;
    int x0 = ix & 127, x1 = (ix + 1) & 127, y0 = iy & 127, y1 = (iy + 1) & 127, z0 = iz & 127, z1 = (iz + 1) & 127;
    #define V_(a,b,d) V[(((d)*N + (b))*N + (a))*4 + c]
    #pragma ignore warning(perf)
    float a = fmix(fmix(V_(x0,y0,z0), V_(x1,y0,z0), u), fmix(V_(x0,y1,z0), V_(x1,y1,z0), u), v);
    #pragma ignore warning(perf)
    float b = fmix(fmix(V_(x0,y0,z1), V_(x1,y0,z1), u), fmix(V_(x0,y1,z1), V_(x1,y1,z1), u), v);
    return fmix(a, b, w);
}
struct Clouds { const uniform float * uniform V; float base, top, cover; };
static float cloudDensity(uniform Clouds &C, f3 p, bool fine, float r2) {
    float y = p.y + r2 / 12742000.0f;                       // the layer curves with the planet
    float h = (y - C.base) / (C.top - C.base);
    if (h <= 0 || h >= 1) return 0;
    float w1 = vol(C.V, 0, p.x*(1.0f/26000.0f) + .31f, .17f, p.z*(1.0f/26000.0f) + .52f);
    float w2 = vol(C.V, 1, p.x*(1.0f/9000.0f) + .13f, .61f, p.z*(1.0f/9000.0f) + .37f);
    float cov = ss(.44f, .80f, .42f*w1 + .72f*w2 + C.cover - .5f);
    if (cov <= .02f) return 0;
    float tall = .22f + .78f*cov*cov;                        // broad cells grow taller
    float prof = ss(0.0f, .035f, h) * (1 - ss(tall*.30f, tall, h));
    float s = vol(C.V, 1, p.x*(1.0f/1700.0f), y*(1.0f/1700.0f), p.z*(1.0f/1700.0f));
    float d = s*.80f + .30f - (1 - (.35f + .65f*cov)*prof)*1.02f;
    if (d <= 0) return 0;
    if (fine) {
        float e = vol(C.V, 2, p.x*(1.0f/520.0f) + .5f*s, y*(1.0f/520.0f), p.z*(1.0f/520.0f));
        float e2 = vol(C.V, 2, p.x*(1.0f/187.0f), y*(1.0f/187.0f) + .4f*e, p.z*(1.0f/187.0f)); float e3 = vol(C.V, 3, p.x*(1.0f/140.0f), y*(1.0f/140.0f), p.z*(1.0f/140.0f) + .4f*e2);
        float er = .52f*(1 - e) + .30f*(1 - e2) + .18f*(1 - e3);
        d -= .62f*er*sat(1.10f - d*1.9f);
    }
    return sat(d*3.2f) * .062f * (0.35f + .65f*sqrt(h));
}
static inline float hg(float c, float g) { float q = 1 + g*g - 2*g*c; return (1 - g*g) / (4*PI*q*sqrt(q)); }

// lat-long sky (Blender multiple-scattering bake, 1024x512, sun at azimuth column az0)
static f3 skyTex(const uniform float * uniform S, uniform int W, uniform int H, uniform float az0, f3 d) {
    float u = (atan2(d.x, d.z) / (2*PI) + az0); u = (u - floor(u)) * W - .5f; float v = acos(clamp(d.y, -1.0f, 1.0f)) / PI * H - .5f;
    v = clamp(v, 0.0f, (float)(H - 2)); float fu = floor(u), fv = floor(v); int x0 = ((int)fu + W) % W; int x1 = (x0 + 1) % W; int y0 = (int)fv; float a = u - fu, b = v - fv; f3 r;
    for (uniform int c = 0; c < 3; c++) {
        #pragma ignore warning(perf)
        r[c] = fmix(fmix(S[(y0*W + x0)*3 + c], S[(y0*W + x1)*3 + c], a), fmix(S[((y0+1)*W + x0)*3 + c], S[((y0+1)*W + x1)*3 + c], a), b);
    }
    return r;
}

// ------------------------------------------------------------------ cloud panorama: azimuth x sqrt-elevation, RGB radiance incl. sky
export void cloud_pano(uniform float out[], uniform int W, uniform int H, uniform int y0, uniform int y1, const uniform float V[], const uniform float SKY[], uniform float az0,
                       const uniform float sun[3], const uniform float Esun[3], const uniform float amb[3], uniform float cam_y, uniform float base, uniform float top, uniform float cover) {
    uniform Clouds C; C.V = V; C.base = base; C.top = top; C.cover = cover;
    uniform float<3> Lu = {sun[0], sun[1], sun[2]}; f3 L = Lu;
    foreach (j = y0 ... y1, i = 0 ... W) {
        float v = (j + .5f) / H; float el = PI/2*v*v; float az = ((i + .5f) / W - .5f)*2*PI; f3 d = mk(sin(az)*cos(el), sin(el), cos(az)*cos(el));
        f3 sky = skyTex(SKY, 1024, 512, az0, norm(mk(d.x, max(d.y, .016f), d.z))); float dy = max(d.y, .004f);
        // entry/exit of the cloud layer on a curved earth
        const uniform float R = 6371000.0f; float bq = dy*R; float t0 = -bq + sqrt(bq*bq + 2*R*(base - cam_y)), t1 = -bq + sqrt(bq*bq + 2*R*(top - cam_y));
        f3 col = mk(0,0,0); float T = 1, tw = 0, ww = 0;
        if (t0 < 70000) {
            t1 = min(t1, t0 + 26000.0f); float t = t0, st = 24.0f + t0*.0026f; float jt = hash(((int)i)*73856093 ^ ((int)j)*19349663); t += st*jt;
            float mu = dot(d, L), ph = 0, a = 1, b = 1, g = 1; int miss = 0; f3 E = mk(Esun[0], Esun[1], Esun[2]), A = mk(amb[0], amb[1], amb[2]);
            for (uniform int k = 0; k < 900; k++) {
                if (t > t1 || T < .006f) break;
                f3 p = d*t; p.y += cam_y; float r2 = p.x*p.x + p.z*p.z; float den = cloudDensity(C, p, true, r2);
                if (den > 1e-5f) {
                    miss = 0; float tau = 0, sl = 34, tl = 0;
                    for (uniform int q = 0; q < 7; q++) { tl += sl*.5f; f3 pl = p + L*tl; tau += cloudDensity(C, pl, q < 4, r2)*sl; tl += sl*.5f; sl *= 1.55f; }
                    float li = 0; a = 1; b = 1; g = 1;
                    for (uniform int o = 0; o < 4; o++) { li += a * exp(-b*tau) * (.62f*hg(mu, .78f*g) + .38f*hg(mu, -.22f*g)); a *= .50f; b *= .42f; g *= .60f; }
                    float hh = sat((p.y + r2/12742000.0f - base) / (top - base));
                    float ds = exp(-den*st); f3 src = E*(li*3.1f) + A*(.22f + .78f*hh)*(.10f) + mk(.9f, 1.25f, 1.6f)*(.22f*(1 - hh));
                    col = col + src*(T*(1 - ds)); tw += t*T*(1 - ds); ww += T*(1 - ds); T *= ds; t += st;
                } else { miss++; t += st * (miss > 4 ? 2.1f : 1.0f); }
            }
        }
        float dist = ww > 0 ? tw/ww : 0; float hz = 1 - exp(-pow(dist/23000.0f, 1.35f));                          // aerial perspective
        f3 hzc = skyTex(SKY, 1024, 512, az0, norm(mk(d.x, .035f, d.z)));
        col = mix3(col, hzc*(1 - T)*.86f, hz); f3 o = sky*T + col; uniform int stride = W*3;
        #pragma ignore warning(perf)
        out[j*stride + i*3] = o.x;
        #pragma ignore warning(perf)
        out[j*stride + i*3 + 1] = o.y;
        #pragma ignore warning(perf)
        out[j*stride + i*3 + 2] = o.z;
    }
}

// ------------------------------------------------------------------ sea state lookup
struct Sea { const uniform float * uniform F0; const uniform float * uniform F1; const uniform float * uniform F2; float L0, L1, L2; int N; };
static inline void bil(const uniform float * uniform F, uniform int N, float x, float z, uniform float L, int &i00, int &i10, int &i01, int &i11, float &a, float &b) {
    float u = x / L * N, v = z / L * N; float fu = floor(u), fv = floor(v); a = u - fu; b = v - fv; int x0 = ((int)fu) & (N-1); int y0 = ((int)fv) & (N-1); int x1 = (x0+1) & (N-1); int y1 = (y0+1) & (N-1);
    i00 = (y0*N + x0)*8; i10 = (y0*N + x1)*8; i01 = (y1*N + x0)*8; i11 = (y1*N + x1)*8;
}
#pragma ignore warning(perf)
static inline float ch(const uniform float * uniform F, uniform int c, int i00, int i10, int i01, int i11, float a, float b) { return fmix(fmix(F[i00+c], F[i10+c], a), fmix(F[i01+c], F[i11+c], a), b); }
static void undisp(uniform Sea &S, float x, float z, uniform int it, float &px, float &pz) {
    px = x; pz = z; int a,b,c,d; float u,v;
    for (uniform int k = 0; k < it; k++) {
        bil(S.F0, S.N, px, pz, S.L0, a,b,c,d,u,v); float dx = ch(S.F0,1,a,b,c,d,u,v), dz = ch(S.F0,2,a,b,c,d,u,v);
        bil(S.F1, S.N, px, pz, S.L1, a,b,c,d,u,v); dx += ch(S.F1,1,a,b,c,d,u,v); dz += ch(S.F1,2,a,b,c,d,u,v); px = x - dx; pz = z - dz;
    }
}
static float seaH(uniform Sea &S, float x, float z, uniform int it, bool fine) {
    float px, pz; undisp(S, x, z, it, px, pz); int a,b,c,d; float u,v;
    bil(S.F0, S.N, px, pz, S.L0, a,b,c,d,u,v); float h = ch(S.F0,0,a,b,c,d,u,v); bil(S.F1, S.N, px, pz, S.L1, a,b,c,d,u,v); h += ch(S.F1,0,a,b,c,d,u,v);
    if (fine) { bil(S.F2, S.N, px, pz, S.L2, a,b,c,d,u,v); h += ch(S.F2,0,a,b,c,d,u,v); }
    return h;
}
struct Hgt { const uniform float * uniform A; const uniform float * uniform B; int N; float cx, cz, da, db; };
#pragma ignore warning(perf)
static float hmap(uniform Hgt &g, float x, float z) {
    float u = (x - g.cx)/g.da + g.N*.5f, v = (z - g.cz)/g.da + g.N*.5f; uniform int N = g.N; bool near1 = u > 1 && v > 1 && u < N - 2 && v < N - 2;
    if (!near1) { u = (x - g.cx)/g.db + N*.5f; v = (z - g.cz)/g.db + N*.5f; if (!(u > 1 && v > 1 && u < N - 2 && v < N - 2)) return 0; }
    int iu = (int)u, iv = (int)v; float a = u - iu, b = v - iv; int k = iv*N + iu;
    if (near1) return fmix(fmix(g.A[k], g.A[k+1], a), fmix(g.A[k+N], g.A[k+N+1], a), b);
    return fmix(fmix(g.B[k], g.B[k+1], a), fmix(g.B[k+N], g.B[k+N+1], a), b);
}
export void bake_rows(uniform float out[], uniform int N, uniform int y0, uniform int y1, uniform float cx, uniform float cz, uniform float dx, const uniform float F0[], const uniform float F1[], const uniform float F2[], const uniform float Ls[3], uniform bool fine) {
    uniform Sea S; S.F0 = F0; S.F1 = F1; S.F2 = F2; S.L0 = Ls[0]; S.L1 = Ls[1]; S.L2 = Ls[2]; S.N = 512;
    foreach (j = y0 ... y1, i = 0 ... N) out[j*N + i] = seaH(S, cx + (i - N*.5f)*dx, cz + (j - N*.5f)*dx, 4, fine);
}
export uniform float sea_height(const uniform float F0[], const uniform float F1[], const uniform float F2[], uniform float L0, uniform float L1, uniform float L2, uniform int N, uniform float x, uniform float z) {
    uniform Sea S; S.F0 = F0; S.F1 = F1; S.F2 = F2; S.L0 = L0; S.L1 = L1; S.L2 = L2; S.N = N; return extract(seaH(S, (varying float)x, (varying float)z, 4, true), 0);
}
// slopes with distance filtering; returns removed slope variance in s2
static f3 seaN(uniform Sea &S, float x, float z, float foot, float &s2, float &J) {
    float px, pz; undisp(S, x, z, 3, px, pz); int a,b,c,d; float u,v; float w0 = 1 - ss(.8f, 7.0f, foot), w1 = 1 - ss(.09f, .9f, foot), w2 = 1 - ss(.012f, .11f, foot);
    bil(S.F0, S.N, px, pz, S.L0, a,b,c,d,u,v); float sx = ch(S.F0,3,a,b,c,d,u,v)*w0, sz = ch(S.F0,4,a,b,c,d,u,v)*w0; J = ch(S.F0,5,a,b,c,d,u,v);
    bil(S.F1, S.N, px, pz, S.L1, a,b,c,d,u,v); sx += ch(S.F1,3,a,b,c,d,u,v)*w1; sz += ch(S.F1,4,a,b,c,d,u,v)*w1; J += (ch(S.F1,5,a,b,c,d,u,v) - 1)*w1;
    if (w2 > 0) { bil(S.F2, S.N, px, pz, S.L2, a,b,c,d,u,v); sx += ch(S.F2,3,a,b,c,d,u,v)*w2; sz += ch(S.F2,4,a,b,c,d,u,v)*w2; }
    // second, rotated copy of the short waves breaks the tiling at range
    float rx = px*.9135f - pz*.4067f, rz = px*.4067f + pz*.9135f; float w3 = w1*ss(6.0f, 40.0f, foot*900);
    if (w3 > 0) { bil(S.F1, S.N, rx, rz, S.L1*1.37f, a,b,c,d,u,v); float qx = ch(S.F1,3,a,b,c,d,u,v), qz = ch(S.F1,4,a,b,c,d,u,v); sx += .55f*w3*(qx*.9135f + qz*.4067f); sz += .55f*w3*(-qx*.4067f + qz*.9135f); }
    s2 = .0075f*(1 - w0*w0) + .0103f*(1 - w1*w1) + .0118f*(1 - w2*w2) + .0009f;
    return norm(mk(-sx, 1, -sz));
}
// panorama lookup with blur
#pragma ignore warning(perf)
static f3 pano(const uniform float * uniform P, uniform int W, uniform int H, f3 d) {
    float u = (atan2(d.x, d.z)/(2*PI) + .5f)*W - .5f, v = sqrt(max(asin(clamp(d.y, 0.0f, 1.0f)), 0.0f)*(2/PI))*H - .5f; v = clamp(v, 0.0f, H - 2.0f); float fu = floor(u), fv = floor(v); float a = u - fu, b = v - fv;
    int x0 = ((int)fu + W) % W; int x1 = (x0 + 1) % W; int y0 = (int)fv; f3 r;
    for (uniform int c = 0; c < 3; c++) r[c] = fmix(fmix(P[(y0*W+x0)*3+c], P[(y0*W+x1)*3+c], a), fmix(P[((y0+1)*W+x0)*3+c], P[((y0+1)*W+x1)*3+c], a), b);
    return r;
}
static inline float fresnel(float c, float n) {               // unpolarised dielectric, c = cos incidence, n = n_t/n_i
    float g = n*n - 1 + c*c; if (g <= 0) return 1; g = sqrt(g); float a = (g - c)/(g + c), b = (c*(g + c) - 1)/(c*(g - c) + 1); return .5f*a*a*(1 + b*b);
}
struct Env { const uniform float * uniform P; int PW, PH; const uniform float * uniform PB; int BW, BH; float<3> L; float<3> E; float<3> Lw; const uniform float * uniform V; };
static f3 skyRefl(uniform Env &e, f3 r, float s2) { r.y = max(r.y, .002f); r = norm(r); return mix3(pano(e.P, e.PW, e.PH, r), pano(e.PB, e.BW, e.BH, r), ss(.0008f, .012f, s2)); }

static f3 shadeSea(uniform Sea &S, uniform Env &e, f3 p, f3 d, float t, float pix) {
    f3 V = d*-1.0f, L = e.L, E = e.E; float foot = t*pix / max(sqrt(abs(d.y)), .06f); float s2, J; f3 n = seaN(S, p.x, p.z, foot, s2, J);
    float gust = vol(e.V, 0, p.x/900.0f, .4f, p.z/900.0f)*.6f + vol(e.V, 0, p.x/260.0f, .7f, p.z/260.0f)*.4f; s2 *= .55f + 1.0f*gust;
    float cv = dot(n, V); if (cv < .02f) { n = norm(n + V*(.03f - cv)); cv = .02f; }
    float F = .02f + .98f*pow(1 - cv, 5*exp(-2.69f*sqrt(s2))) / (1 + 22.7f*pow(s2, .75f)); f3 r = reflect3(d, n); r.y = abs(r.y);
    f3 c = skyRefl(e, r, s2)*F;
    f3 h = norm(V + L); float zx = -h.x/h.y + n.x/n.y, zz = -h.z/h.y + n.z/n.y; float ps = exp(-(zx*zx + zz*zz)/(2*s2)) / (2*PI*s2);
    float hf = fresnel(sat(dot(V, h)), 1.34f); c = c + E*(hf*ps / (4*max(cv, .08f)*h.y*h.y*h.y*h.y) * ss(-.02f, .10f, dot(n, L)));
    // light coming back out of the water: body colour plus thin, back-lit crests
    float back = pow(sat(-(d.x*-L.x + d.z*-L.z)), 3.0f); float crest = sat(p.y*.55f + .28f); f3 wc = e.Lw;
    c = c + wc*((1 - F)*(.80f + .35f*crest)) + mk(.010f, .095f, .085f)*((1 - F)*crest*crest*(.25f + 1.3f*back)*sat(1.2f - cv)*max(E.y, .0f)*.16f);
    float fo = ss(.42f, .10f, J) * (1 - ss(.3f, 2.2f, foot)); if (fo > 0) { float q = vol(e.V, 2, p.x*.55f, .3f, p.z*.55f)*.6f + vol(e.V, 3, p.x*1.9f, .3f, p.z*1.9f)*.6f; fo *= ss(.45f, .75f, q); c = mix3(c, (E*sat(L.y) + e.Lw*22)*.26f, fo*.85f); }
    return c;
}
static bool hitAbove(uniform Hgt &S, uniform float Y, f3 o, f3 d, float &t) {
    t = 0;
    if (o.y > Y) { if (d.y > -1e-5f) return false; float bq = d.y; t = (o.y - Y) / -d.y; }
    bool hit = false; float tp = t;
    for (uniform int k = 0; k < 90; k++) {
        f3 p = o + d*t; if (p.y > Y + .3f && d.y > 0) break; if (t > 60000) break;
        float g = p.y - hmap(S, p.x, p.z); if (g < .0006f*t + .0004f) { hit = true; break; }
        tp = t; t += max(g / (max(-d.y, 0.0f) + .62f), .003f + .0016f*t);
    }
    if (hit) { float a = tp, b = t; for (uniform int k = 0; k < 6; k++) { float m = .5f*(a + b); f3 p = o + d*m; if (p.y - hmap(S, p.x, p.z) > 0) a = m; else b = m; } t = .5f*(a + b); }
    else if (d.y < -1e-5f) { t = o.y / -d.y; hit = true; }
    return hit;
}

// ------------------------------------------------------------------ underwater
struct Caus { const uniform float * uniform C; int N, D; float L, dz; float<3> Lr; };       // tiling caustic stack: D slices, dz metres apart, along refracted sun Lr (pointing down)
#pragma ignore warning(perf)
static float causAt(uniform Caus &c, f3 p) {
    float dep = max(-p.y, 0.0f); float s = dep / -c.Lr.y; float x = p.x - c.Lr.x*s, z = p.z - c.Lr.z*s; x = x / c.L; z = z / c.L; x = (x - floor(x))*c.N; z = (z - floor(z))*c.N;
    float w = sqrt(dep / c.dz); w = clamp(w, 0.0f, c.D - 1.001f); int k = (int)w; float f = w - k; int x0 = ((int)x) & (c.N-1); int z0 = ((int)z) & (c.N-1); int x1 = (x0+1) & (c.N-1); int z1 = (z0+1) & (c.N-1); float a = frac(x), b = frac(z);
    #define C_(kk) fmix(fmix(c.C[((kk)*c.N + z0)*c.N + x0], c.C[((kk)*c.N + z0)*c.N + x1], a), fmix(c.C[((kk)*c.N + z1)*c.N + x0], c.C[((kk)*c.N + z1)*c.N + x1], a), b)
    return fmix(C_(k), C_(k + 1), f);
}
struct Water { float<3> sa, ss_; float amb; float glow; };
static f3 underwater(uniform Sea &S, uniform Hgt &G, uniform float Yw, uniform Env &e, uniform Caus &C, uniform Water &W, f3 o, f3 d, float jit, uniform int steps, float pix, float &tsurf) {
    f3 st = W.sa + W.ss_; float tmax = 95; bool up = false; tsurf = 1e9; float t = 0;
    if (d.y > .0f) {                                         // find the surface from below
        float top = 0.0f; float q = max((-Yw - o.y) / max(d.y, 1e-4f), 0.0f); t = q;
        for (uniform int k = 0; k < 60; k++) { f3 p = o + d*t; if (t > tmax) break; float g = hmap(G, p.x, p.z) - p.y; if (g < .001f + .0006f*t) { up = true; break; } t += max(g/(d.y + .62f), .004f + .001f*t); }
        if (!up && d.y > .02f) { t = max(-o.y / d.y, 0.0f); up = t < tmax; }
    }
    float tend = up ? t : tmax; tsurf = up ? t : 1e9; f3 bg = mk(0,0,0);
    f3 sunc = e.E*(.95f*(1 - fresnel(e.L.y, 1.34f)));
    // downwelling skylight, reddest first to die
    f3 dcol = mk(.30f, .80f, 1.0f);
    if (up) {
        f3 p = o + d*t; float s2, J; f3 n = seaN(S, p.x, p.z, t*pix*1.3f, s2, J); f3 nn = n*-1.0f; float ci = dot(d, n); ci = max(ci, .001f); float eta = 1.34f; float k = 1 - eta*eta*(1 - ci*ci);
        float F = fresnel(ci, 1/1.34f); f3 rl = d - n*(2*ci); float mr = dot(rl, (varying float<3>)e.L); float pr = .72f*hg(mr, .80f) + .28f*hg(mr, .12f); f3 den = st*(1 + 1.25f*abs(rl.y)); f3 refl = (sunc*(pr*W.glow) + e.Lw*W.amb)*W.ss_; refl.x /= den.x; refl.y /= den.y; refl.z /= den.z;
        if (k > 0) { f3 tr = d*eta + n*(sqrt(k) - eta*ci); tr = norm(tr); f3 sk = skyRefl(e, tr, s2*.55f); float cs = dot(tr, (varying float<3>)e.L); float w = .0016f + s2*.55f; float g = exp((cs - 1)/w)/(2*PI*w); bg = (sk + e.E*g)*((1 - F)/(eta*eta)*1.45f) + refl*F; }
        else bg = refl;
    }
    // in-scattering: sun shafts through the caustic stack + diffuse blue
    f3 acc = mk(0,0,0); float mu = dot(d, (varying float<3>)e.L); float ph = .72f*hg(mu, .80f) + .28f*hg(mu, .12f); float p1 = 1.0f/(4*PI);
    float prev = 0; f3 Lr = C.Lr;
    for (uniform int k = 0; k < steps; k++) {
        float a = (k + jit)/steps; float s = tend*a*a*(tend > 30 ? 1 : 1) ; float s1 = tend*((k + 1.0f)/steps)*((k + 1.0f)/steps); float ds = s1 - prev; prev = s1;
        f3 p = o + d*s; float dep = max(-p.y, 0.0f); float c = causAt(C, p); f3 Ts = exp3((st*mk(1.0f, .66f, 1.12f))*(-(dep/-Lr.y)*.82f)), Tv = exp3(st*-s), Ta = exp3((W.sa*mk(1.0f, .60f, 1.50f) + W.ss_*.35f)*-dep);
        acc = acc + (sunc*Ts*(c*ph*W.glow) + e.Lw*Ta*(W.amb*1.0f))*W.ss_*Tv*ds;
    }
    f3 Te = exp3(st*-tend); return acc + bg*Te;
}
export void sea_rows(uniform float out[], uniform int W, uniform int H, uniform int y0, uniform int y1, uniform int spp, uniform int frame,
                     const uniform float cam[12], uniform float tanf, const uniform float F0[], const uniform float F1[], const uniform float F2[], const uniform float Ls[3], uniform int N,
                     const uniform float P[], uniform int PW, uniform int PH, const uniform float PB[], uniform int BW, uniform int BH, const uniform float sun[3], const uniform float Esun[3], const uniform float Lw[3],
                     const uniform float V[], const uniform float CA[], uniform int CN, uniform int CD, uniform float CL, uniform float Cdz, const uniform float Lr[3],
                     const uniform float sa[3], const uniform float ssc[3], uniform float amb, uniform float glow, uniform int steps, uniform float near_, uniform float depthout[], const uniform float HA[], const uniform float HB[], uniform int HN, const uniform float hp[5]) {
    uniform Hgt G; G.A = HA; G.B = HB; G.N = HN; G.cx = hp[0]; G.cz = hp[1]; G.da = hp[2]; G.db = hp[3]; uniform float Yw = hp[4];
    uniform Sea S; S.F0 = F0; S.F1 = F1; S.F2 = F2; S.L0 = Ls[0]; S.L1 = Ls[1]; S.L2 = Ls[2]; S.N = N; uniform Env e; e.P = P; e.PW = PW; e.PH = PH; e.PB = PB; e.BW = BW; e.BH = BH; e.V = V;
    for (uniform int c = 0; c < 3; c++) { e.L[c] = sun[c]; e.E[c] = Esun[c]; e.Lw[c] = Lw[c]; }
    uniform Caus C; C.C = CA; C.N = CN; C.D = CD; C.L = CL; C.dz = Cdz; uniform Water w; w.amb = amb; w.glow = glow; for (uniform int c = 0; c < 3; c++) { C.Lr[c] = Lr[c]; w.sa[c] = sa[c]; w.ss_[c] = ssc[c]; }
    uniform float<3> O = {cam[0], cam[1], cam[2]}, X = {cam[3], cam[4], cam[5]}, Y = {cam[6], cam[7], cam[8]}, Z = {cam[9], cam[10], cam[11]}; uniform float pix = 2*tanf/H;
    foreach_tiled (j = y0 ... y1, i = 0 ... W) {
        f3 col = mk(0,0,0); float dep = 0;
        for (uniform int s = 0; s < spp; s++) {
            unsigned int sd = ((unsigned int)i)*1973 + ((unsigned int)j)*9277 + s*26699 + frame*7919; float r1 = hash(sd), r2 = hash(sd + 77777), r3 = hash(sd + 1234567);
            float u = ((i + r1)/W*2 - 1)*tanf*W/H, v = (1 - (j + r2)/H*2)*tanf; f3 dir = (varying float<3>)Z + (varying float<3>)X*u + (varying float<3>)Y*v; f3 d = norm(dir); f3 o = (varying float<3>)O + dir*near_;
            float hs = hmap(G, o.x, o.z) - o.y; f3 c; float ts = 1e9;                       // the lens plane decides which side of the surface we are on
            if (hs > 0) { { c = underwater(S, G, Yw, e, C, w, o, d, r3, steps, pix, ts); } }
            else { float t; if (hitAbove(G, Yw, o, d, t)) { f3 p = o + d*t; float dist = t; c = shadeSea(S, e, p, d, t, pix); float hz = 1 - exp(-dist/19000.0f); f3 hc = (pano(PB, BW, BH, norm(mk(d.x, .03f, d.z))) + pano(PB, BW, BH, norm(mk(d.x + .10f*d.z, .03f, d.z - .10f*d.x))) + pano(PB, BW, BH, norm(mk(d.x - .10f*d.z, .03f, d.z + .10f*d.x)))) * .3333f; c = mix3(c, hc, hz); } else { c = pano(P, PW, PH, d); float cs = dot(d, (varying float<3>)e.L); c = c + (varying float<3>)e.E*(900.0f*ss(.999978f, .999990f, cs)) ; } }
            float men = exp(-abs(hs)*abs(hs)/(2*.0022f*.0022f)); c = c*(1 - .55f*men);              // meniscus on the lens
            c.x = min(c.x, 260.0f); c.y = min(c.y, 260.0f); c.z = min(c.z, 260.0f); col = col + c; dep += min(ts, 200.0f);
        }
        col = col*(1.0f/spp); uniform int stride = W*3;
        #pragma ignore warning(perf)
        out[j*stride + i*3] = col.x;
        #pragma ignore warning(perf)
        out[j*stride + i*3 + 1] = col.y;
        #pragma ignore warning(perf)
        out[j*stride + i*3 + 2] = col.z;
        depthout[j*W + i] = dep / spp;
    }
}
