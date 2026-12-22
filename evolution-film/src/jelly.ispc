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

static inline float hg(float c, float g) { float q = 1 + g*g - 2*g*c; return (1 - g*g)/(12.566f*q*sqrt(q)); }
struct Bell { const uniform float * uniform P; int n; float a; };            // profile: rho, y, half thickness, s
struct Hit { float d, th, s; };
static Hit bell(uniform Bell &B, float r, float y) {
    float best = 1e9, sg = 1, th = 0, s = 0;
    for (uniform int k = 0; k < B.n - 1; k++) {
        uniform float ax = B.P[k*4], ay = B.P[k*4+1], bx = B.P[k*4+4], by = B.P[k*4+5]; uniform float ex = bx - ax, ey = by - ay; uniform float il = 1/(ex*ex + ey*ey);
        float px = r - ax, py = y - ay; float h = clamp((px*ex + py*ey)*il, 0.0f, 1.0f); float qx = px - ex*h, qy = py - ey*h; float d2 = qx*qx + qy*qy;
        if (d2 < best) { best = d2; sg = (px*-ey + py*ex) > 0 ? 1.0f : -1.0f; th = B.P[k*4+2]*(1 - h) + B.P[k*4+6]*h; s = B.P[k*4+3]*(1 - h) + B.P[k*4+7]*h; }
    }
    Hit o; o.d = sqrt(best)*sg; o.th = th; o.s = s; return o;
}
struct Arm { float d, w, b, u; };
static Arm arms(f3 q, uniform float a, uniform float top, uniform float len, uniform float t, float sd) {
    Arm o; float u = (top - q.y)/len; o.u = u; float uc = clamp(u, 0.0f, 1.0f);
    float sx = .16f*uc*uc*sin(1.1f*t - 2.4f*uc + sd), sz = .16f*uc*uc*cos(.9f*t - 2.1f*uc + sd*1.7f); float x = q.x - sx, z = q.z - sz;
    bool sw = abs(z) > abs(x); float rx = sw ? z : x, rz = sw ? x : z; float sg = rx > 0 ? 1.0f : -1.0f; rx = abs(rx); float id = (sw ? 2.0f : 0.0f) + (sg > 0 ? 1.0f : 0.0f);
    float rc = a*(.075f + .20f*uc*(1 - .30f*uc)) + .03f*sin(7*uc + id*2.1f - 1.4f*t); float w = a*(.055f + .135f*sin(3.0f*min(uc + .12f, 1.0f)))*(1 - .35f*uc); float bb = rz/max(w, 1e-3f);
    float ru = w*.42f*abs(bb)*sin(31*uc + 5.2f*bb + id*1.9f - 1.9f*t + sd) + w*.16f*abs(bb)*sin(67*uc - 9.0f*bb + id*3.1f + sd*2); o.d = (rx - rc - ru)*.62f; o.w = w; o.b = bb; return o;
}
struct JL { f3 L; f3 K; f3 F; };
static void jelly(uniform Bell &B, const uniform float * uniform V, uniform JL &U, f3 o, f3 d, f3 Ll, uniform float t, uniform float sd, float t0, float t1, float jit, uniform float q_, f3 &col, f3 &Tr) {
    uniform float a = B.a; uniform float yTop = B.P[1] - B.P[2]*2.0f; uniform float len = 1.75f; float tt = t0; unsigned int rn = (unsigned int)(jit*16777215.0f)*2654435761; float mu = dot(d, Ll); float ph = (.72f*hg(mu, .62f) + .28f*hg(mu, -.12f))*12.566f;
    f3 p = o + d*tt; float r = sqrt(p.x*p.x + p.z*p.z); Hit h = bell(B, r, p.y); Arm m = arms(p, a, yTop, len, t, sd);
    for (uniform int i = 0; i < 260; i++) {
        if (tt > t1 || Tr.y < .03f) break;
        float Db = abs(h.d) - h.th - .006f; float Da = max(max(abs(m.d) - .004f, (abs(m.b) - 1)*m.w*.7f), max(p.y - yTop, yTop - len - p.y)); float D = min(Db, Da);
        // gonads: four horseshoes just under the bell
        float c2 = p.x*p.x - p.z*p.z, s2 = 2*p.x*p.z; float ax = abs(p.x), az = abs(p.z); float gx = (ax + az)*.70710678f, gz = (az - ax)*.70710678f; gx -= .335f*a; float gr = sqrt(gx*gx + gz*gz) - .158f*a; float gy = p.y - (yTop - .52f*gx*gx/a - .10f*a); float gd = sqrt(gr*gr + gy*gy*1.6f) - .034f*a; float gap = gx < -.09f*a ? 0.0f : 1.0f; if (gap > 0) D = min(D, gd - .02f);
        if (D > .035f) { tt += D*.80f; p = o + d*tt; r = sqrt(p.x*p.x + p.z*p.z); h = bell(B, r, p.y); m = arms(p, a, yTop, len, t, sd); continue; }
        rn = rn*1664525 + 1013904223; float rj = (rn >> 8)*5.9604645e-8f; float ds = (.013f + .009f*sat(D*30))*q_*(.6f + .8f*rj); f3 np = p + d*ds; float r2 = sqrt(np.x*np.x + np.z*np.z); Hit k = bell(B, r2, np.y); Arm m2 = arms(np, a, yTop, len, t, sd);
        float inb = ss(.004f, -.004f, abs(h.d) - h.th); float phi = atan2(p.z, p.x); float s = h.s;
        // bell surfaces, jelly, canals, margin
        float to = .034f*shell(h.d - h.th, k.d - k.th, .0048f)*ds, ti = .036f*shell(h.d + h.th, k.d + k.th, .0050f)*ds*(1 + .18f*sin(s*170 + 3*sin(phi*3))*ss(.25f, .5f, s));
        float n1 = abs(sin(phi*8)), n2 = abs(sin(phi*16 + .35f*sin(s*14))), n3 = abs(sin(phi*32 + .5f*sin(s*23))); float wc = .055f/max(s, .15f); float can = max(ss(wc, wc*.35f, n1)*ss(.22f, .32f, s), max(ss(wc*1.6f, wc*.5f, n2)*ss(.50f, .60f, s)*.8f, ss(wc*2.6f, wc*.8f, n3)*ss(.72f, .80f, s)*.65f)); float under = ss(.030f, .004f, abs(h.d + h.th*.8f));
        float tc = can*under*2.6f*ds, tv = inb*.17f*ds; float rim = ss(.955f, .985f, s)*inb; float tr = rim*3.4f*ds*(1 + .6f*sin(phi*8)); float nz = vol(V, 1, p*.55f + sd); tv *= .55f + .9f*nz;
        float tg = gap*ss(.012f, -.010f, gd)*(11.0f + 7.0f*sin(atan2(gz, gx)*17 + 5*nz))*ds;
        float armIn = ss(1.03f, .90f, abs(m.b))*ss(-.02f, .05f, m.u)*ss(1.02f, .80f, m.u); float ta = armIn*(.075f + .13f*ss(.62f, .98f, abs(m.b)))*shell(m.d, m2.d, .0065f)*ds*(.55f + .9f*nz); 
        float tot = to + ti + tc + tv + tr + tg + ta;
        if (tot > 1e-6f) {
            f3 c = mk(.80f, .95f, 1.0f)*(to + ti) + mk(.95f, .86f, .96f)*tc + mk(.46f, .72f, .95f)*tv + mk(.96f, .80f, .92f)*tr + mk(1.0f, .40f, .62f)*tg + mk(1.0f, .82f, .80f)*ta;
            float cov = ss(a*1.02f, a*.75f, r)*ss(.02f, -.10f, h.d); float shade = exp(-.55f*cov - 1.1f*ss(yTop, yTop - len, p.y)*.35f); f3 e = c*(1/tot)*(U.K*(ph*shade) + U.F*(.55f + .45f*ss(-1.0f, .6f, p.y))); float al = 1 - exp(-tot); col = col + Tr*e*al; Tr = Tr*(1 - al*mk(.55f, .50f, .46f)); }
        p = np; r = r2; h = k; m = m2; tt += ds;
    }
}
// J: per animal 24 floats: position 3, scale, rotation 9 (world->local rows), seed, bounding centre y, bounding radius, profile index
export void jelly_rows(uniform float out[], uniform float trans[], uniform int W, uniform int H, uniform int y0, uniform int y1, uniform int spp, uniform int frame, const uniform float cam[12], uniform float tanf, uniform float focus, uniform float apert,
                       const uniform float J[], uniform int nj, const uniform float PR[], uniform int np, const uniform float V[], const uniform float L_[3], const uniform float K_[3], const uniform float F_[3], uniform float t, uniform float murk, const uniform float bgc[3]) {
    uniform JL U; U.L.x = L_[0]; U.L.y = L_[1]; U.L.z = L_[2]; U.K.x = K_[0]; U.K.y = K_[1]; U.K.z = K_[2]; U.F.x = F_[0]; U.F.y = F_[1]; U.F.z = F_[2];
    f3 O = mk(cam[0], cam[1], cam[2]), X = mk(cam[3], cam[4], cam[5]), Y = mk(cam[6], cam[7], cam[8]), Z = mk(cam[9], cam[10], cam[11]); f3 bg = mk(bgc[0], bgc[1], bgc[2]);
    foreach_tiled (j = y0 ... y1, i = 0 ... W) {
        f3 sum = mk(0,0,0), sT = mk(0,0,0); unsigned int base = ((unsigned int)i)*1973 + ((unsigned int)j)*9277 + frame*26699;
        for (uniform int s = 0; s < spp; s++) {
            unsigned int sd = base + s*7919; float r1 = hash(sd), r2 = hash(sd + 77777), r3 = hash(sd + 1234567); float rr = (s + hash(base + 555))/spp; float th = 6.2831853f*frac_((float)s*.61803399f + hash(base + 999)); float ra = sqrt(rr)*apert;
            float u = ((i + r1)/W*2 - 1)*tanf*W/H, v = (1 - (j + r2)/H*2)*tanf; f3 dir = Z + X*u + Y*v; f3 fp = O + dir*focus; f3 o = O + X*(cos(th)*ra) + Y*(sin(th)*ra); f3 d = norm(fp - o); f3 col = mk(0,0,0), Tr = mk(1,1,1);
            for (uniform int q = 0; q < nj; q++) {                       // sorted near to far
                const uniform float * uniform A = &J[q*24]; uniform float is = 1/A[3]; f3 oo = (o - mk(A[0], A[1], A[2]))*is; f3 lo = mk(oo.x*A[4] + oo.y*A[5] + oo.z*A[6], oo.x*A[7] + oo.y*A[8] + oo.z*A[9], oo.x*A[10] + oo.y*A[11] + oo.z*A[12]); f3 ld = mk(d.x*A[4] + d.y*A[5] + d.z*A[6], d.x*A[7] + d.y*A[8] + d.z*A[9], d.x*A[10] + d.y*A[11] + d.z*A[12]);
                f3 oc = lo - mk(0, A[14], 0); float b = dot(oc, ld), c = dot(oc, oc) - A[15]*A[15]; float h = b*b - c;
                if (h > 0) { h = sqrt(h); float t0 = max(-b - h, .02f), t1 = -b + h; if (t1 > t0) { uniform Bell B; B.P = &PR[((uniform int)A[16])*np*4]; B.n = np; B.a = A[17]; f3 L = mk(U.L.x*A[4] + U.L.y*A[5] + U.L.z*A[6], U.L.x*A[7] + U.L.y*A[8] + U.L.z*A[9], U.L.x*A[10] + U.L.y*A[11] + U.L.z*A[12]);
                    f3 c2 = mk(0,0,0), T2 = mk(1,1,1); jelly(B, V, U, lo, ld, L, t + A[13]*3, A[13], t0, t1, r3, A[18], c2, T2); float fg = exp(-murk*t0*A[3]); col = col + Tr*(c2*fg + bg*(1 - T2)*(1 - fg)); Tr = Tr*(T2*fg + (1 - fg)); } }
                if (Tr.y < .03f) break;
            }
            sum = sum + col; sT = sT + Tr;
        }
        sum = sum*(1.0f/spp); sT = sT*(1.0f/spp); uniform int st = W*3;
        #pragma ignore warning(perf)
        { out[j*st + i*3] = sum.x; out[j*st + i*3 + 1] = sum.y; out[j*st + i*3 + 2] = sum.z; trans[j*st + i*3] = sT.x; trans[j*st + i*3 + 1] = sT.y; trans[j*st + i*3 + 2] = sT.z; }
    }
}
