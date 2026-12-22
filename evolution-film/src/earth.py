"""Shot 1 - the Earth from space, built only from real satellite imagery.

Far view  : Himawari-9 full-disk scans, 20 minutes apart, 18:50 -> 00:50 UTC on 1-2 July 2026
Mid view  : the 00:40 UTC scan at 1 km and 0.5 km
Near view : Sentinel-2 swath of 00:47 UTC (100 m / 30 m / 10 m)
Everything is projected onto the WGS84 ellipsoid and seen through one continuously falling camera.
"""
import numpy as np, math, os, sys, glob, time
from numba import njit, prange

RE, RP = 6378.137, 6356.7523           # km
TLON, TLAT = 144.898, -1.5344          # dive target: open water just west of Hermit atoll
W, H = 1920, 1080
FPS = 24
Q = 40000.0

# ---------------------------------------------------------------- geometry helpers
@njit(fastmath=True, inline='always')
def geos_px(lat, lon, scale):
    """geodetic lat/lon (rad) -> Himawari 1 km column/row, scaled (scale=1 -> 1 km grid). Returns visible flag too"""
    phi = math.atan(0.993305616 * math.tan(lat))
    rl = RP / math.sqrt(1 - 0.00669438444 * math.cos(phi) ** 2)
    dl = lon - 140.7 * math.pi / 180
    r1 = 42164.0 - rl * math.cos(phi) * math.cos(dl)
    r2 = -rl * math.cos(phi) * math.sin(dl)
    r3 = rl * math.sin(phi)
    rn = math.sqrt(r1 * r1 + r2 * r2 + r3 * r3)
    x = math.atan(-r2 / r1); y = math.asin(-r3 / rn)
    k = 40932549.0 / 65536.0 * 180 / math.pi
    vis = r1 * (rl * math.cos(phi) * math.cos(dl)) - r2 * r2 - r3 * r3 > 0
    return (5500.5 + x * k - 1) * scale, (5500.5 + y * k - 1) * scale, vis

@njit(fastmath=True, inline='always')
def utm55s(lat, lon):
    """geodetic (rad) -> EPSG:32755 metres (series good to < 1 m here)"""
    a = 6378137.0; e2 = 0.00669438; k0 = 0.9996; ep = e2 / (1 - e2)
    l0 = 147 * math.pi / 180
    s, c, t = math.sin(lat), math.cos(lat), math.tan(lat)
    N = a / math.sqrt(1 - e2 * s * s); T = t * t; C = ep * c * c; A = c * (lon - l0)
    M = a * ((1 - e2 / 4 - 3 * e2**2 / 64) * lat - (3 * e2 / 8 + 3 * e2**2 / 32) * math.sin(2 * lat) + (15 * e2**2 / 256) * math.sin(4 * lat))
    E = k0 * N * (A + (1 - T + C) * A**3 / 6) + 500000
    Nn = k0 * (M + N * t * (A * A / 2 + (5 - T + 9 * C) * A**4 / 24)) + 1e7
    return E, Nn

@njit(fastmath=True, inline='always')
def cr(t):
    return (-.5*t+t*t-.5*t**3, 1-2.5*t*t+1.5*t**3, .5*t+2*t*t-1.5*t**3, -.5*t*t+.5*t**3)

@njit(fastmath=True)
def samp(img, x, y, out):
    """Catmull-Rom lookup, clamped to the local min/max so clouds never ring"""
    h, w, _ = img.shape
    if x < 1 or y < 1 or x > w - 3 or y > h - 3:
        out[0] = out[1] = out[2] = 0.0; return False
    ix, iy = int(x), int(y); wx, wy = cr(x - ix), cr(y - iy)
    for c in range(3):
        v = 0.0
        for j in range(4):
            r = 0.0
            for i in range(4): r += wx[i] * img[iy + j - 1, ix + i - 1, c]
            v += wy[j] * r
        a = img[iy, ix, c]; b = img[iy, ix+1, c]; d = img[iy+1, ix, c]; e = img[iy+1, ix+1, c]
        lo = min(a, b, d, e); hi = max(a, b, d, e); m = 0.35 * (hi - lo)
        out[c] = min(max(v, lo - m), hi + m)
    return True

@njit(fastmath=True)
def pyr(levels, nl, x, y, lod, out, tmp):
    lod = min(max(lod, 0.0), nl - 1.0); l0 = int(lod); f = lod - l0
    s = 1.0 / (1 << l0)
    ok = samp(levels[l0], (x + .5) * s - .5, (y + .5) * s - .5, out)
    if f > 0.02 and l0 + 1 < nl:
        s *= .5
        ok2 = samp(levels[l0 + 1], (x + .5) * s - .5, (y + .5) * s - .5, tmp)
        if ok and ok2:
            for c in range(3): out[c] = out[c] * (1 - f) + tmp[c] * f
    return ok

@njit(fastmath=True, inline='always')
def sstep(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0); return t * t * (3 - 2 * t)

@njit(fastmath=True, inline='always')
def illum(mu):
    """day-side brightness as a function of cos(sun zenith), soft across the terminator"""
    return math.log1p(math.exp(mu * 26.0)) / 26.0

@njit(fastmath=True, inline='always')
def rayl(tau, mu0, muv, cosT):
    m0 = max(mu0, .015); mv = max(muv, .035)
    return 1.12 * .75 * (1 + cosT * cosT) / (4 * (m0 + mv)) * m0 * (1 - math.exp(-tau * (1 / m0 + 1 / mv))) * sstep(-.06, .06, mu0)

@njit(parallel=True, fastmath=True)
def render(out, P, X, Y, Z, fov, A, B, IA, IB, f, sunA, sunB, sunN, lap_w, H1, n1, H5, n5, off5,
           S100, s100n, S30, s30n, S10, s10n, gain, bias, haze_keep, ss, COV, VEG, glr, camh, WAVE, wt):
    h, w, _ = out.shape
    tanf = math.tan(fov / 2); nA = len(A)
    for j in prange(h):
        c = np.zeros(3); t1 = np.zeros(3); t2 = np.zeros(3); t3 = np.zeros(3); acc = np.zeros(3)
        for i in range(w):
            acc[:] = 0
            for s in range(ss * ss):
                u = ((i + (s % ss + .5) / ss) / w * 2 - 1) * tanf * w / h; v = (1 - (j + (s // ss + .5) / ss) / h * 2) * tanf
                dx = Z[0] + u * X[0] + v * Y[0]; dy = Z[1] + u * X[1] + v * Y[1]; dz = Z[2] + u * X[2] + v * Y[2]
                n = 1 / math.sqrt(dx*dx + dy*dy + dz*dz); dx *= n; dy *= n; dz *= n
                # ellipsoid hit
                k = RE / RP
                ox, oy, oz = P[0], P[1], P[2] * k; ex, ey, ez = dx, dy, dz * k
                a = ex*ex + ey*ey + ez*ez; b = ox*ex + oy*ey + oz*ez; cc = ox*ox + oy*oy + oz*oz - RE*RE
                D = b*b - a*cc
                if D <= 0:
                    # atmosphere limb: closest approach altitude
                    tc = -b / a
                    if tc > 0:
                        px, py, pz = ox + ex*tc, oy + ey*tc, oz + ez*tc
                        r = math.sqrt(px*px + py*py + pz*pz); alt = r - RE
                        mu = (px*sunN[0] + py*sunN[1] + pz*sunN[2]) / r
                        li = illum(mu + .03) * 1.0
                        g = math.exp(-alt / 13.0); g2 = math.exp(-alt / 26.0)
                        acc[0] += li * (.10*g + .00*g2); acc[1] += li * (.20*g + .02*g2); acc[2] += li * (.34*g + .07*g2)
                    continue
                t = (-b - math.sqrt(D)) / a
                x, y, z = P[0] + dx*t, P[1] + dy*t, P[2] + dz*t
                lon = math.atan2(y, x); lat = math.atan(z / math.hypot(x, y) / 0.99330562)
                nx, ny, nz = math.cos(lat)*math.cos(lon), math.cos(lat)*math.sin(lon), math.sin(lat)
                muv = -(dx*nx + dy*ny + dz*nz)
                foot = t * 2 * tanf / h / (ss if ss > 1 else 1.4)          # km per sample at nadir
                mu = nx*sunN[0] + ny*sunN[1] + nz*sunN[2]
                # the satellite cannot see past ~80 deg from its nadir: mirror the last ring of real cloud outward
                sx, sy = -0.77384, 0.63338; cps = nx*sx + ny*sy; mx, my, mz = nx, ny, nz; la2, lo2 = lat, lon
                if cps < 0.2419:
                    sp = math.sqrt(max(1 - cps*cps, 1e-9)); tx, ty, tz = (nx - sx*cps)/sp, (ny - sy*cps)/sp, nz/sp
                    ps = 2 * 1.32648 - math.acos(cps); mx, my, mz = sx*math.cos(ps) + tx*math.sin(ps), sy*math.cos(ps) + ty*math.sin(ps), tz*math.sin(ps)
                    la2 = math.asin(mz); lo2 = math.atan2(my, mx)
                gx, gy, vis = geos_px(la2, lo2, 1.0)
                mu2 = mx*sunN[0] + my*sunN[1] + mz*sunN[2]
                c[:] = 0
                if vis:
                    if lap_w > 0:
                        lod = math.log2(max(foot / 4.0, 1.0))
                        pyr(A, nA, (gx - 1.5) / 4, (gy - 1.5) / 4, lod, t1, t2); a0, a1, a2 = t1[0], t1[1], t1[2]
                        pyr(B, nA, (gx - 1.5) / 4, (gy - 1.5) / 4, lod, t1, t2)
                        ia = illum(mx*sunA[0] + my*sunA[1] + mz*sunA[2]); ib = illum(mx*sunB[0] + my*sunB[1] + mz*sunB[2])
                        q = illum(mu) / ((1 - f) * ia + f * ib + 2e-3) * lap_w
                        c[0] += q * ((1-f)*a0 + f*t1[0]); c[1] += q * ((1-f)*a1 + f*t1[1]); c[2] += q * ((1-f)*a2 + f*t1[2])
                    if lap_w < 1:
                        pyr(H1, n1, gx, gy, math.log2(max(foot, 1.0)), t1, t2)
                        w5 = 1 - sstep(.75, 1.3, foot)
                        if w5 > 0:
                            x5, y5 = gx*2 + .5 - off5[1], gy*2 + .5 - off5[0]
                            e = min(x5, y5, H5[0].shape[1] - x5, H5[0].shape[0] - y5); w5 *= sstep(60., 400., e)
                            if w5 > 0:
                                a0, a1, a2 = t1[0], t1[1], t1[2]
                                pyr(H5, n5, x5, y5, math.log2(max(foot / .5, 1.0)), t1, t2)
                                t1[0] = a0*(1-w5) + t1[0]*w5; t1[1] = a1*(1-w5) + t1[1]*w5; t1[2] = a2*(1-w5) + t1[2]*w5
                        q = (1 - lap_w) / Q * (illum(mu) / (illum(mu2) + 1e-4) if cps < 0.2419 else 1.0)
                        for ch in range(3): c[ch] += q * t1[ch]
                # Sentinel-2 insert
                ws = 1 - sstep(.45, 1.1, foot)
                if ws > 0:
                    E, Nn = utm55s(lat, lon)
                    fm = foot * 1000
                    xs, ys = (E - 130000) / 100 - .5, (9980000 - Nn) / 100 - .5
                    ok = pyr(S100, s100n, xs, ys, math.log2(max(fm / 100, 1.0)), t1, t2)
                    if not (ok and t1[2] > 1): ws = 0.0
                    else:
                        cx, cy = xs/8, ys/8; ii, jj = min(int(cx), COV.shape[1]-2), min(int(cy), COV.shape[0]-2); fx, fy = cx-ii, cy-jj
                        ws *= (COV[jj,ii]*(1-fx)+COV[jj,ii+1]*fx)*(1-fy) + (COV[jj+1,ii]*(1-fx)+COV[jj+1,ii+1]*fx)*fy
                        if fm < 95:
                            x3, y3 = (E - 200000) / 30 - .5, (9905000 - Nn) / 30 - .5
                            e = min(x3, y3, 5000 - x3, 5000 - y3); w3 = sstep(20, 300, e) * (1 - sstep(60, 95, fm))
                            if w3 > 0:
                                a0, a1, a2 = t1[0], t1[1], t1[2]; pyr(S30, s30n, x3, y3, math.log2(max(fm / 30, 1.0)), t1, t2)
                                t1[0] = a0*(1-w3)+t1[0]*w3; t1[1] = a1*(1-w3)+t1[1]*w3; t1[2] = a2*(1-w3)+t1[2]*w3
                        if fm < 29:
                            x1, y1 = (E - 253000) / 10 - .5, (9858000 - Nn) / 10 - .5
                            e = min(x1, y1, 5600 - x1, 5600 - y1); w3 = sstep(20, 300, e) * (1 - sstep(18, 29, fm))
                            if w3 > 0:
                                a0, a1, a2 = t1[0], t1[1], t1[2]; pyr(S10, s10n, x1, y1, math.log2(max(fm / 10, 1.0)), t1, t2)
                                t1[0] = a0*(1-w3)+t1[0]*w3; t1[1] = a1*(1-w3)+t1[1]*w3; t1[2] = a2*(1-w3)+t1[2]*w3
                        if fm < 60:
                            wn = 1 - sstep(30, 60, fm)
                            # ground layer: water where a cloud would sit directly below its own image
                            br = t1[0]; ca = sstep(420, 1500, br) * sstep(.70, .95, br / (t1[2] + 1)); bg0, bg1, bg2 = 195., 243., 385.
                            for ch in range(3): t1[ch] = t1[ch]*(1-ca*wn) + ca*wn*(bg0 if ch == 0 else (bg1 if ch == 1 else bg2))
                            # swell: slope-driven brightness, two scales of a real wave spectrum
                            n0 = WAVE.shape[0]; u1, v1 = (E / 2.6 + wt*3.0) , (Nn / 2.6 + wt*1.0); u2, v2 = E / 11.3 + wt*.8, Nn / 11.3 + wt*.2
                            sw = (WAVE[int(v1) % n0, int(u1) % n0] * (1 - sstep(4, 11, fm)) + 1.2*WAVE[int(v2) % n0, int(u2) % n0] * (1 - sstep(14, 40, fm))) * wn
                            for ch in range(3): t1[ch] += (1 - ca) * sw * 34
                            # cloud layer, seen along the ray at 1.2 km altitude
                            k2 = (muv * 1.2) ; tq = t - 1.2 / max(muv, .2); xq, yq, zq = P[0] + dx*tq, P[1] + dy*tq, P[2] + dz*tq
                            lo3 = math.atan2(yq, xq); la3 = math.atan(zq / math.hypot(xq, yq) / 0.99330562); E3, N3 = utm55s(la3, lo3)
                            xc, yc = (E3 - 253000) / 10 - .5, (9858000 - N3) / 10 - .5
                            if fm < 29 and pyr(S10, s10n, xc, yc, math.log2(max(fm / 10, 1.0)), t2, t3): pass
                            else: pyr(S30, s30n, (E3 - 200000) / 30 - .5, (9905000 - N3) / 30 - .5, math.log2(max(fm / 30, 1.0)), t2, t3)
                            br = t2[0]; cb = sstep(330, 1700, br) * sstep(.62, .92, br / (t2[2] + 1)) * wn
                            for ch in range(3): t1[ch] = t1[ch]*(1-cb) + cb*max(t2[ch], br*.95)
                        for ch in range(3): c[ch] = c[ch]*(1-ws) + ws * (gain[ch]*t1[ch] + bias[ch])
                # replace the satellite's own molecular haze by a thinner one seen from *our* camera
                kx, ky = 42164*sx - mx*RE, 42164*sy - my*RE; kz = -mz*RE; kn = 1/math.sqrt(kx*kx + ky*ky + kz*kz); kx *= kn; ky *= kn; kz *= kn
                mvs = max(kx*mx + ky*my + kz*mz, .02); cts = kx*sunN[0] + ky*sunN[1] + kz*sunN[2]; ctc = -(dx*sunN[0] + dy*sunN[1] + dz*sunN[2])
                lum = c[0]; cl = 1 - .85 * sstep(.09, .42, lum / max(illum(mu), .08))
                ps0 = rayl(.052, mu2, mvs, cts)*cl; ps1 = rayl(.140, mu2, mvs, cts)*cl; ps2 = rayl(.185, mu2, mvs, cts)*cl
                pc0 = rayl(.052, mu, muv, ctc)*cl; pc1 = rayl(.100, mu, muv, ctc)*cl; pc2 = rayl(.195, mu, muv, ctc)*cl
                g0, g1, g2 = max(c[0] - .95*ps0, 0.), max(c[1] - .97*ps1, 0.), max(c[2] - .90*ps2, 0.)
                gl = min(g0, g1) * (1 - sstep(.015, .06, min(g0, g1))) * .62 * glr; g0 -= gl; g1 -= gl; g2 -= gl*.6
                ld = max(g0 - g1, 0.) * cl; g1 += .40 * ld; g2 -= .22 * ld                                  # the 0.51 um band misses the yellow-green of land
                if vis and ws < 1:
                    vx, vy = int(gx + .5), int(gy + .5)
                    if 0 <= vx < VEG.shape[1] and 0 <= vy < VEG.shape[0]:
                        vg = VEG[vy, vx] / 255. * cl * (1 - ws) * illum(mu)
                        g0 -= .30*vg*g0; g1 += .026*vg; g2 -= .35*vg*g2
                c[0] = g0 + haze_keep*pc0; c[1] = g1*.985 + haze_keep*pc1; c[2] = g2*1.0 + haze_keep*pc2
                for ch in range(3): acc[ch] += max(c[ch], 0.0)
            q = 1.0 / (ss * ss)
            out[j, i, 0] = acc[0]*q; out[j, i, 1] = acc[1]*q; out[j, i, 2] = acc[2]*q

def mips(a, n):
    r = [np.ascontiguousarray(a.astype('f4'))]
    for _ in range(n - 1):
        a = r[-1]; h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
        r.append(np.ascontiguousarray(a[:h, :w].reshape(h//2, 2, w//2, 2, 3).mean((1, 3))))
    return tuple(r)

def sun_dir(utc_h):                    # 2 July: declination 23.0 deg, equation of time -4 min
    dec = math.radians(23.0); lon = math.radians((12 + 4/60 - utc_h) * 15)
    return np.array([math.cos(dec)*math.cos(lon), math.cos(dec)*math.sin(lon), math.sin(dec)])

def ll(lon, lat): lon, lat = math.radians(lon), math.radians(lat); return np.array([math.cos(lat)*math.cos(lon), math.cos(lat)*math.sin(lon), math.sin(lat)])

# ---------------------------------------------------------------- data
D = os.path.dirname(os.path.abspath(__file__)) + '/'
def load(full=True):
    from PIL import Image, ImageFilter
    d = {}
    d['S100'] = mips(np.load(D+'s2/m100.npy'), 4); d['S30'] = mips(np.load(D+'s2/m30.npy'), 3); d['S10'] = mips(np.load(D+'s2/m10.npy'), 3)
    cov = (np.load(D+'s2/m100.npy')[..., 2] > 0)[:4800, :3400].reshape(600, 8, 425, 8).mean((1, 3))
    im = Image.fromarray(((cov > .99) * 255).astype('u1')).filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MinFilter(9)).filter(ImageFilter.GaussianBlur(9))
    d['COV'] = np.asarray(im).astype('f4') / 255
    d['VEG'] = np.load(D+'hima/veg.npy')
    n = 1024; r = np.random.default_rng(3); k = np.fft.fftfreq(n) * n; kx, ky = np.meshgrid(k, k); kk = np.hypot(kx, ky) + 1e-6
    sp = np.exp(-(22 / kk) ** 2) * kk ** -1.35 * (.12 + np.abs((kx * .93 + ky * .37) / kk) ** 5); g = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * sp).real
    d['WAVE'] = (g / g.std()).astype('f4')
    if full and os.path.exists(D+'hima/full_r.npy') and os.path.exists(D+'hima/full_b.npy'):
        rgb = np.stack([np.load(D+f'hima/full_{c}.npy') for c in 'rgb'], -1)
        d['H1'] = mips(rgb, 4)
        r5 = np.load(D+'hima/r05_crop.npy').astype('f4'); lo = d['H1'][0][4500:6700, 4900:7100]
        up = np.repeat(np.repeat(lo, 2, 0), 2, 1); up = (up + np.roll(up, 1, 0) + np.roll(up, 1, 1) + np.roll(np.roll(up, 1, 0), 1, 1)) / 4
        ratio = np.clip((r5 + 400) / (up[..., 0] + 400), .4, 2.5)[..., None]
        base = np.array([0, 1900, 2900], 'f4')            # keep the haze unsharpened, sharpen the cloud part
        d['H5'] = mips(np.maximum(up - base, 0) * ratio + np.minimum(up, base), 2)
    else:
        d['H1'] = mips(np.zeros((64, 64, 3), 'f4'), 2); d['H5'] = mips(np.zeros((64, 64, 3), 'f4'), 2)
    return d

def slots():
    r = []
    for f in sorted(glob.glob(D+'hima/lapse_*_*.npy')):
        a = os.path.basename(f)[6:-4].split('_'); h = int(a[1][:2]) + int(a[1][2:]) / 60 + (24 if a[0] == '20260702' else 0); r.append((h, f))
    return r

# ---------------------------------------------------------------- camera
T = 22.0
def smooth(a, b, x): x = min(max((x - a) / (b - a), 0), 1); return x*x*x*(x*(6*x-15)+10)
_t = np.linspace(0, T, 2201)
_v = np.array([.05 + .95*smooth(3.0, 12.5, t) - .62*smooth(16.5, 22.0, t) for t in _t]); _c = np.concatenate([[0], np.cumsum((_v[1:] + _v[:-1]) / 2 * np.diff(_t))])
H0, H1_ = 35500.0, 9.5
def camera(t):
    h = H0 * math.exp(math.log(H1_ / H0) * np.interp(t, _t, _c) / _c[-1])
    s = smooth(0, 14.0, t)
    lon, lat = 127 + (TLON - 127) * s, 12 + (TLAT - 12) * s
    n = ll(lon, lat); P = n * (RE + h)
    tgt = ll(TLON, TLAT) * RE
    k = smooth(2.0, 13.0, t)
    look = tgt * k + (1 - k) * (np.array([0., 0, 0]) + np.cross(n, [0, 0, 1.]) * -1500 + np.array([0, 0, 700.]))
    Z = look - P; Z /= np.linalg.norm(Z)
    roll = math.radians(-24 + 52 * smooth(0, 22, t))
    up = np.array([0, 0, 1.]); X = np.cross(Z, up); X /= np.linalg.norm(X); Y = np.cross(X, Z)
    X, Y = X*math.cos(roll) + Y*math.sin(roll), Y*math.cos(roll) - X*math.sin(roll)
    utc = 18.85 + (24.667 - 18.85) * smooth(-3.0, 9.5, t) if t < 9.5 else 24.667
    utc = 18.85 + (24.667 - 18.85) * min(max((smooth(-4.0, 10.0, t) - smooth(-4.0, 10.0, 0)) / (1 - smooth(-4.0, 10.0, 0)), 0), 1)
    return P, X, Y, Z, h, utc
FOV = math.radians(24)
GAIN = np.array([5.05e-05, 4.83e-05, 4.95e-05]); BIAS = np.array([.0255, .0577, .0772])

def stars(img, X, Y, Z, P=None, ss_seed=7):
    """background stars with a natural brightness distribution, drawn as sub-pixel points"""
    h, w, _ = img.shape; r = np.random.default_rng(ss_seed); n = 26000
    d = r.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
    mag = 10 ** (-0.4 * (9.0 + np.log10(r.random(n) + 1e-9) / .51)); mag = np.minimum(mag / 10 ** (-0.4 * 9.0), 160)
    tc = r.normal(size=n); col = np.stack([1 + .16*tc, 1 + 0*tc, 1 - .20*tc], 1).clip(.5, 1.5)
    if P is not None: d = d[(d @ (-P / np.linalg.norm(P))) < math.sqrt(max(1 - ((RE + 25) / np.linalg.norm(P)) ** 2, 0.))]
    mag, col = mag[:len(d)], col[:len(d)]
    z = d @ Z; v = z > .5; d, mag, col, z = d[v], mag[v], col[v], z[v]
    f = 1 / math.tan(FOV / 2); x = (d @ X / z * f * h / w + 1) / 2 * w - .5; y = (1 - d @ Y / z * f) / 2 * h - .5
    k = (x > 2) & (y > 2) & (x < w - 3) & (y < h - 3); x, y, mag, col = x[k], y[k], mag[k], col[k]
    ix, iy = x.astype(int), y.astype(int); o = np.zeros_like(img); sg = .62 * h / 1080 + .15
    for dy in range(-2, 4):
        for dx in range(-2, 4):
            g = np.exp(-((ix + dx - x) ** 2 + (iy + dy - y) ** 2) / (2 * sg * sg))
            m = (ix+dx >= 0) & (ix+dx < w) & (iy+dy >= 0) & (iy+dy < h)
            np.add.at(o, (iy[m] + dy, ix[m] + dx), (g[:, None] * mag[:, None] * col)[m] * .011)
    return o

def frame(d, sl, t, w=W, h=H, ss=2):
    P, X, Y, Z, alt, utc = camera(t)
    hs = np.array([s[0] for s in sl]); i = int(np.clip(np.searchsorted(hs, utc) - 1, 0, len(hs) - 2))
    for k in (i, i + 1):
        if k not in d.setdefault('lap', {}): d['lap'][k] = mips(np.load(sl[k][1]), 3)
    for k in list(d['lap']):
        if k < i or k > i + 1: del d['lap'][k]
    f = float(np.clip((utc - hs[i]) / (hs[i+1] - hs[i]), 0, 1))
    lap = 1.0 - smooth(9.2, 10.4, t) if d['H1'][0].shape[0] > 100 else 1.0
    img = np.zeros((h, w, 3), 'f4')
    keep = .62 - .42 * smooth(7, 17, t)
    bias = BIAS * (1 - .0 * smooth(14, 20, t))
    render(img, P, X, Y, Z, FOV, d['lap'][i], d['lap'][i+1], 0., 0., f, sun_dir(hs[i]), sun_dir(hs[i+1]), sun_dir(utc), lap, d['H1'], len(d['H1']), d['H5'], len(d['H5']), np.array([9000, 9800]),
           d['S100'], len(d['S100']), d['S30'], len(d['S30']), d['S10'], len(d['S10']), GAIN, bias, keep, ss, d['COV'], d['VEG'], smooth(11.0, 14.5, t), alt, d['WAVE'], t)
    return img, (P, X, Y, Z, alt, utc)

def tone(x, exposure=1.05):
    """filmic curve (ACES-type fit): white clouds with detail, deep ocean"""
    x = np.maximum(x * exposure, 0); l = (x @ np.array([.25, .60, .15], 'f4'))[..., None]; x = np.maximum(l + (x - l) * 1.12, 0)
    a = np.clip(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14), 0, 1)
    return np.where(a <= .0031308, a * 12.92, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - .055)

@njit(parallel=True, fastmath=True)
def zoomblur(img, s, a, n):
    """shutter blur for a camera falling along its own axis (scale s, roll a, per frame)"""
    h, w, _ = img.shape; o = np.empty_like(img); cx, cy = (w - 1) / 2, (h - 1) / 2
    for j in prange(h):
        for i in range(w):
            r = g = b = 0.0; x, y = i - cx, j - cy
            for k in range(n):
                f = ((k + .5) / n - .5) * .55; sc = math.exp(math.log(s) * f); ca, sa = math.cos(a * f) * sc, math.sin(a * f) * sc
                u, v = min(max(cx + x * ca - y * sa, 0), w - 1.001), min(max(cy + x * sa + y * ca, 0), h - 1.001); iu, iv = int(u), int(v); fu, fv = u - iu, v - iv
                w00, w10, w01, w11 = (1-fu)*(1-fv), fu*(1-fv), (1-fu)*fv, fu*fv
                r += img[iv,iu,0]*w00 + img[iv,iu+1,0]*w10 + img[iv+1,iu,0]*w01 + img[iv+1,iu+1,0]*w11
                g += img[iv,iu,1]*w00 + img[iv,iu+1,1]*w10 + img[iv+1,iu,1]*w01 + img[iv+1,iu+1,1]*w11
                b += img[iv,iu,2]*w00 + img[iv,iu+1,2]*w10 + img[iv+1,iu,2]*w01 + img[iv+1,iu+1,2]*w11
            o[j,i,0] = r/n; o[j,i,1] = g/n; o[j,i,2] = b/n
    return o

def writer(path, w=W, h=H, fps=FPS):
    import subprocess
    return subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb48le','-s',f'{w}x{h}','-r',str(fps),'-i','-','-c:v','ffv1','-level','3','-slices','12','-pix_fmt','gbrp12le',path], stdin=subprocess.PIPE)

def final(t, d, sl):
    img, cam = frame(d, sl, t, W, H, 2 if t < 10.8 else 1); st = stars(img, *cam[1:4], cam[0]); img = img + st
    h2 = camera(t + 1/FPS)[4]; img = zoomblur(img, cam[4] / h2, math.radians(52) * (smooth(0, 22, t + 1/FPS) - smooth(0, 22, t)), 12) if t > 7 else img
    return img, cam

if __name__ == '__main__' and sys.argv[1] == 'render':
    d = load(); sl = slots(); n = int(T * FPS) + 14; ff = writer(sys.argv[2]); t0 = time.time(); k0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    for k in range(k0, n):
        img, cam = final(k / FPS, d, sl); ff.stdin.write((np.clip(tone(img), 0, 1) * 65535 + .5).astype('<u2').tobytes())
        if k % 24 == 0: print(k, '/', n, 'alt %.0f' % cam[4], round((time.time() - t0) / (k - k0 + 1), 2), 's/frame', flush=True)
    ff.stdin.close(); ff.wait(); print('DONE', flush=True); sys.exit()
if __name__ == '__main__':
    from PIL import Image
    d = load(); sl = slots(); print('slots', len(sl), 'full', d['H1'][0].shape)
    ts = [float(x) for x in sys.argv[1].split(',')]; w, h = 960, 540; ims = []
    for t in ts:
        t0 = time.time(); img, cam = frame(d, sl, t, w, h, 1); hit = img.sum(-1) > 0
        img = img + stars(img, *cam[1:4], cam[0])
        ims.append((tone(img) * 255).astype('u1')); print(t, 'alt %.0f km utc %.2f' % cam[4:], round(time.time() - t0, 2), 's')
    n = 3; rows = [np.concatenate(ims[i:i+n] + [np.zeros_like(ims[0])] * (n - len(ims[i:i+n])), 1) for i in range(0, len(ims), n)]
    Image.fromarray(np.concatenate(rows)).resize((1920, int(1920 * len(rows) * h / (n * w))), Image.LANCZOS).save(sys.argv[2])
