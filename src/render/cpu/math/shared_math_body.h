// The standard functions of the shared-math subset and the vector aliases, written once over the
// aliases. shared_math.h includes this into its scalar and wide namespaces after defining the
// aliases and the lane primitives (select, min, max, abs, floor, sqrt, as_ivec, as_real, to_real,
// trunc_to_ivec). No include guard: it is included twice.

inline real rsqrt(real x) noexcept
{
    return 1.0f / sqrt(x);
}
inline real clamp(real x, real lo, real hi) noexcept
{
    return min(max(x, lo), hi);
}
// NaN gives 0, as on GPUs.
inline real saturate(real x) noexcept
{
    return clamp(x, 0.0f, 1.0f);
}
inline real lerp(real a, real b, real t) noexcept
{
    return a + ((b - a) * t);
}
inline real frac(real x) noexcept
{
    return x - floor(x);
}
inline real sign(real x) noexcept
{
    return select(x > 0.0f, 1.0f, select(x < 0.0f, -1.0f, 0.0f));
}
inline real smoothstep(real edge0, real edge1, real x) noexcept
{
    const real t = saturate((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - (2.0f * t));
}

// 2^x from Cephes exp2f (Stephen L. Moshier, Cephes Math Library 2.2): with n the nearest integer
// to x and f = x - n in [-0.5, 0.5], 2^f = 1 + f P(f), P of degree 5. Relative error at most
// 1.1e-7 for x in [-126, 128) (measured on every float in that range against double exp2).
// Results below 2^-126 are subnormal and lose relative precision as IEEE does; above the float
// range they are infinite; NaN stays NaN.
inline real exp2(real x) noexcept
{
    // The clamp keeps 2^n within two normal factors; NaN becomes -151 here and is restored below.
    const real c = clamp(x, -151.0f, 129.0f);
    const real n = floor(c + 0.5f);
    const real f = c - n;
    real p = 1.535336188319500e-4f;
    p = (p * f) + 1.339887440266574e-3f;
    p = (p * f) + 9.618437357674640e-3f;
    p = (p * f) + 5.550332471162809e-2f;
    p = (p * f) + 2.402264791363012e-1f;
    // A fitted coefficient, near ln 2 but not it.
    p = (p * f) + 6.931472028550421e-1f; // NOLINT(modernize-use-std-numbers)
    p = (p * f) + 1.0f;
    // 2^n as two powers of two that are each normal floats, so the product rounds once into the
    // subnormal range or overflows to infinity.
    // The shifts work on float bit patterns in ivec, as on the Slang side: k >> 1 rounds toward
    // minus infinity (C++20 defines it), and each biased exponent is in [51, 191], so the left
    // shifts stay in range.
    // NOLINTBEGIN(hicpp-signed-bitwise)
    const ivec k = trunc_to_ivec(n);
    const ivec k1 = k >> 1;
    const ivec k2 = k - k1;
    const real r = p * as_real((k1 + 127) << 23) * as_real((k2 + 127) << 23);
    // NOLINTEND(hicpp-signed-bitwise)
    // x == x is false for NaN only.
    return select(x == x, r, x); // NOLINT(misc-redundant-expression)
}

// log2(x) from Cephes log2f (Stephen L. Moshier, Cephes Math Library 2.2): x = 2^e m with m in
// [sqrt(1/2), sqrt(2)), log(m) = t - t^2/2 + t^3 Q(t) with t = m - 1 and Q of degree 8, scaled to
// base 2 as t + y + (t + y) (log2(e) - 1) to keep the leading bits exact. Error at most
// 7.1e-8 max(1, |log2 x|) for every positive finite float, and relative error at most 1.1e-7 for
// x in (0.9, 1.1) (both measured on every such float against double log2). Subnormals are
// scaled up first; 0 gives -inf, negative inputs and NaN give NaN, infinity gives infinity.
inline real log2(real x) noexcept
{
    constexpr sreal inf = std::numeric_limits<sreal>::infinity();
    constexpr sreal nan = std::numeric_limits<sreal>::quiet_NaN();
    const mask subnormal = x < 1.17549435e-38f;
    const ivec bits = as_ivec(select(subnormal, x * 8388608.0f, x));
    // Exponent and mantissa fields of the bit pattern; for negative inputs the result is
    // discarded below.
    // NOLINTBEGIN(hicpp-signed-bitwise)
    real e = to_real(bits >> 23) - select(subnormal, 149.0f, 126.0f);
    real m = as_real((bits & 0x007fffff) | 0x3f000000);
    // NOLINTEND(hicpp-signed-bitwise)
    const mask low = m < 0.707106781186547524f;
    e = select(low, e - 1.0f, e);
    m = select(low, m + m - 1.0f, m - 1.0f);
    const real z = m * m;
    real y = 7.0376836292e-2f;
    y = (y * m) - 1.1514610310e-1f;
    y = (y * m) + 1.1676998740e-1f;
    y = (y * m) - 1.2420140846e-1f;
    y = (y * m) + 1.4249322787e-1f;
    y = (y * m) - 1.6668057665e-1f;
    y = (y * m) + 2.0000714765e-1f;
    y = (y * m) - 2.4999993993e-1f;
    y = (y * m) + 3.3333331174e-1f;
    y = y * m * z;
    y = y - (0.5f * z);
    constexpr sreal log2e_minus_1 = 0.44269504088896340736f;
    real r = y * log2e_minus_1;
    r = r + (m * log2e_minus_1);
    r = r + y;
    r = r + m;
    r = r + e;
    r = select(x > 0.0f, r, select(x == 0.0f, -inf, nan));
    return select(x == inf, inf, r);
}

// x^y as 2^(y log2 x): the errors of both add up, relative to y log2 x in absolute terms.
// Negative x gives NaN, x = 0 gives 0 for y > 0.
inline real pow(real x, real y) noexcept
{
    return exp2(y * log2(x));
}
inline real exp(real x) noexcept
{
    return exp2(x * std::numbers::log2e_v<sreal>);
}

// Vectors. Slang builds them with constructors only, so the C++ side needs no more than that.
struct real2
{
    real x = 0.0f, y = 0.0f;
    real2() = default;
    real2(real a, real b) noexcept : x(a), y(b) {}
    explicit real2(real s) noexcept : x(s), y(s) {}
};
struct real3
{
    real x = 0.0f, y = 0.0f, z = 0.0f;
    real3() = default;
    real3(real a, real b, real c) noexcept : x(a), y(b), z(c) {}
    explicit real3(real s) noexcept : x(s), y(s), z(s) {}
};
struct real4
{
    real x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
    real4() = default;
    real4(real a, real b, real c, real d) noexcept : x(a), y(b), z(c), w(d) {}
    explicit real4(real s) noexcept : x(s), y(s), z(s), w(s) {}
};

template <class V>
concept shared_vector = std::same_as<V, real2> || std::same_as<V, real3> || std::same_as<V, real4>;

template <class F> real2 componentwise(const real2 &a, F f) noexcept
{
    return real2(f(a.x), f(a.y));
}
template <class F> real3 componentwise(const real3 &a, F f) noexcept
{
    return real3(f(a.x), f(a.y), f(a.z));
}
template <class F> real4 componentwise(const real4 &a, F f) noexcept
{
    return real4(f(a.x), f(a.y), f(a.z), f(a.w));
}
template <class F> real2 componentwise(const real2 &a, const real2 &b, F f) noexcept
{
    return real2(f(a.x, b.x), f(a.y, b.y));
}
template <class F> real3 componentwise(const real3 &a, const real3 &b, F f) noexcept
{
    return real3(f(a.x, b.x), f(a.y, b.y), f(a.z, b.z));
}
template <class F> real4 componentwise(const real4 &a, const real4 &b, F f) noexcept
{
    return real4(f(a.x, b.x), f(a.y, b.y), f(a.z, b.z), f(a.w, b.w));
}
template <class F> real2 componentwise(const real2 &a, const real2 &b, const real2 &c, F f) noexcept
{
    return real2(f(a.x, b.x, c.x), f(a.y, b.y, c.y));
}
template <class F> real3 componentwise(const real3 &a, const real3 &b, const real3 &c, F f) noexcept
{
    return real3(f(a.x, b.x, c.x), f(a.y, b.y, c.y), f(a.z, b.z, c.z));
}
template <class F> real4 componentwise(const real4 &a, const real4 &b, const real4 &c, F f) noexcept
{
    return real4(f(a.x, b.x, c.x), f(a.y, b.y, c.y), f(a.z, b.z, c.z), f(a.w, b.w, c.w));
}

// Arithmetic. A scalar operand applies to every component, as in Slang.
template <shared_vector V> V operator+(const V &a, const V &b) noexcept
{
    return componentwise(a, b, [](const real &p, const real &q) SIMD_LAMBDA { return p + q; });
}
template <shared_vector V> V operator-(const V &a, const V &b) noexcept
{
    return componentwise(a, b, [](const real &p, const real &q) SIMD_LAMBDA { return p - q; });
}
template <shared_vector V> V operator*(const V &a, const V &b) noexcept
{
    return componentwise(a, b, [](const real &p, const real &q) SIMD_LAMBDA { return p * q; });
}
template <shared_vector V> V operator/(const V &a, const V &b) noexcept
{
    return componentwise(a, b, [](const real &p, const real &q) SIMD_LAMBDA { return p / q; });
}
template <shared_vector V> V operator-(const V &a) noexcept
{
    return componentwise(a, [](const real &p) SIMD_LAMBDA { return -p; });
}
template <shared_vector V> V operator+(const V &a, const real &b) noexcept
{
    return a + V(b);
}
template <shared_vector V> V operator+(const real &a, const V &b) noexcept
{
    return V(a) + b;
}
template <shared_vector V> V operator-(const V &a, const real &b) noexcept
{
    return a - V(b);
}
template <shared_vector V> V operator-(const real &a, const V &b) noexcept
{
    return V(a) - b;
}
template <shared_vector V> V operator*(const V &a, const real &b) noexcept
{
    return a * V(b);
}
template <shared_vector V> V operator*(const real &a, const V &b) noexcept
{
    return V(a) * b;
}
template <shared_vector V> V operator/(const V &a, const real &b) noexcept
{
    return a / V(b);
}
template <shared_vector V> V operator/(const real &a, const V &b) noexcept
{
    return V(a) / b;
}

template <shared_vector V> V select(const mask &m, const V &a, const V &b) noexcept
{
    return componentwise(a, b, [&m](const real &p, const real &q) SIMD_LAMBDA { return select(m, p, q); });
}

template <shared_vector V> V abs(const V &v) noexcept
{
    return componentwise(v, [](const real &c) SIMD_LAMBDA { return abs(c); });
}
template <shared_vector V> V floor(const V &v) noexcept
{
    return componentwise(v, [](const real &c) SIMD_LAMBDA { return floor(c); });
}
template <shared_vector V> V frac(const V &v) noexcept
{
    return componentwise(v, [](const real &c) SIMD_LAMBDA { return frac(c); });
}
template <shared_vector V> V sqrt(const V &v) noexcept
{
    return componentwise(v, [](const real &c) SIMD_LAMBDA { return sqrt(c); });
}
template <shared_vector V> V rsqrt(const V &v) noexcept
{
    return componentwise(v, [](const real &c) SIMD_LAMBDA { return rsqrt(c); });
}
template <shared_vector V> V exp(const V &v) noexcept
{
    return componentwise(v, [](const real &c) SIMD_LAMBDA { return exp(c); });
}
template <shared_vector V> V exp2(const V &v) noexcept
{
    return componentwise(v, [](const real &c) SIMD_LAMBDA { return exp2(c); });
}
template <shared_vector V> V log2(const V &v) noexcept
{
    return componentwise(v, [](const real &c) SIMD_LAMBDA { return log2(c); });
}
template <shared_vector V> V sign(const V &v) noexcept
{
    return componentwise(v, [](const real &c) SIMD_LAMBDA { return sign(c); });
}
template <shared_vector V> V saturate(const V &v) noexcept
{
    return componentwise(v, [](const real &c) SIMD_LAMBDA { return saturate(c); });
}

template <shared_vector V> V min(const V &a, const V &b) noexcept
{
    return componentwise(a, b, [](const real &p, const real &q) SIMD_LAMBDA { return min(p, q); });
}
template <shared_vector V> V min(const V &a, const real &b) noexcept
{
    return min(a, V(b));
}
template <shared_vector V> V min(const real &a, const V &b) noexcept
{
    return min(V(a), b);
}
template <shared_vector V> V max(const V &a, const V &b) noexcept
{
    return componentwise(a, b, [](const real &p, const real &q) SIMD_LAMBDA { return max(p, q); });
}
template <shared_vector V> V max(const V &a, const real &b) noexcept
{
    return max(a, V(b));
}
template <shared_vector V> V max(const real &a, const V &b) noexcept
{
    return max(V(a), b);
}
template <shared_vector V> V pow(const V &a, const V &b) noexcept
{
    return componentwise(a, b, [](const real &p, const real &q) SIMD_LAMBDA { return pow(p, q); });
}
template <shared_vector V> V pow(const V &a, const real &b) noexcept
{
    return pow(a, V(b));
}

template <shared_vector V> V clamp(const V &x, const V &lo, const V &hi) noexcept
{
    return componentwise(
        x, lo, hi, [](const real &p, const real &q, const real &r) SIMD_LAMBDA { return clamp(p, q, r); }
    );
}
template <shared_vector V> V clamp(const V &x, const real &lo, const real &hi) noexcept
{
    return clamp(x, V(lo), V(hi));
}
template <shared_vector V> V lerp(const V &a, const V &b, const V &t) noexcept
{
    return componentwise(
        a, b, t, [](const real &p, const real &q, const real &r) SIMD_LAMBDA { return lerp(p, q, r); }
    );
}
template <shared_vector V> V lerp(const V &a, const V &b, const real &t) noexcept
{
    return lerp(a, b, V(t));
}
template <shared_vector V> V smoothstep(const V &edge0, const V &edge1, const V &x) noexcept
{
    return componentwise(
        edge0, edge1, x, [](const real &p, const real &q, const real &r) SIMD_LAMBDA { return smoothstep(p, q, r); }
    );
}
template <shared_vector V> V smoothstep(const real &edge0, const real &edge1, const V &x) noexcept
{
    return smoothstep(V(edge0), V(edge1), x);
}

inline real dot(const real2 &a, const real2 &b) noexcept
{
    return (a.x * b.x) + (a.y * b.y);
}
inline real dot(const real3 &a, const real3 &b) noexcept
{
    return (a.x * b.x) + (a.y * b.y) + (a.z * b.z);
}
inline real dot(const real4 &a, const real4 &b) noexcept
{
    return (a.x * b.x) + (a.y * b.y) + (a.z * b.z) + (a.w * b.w);
}
inline real3 cross(const real3 &a, const real3 &b) noexcept
{
    return { (a.y * b.z) - (a.z * b.y), (a.z * b.x) - (a.x * b.z), (a.x * b.y) - (a.y * b.x) };
}
template <shared_vector V> real length(const V &v) noexcept
{
    return sqrt(dot(v, v));
}
template <shared_vector V> V normalize(const V &v) noexcept
{
    return v * rsqrt(dot(v, v));
}
