// KHR_materials_anisotropy: a specular lobe stretched along a direction in the surface, as brushed metal has
// it. Needs brdf.slang and angles.slang before it.

struct Stretch
{
    real along; // GGX alphas
    real across;
    real3 tangent; // unit and in the surface, along the stretch; `bitangent` is across it
    real3 bitangent;
    real n_dot_v;
    real view; // Smith's root for the eye
};

// The direction (cosine, sine) turned by the one in a texel's R and G, which stand for [-1, 1].
inline real2 turned_direction(real2 direction, real red, real green)
{
    const real x = (2.0f * red) - 1.0f;
    const real y = (2.0f * green) - 1.0f;
    const real2 turned = real2((x * direction.x) - (y * direction.y), (x * direction.y) + (y * direction.x));
    return turned;
}

// The stretch's direction before stretch_of takes it into the surface: (x, y) in the frame of the
// interpolated normal and tangent. It is 0 without a tangent.
inline real3 stretch_axis(real3 n, real3 t, real w, real x, real y)
{
    const real3 b = w * cross(n, t);
    return (t * (x * rsqrt(max(dot(t, t), 1e-30f)))) + (b * (y * rsqrt(max(dot(b, b), 1e-30f))));
}

// `rule` is a scene::AnisotropyRule. Without an `axis` in the surface of unit normal `n` the lobe stays round.
// `n_dot_v` is clamped to [1e-4, 1].
inline Stretch stretch_of(real roughness, real strength, real rule, real3 n, real3 v, real n_dot_v, real3 axis)
{
    Stretch s;
    const real3 flat = axis - (n * dot(axis, n));
    const real squared = dot(flat, flat);
    const mask usable = squared > 1e-12f;
    const real3 beside = cross(n, select(abs(n.z) < 0.9f, real3(0.0f, 0.0f, 1.0f), real3(1.0f, 0.0f, 0.0f)));
    s.tangent = normalize(select(usable, flat, beside));
    s.bitangent = cross(n, s.tangent);

    const real alpha = alpha_of(roughness);
    const real strong = select(usable, strength, 0.0f);
    // MaterialX's limit.
    const real q = max(1.0f - strong, 0.02f);
    const real root = sqrt(q);
    const real open_pbr = alpha * sqrt(2.0f / (1.0f + (q * q)));
    const mask gltf = rule < 0.5f;
    const mask standard_surface = rule < 1.5f;
    s.along = select(gltf, lerp(alpha, 1.0f, strong * strong), select(standard_surface, alpha / root, open_pbr));
    s.across = select(gltf, alpha, select(standard_surface, alpha * root, open_pbr * q));
    s.along = min(s.along, 1.0f);
    s.across = max(s.across, alpha_of(0.0f));

    s.n_dot_v = n_dot_v;
    const real x = s.along * dot(s.tangent, v);
    const real y = s.across * dot(s.bitangent, v);
    s.view = sqrt((x * x) + (y * y) + (n_dot_v * n_dot_v));
    return s;
}

// The roughness at which the BRDF table comes closest to the stretched lobe's reflectance.
inline real stretched_roughness(Stretch s)
{
    return sqrt(sqrt(0.5f * ((s.along * s.along) + (s.across * s.across))));
}

// The lobe D V, as specular_lobe gives it for a round one. `l` and `h` are unit; the callers clamp n_dot_l and
// n_dot_h to [0, 1].
inline real stretched_lobe(Stretch s, real3 l, real3 h, real n_dot_l, real n_dot_h)
{
    const real a2 = s.along * s.across;
    const real hx = s.across * dot(s.tangent, h);
    const real hy = s.along * dot(s.bitangent, h);
    const real hz = a2 * n_dot_h;
    // The limit is the least sum a unit `h` gives. Light from exactly behind the eye has none, and its NaN ends here.
    const real w = a2 / max((hx * hx) + (hy * hy) + (hz * hz), a2 * a2);
    const real distribution = a2 * w * w / PI;
    const real lx = s.along * dot(s.tangent, l);
    const real ly = s.across * dot(s.bitangent, l);
    const real sum = (n_dot_l * s.view) + (s.n_dot_v * sqrt((lx * lx) + (ly * ly) + (n_dot_l * n_dot_l)));
    const mask positive = sum > 0.0f;
    return distribution * select(positive, 0.5f / select(positive, sum, 1.0f), 0.0f);
}

struct ArcAngle
{
    real sine;
    real cosine;
};

// The stretched lobe's image of the environment is a sum of blurred reflections. Their half vectors lie in the plane of
// the normal and the tangent at even angles from the normal, so the reflections lie on half a circle, the whole
// streak. The blur is the roughness across.
struct Arc
{
    real3 v;       // toward the eye, turned to the surface's front where the normal faces away
    ArcAngle at;   // from the normal to the current half vector
    ArcAngle step; // from each half vector to the next
    real count;     // whole, 1 to 32
    real roughness; // what every reflection is blurred for
    real narrow;    // the lobe's falloff along the arc
};

inline Arc arc_of(Stretch s, real3 n, real3 v)
{
    Arc a;
    const real facing = dot(n, v);
    a.v = normalize(v + (n * (max(facing, 1e-4f) - facing)));

    const real extent2 = max((s.along * s.along) - (s.across * s.across), 1e-8f);
    const real extent = sqrt(extent2);
    a.narrow = 1.0f / extent2;
    // The first blur level without mirror sharpness, once the stretch has set in.
    a.roughness = max(sqrt(s.across), saturate(extent * 50.0f) * 0.2f);
    // Sharper reflections would show side by side, so they stay one.
    const mask single = a.roughness < 0.2f;

    // From where the reflection meets the surface on one side to where it does on the other, as far as the
    // lobe reaches, in half turns.
    const real middle = arc_tangent2(dot(s.tangent, a.v), s.n_dot_v) * (0.5f / PI);
    const real reach = arc_tangent2(2.5f * extent, 1.0f) / PI;
    const real low = max(middle - 0.25f, -reach);
    const real high = min(middle + 0.25f, reach);
    // The widest step in radians that leaves no gap between two reflections. Between the blur levels, which are at
    // each 0.2, the sharper one decides.
    const real gap = 0.05f + (0.13f * saturate((a.roughness - 0.39f) / 0.01f)) +
                     (0.17f * saturate((a.roughness - 0.52f) / 0.08f));
    a.count = select(single, 1.0f, min(floor((high - low) * PI / gap) + 1.0f, 32.0f));
    const real turn = (high - low) / a.count;
    const real first = select(single, 0.0f, low + (0.5f * turn));
    a.at.sine = sine_of_half_turns(first);
    a.at.cosine = cosine_of_turns(0.5f * first);
    a.step.sine = sine_of_half_turns(turn);
    a.step.cosine = cosine_of_turns(0.5f * turn);
    return a;
}

// The next half vector's angle, to assign to `at`. Intel's Windows driver recurses without end when it compiles a loop that
// assigns the whole Arc.
inline ArcAngle arc_next(Arc a)
{
    ArcAngle next;
    next.sine = (a.at.sine * a.step.cosine) + (a.at.cosine * a.step.sine);
    next.cosine = (a.at.cosine * a.step.cosine) - (a.at.sine * a.step.sine);
    return next;
}

// The unit half vector and the direction it reflects the eye to.
inline real3 arc_half(Arc a, Stretch s, real3 n)
{
    return (n * a.at.cosine) + (s.tangent * a.at.sine);
}
inline real3 arc_light(Arc a, real3 h)
{
    return (h * (2.0f * dot(h, a.v))) - a.v;
}

// The weight of the reflection along `l` = arc_light(a, h): the lobe integrated across the streak, times its
// visibility and N.L, up to a factor that all share. It is above 0 for at least one of an arc's reflections.
inline real arc_weight(Arc a, Stretch s, real3 n, real3 h, real3 l)
{
    const real secant = 1.0f / max(a.at.cosine, 1e-3f);
    const real secant2 = secant * secant;
    const real w = 1.0f + (a.at.sine * a.at.sine * secant2 * a.narrow);
    const real n_dot_l = max(dot(n, l), 1e-4f);
    const real x = s.along * dot(s.tangent, l);
    const real y = s.across * dot(s.bitangent, l);
    const real light = sqrt((x * x) + (y * y) + (n_dot_l * n_dot_l));
    return max(dot(h, a.v), 0.0f) * secant2 * secant * n_dot_l /
           (w * sqrt(w) * ((n_dot_l * s.view) + (s.n_dot_v * light)));
}
