// The sRGB transfer functions of IEC 61966-2-1, exact piecewise form: linear below the knee, a 2.4
// power above it. Inputs above 1 follow the power segment.

inline real srgb_encode(real linear)
{
    return select(linear <= 0.0031308f, linear * 12.92f, (1.055f * pow(linear, 1.0f / 2.4f)) - 0.055f);
}

inline real srgb_decode(real encoded)
{
    return select(encoded <= 0.04045f, encoded / 12.92f, pow((encoded + 0.055f) / 1.055f, 2.4f));
}
