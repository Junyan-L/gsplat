// SPDX-License-Identifier: Apache-2.0
// Added by the ASTER project to compute line-of-sight visibility at the solar limb.

#ifndef GSPLAT_CUDA_SOLAR_OCCLUSION_CUH
#define GSPLAT_CUDA_SOLAR_OCCLUSION_CUH

#include <cuda_runtime.h>

namespace gsplat {

// Per-pixel occlusion by an opaque sphere centred on the world origin.
//
// The projection kernel can already drop Gaussians occluded by the solar body
// (see ProjectionEWA3DGSFused.cu), but it decides once per Gaussian *centre*,
// so a Gaussian straddling the surface is drawn whole or dropped whole. A
// caller can instead apply a continuous visible fraction per Gaussian --
// Phi((z_hit - z_centre) / sigma_los), the 1D Gaussian along the line of sight
// truncated at the body -- but that is still one value smeared over the whole
// footprint, and the truncation depth z_hit is *not* smooth across a footprint:
// it varies as sqrt(r^2 - rho^2), which near the limb changes by many sigma
// within a single pixel. Only evaluating it per pixel can render that edge.
//
// So: the visible fraction of Gaussian g at pixel p is
//
//     Phi( (z_hit(p) - z_g) * inv_sigma_g )
//
// with z measured as camera-space z (the same quantity the projection reports
// as `depths`), z_hit(p) the near intersection of the pixel ray with the
// sphere, and sigma_g the Gaussian's 1D standard deviation along the ray, also
// in camera-z units. The caller supplies (z_g, inv_sigma_g) per Gaussian; this
// header owns the per-pixel geometry and the factor itself so the forward and
// backward kernels cannot drift apart.

// occ_params layout, per image: {fx, fy, cx, cy, c.x, c.y, c.z, r^2}
// where c is the sphere centre in camera space and r its radius.
#define SOLAR_OCC_PARAMS 8

// Camera-z sentinel meaning "this ray misses the body". Chosen finite so that
// arithmetic on it cannot produce inf/nan.
#define SOLAR_OCC_NO_HIT 3.0e38f

// |u| beyond which Phi(u) is 1 or 0 to well under float resolution
// (Phi(-8) = 6e-16). Clamping here also keeps exp(-u^2/2) from underflowing
// and, more importantly, makes the gradient exactly zero rather than denormal.
#define SOLAR_OCC_U_MAX 8.0f

#define SOLAR_OCC_INV_SQRT2 0.70710678118654752f
#define SOLAR_OCC_INV_SQRT2PI 0.39894228040143268f

struct SolarOcclusionFactor {
    float f;   // visible fraction, in [0, 1]
    float pdf; // dPhi/du, zeroed wherever f is clamped or the ray misses
    float dz;  // z_hit - z_centre, zeroed where the ray misses
};

// Near intersection of the ray through pixel (px, py) with the sphere,
// returned as a camera-space z. SOLAR_OCC_NO_HIT if the ray misses.
inline __device__ float solar_occlusion_pixel_z(
    const float *__restrict__ p, const float px, const float py
) {
    // Pinhole ray direction. e = K^-1 [px, py, 1] has e.z = 1, so normalising
    // it gives d, and d.z is exactly the distance->z conversion factor.
    const float ex = (px - p[2]) / p[0];
    const float ey = (py - p[3]) / p[1];
    const float inv_len = rsqrtf(ex * ex + ey * ey + 1.0f);
    const float dx = ex * inv_len;
    const float dy = ey * inv_len;
    const float dz = inv_len;

    const float t_ca = dx * p[4] + dy * p[5] + dz * p[6];
    // Impact parameter from the perpendicular vector rather than
    // |c|^2 - t_ca^2: both of those are ~4.6e4 in solar units while their
    // difference is ~1, so differencing them in fp32 would keep two digits.
    const float qx = p[4] - t_ca * dx;
    const float qy = p[5] - t_ca * dy;
    const float qz = p[6] - t_ca * dz;
    const float behind2 = p[7] - (qx * qx + qy * qy + qz * qz);
    if (!(behind2 > 0.0f)) {
        return SOLAR_OCC_NO_HIT; // ray misses the body (or grazes it exactly)
    }
    return (t_ca - sqrtf(behind2)) * dz;
}

// Visible fraction of Gaussian (z_c, inv_sigma) at a pixel whose ray meets the
// body at camera-z `z_occ`. Also returns the two partials the backward pass
// needs, so that the clamping stays identical between the two kernels.
inline __device__ SolarOcclusionFactor solar_occlusion_factor(
    const float z_occ, const float z_c, const float inv_sigma
) {
    SolarOcclusionFactor o;
    o.pdf = 0.0f;
    o.dz = 0.0f;
    if (z_occ >= SOLAR_OCC_NO_HIT) {
        o.f = 1.0f; // nothing in the way along this ray
        return o;
    }
    const float dz = z_occ - z_c;
    const float u = dz * inv_sigma;
    if (u >= SOLAR_OCC_U_MAX) {
        o.f = 1.0f; // entirely in front of the body
        return o;
    }
    if (u <= -SOLAR_OCC_U_MAX) {
        o.f = 0.0f; // entirely behind it
        return o;
    }
    o.f = 0.5f * (1.0f + erff(u * SOLAR_OCC_INV_SQRT2));
    o.pdf = SOLAR_OCC_INV_SQRT2PI * __expf(-0.5f * u * u);
    o.dz = dz;
    return o;
}

} // namespace gsplat

#endif // GSPLAT_CUDA_SOLAR_OCCLUSION_CUH
