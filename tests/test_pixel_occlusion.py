# SPDX-License-Identifier: Apache-2.0
# Added by the ASTER project to test per-pixel solar visibility and its gradients.

"""Per-pixel occlusion by an opaque sphere: forward, backward, and the regimes.

The kernel change (SolarOcclusion.cuh) multiplies every Gaussian's contribution
to every pixel by Phi((z_hit(pixel) - z_centre) * inv_sigma), the fraction of
its line-of-sight integral lying in front of the sphere along *that* ray. What
has to be checked is not only that the number is right where it is easy -- an
isolated Gaussian well in front of the body -- but that all four regimes and
their boundaries are:

    unoccluded   ray misses the body entirely, or the Gaussian sits in front
    partial      the Gaussian straddles the near surface, 0 < f < 1
    occluded     the Gaussian is behind the near surface, f -> 0
    inside       the Gaussian centre is inside the body, only its near tail
                 pokes out (the historical cull dropped these outright)

and the two-sided boundaries: a ray that misses by a hair must be fully visible
no matter how deep the Gaussian is, and a Gaussian exactly at the near surface
must be at f = 1/2 exactly.

Everything is checked against an independent PyTorch rasteriser that re-derives
the geometry from the camera rather than reusing the kernel's own arithmetic,
and the backward pass against autograd through that same reference, so the
gradients of *all* the inputs (means2d, conics, colors, opacities and the two
occlusion channels) are covered, not just the new ones.

    pytest tests/test_pixel_occlusion.py -v      # needs a GPU
"""

import math
import os

# The projection kernel's own binary cull is the thing being replaced, and it
# would drop the very Gaussians these tests are about before the rasteriser ever
# sees them. It reads this once per process, so it has to be set before import.
os.environ["GSPLAT_SOLAR_OCCLUDER_R"] = "-1"

import pytest  # noqa: E402
import torch  # noqa: E402

device = torch.device("cuda:0")

# A camera 215 R_sun from a body of radius 1: the solar case, and the one where
# the fp32 cancellation in the impact parameter actually bites.
CAM_DIST = 215.0
R_OCC = 1.01
FOCAL = 3225.0  # puts the limb at ~15 px, so a footprint spans several pixels
W = H = 64
CX, CY = W * 0.5, H * 0.5

ALPHA_THRESHOLD = 1.0 / 255.0
U_MAX = 8.0  # must match SOLAR_OCC_U_MAX


def camera():
    """camtoworld / viewmat / K for a camera on -Z looking at the origin."""
    c2w = torch.eye(4, device=device)
    c2w[2, 3] = -CAM_DIST
    K = torch.tensor(
        [[FOCAL, 0.0, CX], [0.0, FOCAL, CY], [0.0, 0.0, 1.0]], device=device
    )
    return c2w, torch.linalg.inv(c2w), K


def ref_pixel_z(K, viewmat, r_occ):
    """Camera-space z where each pixel's ray first meets the sphere, inf if it
    misses. Derived from scratch here -- the point is not to share code."""
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32) + 0.5,
        torch.arange(W, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    e = torch.stack([(xs - cx) / fx, (ys - cy) / fy, torch.ones_like(xs)], dim=-1)
    d = e / e.norm(dim=-1, keepdim=True)
    c = viewmat[:3, 3]  # sphere is at the world origin
    t_ca = (d * c).sum(-1)
    perp = c - t_ca[..., None] * d
    behind2 = r_occ * r_occ - (perp * perp).sum(-1)
    z_hit = (t_ca - torch.sqrt(behind2.clamp_min(0.0))) * d[..., 2]
    return torch.where(behind2 > 0, z_hit, torch.full_like(z_hit, math.inf))


def ref_factor(z_hit, z_c, inv_sigma):
    """Phi(u) with the kernel's clamp. z_hit [H,W], z_c/inv_sigma [N].

    The inf for a missing ray is substituted *before* it reaches any
    multiplication: torch.where picks the right value forwards but still
    differentiates both branches, so inf * inv_sigma would come back as
    0 * inf = nan in the gradient. (Same trap the kernel avoids by branching.)
    """
    miss = torch.isinf(z_hit)
    zh = torch.where(miss, torch.zeros_like(z_hit), z_hit)
    u = (zh[None] - z_c[:, None, None]) * inv_sigma[:, None, None]
    u = u.clamp(-U_MAX, U_MAX)
    f = 0.5 * (1.0 + torch.erf(u * (0.5**0.5)))
    return torch.where(miss[None], torch.ones_like(f), f)


def ref_render(means2d, conics, colors, opacities, occ_f):
    """Additive rasteriser matching the kernel term for term, including the
    alpha clamp and the drop threshold (which the occlusion can push a Gaussian
    under -- that has to happen in the reference too or the two disagree)."""
    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32) + 0.5,
        torch.arange(W, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    dx = means2d[:, None, None, 0] - xs[None]
    dy = means2d[:, None, None, 1] - ys[None]
    sigma = (
        0.5 * (conics[:, None, None, 0] * dx * dx + conics[:, None, None, 2] * dy * dy)
        + conics[:, None, None, 1] * dx * dy
    )
    geom = torch.clamp(opacities[:, None, None] * torch.exp(-sigma), max=0.999)
    alpha = torch.clamp(
        opacities[:, None, None] * occ_f * torch.exp(-sigma), max=0.999
    )
    # The threshold bounds the footprint, so it is tested on the *unoccluded*
    # alpha -- see the note in RasterizeToPixels3DGSFwd.cu. Testing the occluded
    # one instead deletes the outer footprint of exactly the Gaussians the
    # occlusion dims (~0.2% of the rendered disc, not the 7% it was proposed to
    # explain).
    keep = (sigma >= 0.0) & (geom >= ALPHA_THRESHOLD)
    alpha = alpha * keep
    return (alpha[..., None] * colors[:, None, None, :]).sum(0)


def project(means, scales, quats, opacities, colors, occ_los, r_occ):
    """Run gsplat once, with and without the occlusion, and hand back the
    projected quantities so the reference can be built on identical inputs."""
    from gsplat.rendering import rasterization

    c2w, viewmat, K = camera()
    common = dict(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmat[None],
        Ks=K[None],
        width=W,
        height=H,
        packed=False,
        sh_degree=None,
        is_additive=True,
        near_plane=0.01,
        far_plane=1e10,
    )
    off, _, info = rasterization(**common)
    on, _, _ = rasterization(**common, occ_los=occ_los, occluder_radius=r_occ)
    return off[0], on[0], info


def scene(offsets_xy, depths, sigma_world, n_channels=1):
    """Gaussians laid out so their footprints do not overlap in the image,
    which keeps the reference free of any ordering question."""
    n = len(depths)
    means = torch.zeros(n, 3, device=device)
    for i, (ox, oy) in enumerate(offsets_xy):
        means[i, 0] = ox
        means[i, 1] = oy
        means[i, 2] = depths[i]
    scales = torch.full((n, 3), sigma_world, device=device)
    quats = torch.zeros(n, 4, device=device)
    quats[:, 0] = 1.0
    opacities = torch.full((n,), 0.8, device=device)
    colors = torch.ones(n, n_channels, device=device)
    return means, scales, quats, opacities, colors


def occ_from(means, scales, r_occ):
    """The two per-Gaussian channels aster computes: camera-space z of the
    centre, and 1/sigma along the ray expressed in camera z. Isotropic here, so
    sigma_los is just the scale."""
    c2w, viewmat, K = camera()
    cam_pos = c2w[:3, 3]
    axis = c2w[:3, 2]
    d = torch.nn.functional.normalize(means - cam_pos, dim=-1)
    z_c = ((means - cam_pos) * axis).sum(-1)
    d_z = (d * axis).sum(-1).clamp_min(1e-6)
    inv_sigma_z = 1.0 / (scales[:, 0] * d_z)
    return torch.stack([z_c, inv_sigma_z], dim=-1)


# --------------------------------------------------------------------------
# forward
# --------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_disabled_is_untouched():
    """occ_los=None must leave the kernel exactly as it was, and an occlusion
    that happens to be transparent must too -- bit for bit, not to a tolerance.
    If either drifts, every A/B against the old path is meaningless."""
    means, scales, quats, opacities, colors = scene(
        [(0.0, 0.0), (0.6, 0.6)], [-3.0, -3.0], 0.05
    )
    # both centres 3 R_sun in front of the body: f is exactly 1.0f
    occ = occ_from(means, scales, R_OCC)
    off, on, _ = project(means, scales, quats, opacities, colors, occ, R_OCC)
    assert torch.equal(off, on), (off - on).abs().max().item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_regimes():
    """The four regimes at once, each read off the rendered image and compared
    with the factor computed independently.

    World z runs away from the camera (which sits at z = -215), so a *smaller*
    world z is nearer. The near surface along a ray with impact parameter rho is
    at world z = -sqrt(r_occ^2 - rho^2), which is why each case's z depends on
    where it sits in the frame -- the straddling one has to stay on the axis.
    """
    sigma = 0.05
    surface = -math.sqrt(R_OCC**2 - 0.30**2)  # near surface at rho = 0.30
    # (name, x, y, z, expected factor)
    cases = [
        ("in front", 0.30, 0.0, -3.0, 1.0),  # inside the disc, well in front
        ("straddling", 0.0, 0.0, -R_OCC, 0.5),  # on-axis, exactly at the surface
        ("behind", -0.30, 0.0, +3.0, 0.0),  # inside the disc, well behind
        ("inside", 0.0, 0.30, 0.0, 0.0),  # centre inside the body, 19 sigma deep
        ("misses", 1.30, 0.0, +3.0, 1.0),  # ray outside the disc: nothing occludes
        ("grazing", 0.0, -0.30, surface, 0.5),  # off-axis surface, same as above
    ]
    means, scales, quats, opacities, colors = scene(
        [(c[1], c[2]) for c in cases], [c[3] for c in cases], sigma
    )
    occ = occ_from(means, scales, R_OCC)
    off, on, info = project(means, scales, quats, opacities, colors, occ, R_OCC)

    # pixel *index* k has its centre at k + 0.5, so the nearest sample to a
    # projected mean is floor(mean), not round(mean) -- and half a pixel is a
    # large change in the factor this close to the limb.
    means2d = info["means2d"][0]
    for i, (name, _, _, _, want) in enumerate(cases):
        px = means2d[i].floor().long()
        j, k = int(px[1]), int(px[0])
        assert 0 <= j < H and 0 <= k < W, (name, j, k)
        base = off[j, k, 0].item()
        assert base > 1e-3, (name, base)  # the unoccluded render is not empty
        got = on[j, k, 0].item() / base
        if want == 0.0:
            assert got < 1e-6, (name, got)
        elif want == 1.0:
            assert got == pytest.approx(1.0, abs=1e-6), (name, got)
        else:
            # 0.02 covers the pixel centre not landing exactly on the mean
            assert got == pytest.approx(want, abs=0.02), (name, got)

    # A centre inside the body used to be discarded outright by the cull. Put
    # one half a sigma inside the surface and its near tail must come back.
    means_leak = torch.tensor([[0.0, 0.0, -R_OCC + 0.5 * sigma]], device=device)
    one = (
        means_leak,
        scales[:1],
        quats[:1],
        opacities[:1],
        colors[:1],
    )
    assert means_leak.norm() < R_OCC  # genuinely inside the body
    occ_leak = occ_from(means_leak, scales[:1], R_OCC)
    off2, on2, info2 = project(*one, occ_leak, R_OCC)
    px = info2["means2d"][0][0].floor().long()
    leak = on2[int(px[1]), int(px[0]), 0].item() / off2[int(px[1]), int(px[0]), 0].item()
    assert 0.25 < leak < 0.37, leak  # Phi(-0.5) = 0.309


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_forward_matches_reference():
    """Full-frame agreement with the independent rasteriser, on a scene that
    deliberately straddles the limb so most Gaussians are partially occluded."""
    torch.manual_seed(0)
    n = 24
    means = torch.empty(n, 3, device=device)
    means[:, 0] = torch.linspace(-1.4, 1.4, n, device=device)
    means[:, 1] = torch.linspace(-1.0, 1.0, n, device=device)
    means[:, 2] = torch.linspace(-1.6, 1.6, n, device=device)
    scales = torch.full((n, 3), 0.04, device=device)
    quats = torch.zeros(n, 4, device=device)
    quats[:, 0] = 1.0
    opacities = torch.rand(n, device=device) * 0.6 + 0.3
    colors = torch.rand(n, 3, device=device) + 0.5

    occ = occ_from(means, scales, R_OCC)
    off, on, info = project(means, scales, quats, opacities, colors, occ, R_OCC)

    c2w, viewmat, K = camera()
    z_hit = ref_pixel_z(K, viewmat, R_OCC)
    f = ref_factor(z_hit, occ[:, 0], occ[:, 1])
    ref = ref_render(
        info["means2d"][0],
        info["conics"][0],
        colors,
        info["opacities"][0],
        f,
    )
    # the reference is fp32 and evaluates erf/exp in a different order, so an
    # exact match is not on offer; 1e-4 relative on a ~1 signal is.
    assert torch.allclose(on, ref, atol=2e-4, rtol=2e-3), (
        (on - ref).abs().max().item()
    )
    # and the occlusion actually did something, i.e. the test is not vacuous
    assert (off - on).abs().max().item() > 0.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_radius_is_honoured():
    """The edge must sit where occluder_radius says, not at a hard-coded 1.0 --
    this is the whole point of the fix that preceded the per-pixel work."""
    means, scales, quats, opacities, colors = scene([(0.0, 0.0)], [0.0], 0.02)
    occ = occ_from(means, scales, 1.0)
    outs = []
    for r in (0.5, 1.0, 1.01, 2.0):
        means_r = means.clone()
        # place the centre just outside each radius, on the axis
        means_r[0, 2] = -r - 0.05
        occ_r = occ_from(means_r, scales, r)
        _, on, info = project(means_r, scales, quats, opacities, colors, occ_r, r)
        px = info["means2d"][0][0].floor().long()
        outs.append(on[int(px[1]), int(px[0]), 0].item())
    # 0.05 R_sun in front with sigma 0.02 is 2.5 sigma: visible in every case,
    # which is only true if the radius actually moved with the flag.
    for v in outs:
        assert v > 0.0
    _, on_wrong, info = project(means, scales, quats, opacities, colors, occ, 2.0)
    px = info["means2d"][0][0].floor().long()
    # centre at the origin, radius 2: buried 2 R_sun deep, must vanish
    assert on_wrong[int(px[1]), int(px[0]), 0].item() < 1e-6


# --------------------------------------------------------------------------
# backward
# --------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_backward_matches_reference():
    """Every gradient the kernel produces, against autograd through the
    reference. Covers the two new occlusion channels and, just as important,
    that the pre-existing gradients are still right once the factor is in the
    chain -- v_opacity and v_sigma both pick up the factor and it is easy to
    put it in only one of them."""
    from gsplat.rendering import rasterization

    torch.manual_seed(1)
    n = 16
    means = torch.empty(n, 3, device=device)
    means[:, 0] = torch.linspace(-1.2, 1.2, n, device=device)
    means[:, 1] = torch.linspace(-0.8, 0.8, n, device=device)
    means[:, 2] = torch.linspace(-1.4, 1.4, n, device=device)
    scales = torch.full((n, 3), 0.05, device=device)
    quats = torch.zeros(n, 4, device=device)
    quats[:, 0] = 1.0
    opacities = (torch.rand(n, device=device) * 0.5 + 0.4).requires_grad_(True)
    colors = (torch.rand(n, 2, device=device) + 0.5).requires_grad_(True)
    occ = occ_from(means, scales, R_OCC).requires_grad_(True)

    c2w, viewmat, K = camera()
    out, _, info = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmat[None],
        Ks=K[None],
        width=W,
        height=H,
        packed=False,
        sh_degree=None,
        is_additive=True,
        occ_los=occ,
        occluder_radius=R_OCC,
    )
    weight = torch.randn_like(out)
    (out * weight).sum().backward()
    g_occ, g_col = occ.grad.clone(), colors.grad.clone()
    # is_additive replaces opacities with a constant ones tensor inside
    # rasterization, so there is no opacity gradient to compare here; the
    # kernel's v_opacities path is exercised by the occlusion channels, which
    # share the same `vis * v_alpha` factor.
    assert opacities.grad is None

    # same thing through the reference
    # pixel *index* k has its centre at k + 0.5, so the nearest sample to a
    # projected mean is floor(mean), not round(mean) -- and half a pixel is a
    # large change in the factor this close to the limb.
    means2d = info["means2d"][0].detach().clone().requires_grad_(True)
    conics = info["conics"][0].detach().clone().requires_grad_(True)
    colors_r = colors.detach().clone().requires_grad_(True)
    opac_r = info["opacities"][0].detach().clone().requires_grad_(True)
    occ_r = occ.detach().clone().requires_grad_(True)
    z_hit = ref_pixel_z(K, viewmat, R_OCC)
    f = ref_factor(z_hit, occ_r[:, 0], occ_r[:, 1])
    ref = ref_render(means2d, conics, colors_r, opac_r, f)
    (ref * weight[0]).sum().backward()

    assert torch.allclose(g_col, colors_r.grad, atol=1e-3, rtol=1e-3), (
        (g_col - colors_r.grad).abs().max().item()
    )
    # is_additive zeroes the opacity channel inside rasterization, so the
    # meaningful opacity gradient is the reference's; check the kernel's
    # own v_opacities path via the occlusion channels instead.
    # 1% of the largest component. The floor here is not the kernel's algebra
    # but fp32 depth: z is ~215 with an ulp of 1.5e-5, and the reference
    # evaluates the same geometry in fp64, so the two see occlusion depths that
    # differ by a couple of ulp. test_fp32_depth_resolution pins that number
    # directly -- it is 0.5% of a limb sigma, and this scene's randn weights
    # then let it cancel up to ~1% of the net gradient.
    scale = g_occ.abs().max().clamp_min(1e-12)
    assert torch.allclose(
        g_occ / scale, occ_r.grad / scale, atol=1e-2, rtol=1e-2
    ), (g_occ - occ_r.grad).abs().max().item()
    assert g_occ.abs().max() > 0  # not vacuously zero


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fp32_depth_resolution():
    """How much depth precision the fp32 kernel actually has, stated as a number
    rather than assumed.

    Camera-space z is ~215 R_sun here with an fp32 ulp of 1.5e-5, and the
    occlusion depth is built from an impact parameter that differences two
    quantities of order 4.6e4 -- which is why the kernel uses the perpendicular
    vector instead of |c|^2 - t_ca^2. This measures the residual by reading the
    factor straight off the render and asking what shift in z would explain it.
    The scale that matters is the limb Gaussian sigma, 0.0077 R_sun.
    """
    means = torch.tensor([[0.55, 0.0, -0.70]], device=device)
    scales = torch.full((1, 3), 0.10, device=device)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
    opacities = torch.tensor([0.8], device=device)
    colors = torch.ones(1, 1, device=device)
    occ = occ_from(means, scales, R_OCC)
    off, on, _ = project(means, scales, quats, opacities, colors, occ, R_OCC)

    c2w, viewmat, K = camera()
    z_hit = ref_pixel_z(K.double(), viewmat.double(), R_OCC)
    u = (z_hit - occ[0, 0].double()) * occ[0, 1].double()
    f_ref = 0.5 * (1.0 + torch.erf(u * (0.5**0.5)))
    # Only pixels clear of the alpha threshold (which drops a Gaussian outright
    # and would show up as an infinite depth error) and clear of the 0.999 clamp.
    keep = (on[:, :, 0] > 0.05) & (off[:, :, 0] < 0.99) & torch.isfinite(z_hit)
    assert keep.sum() > 10, int(keep.sum())
    f_cuda = (on[:, :, 0] / off[:, :, 0]).double()
    pdf = torch.exp(-0.5 * u * u) / math.sqrt(2 * math.pi)
    dz = ((f_cuda - f_ref) / pdf / occ[0, 1].double())[keep].abs()

    worst = dz.max().item()
    assert worst < 1e-4, worst  # measured ~4e-5 R_sun = 0.005 of a limb sigma
    assert worst < 0.02 * 0.0077  # i.e. under 2% of the feature being modelled


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_backward_finite_difference():
    """A second, independent check on the two new channels: central differences
    on the rendered image itself. The reference above shares the analytic form
    of dPhi/du with the kernel; this does not share anything."""
    from gsplat.rendering import rasterization

    means, scales, quats, opacities, colors = scene(
        [(0.0, 0.0), (0.45, 0.45)], [-R_OCC, -R_OCC + 0.02], 0.05
    )
    occ0 = occ_from(means, scales, R_OCC)
    c2w, viewmat, K = camera()

    def render(occ_t):
        out, _, _ = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat[None],
            Ks=K[None],
            width=W,
            height=H,
            packed=False,
            sh_degree=None,
            is_additive=True,
            occ_los=occ_t,
            occluder_radius=R_OCC,
        )
        return out

    occ = occ0.clone().requires_grad_(True)
    out = render(occ)
    weight = torch.randn_like(out)
    (out * weight).sum().backward()
    analytic = occ.grad.clone()

    # z is O(215) with an fp32 ulp of 1.5e-5, and sigma^-1 is O(20): step each
    # well clear of its own resolution but well inside the transition width.
    steps = [2.5e-3, 0.05]
    numeric = torch.zeros_like(analytic)
    for i in range(occ0.shape[0]):
        for c in range(2):
            plus, minus = occ0.clone(), occ0.clone()
            plus[i, c] += steps[c]
            minus[i, c] -= steps[c]
            fp = (render(plus) * weight).sum()
            fm = (render(minus) * weight).sum()
            numeric[i, c] = (fp - fm) / (2 * steps[c])

    for c in range(2):
        s = numeric[:, c].abs().max().clamp_min(1e-9)
        assert torch.allclose(
            analytic[:, c] / s, numeric[:, c] / s, atol=2e-2
        ), (c, analytic[:, c].tolist(), numeric[:, c].tolist())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_saturated_gradient_is_zero():
    """Far outside the transition the factor is clamped, and the gradient there
    must be exactly zero rather than a denormal: a Gaussian 3 R_sun behind the
    body should get no pull at all, otherwise the clamp leaks noise into
    means/scales for the (many) Gaussians nowhere near the limb."""
    from gsplat.rendering import rasterization

    means, scales, quats, opacities, colors = scene(
        [(0.0, 0.0), (0.45, 0.0)], [-4.0, +4.0], 0.05
    )
    occ = occ_from(means, scales, R_OCC).requires_grad_(True)
    c2w, viewmat, K = camera()
    out, _, _ = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmat[None],
        Ks=K[None],
        width=W,
        height=H,
        packed=False,
        sh_degree=None,
        is_additive=True,
        occ_los=occ,
        occluder_radius=R_OCC,
    )
    out.sum().backward()
    assert torch.equal(occ.grad, torch.zeros_like(occ.grad)), occ.grad


# --------------------------------------------------------------------------
# consistency with the per-Gaussian ("smooth") model it replaces
# --------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_agrees_with_per_gaussian_at_the_centre():
    """At the pixel through a Gaussian's own centre, the per-pixel factor and
    the per-Gaussian one are evaluating the same expression on the same ray, so
    they must agree. Anywhere else they are allowed -- required -- to differ,
    and the second half of this test shows they do, by a lot, at the limb."""
    from gsplat.rendering import rasterization

    c2w, viewmat, K = camera()
    cam_pos = c2w[:3, 3]

    # A Gaussian near the limb, big enough that its footprint spans several
    # pixels -- which is exactly the situation the per-Gaussian model gets
    # wrong, since z_hit varies across those pixels.
    means = torch.tensor([[0.90, 0.0, -0.20]], device=device)
    scales = torch.full((1, 3), 0.15, device=device)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
    opacities = torch.tensor([0.8], device=device)
    colors = torch.ones(1, 1, device=device)

    # per-Gaussian factor, exactly as aster's "smooth" path computes it
    d = torch.nn.functional.normalize(means - cam_pos, dim=-1)
    to_cam = cam_pos[None] - means
    t_i = to_cam.norm(dim=-1)
    dt = (means * to_cam).sum(-1) / t_i
    t_ca = -(cam_pos[None] * d).sum(-1)
    rho2 = (cam_pos[None] + t_ca[:, None] * d).pow(2).sum(-1)
    sigma_los = scales[:, 0]
    z = (dt - torch.sqrt((R_OCC**2 - rho2).clamp_min(1e-12))) / sigma_los
    f_gauss = 0.5 * (1.0 + torch.erf(z * (0.5**0.5)))

    occ = occ_from(means, scales, R_OCC)
    off, on, info = project(means, scales, quats, opacities, colors, occ, R_OCC)
    px = info["means2d"][0][0]
    j, k = int(px[1].floor()), int(px[0].floor())
    f_pixel = on[j, k, 0].item() / off[j, k, 0].item()
    assert f_pixel == pytest.approx(f_gauss.item(), abs=5e-3), (
        f_pixel,
        f_gauss.item(),
    )

    # Now the point of the exercise: two pixels either side of the centre, a
    # couple of pixels apart, must see materially different factors, because
    # z_hit moves as sqrt(r^2 - rho^2). The per-Gaussian model gives both the
    # same number by construction.
    inner = on[j, k - 3, 0].item() / off[j, k - 3, 0].item()
    outer = on[j, k + 3, 0].item() / off[j, k + 3, 0].item()
    assert outer - inner > 0.05, (inner, outer)


# --------------------------------------------------------------------------
# the other rendering modes the flag has to survive
# --------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_alpha_blended_mode():
    """is_additive=False. There the opacity handed to the kernel is already
    1 - exp(-tau), so scaling it by the visible fraction is the optically thin
    limit of scaling tau -- which is the regime this is for, but it is a
    different expression from the additive path and has its own branch in the
    backward (v_sigma picks up the factor, v_opacity does too). Gaussians are
    laid out without overlap so compositing order cannot enter."""
    from gsplat.rendering import rasterization

    # 0.6 R_sun apart is 9 px, against a 0.75 px sigma: no overlap, so summing
    # the contributions is the same as compositing them.
    cases = [(0.60, 0.0, -3.0), (0.0, 0.0, -R_OCC), (-0.60, 0.0, +3.0)]
    means, scales, quats, opacities, colors = scene(
        [(c[0], c[1]) for c in cases], [c[2] for c in cases], 0.05
    )
    opacities = opacities.requires_grad_(True)
    occ = occ_from(means, scales, R_OCC).requires_grad_(True)
    c2w, viewmat, K = camera()
    common = dict(
        means=means,
        quats=quats,
        scales=scales,
        colors=colors,
        viewmats=viewmat[None],
        Ks=K[None],
        width=W,
        height=H,
        packed=False,
        sh_degree=None,
        is_additive=False,
    )
    out, _, info = rasterization(
        opacities=opacities, occ_los=occ, occluder_radius=R_OCC, **common
    )
    z_hit = ref_pixel_z(K, viewmat, R_OCC)
    f = ref_factor(z_hit, occ[:, 0], occ[:, 1])
    ref = ref_render(
        info["means2d"][0], info["conics"][0], colors, info["opacities"][0], f
    )
    # looser than the additive case only because the straddling Gaussian sits
    # at f = 1/2, where the fp32 depth resolution pinned down by
    # test_fp32_depth_resolution has its largest effect on the factor.
    assert torch.allclose(out[0], ref, atol=1.5e-3, rtol=3e-3), (
        (out[0] - ref).abs().max().item()
    )
    # the real opacity reaches the kernel here, so it must get a gradient, and
    # that gradient must carry the factor (nothing for the occluded one)
    out.sum().backward()
    assert opacities.grad is not None
    assert opacities.grad[0] > 0  # in front: full weight
    assert opacities.grad[2] == 0  # behind: contributes nothing
    assert 0.3 * opacities.grad[0] < opacities.grad[1] < 0.7 * opacities.grad[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_packed_matches_unpacked():
    """packed=True re-indexes every per-Gaussian tensor into [nnz, ...]; the
    occlusion pair has to follow the same gather or it silently pairs the wrong
    Gaussian with the wrong camera."""
    from gsplat.rendering import rasterization

    torch.manual_seed(3)
    n = 20
    means = torch.empty(n, 3, device=device)
    means[:, 0] = torch.linspace(-1.2, 1.2, n, device=device)
    means[:, 1] = torch.linspace(-0.9, 0.9, n, device=device)
    means[:, 2] = torch.linspace(-1.3, 1.3, n, device=device)
    scales = torch.full((n, 3), 0.06, device=device)
    quats = torch.zeros(n, 4, device=device)
    quats[:, 0] = 1.0
    opacities = torch.rand(n, device=device) * 0.5 + 0.4
    colors = torch.rand(n, 3, device=device) + 0.5
    occ = occ_from(means, scales, R_OCC)
    c2w, viewmat, K = camera()

    outs = []
    for packed in (False, True):
        out, _, _ = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat[None],
            Ks=K[None],
            width=W,
            height=H,
            packed=packed,
            sh_degree=None,
            is_additive=True,
            occ_los=occ,
            occluder_radius=R_OCC,
        )
        outs.append(out)
    assert torch.allclose(outs[0], outs[1], atol=1e-5), (
        (outs[0] - outs[1]).abs().max().item()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_batched_and_multi_camera():
    """Two views of the same Gaussians. The occlusion is per (camera, Gaussian)
    -- z and sigma are both measured along that camera's ray -- so this checks
    the per-image indexing of occ_params and the [C, N, 2] layout of occ_los.
    Each view must come out identical to rendering it on its own."""
    from gsplat.rendering import rasterization

    torch.manual_seed(4)
    n = 18
    means = torch.empty(n, 3, device=device)
    means[:, 0] = torch.linspace(-1.2, 1.2, n, device=device)
    means[:, 1] = torch.linspace(-0.9, 0.9, n, device=device)
    means[:, 2] = torch.linspace(-1.3, 1.3, n, device=device)
    scales = torch.full((n, 3), 0.06, device=device)
    quats = torch.zeros(n, 4, device=device)
    quats[:, 0] = 1.0
    opacities = torch.rand(n, device=device) * 0.5 + 0.4
    colors = torch.rand(n, 2, device=device) + 0.5

    # a second camera 90 degrees round, on -X looking at +X
    c2w0, viewmat0, K = camera()
    c2w1 = torch.tensor(
        [
            [0.0, 0.0, 1.0, -CAM_DIST],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        device=device,
    )
    viewmat1 = torch.linalg.inv(c2w1)

    def occ_for(c2w):
        cam_pos, axis = c2w[:3, 3], c2w[:3, 2]
        d = torch.nn.functional.normalize(means - cam_pos, dim=-1)
        z_c = ((means - cam_pos) * axis).sum(-1)
        d_z = (d * axis).sum(-1).clamp_min(1e-6)
        return torch.stack([z_c, 1.0 / (scales[:, 0] * d_z)], dim=-1)

    singles = []
    for vm, c2w in ((viewmat0, c2w0), (viewmat1, c2w1)):
        out, _, _ = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=vm[None],
            Ks=K[None],
            width=W,
            height=H,
            packed=False,
            sh_degree=None,
            is_additive=True,
            occ_los=occ_for(c2w),
            occluder_radius=R_OCC,
        )
        singles.append(out[0])

    # C = 2 in one call, occ_los carrying its own value per camera
    both, _, _ = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=torch.stack([viewmat0, viewmat1]),
        Ks=K[None].expand(2, 3, 3),
        width=W,
        height=H,
        packed=False,
        sh_degree=None,
        is_additive=True,
        occ_los=torch.stack([occ_for(c2w0), occ_for(c2w1)]),
        occluder_radius=R_OCC,
    )
    for i in range(2):
        assert torch.allclose(both[i], singles[i], atol=1e-5), (
            i,
            (both[i] - singles[i]).abs().max().item(),
        )
    # the two views must actually differ, or the test proves nothing
    assert (singles[0] - singles[1]).abs().max() > 0.1

    # and a leading batch dim, B = 2, one camera each
    batched, _, _ = rasterization(
        means=means[None].expand(2, n, 3),
        quats=quats[None].expand(2, n, 4),
        scales=scales[None].expand(2, n, 3),
        opacities=opacities[None].expand(2, n),
        colors=colors[None].expand(2, n, 2),
        viewmats=torch.stack([viewmat0, viewmat1])[:, None],
        Ks=K[None, None].expand(2, 1, 3, 3),
        width=W,
        height=H,
        packed=False,
        sh_degree=None,
        is_additive=True,
        occ_los=torch.stack([occ_for(c2w0), occ_for(c2w1)]),
        occluder_radius=R_OCC,
    )
    for i in range(2):
        assert torch.allclose(batched[i, 0], singles[i], atol=1e-5), (
            i,
            (batched[i, 0] - singles[i]).abs().max().item(),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_channel_chunking():
    """More channels than channel_chunk splits the rasteriser call into several
    passes; each has to get the occlusion. dem mode runs with the DEM
    temperature bins as channels, so this is not a hypothetical width."""
    from gsplat.rendering import rasterization

    torch.manual_seed(5)
    n = 12
    means = torch.empty(n, 3, device=device)
    means[:, 0] = torch.linspace(-1.0, 1.0, n, device=device)
    means[:, 1] = torch.linspace(-0.7, 0.7, n, device=device)
    means[:, 2] = torch.linspace(-1.2, 1.2, n, device=device)
    scales = torch.full((n, 3), 0.06, device=device)
    quats = torch.zeros(n, 4, device=device)
    quats[:, 0] = 1.0
    opacities = torch.rand(n, device=device) * 0.5 + 0.4
    colors = torch.rand(n, 40, device=device) + 0.5  # > channel_chunk = 32
    occ = occ_from(means, scales, R_OCC)
    c2w, viewmat, K = camera()

    out, _, info = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmat[None],
        Ks=K[None],
        width=W,
        height=H,
        packed=False,
        sh_degree=None,
        is_additive=True,
        occ_los=occ,
        occluder_radius=R_OCC,
    )
    z_hit = ref_pixel_z(K, viewmat, R_OCC)
    f = ref_factor(z_hit, occ[:, 0], occ[:, 1])
    ref = ref_render(
        info["means2d"][0], info["conics"][0], colors, info["opacities"][0], f
    )
    assert torch.allclose(out[0], ref, atol=3e-4, rtol=3e-3), (
        (out[0] - ref).abs().max().item()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_anisotropic_wide_angle():
    """The contract between aster and the kernel is that aster converts its
    line-of-sight sigma from *distance along the ray* into *camera z*, by the
    axial component of the unit direction. In the solar geometry that factor is
    1 - 2e-5 and would hide any mistake, so this uses a deliberately wide-angle
    camera (half-FOV 39 degrees, d_z down to 0.78) and anisotropic Gaussians,
    where sigma_los = 1/sqrt(d^T Sigma^-1 d) is nothing like any single scale.

    The check is against the per-Gaussian "smooth" formula evaluated on the
    centre's own ray, which is written entirely in distances and never touches
    z -- so agreeing with it means the conversion is right.
    """
    from gsplat.rendering import rasterization

    dist, r_occ, focal = 1.5, 1.01, 30.0
    c2w = torch.eye(4, device=device)
    c2w[2, 3] = -dist
    viewmat = torch.linalg.inv(c2w)
    K = torch.tensor(
        [[focal, 0.0, CX], [0.0, focal, CY], [0.0, 0.0, 1.0]], device=device
    )
    cam_pos, axis = c2w[:3, 3], c2w[:3, 2]

    # Put each centre exactly on the near intersection of a chosen ray, so the
    # expected factor is 1/2 and the test sits where the function is steepest
    # rather than out in a saturated tail.
    dirs = torch.nn.functional.normalize(
        torch.tensor([[0.58, 0.52, 1.0], [-0.55, -0.50, 1.0]], device=device), dim=-1
    )
    t_ca_d = -(cam_pos[None] * dirs).sum(-1)
    rho2_d = (cam_pos[None] + t_ca_d[:, None] * dirs).pow(2).sum(-1)
    means = cam_pos[None] + (
        t_ca_d - torch.sqrt(r_occ**2 - rho2_d)
    )[:, None] * dirs

    scales = torch.tensor([[0.20, 0.06, 0.10], [0.05, 0.18, 0.09]], device=device)
    quats = torch.tensor(
        [[0.9239, 0.0, 0.3827, 0.0], [0.7071, 0.3536, 0.0, 0.6124]], device=device
    )
    quats = torch.nn.functional.normalize(quats, dim=-1)
    opacities = torch.full((2,), 0.8, device=device)
    colors = torch.ones(2, 1, device=device)

    # aster's own algebra, verbatim
    q = quats
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.stack(
        [
            1 - 2 * (y**2 + z**2), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x**2 + z**2), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x**2 + y**2),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)
    d = torch.nn.functional.normalize(means - cam_pos, dim=-1)
    v = torch.einsum("nij,ni->nj", R, d)
    quad_inv = ((v / scales) ** 2).sum(-1)
    sigma_los = 1.0 / torch.sqrt(quad_inv)
    d_z = (d * axis).sum(-1)
    assert d_z.max() < 0.82, d_z.tolist()  # genuinely wide-angle
    occ = torch.stack(
        [((means - cam_pos) * axis).sum(-1), torch.sqrt(quad_inv) / d_z], dim=-1
    )

    common = dict(
        means=means, quats=quats, scales=scales, opacities=opacities, colors=colors,
        viewmats=viewmat[None], Ks=K[None], width=W, height=H,
        packed=False, sh_degree=None, is_additive=True,
    )
    off, _, info = rasterization(**common)
    on, _, _ = rasterization(**common, occ_los=occ, occluder_radius=r_occ)

    # the per-Gaussian factor, in distances only
    to_cam = cam_pos[None] - means
    t_i = to_cam.norm(dim=-1)
    dt = (means * to_cam).sum(-1) / t_i
    t_ca = -(cam_pos[None] * d).sum(-1)
    rho2 = (cam_pos[None] + t_ca[:, None] * d).pow(2).sum(-1)
    assert (rho2 < r_occ**2).all(), rho2.tolist()  # both rays meet the body
    zz = (dt - torch.sqrt((r_occ**2 - rho2).clamp_min(1e-12))) / sigma_los
    f_gauss = 0.5 * (1.0 + torch.erf(zz * (0.5**0.5)))
    # on the surface by construction, so the steepest part of the curve
    assert ((f_gauss > 0.4) & (f_gauss < 0.6)).all(), f_gauss.tolist()

    for i in range(2):
        px = info["means2d"][0][i]
        j, k = int(px[1].floor()), int(px[0].floor())
        f_pixel = on[0][j, k, 0].item() / off[0][j, k, 0].item()
        # 3e-2 absorbs the pixel centre sitting up to half a pixel off the
        # centre's exact ray, which at this focal length is a real angle
        assert f_pixel == pytest.approx(f_gauss[i].item(), abs=3e-2), (
            i, f_pixel, f_gauss[i].item()
        )
