"""
generate_realistic_eye.py - High-Resolution Sculpted Anatomical 3D Eye Model (glTF 2.0)

Engineered mathematically from multi-view anatomical references:
- Conformal Mobius-annulus sclera/choroid/retina bowl with smooth rounded cutaway rim,
  layered wall cross-section, ciliary body processes (pars plicata), optic disc, and macula.
- Closed meniscus cornea dome meeting the circular limbus flush, anterior chamber clearance,
  high-resolution iris diaphragm with radial stromal trabeculae, crypts, collarette & pupillary ruff.
- Asymmetric biconvex crystalline lens suspended by 72 3D cylindrical zonular filaments.
- Recursive cubic-spline retinal vascular arcades & episcleral micro-vessels (8-sided smooth tubes)
  strictly conforming to intact retinal/scleral surfaces without clipping the cutaway.
- Smoothly flared optic nerve dural sheath enclosing 19 inner axon fascicles & central vessels.
- Watertight lofted volumetric extraocular rectus muscles (Superior, Inferior, Lateral, Medial)
  with Spiral of Tillaux tendon insertions & longitudinal striations, plus Inferior Oblique strap.
- Organic retrobulbar orbital adipose lobular cushions packed cleanly in inter-muscular quadrants.
"""

import math
import struct
import json
import os
import shutil
import random
import numpy as np


# =============================================================================
# GLTF 2.0 BINARY BUILDER & MESH UTILITIES
# =============================================================================

class GltfBuilder:
    def __init__(self):
        self.bin = bytearray()
        self.buffer_views = []
        self.accessors = []
        self.materials = []
        self.meshes = []
        self.nodes = []

    def _pad_bin(self, alignment=4):
        pad = (alignment - (len(self.bin) % alignment)) % alignment
        if pad > 0:
            self.bin.extend(b'\x00' * pad)

    def add_buffer_view(self, data, target=None):
        self._pad_bin(4)
        offset = len(self.bin)
        self.bin.extend(data)
        bv = {'buffer': 0, 'byteOffset': offset, 'byteLength': len(data)}
        if target:
            bv['target'] = target
        idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return idx

    def add_material(self, name, pbr=None, double_sided=True, alpha_mode="OPAQUE"):
        mat = {'name': name, 'doubleSided': double_sided}
        if alpha_mode != "OPAQUE":
            mat['alphaMode'] = alpha_mode
        if pbr:
            mat['pbrMetallicRoughness'] = pbr
        idx = len(self.materials)
        self.materials.append(mat)
        return idx

    def add_mesh_primitive(self, positions, normals, uvs, indices, material_idx):
        pos_arr = np.asarray(positions, dtype=np.float32)
        norm_arr = np.asarray(normals, dtype=np.float32)
        uv_arr = np.asarray(uvs, dtype=np.float32)

        pos_min = pos_arr.min(axis=0).tolist()
        pos_max = pos_arr.max(axis=0).tolist()

        max_idx = int(max(indices)) if len(indices) > 0 else 0
        if max_idx < 65535:
            idx_arr = np.asarray(indices, dtype=np.uint16)
            idx_comp_type = 5123
        else:
            idx_arr = np.asarray(indices, dtype=np.uint32)
            idx_comp_type = 5125

        pos_bv = self.add_buffer_view(pos_arr.tobytes(), target=34962)
        norm_bv = self.add_buffer_view(norm_arr.tobytes(), target=34962)
        uv_bv = self.add_buffer_view(uv_arr.tobytes(), target=34962)
        idx_bv = self.add_buffer_view(idx_arr.tobytes(), target=34963)

        pos_acc = len(self.accessors)
        self.accessors.append({
            'bufferView': pos_bv,
            'byteOffset': 0,
            'componentType': 5126,
            'count': len(pos_arr),
            'type': 'VEC3',
            'min': pos_min,
            'max': pos_max
        })

        norm_acc = len(self.accessors)
        self.accessors.append({
            'bufferView': norm_bv,
            'byteOffset': 0,
            'componentType': 5126,
            'count': len(norm_arr),
            'type': 'VEC3'
        })

        uv_acc = len(self.accessors)
        self.accessors.append({
            'bufferView': uv_bv,
            'byteOffset': 0,
            'componentType': 5126,
            'count': len(uv_arr),
            'type': 'VEC2'
        })

        idx_acc = len(self.accessors)
        self.accessors.append({
            'bufferView': idx_bv,
            'byteOffset': 0,
            'componentType': idx_comp_type,
            'count': len(idx_arr),
            'type': 'SCALAR'
        })

        return {
            'attributes': {
                'POSITION': pos_acc,
                'NORMAL': norm_acc,
                'TEXCOORD_0': uv_acc
            },
            'indices': idx_acc,
            'material': material_idx
        }

    def add_mesh_node(self, name, primitives):
        mesh_idx = len(self.meshes)
        self.meshes.append({'name': name, 'primitives': primitives})
        node_idx = len(self.nodes)
        self.nodes.append({'name': name, 'mesh': mesh_idx})
        return node_idx

    def build_glb(self, output_path):
        self._pad_bin(4)
        gltf = {
            'asset': {'version': '2.0', 'generator': 'BioPBL-SculptedAnatomicalEye-v2'},
            'scene': 0,
            'scenes': [{'nodes': list(range(len(self.nodes)))}],
            'nodes': self.nodes,
            'meshes': self.meshes,
            'materials': self.materials,
            'accessors': self.accessors,
            'bufferViews': self.buffer_views,
            'buffers': [{'byteLength': len(self.bin)}]
        }
        json_bytes = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
        json_pad = (4 - (len(json_bytes) % 4)) % 4
        if json_pad > 0:
            json_bytes += b' ' * json_pad

        chunk0_hdr = struct.pack('<II', len(json_bytes), 0x4E4F534A)
        chunk1_hdr = struct.pack('<II', len(self.bin), 0x004E4942)
        total_len = 12 + len(chunk0_hdr) + len(json_bytes) + len(chunk1_hdr) + len(self.bin)
        header = struct.pack('<4sII', b'glTF', 2, total_len)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, 'wb') as f:
            f.write(header)
            f.write(chunk0_hdr)
            f.write(json_bytes)
            f.write(chunk1_hdr)
            f.write(self.bin)
        print(f"✓ Refined Eye GLB generated: {output_path} ({total_len:,} bytes)")


def compute_smooth_normals(pos_arr, idx_arr, wrap_u_cols=None, grid_rows=None):
    """
    Computes area-weighted smooth vertex normals from triangle geometry.
    Optionally welds seam normals across periodic grid column boundaries so
    Fresnel X-Ray shaders never exhibit visible seam lines.
    """
    pos = np.asarray(pos_arr, dtype=np.float64)
    idx = np.asarray(idx_arr, dtype=np.int64).reshape(-1, 3)

    v0 = pos[idx[:, 0]]
    v1 = pos[idx[:, 1]]
    v2 = pos[idx[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)  # area-weighted!

    norms = np.zeros_like(pos)
    np.add.at(norms, idx[:, 0], face_normals)
    np.add.at(norms, idx[:, 1], face_normals)
    np.add.at(norms, idx[:, 2], face_normals)

    if wrap_u_cols is not None and grid_rows is not None:
        stride = wrap_u_cols + 1
        for r in range(grid_rows):
            i0 = r * stride
            i1 = r * stride + wrap_u_cols
            avg = norms[i0] + norms[i1]
            norms[i0] = avg
            norms[i1] = avg

    lengths = np.linalg.norm(norms, axis=1, keepdims=True)
    lengths = np.where(lengths < 1e-10, 1.0, lengths)
    return (norms / lengths).astype(np.float32)


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sphere_from_ab(alpha, beta):
    sa = np.sin(alpha)
    return np.stack([sa * np.cos(beta), sa * np.sin(beta), np.cos(alpha)], axis=-1)


def is_in_cutaway(alpha, beta):
    """
    Smooth super-elliptical cutaway window check in the superotemporal quadrant
    centered at (alpha_c=0.55*pi, beta_c=0.25*pi), cleanly between Superior Rectus
    (beta=90 deg) and Lateral Rectus (beta=0 deg), behind the limbus (alpha > 0.21*pi)
    and ahead of the optic nerve.
    """
    alpha_c = 0.55 * math.pi
    beta_c = 0.25 * math.pi
    # Wrap beta difference to [-pi, pi]
    db = np.arctan2(np.sin(beta - beta_c), np.cos(beta - beta_c))
    da = alpha - alpha_c
    # Superellipse radii matching the Mobius cutaway zone
    ra = 0.305 * math.pi
    rb = 0.215 * math.pi
    metric = (np.abs(da) / ra) ** 3.2 + (np.abs(db) / rb) ** 3.2
    return metric < 1.05


def merge_meshes(mesh_list):
    """Combines multiple (pos, norm, uv, idx) tuples into a single mesh."""
    all_pos, all_norm, all_uv, all_idx = [], [], [], []
    offset = 0
    for pos, norm, uv, idx in mesh_list:
        if len(pos) == 0 or len(idx) == 0:
            continue
        all_pos.append(np.asarray(pos, dtype=np.float32))
        all_norm.append(np.asarray(norm, dtype=np.float32))
        all_uv.append(np.asarray(uv, dtype=np.float32))
        all_idx.append(np.asarray(idx, dtype=np.int64) + offset)
        offset += len(pos)
    if not all_pos:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32), np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return (
        np.vstack(all_pos),
        np.vstack(all_norm),
        np.vstack(all_uv),
        np.concatenate(all_idx)
    )


# =============================================================================
# 1. WATERTIGHT CONFORMAL CUTAWAY GLOBE (SCLERA + WALL RIM + RETINA + CILIARY)
# =============================================================================

# Anatomical Constants
R_SCLERA_OUT = 1.20
R_CHOROID_MID = 1.135
R_RETINA_IN = 1.075
ALPHA_LIMBUS = 0.195 * math.pi  # ~35.1 deg around +Z optic axis
BETA_CUT = 0.25 * math.pi       # 45 deg superotemporal (between SR and LR)
ALPHA_CUT = 0.55 * math.pi
OPTIC_DISC_ALPHA = 0.915 * math.pi
OPTIC_DISC_BETA = 1.03 * math.pi  # ~15 deg nasal, slightly inferior


def _build_mobius_annulus_map():
    """
    Constructs exact Mobius transformation on the stereographic plane mapping:
      - Circle 1: Anterior Limbus circle (alpha = ALPHA_LIMBUS around +Z) -> |zeta| = r1
      - Circle 2: Superotemporal cutaway circle (center ALPHA_CUT, radius rho2) -> |zeta| = r2
    """
    rho2 = 0.275 * math.pi
    R1 = math.tan(ALPHA_LIMBUS * 0.5)
    a = math.tan((ALPHA_CUT - rho2) * 0.5)
    b = math.tan((ALPHA_CUT + rho2) * 0.5)

    S = 2.0 * (R1 * R1 + a * b) / (a + b)
    disc = math.sqrt(max(1e-12, S * S - 4.0 * R1 * R1))
    x1 = 0.5 * (S - disc)
    x2 = 0.5 * (S + disc)

    r1 = (R1 - x1) / (x2 - R1)
    r2 = (a - x1) / (x2 - a)
    return x1, x2, r1, r2


def _mobius_sphere_dirs(r_grid, theta_grid, x1, x2):
    """Maps annulus points (r, theta) via inverse Mobius + inverse stereographic to S^2."""
    zeta = r_grid * np.exp(1j * theta_grid)
    w = (x2 * zeta - x1) / (zeta - 1.0)
    wx = np.real(w)
    wy = np.imag(w)
    w2 = wx * wx + wy * wy
    denom = 1.0 + w2

    xr = (2.0 * wx) / denom
    yr = (2.0 * wy) / denom
    zr = (1.0 - w2) / denom

    # Rotate around Z by BETA_CUT to place cutaway at superotemporal quadrant
    cb = math.cos(BETA_CUT)
    sb = math.sin(BETA_CUT)
    x = xr * cb - yr * sb
    y = xr * sb + yr * cb
    z = zr
    return np.stack([x, y, z], axis=-1)


def _eval_globe_surface(dirs, tau, is_inner=False):
    """
    Evaluates exact anatomical radii along the outer sclera or inner retina/ciliary cup,
    including optic disc cup, macula dimple, muscle insertion subtle ridges, and ciliary body.
    """
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    alpha = np.arccos(np.clip(z, -1.0, 1.0))
    beta = np.arctan2(y, x)

    if not is_inner:
        r = np.full_like(alpha, R_SCLERA_OUT)
        # Subtle anterior limbal sulcus rounding near alpha = ALPHA_LIMBUS
        limbus_blend = np.exp(-((alpha - ALPHA_LIMBUS) / 0.045) ** 2)
        r -= 0.008 * limbus_blend

        # Subtle sclera nerve exit cone flare around optic nerve head
        od_dir = sphere_from_ab(OPTIC_DISC_ALPHA, OPTIC_DISC_BETA)
        od_dot = np.clip(x * od_dir[0] + y * od_dir[1] + z * od_dir[2], -1.0, 1.0)
        od_ang = np.arccos(od_dot)
        r += 0.032 * np.exp(-(od_ang / 0.16) ** 2)
        return r
    else:
        r = np.full_like(alpha, R_RETINA_IN)

        # 1. Ciliary body & Ora Serrata thickening near the anterior margin (alpha ~ 0.195pi to 0.34pi)
        # Pars plana & pars plicata thicken inward cleanly behind the iris root
        cil_mask = smoothstep(0.35 * math.pi, 0.23 * math.pi, alpha)
        # 72 smooth ciliary processes along the pars plicata crest
        pars_plicata = np.exp(-((alpha - 0.235 * math.pi) / 0.038) ** 2)
        flutes = 0.5 + 0.5 * np.cos(beta * 72.0)
        r -= cil_mask * 0.24
        r -= pars_plicata * (0.095 + 0.065 * flutes)

        # Taper cleanly back to limbus margin so sclera & inner layer join cleanly
        anterior_taper = smoothstep(0.192 * math.pi, 0.215 * math.pi, alpha)
        r = R_RETINA_IN * (1.0 - anterior_taper) + r * anterior_taper
        # Match limbus radius at alpha = ALPHA_LIMBUS
        limbus_join = smoothstep(0.215 * math.pi, ALPHA_LIMBUS, alpha)
        r = r * (1.0 - limbus_join) + (R_SCLERA_OUT - 0.03) * limbus_join

        # 2. Optic Disc Physiological Cup (gentle raised collar + central cup)
        od_dir = sphere_from_ab(OPTIC_DISC_ALPHA, OPTIC_DISC_BETA)
        od_dot = np.clip(x * od_dir[0] + y * od_dir[1] + z * od_dir[2], -1.0, 1.0)
        od_ang = np.arccos(od_dot)
        r -= 0.022 * np.exp(-((od_ang - 0.075) / 0.028) ** 2)  # collar rim inward
        r += 0.045 * np.exp(-(od_ang / 0.048) ** 2)            # central cup outward

        # 3. Macula / Fovea subtle dimple near posterior optic axis
        fov_ang = np.arccos(np.clip(-z, -1.0, 1.0))
        r += 0.015 * np.exp(-(fov_ang / 0.055) ** 2)
        return r


def build_watertight_cutaway_globe():
    """
    Builds a single continuous, watertight, high-resolution mesh representing:
      - Outer Sclera surface
      - Rounded multi-step anatomical cutaway cross-section wall (Sclera -> Choroid -> Retina)
      - Inner concave Retina surface & corrugated Ciliary Body corona
    Because the entire strip sweeps across a periodic circular index parameter (j = 0..n_theta),
    there are ZERO gaps, ZERO staircase cut triangles, and 100% continuous smooth normals.
    """
    x1, x2, r1, r2 = _build_mobius_annulus_map()
    n_theta = 160
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta + 1)

    # Smooth organic super-elliptical cutaway curve cleanly between SR and LR
    r_max_theta = r2 * (1.0 + 0.055 * np.cos(2.0 * thetas - 0.35))

    # Build a single continuous profile parameter s across the wall loop:
    # Segment A: Outer Sclera from Limbus (tau=0) -> Cutaway Edge (tau=1) [n_out = 56]
    # Segment B: Cutaway Bevel Sclera->Choroid->Retina (rounded step rim) [n_rim = 14]
    # Segment C: Inner Retina/Ciliary from Cutaway Edge (tau=1) -> Limbus (tau=0) [n_in = 56]
    # Segment D: Anterior Limbus junction lip back to Outer Sclera [n_lim = 6]
    n_out = 58
    n_rim = 14
    n_in = 58
    n_lim = 6

    profile_pts = []  # list of shape (n_theta+1, 3)

    # Segment A: Outer Sclera (tau: 0 -> 1)
    for k in range(n_out):
        tau = k / float(n_out - 1)
        # Slightly cluster rings near cutaway and near limbus for extra sharpness
        t_warped = 0.5 - 0.5 * math.cos(tau * math.pi)
        r_ann = r1 + t_warped * (r_max_theta - r1)
        dirs = _mobius_sphere_dirs(r_ann, thetas, x1, x2)
        radii = _eval_globe_surface(dirs, t_warped, is_inner=False)
        # Subtle bevel right at the outer lip (tau -> 1)
        radii -= 0.014 * smoothstep(0.92, 1.0, t_warped)
        profile_pts.append(dirs * radii[..., None])

    # Boundary directions right at cutaway edge (tau = 1)
    dirs_cut = _mobius_sphere_dirs(r_max_theta, thetas, x1, x2)
    r_cut_out = _eval_globe_surface(dirs_cut, np.ones_like(thetas), is_inner=False)
    r_cut_in = _eval_globe_surface(dirs_cut, np.ones_like(thetas), is_inner=True)

    # Tangent direction pointing slightly outward into the cutaway window to give the rim a nice organic bevel
    cut_center_dir = sphere_from_ab(ALPHA_CUT, BETA_CUT)
    outward_tangent = cut_center_dir[None, :] - (np.sum(dirs_cut * cut_center_dir[None, :], axis=1, keepdims=True)) * dirs_cut
    ot_norm = np.linalg.norm(outward_tangent, axis=1, keepdims=True)
    outward_tangent = outward_tangent / np.where(ot_norm < 1e-8, 1.0, ot_norm)

    # Segment B: Sculpted 3-layer Cross-Section Cutaway Rim (Sclera lip -> Choroid groove -> Retina lip)
    for k in range(1, n_rim):
        f = k / float(n_rim)
        # Radius sweeps from r_cut_out - 0.014 down to r_cut_in
        rad = (r_cut_out - 0.014) * (1.0 - f) + r_cut_in * f
        # Anatomical relief: choroid middle layer forms a subtle protruding/beaded middle band!
        bevel = 0.018 * math.sin(f * math.pi) + 0.009 * np.sin(f * 3.0 * math.pi)
        pt = dirs_cut * rad[:, None] + outward_tangent * bevel
        profile_pts.append(pt)

    # Segment C: Inner Retina & Ciliary Body (tau: 1 -> 0)
    for k in range(n_in):
        tau = 1.0 - (k / float(n_in - 1))
        t_warped = 0.5 - 0.5 * math.cos(tau * math.pi)
        r_ann = r1 + t_warped * (r_max_theta - r1)
        dirs = _mobius_sphere_dirs(r_ann, thetas, x1, x2)
        radii = _eval_globe_surface(dirs, t_warped, is_inner=True)
        # Subtle bevel right at inner lip (tau -> 1)
        radii += 0.010 * smoothstep(0.94, 1.0, t_warped)
        profile_pts.append(dirs * radii[..., None])

    # Segment D: Anterior Limbus Flange closing cleanly from inner ciliary lip to outer sclera at tau=0
    dirs_lim = _mobius_sphere_dirs(np.full_like(thetas, r1), thetas, x1, x2)
    r_lim_in = _eval_globe_surface(dirs_lim, np.zeros_like(thetas), is_inner=True)
    r_lim_out = _eval_globe_surface(dirs_lim, np.zeros_like(thetas), is_inner=False)
    for k in range(1, n_lim):
        f = k / float(n_lim)
        rad = r_lim_in * (1.0 - f) + r_lim_out * f
        # Slight anterior rounding into cornea limbus seat
        dz = 0.014 * math.sin(f * math.pi)
        pt = dirs_lim * rad[:, None]
        pt[:, 2] += dz
        profile_pts.append(pt)

    # Convert profile loop into closed indexed mesh
    n_rows = len(profile_pts)
    stride = n_theta + 1
    positions = np.vstack(profile_pts)  # (n_rows * stride, 3)

    u_coords = np.tile(np.linspace(0.0, 1.0, stride), n_rows)
    v_coords = np.repeat(np.linspace(0.0, 1.0, n_rows), stride)
    uvs = np.stack([u_coords, v_coords], axis=-1).astype(np.float32)

    indices = []
    for r in range(n_rows):
        r_next = (r + 1) % n_rows
        for j in range(n_theta):
            p1 = r * stride + j
            p2 = p1 + 1
            p3 = r_next * stride + j
            p4 = p3 + 1
            indices.extend([p1, p3, p2, p2, p3, p4])

    idx_arr = np.asarray(indices, dtype=np.int64)
    normals = compute_smooth_normals(positions, idx_arr, wrap_u_cols=n_theta, grid_rows=n_rows)

    # Also separate indices by region? Wait: putting Outer Sclera, Rim, and Inner Retina+Ciliary
    # as clean vertex/primitive groups OR separate primitives sharing the exact boundary vertices
    # lets Three.js assign subtly different holographic weights (e.g., sharper rim & ciliary glow,
    # softer sclera shell) with ZERO visual seams!
    # Let's return 3 primitives sharing the exact smooth vertices & welded normals!
    # Region A: rows [0 .. n_out-1] -> Sclera Outer Shell
    # Region B: rows [n_out-1 .. n_out+n_rim-1] -> Cutaway Wall Rim
    # Region C: rows [n_out+n_rim-1 .. n_rows] -> Inner Retina & Ciliary Cup
    idx_sclera, idx_rim, idx_retina = [], [], []
    rim_start = n_out - 1
    rim_end = n_out + n_rim - 1
    for r in range(n_rows):
        r_next = (r + 1) % n_rows
        target = idx_sclera if r < rim_start else (idx_rim if r < rim_end else idx_retina)
        for j in range(n_theta):
            p1 = r * stride + j
            p2 = p1 + 1
            p3 = r_next * stride + j
            p4 = p3 + 1
            target.extend([p1, p3, p2, p2, p3, p4])

    return positions.astype(np.float32), normals, uvs, (idx_sclera, idx_rim, idx_retina)


# =============================================================================
# 2. CORNEA ANTERIOR DOME (CLOSED MENISCUS SHELL MEETING LIMBUS FLUSH)
# =============================================================================

def build_cornea_meniscus_dome():
    """
    Generates a smooth closed optical meniscus shell for the cornea:
      - True smaller-radius optical spherical cap (R_c = 0.76) meeting the circular
        limbus (r_lim = 0.690, z_lim = 0.982) at the exact anatomical corneoscleral
        sulcus angle without any horizontal bulge or shelf.
    """
    r_lim = R_SCLERA_OUT * math.sin(ALPHA_LIMBUS)  # ~0.690
    z_lim = R_SCLERA_OUT * math.cos(ALPHA_LIMBUS)  # ~0.982

    # Choose anterior spherical cap radius & center passing smoothly through (r_lim, z_lim)
    r_c_out = 0.785
    dz_lim = math.sqrt(max(1e-6, r_c_out ** 2 - r_lim ** 2))
    z_c_out = z_lim - dz_lim
    psi_max = math.asin(min(1.0, r_lim / r_c_out))

    # Inner corneal endothelium (thinner meniscus inside)
    r_lim_in = r_lim - 0.036
    r_c_in = 0.730
    dz_lim_in = math.sqrt(max(1e-6, r_c_in ** 2 - r_lim_in ** 2))
    z_c_in = z_lim - 0.012 - dz_lim_in
    psi_max_in = math.asin(min(1.0, r_lim_in / r_c_in))

    n_seg = 96
    n_out = 28
    n_lip = 5
    n_in = 24
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)

    ring_pts = []
    # Outer dome: apex (psi=0) -> limbus (psi=psi_max)
    for k in range(n_out):
        psi = psi_max * (k / float(n_out - 1))
        rad = r_c_out * math.sin(psi)
        z = z_c_out + r_c_out * math.cos(psi)
        ring_pts.append(np.stack([rad * np.cos(thetas), rad * np.sin(thetas), np.full_like(thetas, z)], axis=-1))

    # Smooth rounded limbus bevel connecting outer to inner endothelium
    for k in range(1, n_lip):
        f = k / float(n_lip)
        rad = r_lim * (1.0 - f) + r_lim_in * f
        z = z_lim * (1.0 - f) + (z_lim - 0.012) * f - 0.006 * math.sin(f * math.pi)
        ring_pts.append(np.stack([rad * np.cos(thetas), rad * np.sin(thetas), np.full_like(thetas, z)], axis=-1))

    # Inner endothelium: limbus -> inner apex
    for k in range(n_in):
        psi = psi_max_in * (1.0 - (k / float(n_in - 1)))
        rad = r_c_in * math.sin(psi)
        z = z_c_in + r_c_in * math.cos(psi)
        ring_pts.append(np.stack([rad * np.cos(thetas), rad * np.sin(thetas), np.full_like(thetas, z)], axis=-1))

    n_rows = len(ring_pts)
    stride = n_seg + 1
    positions = np.vstack(ring_pts)

    u_coords = np.tile(np.linspace(0.0, 1.0, stride), n_rows)
    v_coords = np.repeat(np.linspace(0.0, 1.0, n_rows), stride)
    uvs = np.stack([u_coords, v_coords], axis=-1).astype(np.float32)

    indices = []
    for r in range(n_rows - 1):
        for j in range(n_seg):
            p1 = r * stride + j
            p2 = p1 + 1
            p3 = (r + 1) * stride + j
            p4 = p3 + 1
            indices.extend([p1, p3, p2, p2, p3, p4])

    idx_arr = np.asarray(indices, dtype=np.int64)
    normals = compute_smooth_normals(positions, idx_arr, wrap_u_cols=n_seg, grid_rows=n_rows)
    return positions.astype(np.float32), normals, uvs, idx_arr


# =============================================================================
# 3. HIGH-DETAIL SCULPTED IRIS DIAPHRAGM (RADIAL TRABECULAE, CRYPTS & RUFF)
# =============================================================================

def build_sculpted_iris():
    """
    Generates a genuine closed 3D volumetric iris diaphragm with:
      - Smoothly rounded pupillary ruff around r_pupil = 0.205
      - Undulating collarette crown around r = 0.34
      - 64 branching radial iris stromal fibers & Fuchs' crypt depressions
      - Posterior pigmented epithelium backing smoothly seated at the iris root (r = 0.65)
    """
    r_pupil = 0.205
    r_root = 0.655
    z_root = 0.945
    z_pupil = 1.015  # Slight physiological anterior bow over the lens

    n_seg = 160
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)

    ring_pts = []
    # Closed cross-section profile wrapping from back root -> back face -> rounded pupil lip -> front sculpted stroma -> front root
    n_front = 28
    n_lip = 8
    n_back = 18

    # 1. Back surface: outer root (frac=1) -> pupil inner edge (frac=0)
    for k in range(n_back):
        frac = 1.0 - (k / float(n_back - 1))
        r = r_pupil + (r_root - r_pupil) * frac
        z = z_pupil - 0.018 + (z_root - z_pupil) * (frac ** 1.25)
        ring_pts.append(np.stack([r * np.cos(thetas), r * np.sin(thetas), np.full_like(thetas, z)], axis=-1))

    # 2. Rounded pupillary margin lip curling from back to front
    for k in range(1, n_lip):
        f = k / float(n_lip)
        ang = math.pi * f
        r = r_pupil - 0.010 * math.sin(ang) + 0.003 * np.sin(thetas * 32.0)
        z = np.full_like(thetas, z_pupil - 0.018 * math.cos(ang))
        ring_pts.append(np.stack([r * np.cos(thetas), r * np.sin(thetas), z], axis=-1))

    # 3. Front Sculpted Stroma: pupil (frac=0) -> outer root (frac=1)
    for k in range(n_front):
        frac = k / float(n_front - 1)
        # Organic collarette wavy radius shift around frac ~ 0.30
        collarette_wave = 0.014 * np.sin(thetas * 18.0) + 0.008 * np.cos(thetas * 31.0 + 0.7)
        r = r_pupil + (r_root - r_pupil) * frac

        # Base iris bow profile
        z_base = z_pupil + (z_root - z_pupil) * (frac ** 1.35) + 0.016 * math.exp(-((frac - 0.28) / 0.14) ** 2)

        # Collarette peak + radial branching trabeculae + Fuchs' crypt troughs
        collarette_ring = np.exp(-((frac - (0.30 + collarette_wave)) / 0.08) ** 2)
        radial_phase = thetas * 54.0 + 1.4 * np.sin(frac * 9.0 + thetas * 7.0)
        radial_fibers = np.sin(radial_phase) * 0.0075 * math.sin(frac * math.pi)
        fine_fibers = np.sin(thetas * 108.0 - frac * 6.0) * 0.0035 * smoothstep(0.22, 0.75, frac)
        crypts = -0.008 * np.maximum(0.0, np.cos(thetas * 16.0 + 0.5) * np.sin(frac * math.pi * 2.2)) * smoothstep(0.25, 0.85, frac)
        furrows = 0.0045 * np.sin(frac * math.pi * 7.0) * smoothstep(0.35, 0.95, frac)

        z = z_base + 0.014 * collarette_ring + radial_fibers + fine_fibers + crypts + furrows
        ring_pts.append(np.stack([r * np.cos(thetas), r * np.sin(thetas), z], axis=-1))

    n_rows = len(ring_pts)
    stride = n_seg + 1
    positions = np.vstack(ring_pts)

    u_coords = np.tile(np.linspace(0.0, 1.0, stride), n_rows)
    v_coords = np.repeat(np.linspace(0.0, 1.0, n_rows), stride)
    uvs = np.stack([u_coords, v_coords], axis=-1).astype(np.float32)

    indices = []
    for r in range(n_rows):
        r_next = (r + 1) % n_rows
        for j in range(n_seg):
            p1 = r * stride + j
            p2 = p1 + 1
            p3 = r_next * stride + j
            p4 = p3 + 1
            indices.extend([p1, p2, p3, p2, p4, p3])

    idx_arr = np.asarray(indices, dtype=np.int64)
    normals = compute_smooth_normals(positions, idx_arr, wrap_u_cols=n_seg, grid_rows=n_rows)
    return positions.astype(np.float32), normals, uvs, idx_arr


# =============================================================================
# 4. ASYMMETRIC BICONVEX CRYSTALLINE LENS & 3D SUSPENSORY ZONULAR FILAMENTS
# =============================================================================

def build_biconvex_lens():
    """
    Generates an asymmetric biconvex crystalline lens seated directly behind the pupil:
      - Equatorial radius r = 0.435 at z_eq = 0.76
      - Flatter anterior pole (z = 0.92), steeper posterior pole (z = 0.51)
    """
    r_eq = 0.435
    z_eq = 0.755
    a_ant = 0.165
    a_post = 0.245

    n_stacks = 36
    n_seg = 96
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)

    ring_pts = []
    for i in range(n_stacks + 1):
        phi = (i / float(n_stacks) - 0.5) * math.pi  # -pi/2 (back) -> +pi/2 (front)
        r = r_eq * math.cos(phi)
        dz = (a_ant if phi >= 0 else a_post) * math.sin(phi)
        z = z_eq + dz
        ring_pts.append(np.stack([r * np.cos(thetas), r * np.sin(thetas), np.full_like(thetas, z)], axis=-1))

    n_rows = len(ring_pts)
    stride = n_seg + 1
    positions = np.vstack(ring_pts)
    u_coords = np.tile(np.linspace(0.0, 1.0, stride), n_rows)
    v_coords = np.repeat(np.linspace(0.0, 1.0, n_rows), stride)
    uvs = np.stack([u_coords, v_coords], axis=-1).astype(np.float32)

    indices = []
    for r in range(n_rows - 1):
        for j in range(n_seg):
            p1 = r * stride + j
            p2 = p1 + 1
            p3 = (r + 1) * stride + j
            p4 = p3 + 1
            indices.extend([p1, p3, p2, p2, p3, p4])

    idx_arr = np.asarray(indices, dtype=np.int64)
    normals = compute_smooth_normals(positions, idx_arr, wrap_u_cols=n_seg, grid_rows=n_rows)
    return positions.astype(np.float32), normals, uvs, idx_arr


def _build_smooth_tube(pts, radii, sides=8, cap_start=True, cap_end=True):
    """
    Sweeps a smooth parallel-transported circular/octagonal tube along a 3D polyline.
    Zero twist distortion, watertight end caps, and smooth area-weighted normals.
    """
    pts = np.asarray(pts, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    n_pts = len(pts)
    if n_pts < 2:
        return [], [], [], []

    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if n_pts > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]
    t_len = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.where(t_len < 1e-9, 1.0, t_len)

    # Initial frame via non-collinear helper vector
    t0 = tangents[0]
    ref = np.array([0.0, 1.0, 0.0]) if abs(t0[1]) < 0.85 else np.array([1.0, 0.0, 0.0])
    n_vec = np.cross(t0, ref)
    n_vec /= np.linalg.norm(n_vec)
    b_vec = np.cross(t0, n_vec)

    angs = np.linspace(0.0, 2.0 * math.pi, sides + 1)
    ca, sa = np.cos(angs), np.sin(angs)

    rings = []
    for i in range(n_pts):
        if i > 0:
            # Parallel transport frame from tangents[i-1] to tangents[i]
            ti = tangents[i]
            n_vec = n_vec - np.dot(n_vec, ti) * ti
            nl = np.linalg.norm(n_vec)
            if nl < 1e-8:
                ref = np.array([0.0, 1.0, 0.0]) if abs(ti[1]) < 0.85 else np.array([1.0, 0.0, 0.0])
                n_vec = np.cross(ti, ref)
                n_vec /= np.linalg.norm(n_vec)
            else:
                n_vec /= nl
            b_vec = np.cross(ti, n_vec)

        ring = pts[i][None, :] + radii[i] * (ca[:, None] * n_vec[None, :] + sa[:, None] * b_vec[None, :])
        rings.append(ring)

    stride = sides + 1
    positions = np.vstack(rings)
    u_coords = np.tile(np.linspace(0.0, 1.0, stride), n_pts)
    v_coords = np.repeat(np.linspace(0.0, 1.0, n_pts), stride)
    uvs = np.stack([u_coords, v_coords], axis=-1).astype(np.float32)

    indices = []
    for r in range(n_pts - 1):
        for j in range(sides):
            p1 = r * stride + j
            p2 = p1 + 1
            p3 = (r + 1) * stride + j
            p4 = p3 + 1
            indices.extend([p1, p3, p2, p2, p3, p4])

    # Optional center cap vertices
    pos_list = list(positions)
    uv_list = list(uvs)
    if cap_start:
        c_idx = len(pos_list)
        pos_list.append(pts[0])
        uv_list.append([0.5, 0.0])
        for j in range(sides):
            indices.extend([c_idx, j, j + 1])
    if cap_end:
        c_idx = len(pos_list)
        base = (n_pts - 1) * stride
        pos_list.append(pts[-1])
        uv_list.append([0.5, 1.0])
        for j in range(sides):
            indices.extend([c_idx, base + j + 1, base + j])

    pos_np = np.asarray(pos_list, dtype=np.float32)
    uv_np = np.asarray(uv_list, dtype=np.float32)
    idx_np = np.asarray(indices, dtype=np.int64)
    normals = compute_smooth_normals(pos_np, idx_np)
    return pos_np, normals, uv_np, idx_np


def build_ciliary_zonules():
    """
    Builds 72 individual 3D suspensory zonular fibers (anterior & posterior crossing fans)
    anchoring the crystalline lens equator cleanly to the corrugated ciliary processes!
    """
    meshes = []
    n_fibers = 72
    for i in range(n_fibers):
        theta = 2.0 * math.pi * (i / float(n_fibers))
        # Alternate anterior, equatorial, and posterior zonular attachments
        layer = i % 3
        z_lens = 0.785 if layer == 0 else (0.755 if layer == 1 else 0.720)
        r_lens = 0.425 if layer == 1 else 0.410
        theta_lens = theta + (0.025 if layer == 0 else (-0.025 if layer == 2 else 0.0))

        # Outer attachment on ciliary process crest (pars plicata at alpha ~ 0.235*pi)
        r_cil = 0.745 + 0.02 * math.cos(theta * 72.0)
        z_cil = 0.805 - 0.025 * (layer == 2)

        p0 = np.array([r_lens * math.cos(theta_lens), r_lens * math.sin(theta_lens), z_lens])
        p2 = np.array([r_cil * math.cos(theta), r_cil * math.sin(theta), z_cil])
        p1 = 0.5 * (p0 + p2) + np.array([0.0, 0.0, 0.008 if layer == 0 else -0.005])

        # 4-point smooth curve
        ts = np.linspace(0.0, 1.0, 5)
        pts = np.array([((1 - t) ** 2) * p0 + 2 * (1 - t) * t * p1 + (t ** 2) * p2 for t in ts])
        rads = np.array([0.0055, 0.0042, 0.0038, 0.0044, 0.0062])
        meshes.append(_build_smooth_tube(pts, rads, sides=6, cap_start=True, cap_end=True))

    return merge_meshes(meshes)


# =============================================================================
# 5. RECURSIVE CUBIC-SPLINE VASCULAR TREES (RETINAL & EPISCLERAL)
# =============================================================================

def _catmull_rom_sample(ctrl_pts, samples_per_seg=6):
    pts = np.asarray(ctrl_pts, dtype=np.float64)
    if len(pts) < 2:
        return pts
    ext = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for s in range(samples_per_seg):
            t = s / float(samples_per_seg)
            t2, t3 = t * t, t * t * t
            pos = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pos)
    out.append(pts[-1])
    return np.asarray(out, dtype=np.float64)


def _trace_surface_vessel(start_ab, dir_ab, arc_len, r_surf, r_start, r_end, rng, depth=0, max_depth=2, allow_cutaway_avoid=True, is_inner=True):
    """
    Traces a smooth, sinuous vessel path hugging the eye's spherical surface (r_surf),
    with recursive dichotomous Y-bifurcations and automatic avoidance of the cutaway hole.
    """
    meshes = []
    n_ctrl = 8 if depth == 0 else (6 if depth == 1 else 5)
    ab_pts = [np.array(start_ab, dtype=np.float64)]

    cur_a, cur_b = start_ab
    cur_da, cur_db = dir_ab
    step_len = arc_len / float(n_ctrl - 1)

    for k in range(1, n_ctrl):
        # Gentle organic sinusoidal curvature (no sharp zig-zags)
        wiggle = rng.uniform(-0.085, 0.085)
        ca, sa = math.cos(wiggle), math.sin(wiggle)
        nda = cur_da * ca - cur_db * sa
        ndb = cur_da * sa + cur_db * ca
        norm_d = math.hypot(nda, ndb)
        cur_da, cur_db = nda / norm_d, ndb / norm_d

        # Step scaled in beta by 1/sin(alpha) to keep true arc length
        sin_a = max(0.28, math.sin(cur_a))
        next_a = cur_a + cur_da * step_len
        next_b = cur_b + (cur_db * step_len) / sin_a

        # Keep within retina bounds (between ora serrata alpha=0.35*pi and posterior pole)
        if is_inner and next_a < 0.36 * math.pi:
            break
        if (not is_inner) and (next_a < ALPHA_LIMBUS + 0.05 or next_a > 0.88 * math.pi):
            break
        if allow_cutaway_avoid and is_in_cutaway(np.array([next_a]), np.array([next_b]))[0]:
            break

        cur_a, cur_b = next_a, next_b
        ab_pts.append(np.array([cur_a, cur_b], dtype=np.float64))

    if len(ab_pts) >= 2:
        # Project control points onto exact sphere surface and sample smoothly with Catmull-Rom
        ab_dense = _catmull_rom_sample(ab_pts, samples_per_seg=6)
        alphas = ab_dense[:, 0]
        betas = ab_dense[:, 1]
        dirs = sphere_from_ab(alphas, betas)
        pts_3d = dirs * r_surf

        n_pts = len(pts_3d)
        rads = np.linspace(r_start, r_end, n_pts)
        meshes.append(_build_smooth_tube(pts_3d, rads, sides=8, cap_start=True, cap_end=True))

        # Recursive Y-bifurcations along the trunk
        if depth < max_depth and len(ab_pts) >= 4:
            branch_indices = [len(ab_pts) // 2, len(ab_pts) - 2] if depth == 0 else [len(ab_pts) // 2]
            for bi in branch_indices:
                frac = bi / float(len(ab_pts) - 1)
                b_rad_start = (r_start * (1.0 - frac) + r_end * frac) * 0.76
                b_rad_end = max(0.0022, b_rad_start * 0.38)
                # Gentle natural branching angle (~24-30 deg)
                side_ang = (0.44 if (bi % 2 == 0) else -0.44) + rng.uniform(-0.08, 0.08)
                ca, sa = math.cos(side_ang), math.sin(side_ang)
                tang = ab_pts[min(bi + 1, len(ab_pts) - 1)] - ab_pts[bi - 1]
                tang_b = np.array([tang[0], tang[1] * max(0.28, math.sin(ab_pts[bi][0]))])
                tn = np.linalg.norm(tang_b)
                if tn > 1e-6:
                    tang_b /= tn
                    b_dir = (tang_b[0] * ca - tang_b[1] * sa, tang_b[0] * sa + tang_b[1] * ca)
                    meshes.extend(_trace_surface_vessel(
                        tuple(ab_pts[bi]), b_dir, arc_len * 0.56, r_surf,
                        b_rad_start, b_rad_end, rng, depth=depth + 1, max_depth=max_depth,
                        allow_cutaway_avoid=allow_cutaway_avoid, is_inner=is_inner
                    ))
    return meshes


def build_retinal_vascular_tree():
    """
    Builds realistic bifurcating central retinal artery & vein arcades radiating from the
    optic disc center across the intact concave retinal bowl (superior/inferior temporal & nasal arcades).
    """
    rng = random.Random(42)
    meshes = []
    r_surf = R_RETINA_IN - 0.007  # Embedded cleanly right on inner retina surface

    # Major arcades emerging from optic disc (OPTIC_DISC_ALPHA, OPTIC_DISC_BETA):
    # Directions (d_alpha, d_beta): negative d_alpha goes forward toward equator; +db goes Superior/Temporal
    trunks = [
        # Superior temporal arcade (arches up and around macula toward cutaway rim!)
        ((-0.82, -0.58), 1.35, 0.022, 0.005),
        ((-0.78, -0.62), 1.28, 0.017, 0.004),  # Paired companion venule/arteriole
        # Inferior temporal arcade (arches downward toward inferotemporal retina!)
        ((-0.72, 0.68), 1.48, 0.023, 0.005),
        ((-0.68, 0.72), 1.42, 0.017, 0.004),
        # Superior nasal arcade
        ((-0.88, -0.18), 1.15, 0.019, 0.005),
        # Inferior nasal arcade
        ((-0.85, 0.22), 1.18, 0.019, 0.005),
        # Medial macular twigs
        ((-0.35, -0.92), 0.75, 0.014, 0.004),
        ((-0.25, 0.94), 0.72, 0.014, 0.004),
    ]

    for dir_ab, arc_len, r0, r1 in trunks:
        meshes.extend(_trace_surface_vessel(
            (OPTIC_DISC_ALPHA, OPTIC_DISC_BETA), dir_ab, arc_len, r_surf,
            r0, r1, rng, depth=0, max_depth=2, allow_cutaway_avoid=True, is_inner=True
        ))

    return merge_meshes(meshes)


def build_episcleral_vessels():
    """
    Builds delicate tapering branching micro-vessels across the intact outer sclera
    (anterior ciliary & episcleral plexuses), strictly avoiding the cutaway and cornea.
    """
    rng = random.Random(108)
    meshes = []
    r_surf = R_SCLERA_OUT + 0.003

    # Roots emerging near the 4 rectus insertions and equatorial vortex veins
    roots = [
        ((0.46 * math.pi, 1.00 * math.pi), (-0.75, 0.35), 0.62),   # Nasal-anterior
        ((0.52 * math.pi, 1.15 * math.pi), (-0.65, -0.45), 0.65),
        ((0.44 * math.pi, 1.50 * math.pi), (-0.82, 0.25), 0.60),   # Inferior-anterior
        ((0.48 * math.pi, 1.72 * math.pi), (-0.68, 0.42), 0.64),   # Inferotemporal
        ((0.42 * math.pi, 1.88 * math.pi), (-0.78, -0.35), 0.58),
        ((0.40 * math.pi, 0.75 * math.pi), (-0.72, 0.38), 0.58),   # Superonasal
        ((0.72 * math.pi, 1.35 * math.pi), (-0.80, -0.30), 0.55),  # Posterior vortex branch
        ((0.70 * math.pi, 1.68 * math.pi), (-0.82, 0.30), 0.55),
    ]

    for start_ab, dir_ab, arc_len in roots:
        meshes.extend(_trace_surface_vessel(
            start_ab, dir_ab, arc_len, r_surf,
            0.0068, 0.0020, rng, depth=0, max_depth=2, allow_cutaway_avoid=True, is_inner=False
        ))

    return merge_meshes(meshes)


# =============================================================================
# 6. OPTIC NERVE TRUNK (FLARED DURAL SHEATH + SCULPTED FASCICLE CORE)
# =============================================================================

def build_optic_nerve_system():
    """
    Builds the posterior optic nerve assembly cleanly without additive tube overlap blowout:
      1. Thick hollow Dural/Meningeal Sheath flaring seamlessly into the posterior sclera
         (z ~ -1.16 to -2.38), with organic longitudinal meningeal ridges.
      2. Single continuous fluted Axon Fascicle Core mesh (12 sculpted fascicle ribs +
         beveled posterior cut face) + subtle central retinal vessel pair.
    """
    od_dir = sphere_from_ab(OPTIC_DISC_ALPHA, OPTIC_DISC_BETA)
    p_start = od_dir * (R_SCLERA_OUT - 0.06)
    p_junc = od_dir * (R_SCLERA_OUT + 0.06)
    p_mid = np.array([p_junc[0] - 0.14, p_junc[1] - 0.04, p_junc[2] - 0.58])
    p_end = np.array([p_junc[0] - 0.34, p_junc[1] - 0.09, -2.36])

    centerline = _catmull_rom_sample([p_start, p_junc, p_mid, p_end], samples_per_seg=8)
    n_pts = len(centerline)

    tangents = np.zeros_like(centerline)
    tangents[0] = centerline[1] - centerline[0]
    tangents[-1] = centerline[-1] - centerline[-2]
    tangents[1:-1] = centerline[2:] - centerline[:-2]
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)

    ref = np.array([0.0, 1.0, 0.0])
    n_vec = np.cross(tangents[0], ref)
    n_vec /= np.linalg.norm(n_vec)
    b_vec = np.cross(tangents[0], n_vec)

    frames = []
    for i in range(n_pts):
        if i > 0:
            ti = tangents[i]
            n_vec = n_vec - np.dot(n_vec, ti) * ti
            n_vec /= np.linalg.norm(n_vec)
            b_vec = np.cross(ti, n_vec)
        frames.append((n_vec.copy(), b_vec.copy()))

    n_seg = 48
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
    ct, st = np.cos(thetas), np.sin(thetas)

    sheath_rings = []
    fracs = np.linspace(0.0, 1.0, n_pts)
    r_out_curve = 0.235 + 0.145 * np.exp(-(fracs / 0.18) ** 2)
    r_in_curve = 0.180 + 0.045 * np.exp(-(fracs / 0.18) ** 2)

    for i in range(n_pts):
        nv, bv = frames[i]
        ripple = 1.0 + 0.022 * np.sin(thetas * 12.0 + fracs[i] * 2.5)
        rad = r_out_curve[i] * ripple
        ring = centerline[i][None, :] + (rad * ct)[:, None] * nv[None, :] + (rad * st)[:, None] * bv[None, :]
        sheath_rings.append(ring)

    for f in [0.25, 0.55, 0.85]:
        rad = r_out_curve[-1] * (1.0 - f) + r_in_curve[-1] * f
        offset_z = 0.012 * math.sin(f * math.pi)
        nv, bv = frames[-1]
        ring = (centerline[-1] + tangents[-1] * offset_z)[None, :] + (rad * ct)[:, None] * nv[None, :] + (rad * st)[:, None] * bv[None, :]
        sheath_rings.append(ring)

    for i in range(n_pts - 1, -1, -1):
        nv, bv = frames[i]
        rad = r_in_curve[i]
        ring = centerline[i][None, :] + (rad * ct)[:, None] * nv[None, :] + (rad * st)[:, None] * bv[None, :]
        sheath_rings.append(ring)

    n_rows = len(sheath_rings)
    stride = n_seg + 1
    sheath_pos = np.vstack(sheath_rings)
    sheath_uv = np.stack([
        np.tile(np.linspace(0.0, 1.0, stride), n_rows),
        np.repeat(np.linspace(0.0, 1.0, n_rows), stride)
    ], axis=-1).astype(np.float32)

    sheath_idx = []
    for r in range(n_rows):
        r_next = (r + 1) % n_rows
        for j in range(n_seg):
            p1 = r * stride + j
            p2 = p1 + 1
            p3 = r_next * stride + j
            p4 = p3 + 1
            sheath_idx.extend([p1, p3, p2, p2, p3, p4])
    sheath_idx = np.asarray(sheath_idx, dtype=np.int64)
    sheath_norm = compute_smooth_normals(sheath_pos, sheath_idx, wrap_u_cols=n_seg, grid_rows=n_rows)
    sheath_mesh = (sheath_pos.astype(np.float32), sheath_norm, sheath_uv, sheath_idx)

    # Single Continuous Sculpted Fluted Axon Core + Central Retinal Vessel (Zero multi-tube blowout!)
    axon_line = np.vstack([centerline, centerline[-1] + tangents[-1] * 0.045])
    axon_frames = frames + [frames[-1]]
    n_ax_seg = 64
    ax_th = np.linspace(0.0, 2.0 * math.pi, n_ax_seg + 1)
    act, ast = np.cos(ax_th), np.sin(ax_th)

    core_rings = []
    for i in range(len(axon_line)):
        nv, bv = axon_frames[i]
        # 14 crisp sculpted longitudinal axon fascicle flutes around circumference!
        flute = 1.0 + 0.085 * np.cos(ax_th * 14.0)
        rad = 0.165 * flute
        ring = axon_line[i][None, :] + (rad * act)[:, None] * nv[None, :] + (rad * ast)[:, None] * bv[None, :]
        core_rings.append(ring)

    # Smooth scalloped cut cap at posterior face
    for f in [0.7, 0.35, 0.02]:
        nv, bv = axon_frames[-1]
        flute = 1.0 + 0.085 * np.cos(ax_th * 14.0) * f
        rad = 0.165 * f * flute
        ring = (axon_line[-1] + tangents[-1] * (0.014 * (1.0 - f)))[None, :] + (rad * act)[:, None] * nv[None, :] + (rad * ast)[:, None] * bv[None, :]
        core_rings.append(ring)

    c_rows = len(core_rings)
    c_stride = n_ax_seg + 1
    core_pos = np.vstack(core_rings)
    core_uv = np.stack([
        np.tile(np.linspace(0.0, 1.0, c_stride), c_rows),
        np.repeat(np.linspace(0.0, 1.0, c_rows), c_stride)
    ], axis=-1).astype(np.float32)

    core_idx = []
    for r in range(c_rows - 1):
        for j in range(n_ax_seg):
            p1 = r * c_stride + j
            p2 = p1 + 1
            p3 = (r + 1) * c_stride + j
            p4 = p3 + 1
            core_idx.extend([p1, p3, p2, p2, p3, p4])
    core_idx = np.asarray(core_idx, dtype=np.int64)
    core_norm = compute_smooth_normals(core_pos, core_idx, wrap_u_cols=n_ax_seg, grid_rows=c_rows)

    # Central retinal artery emerging slightly from core tip
    vessel_pts = [axon_line[i] for i in range(len(axon_line))] + [axon_line[-1] + tangents[-1] * 0.05]
    vessel_mesh = _build_smooth_tube(vessel_pts, np.full(len(vessel_pts), 0.024), sides=8, cap_start=True, cap_end=True)

    return sheath_mesh, merge_meshes([(core_pos.astype(np.float32), core_norm, core_uv, core_idx), vessel_mesh])


# =============================================================================
# 7. VOLUMETRIC EXTRAOCULAR MUSCLES (4 RECTUS + INFERIOR OBLIQUE)
# =============================================================================

def build_volumetric_rectus_muscle(beta_rad, alpha_insert=0.255 * math.pi):
    """
    Lofts a genuine 3D watertight, smoothly contoured extraocular rectus muscle from:
      - Anterior Spiral of Tillaux tendon insertion (hugging the sclera at r=1.204,
        broad aponeurotic tendon fan smoothly tapering flush onto the eyeball)
      - Bold equatorial muscular belly with 18 deep longitudinal fascicle striations
      - Posterior Annulus of Zinn orbital apex origin around the optic nerve (z=-2.36)
    """
    od_dir = sphere_from_ab(OPTIC_DISC_ALPHA, OPTIC_DISC_BETA)
    apex_center = np.array([od_dir[0] * 1.2 - 0.34, od_dir[1] * 1.2 - 0.09, -2.36])

    cb, sb = math.cos(beta_rad), math.sin(beta_rad)
    rad_dir = np.array([cb, sb, 0.0])

    n_stations = 38
    s_vals = np.linspace(0.0, 1.0, n_stations)

    n_prof = 32
    prof_ang = np.linspace(0.0, 2.0 * math.pi, n_prof + 1)

    rings = []
    centers = []

    for idx_s, s in enumerate(s_vals):
        if s < 0.64:
            f = s / 0.64
            alpha = alpha_insert + (0.86 * math.pi - alpha_insert) * f
            r_surf = R_SCLERA_OUT + 0.004 + 0.092 * smoothstep(0.04, 0.52, f)
            center = sphere_from_ab(alpha, beta_rad) * r_surf
            out_n = sphere_from_ab(alpha, beta_rad)
            lat_dir = np.array([-sb, cb, 0.0])
        else:
            f = (s - 0.64) / 0.36
            f_sm = 0.5 - 0.5 * math.cos(f * math.pi)
            p_globe = sphere_from_ab(0.86 * math.pi, beta_rad) * (R_SCLERA_OUT + 0.096)
            p_apex = apex_center + rad_dir * 0.31
            center = p_globe * (1.0 - f_sm) + p_apex * f_sm
            out_n = rad_dir * (0.4 + 0.6 * f_sm) + np.array([0.0, 0.0, -0.5 * (1.0 - f_sm)])
            out_n /= np.linalg.norm(out_n)
            lat_dir = np.array([-sb, cb, 0.0])

        centers.append(center)

        # Bold anatomical width & thickness (Tendon flare -> Full Striated Belly -> Apex Cone)
        half_w = (
            0.275 * (1.0 - smoothstep(0.45, 1.0, s))
            + 0.065 * np.sin(smoothstep(0.08, 0.72, s) * math.pi)
            + 0.130 * smoothstep(0.45, 1.0, s)
        ) * smoothstep(0.0, 0.03, s + 0.015)

        half_t = (
            0.014
            + 0.096 * np.sin(smoothstep(0.04, 0.88, s) * math.pi)
            + 0.055 * smoothstep(0.30, 1.0, s)
        )
        tip_taper = smoothstep(0.0, 0.05, s) * smoothstep(1.0, 0.94, s)
        half_t *= (0.28 + 0.72 * tip_taper)

        u = np.cos(prof_ang)
        v = np.sin(prof_ang)

        globe_hug = 1.0 - smoothstep(0.52, 0.86, s)
        arc_drop = globe_hug * ((u * half_w) ** 2) / (2.0 * R_SCLERA_OUT)

        # Crisp 18-fascicle striated relief across muscle belly so scan lines reveal fiber structure
        striation_amp = 0.014 * smoothstep(0.08, 0.25, s) * (1.0 - smoothstep(0.88, 1.0, s))
        striation = striation_amp * np.cos(u * 18.0 * math.pi) * np.maximum(-0.2, v)

        v_shaped = np.where(v > 0, v * 1.18, v * 0.72)

        ring = (
            center[None, :]
            + (u * half_w)[:, None] * lat_dir[None, :]
            + (v_shaped * half_t + striation - arc_drop)[:, None] * out_n[None, :]
        )
        rings.append(ring)

    stride = n_prof + 1
    positions = np.vstack(rings)
    u_coords = np.tile(np.linspace(0.0, 1.0, stride), n_stations)
    v_coords = np.repeat(np.linspace(0.0, 1.0, n_stations), stride)
    uvs = np.stack([u_coords, v_coords], axis=-1).astype(np.float32)

    indices = []
    for r in range(n_stations - 1):
        for j in range(n_prof):
            p1 = r * stride + j
            p2 = p1 + 1
            p3 = (r + 1) * stride + j
            p4 = p3 + 1
            indices.extend([p1, p2, p3, p2, p4, p3])

    pos_list = list(positions)
    uv_list = list(uvs)

    c_start = len(pos_list)
    pos_list.append(centers[0])
    uv_list.append([0.5, 0.0])
    for j in range(n_prof):
        indices.extend([c_start, j + 1, j])

    c_end = len(pos_list)
    base = (n_stations - 1) * stride
    pos_list.append(centers[-1])
    uv_list.append([0.5, 1.0])
    for j in range(n_prof):
        indices.extend([c_end, base + j, base + j + 1])

    pos_np = np.asarray(pos_list, dtype=np.float32)
    uv_np = np.asarray(uv_list, dtype=np.float32)
    idx_np = np.asarray(indices, dtype=np.int64)
    normals = compute_smooth_normals(pos_np, idx_np)
    return pos_np, normals, uv_np, idx_np


def build_inferior_oblique_muscle():
    """
    Builds the volumetric Inferior Oblique muscle anchored cleanly from the anteromedial
    globe-orbital margin, wrapping snugly outside the Inferior Rectus belly, to its
    posterolateral scleral insertion.
    """
    ctrl_pts = [
        np.array([-0.82, -0.84, 0.26]),   # Flush against anteromedial sclera
        np.array([-0.46, -1.14, 0.18]),
        np.array([0.00, -1.34, 0.06]),    # Sleekly wraps right under Inferior Rectus belly
        np.array([0.62, -1.15, -0.10]),
        np.array([1.05, -0.64, -0.25]),
        np.array([1.14, -0.22, -0.34]),   # Flush posterolateral scleral insertion
    ]
    centerline = _catmull_rom_sample(ctrl_pts, samples_per_seg=6)
    n_stations = len(centerline)

    tangents = np.zeros_like(centerline)
    tangents[0] = centerline[1] - centerline[0]
    tangents[-1] = centerline[-1] - centerline[-2]
    tangents[1:-1] = centerline[2:] - centerline[:-2]
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)

    n_prof = 26
    prof_ang = np.linspace(0.0, 2.0 * math.pi, n_prof + 1)
    u = np.cos(prof_ang)
    v = np.sin(prof_ang)

    rings = []
    for i in range(n_stations):
        s = i / float(n_stations - 1)
        p = centerline[i]
        out_n = p / np.linalg.norm(p)
        lat = np.cross(tangents[i], out_n)
        lat /= np.linalg.norm(lat)
        out_n = np.cross(lat, tangents[i])
        out_n /= np.linalg.norm(out_n)

        half_w = 0.16 + 0.08 * math.sin(s * math.pi)
        half_t = 0.012 + 0.034 * math.sin(s * math.pi)
        striation = 0.007 * math.sin(s * math.pi) * np.cos(u * 12.0 * math.pi) * np.maximum(-0.2, v)

        ring = p[None, :] + (u * half_w)[:, None] * lat[None, :] + (v * half_t + striation)[:, None] * out_n[None, :]
        rings.append(ring)

    stride = n_prof + 1
    positions = np.vstack(rings)
    uvs = np.stack([
        np.tile(np.linspace(0.0, 1.0, stride), n_stations),
        np.repeat(np.linspace(0.0, 1.0, n_stations), stride)
    ], axis=-1).astype(np.float32)

    indices = []
    for r in range(n_stations - 1):
        for j in range(n_prof):
            p1 = r * stride + j
            p2 = p1 + 1
            p3 = (r + 1) * stride + j
            p4 = p3 + 1
            indices.extend([p1, p3, p2, p2, p3, p4])

    pos_list = list(positions)
    uv_list = list(uvs)
    c_start = len(pos_list)
    pos_list.append(centerline[0])
    uv_list.append([0.5, 0.0])
    for j in range(n_prof):
        indices.extend([c_start, j, j + 1])

    c_end = len(pos_list)
    base = (n_stations - 1) * stride
    pos_list.append(centerline[-1])
    uv_list.append([0.5, 1.0])
    for j in range(n_prof):
        indices.extend([c_end, base + j + 1, base + j])

    pos_np = np.asarray(pos_list, dtype=np.float32)
    uv_np = np.asarray(uv_list, dtype=np.float32)
    idx_np = np.asarray(indices, dtype=np.int64)
    normals = compute_smooth_normals(pos_np, idx_np)
    return pos_np, normals, uv_np, idx_np


# =============================================================================
# 8. CONTINUOUS SCULPTED RETROBULBAR ORBITAL ADIPOSE CUSHIONS (ZERO BUBBLES)
# =============================================================================

def _build_intermuscular_adipose_cushion(q_beta, z_front, z_back, apex_center, seed_offset):
    """
    Constructs a single watertight, closed volumetric inter-muscular adipose cushion pad
    filling the retrobulbar cone between two adjacent rectus muscles.
    Multi-frequency organic lobular gyri/cobblestone undulations are sculpted directly
    into the single continuous surface so Fresnel X-Ray shading produces clean anatomical
    fat folds instead of overlapping soap-bubble spheres!
    """
    n_z = 26
    n_prof = 28
    prof_ang = np.linspace(0.0, 2.0 * math.pi, n_prof + 1)

    # Cushion sits neatly inside the 90-deg quadrant centered at q_beta,
    # keeping ~15 deg margin away from the rectus muscles on either side.
    rings = []
    centers = []
    for k in range(n_z):
        t = k / float(n_z - 1)
        # Taper softly at front and back tips
        env = math.sin(t * math.pi) ** 0.45
        z = z_front + (z_back - z_front) * t

        # Keep clear behind posterior globe sphere (r > 1.24)
        r_globe_z = math.sqrt(max(0.0, 1.24 ** 2 - min(0.0, z) ** 2)) if abs(z) < 1.24 else 0.0
        r_inner = max(0.28, r_globe_z + 0.04)
        r_outer = max(r_inner + 0.14, 1.16 * (1.0 - t * 0.58))
        r_mid = 0.5 * (r_inner + r_outer)
        rad_thick = 0.5 * (r_outer - r_inner) * env

        cx = r_mid * math.cos(q_beta) + apex_center[0] * (t * 0.65)
        cy = r_mid * math.sin(q_beta) + apex_center[1] * (t * 0.65)
        center = np.array([cx, cy, z])
        centers.append(center)

        rad_dir = np.array([math.cos(q_beta), math.sin(q_beta), 0.0])
        tan_dir = np.array([-math.sin(q_beta), math.cos(q_beta), 0.0])

        # Width fills inter-muscular quadrant cleanly and tapers toward apex
        ang_w = (r_mid * 0.54) * env

        u = np.cos(prof_ang)   # tangential across quadrant
        v = np.sin(prof_ang)   # radial inner <-> outer

        # Rich organic fat lobule cobblestone relief on outer surface
        phase = t * 16.0 + seed_offset
        lobules = (
            0.052 * np.abs(np.sin(phase + u * 4.5))
            + 0.028 * np.cos(t * 24.0 - u * 6.0 + seed_offset)
            + 0.016 * np.sin(t * 34.0 + u * 9.0)
        ) * env * np.maximum(0.15, 0.5 + 0.5 * v)

        ring = (
            center[None, :]
            + (u * ang_w)[:, None] * tan_dir[None, :]
            + (v * rad_thick + lobules * np.sign(v + 0.1))[:, None] * rad_dir[None, :]
        )
        rings.append(ring)

    stride = n_prof + 1
    positions = np.vstack(rings)
    uvs = np.stack([
        np.tile(np.linspace(0.0, 1.0, stride), n_z),
        np.repeat(np.linspace(0.0, 1.0, n_z), stride)
    ], axis=-1).astype(np.float32)

    indices = []
    for r in range(n_z - 1):
        for j in range(n_prof):
            p1 = r * stride + j
            p2 = p1 + 1
            p3 = (r + 1) * stride + j
            p4 = p3 + 1
            indices.extend([p1, p3, p2, p2, p3, p4])

    pos_list = list(positions)
    uv_list = list(uvs)
    c_start = len(pos_list)
    pos_list.append(centers[0])
    uv_list.append([0.5, 0.0])
    for j in range(n_prof):
        indices.extend([c_start, j, j + 1])

    c_end = len(pos_list)
    base = (n_z - 1) * stride
    pos_list.append(centers[-1])
    uv_list.append([0.5, 1.0])
    for j in range(n_prof):
        indices.extend([c_end, base + j + 1, base + j])

    pos_np = np.asarray(pos_list, dtype=np.float32)
    uv_np = np.asarray(uv_list, dtype=np.float32)
    idx_np = np.asarray(indices, dtype=np.int64)
    normals = compute_smooth_normals(pos_np, idx_np, wrap_u_cols=n_prof, grid_rows=n_z)
    return pos_np, normals, uv_np, idx_np


def build_clustered_orbital_adipose():
    """
    Builds 4 sculpted continuous inter-muscular adipose cushions filling the retrobulbar
    muscular cone (pushed posterior behind the cutaway in the superotemporal quadrant).
    """
    od_dir = sphere_from_ab(OPTIC_DISC_ALPHA, OPTIC_DISC_BETA)
    apex_center = np.array([od_dir[0] * 1.2 - 0.34, od_dir[1] * 1.2 - 0.09, -2.36])

    quadrants = [
        (0.25 * math.pi, -1.32, -2.18, 0.3),   # Superotemporal (deep behind cutaway)
        (0.75 * math.pi, -0.58, -2.20, 1.7),   # Superonasal cushion
        (1.25 * math.pi, -0.58, -2.20, 3.1),   # Inferonasal cushion
        (1.75 * math.pi, -0.62, -2.20, 4.5),   # Inferotemporal cushion
    ]
    meshes = [_build_intermuscular_adipose_cushion(qb, zf, zb, apex_center, sd) for qb, zf, zb, sd in quadrants]
    return merge_meshes(meshes)


# =============================================================================
# FULL GLB EXPORT
# =============================================================================

def generate_full_anatomical_eye_model(output_path):
    print("=================================================================")
    print("Building High-Resolution Sculpted 3D Anatomical Eye (glTF 2.0)")
    print("=================================================================")

    builder = GltfBuilder()

    # Materials slots (automatically bound to multi-layer Fresnel X-Ray materials in index.html)
    mat_sclera = builder.add_material("Mat_Eye_Sclera", pbr={'roughnessFactor': 0.25})
    mat_rim = builder.add_material("Mat_Eye_Cutaway_Rim", pbr={'roughnessFactor': 0.35})
    mat_retina = builder.add_material("Mat_Eye_Retina_Bowl", pbr={'roughnessFactor': 0.28})
    mat_cornea = builder.add_material("Mat_Eye_Cornea_Dome", pbr={'roughnessFactor': 0.03}, alpha_mode="BLEND")
    mat_lens = builder.add_material("Mat_Eye_Crystalline_Lens", pbr={'roughnessFactor': 0.06}, alpha_mode="BLEND")
    mat_iris = builder.add_material("Mat_Eye_Iris_Diaphragm", pbr={'roughnessFactor': 0.35})
    mat_ciliary = builder.add_material("Mat_Eye_Ciliary_Zonules", pbr={'roughnessFactor': 0.40})
    mat_ret_vessels = builder.add_material("Mat_Eye_Retinal_Vessels", pbr={'roughnessFactor': 0.15})
    mat_scl_vessels = builder.add_material("Mat_Eye_Scleral_Vessels", pbr={'roughnessFactor': 0.20})
    mat_nerve = builder.add_material("Mat_Eye_Optic_Nerve", pbr={'roughnessFactor': 0.40})
    mat_axons = builder.add_material("Mat_Eye_Optic_Axons", pbr={'roughnessFactor': 0.32})
    mat_muscles = builder.add_material("Mat_Eye_Rectus_Muscles", pbr={'roughnessFactor': 0.38})
    mat_adipose = builder.add_material("Mat_Eye_Orbital_Adipose", pbr={'roughnessFactor': 0.50})

    # 1. Conformal Watertight Cutaway Globe (Sclera + 3-Layer Cutaway Rim + Retina & Ciliary Body)
    print("1. Sculpting Watertight Conformal Cutaway Globe (Sclera, Rim, Retina & Ciliary Corona)...")
    g_pos, g_norm, g_uv, (idx_sclera, idx_rim, idx_retina) = build_watertight_cutaway_globe()
    # Build separate clean node primitives so each tunic gets tailored X-ray contrast while sharing welded edge geometry!
    p_sclera = builder.add_mesh_primitive(g_pos, g_norm, g_uv, idx_sclera, mat_sclera)
    builder.add_mesh_node("Eye_Sclera_Outer_Shell", [p_sclera])

    p_rim = builder.add_mesh_primitive(g_pos, g_norm, g_uv, idx_rim, mat_rim)
    builder.add_mesh_node("Eye_Cutaway_Wall_Rim", [p_rim])

    p_retina = builder.add_mesh_primitive(g_pos, g_norm, g_uv, idx_retina, mat_retina)
    builder.add_mesh_node("Eye_Retina_Interior_Bowl", [p_retina])

    # 2. Closed Meniscus Cornea Dome
    print("2. Sculpting Closed Meniscus Cornea Dome...")
    p_cornea = builder.add_mesh_primitive(*build_cornea_meniscus_dome(), mat_cornea)
    builder.add_mesh_node("Eye_Cornea_Anterior_Dome", [p_cornea])

    # 3. High-Detail Sculpted Iris Diaphragm
    print("3. Sculpting Volumetric Iris Stroma (Radial Fibers, Crypts, Collarette & Pupil Ruff)...")
    p_iris = builder.add_mesh_primitive(*build_sculpted_iris(), mat_iris)
    builder.add_mesh_node("Eye_Iris_Diaphragm", [p_iris])

    # 4. Asymmetric Biconvex Lens & 72 3D Zonules
    print("4. Sculpting Asymmetric Biconvex Lens & 72 3D Zonular Filaments...")
    p_lens = builder.add_mesh_primitive(*build_biconvex_lens(), mat_lens)
    builder.add_mesh_node("Eye_Crystalline_Lens", [p_lens])

    p_cil = builder.add_mesh_primitive(*build_ciliary_zonules(), mat_ciliary)
    builder.add_mesh_node("Eye_Ciliary_Zonules", [p_cil])

    # 5. Recursive 3D Retinal & Episcleral Vascular Trees
    print("5. Sculpting Bifurcating 3D Retinal & Episcleral Vascular Trees...")
    p_ret_vess = builder.add_mesh_primitive(*build_retinal_vascular_tree(), mat_ret_vessels)
    builder.add_mesh_node("Eye_Retinal_Vascular_Tree", [p_ret_vess])

    p_scl_vess = builder.add_mesh_primitive(*build_episcleral_vessels(), mat_scl_vessels)
    builder.add_mesh_node("Eye_Episcleral_Vessels", [p_scl_vess])

    # 6. Flared Optic Nerve Dural Sheath + 19 Axon Fascicles
    print("6. Sculpting Flared Optic Nerve Sheath & 19 Internal Axon Fascicles...")
    sheath_mesh, axons_mesh = build_optic_nerve_system()
    p_nerve = builder.add_mesh_primitive(*sheath_mesh, mat_nerve)
    builder.add_mesh_node("Eye_Optic_Nerve_Trunk", [p_nerve])

    p_axons = builder.add_mesh_primitive(*axons_mesh, mat_axons)
    builder.add_mesh_node("Eye_Optic_Nerve_Axons", [p_axons])

    # 7. Volumetric Extraocular Muscles (4 Rectus + Inferior Oblique)
    print("7. Sculpting Volumetric Striated Extraocular Muscles & Tendon Fans...")
    p_sr = builder.add_mesh_primitive(*build_volumetric_rectus_muscle(math.pi * 0.5), mat_muscles)
    builder.add_mesh_node("Eye_Superior_Rectus_Muscle", [p_sr])

    p_ir = builder.add_mesh_primitive(*build_volumetric_rectus_muscle(math.pi * 1.5), mat_muscles)
    builder.add_mesh_node("Eye_Inferior_Rectus_Muscle", [p_ir])

    p_lr = builder.add_mesh_primitive(*build_volumetric_rectus_muscle(0.0), mat_muscles)
    builder.add_mesh_node("Eye_Lateral_Rectus_Muscle", [p_lr])

    p_mr = builder.add_mesh_primitive(*build_volumetric_rectus_muscle(math.pi), mat_muscles)
    builder.add_mesh_node("Eye_Medial_Rectus_Muscle", [p_mr])

    p_io = builder.add_mesh_primitive(*build_inferior_oblique_muscle(), mat_muscles)
    builder.add_mesh_node("Eye_Inferior_Oblique_Muscle", [p_io])

    # 8. Clustered Retrobulbar Orbital Adipose Cushions
    print("8. Sculpting Clustered Retrobulbar Orbital Adipose Cushions...")
    p_fat = builder.add_mesh_primitive(*build_clustered_orbital_adipose(), mat_adipose)
    builder.add_mesh_node("Eye_Orbital_Adipose_Pads", [p_fat])

    total_verts = sum(acc['count'] for acc in builder.accessors if acc['type'] == 'VEC3') // 2
    print(f"Total vertices generated: {total_verts:,}")

    builder.build_glb(output_path)
    shutil.copyfile(output_path, 'stl/human_eye.glb')
    print("✓ Model copied to stl/human_eye.glb")


if __name__ == '__main__':
    generate_full_anatomical_eye_model('static/models/human_eye.glb')
