//! Environment materials whose look comes from several UV sets and per-vertex data at once
//! (ArchitecturalFillDeferred's vertex tint stack with trim sheets, auxiliary height blends and
//! macro maps). glTF has one texture per slot, so these are baked over UV1, which is unique on
//! these meshes (the lightmap-style set), like [`crate::pbr::bake_layers`].

use anyhow::Result;
use std::collections::HashMap;
use std::rc::Rc;

use crate::material::Material;
use crate::pbr::{linear_to_srgb, metal_from_specular, srgb_u8_to_linear, Image};
use crate::texture::TexturePackages;

/// One corner of a triangle to bake: both UV sets, the vertex colour the shaders decode
/// ([`crate::model::Vertex::color`]) and the world-up (Y) components of its tangent, bitangent and
/// normal, for blends biased towards upward faces.
#[derive(Debug, Clone, Copy, Default)]
pub struct EnvVertex {
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub color: [u8; 4],
    pub up: [f32; 3],
}

/// ArchitecturalFillDeferred with DETAILING=VERTEX_TINT_STACK, read from its compiled shaders
/// (pixel permutation 799C01 = VERTEX_TINT_STACK | DETAIL_MAP | TRIM_SHEET | AUX_HEIGHT_BLEND |
/// MACRO_DETAILS_MAP | VERTEX_AO | SPECULARMAP_IS_METALMAP | TINT_MASK_AFFECTS_SPECULAR; vertex
/// permutation 8000).
#[derive(Debug, Clone, PartialEq)]
pub struct Arch {
    /// TX:UvOnePackMap (UV1 x UvScale.xy), TX:PackMap1 (trim, UV0 x UvScale.zw),
    /// TX:UvOnePackMap2 (aux, UV1 x AuxUvScale), TX:MacroPackMap (UV0).
    pub tile: Option<String>,
    pub trim_pack: Option<String>,
    pub aux: Option<String>,
    pub macro_map: Option<String>,
    /// TX:NormalMap (UV0), TX:NormalMap1 (trim), TX:NormalMap2 (aux), TX:DetailNormalMap.
    pub normal: Option<String>,
    pub trim_normal: Option<String>,
    pub aux_normal: Option<String>,
    pub detail_normal: Option<String>,
    /// TX:EmissiveMap1 (trim, UV0 x UvScale.zw).
    pub trim_emissive: Option<String>,
    pub trim: bool,
    pub aux_blend: bool,
    pub macro_details: bool,
    pub vertex_ao: bool,
    pub metal_map: bool,
    pub uv_scale: [f32; 4],
    pub aux_uv: [f32; 2],
    /// AuxBlendingConstant, AuxBlendingBase, AuxBlendStrength, AuxNormalStrength, AuxDetailNormalBlend.
    pub aux_params: [f32; 5],
    pub aux_tint: [f32; 4],
    pub trim_normal_blend: f32,
    /// DetailMapParams (xy over UV1, zw over UV0 on trims) and DetailChannelStrength (tile, trim).
    pub detail_params: [f32; 4],
    pub detail_strength: [f32; 2],
    /// VS:BaseTintColor then VS:TintColor0-3, as stored (0.5 leaves the albedo as it is).
    pub tints: [[f32; 3]; 5],
    /// VS:RoughnessMultiplier, VS:SpecularMultiplier, VS:DetailLayerMultiplier.
    pub multipliers: [[f32; 4]; 3],
    /// PS:EmissiveTintColor.
    pub emissive: [f32; 3],
    /// DETAILING=DIFFUSE_MAP (pixel permutation 197C01): TX:DiffuseMap at UV0 times the layers'
    /// grey and the vertex AO is the albedo, with no tint (nor AuxTintColor) and no doubling.
    pub diffuse: Option<String>,
}

impl Arch {
    pub fn from_material(m: &Material) -> Option<Arch> {
        let family = m.props.iter().any(|(k, (v, _))| k.starts_with("Shader") && v.ends_with("/ArchitecturalFillDeferred.hlsl"));
        // Other DETAILING modes tint by a mask texture, not the vertex stack: the layers are
        // baked untinted (0.5 everywhere) and the mask is left out
        let stack = m.get("DETAILING") == Some("VERTEX_TINT_STACK");
        if !family || (!stack && m.texture("UvOnePackMap").is_none()) {
            return None;
        }
        let c = |k: &str, d: [f32; 4]| m.color(&format!("PS:{k}")).or_else(|| m.color(&format!("VS:{k}"))).unwrap_or(d);
        let vs = |k: &str, d: [f32; 4]| m.color(&format!("VS:{k}")).or_else(|| m.color(&format!("PS:{k}"))).unwrap_or(d);
        let f = |k: &str, d: f32| m.float(&format!("PS:{k}")).unwrap_or(d);
        let rgb = |v: [f32; 4]| [v[0], v[1], v[2]];
        let d = crate::material::DEFAULT_TINTS;
        Some(Arch {
            tile: m.texture("UvOnePackMap"),
            trim_pack: m.texture("PackMap1"),
            aux: m.texture("UvOnePackMap2"),
            macro_map: m.texture("MacroPackMap"),
            normal: m.texture("NormalMap"),
            trim_normal: m.texture("NormalMap1"),
            aux_normal: m.texture("NormalMap2"),
            detail_normal: m.texture("DetailNormalMap").filter(|_| m.get("DETAILMAPPING") == Some("DETAIL_MAP")),
            trim_emissive: m.texture("EmissiveMap1"),
            trim: m.get("HEIGHT_BLENDING") == Some("TRIM_SHEET"),
            aux_blend: m.get("AUXILIARY_BLEND") == Some("AUX_HEIGHT_BLEND"),
            macro_details: m.get("TREATMENT") == Some("MACRO_DETAILS_MAP"),
            vertex_ao: m.flag("VERTEX_AO"),
            metal_map: m.flag("SPECULARMAP_IS_METALMAP"),
            uv_scale: c("UvScale", [1.0; 4]),
            aux_uv: { let v = c("AuxUvScale", [1.0; 4]); [v[0], v[1]] },
            aux_params: [
                f("AuxBlendingConstant", 0.5),
                f("AuxBlendingBase", 0.0),
                f("AuxBlendStrength", 1.0),
                f("AuxNormalStrength", 1.0),
                f("AuxDetailNormalBlend", 1.0),
            ],
            aux_tint: c("AuxTintColor", [0.5, 0.5, 0.5, 0.0]),
            trim_normal_blend: f("TrimSheetNormalBlend", 1.0),
            detail_params: c("DetailMapParams", [1.0; 4]),
            detail_strength: { let v = c("DetailChannelStrength", [1.0; 4]); [v[0], v[1]] },
            tints: if !stack { [[0.5; 3]; 5] } else { [
                rgb(vs("BaseTintColor", [0.5; 4])),
                rgb(vs("TintColor0", d[0])),
                rgb(vs("TintColor1", d[1])),
                rgb(vs("TintColor2", d[2])),
                rgb(vs("TintColor3", d[3])),
            ] },
            multipliers: [vs("RoughnessMultiplier", [1.0; 4]), vs("SpecularMultiplier", [1.0; 4]), vs("DetailLayerMultiplier", [1.0; 4])],
            emissive: rgb(c("EmissiveTintColor", [0.0; 4])),
            diffuse: m.texture("DiffuseMap").filter(|_| m.get("DETAILING") == Some("DIFFUSE_MAP")),
        })
    }
}

/// What the vertex shader (permutation 8000) hands the pixel shader for one vertex: the tint and
/// roughness/specular/detail multipliers of its stack layer and whether it is on the trim sheet.
/// The layer is bits 8-14 of |position.w| (`Vertex::color[2]`): above 0.45 a trim vertex, offset by
/// 0.5; clamped to 0..0.4 and lerped between neighbouring layers every 0.1.
pub fn arch_vertex(a: &Arch, layer: u8) -> ([f32; 3], [f32; 3], bool) {
    let l = f32::from(layer) / 255.0;
    let trim = a.trim && l > 0.45;
    let t = (if trim { l - 0.5 } else { l }).clamp(0.0, 0.4) * 10.0;
    let seg = (t.floor() as usize).min(3);
    let f = t - seg as f32;
    let lerp = |x: f32, y: f32| x + (y - x) * f;
    let tint = std::array::from_fn(|k| lerp(a.tints[seg][k], a.tints[seg + 1][k]));
    let mult = a.multipliers.map(|m| if seg == 0 { lerp(1.0, m[0]) } else { lerp(m[seg - 1], m[seg]) });
    (tint, mult, trim)
}

/// The auxiliary layer's weight: `saturate(s (v + base) - ((1 - h) - s v) / max(c, 0.01))`
/// with `v` the vertex's aux byte (byte 11) and `h` the aux map's alpha.
pub fn aux_weight(v: f32, h: f32, constant: f32, base: f32, strength: f32) -> f32 {
    (strength * (v + base) - ((1.0 - h) - strength * v) / constant.max(0.01)).clamp(0.0, 1.0)
}

pub struct EnvBake {
    pub base_color: Image,
    pub metallic_roughness: Image,
    pub normal: Image,
    pub emissive: Option<Image>,
}

/// Bilinear sample at a wrapping UV, 0..1 per channel.
pub(crate) fn sample(img: &Image, u: f32, v: f32) -> [f32; 4] {
    let (w, h) = (img.width as i64, img.height as i64);
    let (x, y) = (u * w as f32 - 0.5, v * h as f32 - 0.5);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let px = |dx: i64, dy: i64| {
        let i = (((y0 as i64 + dy).rem_euclid(h)) * w + (x0 as i64 + dx).rem_euclid(w)) as usize * 4;
        &img.rgba[i..i + 4]
    };
    let (a, b, c, d) = (px(0, 0), px(1, 0), px(0, 1), px(1, 1));
    std::array::from_fn(|k| {
        let top = f32::from(a[k]) + (f32::from(b[k]) - f32::from(a[k])) * fx;
        let bot = f32::from(c[k]) + (f32::from(d[k]) - f32::from(c[k])) * fx;
        (top + (bot - top) * fy) / 255.0
    })
}

fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Bakes an [`Arch`] material over UV1 from the triangles that use it. None when they cover no
/// UV1 area. Leaves out the lightmap, the per-object random UV offsets and the distance fades
/// (the textures are what a close camera sees).
pub fn bake_arch(a: &Arch, packages: &mut TexturePackages, triangles: &[[EnvVertex; 3]]) -> Result<Option<EnvBake>> {
    let mut cache: HashMap<String, Rc<Image>> = HashMap::new();
    let load = |p: &Option<String>| -> Result<Option<Rc<Image>>> {
        let Some(p) = p else { return Ok(None) };
        if let Some(i) = cache.get(p) {
            return Ok(Some(Rc::clone(i)));
        }
        let img = Rc::new(Image::from_texture(&packages.load(p)?)?);
        cache.insert(p.clone(), Rc::clone(&img));
        Ok(Some(img))
    };
    let [tile, trim_pack, aux, macro_map, n0, n1, n2, nd, e1, dm] = [
        &a.tile, &a.trim_pack, &a.aux, &a.macro_map, &a.normal, &a.trim_normal, &a.aux_normal, &a.detail_normal, &a.trim_emissive, &a.diffuse,
    ]
    .map(load);
    let (tile, trim_pack, aux, macro_map, n0, n1, n2, nd, e1, dm) = (tile?, trim_pack?, aux?, macro_map?, n0?, n1?, n2?, nd?, e1?, dm?);
    let area = |p: [[f32; 2]; 3]| ((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1])).abs() / 2.0;
    let a1: f32 = triangles.iter().map(|t| area(t.map(|v| v.uv1))).sum();
    let a0: f32 = triangles.iter().map(|t| area(t.map(|v| v.uv0))).sum();
    if a1 < 1e-6 {
        return Ok(None);
    }
    // Texel density: the finest of the UV1 tiling maps and the UV0 maps carried over to UV1
    let px = |i: &Option<Rc<Image>>| i.as_ref().map_or(0.0, |i| i.width.max(i.height) as f32);
    let s = a.uv_scale;
    let size = [
        px(&tile) * s[0].abs().max(s[1].abs()),
        (px(&n0).max(px(&macro_map)) + px(&trim_pack) * s[2].abs().max(s[3].abs())) * (a0 / a1).sqrt(),
        px(&nd) * a.detail_params[0].abs().max(a.detail_params[1].abs()),
    ]
    .into_iter()
    .fold(256.0f32, f32::max)
    .min(4096.0) as u32;
    let size = size.next_power_of_two().min(crate::pbr::uv1_cap());
    let [ac, ab, ast, ans, adn] = a.aux_params;
    // Vertex attributes, interpolated like the rasteriser does: uv0, uv1, tint, rough/spec/detail
    // multipliers, trim, aux weight, vertex AO
    let attrs = |v: &EnvVertex| {
        let (tint, m, trim) = arch_vertex(a, v.color[2]);
        [v.uv0[0], v.uv0[1], v.uv1[0], v.uv1[1], tint[0], tint[1], tint[2], m[0], m[1], m[2], f32::from(u8::from(trim)),
         f32::from(v.color[0]) / 255.0, f32::from(v.color[1]) / 255.0]
    };
    let texels = raster(triangles, size, attrs, |v: &[f32; 13]| {
                let (u0, v0, u1, v1) = (v[0], v[1], v[2], v[3]);
                let trim = v[10] >= 0.5;
                let lerp = |x: f32, y: f32, w: f32| x + (y - x) * w;
                let h = aux.as_ref().map(|i| sample(i, u1 * a.aux_uv[0], v1 * a.aux_uv[1]));
                let w = match h {
                    Some(h) if a.aux_blend => aux_weight(v[11], h[3], ac, ab, ast),
                    _ => 0.0,
                };
                let h = h.unwrap_or([0.0; 4]);
                let pack = if trim {
                    trim_pack.as_ref().map(|i| sample(i, u0 * s[2], v0 * s[3]))
                } else {
                    tile.as_ref().map(|i| sample(i, u1 * s[0], v1 * s[1]))
                }
                .unwrap_or([0.04, 0.5, 0.5, 0.0]);
                let mac = macro_map.as_ref().filter(|_| a.macro_details).map_or([0.0, 1.0, 0.0, 0.0], |i| sample(i, u0, v0));
                let lin = |g: f32| srgb_u8_to_linear(to_u8(g));
                let grey = lerp(lin(pack[1]), lin(h[1]), w);
                let shade = if trim { 1.0 } else { mac[1].min(1.0) } * if a.vertex_ao { v[12] } else { 1.0 };
                let base: [f32; 3] = match &dm {
                    Some(i) => {
                        let d = sample(i, u0, v0);
                        std::array::from_fn(|k| srgb_u8_to_linear(to_u8(d[k])) * grey * shade)
                    }
                    None => std::array::from_fn(|k| lerp(v[4 + k], a.aux_tint[k], w * a.aux_tint[3]) * 2.0 * grey * shade),
                };
                let metal = lerp((pack[0] * v[8]).clamp(0.0, 1.0), h[0], w);
                let metal = if a.metal_map { metal } else { metal_from_specular(metal) };
                let rough_src = if trim || !a.macro_details { pack[2] } else { mac[3].max(pack[2]) };
                let rough = lerp((rough_src * v[7]).clamp(0.0, 1.0), h[2], w).max(0.09);
                let flat = [0.0, 0.0];
                let mut nn = nrm(&n0, u0, v0).unwrap_or(flat);
                if trim {
                    let t = nrm(&n1, u0 * s[2], v0 * s[3]).unwrap_or(flat);
                    nn = std::array::from_fn(|k| lerp(nn[k], t[k], a.trim_normal_blend));
                }
                let an = nrm(&n2, u1 * a.aux_uv[0], v1 * a.aux_uv[1]).unwrap_or(flat);
                nn = std::array::from_fn(|k| lerp(nn[k], an[k] * ans, w));
                let (du, dv) = if trim { (u0 * a.detail_params[2], v0 * a.detail_params[3]) } else { (u1 * a.detail_params[0], v1 * a.detail_params[1]) };
                if let Some(dn) = nrm(&nd, du, dv) {
                    let k = lerp(a.detail_strength[0], a.detail_strength[1], f32::from(u8::from(trim))) * lerp(1.0, adn, w) * v[9];
                    nn = std::array::from_fn(|j| nn[j] + dn[j] * k);
                }
                let e = if trim {
                    e1.as_ref().map_or(0.0, |i| sample(i, u0 * s[2], v0 * s[3])[0].powi(2))
                } else if a.macro_details {
                    mac[2]
                } else {
                    0.0
                };
                [base[0], base[1], base[2], metal, rough, nn[0], nn[1], e]
    });
    Ok(Some(finish(&texels, size, a.emissive)))
}

/// A normal map's xy at a wrapping UV, green flipped to glTF's convention.
fn nrm(i: &Option<Rc<Image>>, u: f32, v: f32) -> Option<[f32; 2]> {
    i.as_ref().map(|i| {
        let s = sample(i, u, v);
        [s[0] * 2.0 - 1.0, -(s[1] * 2.0 - 1.0)]
    })
}

/// Rasterises the triangles over UV1 into a size x size grid; `shade` turns the barycentric mix of
/// the vertices' `attrs` into one texel (linear base colour, metal, roughness, normal xy, emission).
/// Islands are then grown a few texels so filtering at their edges does not pick up the background.
fn raster<const N: usize>(
    triangles: &[[EnvVertex; 3]],
    size: u32,
    attrs: impl Fn(&EnvVertex) -> [f32; N],
    mut shade: impl FnMut(&[f32; N]) -> [f32; 8],
) -> Vec<[f32; 8]> {
    let n = size as usize * size as usize;
    let mut texels = vec![[0.0f32; 8]; n];
    let mut covered = vec![false; n];
    for t in triangles {
        let at = t.each_ref().map(&attrs);
        let p = t.map(|v| [v.uv1[0] * size as f32, v.uv1[1] * size as f32]);
        let d = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
        if d.abs() < 1e-12 {
            continue;
        }
        let lo = |k: usize| p.iter().map(|q| q[k]).fold(f32::MAX, f32::min).floor().max(0.0) as u32;
        let hi = |k: usize| (p.iter().map(|q| q[k]).fold(f32::MIN, f32::max).ceil().max(0.0) as u32).min(size);
        for y in lo(1)..hi(1) {
            for x in lo(0)..hi(0) {
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                let b1 = ((fx - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (fy - p[0][1])) / d;
                let b2 = ((p[1][0] - p[0][0]) * (fy - p[0][1]) - (fx - p[0][0]) * (p[1][1] - p[0][1])) / d;
                let b0 = 1.0 - b1 - b2;
                if b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4 {
                    continue;
                }
                let v: [f32; N] = std::array::from_fn(|k| b0 * at[0][k] + b1 * at[1][k] + b2 * at[2][k]);
                let i = y as usize * size as usize + x as usize;
                (texels[i], covered[i]) = (shade(&v), true);
            }
        }
    }
    for _ in 0..4 {
        let was = covered.clone();
        let s = size as usize;
        for i in (0..n).filter(|&i| !was[i]) {
            let (x, y) = (i % s, i / s);
            let near = [(x > 0).then(|| i - 1), (x + 1 < s).then(|| i + 1), (y > 0).then(|| i - s), (y + 1 < s).then(|| i + s)];
            if let Some(j) = near.into_iter().flatten().find(|&j| was[j]) {
                (texels[i], covered[i]) = (texels[j], true);
            }
        }
    }
    texels
}

/// Encodes raster texels as glTF images; the emissive image only when something emits.
fn finish(texels: &[[f32; 8]], size: u32, emissive: [f32; 3]) -> EnvBake {
    let emits = emissive.iter().any(|&c| c > 0.0) && texels.iter().any(|t| t[7] > 0.0);
    let mut out = (Image::new(size, size), Image::new(size, size), Image::new(size, size), Image::new(size, size));
    for (i, t) in texels.iter().enumerate() {
        let o = i * 4..i * 4 + 4;
        out.0.rgba[o.clone()].copy_from_slice(&[to_u8(linear_to_srgb(t[0])), to_u8(linear_to_srgb(t[1])), to_u8(linear_to_srgb(t[2])), 255]);
        out.1.rgba[o.clone()].copy_from_slice(&[255, to_u8(t[4]), to_u8(t[3]), 255]);
        let len = (t[5] * t[5] + t[6] * t[6]).sqrt().max(1.0);
        let (nx, ny) = (t[5] / len, t[6] / len);
        let z = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
        out.2.rgba[o.clone()].copy_from_slice(&[to_u8(nx * 0.5 + 0.5), to_u8(ny * 0.5 + 0.5), to_u8(z * 0.5 + 0.5), 255]);
        let e = emissive.map(|c| to_u8(linear_to_srgb(c * t[7])));
        out.3.rgba[o].copy_from_slice(&[e[0], e[1], e[2], 255]);
    }
    EnvBake { base_color: out.0, metallic_roughness: out.1, normal: out.2, emissive: emits.then_some(out.3) }
}

/// How a [`Blend`] tints its two layers.
#[derive(Debug, Clone, PartialEq)]
pub enum BlendTint {
    /// TINT_MASK_PACK_MAP_BLEND: each pack map's alpha quadrants mask four colours over a 0.5 base,
    /// PS:TintColor0-3 for PackMap and PS:TintColorBlend0-3 for PackMap1.
    Quadrants([[[f32; 3]; 4]; 2]),
    /// TINT_COLOR_BLEND: PS:TintColor over PackMap, PS:TintColorBlend over PackMap1.
    Colour([[f32; 3]; 2]),
}

/// PBRFillDeferred with PACKMAP=PACK_MAP_BLEND: two pack-map layers (PackMap, PackMap1 with
/// NormalMap, NormalMap1) mixed per vertex, read from pixel permutations 1024AC0001
/// (TINT_MASK_PACK_MAP_BLEND + HEIGHT_MAP_BLENDING), 1020AC0001 (no height blend), 10244C0001
/// (TINT_COLOR_BLEND), 1024AC0009 (UP_BLEND_BIAS), 12204C0111 (DIFFUSE_MAP: the DiffuseMap colour
/// replaces PackMap's grey) and 10394C0815 (RED_HEIGHT_OPACITY: the height blend scaled by
/// PS:HeightBlendStrength).
#[derive(Debug, Clone, PartialEq)]
pub struct Blend {
    pub pack: [Option<String>; 2],
    pub normal: [Option<String>; 2],
    /// TX:DiffuseMap when DIFFUSE_MAP=1: the first layer's albedo instead of PackMap's grey.
    pub diffuse: Option<String>,
    /// TX:HeightMap when HEIGHT_BLENDING is HEIGHT_MAP_BLENDING or RED_HEIGHT_OPACITY, with how
    /// much of the height blend is used (PS:HeightBlendStrength for the latter, else 1).
    pub height: Option<String>,
    pub height_strength: f32,
    /// PS:BlendingConstant, PS:BlendingBase.
    pub blending: [f32; 2],
    pub tint: BlendTint,
    /// PS:UpBlend (bias, power, strength, normal strength) when UP_BLEND_BIAS=1.
    pub up: Option<[f32; 4]>,
    /// VS:UvOffset and PS:UvScale when UV_TILE=1 (permutation suffix bit 0x04: the vertex shader
    /// adds the offset to UV0, the pixel shader scales it by .xy for the first layer and .zw for
    /// the blend layer).
    pub uv_offset: [f32; 2],
    pub uv_scale: [f32; 4],
    pub metal_map: bool,
    /// SkinFillB DETAILING=PACKED_TEXTURE_BLEND (permutations 8281041, 8280241): both maps' green is
    /// albedo, only the first layer is tinted (lerp(tint x g0, g1, w)), metal 0, roughness 0.5.
    pub skin: bool,
    /// PACKMAP=PACK_MAP with a *_BLEND tint (PBRFill permutations 8004C0001, A205C0111,
    /// 920AC0101): one pack map, only the tint is lerped by the vertex value (`lerp(TintColor,
    /// TintColorBlend, v1.z)`); both "layers" are the first one.
    pub single: bool,
}

impl Blend {
    pub fn from_material(m: &Material) -> Option<Blend> {
        if m.get("Shader2").is_some_and(|s| s.ends_with("/SkinFillBDeferred.hlsl")) && m.get("DETAILING") == Some("PACKED_TEXTURE_BLEND") {
            let uv = |k: &str| m.color(&format!("PS:{k}")).unwrap_or([1.0; 4]);
            let (a, b) = (uv("UvScale"), uv("UvScale1"));
            let tint = std::array::from_fn(|i| m.color(&format!("PS:TintColor{i}")).map_or([0.5; 3], |c| [c[0], c[1], c[2]]));
            return Some(Blend {
                pack: [m.texture("DiffuseMap"), m.texture("DiffuseMap1")],
                normal: [m.texture("NormalMap"), m.texture("NormalMap1")],
                diffuse: None,
                height: m.texture("HeightMap"),
                height_strength: 1.0,
                blending: [m.float("PS:BlendingConstant").unwrap_or(0.5), 0.0],
                tint: BlendTint::Quadrants([tint, [[0.5; 3]; 4]]),
                up: None,
                uv_offset: [0.0; 2],
                uv_scale: [a[0], a[1], b[0], b[1]],
                metal_map: true,
                skin: true,
                single: false,
            });
        }
        let family = m.props.iter().any(|(k, (v, _))| {
            k.starts_with("Shader") && (v.ends_with("/PBRFillDeferred.hlsl") || v.ends_with("/OccludedPBRFillDeferred.hlsl"))
        });
        let single = m.get("PACKMAP") == Some("PACK_MAP");
        if !family || !(single || m.get("PACKMAP") == Some("PACK_MAP_BLEND")) {
            return None;
        }
        let second = |k: &str| if single { k.trim_end_matches('1').to_string() } else { k.to_string() };
        let rgb = |k: &str| m.color(&format!("PS:{k}")).map_or([0.5; 3], |c| [c[0], c[1], c[2]]);
        let tint = match m.get("DETAILING")? {
            "TINT_MASK_PACK_MAP_BLEND" => BlendTint::Quadrants([
                std::array::from_fn(|i| rgb(&format!("TintColor{i}"))),
                std::array::from_fn(|i| rgb(&format!("TintColorBlend{i}"))),
            ]),
            "TINT_COLOR_BLEND" => BlendTint::Colour([rgb("TintColor"), rgb("TintColorBlend")]),
            _ => return None,
        };
        let offset = m.color("VS:UvOffset").filter(|_| m.flag("UV_TILE")).unwrap_or([0.0; 4]);
        Some(Blend {
            pack: [m.texture("PackMap"), m.texture(&second("PackMap1"))],
            normal: [m.texture("NormalMap"), m.texture(&second("NormalMap1"))],
            diffuse: m.texture("DiffuseMap").filter(|_| m.flag("DIFFUSE_MAP")),
            height: m.texture("HeightMap").filter(|_| !single && matches!(m.get("HEIGHT_BLENDING"), Some("HEIGHT_MAP_BLENDING" | "RED_HEIGHT_OPACITY"))),
            height_strength: match m.get("HEIGHT_BLENDING") {
                Some("RED_HEIGHT_OPACITY") => m.float("PS:HeightBlendStrength").unwrap_or(1.0).clamp(0.0, 1.0),
                _ => 1.0,
            },
            blending: [m.float("PS:BlendingConstant").unwrap_or(0.5), m.float("PS:BlendingBase").unwrap_or(0.0)],
            tint,
            up: m.color("PS:UpBlend").filter(|_| !single && m.flag("UP_BLEND_BIAS")),
            uv_offset: [offset[0], offset[1]],
            uv_scale: m.color("PS:UvScale").filter(|_| m.flag("UV_TILE")).map(|s| if single { [s[0], s[1], s[0], s[1]] } else { s }).unwrap_or([1.0; 4]),
            metal_map: m.flag("SPECULARMAP_IS_METALMAP"),
            skin: false,
            single,
        })
    }
}

/// One SkinFillB PACKED_TEXTURE_BLEND texel: lerp(tint x g0, g1, w) from the maps' green (with the
/// shader's black-level fix), normals lerped by w, metal 0, roughness 0.5 (o3 = 0, 0.5, 0, 1).
fn skin_texel(t: [f32; 3], s0: [f32; 4], s1: [f32; 4], w: f32, na: [f32; 2], nb: [f32; 2]) -> [f32; 8] {
    let g = |s: [f32; 4]| (srgb_u8_to_linear(to_u8(s[1])) - 0.012983) * 1.013154;
    let lerp = |x: f32, y: f32| x + (y - x) * w;
    let a = t.map(|c| lerp(c * g(s0), g(s1)));
    [a[0], a[1], a[2], 0.0, 0.5, lerp(na[0], nb[0]), lerp(na[1], nb[1]), 0.0]
}

/// The blend layer's weight: with a height map `saturate(v + base - (h - v) / max(c, 0.01))`,
/// without one the vertex value `v` itself.
pub fn blend_weight(v: f32, h: Option<f32>, constant: f32, base: f32) -> f32 {
    match h {
        Some(h) => (v + base - (h - v) / constant.max(0.01)).clamp(0.0, 1.0),
        None => v,
    }
}

/// UP_BLEND_BIAS: raises the vertex value on faces whose (normal-mapped) normal points up:
/// `saturate(pow(saturate(up + bias), power) * strength + v)`.
pub fn up_bias(v: f32, up: f32, p: [f32; 4]) -> f32 {
    ((up + p[0]).clamp(0.0, 1.0).powf(p[1].max(1e-5)) * p[2] + v).clamp(0.0, 1.0)
}

/// The doubled, length-clamped tint the shaders multiply the grey albedo by.
fn doubled(t: [f32; 3]) -> [f32; 3] {
    let v = t.map(|c| 2.0 * c + 1e-4);
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|c| c / len * len.max(0.02))
}

/// Bakes a [`Blend`] material over UV1 (its UV0 tiles, UV1 is unique). The vertex value is
/// bits 8-14 of |position.w| (`EnvVertex::color[2]`), as in the vertex shader's o1.z.
pub fn bake_blend(b: &Blend, packages: &mut TexturePackages, triangles: &[[EnvVertex; 3]]) -> Result<Option<EnvBake>> {
    let mut load = |p: &Option<String>| -> Result<Option<Rc<Image>>> {
        p.as_ref().map(|p| Ok(Rc::new(Image::from_texture(&packages.load(p)?)?))).transpose()
    };
    let (p0, p1, n0, n1, hm, dm) =
        (load(&b.pack[0])?, load(&b.pack[1])?, load(&b.normal[0])?, load(&b.normal[1])?, load(&b.height)?, load(&b.diffuse)?);
    let area = |p: [[f32; 2]; 3]| ((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1])).abs() / 2.0;
    let a1: f32 = triangles.iter().map(|t| area(t.map(|v| v.uv1))).sum();
    let a0: f32 = triangles.iter().map(|t| area(t.map(|v| v.uv0))).sum();
    if a1 < 1e-6 {
        return Ok(None);
    }
    let px = |i: &Option<Rc<Image>>| i.as_ref().map_or(0.0, |i| i.width.max(i.height) as f32);
    let sc = b.uv_scale.iter().fold(1.0f32, |m, s| m.max(s.abs()));
    let size = ([&p0, &p1, &n0, &n1, &dm].into_iter().map(px).fold(0.0, f32::max) * sc * (a0 / a1).sqrt()).clamp(256.0, 4096.0) as u32;
    let size = size.next_power_of_two().min(crate::pbr::uv1_cap());
    let [c, base] = b.blending;
    let attrs = |v: &EnvVertex| {
        [v.uv0[0] + b.uv_offset[0], v.uv0[1] + b.uv_offset[1], f32::from(v.color[2]) / 255.0, v.up[0], v.up[1], v.up[2]]
    };
    let lerp = |x: f32, y: f32, w: f32| x + (y - x) * w;
    let texels = raster(triangles, size, attrs, |v: &[f32; 6]| {
        let (u, w0) = ([v[0] * b.uv_scale[0], v[1] * b.uv_scale[1]], v[2]);
        let ub = [v[0] * b.uv_scale[2], v[1] * b.uv_scale[3]];
        let flat = [0.0, 0.0];
        let na = nrm(&n0, u[0], u[1]).unwrap_or(flat);
        let mut val = w0;
        if let Some(p) = b.up {
            let s = p[3].clamp(0.0, 1.0);
            let (x, y) = (na[0] * s, na[1] * s);
            let z = (1.0 - x * x - y * y).max(0.0).sqrt();
            let len = (v[3] * v[3] + v[4] * v[4] + v[5] * v[5]).sqrt().max(1e-6);
            val = up_bias(val, (v[3] * x + v[4] * y + v[5] * z) / len, p);
        }
        let w = lerp(val, blend_weight(val, hm.as_ref().map(|i| sample(i, u[0], u[1])[1]), c, base), b.height_strength);
        let s0 = p0.as_ref().map_or([0.04, 0.5, 0.5, 0.0], |i| sample(i, u[0], u[1]));
        let s1 = p1.as_ref().map_or(s0, |i| sample(i, ub[0], ub[1]));
        // Tint quadrants: the alpha of each quarter of the pack map at frac(uv) / 2 + offset
        let quads = |i: &Option<Rc<Image>>, u: [f32; 2]| -> [f32; 4] {
            let (fu, fv) = (u[0].rem_euclid(1.0) * 0.5, u[1].rem_euclid(1.0) * 0.5);
            i.as_ref().map_or([0.0; 4], |i| std::array::from_fn(|q| sample(i, fu + 0.5 * (q % 2) as f32, fv + 0.5 * (q / 2) as f32)[3]))
        };
        let tint = match &b.tint {
            BlendTint::Colour([t0, t1]) => {
                let (a, bb) = (doubled(*t0), doubled(*t1));
                std::array::from_fn(|k| lerp(a[k], bb[k], w))
            }
            BlendTint::Quadrants(colors) => {
                let layer = |i: &Option<Rc<Image>>, cs: &[[f32; 3]; 4], u: [f32; 2]| {
                    let m = quads(i, u);
                    let mut t = [0.5f32; 3];
                    for (q, col) in cs.iter().enumerate() {
                        t = std::array::from_fn(|k| lerp(t[k], col[k], m[q]));
                    }
                    t.map(|c| 2.0 * c)
                };
                if b.skin {
                    return skin_texel(layer(&p0, &colors[0], u), s0, s1, w, na, nrm(&n1, ub[0], ub[1]).unwrap_or(flat));
                }
                let (a, bb) = (layer(&p0, &colors[0], u), layer(&p1, &colors[1], ub));
                let t: [f32; 3] = std::array::from_fn(|k| lerp(a[k], bb[k], w) + 1e-4);
                let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
                t.map(|c| c / len * len.max(0.02))
            }
        };
        let lin = |g: f32| srgb_u8_to_linear(to_u8(g));
        let first = dm.as_ref().map_or([lin(s0[1]); 3], |i| {
            let d = sample(i, u[0], u[1]);
            [lin(d[0]), lin(d[1]), lin(d[2])]
        });
        let albedo: [f32; 3] = std::array::from_fn(|k| if b.single { first[k] } else { lerp(first[k], lin(s1[1]), w) });
        let metal = lerp(s0[0], s1[0], w);
        let metal = if b.metal_map { metal } else { metal_from_specular(metal) };
        let rough = lerp(s0[2], s1[2], w);
        let nb = nrm(&n1, ub[0], ub[1]).unwrap_or(flat);
        [tint[0] * albedo[0], tint[1] * albedo[1], tint[2] * albedo[2], metal, rough, lerp(na[0], nb[0], w), lerp(na[1], nb[1], w), 0.0]
    });
    Ok(Some(finish(&texels, size, [0.0; 3])))
}

/// RockFillDeferred's extra layer (EXTRA_LAYER): none, on faces pointing up, or in the shape map's
/// creases (1 - ShapeMap red).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RockExtra {
    None,
    Up,
    Crease,
}

/// RockFillDeferred, read from its pixel permutations 409 (no extra layer), C401 (CREASE_BLEND),
/// 4401 (UP_BLEND), C409 (VERTEX_AO), C419 (SHAPE_MAP_UV_SCALE) and 80C401 (SHAPE_ALPHA=TINT_GRADIENT),
/// and vertex permutation 0. Two detail layers (TX:DetailOne/TwoPackMapOne = colour + height,
/// ...PackMapTwo = normal xy + roughness in alpha) at UV0 x PS:LayerUV01 blend by height and the
/// vertex weight (byte 11); an extra layer (TX:BlendPackMapOne/Two at UV0 x PS:BlendUvScale) goes
/// over them; TX:ShapeMap at UV0 adds AO (red), brightness (green), detail-blend bias (blue) and
/// the tint gradient (alpha); TX:ShapeNormal is the base normal.
#[derive(Debug, Clone, PartialEq)]
pub struct Rock {
    /// Detail one and two (colour+height, normal+roughness), the extra layer's pair, shape map and normal.
    pub detail: [[Option<String>; 2]; 2],
    pub extra_maps: [Option<String>; 2],
    pub shape: Option<String>,
    pub shape_normal: Option<String>,
    pub extra: RockExtra,
    pub layer_uv: [f32; 4],
    pub blend_uv: [f32; 2],
    /// PS:ShapeUvScale when SHAPE_MAP_UV_SCALE=1, else 1.
    pub shape_uv: [f32; 2],
    /// PS:BaseStrength: shape normal, shape AO, shape brightness, brightness fade-in distance.
    pub base_strength: [f32; 4],
    pub detail_normal: [f32; 2],
    /// PS:BlendShapeStrength, BlendVertexStrength, BlendStrengthA, BlendStrengthB.
    pub blend_strength: [f32; 4],
    /// PS:BlendingConstant, BlendingBase.
    pub blending: [f32; 2],
    /// PS:BlendParams: bias, power, strength, up-blend normal strength.
    pub blend_params: [f32; 4],
    /// PS:BlendShapeNormalStrength, BlendAoStrength, BlendHeight, BlendBaseStrength.
    pub blend_shape: [f32; 4],
    /// SHAPE_ALPHA=TINT_GRADIENT: PS:TintColor0-3 (alpha scales roughness) and how much of the
    /// tint the extra layer takes (PS:TintGradientBlendedContribution) at PS:TintGradientUvScale.
    pub gradient: Option<([[f32; 4]; 4], f32, [f32; 2])>,
    /// PS:SpecularColor: x is the metalness with SPECULARMAP_IS_METALMAP, else a specular colour.
    pub specular: [f32; 3],
    pub metal_map: bool,
}

impl Rock {
    pub fn from_material(m: &Material) -> Option<Rock> {
        let family = m.props.iter().any(|(k, (v, _))| k.starts_with("Shader") && v.ends_with("/RockFillDeferred.hlsl"));
        // Untested permutations: UV1 details, asteroid fields, tri-planar mapping, segment bursts
        if !family || m.flag("DETAILS_COORDS_UV1") || m.flag("ASTEROID_FIELD") || m.get("UV_TREATMEANT").is_some_and(|v| v != "NONE") {
            return None;
        }
        let extra = match m.get("EXTRA_LAYER").unwrap_or("NONE") {
            "NONE" => RockExtra::None,
            "UP_BLEND" => RockExtra::Up,
            "CREASE_BLEND" => RockExtra::Crease,
            _ => return None,
        };
        let v4 = |k: &str, d: [f32; 4]| m.color(&format!("PS:{k}")).unwrap_or(d);
        let v2 = |k: &str| { let v = v4(k, [1.0; 4]); [v[0], v[1]] };
        let f = |k: &str, d: f32| m.float(&format!("PS:{k}")).unwrap_or(d);
        let gradient = match m.get("SHAPE_ALPHA").unwrap_or("NONE") {
            "NONE" => None,
            "TINT_GRADIENT" => Some((
                std::array::from_fn(|i| v4(&format!("TintColor{i}"), [0.5, 0.5, 0.5, 1.0])),
                f("TintGradientBlendedContribution", 1.0),
                v2("TintGradientUvScale"),
            )),
            _ => return None,
        };
        let spec = v4("SpecularColor", [0.04; 4]);
        Some(Rock {
            detail: [
                [m.texture("DetailOnePackMapOne"), m.texture("DetailOnePackMapTwo")],
                [m.texture("DetailTwoPackMapOne"), m.texture("DetailTwoPackMapTwo")],
            ],
            extra_maps: [m.texture("BlendPackMapOne"), m.texture("BlendPackMapTwo")],
            shape: m.texture("ShapeMap"),
            shape_normal: m.texture("ShapeNormal"),
            extra,
            layer_uv: v4("LayerUV01", [1.0; 4]),
            blend_uv: v2("BlendUvScale"),
            shape_uv: if m.flag("SHAPE_MAP_UV_SCALE") { v2("ShapeUvScale") } else { [1.0; 2] },
            base_strength: v4("BaseStrength", [1.0, 0.5, 1.0, 15.0]),
            detail_normal: [f("DetailNormalStrengthA", 1.0), f("DetailNormalStrengthB", 1.0)],
            blend_strength: [f("BlendShapeStrength", 0.0), f("BlendVertexStrength", 1.0), f("BlendStrengthA", 1.0), f("BlendStrengthB", 1.0)],
            blending: [f("BlendingConstant", 0.5), f("BlendingBase", 0.0)],
            blend_params: v4("BlendParams", [0.0, 1.0, 1.0, 1.0]),
            blend_shape: [f("BlendShapeNormalStrength", 0.0), f("BlendAoStrength", 1.0), f("BlendHeight", 1.0), f("BlendBaseStrength", 0.0)],
            gradient,
            specular: [spec[0], spec[1], spec[2]],
            metal_map: m.flag("SPECULARMAP_IS_METALMAP"),
        })
    }
}

/// The extra layer's weight from its base value `e` (up-facing or crease, plus the vertex value)
/// and its height map: `saturate(pow(saturate(e + bias - BlendHeight (h - e)), power) * strength)`.
pub fn rock_extra_weight(e: f32, h: f32, params: [f32; 4], blend_height: f32) -> f32 {
    ((e + params[0] - blend_height * (h - e)).clamp(0.0, 1.0).powf(params[1].max(1e-5)) * params[2]).clamp(0.0, 1.0)
}

/// The tint gradient's colour at `g` (ShapeMap alpha): from grey through TintColor0-3, a quarter each.
pub fn rock_gradient(colors: &[[f32; 4]; 4], g: f32) -> [f32; 4] {
    let mut t = [0.5, 0.5, 0.5, 1.0];
    for (i, c) in colors.iter().enumerate() {
        let w = (4.0 * g - i as f32).clamp(0.0, 1.0);
        t = std::array::from_fn(|k| t[k] + (c[k] - t[k]) * w);
    }
    t
}

/// Bakes a [`Rock`] material over UV1. Leaves out the per-object random UV offsets, mesh-scale
/// tiling, stochastic tiling and terrain pigment; the shape map's brightness is taken at full
/// strength, as seen from PS:BaseStrength.w metres or further.
pub fn bake_rock(r: &Rock, packages: &mut TexturePackages, triangles: &[[EnvVertex; 3]]) -> Result<Option<EnvBake>> {
    let mut load = |p: &Option<String>| -> Result<Option<Rc<Image>>> {
        p.as_ref().map(|p| Ok(Rc::new(Image::from_texture(&packages.load(p)?)?))).transpose()
    };
    let (c1, n1, c2, n2) = (load(&r.detail[0][0])?, load(&r.detail[0][1])?, load(&r.detail[1][0])?, load(&r.detail[1][1])?);
    let (ec, en, sm, sn) = (load(&r.extra_maps[0])?, load(&r.extra_maps[1])?, load(&r.shape)?, load(&r.shape_normal)?);
    let area = |p: [[f32; 2]; 3]| ((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1])).abs() / 2.0;
    let a1: f32 = triangles.iter().map(|t| area(t.map(|v| v.uv1))).sum();
    let a0: f32 = triangles.iter().map(|t| area(t.map(|v| v.uv0))).sum();
    if a1 < 1e-6 {
        return Ok(None);
    }
    let px = |i: &Option<Rc<Image>>| i.as_ref().map_or(0.0, |i| i.width.max(i.height) as f32);
    let l = r.layer_uv.map(f32::abs);
    let density = [px(&c1) * l[0].max(l[1]), px(&c2) * l[2].max(l[3]), px(&ec) * r.blend_uv[0].abs().max(r.blend_uv[1].abs()), px(&sm)]
        .into_iter()
        .fold(0.0, f32::max);
    let size = (density * (a0 / a1).sqrt()).clamp(256.0, 4096.0) as u32;
    let size = size.next_power_of_two().min(crate::pbr::uv1_cap());
    let attrs = |v: &EnvVertex| [v.uv0[0], v.uv0[1], f32::from(v.color[0]) / 255.0, f32::from(v.color[2]) / 255.0, v.up[0], v.up[1], v.up[2]];
    let lerp = |x: f32, y: f32, w: f32| x + (y - x) * w;
    let lin = |c: f32| srgb_u8_to_linear(to_u8(c));
    let texels = raster(triangles, size, attrs, |v: &[f32; 7]| {
        let (u, vtx, vextra) = ([v[0], v[1]], v[2], v[3]);
        let at = |i: &Option<Rc<Image>>, s: [f32; 2], d: [f32; 4]| i.as_ref().map_or(d, |i| sample(i, u[0] * s[0], u[1] * s[1]));
        let shape = at(&sm, r.shape_uv, [1.0, 0.5, 0.0, 0.0]);
        let (u1, u2) = ([r.layer_uv[0], r.layer_uv[1]], [r.layer_uv[2], r.layer_uv[3]]);
        let (d1, d2) = (at(&c1, u1, [0.5, 0.5, 0.5, 0.5]), at(&c2, u2, [0.5, 0.5, 0.5, 0.5]));
        let (p1, p2) = (at(&n1, u1, [0.5, 0.5, 0.0, 0.5]), at(&n2, u2, [0.5, 0.5, 0.0, 0.5]));
        let [bs, bv, ba, bb] = r.blend_strength;
        // Detail two's weight: the height difference against the vertex weight and shape blue
        let bias = vtx * bv + shape[2] * bs;
        let w2 = (bias + r.blending[1] - (d1[3] * ba - d2[3] * bb - bias) / r.blending[0].max(0.01)).clamp(0.0, 1.0);
        let tint = r.gradient.map(|(cs, _, s)| rock_gradient(&cs, at(&sm, s, [0.0; 4])[3]));
        let col: [f32; 3] = std::array::from_fn(|k| {
            let t = tint.map_or(1.0, |t| 2.0 * t[k]);
            // Brightness from shape green: 1 + clamp(2 strength (g - 0.5), -1, 1)
            let f = 1.0 + (2.0 * r.base_strength[2] * (shape[1] - 0.5)).clamp(-1.0, 1.0);
            lerp(lin(d1[k]), lin(d2[k]), w2) * t * f
        });
        let rough_tint = tint.map_or(1.0, |t| t[3]);
        let flip = |p: [f32; 4], s: f32| [(p[0] * 2.0 - 1.0) * s, -(p[1] * 2.0 - 1.0) * s];
        let (na, nb) = (flip(p1, r.detail_normal[0]), flip(p2, r.detail_normal[1]));
        let dn = [lerp(na[0], nb[0], w2), lerp(na[1], nb[1], w2)];
        let sn = nrm(&sn, u[0] * r.shape_uv[0], u[1] * r.shape_uv[1]).unwrap_or([0.0, 0.0]).map(|c| c * r.base_strength[0]);
        let sz = (1.0 - sn[0] * sn[0] - sn[1] * sn[1]).max(0.0).sqrt();
        let e = match r.extra {
            RockExtra::None => None,
            RockExtra::Crease => Some((1.0 - shape[0]) * r.blend_shape[3] + vextra),
            RockExtra::Up => {
                // Up-ness of the detail+shape normal, its strength scaled by BlendParams.w
                let (x, y, z) = (dn[0] + sn[0], dn[1] + sn[1], sz);
                let len = (x * x + y * y + z * z).sqrt().max(1e-4);
                let s = r.blend_params[3].clamp(0.0, 1.0);
                let n = [x / len * s, y / len * s, 1.0 + (z / len - 1.0) * s];
                Some((v[4] * n[0] + v[5] * n[1] + v[6] * n[2]) * r.blend_shape[3] + vextra)
            }
        };
        let e = e.map(|e| e.clamp(0.0, 1.0));
        let ex = at(&ec, r.blend_uv, [0.5, 0.5, 0.5, 0.0]);
        let exn = at(&en, r.blend_uv, [0.5, 0.5, 0.0, 0.5]);
        let wx = e.map_or(0.0, |e| rock_extra_weight(e, ex[3], r.blend_params, r.blend_shape[2]));
        let btint: [f32; 4] = match r.gradient.zip(tint) {
            Some(((_, c, _), t)) => {
                let c = c.clamp(0.0, 1.0);
                [1.0 + c * (2.0 * t[0] - 2.0), 1.0 + c * (2.0 * t[1] - 2.0), 1.0 + c * (2.0 * t[2] - 2.0), 1.0 + c * (t[3] - 1.0)]
            }
            None => [1.0; 4],
        };
        let shade_ao = (r.base_strength[1] * (shape[0] - 1.0) + 1.0).clamp(0.0, 1.0);
        let ao = (shade_ao + (1.0 - r.blend_shape[1]) * wx).clamp(0.0, 1.0);
        let base: [f32; 3] = std::array::from_fn(|k| lerp(col[k], lin(ex[k]) * btint[k], wx) * ao);
        let rough = lerp((lerp(p1[3], p2[3], w2) * rough_tint).clamp(0.0, 1.0), (exn[3] * btint[3]).clamp(0.0, 1.0), wx).max(0.04);
        let metal = if r.metal_map {
            let m = r.specular[0];
            tint.map_or(m, |t| m + (0.5 * r.specular.iter().sum::<f32>()).clamp(0.0, 1.0) * m * (2.0 * t[0] - 1.0))
        } else {
            metal_from_specular(r.specular.iter().fold(0.0, |a: f32, &b| a.max(b)))
        };
        // Normal: details lerp to the extra layer's, added to the shape normal flattened under it
        let xn = [(exn[0] * 2.0 - 1.0), -(exn[1] * 2.0 - 1.0)];
        let nn = [lerp(dn[0], xn[0], wx), lerp(dn[1], xn[1], wx)];
        let flat = wx * (1.0 - r.blend_shape[0]);
        let s = [sn[0] * (1.0 - flat), sn[1] * (1.0 - flat), lerp(sz, 1.0, flat)];
        let (x, y, z) = (s[0] + nn[0], s[1] + nn[1], s[2]);
        let len = (x * x + y * y + z * z).sqrt().max(1e-4);
        [base[0], base[1], base[2], metal.clamp(0.0, 1.0), rough, x / len, y / len, 0.0]
    });
    Ok(Some(finish(&texels, size, [0.0; 3])))
}

/// ParallaxWindowDeferred: glass over an interior-mapped room (pixel permutations 1 and 11 for
/// COMPLEX_SETUP=0, 133 with CURTAINS and the pack-map tint quadrants, 137 adding INTERIOR_GLOW).
#[derive(Debug, Clone, PartialEq)]
pub struct Parallax {
    pub pack: Option<String>,
    pub normal: Option<String>,
    pub room: Option<String>,
    pub curtains: Option<String>,
    /// INTERIOR_GLOW: TX:GlowMap at the curtain UV times PS:GlowTintColor, as emission.
    pub glow: Option<(String, [f32; 3])>,
    /// PS:GlassTintColor: rgb doubled times the pack map's grey; alpha biases the glass weight.
    pub glass: [f32; 4],
    pub room_tiles: [f32; 2],
    pub tile_select: f32,
    pub curtain_tiles: [f32; 2],
    /// TINT_MASK_PACKMAP (COMPLEX_SETUP): PS:TintColor0-3 over the pack map's alpha quadrants.
    pub tints: Option<[[f32; 3]; 4]>,
}

impl Parallax {
    pub fn from_material(m: &Material) -> Option<Parallax> {
        if !m.props.iter().any(|(k, (v, _))| k.starts_with("Shader") && v.ends_with("/ParallaxWindowDeferred.hlsl")) {
            return None;
        }
        let v2 = |k: &str, d: [f32; 2]| m.color(k).map_or(d, |c| [c[0], c[1]]);
        let rgb = |k: &str| m.color(k).map_or([0.5; 3], |c| [c[0], c[1], c[2]]);
        let complex = m.flag("COMPLEX_SETUP");
        Some(Parallax {
            pack: m.texture("GlassPackMap"),
            normal: m.texture("GlassNormalMap"),
            room: m.texture("RoomTexture"),
            curtains: m.flag("CURTAINS").then(|| m.texture("CurtainsTexture")).flatten(),
            glow: m.flag("INTERIOR_GLOW").then(|| m.texture("GlowMap")).flatten().map(|t| {
                let c = m.color("PS:GlowTintColor").unwrap_or([1.0; 4]);
                (t, [c[0], c[1], c[2]])
            }),
            glass: m.color("PS:GlassTintColor").unwrap_or([1.0, 1.0, 1.0, 0.0]),
            room_tiles: v2("PS:RoomTiles", [1.0; 2]),
            tile_select: m.float("PS:TileSelect").unwrap_or(1.0),
            curtain_tiles: v2("PS:CurtainTiles", [1.0; 2]),
            tints: (complex && m.get("DETAILING") == Some("TINT_MASK_PACKMAP"))
                .then(|| std::array::from_fn(|k| rgb(&format!("PS:TintColor{k}")))),
        })
    }
}

/// Where the room atlas is read for a window point `p` (-1..1 over the pane) seen head-on: the
/// view ray goes straight in and hits the back wall at k = 1/(1 + 1) of the way, so the room UV is
/// p/4 + 1/2 within the tile picked by TileSelect (per-object random tile offset taken as 0).
pub fn parallax_room_uv(p: [f32; 2], tiles: [f32; 2], select: f32) -> [f32; 2] {
    let idx = (select - 1.0).floor() / tiles[0];
    let tile = [idx.fract() * tiles[0], idx.floor()];
    std::array::from_fn(|k| (p[k] * 0.25 + 0.5 + tile[k]) / tiles[k])
}

/// Bakes a [`Parallax`] window over one UV0 tile as seen head-on (N.V from the glass normal map,
/// no fresnel beyond it): albedo = lerp(room, glass tint, saturate(curtain.a + (1 - N.V)^2 +
/// GlassTintColor.a)). Pixel output o2 (emission) is 0 except the glow; the emissive image comes
/// back divided by the returned strength.
// shortcut: COMPLEX_SETUP takes the pane position from vertex bytes 11 and the layer byte; this
// takes it from frac(UV0) as the simple setup does. Upgrade: raster the room per vertex.
pub fn bake_parallax(px: &Parallax, packages: &mut TexturePackages) -> Result<Option<(EnvBake, f32)>> {
    let mut load = |p: &Option<String>| -> Result<Option<Rc<Image>>> {
        p.as_ref().map(|p| Ok(Rc::new(Image::from_texture(&packages.load(p)?)?))).transpose()
    };
    let (pack, normal, room, curtains) = (load(&px.pack)?, load(&px.normal)?, load(&px.room)?, load(&px.curtains)?);
    let glow = load(&px.glow.as_ref().map(|g| g.0.clone()))?;
    let Some(room) = room else { return Ok(None) };
    let size = [&pack, &normal, &curtains].iter().filter_map(|i| i.as_ref().map(|i| i.width.max(i.height))).fold(512, u32::max).min(2048).min(crate::pbr::uv1_cap());
    let lin = |c: f32| srgb_u8_to_linear(to_u8(c));
    let lerp = |x: f32, y: f32, w: f32| x + (y - x) * w;
    let n = size as usize * size as usize;
    let (mut texels, mut emission) = (vec![[0.0f32; 8]; n], vec![[0.0f32; 3]; n]);
    for y in 0..size {
        for x in 0..size {
            let (u, v) = ((x as f32 + 0.5) / size as f32, (y as f32 + 0.5) / size as f32);
            let pk = pack.as_ref().map_or([0.04, 0.5, 0.5, 0.0], |i| sample(i, u, v));
            let nm = normal.as_ref().map_or([0.5, 0.5, 1.0, 1.0], |i| sample(i, u, v));
            let (nx, ny) = (nm[0] * 2.0 - 1.0, nm[1] * 2.0 - 1.0);
            let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
            let ruv = parallax_room_uv([u * 2.0 - 1.0, v * 2.0 - 1.0], px.room_tiles, px.tile_select);
            let r = sample(&room, ruv[0], ruv[1]);
            let cuv = [u / px.curtain_tiles[0], v / px.curtain_tiles[1]];
            let c = curtains.as_ref().map_or([0.0; 4], |i| sample(i, cuv[0], cuv[1]));
            let tint = match &px.tints {
                Some(t) => {
                    let a = |o: [f32; 2]| pack.as_ref().map_or(0.0, |i| sample(i, u * 0.5 + o[0], v * 0.5 + o[1])[3]);
                    let ws = [a([0.0, 0.0]), a([0.5, 0.0]), a([0.0, 0.5]), a([0.5, 0.5])];
                    let mut q = [0.5f32; 3];
                    for (w, col) in ws.iter().zip(t) {
                        q = std::array::from_fn(|k| lerp(q[k], col[k], *w));
                    }
                    q.map(|k| 2.0 * k)
                }
                None => [1.0; 3],
            };
            let w = (c[3] + (1.0 - nz.clamp(0.0, 1.0)).powi(2) + px.glass[3]).clamp(0.0, 1.0);
            let albedo: [f32; 3] = std::array::from_fn(|k| {
                let glass = lerp(2.0 * px.glass[k] * lin(pk[1]), lin(c[k]), c[3]);
                lerp(lin(r[k]), glass * tint[k], w)
            });
            // Metalness: the pack red as a specular colour tinted by GlassTintColor (permutation 1:
            // lerp(r, r GlassTint, saturate(1.5 r))), then saturate((max - 0.08) 3.125); the
            // albedo output moves to that colour by the metalness
            let spec: [f32; 3] = std::array::from_fn(|k| pk[0] * lerp(1.0, px.glass[k], (1.5 * pk[0]).clamp(0.0, 1.0)));
            let metal = ((spec.iter().fold(0.0f32, |m, &c| m.max(c)) - 0.08) * 3.125).clamp(0.0, 1.0);
            let albedo: [f32; 3] = std::array::from_fn(|k| lerp(albedo[k], spec[k], metal));
            let i = (y * size + x) as usize;
            texels[i] = [albedo[0], albedo[1], albedo[2], metal, pk[2], nx, ny, 0.0];
            if let (Some(g), Some((_, gc))) = (&glow, &px.glow) {
                let e = sample(g, cuv[0], cuv[1]);
                emission[i] = std::array::from_fn(|k| lin(e[k]) * gc[k]);
            }
        }
    }
    let mut out = finish(&texels, size, [0.0; 3]);
    let peak = emission.iter().flatten().fold(0.0f32, |m, &e| m.max(e));
    let strength = peak.max(1.0);
    if peak > 0.0 {
        let mut img = Image::new(size, size);
        for (i, e) in emission.iter().enumerate() {
            let c = e.map(|k| to_u8(linear_to_srgb(k / strength)));
            img.rgba[i * 4..i * 4 + 4].copy_from_slice(&[c[0], c[1], c[2], 255]);
        }
        out.emissive = Some(img);
    }
    Ok(Some((out, strength)))
}

#[cfg(test)]
mod tests {
    #[test]
    fn skin_blend_tints_only_the_first_layer() {
        // g = 1 (linear) on both layers: w = 0 keeps the tint, w = 1 drops it
        let s = [1.0, 1.0, 0.0, 0.0];
        let k = (1.0 - 0.012983) * 1.013154;
        let a = skin_texel([0.5, 1.0, 2.0], s, s, 0.0, [0.2, 0.0], [0.0, 0.4]);
        assert!((a[0] - 0.5 * k).abs() < 1e-5 && (a[2] - 2.0 * k).abs() < 1e-5 && a[3] == 0.0 && a[4] == 0.5);
        let b = skin_texel([0.5, 1.0, 2.0], s, s, 1.0, [0.2, 0.0], [0.0, 0.4]);
        assert!((b[0] - k).abs() < 1e-5 && (b[6] - 0.4).abs() < 1e-6);
    }

    use super::*;

    #[test]
    fn parallax_head_on_room_uv() {
        // Head-on the centre of the pane sees the centre of the back wall of tile TileSelect
        assert_eq!(parallax_room_uv([0.0, 0.0], [1.0, 1.0], 1.0), [0.5, 0.5]);
        assert_eq!(parallax_room_uv([1.0, -1.0], [1.0, 1.0], 1.0), [0.75, 0.25]);
        // TileSelect 2 on a 4x2 atlas: second tile of the first row
        assert_eq!(parallax_room_uv([0.0, 0.0], [4.0, 2.0], 2.0), [1.5 / 4.0, 0.25]);
    }

    #[test]
    fn arch_vertex_lerps_the_stack_and_splits_trims() {
        let a = Arch {
            tile: None, trim_pack: None, aux: None, macro_map: None, normal: None, trim_normal: None, aux_normal: None,
            detail_normal: None, trim_emissive: None, trim: true, aux_blend: true, macro_details: true, vertex_ao: true,
            metal_map: true, uv_scale: [1.0; 4], aux_uv: [1.0; 2], aux_params: [0.5, 0.0, 1.0, 1.0, 1.0], aux_tint: [0.5; 4],
            trim_normal_blend: 1.0, detail_params: [1.0; 4], detail_strength: [1.0; 2],
            tints: [[0.0; 3], [0.1; 3], [0.2; 3], [0.3; 3], [0.4; 3]], multipliers: [[2.0, 3.0, 4.0, 5.0]; 3], emissive: [0.0; 3], diffuse: None,
        };
        // Layer 0.15 (byte 38.25 -> 38): halfway between TintColor0 and TintColor1
        let (tint, m, trim) = arch_vertex(&a, 38);
        assert!(!trim && (tint[0] - 0.149).abs() < 0.01 && (m[0] - 2.49).abs() < 0.05, "{tint:?} {m:?}");
        // 0.5 + 0.0: a trim vertex on the base tint
        let (tint, m, trim) = arch_vertex(&a, 128);
        assert!(trim && tint[0] < 0.01 && (m[0] - 1.0).abs() < 0.05);
        // Above the stack's top the last layer holds
        assert!((arch_vertex(&a, 110).0[0] - 0.4).abs() < 1e-6);
        // aux: vertex weight 0, height 1 -> base alone over the constant
        assert!((aux_weight(0.0, 1.0, 0.5, 0.1, 1.0) - 0.1).abs() < 1e-6);
        assert_eq!(aux_weight(0.0, 0.0, 0.5, 0.0, 1.0), 0.0);
    }

    #[test]
    fn blend_weight_follows_the_height_and_up_bias() {
        // RockSnowDirectionalBlendA: BlendingConstant 0.2, BlendingBase 0.25
        assert_eq!(blend_weight(0.3, None, 0.2, 0.25), 0.3);
        assert!((blend_weight(0.3, Some(0.3), 0.2, 0.25) - 0.55).abs() < 1e-5);
        assert!((blend_weight(0.3, Some(0.35), 0.2, 0.25) - 0.3).abs() < 1e-5);
        assert_eq!(blend_weight(0.0, Some(1.0), 0.2, 0.25), 0.0);
        assert_eq!(blend_weight(1.0, Some(0.0), 0.2, 0.25), 1.0);
        // UpBlend {0,1,1,..}: a face pointing straight up takes the blend layer fully
        assert_eq!(up_bias(0.0, 1.0, [0.0, 1.0, 1.0, 0.25]), 1.0);
        assert_eq!(up_bias(0.2, -1.0, [0.0, 1.0, 1.0, 0.25]), 0.2);
    }

    #[test]
    fn rock_extra_layer_and_tint_gradient() {
        // Full base value, no bias, power 1, strength 1: the extra layer covers fully
        assert_eq!(rock_extra_weight(1.0, 1.0, [0.0, 1.0, 1.0, 1.0], 1.0), 1.0);
        // Height above the base value pushes it back: 0.5 - 1 * (1 - 0.5) = 0
        assert_eq!(rock_extra_weight(0.5, 1.0, [0.0, 1.0, 1.0, 1.0], 1.0), 0.0);
        let c = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 2.0]];
        assert_eq!(rock_gradient(&c, 0.0), [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(rock_gradient(&c, 0.25), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(rock_gradient(&c, 1.0), [1.0, 1.0, 1.0, 2.0]);
    }
}
