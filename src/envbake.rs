//! Environment materials whose look comes from several UV sets and per-vertex data at once
//! (ArchitecturalFillDeferred's vertex tint stack with trim sheets, auxiliary height blends and
//! macro maps). glTF has one texture per slot, so these are baked over UV1, which is unique on
//! these meshes (the lightmap-style set), like [`crate::pbr::bake_layers`].

use anyhow::Result;
use std::collections::HashMap;
use std::rc::Rc;

use crate::material::Material;
use crate::pbr::{linear_to_srgb, metal_from_specular, srgb_u8_to_linear, Image, LayerVertex};
use crate::texture::TexturePackages;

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
}

impl Arch {
    pub fn from_material(m: &Material) -> Option<Arch> {
        let family = m.props.iter().any(|(k, (v, _))| k.starts_with("Shader") && v.ends_with("/ArchitecturalFillDeferred.hlsl"));
        if !family || m.get("DETAILING") != Some("VERTEX_TINT_STACK") {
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
            tints: [
                rgb(vs("BaseTintColor", [0.5; 4])),
                rgb(vs("TintColor0", d[0])),
                rgb(vs("TintColor1", d[1])),
                rgb(vs("TintColor2", d[2])),
                rgb(vs("TintColor3", d[3])),
            ],
            multipliers: [vs("RoughnessMultiplier", [1.0; 4]), vs("SpecularMultiplier", [1.0; 4]), vs("DetailLayerMultiplier", [1.0; 4])],
            emissive: rgb(c("EmissiveTintColor", [0.0; 4])),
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
fn sample(img: &Image, u: f32, v: f32) -> [f32; 4] {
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
pub fn bake_arch(a: &Arch, packages: &mut TexturePackages, triangles: &[[LayerVertex; 3]]) -> Result<Option<EnvBake>> {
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
    let [tile, trim_pack, aux, macro_map, n0, n1, n2, nd, e1] = [
        &a.tile, &a.trim_pack, &a.aux, &a.macro_map, &a.normal, &a.trim_normal, &a.aux_normal, &a.detail_normal, &a.trim_emissive,
    ]
    .map(load);
    let (tile, trim_pack, aux, macro_map, n0, n1, n2, nd, e1) = (tile?, trim_pack?, aux?, macro_map?, n0?, n1?, n2?, nd?, e1?);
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
    let size = size.next_power_of_two().min(4096);
    let n = size as usize * size as usize;
    // Per texel: linear base colour, metal, roughness, normal xy, emission
    let mut texels = vec![[0.0f32; 8]; n];
    let mut covered = vec![false; n];
    let nrm = |i: &Option<Rc<Image>>, u: f32, v: f32| i.as_ref().map(|i| {
        let s = sample(i, u, v);
        [s[0] * 2.0 - 1.0, -(s[1] * 2.0 - 1.0)]
    });
    let [ac, ab, ast, ans, adn] = a.aux_params;
    for t in triangles {
        // Vertex attributes, interpolated like the rasteriser does: uv0, uv1, tint, rough/spec/detail
        // multipliers, trim, aux weight, vertex AO
        let attrs = t.map(|v| {
            let (tint, m, trim) = arch_vertex(a, v.color[2]);
            [v.uv0[0], v.uv0[1], v.uv1[0], v.uv1[1], tint[0], tint[1], tint[2], m[0], m[1], m[2], f32::from(u8::from(trim)),
             f32::from(v.color[0]) / 255.0, f32::from(v.color[1]) / 255.0]
        });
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
                let v: [f32; 13] = std::array::from_fn(|k| b0 * attrs[0][k] + b1 * attrs[1][k] + b2 * attrs[2][k]);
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
                let base: [f32; 3] = std::array::from_fn(|k| lerp(v[4 + k], a.aux_tint[k], w * a.aux_tint[3]) * 2.0 * grey * shade);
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
                let i = y as usize * size as usize + x as usize;
                texels[i] = [base[0], base[1], base[2], metal, rough, nn[0], nn[1], e];
                covered[i] = true;
            }
        }
    }
    // Grow the islands a few texels so filtering at their edges does not pick up the background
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
    let emits = a.emissive.iter().any(|&c| c > 0.0) && texels.iter().any(|t| t[7] > 0.0);
    let mut out = (Image::new(size, size), Image::new(size, size), Image::new(size, size), Image::new(size, size));
    for (i, t) in texels.iter().enumerate() {
        let o = i * 4..i * 4 + 4;
        out.0.rgba[o.clone()].copy_from_slice(&[to_u8(linear_to_srgb(t[0])), to_u8(linear_to_srgb(t[1])), to_u8(linear_to_srgb(t[2])), 255]);
        out.1.rgba[o.clone()].copy_from_slice(&[255, to_u8(t[4]), to_u8(t[3]), 255]);
        let len = (t[5] * t[5] + t[6] * t[6]).sqrt().max(1.0);
        let (nx, ny) = (t[5] / len, t[6] / len);
        let z = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
        out.2.rgba[o.clone()].copy_from_slice(&[to_u8(nx * 0.5 + 0.5), to_u8(ny * 0.5 + 0.5), to_u8(z * 0.5 + 0.5), 255]);
        let e = a.emissive.map(|c| to_u8(linear_to_srgb(c * t[7])));
        out.3.rgba[o].copy_from_slice(&[e[0], e[1], e[2], 255]);
    }
    Ok(Some(EnvBake { base_color: out.0, metallic_roughness: out.1, normal: out.2, emissive: emits.then_some(out.3) }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arch_vertex_lerps_the_stack_and_splits_trims() {
        let a = Arch {
            tile: None, trim_pack: None, aux: None, macro_map: None, normal: None, trim_normal: None, aux_normal: None,
            detail_normal: None, trim_emissive: None, trim: true, aux_blend: true, macro_details: true, vertex_ao: true,
            metal_map: true, uv_scale: [1.0; 4], aux_uv: [1.0; 2], aux_params: [0.5, 0.0, 1.0, 1.0, 1.0], aux_tint: [0.5; 4],
            trim_normal_blend: 1.0, detail_params: [1.0; 4], detail_strength: [1.0; 2],
            tints: [[0.0; 3], [0.1; 3], [0.2; 3], [0.3; 3], [0.4; 3]], multipliers: [[2.0, 3.0, 4.0, 5.0]; 3], emissive: [0.0; 3],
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
}
