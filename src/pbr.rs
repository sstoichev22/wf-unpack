//! Bakes a material [`Plan`] into glTF metallic-roughness images.
//!
//! - base colour = albedo x layered tint. The albedo is the diffuse map, the
//!   grey albedo channel of a pack map, or `PS:DiffuseColor`. The tint is what
//!   the game's fill shaders compute (decoded from the DXBC): a neutral 0.5
//!   that each mask channel (R, then G, B, A) lerps towards its
//!   `PS:TintColor0..3`, then doubled, so a tint colour of 0.5 means x1. Tint,
//!   diffuse and emissive colour constants are linear values used as they are;
//!   textures are sRGB.
//! - metallic-roughness: glTF wants roughness in G and metalness in B.
//! - normal: the game's maps point green down (DirectX); glTF wants green up,
//!   so green is inverted and blue rebuilt from red and green.
//! - emissive: as the game computes it, a single-channel map (its red channel,
//!   `EC_COMPONENT`) is squared, then multiplied by the emissive colour
//!   (`PS:EmissiveTintColor`, or a lerp from `Lo` to `Hi` by the squared map
//!   for multi-tint materials) and by `PS:EmissiveMapAtten`; the first two
//!   are baked into the texture (sRGB encoded) and the last is
//!   `KHR_materials_emissive_strength`. An RGB map (`EC_RGB`) is used as stored:
//!   the decoded shaders do not say whether the game squares it too (see
//!   [`emissive_texel`]).

use anyhow::{ensure, Result};

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;

use crate::cache::Package;
use crate::header::CommonHeader;
use crate::material::{self, CharX4, PbrDetail, MaskLayout, Material, Plan, Planet, Source};
use crate::packages::{PackagesBin, TextReader};
use crate::texture::{Texture, TexturePackages};

/// Resolves material `name` of the model at `model_path` and picks its
/// textures. The material's own properties may sit in its `H.Misc` entry's
/// attribute text.
/// The widest tiled texture a bake reads (`model --max-texture`); unlimited by default.
pub static BAKE_CAP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

pub fn bake_cap() -> u32 {
    BAKE_CAP.load(std::sync::atomic::Ordering::Relaxed)
}

/// The widest bake over a model's own UV1 (layers, architecture, effects): such a bake covers
/// the whole model and is unique to it, so it gets twice the tiled cap, at most 4096.
pub fn uv1_cap() -> u32 {
    bake_cap().saturating_mul(2).min(4096)
}

pub fn plan_material(
    bin: &PackagesBin,
    texts: &mut TextReader,
    misc: &mut Package,
    texture_exists: impl Fn(&str) -> bool,
    model_path: &str,
    name: &str,
) -> Result<Plan> {
    let path = material::resolve_path(material::folder(model_path), name);
    let own = match misc.read_path(&path)? {
        Some(raw) => CommonHeader::parse(&raw)
            .map(|h| h.attributes)
            .unwrap_or_default(),
        None => String::new(),
    };
    let m = Material::resolve(bin, texts, &path, &own)?;
    Ok(Plan::new(&m, texture_exists))
}

/// Everything needed to plan and bake materials, opened once.
pub struct MaterialBaker {
    pub bin: PackagesBin,
    pub misc: Package,
    pub textures: TexturePackages,
    /// Decoded textures shared by bakes (a level bakes many materials from the same textures).
    pub layer_textures: TextureCache,
}

impl MaterialBaker {
    pub fn open(game: &Path) -> Result<Self> {
        Ok(MaterialBaker {
            bin: PackagesBin::load(game)?,
            misc: Package::open(&game.join("H.Misc.toc"))?,
            textures: TexturePackages::open(game)?,
            layer_textures: TextureCache::default(),
        })
    }

    pub fn plan(&mut self, model_path: &str, name: &str) -> Result<Plan> {
        let mut texts = self.bin.texts()?;
        let textures = &self.textures;
        plan_material(
            &self.bin,
            &mut texts,
            &mut self.misc,
            |t| textures.contains(t),
            model_path,
            name,
        )
    }

    pub fn bake(&mut self, plan: &Plan) -> Result<Baked> {
        self.bake_max(plan, u32::MAX)
    }

    /// [`MaterialBaker::bake`] from textures shrunk to at most `max` texels wide.
    pub fn bake_max(&mut self, plan: &Plan, max: u32) -> Result<Baked> {
        bake(plan, &mut self.textures, &mut self.layer_textures, max)
    }

    pub fn bake_layers(&mut self, plan: &Plan, triangles: &[[LayerVertex; 3]], max: u32) -> Result<Option<LayerBake>> {
        bake_layers(plan, &mut self.textures, &mut self.layer_textures, triangles, max)
    }
}

/// One corner of a triangle for [`bake_layers`]: UV0 (layer tiling), UV1 (the baked image) and the
/// vertex colour whose green and blue are the layer weights; model-space position, normal and
/// tangent (as in [`crate::scene::Scene`], x mirrored) for world-projected (tri-planar) layers.
#[derive(Clone, Copy, Debug, Default)]
pub struct LayerVertex {
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub color: [u8; 4],
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 4],
}

/// Base colour, metallic-roughness and normal of a layered material, laid out over UV1.
/// Decoded textures at most `max` texels wide, with their original size; the oldest go first
/// past [`TextureCache::BUDGET`] bytes.
#[derive(Default)]
pub struct TextureCache {
    entries: VecDeque<(String, u32, u32, Arc<Image>)>,
    bytes: usize,
}

impl TextureCache {
    const BUDGET: usize = 1 << 30;

    /// `path` shrunk to at most `max` texels wide, and its original width or height, the larger.
    fn get(&mut self, packages: &mut TexturePackages, path: &str, max: u32) -> Result<(Arc<Image>, u32)> {
        if let Some((_, _, size, img)) = self.entries.iter().find(|e| e.0 == path && e.1 == max) {
            return Ok((Arc::clone(img), *size));
        }
        let img = Image::from_texture(&packages.load(path)?)?;
        let size = img.width.max(img.height);
        let img = Arc::new(shrink(img, max));
        self.bytes += img.rgba.len();
        self.entries.push_back((path.to_string(), max, size, Arc::clone(&img)));
        while self.bytes > Self::BUDGET && self.entries.len() > 1 {
            let (.., old) = self.entries.pop_front().unwrap();
            self.bytes -= old.rgba.len();
        }
        Ok((img, size))
    }
}

pub struct LayerBake {
    pub base_color: Image,
    pub metallic_roughness: Image,
    pub normal: Option<Image>,
    /// The metallic-roughness image's red channel is occlusion (TerrainLite macro AO).
    pub occlusion: bool,
    /// TerrainPBR layer emission and its `KHR_materials_emissive_strength`.
    pub emissive: Option<(Image, f32)>,
}

/// TerrainLiteFillDeferred UV_TREATMEANT=TRI_PLANAR (PS perm 228009): the three world planes'
/// UVs and weights at a scene-space position and normal. The shader projects world position
/// (VS `o5.w, o6.w, o7.w` = world matrix x position) onto x (z, y), y (x, z) and z (x, y), weighted
/// by max(|n| - 0.3, 0) normalised. Game space is scene space with x mirrored back.
fn tri_planar(p: [f32; 3], n: [f32; 3]) -> [([f32; 2], f32); 3] {
    let g = [-p[0], p[1], p[2]];
    let w = n.map(|c| (c.abs() - 0.3).max(0.0));
    let sum = (w[0] + w[1] + w[2]).max(1e-6);
    [([g[2], g[1]], w[0] / sum), ([g[0], g[2]], w[1] / sum), ([g[0], g[1]], w[2] / sum)]
}

/// The tri-planar normal (glTF tangent space x, y) from the planes' normal-map xy (-1..1): the
/// shader sums them into (x1 b1 + x2 b2, y0 b0 + y2 b2, x0 b0 + y1 b1) in world space (each plane's
/// map axes are its UV axes), then takes
/// its dot with the vertex tangent and bitangent. `t`/`b` are scene-space glTF tangent/bitangent.
fn tri_planar_normal(n: [[f32; 2]; 3], w: [f32; 3], t: [f32; 3], b: [f32; 3]) -> [f32; 2] {
    let r = [n[1][0] * w[1] + n[2][0] * w[2], n[0][1] * w[0] + n[2][1] * w[2], n[0][0] * w[0] + n[1][1] * w[1]];
    // Game world to scene space mirrors x
    let r = [-r[0], r[1], r[2]];
    let dot = |a: [f32; 3]| a[0] * r[0] + a[1] * r[1] + a[2] * r[2];
    [dot(t), dot(b)]
}

/// The y of a corner's glTF bitangent, cross(normal, tangent) * w (see [`crate::scene::Scene`]).
fn bitangent_y(v: &LayerVertex) -> f32 {
    (v.normal[2] * v.tangent[0] - v.normal[0] * v.tangent[2]) * v.tangent[3]
}

/// UP_BLEND_BIAS: the blue weight raised where the surface faces up: sat(sat(up + x) ^ y * z + blue).
fn up_blend(up: f32, ub: [f32; 4], blue: f32) -> f32 {
    ((up + ub[0]).clamp(0.0, 1.0).powf(ub[1].max(1e-5)) * ub[2] + blue).clamp(0.0, 1.0)
}

/// DROP_SHADOW_UNDER_*: the colour under a layer of weight `w` times lerp(1, colour, sat(w * strength)).
fn drop_shadow(c: [f32; 3], color: [f32; 3], strength: f32, w: f32) -> [f32; 3] {
    let s = (w * strength).clamp(0.0, 1.0);
    std::array::from_fn(|j| c[j] * (1.0 + (color[j] - 1.0) * s))
}

/// TerrainPBRFillDeferred's VERTEX_AO (VS perm 2: `mad o1.w, sat(VertexAoAlpha), ao - v2.w, v2.w`):
/// the colour's green byte, lerped to the position.w AO byte by `alpha`. The pixel shader multiplies
/// the albedo by it (`mul o0.xyz, albedo, v1.w`, perms A03400003 vs A03400001).
pub fn terrain_vertex_ao(color: [u8; 4], alpha: f32) -> f32 {
    let g = f32::from(color[1]) / 255.0;
    g + alpha.clamp(0.0, 1.0) * (lite_vertex_ao(color[3]) - g)
}

/// TerrainPBR layer emission weight: sat(lerp(w, 1 - w, sat(invert)) + coverage).
fn terrain_emissive(w: f32, coverage: f32, invert: f32) -> f32 {
    (w + invert.clamp(0.0, 1.0) * (1.0 - 2.0 * w) + coverage).clamp(0.0, 1.0)
}

/// TerrainLiteFillDeferred's vertex AO from the low byte of `|position.w|` (see [`LayerVertex::color`]).
fn lite_vertex_ao(a: u8) -> f32 {
    (f32::from((a >> 1) & 0x7F) * 2.007_874).floor() / 255.0
}

/// TerrainLiteFillDeferred's layer weights (red, green, blue, black) from the vertex weights and each
/// layer's height (None: no such layer): w = max(0.01 v, v - ((1 - h) - v) / BlendingConstant),
/// black takes 1 - r - g - b unsharpened, and the four are normalised to sum to 1.
fn lite_weights(v: [f32; 3], h: [Option<f32>; 4], blending: [f32; 3]) -> [f32; 4] {
    let mut w = [0.0f32; 4];
    for k in 0..3 {
        if let Some(h) = h[k] {
            let v = v[k].max(0.0);
            w[k] = (0.01 * v).max(v - ((1.0 - h) - v) / blending[k].max(1e-3));
        }
    }
    if h[3].is_some() {
        w[3] = (1.0 - v[0] - v[1] - v[2]).max(0.0);
    }
    let sum: f32 = w.iter().sum();
    if sum > 0.0 {
        w.map(|x| x / sum)
    } else {
        // shortcut: nothing weighted (no black layer under zero vertex weights) falls back to the first layer
        let first = h.iter().position(Option::is_some).unwrap_or(3);
        std::array::from_fn(|k| f32::from(u8::from(k == first)))
    }
}

/// The tangent-space normal's x and y (y flipped like the normal maps) from TerrainFillDeferred's
/// occlusion-map texel: the shader sums the Half-Life 2 basis weighted by its three channels.
fn basis_normal(w: [f32; 3]) -> [f32; 2] {
    const B: [[f32; 3]; 3] = [[0.816_497, 0.0, 0.577_35], [-0.408_248, std::f32::consts::FRAC_1_SQRT_2, 0.577_35], [-0.408_248, -std::f32::consts::FRAC_1_SQRT_2, 0.577_35]];
    let n: [f32; 3] = std::array::from_fn(|j| w[0] * B[0][j] + w[1] * B[1][j] + w[2] * B[2][j]);
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
    [n[0] / len, -n[1] / len]
}

/// Bilinear sample at a wrapping UV.
fn sample_wrap(img: &Image, u: f32, v: f32) -> [u8; 4] {
    // Bilinear with wrapping, as the game's tiling samplers filter
    let (w, h) = (img.width as usize, img.height as usize);
    let (fx, fy) = (u.rem_euclid(1.0) * w as f32 - 0.5, v.rem_euclid(1.0) * h as f32 - 0.5);
    let (x0, y0) = (fx.floor(), fy.floor());
    let (tx, ty) = (fx - x0, fy - y0);
    let wrap = |c: f32, n: usize| (c as isize).rem_euclid(n as isize) as usize;
    let (x0, x1, y0, y1) = (wrap(x0, w), wrap(x0 + 1.0, w), wrap(y0, h), wrap(y0 + 1.0, h));
    let px = |x: usize, y: usize| &img.rgba[(y * w + x) * 4..(y * w + x) * 4 + 4];
    let (a, b, c, d) = (px(x0, y0), px(x1, y0), px(x0, y1), px(x1, y1));
    std::array::from_fn(|k| {
        let top = f32::from(a[k]) + (f32::from(b[k]) - f32::from(a[k])) * tx;
        let bot = f32::from(c[k]) + (f32::from(d[k]) - f32::from(c[k])) * tx;
        (top + (bot - top) * ty).round() as u8
    })
}

/// The weight of a layer over the ones below it (TerrainPBRFillDeferred): with a height map the
/// vertex weight `v` is sharpened by the height `h`, `saturate(v - ((1 - h) - v) / blending)`.
pub fn layer_weight(v: f32, height: Option<f32>, blending: f32) -> f32 {
    match height {
        Some(h) => (v - ((1.0 - h) - v) / blending.max(1e-3)).clamp(0.0, 1.0),
        None => v,
    }
}

/// TerrainPBRFillDeferred's tint chain (per-layer quadrant tints and gradient tints): from neutral
/// (0.5 grey, alpha 1) towards each colour by its mask in turn, `t = lerp(t, c[i], m[i])`.
pub fn tint_chain(colors: &[[f32; 4]; 4], m: [f32; 4]) -> [f32; 4] {
    let mut t = [0.5, 0.5, 0.5, 1.0];
    for (c, m) in colors.iter().zip(m) {
        for j in 0..4 {
            t[j] += (c[j] - t[j]) * m;
        }
    }
    t
}

/// GT_BLUE_HEIGHT masks for [`tint_chain`] from the blue height `h`: `saturate(4h - i)`.
pub fn gradient_masks(h: f32) -> [f32; 4] {
    [0.0, 1.0, 2.0, 3.0].map(|i| (4.0 * h - i).clamp(0.0, 1.0))
}

/// The triangles of `scene`'s primitives whose model mesh passes `keep`, for [`bake_layers`].
pub fn layer_triangles(scene: &crate::scene::Scene, keep: impl Fn(usize) -> bool) -> Vec<[LayerVertex; 3]> {
    let corner = |i: u32| {
        let i = i as usize;
        LayerVertex {
            uv0: scene.uv0.get(i).copied().unwrap_or_default(),
            uv1: scene.uv1.get(i).copied().unwrap_or_default(),
            color: scene.colors.get(i).copied().unwrap_or_default(),
            position: scene.positions.get(i).copied().unwrap_or_default(),
            normal: scene.normals.get(i).copied().unwrap_or_default(),
            tangent: scene.tangents.get(i).copied().unwrap_or_default(),
        }
    };
    scene
        .primitives
        .iter()
        .filter(|p| keep(p.mesh))
        .flat_map(|p| p.indices.as_chunks::<3>().0.iter().map(|t| [corner(t[0]), corner(t[1]), corner(t[2])]))
        .collect()
}

/// VERTEX_AO: the shader writes the vertex AO byte (tangent.w, `LayerVertex::color[1]`) straight
/// into the G-buffer's occlusion (CharacterFill 3346C3, PBRDetail 9120B `mov o3.w, v4.w`). Bakes it
/// over UV0 into the metallic-roughness red channel (glTF occlusion, which like the game's AO only
/// darkens indirect light), multiplied with any baked AO; uncovered texels are dilated from covered
/// ones so filtering at UV seams does not bleed white. `tris` must be this material's triangles.
pub fn apply_vertex_ao(baked: &mut Baked, tris: &[[LayerVertex; 3]]) {
    if tris.is_empty() {
        return;
    }
    let mr = baked.metallic_roughness.get_or_insert_with(|| {
        let (w, h) = baked.base_color.as_ref().map_or((1024, 1024), |i| (i.width, i.height));
        let mut i = Image::new(w, h);
        let px = [255, to_u8(baked.roughness_factor), to_u8(baked.metallic_factor), 255];
        i.rgba.as_chunks_mut::<4>().0.fill(px);
        (baked.metallic_factor, baked.roughness_factor) = (1.0, 1.0);
        i
    });
    let (w, h) = (mr.width as usize, mr.height as usize);
    let mut ao = vec![-1.0f32; w * h];
    for t in tris {
        // shortcut: UV0 is taken as unique in 0..1 (wrapped by its first corner's tile); mirrored
        // or overlapping islands keep the last triangle drawn
        let base = [t[0].uv0[0].floor(), t[0].uv0[1].floor()];
        let p = t.map(|v| [(v.uv0[0] - base[0]) * w as f32 - 0.5, (v.uv0[1] - base[1]) * h as f32 - 0.5]);
        let a = t.map(|v| f32::from(v.color[1]) / 255.0);
        let d = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
        if d.abs() < 1e-12 {
            continue;
        }
        let lo = |k: usize| (p.iter().map(|q| q[k]).fold(f32::MAX, f32::min).floor().max(0.0)) as usize;
        let hi = |k: usize, n: usize| (p.iter().map(|q| q[k]).fold(f32::MIN, f32::max).ceil().max(0.0) as usize).min(n - 1);
        for y in lo(1)..=hi(1, h) {
            for x in lo(0)..=hi(0, w) {
                let (fx, fy) = (x as f32, y as f32);
                let b1 = ((fx - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (fy - p[0][1])) / d;
                let b2 = ((p[1][0] - p[0][0]) * (fy - p[0][1]) - (fx - p[0][0]) * (p[1][1] - p[0][1])) / d;
                let b0 = 1.0 - b1 - b2;
                if b0 >= -1e-4 && b1 >= -1e-4 && b2 >= -1e-4 {
                    ao[y * w + x] = (a[0] * b0 + a[1] * b1 + a[2] * b2).clamp(0.0, 1.0);
                }
            }
        }
    }
    for _ in 0..4 {
        let prev = ao.clone();
        for y in 0..h {
            for x in 0..w {
                if prev[y * w + x] >= 0.0 {
                    continue;
                }
                let n = [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)];
                let v: Vec<f32> = n.iter().filter(|&&(i, j)| i < w && j < h).map(|&(i, j)| prev[j * w + i]).filter(|&v| v >= 0.0).collect();
                if !v.is_empty() {
                    ao[y * w + x] = v.iter().sum::<f32>() / v.len() as f32;
                }
            }
        }
    }
    for (c, a) in mr.rgba.as_chunks_mut::<4>().0.iter_mut().zip(ao) {
        c[0] = to_u8((f32::from(c[0]) / 255.0 * if a < 0.0 { 1.0 } else { a }).powf(baked.ao_power));
    }
    baked.occlusion = true;
}

/// Bakes a LAYERS=X2/X3 material (tileable layers blended by vertex colour) into UV1 space,
/// rasterising the triangles that use it. None when the triangles cover no UV1 area.
pub fn bake_layers(
    plan: &Plan,
    packages: &mut TexturePackages,
    cache: &mut TextureCache,
    triangles: &[[LayerVertex; 3]],
    max: u32,
) -> Result<Option<LayerBake>> {
    let Some(l) = &plan.layers else {
        return Ok(None);
    };
    let max = max.clamp(1, 4096);
    // The largest layer texture as stored, before the cache shrinks it to the bake size
    let mut tex = 0u32;
    let mut load = |p: &Option<String>| -> Result<Option<Arc<Image>>> {
        p.as_deref()
            .map(|p| {
                let (img, size) = cache.get(packages, p, max)?;
                tex = tex.max(size);
                Ok(img)
            })
            .transpose()
    };
    let mut maps: [[Option<Arc<Image>>; 4]; 3] = Default::default();
    for (k, m) in maps.iter_mut().enumerate() {
        *m = [load(&l.diffuse[k])?, load(&l.pack[k])?, load(&l.normal[k])?, load(&l.height[k])?];
    }
    let gradient = match &l.gradient {
        Some(g) => load(&g.height)?.map(|h| (g, h)),
        None => None,
    };
    let splat = load(&l.splat)?;
    let macro_map = match &l.macro_normal {
        Some(m) => load(&Some(m.map.clone()))?.map(|i| (m, i)),
        None => None,
    };
    // The lowest layer with maps is the base (X2: green, X3: red), the others blend over it
    let black = match &l.black {
        Some((d, n, uv)) => Some((load(&Some(d.clone()))?.unwrap(), load(n)?, *uv)),
        None => None,
    };
    let first = (0..3).find(|&k| maps[k][0].is_some() || maps[k][1].is_some()).filter(|_| black.is_none());
    let decode_normal = |s: [u8; 4]| {
        let f = |j: usize| f32::from(s[j]) / 255.0;
        if l.basis_normals {
            basis_normal([f(0), f(1), f(2)])
        } else {
            [f(0) * 2.0 - 1.0, -(f(1) * 2.0 - 1.0)]
        }
    };
    let double = |t: [f32; 4]| [t[0] * 2.0, t[1] * 2.0, t[2] * 2.0, t[3]];
    let area = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
        ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() / 2.0
    };
    let a1: f32 = triangles.iter().map(|t| area(t[0].uv1, t[1].uv1, t[2].uv1)).sum();
    let a0: f32 = triangles.iter().map(|t| area(t[0].uv0, t[1].uv0, t[2].uv0)).sum();
    if a1 < 1e-6 {
        return Ok(None);
    }
    // Keep the layers' texel density: the UV1 image is as many texels as UV0 x the layer size spans
    let tex = if tex == 0 { 512.0 } else { tex as f32 };
    let tiling = l.uv_scale.iter().flatten().fold(1.0f32, |a, &b| a.max(b.abs()));
    let size = ((a0 / a1).sqrt() * tex * tiling).clamp(256.0, 4096.0) as u32;
    let size = size.next_power_of_two().min(max);
    let n = size as usize * size as usize;
    let mut base = vec![[0.0f32; 3]; n];
    let mut mr = vec![[0.0f32; 3]; n];
    let mut nrm = vec![[0.0f32; 2]; n];
    let mut covered = vec![false; n];
    let mut emis = vec![[0.0f32; 3]; n];
    let has_normal = maps.iter().any(|m| m[2].is_some()) || black.as_ref().is_some_and(|b| b.1.is_some()) || macro_map.is_some();
    for t in triangles {
        let p = t.map(|v| [v.uv1[0] * size as f32, v.uv1[1] * size as f32]);
        let d = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
        if d.abs() < 1e-12 {
            continue;
        }
        let lo = |k: usize| p.iter().map(|q| q[k]).fold(f32::MAX, f32::min).floor().max(0.0) as u32;
        let hi = |k: usize| (p.iter().map(|q| q[k]).fold(f32::MIN, f32::max).ceil() as u32).min(size);
        for y in lo(1)..hi(1) {
            for x in lo(0)..hi(0) {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let b1 = ((px - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (py - p[0][1])) / d;
                let b2 = ((p[1][0] - p[0][0]) * (py - p[0][1]) - (px - p[0][0]) * (p[1][1] - p[0][1])) / d;
                let b0 = 1.0 - b1 - b2;
                if b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4 {
                    continue;
                }
                let lerp = |f: &dyn Fn(&LayerVertex) -> f32| b0 * f(&t[0]) + b1 * f(&t[1]) + b2 * f(&t[2]);
                let uv = [lerp(&|v| v.uv0[0]), lerp(&|v| v.uv0[1])];
                let weights = [lerp(&|v| f32::from(v.color[0]) / 255.0), lerp(&|v| f32::from(v.color[1]) / 255.0), lerp(&|v| f32::from(v.color[2]) / 255.0)];
                let (mut c, mut m, mut nn) = ([0.5f32; 3], [0.0f32, l.default_roughness], [0.0f32; 2]);
                let mut ao = 1.0f32;
                let mut e = [0.0f32; 3];
                if let Some((d, n, s)) = &black {
                    let (u, v) = (uv[0] * s[0], uv[1] * s[1]);
                    c = sample_wrap(d, u, v).map(srgb_u8_to_linear)[..3].try_into().unwrap();
                    nn = n.as_ref().map_or(nn, |i| decode_normal(sample_wrap(i, u, v)));
                }
                let mut tint = l.tints.as_ref().map_or([1.0; 4], |t| double(t.black));
                let mut strength = 0.0f32;
                if l.lite {
                    let scale = |k: usize| if k == 3 { black.as_ref().map_or([1.0; 2], |b| b.2) } else { l.uv_scale[k] };
                    let n = [lerp(&|v| v.normal[0]), lerp(&|v| v.normal[1]), lerp(&|v| v.normal[2])];
                    // shortcut: model space stands in for world space (one bake per model), so level
                    // instances share their model's projection whatever their placement
                    let planes = l.tri_planar.then(|| {
                        tri_planar([lerp(&|v| v.position[0]), lerp(&|v| v.position[1]), lerp(&|v| v.position[2])], n)
                    });
                    let s = |i: &Arc<Image>, k: usize| {
                        let sc = scale(k);
                        let Some(planes) = &planes else { return sample_wrap(i, uv[0] * sc[0], uv[1] * sc[1]) };
                        let mut a = [0.0f32; 4];
                        for (q, w) in planes.iter().filter(|p| p.1 > 0.0) {
                            let p = sample_wrap(i, q[0] * sc[0], q[1] * sc[1]);
                            for j in 0..4 {
                                a[j] += f32::from(p[j]) * w;
                            }
                        }
                        a.map(|v| v.round().clamp(0.0, 255.0) as u8)
                    };
                    // Tri-planar normals sum per plane in world space, then go to tangent space
                    let tangent = [lerp(&|v| v.tangent[0]), lerp(&|v| v.tangent[1]), lerp(&|v| v.tangent[2])];
                    let sign = t[0].tangent[3];
                    let bitangent = [
                        (n[1] * tangent[2] - n[2] * tangent[1]) * sign,
                        (n[2] * tangent[0] - n[0] * tangent[2]) * sign,
                        (n[0] * tangent[1] - n[1] * tangent[0]) * sign,
                    ];
                    let normal_of = |i: &Arc<Image>, k: usize, p: [u8; 4]| match &planes {
                        Some(planes) => {
                            let sc = scale(k);
                            let xy = planes.map(|(q, _)| {
                                let p = sample_wrap(i, q[0] * sc[0], q[1] * sc[1]);
                                [f32::from(p[0]) / 255.0 * 2.0 - 1.0, f32::from(p[1]) / 255.0 * 2.0 - 1.0]
                            });
                            tri_planar_normal(xy, planes.map(|p| p.1), tangent, bitangent)
                        }
                        None => decode_normal(p),
                    };
                    // Layer 3 is black; its pack-two map and pack map
                    let maps_of = |k: usize| match k {
                        3 => black.as_ref().map(|b| (Some(&b.0), b.1.as_ref())).unwrap_or((None, None)),
                        k => (maps[k][0].as_ref(), maps[k][2].as_ref()),
                    };
                    let texels: [_; 4] = std::array::from_fn(|k| {
                        let (two, one) = maps_of(k);
                        two.map(|i| (s(i, k), one.map(|i| (s(i, k), normal_of(i, k, s(i, k))))))
                    });
                    let weights = splat.as_ref().map_or(weights, |i| {
                        let s = sample_wrap(i, lerp(&|v| v.uv1[0]), 1.0 - lerp(&|v| v.uv1[1]));
                        [0, 1, 2].map(|j| f32::from(s[j]) / 255.0)
                    });
                    let w = lite_weights(weights, texels.map(|t| t.map(|(_, p)| p.map_or(0.0, |p| f32::from(p.0[3]) / 255.0))), l.blending);
                    (c, m, nn) = ([0.0; 3], [0.0; 2], [0.0; 2]);
                    for (t, w) in texels.iter().zip(w) {
                        let Some((two, one)) = t else { continue };
                        for j in 0..3 {
                            c[j] += srgb_u8_to_linear(two[j]) * w;
                        }
                        m[1] += f32::from(two[3]) / 255.0 * w;
                        if let Some((p, n)) = one {
                            let metal = f32::from(p[2]) / 255.0;
                            m[0] += if plan.specular_workflow { metal_from_specular(metal) } else { metal } * w;
                            nn[0] += n[0] * w;
                            nn[1] += n[1] * w;
                        }
                    }
                    // TERRAIN_MACRO (perm 48009): n.xy = layers.xy * MacroStrength.y + macro.xy *
                    // dot(MacroChannelStrength, weights); its alpha is AO, not colour
                    if let Some((mn, i)) = &macro_map {
                        let at = if mn.uv1 { [lerp(&|v| v.uv1[0]), lerp(&|v| v.uv1[1])] } else { uv };
                        let s = sample_wrap(i, at[0] * mn.scale[0], at[1] * mn.scale[1]);
                        let k: f32 = (0..4).map(|j| mn.channel[j] * w[j]).sum();
                        let mx = [f32::from(s[0]) / 255.0 * 2.0 - 1.0, -(f32::from(s[1]) / 255.0 * 2.0 - 1.0)];
                        nn = std::array::from_fn(|j| nn[j] * mn.strength[1] + mx[j] * k);
                        // AO from the macro alpha (t8.xywz -> z): mad_sat cb0[9].w (MacroStrength.w), a - 1, 1
                        ao = (mn.strength[3] * (f32::from(s[3]) / 255.0 - 1.0) + 1.0).clamp(0.0, 1.0);
                    }
                    // VERTEX_AO (perm 48029 vs 48009: `mul r0.x, r0.x, v1.w`): the VS's o1.w is
                    // floor(((|position.w| >> 1) & 0x7F) * 2.007874) / 255, from the colour's A byte
                    if plan.vertex_ao {
                        ao *= lerp(&|v| lite_vertex_ao(v.color[3]));
                    }
                }
                // UP_BLEND_BIAS (PS perm 102400849): u = sat(world-y of the base normal, lerped from
                // flat by UpBlend.w, + UpBlend.x) ^ UpBlend.y; blue weight = sat(u * UpBlend.z + blue)
                let mut weights = weights;
                if let (Some(ub), Some(f)) = (l.up_blend, first) {
                    let (u, v) = (uv[0] * l.uv_scale[f][0], uv[1] * l.uv_scale[f][1]);
                    let nm = maps[f][2].as_ref().map_or([0.0; 2], |i| decode_normal(sample_wrap(i, u, v)));
                    let k = ub[3].clamp(0.0, 1.0);
                    let tn = [nm[0] * k, nm[1] * k, 1.0 + ((1.0 - nm[0] * nm[0] - nm[1] * nm[1]).max(0.0).sqrt() - 1.0) * k];
                    let up = lerp(&|v| v.tangent[1]) * tn[0] + lerp(&|v| bitangent_y(v)) * tn[1] + lerp(&|v| v.normal[1]) * tn[2];
                    weights[2] = up_blend(up, ub, weights[2]);
                }
                for k in (0..3).filter(|_| !l.lite) {
                    let [diffuse, pack, normal, height] = &maps[k];
                    if diffuse.is_none() && pack.is_none() {
                        continue;
                    }
                    let (u, v) = (uv[0] * l.uv_scale[k][0], uv[1] * l.uv_scale[k][1]);
                    let h = height.as_ref().map(|i| (l.inverted[k] - f32::from(sample_wrap(i, u, v)[0]) / 255.0).abs());
                    let w = if Some(k) == first { 1.0 } else { layer_weight(weights[k], h, l.blending[k]) };
                    if w <= 0.0 {
                        continue;
                    }
                    // EMISSIVE_MAP_GREEN/BLUE (perms A034002EB, 102000079): height-map alpha x tint x
                    // weight x atten, added after the vertex AO (`mad o2.xyz, lit, v1.w, emissive`)
                    if let (Some((tc, at, cov, inv)), Some(hm)) = (l.emissive[k], height.as_ref()) {
                        let s = f32::from(sample_wrap(hm, u, v)[3]) / 255.0 * terrain_emissive(w, cov, inv) * at;
                        e = std::array::from_fn(|j| e[j] + tc[j] * s);
                    }
                    let pk = pack.as_ref().map(|i| sample_wrap(i, u, v));
                    let col = match (diffuse, pk) {
                        (Some(i), _) => {
                            let s = sample_wrap(i, u, v);
                            [0, 1, 2].map(|j| srgb_u8_to_linear(s[j]))
                        }
                        (None, Some(s)) => [srgb_u8_to_linear(s[1]); 3],
                        _ => [0.5; 3],
                    };
                    let (metal, rough) = pk.map_or((0.0, l.default_roughness), |s| {
                        let r = f32::from(s[0]) / 255.0;
                        (if plan.specular_workflow { metal_from_specular(r) } else { r }, f32::from(s[2]) / 255.0)
                    });
                    let nk = normal.as_ref().map_or([0.0, 0.0], |i| decode_normal(sample_wrap(i, u, v)));
                    // DROP_SHADOW_UNDER_GREEN/BLUE (perms A034010E9, 32B35420E9): what lies beneath
                    // is multiplied by lerp(1, colour, sat(w * strength)) before this layer goes over it
                    if let (Some((dc, ds)), false) = (l.drop_shadow[k], Some(k) == first) {
                        c = drop_shadow(c, dc, ds, w);
                    }
                    for j in 0..3 {
                        c[j] += (col[j] - c[j]) * w;
                    }
                    m[0] += (metal - m[0]) * w;
                    m[1] += (rough - m[1]) * w;
                    if let Some(lt) = &l.tints {
                        let masks = match pack {
                            // The four tint masks sit in the pack alpha's UV quadrants
                            Some(i) if lt.quadrants => [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)].map(|(ox, oy)| {
                                f32::from(sample_wrap(i, u.rem_euclid(1.0) * 0.5 + ox, v.rem_euclid(1.0) * 0.5 + oy)[3]) / 255.0
                            }),
                            _ if lt.quadrants => [0.0; 4],
                            _ => [1.0, 0.0, 0.0, 0.0],
                        };
                        // TINT_CHANNELS X3 lerps cb14 -> red tint by vertex R; maps keep red at full weight
                        let wt = if !lt.quadrants && k == 0 { weights[0] } else { w };
                        let tk = double(tint_chain(&lt.colors[k], masks));
                        for j in 0..4 {
                            tint[j] += (tk[j] - tint[j]) * wt;
                        }
                    }
                    if let Some((g, _)) = gradient {
                        strength += (g.strength[k] - strength) * w;
                    }
                    nn[0] += (nk[0] - nn[0]) * w;
                    nn[1] += (nk[1] - nn[1]) * w;
                }
                c = [0, 1, 2].map(|j| c[j] * tint[j]);
                m[1] = m[1].max(0.04);
                if l.tints.as_ref().is_some_and(|t| t.roughness) {
                    m[1] = (m[1] * tint[3]).clamp(0.0, 1.0);
                }
                if let Some((g, hm)) = &gradient {
                    // shortcut: the pivot and mesh-scale terms of the gradient UV are per instance, left out
                    let h = f32::from(sample_wrap(hm, uv[0] * g.uv_scale[0], uv[1] * g.uv_scale[1])[0]) / 255.0;
                    let gt = tint_chain(&g.colors, gradient_masks(h));
                    c = [0, 1, 2].map(|j| c[j] * (1.0 + strength * (2.0 * gt[j] - 1.0)).max(0.0));
                    m[1] = (m[1] * gt[3]).clamp(0.0, 1.0);
                }
                if let Some(a) = l.vertex_ao_alpha {
                    let v = lerp(&|v| terrain_vertex_ao(v.color, a));
                    c = c.map(|x| x * v);
                }
                let i = y as usize * size as usize + x as usize;
                (base[i], mr[i], nrm[i], covered[i], emis[i]) = (c, [m[0], m[1], ao], nn, true, e);
            }
        }
    }
    // Grow the islands a few texels so filtering at their edges does not pick up the background
    for _ in 0..4 {
        let was = covered.clone();
        for y in 0..size as usize {
            for x in 0..size as usize {
                let i = y * size as usize + x;
                if was[i] {
                    continue;
                }
                let near = [(x > 0).then(|| i - 1), (x + 1 < size as usize).then(|| i + 1), (y > 0).then(|| i - size as usize), (y + 1 < size as usize).then(|| i + size as usize)];
                if let Some(j) = near.into_iter().flatten().find(|&j| was[j]) {
                    (base[i], mr[i], nrm[i], covered[i], emis[i]) = (base[j], mr[j], nrm[j], true, emis[j]);
                }
            }
        }
    }
    let mut out = (Image::new(size, size), Image::new(size, size), Image::new(size, size));
    for (i, ((c, m), nn)) in base.iter().zip(&mr).zip(&nrm).enumerate() {
        let (x, y) = ((i % size as usize) as u32, (i / size as usize) as u32);
        let c = c.map(|v| to_u8(linear_to_srgb(v)));
        out.0.put(x, y, [c[0], c[1], c[2], 255]);
        out.1.put(x, y, [to_u8(m[2]), to_u8(m[1]), to_u8(m[0]), 255]);
        let z = (1.0 - nn[0] * nn[0] - nn[1] * nn[1]).max(0.0).sqrt();
        out.2.put(x, y, [to_u8(nn[0] * 0.5 + 0.5), to_u8(nn[1] * 0.5 + 0.5), to_u8(z * 0.5 + 0.5), 255]);
    }
    Ok(Some(LayerBake {
        base_color: out.0,
        metallic_roughness: out.1,
        normal: has_normal.then_some(out.2),
        occlusion: macro_map.as_ref().is_some_and(|(mn, _)| mn.strength[3] != 0.0) || (l.lite && plan.vertex_ao),
        // Layers that never glow here (height alpha 0 under every texel) write no image
        emissive: emis.iter().flatten().any(|&v| v > 0.0).then(|| {
            let peak = emis.iter().flatten().fold(1.0f32, |a, &b| a.max(b));
            let mut img = Image::new(size, size);
            for (i, e) in emis.iter().enumerate() {
                let e = e.map(|v| to_u8(linear_to_srgb((v / peak).clamp(0.0, 1.0))));
                img.put((i % size as usize) as u32, (i / size as usize) as u32, [e[0], e[1], e[2], 255]);
            }
            (img, peak)
        }),
    }))
}

/// An 8-bit RGBA image.
#[derive(Clone)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Image {
    pub fn from_texture(t: &Texture) -> Result<Self> {
        let rgba = t.to_rgba()?;
        ensure!(
            rgba.len() == t.width as usize * t.height as usize * 4,
            "decoded texture has the wrong size"
        );
        Ok(Image {
            width: t.width,
            height: t.height,
            rgba,
        })
    }

    pub fn new(width: u32, height: u32) -> Self {
        Image {
            width,
            height,
            rgba: vec![0; width as usize * height as usize * 4],
        }
    }

    /// Nearest-neighbour sample at pixel (x, y) of a `w` x `h` grid.
    fn sample(&self, x: u32, y: u32, w: u32, h: u32) -> [u8; 4] {
        let sx = (u64::from(x) * u64::from(self.width) / u64::from(w)) as usize;
        let sy = (u64::from(y) * u64::from(self.height) / u64::from(h)) as usize;
        let i = (sy * self.width as usize + sx) * 4;
        self.rgba[i..i + 4].try_into().unwrap()
    }

    fn put(&mut self, x: u32, y: u32, px: [u8; 4]) {
        let i = (y as usize * self.width as usize + x as usize) * 4;
        self.rgba[i..i + 4].copy_from_slice(&px);
    }

    pub fn to_png(&self) -> Result<Vec<u8>> {
        crate::texture::encode_png(self.width, self.height, &self.rgba)
    }

    /// Writes `<name>.jpg` when `model --jpeg` is set and the image is opaque and not a normal map
    /// (JPEG blocks bend normals), else `<name>.png`; returns the file name.
    pub fn write(&self, dir: &std::path::Path, name: &str) -> Result<String> {
        let quality = JPEG_QUALITY.load(std::sync::atomic::Ordering::Relaxed);
        let jpeg = quality > 0 && !name.ends_with("normal") && self.rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255);
        let (file, bytes) = if jpeg {
            // Packed channels (occlusion, roughness, metalness) keep full chroma resolution
            let full = name.ends_with("metal_rough");
            (format!("{name}.jpg"), encode_jpeg(self, quality, full)?)
        } else {
            (format!("{name}.png"), self.to_png()?)
        };
        std::fs::write(dir.join(&file), bytes)?;
        // A later bake of the same name may switch format (an effect adds alpha): drop the stale twin
        let twin = if jpeg { format!("{name}.png") } else { format!("{name}.jpg") };
        let _ = std::fs::remove_file(dir.join(twin));
        Ok(file)
    }
}

/// `model --jpeg <quality>`: 0 (the default) writes every baked texture as PNG.
pub static JPEG_QUALITY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn encode_jpeg(img: &Image, quality: u8, full_chroma: bool) -> Result<Vec<u8>> {
    let (w, h) = (u16::try_from(img.width)?, u16::try_from(img.height)?);
    let mut out = Vec::new();
    let mut enc = jpeg_encoder::Encoder::new(&mut out, quality);
    if full_chroma {
        enc.set_sampling_factor(jpeg_encoder::SamplingFactor::R_4_4_4);
    }
    enc.encode(&img.rgba, w, h, jpeg_encoder::ColorType::Rgba)?;
    Ok(out)
}

pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// [`srgb_to_linear`] of `v / 255`, from a table filled once by that function, so the result is
/// the same bits: for the pixels of 8-bit images, where the same 256 inputs come back.
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    static TABLE: std::sync::LazyLock<[f32; 256]> =
        std::sync::LazyLock::new(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)));
    TABLE[usize::from(v)]
}

pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The tint multiplier the game's fill shaders build from the four mask
/// weights and `PS:TintColor0..3` (linear): start at `base` (`PS:BaseTintColor`, 0.5 by default), lerp towards each
/// colour by its mask in turn (0, 1, 2, 3), double, and keep the vector's
/// length at 0.04 or more. A tint colour of 0.5 therefore means "unchanged".
pub fn layered_tint(mask: [u8; 4], base: [f32; 3], tints: &[[f32; 3]; 4]) -> [f32; 3] {
    let mut t = base;
    for (i, tint) in tints.iter().enumerate() {
        let w = f32::from(mask[i]) / 255.0;
        for k in 0..3 {
            t[k] += (tint[k] - t[k]) * w;
        }
    }
    let v = t.map(|c| 2.0 * c + 1e-4);
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|c| c / len * len.max(0.04))
}

/// The four tint layer weights at pixel (x, y) of a `w` x `h` output.
pub fn mask_at(mask: &Image, layout: MaskLayout, x: u32, y: u32, w: u32, h: u32) -> [u8; 4] {
    match layout {
        MaskLayout::Channels => mask.sample(x, y, w, h),
        MaskLayout::Alpha => [mask.sample(x, y, w, h)[3], 0, 0, 0],
        MaskLayout::PackAlphaQuadrants => {
            let (hw, hh) = ((mask.width / 2).max(1), (mask.height / 2).max(1));
            let qx = (u64::from(x) * u64::from(hw) / u64::from(w)) as u32;
            let qy = (u64::from(y) * u64::from(hh) / u64::from(h)) as u32;
            std::array::from_fn(|c| {
                let (ox, oy) = ((c as u32 % 2) * hw, (c as u32 / 2) * hh);
                let (sx, sy) = (
                    (ox + qx).min(mask.width - 1),
                    (oy + qy).min(mask.height - 1),
                );
                mask.rgba[(sy as usize * mask.width as usize + sx as usize) * 4 + 3]
            })
        }
    }
}

/// The game's emission fade: `smoothstep(sat(10 * (1.1 * cutoff - v)))`; 1 for every map value when `cutoff` is 1.
pub fn emissive_fade(v: f32, cutoff: f32) -> f32 {
    let t = (10.0 * (1.1 * cutoff - v)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The linear emission of one texel of an emissive map, before it is sRGB encoded.
///
/// A single-channel map (`EMISSIVE_COMPRESSION=EC_COMPONENT`, red channel) is squared, as the fill
/// shaders do, and then scaled by the tint (a lerp from `lo` to `hi` by the squared value for
/// multi-tint materials) and the fade. An RGB map (`EC_RGB`) is used as stored: the notes on the
/// decoded shaders cover only the squared single-channel form, and whether the game squares, or
/// sRGB-decodes (its `EmissiveMap` texture type has no `ColorSpace`, unlike the linear
/// `RoughnessMap`), an RGB map is not in the data, so nothing is assumed for it.
pub fn emissive_texel(
    px: [u8; 4],
    single: bool,
    multi_tint: bool,
    lo: [f32; 3],
    hi: [f32; 3],
    cutoff: f32,
) -> [f32; 3] {
    let e = f32::from(px[0]) / 255.0;
    if single {
        let s = e * e;
        if multi_tint {
            // lerp(Lo, Hi, s) times s
            [0, 1, 2].map(|k| s * (lo[k] + (hi[k] - lo[k]) * s))
        } else {
            let g = emissive_fade(s, cutoff);
            [0, 1, 2].map(|k| s * hi[k] * g)
        }
    } else {
        let g = emissive_fade(f32::from(px[1]) / 255.0, cutoff);
        [0, 1, 2].map(|k| f32::from(px[k]) / 255.0 * hi[k] * g)
    }
}

/// The linear emission (before `EmissiveMapAtten`) of one CharacterFillDeferred texel of red value
/// `r`, as pixel shader permutations 3624F and 362CF compute it: `s = r²`; with `EMISSIVE_MASK`
/// (`mask` = (green value, EmissiveMaskBlend)) the intensity is `s × lerp(1, g, b)` and the colour
/// key `lerp(g, s, b)`. The colour is lerp(Lo, Hi, lerp(1, key, Lo.w)), then pushed along its chroma
/// by 1.5 × the gap between its saturation and the lerped saturations of Lo and Hi.
pub fn char_emissive_texel(r: f32, mask: Option<(f32, f32)>, lo: [f32; 3], lo_w: f32, hi: [f32; 3]) -> [f32; 3] {
    let s = r * r;
    let (i, key) = match mask {
        Some((g, b)) => {
            let b = b.clamp(0.0, 1.0);
            (s * (1.0 + (g - 1.0) * b), g + (s - g) * b)
        }
        None => (s, s),
    };
    let k = 1.0 + (key - 1.0) * lo_w;
    let sat = |c: [f32; 3]| {
        let (mn, mx) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
        (mx - mn) / mx
    };
    let c: [f32; 3] = std::array::from_fn(|j| lo[j] + (hi[j] - lo[j]) * k + if j == 0 { 1e-6 } else { 0.0 });
    let (sl, sh) = (sat(lo.map(|v| v + 1e-12)), sat(hi.map(|v| v + 1e-12)));
    let gap = (sl + (sh - sl) * k - sat(c)).abs();
    let d = [2.0 * c[0] - c[1] - c[2], 2.0 * c[1] - c[0] - c[2], 2.0 * c[2] - c[0] - c[1]];
    let norm = |v: [f32; 3]| {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
        v.map(|x| x / l)
    };
    let (d, cn) = (norm(d), norm(c));
    let f = gap * (d[0] * cn[0] + d[1] * cn[1] + d[2] * cn[2]) * (c[0] + c[1] + c[2]) * 1.5;
    std::array::from_fn(|j| (c[j] + d[j] * f).clamp(0.0, 1.0) * i)
}

/// Linear colour of a HAIR_DETAILS texel (HairFillDeferred 180C8001): `p` is the raw diffuse map
/// (depth, AO, roots, opacity), `d` HairDetailsParams. The shader doubles the tint and darkens it by
/// lerp(1, depth, d.x) × lerp(1, roots, d.z); AO goes to its occlusion output, not the albedo.
pub fn hair_details_texel(p: [f32; 4], d: [f32; 4], hair: [f32; 3], t: [f32; 3]) -> [f32; 3] {
    let f = (1.0 + (p[0] - 1.0) * d[0]) * (1.0 + (p[2] - 1.0) * d[2]);
    std::array::from_fn(|k| (2.0 * hair[k] * t[k] * f).min(1.0))
}

/// Linear albedo of a HEMO_MELANIN texel (SkinDetailFillDeferred 12401) from the raw HemoMap
/// `m` (haemoglobin, melanin, veins), with no cavity (specular map alpha 0): each pigment's colour is
/// raised to d = 1 - 2^(-1.137504 a²) of its amount a; albedo = 0.5 lerp(dM, product × SkinToneColor,
/// 1 - dH dM).
pub fn hemo_texel(h: &crate::material::Hemo, m: [f32; 3]) -> [f32; 3] {
    let d = |a: f32| 1.0 - (-1.137504 * a.max(0.001).powi(2)).exp2();
    let dh = d((h.hemo_cavity + m[0]) * h.hemo_amount);
    let v = (m[2] * h.veins[3]).clamp(0.0, 1.0);
    let x = ((1.0 - m[1]) * 1.111111).clamp(0.0, 1.0);
    let yy = ((0.1 - m[1]) * 10.0).clamp(0.0, 1.0);
    let dm = d(0.9 * x + yy * (2.0 - 0.9 * x) + h.mel_amount);
    let c: [f32; 3] = std::array::from_fn(|k| {
        let ch = h.hemo_color[k].max(1e-6).powf(dh);
        (ch + (h.veins[k] - ch) * v) * h.mel_color[k].max(1e-6).powf(dm) * h.tone[k]
    });
    let w = 1.0 - dh * dm;
    c.map(|ck| (0.5 * (dm + w * (ck - dm))).clamp(0.0, 1.0))
}

/// Linear albedo of an EYE_TINT texel (EyeFillDeferred 18361) at UV `uv` with linear diffuse `dif`:
/// fall = 1 - min(|uv - 0.5| / IrisRadius, 1)², m = min(10 fall, 1),
/// k = saturate(0.5 dif.g + 1 - 1.5 fall)^1.5 × m, albedo = 2 lerp(lerp(0.5, outer, m), inner, k) ×
/// dif × (1 - specular). Heterochromia (vertex colour) and the view-dependent parallax are left out.
pub fn eye_texel(e: &crate::material::EyeTint, uv: [f32; 2], dif: [f32; 3]) -> [f32; 3] {
    let r = ((uv[0] - 0.5).powi(2) + (uv[1] - 0.5).powi(2)).sqrt();
    let fall = 1.0 - (r / e.iris_radius.max(1e-4)).min(1.0).powi(2);
    let m = (10.0 * fall).min(1.0);
    let k = (0.5 * dif[1] + 1.0 - 1.5 * fall).clamp(0.0, 1.0).powf(1.5) * m;
    std::array::from_fn(|i| {
        let a = 0.5 + (e.outer[i] - 0.5) * m;
        (2.0 * (a + (e.inner[i] - a) * k) * dif[i] * (1.0 - e.specular[i])).clamp(0.0, 1.0)
    })
}

/// Metalness from a specular level (sRGB 0..1): dielectrics sit near 4 % reflectance.
pub fn metal_from_specular(spec: f32) -> f32 {
    ((srgb_to_linear(spec) - 0.04) / 0.96).clamp(0.0, 1.0)
}

/// Converts a DirectX-style normal map pixel (green down) to glTF's convention.
pub fn convert_normal(px: [u8; 4]) -> [u8; 4] {
    let x = f32::from(px[0]) / 255.0 * 2.0 - 1.0;
    let y = -(f32::from(px[1]) / 255.0 * 2.0 - 1.0);
    let z = (1.0 - x * x - y * y).max(0.0).sqrt();
    [px[0], 255 - px[1], to_u8(z * 0.5 + 0.5), 255]
}

/// glTF material inputs: images plus the factors they are multiplied by.
pub struct Baked {
    pub base_color: Option<Image>,
    /// Linear RGBA, as glTF's baseColorFactor.
    pub base_color_factor: [f32; 4],
    pub metallic_roughness: Option<Image>,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub normal: Option<Image>,
    pub emissive: Option<Image>,
    pub emissive_factor: [f32; 3],
    /// `KHR_materials_emissive_strength`: `PS:EmissiveMapAtten`.
    pub emissive_strength: f32,
    /// Base colour alpha is coverage: write alphaMode MASK.
    pub alpha_cutoff: Option<f32>,
    /// The metallic-roughness image holds occlusion in its red channel.
    pub occlusion: bool,
    /// Occlusion is raised to this power once vertex AO is in (hair: PS:AOPower, cb61.x).
    pub ao_power: f32,
}

/// Halves an image until its longer side is at most `max`, or a side is 1 pixel (a box filter
/// over 2x2 blocks; an odd last row or column is dropped). Offsets are computed in `usize`, so an
/// image of more than 2^30 pixels is read where it is.
pub fn shrink(img: Image, max: u32) -> Image {
    let mut cur = img;
    while cur.width.max(cur.height) > max && cur.width > 1 && cur.height > 1 {
        let (w, h) = (cur.width as usize / 2, cur.height as usize / 2);
        let width = cur.width as usize;
        let mut out = Image::new(w as u32, h as u32);
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0u32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let i = ((2 * y + dy) * width + 2 * x + dx) * 4;
                    for (a, &v) in acc.iter_mut().zip(&cur.rgba[i..i + 4]) {
                        *a += u32::from(v);
                    }
                }
                let o = (y * w + x) * 4;
                for (dst, a) in out.rgba[o..o + 4].iter_mut().zip(acc) {
                    *dst = ((a + 2) / 4) as u8;
                }
            }
        }
        cur = out;
    }
    cur
}

/// Loads each texture once and shares it: one pack map often gives the albedo, the tint mask, the
/// roughness and the metalness. Only the callers that change pixels take a copy.
struct Loader<'a> {
    packages: &'a mut TexturePackages,
    cache: &'a mut TextureCache,
    max: u32,
}

impl Loader<'_> {
    fn get(&mut self, path: &str) -> Result<Arc<Image>> {
        Ok(self.cache.get(self.packages, path, self.max)?.0)
    }

    /// A copy of a texture's pixels to change.
    fn get_owned(&mut self, path: &str) -> Result<Image> {
        Ok(Image::clone(&*self.get(path)?))
    }

    fn source(&mut self, s: &Source) -> Result<Option<Arc<Image>>> {
        match s {
            Source::Channel(p, _) | Source::Rgb(p) => self.get(p).map(Some),
            Source::Constant(_) => Ok(None),
        }
    }
}

fn read(src: &Source, img: Option<&Image>, x: u32, y: u32, w: u32, h: u32) -> f32 {
    match (src, img) {
        (Source::Channel(_, c), Some(i)) => f32::from(i.sample(x, y, w, h)[*c]) / 255.0,
        (Source::Rgb(_), Some(i)) => f32::from(i.sample(x, y, w, h)[0]) / 255.0,
        (Source::Constant(v), _) => *v,
        _ => 0.0,
    }
}

fn largest<'a>(images: impl IntoIterator<Item = Option<&'a Image>>) -> Option<(u32, u32)> {
    images
        .into_iter()
        .flatten()
        .map(|i| (i.width, i.height))
        .max_by_key(|&(w, h)| u64::from(w) * u64::from(h))
}

pub fn bake(plan: &Plan, packages: &mut TexturePackages, cache: &mut TextureCache, max: u32) -> Result<Baked> {
    let mut loader = Loader { packages, cache, max };

    // Base colour and metallic-roughness
    let albedo = loader.source(&plan.albedo)?;
    let x4 = match (&plan.char_x4, &plan.pbr_detail) {
        (Some(x), _) => Some(bake_char_x4(plan, x, &mut loader)?),
        (None, Some(d)) => Some(bake_pbr_detail(plan, d, &mut loader)?),
        (None, None) => match &plan.planet {
            Some(p) => Some(bake_planet(p, &mut loader)?),
            None => None,
        },
    };
    let tint = match &plan.tint {
        Some(t) if x4.is_none() => Some((
            loader.get(&t.mask)?,
            t.layout,
            t.colors.map(|c| [c[0], c[1], c[2]]),
            t.base,
        )),
        _ => None,
    };
    let lut_tint = match &plan.lut_tint {
        Some(l) => Some((l, loader.get(&l.mask)?, loader.get(&l.lut)?)),
        None => None,
    };
    let rough_img = loader.source(&plan.roughness)?;
    let metal_img = loader.source(&plan.metalness)?;
    let metal_at = |x: u32, y: u32, w: u32, h: u32| -> f32 {
        let v = read(&plan.metalness, metal_img.as_deref(), x, y, w, h);
        if plan.specular_workflow && !matches!(plan.metalness, Source::Constant(_)) {
            metal_from_specular(v)
        } else {
            v
        }
    };
    let diffuse_lin = [
        plan.diffuse_color[0],
        plan.diffuse_color[1],
        plan.diffuse_color[2],
    ];
    // In the specular workflow metals take their colour from the specular map
    let spec_tints_base = plan.specular_workflow && metal_img.is_some();
    let base_inputs = [
        albedo.as_deref(),
        tint.as_ref().map(|t| &*t.0),
        if spec_tints_base {
            metal_img.as_deref()
        } else {
            None
        },
    ];
    let (base_color, base_color_factor) = match largest(base_inputs) {
        // The colour constants are linear, like glTF's factor
        None => (None, [diffuse_lin[0], diffuse_lin[1], diffuse_lin[2], 1.0]),
        Some((w, h)) => {
            let mut out = Image::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let a_lin = match (&plan.albedo, albedo.as_deref()) {
                        (Source::Rgb(_), Some(i)) => {
                            let p = i.sample(x, y, w, h);
                            [0, 1, 2].map(|k| srgb_u8_to_linear(p[k]))
                        }
                        (Source::Channel(_, c), Some(i)) => {
                            [srgb_u8_to_linear(i.sample(x, y, w, h)[*c]); 3]
                        }
                        _ => diffuse_lin,
                    };
                    let t = tint
                        .as_ref()
                        .map_or([1.0; 3], |(mask, layout, colors, base)| {
                            layered_tint(mask_at(mask, *layout, x, y, w, h), *base, colors)
                        });
                    let mut c_lin = [0, 1, 2].map(|k| a_lin[k] * t[k]);
                    if let (Some(([su, sv], k)), Some(i)) = (plan.detail_diffuse, albedo.as_deref()) {
                        let (u, v) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
                        let d = 2.0 * f32::from(sample_wrap(i, u * su, v * sv)[3]) / 255.0 * k;
                        c_lin = c_lin.map(|c| c * d);
                    }
                    let mut alpha = 255;
                    if let (Some(_), Source::Rgb(_), Some(i)) = (plan.alpha_cutoff, &plan.albedo, albedo.as_deref()) {
                        // AlphaTest: the shader discards where DiffuseMap alpha < AlphaTestValue (PBRFill 1020AC0811)
                        alpha = i.sample(x, y, w, h)[3];
                    }
                    if let (Some(d), Some(i)) = (plan.hair_details, albedo.as_deref()) {
                        // HAIR_DETAILS: the diffuse map is depth, AO, roots, opacity
                        let p = i.sample(x, y, w, h).map(|v| f32::from(v) / 255.0);
                        let h = plan.hair_tint.unwrap_or([0.5; 3]);
                        alpha = to_u8(p[3] * d[3]);
                        c_lin = hair_details_texel(p, d, h, t);
                    } else if let Some(h) = plan.hair_tint {
                        // strands are white on black: luminance is coverage; tint 0.5 = unchanged
                        let l = (a_lin[0] + a_lin[1] + a_lin[2]) / 3.0;
                        alpha = to_u8(linear_to_srgb(l) * 1.5);
                        c_lin = [0, 1, 2].map(|k| (2.0 * h[k] * t[k]).min(1.0));
                    }
                    if let Some(e) = &plan.eye_tint {
                        let uv = [(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32];
                        c_lin = eye_texel(e, uv, a_lin);
                    }
                    if let Some((l, mask, lut)) = &lut_tint {
                        let m = mask.sample(x, y, w, h).map(|v| f32::from(v) / 255.0);
                        let u = ((m[0] - 0.5) * l.spread + l.center).clamp(0.0, 1.0);
                        let s = m[1] * l.strength;
                        let c = sample_wrap(lut, u.min(0.999), 0.0);
                        c_lin = std::array::from_fn(|k| c_lin[k] * 2.0 * (0.5 + s * (srgb_u8_to_linear(c[k]) - 0.5)));
                    }
                    if let Some(hm) = &plan.hemo {
                        // HemoMap is data: undo the sRGB decode that gave a_lin
                        c_lin = hemo_texel(hm, a_lin.map(linear_to_srgb));
                    }
                    if spec_tints_base {
                        let s =
                            srgb_to_linear(read(&plan.metalness, metal_img.as_deref(), x, y, w, h));
                        let m = metal_at(x, y, w, h);
                        for k in 0..3 {
                            c_lin[k] += (s * t[k] - c_lin[k]) * m;
                        }
                    }
                    let c = c_lin.map(|v| to_u8(linear_to_srgb(v)));
                    out.put(x, y, [c[0], c[1], c[2], alpha]);
                }
            }
            let k = plan.albedo_scale;
            (Some(out), [k[0], k[1], k[2], 1.0])
        }
    };

    let (metallic_roughness, metallic_factor, roughness_factor) =
        match largest([rough_img.as_deref(), metal_img.as_deref()]) {
            None => (
                None,
                read(&plan.metalness, None, 0, 0, 1, 1),
                read(&plan.roughness, None, 0, 0, 1, 1),
            ),
            Some((w, h)) => {
                let mut out = Image::new(w, h);
                for y in 0..h {
                    for x in 0..w {
                        let r = read(&plan.roughness, rough_img.as_deref(), x, y, w, h);
                        out.put(x, y, [255, to_u8(r), to_u8(metal_at(x, y, w, h)), 255]);
                    }
                }
                (Some(out), 1.0, 1.0)
            }
        };

    // Normal
    let normal = match &plan.normal {
        Some(p) => {
            let mut img = loader.get_owned(p)?;
            for px in img.rgba.as_chunks_mut::<4>().0 {
                *px = convert_normal(*px);
            }
            Some(img)
        }
        None => None,
    };

    // Emissive
    let (emissive, emissive_factor, emissive_strength) = match &plan.emissive {
        Some((p, single, hi)) => {
            let mut img = loader.get_owned(p)?;
            let (lo, cutoff) = (plan.emissive_lo, plan.emissive_cutoff);
            let src = plan.char_emission.and_then(|c| c.mask).map(|_| img.clone());
            let w = img.width as usize;
            for (i, px) in img.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let out = match plan.char_emission {
                    Some(c) => {
                        let m = c.mask.zip(src.as_ref()).map(|((z, b), src)| {
                            let (u, v) = (((i % w) as f32 + 0.5) / w as f32, ((i / w) as f32 + 0.5) / src.height as f32);
                            (f32::from(sample_wrap(src, u * z, v * z)[1]) / 255.0, b)
                        });
                        char_emissive_texel(f32::from(px[0]) / 255.0, m, lo, c.lo_w, *hi)
                    }
                    None => emissive_texel(*px, *single, plan.multi_tint_emission, lo, *hi, cutoff),
                };
                *px = [
                    to_u8(linear_to_srgb(out[0].clamp(0.0, 1.0))),
                    to_u8(linear_to_srgb(out[1].clamp(0.0, 1.0))),
                    to_u8(linear_to_srgb(out[2].clamp(0.0, 1.0))),
                    255,
                ];
            }
            (Some(img), [1.0; 3], plan.emissive_atten)
        }
        None => (None, [0.0; 3], 1.0),
    };

    let alpha_cutoff =
        plan.alpha_cutoff.filter(|_| base_color.is_some() || plan.pbr_detail.is_some() || plan.char_x4.is_some());
    let (base_color, base_color_factor, mut metallic_roughness, mut metallic_factor, mut roughness_factor, normal) =
        match x4 {
            Some((b, mr, n)) => (Some(b), [1.0; 4], Some(mr), 1.0, 1.0, Some(n)),
            None => (base_color, base_color_factor, metallic_roughness, metallic_factor, roughness_factor, normal),
        };
    let mut occlusion = plan.char_x4.as_ref().is_some_and(|x| x.curvature > 0.0);
    if let (Some(d), Some(i), None) = (plan.hair_details, albedo.as_deref(), &metallic_roughness) {
        // HAIR_DETAILS occlusion (180C8001): (lerp(1, diffuse G, HairDetailsParams.y) × vertex green
        // × sqrt(strand G))^AOPower, then per colour ao^(1 - c) with o3.w the brightest.
        // shortcut: the tiled strand map and the per-colour lift are left out
        let pow = if plan.vertex_ao { 1.0 } else { plan.ao_power }; // else apply_vertex_ao raises it
        let mut mr = Image::new(i.width, i.height);
        let (r, m) = (to_u8(roughness_factor), to_u8(metallic_factor));
        for (o, p) in mr.rgba.as_chunks_mut::<4>().0.iter_mut().zip(i.rgba.as_chunks::<4>().0) {
            *o = [to_u8((1.0 + (f32::from(p[1]) / 255.0 - 1.0) * d[1]).powf(pow)), r, m, 255];
        }
        (metallic_roughness, metallic_factor, roughness_factor, occlusion) = (Some(mr), 1.0, 1.0, true);
    }
    Ok(Baked {
        base_color,
        base_color_factor,
        metallic_roughness,
        metallic_factor,
        roughness_factor,
        normal,
        emissive,
        emissive_factor,
        emissive_strength,
        alpha_cutoff,
        occlusion,
        ao_power: plan.ao_power,
    })
}

/// The CharacterPBRDetailDeferred blend of four per-layer values: red faded to 1 where the mask's
/// red is clear (`u`), then green, blue and alpha over it by their weights.
fn detail_blend(c: [f32; 4], u: f32, w: [f32; 3]) -> f32 {
    let mut v = c[0] + (1.0 - c[0]) * u;
    for i in 0..3 {
        v += (c[i + 1] - v) * w[i];
    }
    v
}

/// Linear base colour, metalness and roughness of one CharacterPBRDetailDeferred texel (pixel
/// shader permutations 29520B and 9581B for the metal workflow, 9120B for specular). `t` is the
/// doubled tint, `pack` the linear pack map (R spec/metal, G albedo, B roughness), `albedo` the
/// diffuse map colour if any, `cav` the blended micro cavity, `u`/`w` the layer weights.
pub fn detail_texel(
    d: &PbrDetail,
    t: [f32; 3],
    pack: [f32; 3],
    albedo: Option<[f32; 3]>,
    cav: f32,
    u: f32,
    w: [f32; 3],
) -> ([f32; 3], f32, f32) {
    let [ao, rm, sm] = d.cavity.map(|c| detail_blend(c, u, w));
    let ao = 1.0 + (cav - 1.0) * ao;
    let diffuse: [f32; 3] = std::array::from_fn(|k| t[k] * ao * albedo.map_or(pack[1], |a| a[k]));
    let rough = ((rm + (1.0 - rm) * cav) * pack[2]).clamp(0.0, 1.0).max(0.04);
    let s = pack[0].clamp(0.0, 1.0);
    if d.metal {
        return (diffuse, s, rough);
    }
    let spec = s * (sm + (1.0 - sm) * cav);
    let tm = (1.5 * s).min(1.0);
    let m = ((s - 0.08) * 3.125).clamp(0.0, 1.0);
    let color = std::array::from_fn(|k| diffuse[k] + (spec * (1.0 + (t[k] - 1.0) * tm) - diffuse[k]) * m);
    (color, m, rough)
}

/// Bakes a CharacterPBRDetailDeferred material at the size of its largest per-mesh map.
/// shortcut: vertex AO is not baked.
/// One PlanetPBRFlowFillDeferred texel at time 0 from its layer one and two samples (pack: R
/// specular, G albedo, B roughness; else linear colour) and mask `h`: albedo × DiffuseColor
/// (lerped to DiffuseColorTwo by `h`) without the specular part, specular tinted by it, and
/// metal = sat((max(specular) - 0.08) × 3.125) lerping between the two (PS perms 5, 15, D, 1D).
fn planet_texel(p: &Planet, s: [f32; 3], h: f32) -> ([f32; 3], f32, f32) {
    let dc: [f32; 3] = std::array::from_fn(|j| p.colors[0][j] + (p.colors[1][j] - p.colors[0][j]) * h);
    let (albedo, spec, rough) = if p.packmap {
        ([s[1] * (1.0 - s[0]); 3], [s[0]; 3], s[2])
    } else {
        (std::array::from_fn(|j| s[j] * (1.0 - p.specular[j])), p.specular, p.roughness)
    };
    let k = ((spec[0] + spec[1] + spec[2]) * 0.5).clamp(0.0, 1.0);
    let spec: [f32; 3] = std::array::from_fn(|j| spec[j] + k * (spec[j] * dc[j] - spec[j]));
    let metal = ((spec[0].max(spec[1]).max(spec[2]) - 0.08) * 3.125).clamp(0.0, 1.0);
    let c = std::array::from_fn(|j| albedo[j] * dc[j] + metal * (spec[j] - albedo[j] * dc[j]));
    (c, metal, rough.max(0.04))
}

/// PlanetPBRFlowFillDeferred at time 0: each layer sampled twice along its flow (phases frac(n) and
/// frac(n + 0.5), n the noise red) and cross-faded by 1 - 2|frac(n + 0.5) - 0.5|.
fn bake_planet(p: &Planet, loader: &mut Loader) -> Result<(Image, Image, Image)> {
    let opt = |l: &mut Loader, q: Option<&String>| q.map(|q| l.get(q)).transpose();
    let noise = opt(loader, p.noise.as_ref())?;
    let mask = opt(loader, p.mask.as_ref())?;
    let mut layers = Vec::new();
    for l in p.layers.iter().flatten() {
        layers.push((l, loader.get(&l.map)?, opt(loader, l.normal.as_ref())?, opt(loader, l.flow.as_ref())?));
    }
    let tiles = layers.iter().map(|l| l.0.tiles[0].abs().max(l.0.tiles[1].abs())).fold(1.0f32, f32::max);
    let tex = layers.iter().map(|l| l.1.width.max(l.1.height)).max().unwrap_or(512) as f32;
    let size = ((tex * tiles) as u32).next_power_of_two().clamp(256, 4096.min(loader.max.max(256)));
    let f = |v: u8| f32::from(v) / 255.0;
    let (mut bc, mut mr, mut nm) = (Image::new(size, size), Image::new(size, size), Image::new(size, size));
    for y in 0..size {
        for x in 0..size {
            let (u, v) = ((x as f32 + 0.5) / size as f32, (y as f32 + 0.5) / size as f32);
            let n = noise.as_ref().map_or(0.0, |i| f(sample_wrap(i, u, v)[0]));
            let (p0, p1) = (n.fract(), (n + 0.5).fract());
            let fade = 1.0 - 2.0 * (p1 - 0.5).abs();
            // Per layer: the map's rgb (pack: raw R, B; albedo linear) and the normal's xy
            let sampled: Vec<([f32; 3], [f32; 2])> = layers
                .iter()
                .map(|(l, map, normal, flow)| {
                    let fl = flow.as_ref().map_or([0.0; 2], |i| {
                        let s = sample_wrap(i, u * l.flow_tiles[0], v * l.flow_tiles[1]);
                        [f(s[0]) * 2.0 - 1.0, f(s[1]) * 2.0 - 1.0]
                    });
                    let at = |ph: f32| {
                        let (su, sv) = (u * l.tiles[0] + fl[0] * ph * l.amount, v * l.tiles[1] + fl[1] * ph * l.amount);
                        let m = sample_wrap(map, su, sv);
                        let c = if p.packmap {
                            [f(m[0]), srgb_u8_to_linear(m[1]), f(m[2])]
                        } else {
                            [0, 1, 2].map(|j| srgb_u8_to_linear(m[j]))
                        };
                        let nn = normal.as_ref().map_or([0.0; 2], |i| {
                            let s = sample_wrap(i, su, sv);
                            [f(s[0]) * 2.0 - 1.0, f(s[1]) * 2.0 - 1.0]
                        });
                        (c, nn)
                    };
                    let (a, b) = (at(p1), at(p0));
                    (std::array::from_fn(|j| b.0[j] + fade * (a.0[j] - b.0[j])), std::array::from_fn(|j| b.1[j] + fade * (a.1[j] - b.1[j])))
                })
                .collect();
            let h = if sampled.len() > 1 { mask.as_ref().map_or(0.0, |i| f(sample_wrap(i, u, v)[0])) } else { 0.0 };
            let (mut s, mut nn): ([f32; 3], [f32; 2]) = sampled[0];
            if let Some(two) = sampled.get(1) {
                s = std::array::from_fn(|j| s[j] + h * (two.0[j] - s[j]));
                nn = std::array::from_fn(|j| nn[j] + h * (two.1[j] - nn[j]));
            }
            let (c, metal, rough) = planet_texel(p, s, h);
            let c = c.map(|v| to_u8(linear_to_srgb(v.clamp(0.0, 1.0))));
            bc.put(x, y, [c[0], c[1], c[2], 255]);
            mr.put(x, y, [255, to_u8(rough), to_u8(metal), 255]);
            let z = (1.0 - nn[0] * nn[0] - nn[1] * nn[1]).max(0.0).sqrt();
            let len = (nn[0] * nn[0] + nn[1] * nn[1] + z * z).sqrt().max(1e-6);
            let o = [nn[0], nn[1], z].map(|c| to_u8(c / len * 0.5 + 0.5));
            nm.put(x, y, [o[0], 255 - o[1], o[2], 255]);
        }
    }
    Ok((bc, mr, nm))
}

fn bake_pbr_detail(plan: &Plan, d: &PbrDetail, loader: &mut Loader) -> Result<(Image, Image, Image)> {
    let opt = |l: &mut Loader, p: &Option<String>| p.as_deref().map(|p| l.get(p)).transpose();
    let pack = loader.get(&d.macro_pack)?;
    let dmask = opt(loader, &d.detail_mask)?;
    let diffuse = opt(loader, &d.diffuse)?;
    let normal = opt(loader, &plan.normal)?;
    let lnorm: Vec<_> = d.normal.iter().map(|p| opt(loader, p)).collect::<Result<_>>()?;
    let (w, h) = largest([Some(&*pack), dmask.as_deref(), diffuse.as_deref(), normal.as_deref()])
        .unwrap_or((1024, 1024));
    let tint = plan.tint.as_ref();
    let tints = tint.map_or([[0.5; 3]; 4], |t| t.colors.map(|c| [c[0], c[1], c[2]]));
    let base = tint.map_or([0.5; 3], |t| t.base);
    let f = |v: u8| f32::from(v) / 255.0;
    let (mut bc, mut mr, mut nm) = (Image::new(w, h), Image::new(w, h), Image::new(w, h));
    for y in 0..h {
        for x in 0..w {
            let (u, v) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            let q = mask_at(&pack, MaskLayout::PackAlphaQuadrants, x, y, w, h);
            let t = layered_tint(q, base, &tints);
            let wm = dmask.as_ref().map_or(q, |i| i.sample(x, y, w, h)).map(f);
            let (un, mut wt) = ((1.0 - wm[0]).clamp(0.0, 1.0), [wm[1], wm[2], wm[3]]);
            wt[d.layers.saturating_sub(1).min(3)..].fill(0.0);
            let l: [[f32; 3]; 4] = std::array::from_fn(|k| {
                lnorm[k].as_ref().map_or([0.0, 0.0, 1.0], |i| {
                    let [su, sv] = d.uv_scale[k];
                    let p = sample_wrap(i, u * su, v * sv);
                    let s = d.normal_strength[k];
                    [(f(p[0]) * 2.0 - 1.0) * s, (f(p[1]) * 2.0 - 1.0) * s, f(p[3])]
                })
            });
            let cav = detail_blend([l[0][2], l[1][2], l[2][2], l[3][2]], un, wt);
            let p = pack.sample(x, y, w, h);
            let albedo = diffuse.as_ref().map(|i| i.sample(x, y, w, h).map(srgb_u8_to_linear));
            let pk = [p[0], p[1], p[2]].map(srgb_u8_to_linear);
            let (c, metal, rough) = detail_texel(d, t, pk, albedo.map(|a| [a[0], a[1], a[2]]), cav, un, wt);
            let c = c.map(|v| to_u8(linear_to_srgb(v.clamp(0.0, 1.0))));
            let a = match (plan.alpha_cutoff, diffuse.as_ref()) {
                (Some(_), Some(i)) => i.sample(x, y, w, h)[3],
                _ => 255,
            };
            bc.put(x, y, [c[0], c[1], c[2], a]);
            mr.put(x, y, [255, to_u8(rough), to_u8(metal), 255]);
            // Layer normals: red faded by u, then green, blue, alpha over it; added to the mesh normal
            let mut n = [l[0][0] * (1.0 - un), l[0][1] * (1.0 - un)];
            for k in 0..3 {
                n = std::array::from_fn(|j| n[j] + (l[k + 1][j] - n[j]) * wt[k]);
            }
            let b = normal.as_ref().map_or([0.0; 2], |i| {
                let p = i.sample(x, y, w, h);
                [f(p[0]) * 2.0 - 1.0, f(p[1]) * 2.0 - 1.0]
            });
            let z = (1.0 - b[0] * b[0] - b[1] * b[1]).max(0.0).sqrt();
            let n = [b[0] + n[0], b[1] + n[1], z];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
            let n = n.map(|c| to_u8(c / len * 0.5 + 0.5));
            nm.put(x, y, [n[0], 255 - n[1], n[2], 255]);
        }
    }
    Ok((bc, mr, nm))
}

/// One texel's inputs to [`x4_texel`]: tint mask (0..1), the red/green/blue layer weights, the
/// untintable amount, the details map (R scratch, G grime, B AO, A macro roughness) and each
/// layer's pack map (R specular or metal, G grey albedo, B roughness; linear).
pub struct X4Sample {
    pub tint: [f32; 4],
    pub weights: [f32; 3],
    pub untint: f32,
    pub details: [f32; 4],
    pub pack: [[f32; 3]; 4],
}

/// The sequential layer blend of CharacterFillDeferred: black, lerped to the untintable value by
/// `u`, then to red, green and blue by their weights.
fn x4_blend(q: [[f32; 4]; 5], u: f32, w: [f32; 3]) -> [f32; 4] {
    let lerp = |a: [f32; 4], b: [f32; 4], t: f32| std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t);
    let mut v = lerp(q[0], q[4], u);
    for i in 0..3 {
        v = lerp(v, q[i + 1], w[i]);
    }
    v
}

/// Linear base colour, metalness and roughness of one X4 texel, as CharacterFillDeferred writes its
/// G-buffer (pixel shader permutation 3620F frame 0; 766CB and 9661B for the material-mask and RGB
/// tint variants). `tints` are TintColor0-3 and `base` BaseTintColor.
pub fn x4_texel(x: &CharX4, tints: &[[f32; 3]; 4], base: [f32; 3], s: &X4Sample) -> ([f32; 3], f32, f32) {
    let (u, w, [scratch, grime, _, macro_rough]) = (s.untint, s.weights, s.details);
    let one = |v: f32| [v, 0.0, 0.0, 0.0];
    let layer = |k: usize| std::array::from_fn::<_, 4, _>(|i| one(s.pack[i][k]));
    let g4 = x4_blend(x.grime_tint, u, w);
    let a = layer(1); // grey albedo has no untintable value: black stands in
    let pg = x4_blend([a[0], a[1], a[2], a[3], a[0]], u, w)[0];
    let p = x4_blend([x.params[0], x.params[1], x.params[2], x.params[3], x.params[0]], u, w);
    let scr = 1.0 + p[0] * scratch;
    let alb: [f32; 3] = std::array::from_fn(|k| {
        let replace = pg + (g4[k] - pg) * (1.0 - g4[3]) * grime;
        replace * (1.0 + (g4[k] - 1.0) * g4[3] * grime) * scr
    });
    let r = layer(0);
    let spec = x4_blend([r[0], r[1], r[2], r[3], one(x.untintable[0])], u, w)[0];
    let spec = (spec + x.grime_specular_addition * grime).clamp(0.0, 1.0);
    let sp = scratch * p[1];
    let mw = grime * x.grime_affects_metalness + sp;
    let metal = (spec + mw).clamp(0.0, 1.0);
    let wf = (mw + p[3]).clamp(0.0, 1.0);
    let f0: [f32; 3] = std::array::from_fn(|k| {
        let m = 0.04 + (alb[k] - 0.04) * metal;
        spec + (m - spec) * wf
    });
    // Tint stack, pulled towards 0.65 where scratches cut the paint, doubled and length-clamped
    let mut t = if x.tint_rgba { base } else { tints[0] };
    let stack: &[[f32; 3]] = if x.tint_rgba { &tints[..] } else { &tints[1..] };
    for (c, m) in stack.iter().zip(s.tint) {
        t = std::array::from_fn(|k| t[k] + (c[k] - t[k]) * m);
    }
    let t = t.map(|c| c + (0.65 - c) * sp);
    let len = t.iter().map(|c| (2.0 * c + 1e-4).powi(2)).sum::<f32>().sqrt();
    let t = t.map(|c| {
        let n = (2.0 * c + 1e-4) / len * len.max(0.01);
        2.0 * c + (n - 2.0 * c) * x.clamp_tint
    });
    let diffuse: [f32; 3] = std::array::from_fn(|k| alb[k] * t[k]);
    let m = ((f0.iter().fold(0.0f32, |a, &b| a.max(b)) - 0.08) * 3.125).clamp(0.0, 1.0);
    let (color, metallic) = if wf > 0.5 {
        (diffuse, metal)
    } else {
        (std::array::from_fn(|k| diffuse[k] + (f0[k] * t[k] - diffuse[k]) * m), m)
    };
    let b = layer(2);
    let mut rough = x4_blend([b[0], b[1], b[2], b[3], one(x.untintable[1])], u, w)[0];
    if x.macro_roughness {
        rough = rough.max(macro_rough);
    }
    let gr = x4_blend(x.grime_roughness.map(one), u, w)[0];
    let rough = (rough + (gr - rough) * grime) * (1.0 + (p[2] - 1.0) * scratch);
    (color, metallic, rough.clamp(0.04, 1.0))
}

/// Bakes a CharacterFillDeferred X4 material at the size of its largest per-mesh map: base colour,
/// metallic-roughness and normal (layer normals added to the mesh normal, flattened by scratches
/// and grime). shortcut: tiled layers are sampled bilinearly from their top mip, so layers tiled
/// past the bake size can still alias; upgrade to a mip pick if that shows.
fn bake_char_x4(plan: &Plan, x: &CharX4, loader: &mut Loader) -> Result<(Image, Image, Image)> {
    let opt = |l: &mut Loader, p: &Option<String>| p.as_deref().map(|p| l.get(p)).transpose();
    let tint = plan.tint.as_ref();
    let mask = match tint {
        Some(t) => Some(loader.get(&t.mask)?),
        None => None,
    };
    let details = opt(loader, &x.details)?;
    let mmask = opt(loader, &x.material_mask)?;
    let normal = opt(loader, &plan.normal)?;
    let opacity = opt(loader, &x.opacity)?;
    let pack: Vec<_> = x.pack.iter().map(|p| opt(loader, p)).collect::<Result<_>>()?;
    let lnorm: Vec<_> = x.normal.iter().map(|p| opt(loader, p)).collect::<Result<_>>()?;
    let (w, h) = largest([mask.as_deref(), details.as_deref(), mmask.as_deref(), normal.as_deref()])
        .unwrap_or((1024, 1024));
    let tints = tint.map_or([[0.5; 3]; 4], |t| t.colors.map(|c| [c[0], c[1], c[2]]));
    let base = tint.map_or([0.5; 3], |t| t.base);
    let f = |v: u8| f32::from(v) / 255.0;
    let (mut bc, mut mr, mut nm) = (Image::new(w, h), Image::new(w, h), Image::new(w, h));
    for y in 0..h {
        for xx in 0..w {
            let (u, v) = ((xx as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            let mut tm = mask.as_ref().map_or([0; 4], |i| i.sample(xx, y, w, h)).map(f);
            let wm = mmask.as_ref().map_or(tm, |i| i.sample(xx, y, w, h).map(f));
            let mut weights = x.weight_channels.map(|c| wm[c]);
            // X1/X2 read only the first one or two layer channels (permutation 420B: mask.r alone)
            weights[x.layers..].fill(0.0);
            let skip = usize::from(x.tint_rgba); // RGBA: red is BaseTint -> TintColor0, not a layer
            for c in &mut tm[x.layers + skip..] {
                *c = 0.0;
            }
            // UntintableValueStrength applies where the RGBA mask's red (untintable) is clear
            let untint = (1.0 - if x.weight_channels[0] == 1 { wm[0] } else { tm[0] }).clamp(0.0, 1.0)
                * x.untintable[2];
            let det = details.as_ref().map_or([0; 4], |i| i.sample(xx, y, w, h)).map(f);
            let lp: [[u8; 4]; 4] = std::array::from_fn(|k| {
                let [su, sv] = x.uv_scale[k];
                pack[k].as_ref().map_or([0, 128, 128, 0], |i| sample_wrap(i, u * su, v * sv))
            });
            let s = X4Sample {
                tint: tm,
                weights,
                untint,
                details: det,
                pack: lp.map(|p| [srgb_u8_to_linear(p[0]), srgb_u8_to_linear(p[1]), srgb_u8_to_linear(p[2])]),
            };
            let (c, metal, rough) = x4_texel(x, &tints, base, &s);
            let c = c.map(|v| to_u8(linear_to_srgb(v.clamp(0.0, 1.0))));
            let a = opacity.as_ref().map_or(255, |i| i.sample(xx, y, w, h)[0]);
            bc.put(xx, y, [c[0], c[1], c[2], a]);
            // Occlusion (G-buffer o3.w): lerp(1, details blue, CurvatureStrength)
            let ao = 1.0 + (det[2] - 1.0) * x.curvature;
            mr.put(xx, y, [to_u8(ao), to_u8(rough), to_u8(metal), 255]);
            // Normals: DirectX tangent space, xy from each map's red and green
            let xy = |i: Option<&Arc<Image>>, k: usize| {
                i.map_or([0.0; 2], |i| {
                    let [su, sv] = x.uv_scale[k];
                    let p = sample_wrap(i, u * su, v * sv);
                    [f(p[0]) * 2.0 - 1.0, f(p[1]) * 2.0 - 1.0]
                })
            };
            let ln: [[f32; 4]; 4] = std::array::from_fn(|k| {
                let n = xy(lnorm[k].as_ref(), k);
                let st = x.layer_normal_strength[k];
                [n[0] * st, n[1] * st, 0.0, 0.0]
            });
            let nb = x4_blend([ln[0], ln[1], ln[2], ln[3], ln[0]], 0.0, weights);
            let [ss, gs, flat] = x.scratch_grime_normal;
            let (sc, gr) = (det[0], det[1]);
            let flat = (1.0 - (gr * gs + (sc * ss - gr * gs) * sc) * flat).clamp(0.0, 1.0);
            let b = normal.as_ref().map_or([0.0; 2], |i| {
                let p = i.sample(xx, y, w, h);
                [f(p[0]) * 2.0 - 1.0, f(p[1]) * 2.0 - 1.0]
            });
            let z = (1.0 - b[0] * b[0] - b[1] * b[1]).max(0.0).sqrt();
            let n = [b[0] + nb[0] * flat, b[1] + nb[1] * flat, z];
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
            let n = n.map(|c| to_u8(c / l * 0.5 + 0.5));
            nm.put(xx, y, [n[0], 255 - n[1], n[2], 255]);
        }
    }
    Ok((bc, mr, nm))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_uses_jpeg_only_for_opaque_non_normal_images() {
        let dir = std::env::temp_dir().join(format!("wfu_jpeg_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let opaque = Image { width: 2, height: 2, rgba: [9, 99, 199, 255].repeat(4) };
        let clear = Image { width: 2, height: 2, rgba: [9, 99, 199, 128].repeat(4) };
        assert_eq!(opaque.write(&dir, "a_base").unwrap(), "a_base.png");
        JPEG_QUALITY.store(90, std::sync::atomic::Ordering::Relaxed);
        let names = [
            opaque.write(&dir, "a_base").unwrap(),
            opaque.write(&dir, "a_metal_rough").unwrap(),
            opaque.write(&dir, "a_normal").unwrap(),
            clear.write(&dir, "a_base").unwrap(),
        ];
        JPEG_QUALITY.store(0, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(names, ["a_base.jpg", "a_metal_rough.jpg", "a_normal.png", "a_base.png"]);
        assert_eq!(std::fs::read(dir.join("a_metal_rough.jpg")).unwrap()[..2], [0xFF, 0xD8]);
        assert!(!dir.join("a_base.jpg").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn planet_texel_follows_the_flow_shader() {
        let p = Planet {
            layers: [None, None],
            noise: None,
            mask: None,
            packmap: true,
            colors: [[0.5, 1.0, 1.0], [1.0; 3]],
            specular: [0.0; 3],
            roughness: 1.0,
        };
        // No specular: albedo x DiffuseColor, not metal, roughness from blue (at least 0.04)
        assert_eq!(planet_texel(&p, [0.0, 0.8, 0.0], 0.0), ([0.4, 0.8, 0.8], 0.0, 0.04));
        // Specular 1: fully metal, coloured by DiffuseColor
        let (c, metal, _) = planet_texel(&p, [1.0, 0.8, 0.5], 0.0);
        assert_eq!((c, metal), ([0.5, 1.0, 1.0], 1.0));
    }

    #[test]
    fn lite_weights_normalise_with_black_underneath() {
        // No vertex weight: black alone
        assert_eq!(lite_weights([0.0; 3], [Some(0.5), None, None, Some(0.0)], [0.1; 3]), [0.0, 0.0, 0.0, 1.0]);
        // Red at 0.5 with height 1 sharpens to 0.5 + 0.5 / 0.5 = 1.5 against black 0.5
        let w = lite_weights([0.5, 0.0, 0.0], [Some(1.0), None, None, Some(0.0)], [0.5; 3]);
        assert!((w[0] - 0.75).abs() < 1e-6 && (w[3] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn basis_normal_of_equal_weights_is_flat() {
        let n = basis_normal([0.5; 3]);
        assert!(n[0].abs() < 1e-5 && n[1].abs() < 1e-5);
        let x = basis_normal([1.0, 0.0, 0.0]);
        assert!((x[0] - 0.816_497).abs() < 1e-4 && x[1].abs() < 1e-6);
    }

    #[test]
    fn tint_chain_lerps_each_mask() {
        let c = [[1.0, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0], [0.0; 4], [0.0; 4]];
        assert_eq!(tint_chain(&c, [0.0; 4]), [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(tint_chain(&c, [1.0, 0.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.5]);
        assert_eq!(tint_chain(&c, [1.0, 0.5, 0.0, 0.0]), [0.5, 0.5, 0.0, 0.25]);
    }

    #[test]
    fn gradient_masks_quarter_steps() {
        assert_eq!(gradient_masks(0.0), [0.0; 4]);
        assert_eq!(gradient_masks(0.375), [1.0, 0.5, 0.0, 0.0]);
        assert_eq!(gradient_masks(1.0), [1.0; 4]);
    }

    /// A folder with `H.Texture` and `B.Texture` holding 4x4 BGRA textures at the root.
    fn texture_install(name: &str, textures: &[(&str, [u8; 64])]) -> std::path::PathBuf {
        use crate::toc::tests::{entry, toc};
        let dir =
            std::env::temp_dir().join(format!("wf-unpack-bake-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (mut heads, mut head_cache, mut bodies, mut body_cache) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (path, pixels) in textures {
            let mut h = crate::header::tests::build(&[], "", 163);
            // one level, in B., BGRA8, 4x4
            h.extend([1, 0, 1, 10]);
            h.extend(1u32.to_le_bytes());
            h.extend(0u32.to_le_bytes());
            h.extend([4, 0, 4, 0, 4, 0, 4, 0]);
            let name = path.trim_start_matches('/');
            heads.push(entry(
                head_cache.len() as i64,
                h.len() as i32,
                h.len() as i32,
                0,
                name,
            ));
            head_cache.extend(h);
            bodies.push(entry(body_cache.len() as i64, 64, 64, 0, name));
            body_cache.extend(pixels);
        }
        std::fs::write(dir.join("H.Texture.toc"), toc(&heads)).unwrap();
        std::fs::write(dir.join("H.Texture.cache"), head_cache).unwrap();
        std::fs::write(dir.join("B.Texture.toc"), toc(&bodies)).unwrap();
        std::fs::write(dir.join("B.Texture.cache"), body_cache).unwrap();
        dir
    }

    /// 64 bytes that differ from texture to texture and from channel to channel.
    fn pixels(seed: u8) -> [u8; 64] {
        std::array::from_fn(|i| {
            (i as u8)
                .wrapping_mul(37)
                .wrapping_add(seed.wrapping_mul(91))
        })
    }

    /// FNV-1a: a hash whose value does not depend on the Rust version.
    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// One pack map that gives the albedo, the tint mask, the roughness and the metalness, as
    /// the game's pack maps do, plus a normal and an emissive map: every output of the bake is
    /// pinned, so a change in how textures are loaded and shared cannot change a byte.
    #[test]
    fn a_bake_from_one_shared_pack_map_is_pinned() {
        let dir = texture_install(
            "pinned",
            &[
                ("/P.png", pixels(1)),
                ("/N.png", pixels(2)),
                ("/E.png", pixels(3)),
            ],
        );
        let mut packages = TexturePackages::open(&dir).unwrap();
        let plan = Plan {
            name: "Mat".into(),
            albedo: Source::Channel("/P.png".into(), 1),
            diffuse_color: [0.75, 0.75, 0.75, 1.0],
            tint: Some(crate::material::Tint {
                mask: "/P.png".into(),
                layout: MaskLayout::PackAlphaQuadrants,
                colors: [
                    [1.0, 0.5, 0.25, 1.0],
                    [0.2, 0.4, 0.6, 1.0],
                    [0.9, 0.1, 0.1, 1.0],
                    [0.3, 0.3, 0.3, 1.0],
                ],
                base: [0.5; 3],
                default_colors: false,
            }),
            roughness: Source::Channel("/P.png".into(), 2),
            metalness: Source::Channel("/P.png".into(), 0),
            specular_workflow: false,
            normal: Some("/N.png".into()),
            emissive: Some(("/E.png".into(), false, [1.0, 0.8, 0.6])),
            multi_tint_emission: false,
            emissive_lo: [0.0; 3],
            emissive_cutoff: 1.0,
            emissive_atten: 8.0,
            unsupported: Vec::new(),
            hair_tint: None,
            detail_diffuse: None,
            arch: None,
            blend: None,
            rock: None,
            fx: None,
            parallax: None,
            uv_transform: None,
            albedo_scale: [1.0; 3],
            hair_details: None,
            eye_tint: None,
            hemo: None,
            lut_tint: None,
            vertex_tints: None,
            layers: None,
            char_x4: None,
            pbr_detail: None,
            char_emission: None,
            alpha_cutoff: None,
            vertex_ao: false,
            ao_power: 1.0,
            planet: None,
        };
        let b = bake(&plan, &mut packages, &mut TextureCache::default(), u32::MAX).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let mut all = Vec::new();
        for img in [&b.base_color, &b.metallic_roughness, &b.normal, &b.emissive] {
            let img = img.as_ref().expect("every output is an image");
            all.extend(img.width.to_le_bytes());
            all.extend(img.height.to_le_bytes());
            all.extend(&img.rgba);
        }
        for f in b
            .base_color_factor
            .iter()
            .chain(&b.emissive_factor)
            .chain(&[b.metallic_factor, b.roughness_factor, b.emissive_strength])
        {
            all.extend(f.to_bits().to_le_bytes());
        }
        assert_eq!(all.len(), 4 * (8 + 64) + 4 * 10);
        // The value the bake gave before images were shared through `Rc`
        assert_eq!(fnv(&all), 0x2bf3_ab2f_ffa0_551b);
    }

    #[test]
    fn the_srgb_table_is_the_function_bit_for_bit() {
        for v in 0..=255u8 {
            assert_eq!(
                srgb_u8_to_linear(v).to_bits(),
                srgb_to_linear(f32::from(v) / 255.0).to_bits(),
                "{v}"
            );
        }
    }

    #[test]
    fn srgb_round_trip() {
        for v in [0.0, 0.01, 0.2, 0.5, 0.9, 1.0] {
            assert!((linear_to_srgb(srgb_to_linear(v)) - v).abs() < 1e-5);
        }
    }

    #[test]
    fn tint_layers() {
        let tints = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.5, 0.5],
        ];
        let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3);
        // No mask: 0.5 doubled is 1, the material's own colour
        assert!(near(
            layered_tint([0, 0, 0, 0], [0.5; 3], &tints),
            [1.0, 1.0, 1.0]
        ));
        // A tint of 0.5 means "unchanged", 1.0 doubles
        assert!(near(
            layered_tint([255, 0, 0, 0], [0.5; 3], &tints),
            [2.0, 0.0, 0.0]
        ));
        // Green over red, alpha over everything
        assert!(near(
            layered_tint([255, 255, 0, 0], [0.5; 3], &tints),
            [0.0, 2.0, 0.0]
        ));
        assert!(near(
            layered_tint([255, 255, 255, 255], [0.5; 3], &tints),
            [1.0, 1.0, 1.0]
        ));
        let half = layered_tint([255, 128, 0, 0], [0.5; 3], &tints);
        assert!((half[0] - 0.996).abs() < 0.01 && (half[1] - 1.004).abs() < 0.01);
        // Near black keeps at least a length of 0.04
        let dark = layered_tint([255, 0, 0, 0], [0.5; 3], &[[0.0; 3]; 4]);
        assert!((dark.iter().map(|c| c * c).sum::<f32>().sqrt() - 0.04).abs() < 1e-3);
    }

    #[test]
    fn emission_fade() {
        assert_eq!(emissive_fade(1.0, 1.0), 1.0);
        assert_eq!(emissive_fade(0.0, 0.5), 1.0);
        assert_eq!(emissive_fade(1.0, 0.5), 0.0);
        let mid = emissive_fade(0.5, 0.5);
        assert!(mid > 0.0 && mid < 1.0);
    }

    #[test]
    fn emissive_maps() {
        let one = [1.0; 3];
        // Single channel: the red channel squared (128/255 squared is about 0.252)
        let single = emissive_texel([128, 0, 0, 255], true, false, [0.0; 3], one, 1.0);
        assert!((single[0] - 0.2519).abs() < 1e-3 && single[0] == single[2]);
        // Multi-tint: lerp(lo, hi, s) times s
        let lo = [0.0, 0.5, 1.0];
        let multi = emissive_texel([255, 0, 0, 255], true, true, lo, [1.0, 1.0, 0.0], 1.0);
        assert_eq!(multi, [1.0, 1.0, 0.0]);
        // RGB maps are used as stored: not squared (the data does not say that the game does)
        let rgb = emissive_texel([128, 255, 0, 255], false, false, [0.0; 3], one, 1.0);
        assert!((rgb[0] - 128.0 / 255.0).abs() < 1e-6 && rgb[2] == 0.0);
    }

    #[test]
    fn normal_conversion() {
        // Flat: (128, 128) -> blue near 255
        let n = convert_normal([128, 128, 0, 0]);
        assert_eq!((n[0], n[1]), (128, 127));
        assert!(n[2] >= 254);
        // DirectX green down (0) becomes glTF green up (255)
        assert_eq!(convert_normal([128, 0, 0, 0])[1], 255);
    }

    #[test]
    fn tint_mask_from_pack_alpha_quadrants() {
        // 4x4 pack map: alpha quadrants (2x2 each) hold R=255 (top-left), G=0 (top-right),
        // B=255 only in the bottom-right pixel of its quadrant, A=128 (bottom-right)
        let mut pack = Image::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                let a = match (x / 2, y / 2) {
                    (0, 0) => 255,
                    (1, 0) => 0,
                    (0, 1) => {
                        if (x, y) == (1, 3) {
                            255
                        } else {
                            0
                        }
                    }
                    _ => 128,
                };
                pack.put(x, y, [9, 9, 9, a]);
            }
        }
        // A 2x2 output maps each output pixel to one pixel per quadrant
        assert_eq!(
            mask_at(&pack, MaskLayout::PackAlphaQuadrants, 0, 0, 2, 2),
            [255, 0, 0, 128]
        );
        assert_eq!(
            mask_at(&pack, MaskLayout::PackAlphaQuadrants, 1, 1, 2, 2),
            [255, 0, 255, 128]
        );
        // The plain layout just reads the pixel
        assert_eq!(
            mask_at(&pack, MaskLayout::Channels, 3, 3, 4, 4),
            [9, 9, 9, 128]
        );
    }

    #[test]
    fn specular_to_metal() {
        assert_eq!(metal_from_specular(10.0 / 255.0), 0.0);
        assert!(metal_from_specular(1.0) > 0.99);
        let mid = metal_from_specular(0.7);
        assert!(mid > 0.4 && mid < 0.5);
    }

    #[test]
    fn nearest_sampling_scales() {
        let mut small = Image::new(2, 1);
        small.put(1, 0, [9, 9, 9, 9]);
        assert_eq!(small.sample(3, 0, 4, 1), [9, 9, 9, 9]);
        assert_eq!(small.sample(1, 0, 4, 1), [0, 0, 0, 0]);
    }

    #[test]
    fn layer_weights_follow_the_height_blend() {
        // Without a height map the vertex colour is the weight
        assert_eq!(layer_weight(0.3, None, 0.5), 0.3);
        // Full paint always shows the layer; no paint never does
        assert_eq!(layer_weight(1.0, Some(0.0), 0.1), 1.0);
        assert_eq!(layer_weight(0.0, Some(1.0), 0.1), 0.0);
        // Half paint: high spots of the layer win, low spots lose
        assert!(layer_weight(0.5, Some(0.9), 0.1) > 0.9);
        assert!(layer_weight(0.5, Some(0.1), 0.1) < 0.1);
    }

    #[test]
    fn x4_texel_follows_character_fill() {
        let x = CharX4 {
            details: None,
            material_mask: None,
            weight_channels: [1, 2, 3],
            tint_rgba: true,
            pack: Default::default(),
            normal: Default::default(),
            uv_scale: [[1.0; 2]; 4],
            params: [[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 0.0], [1.0; 4], [1.0; 4]],
            grime_tint: [[0.5; 4]; 5],
            grime_roughness: [0.82; 5],
            layer_normal_strength: [1.0; 4],
            scratch_grime_normal: [1.0, 0.6, 0.5],
            untintable: [1.0, 0.2, 0.0],
            grime_affects_metalness: 0.0,
            grime_specular_addition: 0.2,
            clamp_tint: 0.0,
            macro_roughness: true,
            curvature: 0.0,
            opacity: None,
            layers: 3,
        };
        let tints = [[0.25, 0.25, 0.25], [0.5, 0.0, 0.0], [0.0; 3], [0.0; 3]];
        // Red layer only (spec workflow, spec 0.04, grey 0.5, rough 0.3), clean, tinted by T1
        let s = X4Sample {
            tint: [1.0, 1.0, 0.0, 0.0],
            weights: [1.0, 0.0, 0.0],
            untint: 0.0,
            details: [0.0, 0.0, 1.0, 0.1],
            pack: [[1.0, 1.0, 1.0], [0.04, 0.5, 0.3], [1.0; 3], [1.0; 3]],
        };
        let (c, metal, rough) = x4_texel(&x, &tints, [0.5; 3], &s);
        // Tint doubled: T0 (0.25) lerped to T1 by g = 1 → (0.5, 0, 0) × 2 = (1, 0, 0); F0 < 0.08 → no metal
        assert!((c[0] - 0.5).abs() < 1e-3 && c[1].abs() < 1e-3 && metal == 0.0);
        assert!((rough - 0.3).abs() < 1e-4, "macro roughness 0.1 is below the layer's 0.3");
        // Full grime: albedo lerps half way to the grime tint (alpha 0.5), then is multiplied by
        // lerp(1, grime, 0.5): 0.5 × 0.75 = 0.375. Grime adds 0.2 specular (F0 0.24), so the
        // specular colour (0.24) takes half the base colour: 0.3075. Roughness becomes GrimeRoughness
        let g = X4Sample { details: [0.0, 1.0, 1.0, 0.1], ..s };
        let (c, metal, rough) = x4_texel(&x, &tints, [0.5; 3], &g);
        assert!((c[0] - 0.3075).abs() < 1e-3, "{c:?}");
        assert!((metal - 0.5).abs() < 1e-3 && (rough - 0.82).abs() < 1e-4);
    }

    #[test]
    fn char_emission_follows_character_fill() {
        let (lo, hi) = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        // Lo.w = 0: always Hi, intensity r²
        let e = char_emissive_texel(0.5, None, lo, 0.0, hi);
        assert!((e[0] - 0.25).abs() < 1e-4 && e[1].abs() < 1e-4 && e[2].abs() < 1e-4, "{e:?}");
        // Mask fully blended in: green 0 kills the emission whatever the red value
        assert_eq!(char_emissive_texel(1.0, Some((0.0, 1.0)), lo, 0.0, hi), [0.0; 3]);
        // Lo.w = 1: halfway colour at s = 0.5, pushed back to full saturation (both ends are pure)
        let e = char_emissive_texel(0.5f32.sqrt(), None, lo, 1.0, hi);
        assert!(e[1].abs() < 1e-4 && (e[0] - e[2]).abs() < 1e-3, "{e:?}");
    }

    #[test]
    fn detail_texel_follows_pbr_detail() {
        let mut d = crate::material::PbrDetail {
            macro_pack: String::new(),
            detail_mask: None,
            diffuse: None,
            normal: Default::default(),
            uv_scale: [[1.0; 2]; 4],
            normal_strength: [1.0; 4],
            cavity: [[1.0; 4], [0.5; 4], [1.0; 4]],
            metal: true,
            layers: 4,
        };
        // Metal: tint × lerp(1, cavity, AO strength) × grey; roughness × lerp(mult, 1, cavity)
        let (c, m, r) = detail_texel(&d, [1.0, 0.5, 0.0], [0.7, 0.8, 0.6], None, 0.5, 0.0, [0.0; 3]);
        assert!((c[0] - 0.4).abs() < 1e-5 && (c[1] - 0.2).abs() < 1e-5 && (m - 0.7).abs() < 1e-6);
        assert!((r - 0.45).abs() < 1e-5);
        // Specular workflow, dielectric (S = 0.04 < 0.08): plain diffuse, no metal
        d.metal = false;
        let (c, m, _) = detail_texel(&d, [1.0; 3], [0.04, 0.5, 0.5], None, 1.0, 0.0, [0.0; 3]);
        assert!((c[0] - 0.5).abs() < 1e-5 && m == 0.0);
    }

    #[test]
    fn hair_and_eye_texels() {
        // Depth 0.5 at full strength halves the doubled tint; roots off
        let c = hair_details_texel([0.5, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0], [0.25; 3], [1.0; 3]);
        assert!((c[0] - 0.25).abs() < 1e-6);
        let e = crate::material::EyeTint { outer: [0.5; 3], inner: [0.0, 0.5, 0.5], iris_radius: 0.2, specular: [0.0; 3] };
        // Outside the iris: 2 × 0.5 × diffuse
        assert_eq!(eye_texel(&e, [0.0, 0.0], [0.6; 3]), [0.6; 3]);
        // Iris centre with dark diffuse green: k = 0, outer tint
        let c = eye_texel(&e, [0.5, 0.5], [0.2, 0.0, 0.2]);
        assert!((c[0] - 0.2).abs() < 1e-5, "{c:?}");
        // No pigment: half the skin tone; full melanin pulls toward grey dM
        let mut h = crate::material::Hemo { hemo_color: [0.5; 3], hemo_amount: 0.0, hemo_cavity: 0.0, mel_color: [0.1; 3], mel_flatten: 0.0, mel_amount: 0.0, veins: [0.0; 4], tone: [0.8, 0.6, 0.4] };
        let c = hemo_texel(&h, [0.0, 1.0, 0.0]);
        assert!((c[0] - 0.4).abs() < 1e-3 && (c[2] - 0.2).abs() < 1e-3, "{c:?}");
        h.mel_amount = 10.0;
        let c = hemo_texel(&h, [0.0, 1.0, 0.0]);
        assert!((c[0] - 0.05 * 0.8).abs() < 1e-3, "{c:?}");
    }

    #[test]
    fn up_blend_and_drop_shadow_follow_the_shader() {
        // Facing up with UpBlend {0,1,1,_}: blue goes to 1; facing sideways it stays
        assert_eq!(up_blend(1.0, [0.0, 1.0, 1.0, 0.25], 0.2), 1.0);
        assert_eq!(up_blend(0.0, [0.0, 1.0, 1.0, 0.25], 0.2), 0.2);
        assert!((up_blend(0.5, [0.0, 2.0, 0.4, 0.0], 0.0) - 0.1).abs() < 1e-6);
        // Weight 0.5 at strength 1 darkens halfway to the colour
        let c = drop_shadow([1.0; 3], [0.5, 0.0, 1.0], 1.0, 0.5);
        assert_eq!(c, [0.75, 0.5, 1.0]);
    }

    #[test]
    fn terrain_vertex_ao_and_emissive_follow_the_shader() {
        // Alpha 0: the green byte; alpha 1: the position.w AO byte
        assert_eq!(terrain_vertex_ao([0, 255, 0, 0x01], 0.0), 1.0);
        assert_eq!(terrain_vertex_ao([0, 255, 0, 0x01], 1.0), 0.0);
        assert_eq!(terrain_emissive(0.25, 0.0, 0.0), 0.25);
        assert_eq!(terrain_emissive(0.25, 0.0, 1.0), 0.75);
        assert_eq!(terrain_emissive(0.25, 1.0, 0.0), 1.0);
    }

    #[test]
    fn lite_vertex_ao_reads_bits_1_to_7() {
        assert_eq!(lite_vertex_ao(0xFF), 1.0);
        assert_eq!(lite_vertex_ao(0x01), 0.0);
        assert!((lite_vertex_ao(0x80) - 128.0 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn tri_planar_weights_follow_the_normal() {
        // Facing up: the y plane alone, at game (x, z) = (-scene x, z)
        let p = tri_planar([1.0, 2.0, 3.0], [0.0, 1.0, 0.0]);
        assert_eq!(p[1], ([-1.0, 3.0], 1.0));
        assert_eq!(p[0].1 + p[2].1, 0.0);
        // Diagonal in x and z: half each, y below the 0.3 threshold
        let d = tri_planar([0.0; 3], [0.7, 0.2, 0.7]);
        assert!((d[0].1 - 0.5).abs() < 1e-6 && d[1].1 == 0.0);
        // Up-facing plane with tangent along scene +x: map x reads as -tangent (game x mirrored)
        let n = tri_planar_normal([[0.0; 2], [0.5, 0.25], [0.0; 2]], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        assert_eq!(n, [-0.5, 0.25]);
    }

    #[test]
    fn vertex_ao_bakes_over_uv0_into_occlusion() {
        let v = |u: f32, w: f32, ao: u8| LayerVertex { uv0: [u, w], color: [0, ao, 0, 0], ..Default::default() };
        // Lower-left half of the square at AO 0.5; the rest is dilated from it
        let tris = [[v(0.0, 0.0, 128), v(1.0, 1.0, 128), v(0.0, 1.0, 128)]];
        let mut b = Baked {
            base_color: Some(Image::new(4, 4)),
            base_color_factor: [1.0; 4],
            metallic_roughness: None,
            metallic_factor: 0.2,
            roughness_factor: 0.6,
            normal: None,
            emissive: None,
            emissive_factor: [0.0; 3],
            emissive_strength: 1.0,
            alpha_cutoff: None,
            occlusion: false,
            ao_power: 1.0,
        };
        apply_vertex_ao(&mut b, &tris);
        let mr = b.metallic_roughness.as_ref().unwrap();
        assert!(b.occlusion && b.roughness_factor == 1.0);
        assert_eq!(mr.sample(0, 3, 4, 4)[..3], [128, to_u8(0.6), to_u8(0.2)]);
        assert_eq!(mr.sample(3, 0, 4, 4)[0], 128, "dilated");
        // Hair: AOPower 0.5 takes the square root
        b.metallic_roughness = None;
        b.ao_power = 0.5;
        apply_vertex_ao(&mut b, &tris);
        assert_eq!(b.metallic_roughness.as_ref().unwrap().sample(0, 3, 4, 4)[0], to_u8((128.0f32 / 255.0).sqrt()));
    }
}
