//! Materials: property text from [`PackagesBin`], resolved through the
//! parent chain.
//!
//! The text is one `Key=Value` per line; a value in braces may span lines.
//! An entity inherits every property of its parent and overrides some of
//! them. Material keys that matter here:
//!
//! ```text
//! TX:<Slot>=path           texture, relative to the folder of the entity that sets it
//! PS:<Name>={r,g,b,a}      shader constants, e.g. PS:DiffuseColor, PS:TintColor0..3
//! DIFFUSE_MAP=0|1          whether TX:DiffuseMap is sampled (same for ROUGHNESS_MAP,
//!                          SPECULAR_MAP, EMISSIVE_MAP)
//! PACKMAP=PACK_MAP|NONE    whether TX:PackMap replaces the diffuse/roughness/specular maps
//! DETAILING=TINT_MASK      player colours through TX:TintMask
//! NORMALS=NORMAL_MAP
//! ```
//!
//! Model attribute text names materials relative to the model's folder,
//! e.g. `PrimeGalatinePBR` next to `PrimeGalatine.fbx`.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{bail, Result};

use crate::packages::{PackagesBin, TextReader};

/// Parses property text into key/value pairs, in order.
pub fn parse_properties(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let mut value = value.to_string();
        let mut depth = value.matches('{').count() as i64 - value.matches('}').count() as i64;
        while depth > 0 {
            let Some(next) = lines.next() else { break };
            value.push('\n');
            value.push_str(next);
            depth += next.matches('{').count() as i64 - next.matches('}').count() as i64;
        }
        out.push((key.trim().to_string(), value.trim().to_string()));
    }
    out
}

/// Parses `{a,b,c,d}` (or a single number) into floats.
pub fn parse_floats(value: &str) -> Option<Vec<f32>> {
    let inner = value.trim().trim_start_matches('{').trim_end_matches('}');
    inner.split(',').map(|v| v.trim().parse().ok()).collect()
}

/// The folder part of a path, with its trailing slash.
pub fn folder(path: &str) -> &str {
    &path[..path.rfind('/').map_or(0, |i| i + 1)]
}

/// Resolves `name` against `base_folder` unless it is absolute.
pub fn resolve_path(base_folder: &str, name: &str) -> String {
    if name.starts_with('/') {
        name.to_string()
    } else {
        format!("{base_folder}{name}")
    }
}

/// `{a,"",Rel}` (or one bare path) as material paths resolved against `base_folder`; empty entries
/// stay empty (they keep a slot's own material).
pub fn path_list(base_folder: &str, value: &str) -> Vec<String> {
    let inner = value.trim().trim_start_matches('{').trim_end_matches('}');
    inner
        .split(',')
        .map(|v| v.trim().trim_matches('"'))
        .map(|v| if v.is_empty() { String::new() } else { resolve_path(base_folder, v) })
        .collect()
}

/// What the entities of Packages.bin say about models that have no `Materials=` list of their own.
#[derive(Debug, Default)]
pub struct EntityMeshes {
    /// Model path → slot materials: an entity draws the model (the nearest `Mesh=` of its lineage)
    /// with the nearest `OverrideMaterial` list (or lone `Material`). An entity that names the mesh
    /// itself wins over one that inherits it; ties go to the first entity path.
    pub materials: BTreeMap<String, Vec<String>>,
    /// Models named by other `...Mesh=` keys (particle `NozzleMesh`/`EmitterMesh`, cloth
    /// `ControlMesh`): shapes the game samples or simulates rather than draws.
    pub helpers: HashSet<String>,
}

impl EntityMeshes {
    /// Reads every entity's own text once (a few seconds).
    pub fn scan(bin: &PackagesBin, texts: &mut TextReader) -> Result<Self> {
        let mut paths: Vec<&str> = bin.paths().collect();
        paths.sort_unstable();
        let mut own: HashMap<&str, (Option<String>, Option<Vec<String>>)> = HashMap::new();
        let mut helpers = HashSet::new();
        let mut materials = BTreeMap::new();
        for &p in &paths {
            let Some(t) = texts.text(p)? else { continue };
            // A few meshes keep their Materials= list in their own Packages.bin entry only
            if p.ends_with(".fbx") {
                if let Some((_, v)) = parse_properties(&t).into_iter().find(|(k, _)| k == "Materials") {
                    materials.insert(p.to_string(), path_list(folder(p), &v));
                }
                continue;
            }
            if !t.contains("Mesh=") && !t.contains("Material=") {
                continue;
            }
            let f = folder(p);
            let (mut mesh, mut mats) = (None, None);
            for (k, v) in parse_properties(&t) {
                let v = v.trim_matches('"');
                match k.as_str() {
                    "Mesh" if v.ends_with(".fbx") => mesh = Some(resolve_path(f, v)),
                    "OverrideMaterial" => mats = Some(path_list(f, v)),
                    "Material" if mats.is_none() && !v.is_empty() && !v.contains('{') => {
                        mats = Some(vec![resolve_path(f, v)]);
                    }
                    _ => {}
                }
            }
            // Particle and cloth shapes sit at any depth (inside emitter blocks)
            for (k, v) in t.lines().filter_map(|l| l.split_once('=')) {
                let (k, v) = (k.trim(), v.trim().trim_matches('"'));
                if k != "Mesh" && k.ends_with("Mesh") && v.ends_with(".fbx") {
                    helpers.insert(resolve_path(f, v));
                }
            }
            if mesh.is_some() || mats.is_some() {
                own.insert(p, (mesh, mats));
            }
        }
        // Entities naming the mesh themselves first, then those inheriting it
        for inherited in [false, true] {
            for &p in &paths {
                let (chain, _) = bin.lineage(p);
                let mut found = chain.iter().filter_map(|c| own.get(c.as_str()).map(|o| (c == p, o)));
                let Some((own_mesh, mesh)) = found.clone().find_map(|(me, o)| o.0.as_ref().map(|m| (me, m))) else {
                    continue;
                };
                if own_mesh == inherited {
                    continue;
                }
                if let Some(list) = found.find_map(|(_, o)| o.1.as_ref()).filter(|l| l.iter().any(|m| !m.is_empty())) {
                    // A list naming a material the file lacks gives way to a later complete one
                    let complete = |l: &[String]| l.iter().all(|m| m.is_empty() || bin.contains(m));
                    let slot = materials.entry(mesh.clone()).or_insert_with(|| list.clone());
                    if !complete(slot) && complete(list) {
                        slot.clone_from(list);
                    }
                }
            }
        }
        helpers.retain(|m| !materials.contains_key(m));
        Ok(Self { materials, helpers })
    }
}

/// A material with every inherited property.
#[derive(Debug, Clone, Default)]
pub struct Material {
    pub path: String,
    /// Key to (value, path of the entity that set it).
    pub props: BTreeMap<String, (String, String)>,
}

impl Material {
    /// Walks the parent chain of `path` and merges the properties, children
    /// last. `own` is extra text for the material itself: many materials keep
    /// their properties in the attribute text of their `H.Misc` entry
    /// instead of in Packages.bin; Packages.bin text wins where both set a key.
    pub fn resolve(
        bin: &PackagesBin,
        texts: &mut TextReader,
        path: &str,
        own: &str,
    ) -> Result<Self> {
        if !bin.contains(path) {
            bail!("material {path} is not in Packages.bin");
        }
        let mut chain = Vec::new();
        let mut cur = Some(path.to_string());
        while let Some(p) = cur {
            if chain.contains(&p) {
                bail!("parent chain of {path} loops");
            }
            if chain.len() > 64 {
                bail!("parent chain of {path} is deeper than 64");
            }
            cur = bin.parent(&p).map(str::to_string);
            chain.push(p);
        }
        let mut props = BTreeMap::new();
        for entity in chain.iter().rev() {
            if entity == path {
                for (k, v) in parse_properties(own) {
                    props.insert(k, (v, entity.clone()));
                }
            }
            let Some(text) = texts.text(entity)? else {
                continue;
            };
            for (k, v) in parse_properties(&text) {
                props.insert(k, (v, entity.clone()));
            }
        }
        Ok(Material {
            path: path.to_string(),
            props,
        })
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.props.get(key).map(|(v, _)| v.as_str())
    }

    /// A flag like `DIFFUSE_MAP=1`.
    pub fn flag(&self, key: &str) -> bool {
        self.get(key).is_some_and(|v| v != "0" && v != "NONE")
    }

    /// The absolute path of a `TX:<slot>` texture.
    pub fn texture(&self, slot: &str) -> Option<String> {
        let (v, owner) = self.props.get(&format!("TX:{slot}"))?;
        // `""` clears a slot an ancestor set
        (!v.trim_matches('"').is_empty()).then(|| resolve_path(folder(owner), v))
    }

    pub fn color(&self, key: &str) -> Option<[f32; 4]> {
        let v = parse_floats(self.get(key)?)?;
        Some(match v.len() {
            1 => [v[0], v[0], v[0], 1.0],
            3 => [v[0], v[1], v[2], 1.0],
            4 => [v[0], v[1], v[2], v[3]],
            _ => return None,
        })
    }

    pub fn float(&self, key: &str) -> Option<f32> {
        parse_floats(self.get(key)?)?.first().copied()
    }
}

/// Default player colours for tint masks when a material sets none
/// (a neutral grey, light grey, dark grey and gold).
pub const DEFAULT_TINTS: [[f32; 4]; 4] = [
    [0.35, 0.35, 0.35, 1.0],
    [0.8, 0.8, 0.8, 1.0],
    [0.1, 0.1, 0.1, 1.0],
    [0.84, 0.56, 0.1, 1.0],
];

/// Where a channel comes from.
#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    /// One channel (0 = R .. 3 = A) of a texture.
    Channel(String, usize),
    /// All colour channels of a texture.
    Rgb(String),
    Constant(f32),
}

/// Per-vertex tints of the tint-stack materials, picked by [`crate::model::Vertex::color`].
#[derive(Clone, Debug, PartialEq)]
pub struct VertexTints {
    /// VERTEX_ALPHA_TINT_STACK (low byte, fifths) rather than VERTEX_TINT_STACK (high byte, tenths).
    pub alpha: bool,
    /// Linear colour multipliers, one per layer.
    pub colors: Vec<[f32; 3]>,
}

/// LAYERS=X3 (TerrainPBRFillDeferred): three tileable layers, red, green and blue, blended by the
/// vertex colour's G and B (see [`crate::model::Vertex::color`]); red is the base.
#[derive(Debug, Clone, PartialEq)]
pub struct Layers {
    /// Per layer: the diffuse map (when USE_DIFFUSE_MAP_<layer>), else the pack map's G is grey albedo.
    pub diffuse: [Option<String>; 3],
    /// Pack maps: R metal (or specular), G grey albedo, B roughness.
    pub pack: [Option<String>; 3],
    pub normal: [Option<String>; 3],
    /// Height maps sharpen the green and blue blends (HEIGHT_MAP_BLENDING).
    pub height: [Option<String>; 3],
    /// `PS:LayerUV01` (red xy, green zw) and `PS:LayerUV23` (blue xy): UV0 tiling per layer.
    pub uv_scale: [[f32; 2]; 3],
    /// `PS:BlendingConstant1-3`.
    pub blending: [f32; 3],
    /// `PS:HeightMapsInverted`.
    pub inverted: [f32; 3],
    /// DETAILING=TINT_CHANNELS / TINT_MASK_PER_LAYER.
    pub tints: Option<LayerTints>,
    /// GRADIENT_TINTS=GT_BLUE_HEIGHT.
    pub gradient: Option<GradientTint>,
    /// TerrainFillDeferred LAYERS=X4: the black base layer's diffuse, normal and UV0 tiling; red,
    /// green and blue then all blend over it.
    pub black: Option<(String, Option<String>, [f32; 2])>,
    /// TerrainFillDeferred NORMALS=OCCLUSION_MAP: the layer "normal" maps hold the three
    /// Half-Life 2 basis weights, not a tangent-space normal.
    pub basis_normals: bool,
    /// TerrainLiteFillDeferred: `diffuse` holds the PackTwoMaps (albedo, roughness in alpha) and
    /// `normal` the PackMaps (normal xy, metal, height in alpha); the layers, black among them, are
    /// summed by normalised height-sharpened weights instead of lerped.
    pub lite: bool,
    /// Roughness of a layer without a pack map: TerrainFillDeferred writes none, its G-buffer
    /// roughness is the constant 1 (every permutation: `mov o1.zw, l(0,0,0,1)`, metal `o0.w = 0`).
    pub default_roughness: f32,
    /// TerrainLiteFillDeferred TERRAIN_MACRO.
    pub macro_normal: Option<MacroNormal>,
    /// TerrainLiteFillDeferred UV_TREATMEANT=TRI_PLANAR: layers projected on the world planes.
    pub tri_planar: bool,
    /// TerrainPBRFillDeferred UP_BLEND_BIAS: `PS:UpBlend` (wrap, sharpen, strength, normal-map
    /// contribution) adds the world-up facing of the base layer's normal to the blue weight.
    pub up_blend: Option<[f32; 4]>,
    /// TerrainLite AUXILIARY_TEXTURE=SPLAT_MAP: its RGB replaces the vertex weights, read at
    /// UV1 with v flipped (PS perm 1048089: `mad r0.xy, v2.zw, (1, -1), (0, 1)`).
    pub splat: Option<String>,
    /// TerrainPBRFillDeferred DROP_SHADOW_UNDER_GREEN / _BLUE (index 1 / 2): colour and strength
    /// that darken the blend beneath that layer by its weight.
    pub drop_shadow: [Option<([f32; 3], f32)>; 3],
    /// TerrainPBR VERTEX_AO: `VS:VertexAoAlpha` (see [`crate::pbr::terrain_vertex_ao`]).
    pub vertex_ao_alpha: Option<f32>,
    /// TerrainPBR EMISSIVE_MAP_GREEN/BLUE per layer.
    pub emissive: [Option<LayerEmissive>; 3],
}

/// TerrainPBR layer emission: `PS:Em*TintColor`, `*Atten`, `*Coverage`, `*Invert`.
pub type LayerEmissive = ([f32; 3], f32, f32, f32);

/// TerrainLiteFillDeferred's macro normal map.
#[derive(Debug, Clone, PartialEq)]
pub struct MacroNormal {
    pub map: String,
    /// `VS:MacroUvChannel`: read over UV1, else UV0, scaled by `VS:MacroUvScale`.
    pub uv1: bool,
    pub scale: [f32; 2],
    /// `PS:MacroStrength`: y scales the layer normals.
    pub strength: [f32; 4],
    /// `PS:MacroChannelStrength` (red, green, blue, black): the macro normal's weight per layer.
    pub channel: [f32; 4],
}

/// Per-layer tints of TerrainPBRFillDeferred, lerped across the layers like their maps and
/// multiplied (rgb doubled, 0.5 = unchanged) into the blended albedo.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerTints {
    /// Per layer (red, green, blue) four colours. TINT_MASK_PER_LAYER (cb53-64,
    /// `PS:TintColor<Layer>0-3`) picks them by the layer pack map's alpha in its four UV quadrants;
    /// TINT_CHANNELS (cb11-13, `PS:TintColor0-2`, one per layer) uses colour 0 alone.
    pub colors: [[[f32; 4]; 4]; 3],
    pub quadrants: bool,
    /// TINT_CHANNELS X3 starts from `PS:TintColor3` (cb14) and lerps to the red tint by vertex R.
    pub black: [f32; 4],
    /// The tint's alpha multiplies roughness (cb109 bit 0; taken from TINT_MASK_AFFECTS_SPECULAR).
    pub roughness: bool,
}

/// GT_BLUE_HEIGHT: the blue layer's height map, sampled at UV0 x `PS:TintGradientUvScales`,
/// picks between `PS:GradientTintColor0-3` (cb89-92); the albedo is scaled by
/// `1 + strength * (2 * tint - 1)` with `PS:TintGradientChannelStrength` (cb99) lerped per layer.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientTint {
    pub height: Option<String>,
    pub colors: [[f32; 4]; 4],
    pub uv_scale: [f32; 2],
    pub strength: [f32; 3],
}

/// The [`LayerTints`] of a material, if its DETAILING has them.
fn layer_tints(m: &Material) -> Option<LayerTints> {
    const LAYER: [&str; 3] = ["Red", "Green", "Blue"];
    const NEUTRAL: [f32; 4] = [0.5, 0.5, 0.5, 1.0];
    let c = |k: String| m.color(&k).unwrap_or(NEUTRAL);
    let quadrants = match m.get("DETAILING") {
        Some("TINT_CHANNELS") => false,
        Some("TINT_MASK_PER_LAYER") => true,
        _ => return None,
    };
    let colors = std::array::from_fn(|k| {
        std::array::from_fn(|i| match (quadrants, i) {
            (true, _) => c(format!("PS:TintColor{}{i}", LAYER[k])),
            (false, 0) => c(format!("PS:TintColor{k}")),
            _ => NEUTRAL,
        })
    });
    let black = if quadrants { NEUTRAL } else { c("PS:TintColor3".into()) };
    Some(LayerTints { colors, quadrants, black, roughness: m.flag("TINT_MASK_AFFECTS_SPECULAR") })
}

/// The [`GradientTint`] of a material with GRADIENT_TINTS=GT_BLUE_HEIGHT.
fn gradient_tint(m: &Material, height: Option<String>) -> Option<GradientTint> {
    (m.get("GRADIENT_TINTS") == Some("GT_BLUE_HEIGHT")).then(|| {
        let uv = m.get("PS:TintGradientUvScales").and_then(parse_floats).unwrap_or_default();
        let s = m.color("PS:TintGradientChannelStrength").unwrap_or([1.0; 4]);
        GradientTint {
            height,
            colors: std::array::from_fn(|i| {
                m.color(&format!("PS:GradientTintColor{i}")).unwrap_or([0.5, 0.5, 0.5, 1.0])
            }),
            uv_scale: [uv.first().copied().unwrap_or(1.0), uv.get(1).or(uv.first()).copied().unwrap_or(1.0)],
            strength: [s[0], s[1], s[2]],
        }
    })
}

/// CharacterPBRDetailDeferred LAYERS=X3/X4: a per-mesh pack map (R specular or metal, G grey albedo,
/// B roughness, alpha the four tint masks in quadrants) detailed by tileable normal maps whose alpha is
/// a micro cavity, blended by TX:DetailMask (DETAIL_MASK_RGBA) or else by the tint quadrants. Order of
/// every `[_; 4]`: red, green, blue, alpha; the first is faded out where the mask's red is clear.
#[derive(Debug, Clone, PartialEq)]
pub struct PbrDetail {
    pub macro_pack: String,
    pub detail_mask: Option<String>,
    /// DIFFUSE_MAP: TX:DiffuseMap replaces the pack map's grey albedo.
    pub diffuse: Option<String>,
    pub normal: [Option<String>; 4],
    /// PS:UvScaleRedGreen / UvScaleBlueAlpha.
    pub uv_scale: [[f32; 2]; 4],
    pub normal_strength: [f32; 4],
    /// PS:MicroCavityAoStrength, MicroCavityRoughnessMultiplier, MicroCavitySpecularMultiplier.
    pub cavity: [[f32; 4]; 3],
    /// SPECULARMAP_IS_METALMAP: the pack map's red is metalness rather than specular.
    pub metal: bool,
    /// LAYERS=X1..X4: how many of the red, green, blue, alpha layers the shader samples.
    pub layers: usize,
}

/// CharacterFillDeferred LAYERS=X4: four tileable materials (black, red, green, blue) blended by the
/// tint or material mask, weathered by the per-mesh details map (R scratch, G grime, A macro roughness).
/// Order of every `[_; 4]`: black, red, green, blue; `[_; 5]` adds the untintable values last.
#[derive(Debug, Clone, PartialEq)]
pub struct CharX4 {
    pub details: Option<String>,
    /// TX:MaterialMask, which picks the layers instead of the tint mask (MATERIAL_MASK=RGB/RGBA).
    pub material_mask: Option<String>,
    /// The mask's channels holding the red, green and blue layer weights (0 = R).
    pub weight_channels: [usize; 3],
    /// TINT_PACK=TINT_MASK_RGBA: BaseTintColor under TintColor0-3 by R, G, B, A; else TintColor0 under 1-3 by R, G, B.
    pub tint_rgba: bool,
    /// TX:<Layer>PackMap: R specular (or metal), G grey albedo, B roughness.
    pub pack: [Option<String>; 4],
    pub normal: [Option<String>; 4],
    /// PS:UvScale01 / UvScale23: UV0 tiling per layer.
    pub uv_scale: [[f32; 2]; 4],
    /// PS:<Layer>Params: scratch diffuse atten, painted, scratch roughness, workflow (> 0.5 metal).
    pub params: [[f32; 4]; 4],
    /// PS:GrimeTintColor<Layer> (w: multiply rather than replace), then PS:GrimeTintColor.
    pub grime_tint: [[f32; 4]; 5],
    pub grime_roughness: [f32; 5],
    pub layer_normal_strength: [f32; 4],
    /// PS:ScratchGrimeNormalStrength: scratch, grime, flatten amount.
    pub scratch_grime_normal: [f32; 3],
    /// PS:UntintableMetalness, UntintableRoughness, UntintableValueStrength.
    pub untintable: [f32; 3],
    pub grime_affects_metalness: f32,
    pub grime_specular_addition: f32,
    pub clamp_tint: f32,
    /// MACRO_ROUGHNESS: the details map's alpha is a roughness floor.
    pub macro_roughness: bool,
    /// `PS:CurvatureStrength` (0 with `VERTEX_AO`): occlusion is lerp(1, details blue, this).
    pub curvature: f32,
    /// Tileable layers over black: 1 for LAYERS=X1, 2 for X2, else 3 (red, green, blue).
    pub layers: usize,
    /// OPACITY: TX:OpacityMask red, clipped at AlphaTestValue (permutation 43634B, t12 vs cb0[65].x).
    pub opacity: Option<String>,
}

/// Where the four tint mask layers are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskLayout {
    /// A `_t` texture: layers in R, G, B, A.
    Channels,
    /// `DETAILING=TINT_MASK_PACK_MAP`: the pack map's alpha holds the four
    /// layers as a 2x2 grid of half-size copies, R top-left, G top-right,
    /// B bottom-left, A bottom-right.
    PackAlphaQuadrants,
    /// `DETAILING=TINT_COLOR(_BLEND)`: one tint, `PS:TintColor`, weighted by the mask's alpha.
    Alpha,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tint {
    pub mask: String,
    pub layout: MaskLayout,
    pub colors: [[f32; 4]; 4],
    /// `PS:BaseTintColor` (shader group "Untintable"): the tint where no mask is set; 0.5 = unchanged.
    pub base: [f32; 3],
    /// True when the material sets no `PS:TintColor*` and [`DEFAULT_TINTS`] are used.
    pub default_colors: bool,
}

/// How to turn a material into glTF PBR inputs (see docs/MATERIALS.md for what is guessed).
#[derive(Debug, Clone)]
pub struct Plan {
    pub name: String,
    /// Albedo before tinting: a colour texture, a grey channel, or `diffuse_color`.
    pub albedo: Source,
    pub diffuse_color: [f32; 4],
    /// Tint mask (R, G, B, A layered bottom to top) and the four colours.
    pub tint: Option<Tint>,
    pub roughness: Source,
    /// Metal mask, or specular level when `specular_workflow` is set.
    pub metalness: Source,
    /// `SPECULARMAP_IS_METALMAP=0`: the metal source holds specular intensity.
    pub specular_workflow: bool,
    pub normal: Option<String>,
    /// Emissive texture, whether only its red channel is used, and its colour.
    pub emissive: Option<(String, bool, [f32; 3])>,
    /// `EMISSIVE_FX=EMISSIVE_MULTI_TINT`: the emission takes the player's energy colours.
    pub multi_tint_emission: bool,
    /// `PS:EmissiveTintColorLo`, the colour of dim emission when the material tints it with two colours.
    pub emissive_lo: [f32; 3],
    /// `PS:EmissiveTintColor.w`: the map values above this are faded out (1.0 keeps everything).
    pub emissive_cutoff: f32,
    /// `PS:EmissiveMapAtten`: the emission is multiplied by this (8 on Excalibur).
    pub emissive_atten: f32,
    /// Features seen but not reproduced, for reports.
    pub unsupported: Vec<String>,
    /// `PS:HairTintColor`: hair/fur cards, white strands on black; luminance is coverage, colour is this tint.
    pub hair_tint: Option<[f32; 3]>,
    /// SkinFillB DETAILING=PACKED_TEXTURE_DETAIL_DIFFUSE: the diffuse map's alpha tiled by
    /// (DiffuseDetailUvScale / UvScale), x 2 x DiffuseDetailMinMaxIntensity.z, multiplies the albedo.
    pub detail_diffuse: Option<([f32; 2], f32)>,
    /// `DETAILING=HAIR_DETAILS` (HairFillDeferred 180C8001): `PS:HairDetailsParams`, the strengths of
    /// the diffuse map's depth (R), AO (G), roots (B) and opacity (A) channels.
    pub hair_details: Option<[f32; 4]>,
    /// `DETAILING=EYE_TINT` (EyeFillDeferred 18361): see [`EyeTint`].
    pub eye_tint: Option<EyeTint>,
    /// `SKIN_ALBEDO=HEMO_MELANIN` (SkinDetailFillDeferred 12401): the albedo source is `TX:HemoMap`;
    /// see [`Hemo`].
    pub hemo: Option<Hemo>,
    /// `DETAILING=LUT_TINT` (PBRVegetationFillDeferred 20009131008013): see [`LutTint`].
    pub lut_tint: Option<LutTint>,
    /// VERTEX_TINT_STACK and VERTEX_ALPHA_TINT_STACK: the colour multiplier of each stack layer
    /// (VS:BaseTintColor, then VS:TintColor0-3), chosen per vertex (see `Vertex::stack`).
    pub vertex_tints: Option<VertexTints>,
    /// LAYERS=X3 blending, baked over the second UV set when the mesh has one; `albedo` and
    /// `normal` then hold the red layer alone, for previews without geometry.
    pub layers: Option<Layers>,
    /// ArchitecturalFillDeferred vertex tint stacks, baked over UV1 (see [`crate::envbake`]).
    pub arch: Option<crate::envbake::Arch>,
    /// PBRFillDeferred two-layer pack-map blends, baked over UV1.
    pub blend: Option<crate::envbake::Blend>,
    /// RockFillDeferred detail/extra-layer blends, baked over UV1.
    pub rock: Option<crate::envbake::Rock>,
    /// Unlit effect materials (CombinerFXFill, SkyboxFill, Emissive.hlsl), baked at time 0.
    pub fx: Option<crate::fxbake::Fx>,
    /// ParallaxWindowDeferred windows, baked over UV0 as seen head-on.
    pub parallax: Option<crate::envbake::Parallax>,
    /// CharacterFillDeferred X4 layering; `tint` then holds the character tint mask and colours.
    pub char_x4: Option<CharX4>,
    /// CharacterPBRDetailDeferred X3/X4 detailing; `tint` then holds the pack map's alpha quadrants.
    pub pbr_detail: Option<PbrDetail>,
    /// CharacterFillDeferred emission (its red channel always, Lo/Hi always; see [`CharEmission`]).
    pub char_emission: Option<CharEmission>,
    /// AlphaTest=1 over a DiffuseMap albedo, or hair: base colour alpha below this is cut.
    pub alpha_cutoff: Option<f32>,
    /// VERTEX_AO: occlusion is the mesh's vertex AO byte (see [`crate::pbr::apply_vertex_ao`]).
    pub vertex_ao: bool,
    /// Power on occlusion: hair's PS:AOPower (HairFillDeferred cb61.x), else 1.
    pub ao_power: f32,
    /// PlanetPBRFlowFillDeferred: flowing layers, baked as the frame at time 0.
    pub planet: Option<Planet>,
    /// UV0 tiling (scale, offset) of the maps the plain bake reads, for KHR_texture_transform.
    pub uv_transform: Option<([f32; 2], [f32; 2])>,
    /// Linear multiplier on the albedo texture (glTF base colour factor).
    pub albedo_scale: [f32; 3],
}

/// One PlanetPBRFlowFillDeferred layer: its colour (or pack) and normal maps, sampled at
/// `uv * tiles + flow * phase * amount`, the flow vectors from `flow` at `uv * flow_tiles`.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanetLayer {
    pub map: String,
    pub normal: Option<String>,
    pub flow: Option<String>,
    pub flow_tiles: [f32; 2],
    pub tiles: [f32; 2],
    pub amount: f32,
}

/// PlanetPBRFlowFillDeferred (PS perms 5/15 one layer, D/1D two): layer one, and with
/// BLENDS=LAYERS_X2 layer two over it by `mask` (HeightMap red); flow phase from `noise` red.
#[derive(Debug, Clone, PartialEq)]
pub struct Planet {
    pub layers: [Option<PlanetLayer>; 2],
    pub noise: Option<String>,
    pub mask: Option<String>,
    /// AUTHORED_AS_PACKMAP: maps are pack maps (R specular, G albedo, B roughness).
    pub packmap: bool,
    /// `PS:DiffuseColor`, `PS:DiffuseColorTwo`.
    pub colors: [[f32; 3]; 2],
    /// `PS:SpecularColor` and `PS:Roughness` (AUTHORED_AS_DIFFUSE).
    pub specular: [f32; 3],
    pub roughness: f32,
}

fn planet(m: &Material, tex: &impl Fn(&str) -> Option<String>) -> Option<Planet> {
    if !m.get("Shader2").is_some_and(|s| s.ends_with("/PlanetPBRFlowFillDeferred.hlsl")) {
        return None;
    }
    let packmap = m.get("AUTHORING") != Some("AUTHORED_AS_DIFFUSE");
    let c = |k: &str, d: [f32; 4]| m.color(k).unwrap_or(d);
    let layer = |suffix: &str, flow_key: &str, tiles_key: &str, amount_key: &str| {
        let map = tex(&format!("{}{suffix}", if packmap { "PackMap" } else { "DiffuseMap" }))?;
        let (f, t) = (c(flow_key, [1.0; 4]), c(tiles_key, [1.0; 4]));
        Some(PlanetLayer {
            map,
            normal: tex(&format!("NormalMap{suffix}")),
            flow: tex(&format!("FlowMap{suffix}")),
            flow_tiles: [f[0], f[1]],
            tiles: [t[0], t[1]],
            amount: m.float(amount_key).unwrap_or(0.0),
        })
    };
    let two = m.get("BLENDS") == Some("LAYERS_X2");
    let one = layer("", "PS:FlowMapTilesPan", "PS:LayerOneTilesPan", "PS:FlowAmount")?;
    let rgb = |v: [f32; 4]| [v[0], v[1], v[2]];
    Some(Planet {
        layers: [
            Some(one),
            two.then(|| layer("1", "PS:FlowMapTwoTilesPan", "PS:LayerTwoTilesPan", "PS:FlowTwoAmount")).flatten(),
        ],
        noise: tex("FlowNoise"),
        mask: two.then(|| tex("HeightMap")).flatten(),
        packmap,
        colors: [rgb(c("PS:DiffuseColor", [1.0; 4])), rgb(c("PS:DiffuseColorTwo", [1.0; 4]))],
        specular: rgb(c("PS:SpecularColor", [0.0; 4])),
        roughness: m.float("PS:Roughness").unwrap_or(0.5),
    })
}

/// EyeFillDeferred `EYE_TINT`: the iris (a disc of `PS:IrisRadius` around UV 0.5) is tinted by
/// `PS:TintColor0` (outer) and `PS:TintColor1` (inner, picked by the diffuse map's green); the
/// albedo loses what `PS:SpecularColor` reflects.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeTint {
    pub outer: [f32; 3],
    pub inner: [f32; 3],
    pub iris_radius: f32,
    pub specular: [f32; 3],
}

/// PBRVegetationFillDeferred `LUT_TINT`: u = saturate((mask.r - 0.5) LutSpread + LutCenter) picks a
/// colour from the level's vegetation LUT (row 0); albedo ×= 2 lerp(0.5, lut, mask.g LutStrength).
/// The per-pivot random shift (LutPivotRandomness) is taken at its mean, 0.
#[derive(Debug, Clone, PartialEq)]
pub struct LutTint {
    pub mask: String,
    pub lut: String,
    pub center: f32,
    pub spread: f32,
    pub strength: f32,
}

/// Duviri's default `vegetationTintLUT` (DuviriPostProcessLevelInfo, also Zariman's).
/// shortcut: one LUT for every level; the mood LUTs (Angry, Happy, ...) swap at runtime.
pub const VEGETATION_LUT: &str = "/Lotus/Objects/Duviri/Textures/DUVxForestCalmLUT_d.png";

/// SkinDetailFillDeferred `SKIN_ALBEDO=HEMO_MELANIN`: skin colour from Beer-Lambert absorption of
/// haemoglobin (HemoMap red) and melanin (green), with veins (blue) mixed into the haemoglobin colour.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hemo {
    pub hemo_color: [f32; 3],
    pub hemo_amount: f32,
    pub hemo_cavity: f32,
    pub mel_color: [f32; 3],
    pub mel_flatten: f32,
    pub mel_amount: f32,
    pub veins: [f32; 4],
    pub tone: [f32; 3],
}

/// How CharacterFillDeferred colours its emissive map (pixel shader permutations 3624F, 362CF).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CharEmission {
    /// `PS:EmissiveTintColorLo.w`: how far the colour follows the map value from Hi towards Lo.
    pub lo_w: f32,
    /// `EMISSIVE_MASK`: (`PS:EmissivePan.z`, `PS:EmissiveMaskBlend`); the green channel, tiled by the
    /// first and panned over time, masks the emission. The bake takes the frame at time 0.
    pub mask: Option<(f32, f32)>,
}

/// EffectsPBRFillDeferred's albedo multiplier (permutation 20001): 2 lerp(lerp(0.5, tint, switch),
/// secondary, w).
pub fn effects_tint(tint: [f32; 4], switch: f32, secondary: [f32; 4], w: f32) -> [f32; 3] {
    std::array::from_fn(|k| {
        let t = 0.5 + (tint[k] - 0.5) * switch;
        2.0 * (t + (secondary[k] - t) * w)
    })
}

impl Plan {
    /// Picks textures from a resolved material; `exists` says whether a texture path is in H.Texture.
    pub fn new(m: &Material, exists: impl Fn(&str) -> bool) -> Plan {
        if std::env::var_os("WF_MATDUMP").is_some() {
            for (k, (v, o)) in &m.props {
                eprintln!("  {k}={v}   <{o}>");
            }
        }
        let tex = |slot: &str| m.texture(slot).filter(|t| exists(t));
        let mut unsupported = Vec::new();
        let family = |f: &str| m.props.iter().any(|(k, (v, _))| k.starts_with("Shader") && v.ends_with(f));
        // SnowFillDeferred (permutations 405, 2405) always samples TX:PackMap (t0): R metal, G grey
        // albedo, B roughness, like the other pack maps; TX:PackMap1 (the snow layer) is never read
        let snow = family("/SnowFillDeferred.hlsl");
        // EffectsPBRFillDeferred (permutations 20001, 10000401): the same pack map and TX:NormalMap
        // at UV0 x PS:UvScale.xy, TX:DiffuseMap instead of pack G when USE_DIFFUSE_MAP=1
        let effects = family("/EffectsPBRFillDeferred.hlsl");
        // IceFillDeferred (permutation 1): pack map t0 and TX:NormalMap t1 at UV0 x PS:UvScale.xy,
        // albedo pack G x DiffuseColor (cb4); the core maps behind it are parallax-offset by the view
        let ice = family("/IceFillDeferred.hlsl");
        // PACK_MAP_BLEND blends PackMap with PackMap1; the first one stands for both
        let packmap = (matches!(m.get("PACKMAP"), Some("PACK_MAP" | "PACK_MAP_BLEND")) || m.flag("PACK_MAP") || snow || effects || ice)
            .then(|| tex("PackMap"))
            .flatten()
            // ParallaxWindowDeferred (permutation 133): TX:GlassPackMap is a pack map with the
            // tint quadrants in alpha; the room and curtain layers behind it depend on the view
            .or_else(|| (m.get("DETAILING") == Some("TINT_MASK_PACKMAP")).then(|| tex("GlassPackMap")).flatten());
        let roughness_const = m.float("PS:Roughness").unwrap_or(0.5);
        // Pack map channels, worked out from the content: R = metal mask (specular level
        // when SPECULARMAP_IS_METALMAP=0), G = grey albedo (0.99 correlation with the
        // luminance of a diffuse map made for the same mesh), B = roughness, A = tint
        // mask quadrants for TINT_MASK_PACK_MAP. Separate maps win where enabled.
        let specular_workflow = !m.flag("SPECULARMAP_IS_METALMAP");
        let from_pack = |c: usize| packmap.clone().map(|p| Source::Channel(p, c));
        // PBRFillDeferred without a pack map (permutation 11) samples only TX:DiffuseMap (t4) as
        // the albedo, whatever DIFFUSE_MAP says
        let plain_pbr = packmap.is_none() && m.get("PACKMAP").is_none_or(|v| v == "NONE") && family("/PBRFillDeferred.hlsl");
        // SkinFillB / SkinDetailFill always sample TX:DiffuseMap (t0) rgb (permutation 4000003);
        // SkinFillB DETAILING=PACKED_TEXTURE* packs it instead: G albedo, A tint quadrants (8281041)
        let skin = family("/SkinFillBDeferred.hlsl") || family("/SkinDetailFillDeferred.hlsl");
        // MetalFill DETAILING=PACKED_TEXTURE (permutation 10320001) packs DiffuseMap the same way, untiled
        // SkinFillB 201001: albedo = g x 2 x alpha(UV x DiffuseDetailUvScale) x Intensity near the
        // camera, fading to g between DiffuseDetailMinMaxIntensity.x and .y metres; baked near
        let detail_diffuse = (skin && m.get("DETAILING") == Some("PACKED_TEXTURE_DETAIL_DIFFUSE")).then(|| {
            let uv = m.color("PS:UvScale").unwrap_or([1.0; 4]);
            let d = m.get("PS:DiffuseDetailUvScale").and_then(parse_floats).filter(|v| v.len() >= 2).unwrap_or(vec![1.0, 1.0]);
            let k = m.color("PS:DiffuseDetailMinMaxIntensity").map_or(1.0, |c| c[2]);
            ([d[0] / uv[0].max(1e-3), d[1] / uv[1].max(1e-3)], k)
        });
        let skin_packed = (skin || family("/MetalFillDeferred.hlsl")) && m.get("DETAILING").is_some_and(|d| d.starts_with("PACKED_TEXTURE"));
        let mut albedo = (m.flag("DIFFUSE_MAP") || plain_pbr || (effects && m.flag("USE_DIFFUSE_MAP")) || skin || skin_packed)
            .then(|| tex("DiffuseMap"))
            .flatten()
            .map(|t| if skin_packed { Source::Channel(t, 1) } else { Source::Rgb(t) })
            .or_else(|| from_pack(1))
            .unwrap_or(Source::Constant(1.0));
        let hemo_map = (skin && m.get("SKIN_ALBEDO") == Some("HEMO_MELANIN")).then(|| tex("HemoMap")).flatten();
        if let Some(t) = &hemo_map {
            albedo = Source::Rgb(t.clone());
        }
        let roughness = m
            .flag("ROUGHNESS_MAP")
            .then(|| tex("RoughnessMap"))
            .flatten()
            .map(|t| Source::Channel(t, 0))
            .or_else(|| from_pack(2))
            .unwrap_or(Source::Constant(roughness_const));
        let metalness = m
            .flag("SPECULAR_MAP")
            .then(|| tex("SpecularMap"))
            .flatten()
            .map(|t| Source::Channel(t, 0))
            .or_else(|| from_pack(0))
            .unwrap_or(Source::Constant(0.0));
        // CharacterPBRDetail layering, X3 (Sentients) or X4: tileable layers picked by a character tint mask
        // CharacterFillDeferred also has X1 (black + red) and X2 (+ green), e.g. permutation 420B
        // CharacterPBRDetail X1/X2 likewise sample only the first layer(s)
        let char_fill_x12 = matches!(m.get("LAYERS"), Some("X1" | "X2"))
            && m.get("Shader2").is_some_and(|s| s.ends_with("/CharacterFillDeferred.hlsl") || s.ends_with("/CharacterPBRDetailDeferred.hlsl"));
        let char_layers = (char_fill_x12 || matches!(m.get("LAYERS"), Some("X3" | "X4")))
            && ["CharacterTintMask", "DetailsAoMap", "MacroPackMap"]
                .iter()
                .any(|k| tex(k).is_some());
        // CharacterPBRDetail (X4) shaders always sample TX:NormalMap; they carry no NORMALS key
        let mut normal = (m.get("NORMALS") == Some("NORMAL_MAP")
            || m.flag("NORMAL_MAP")
            || (char_layers && m.get("NORMALS").is_none())
            // SnowFillDeferred: TX:NormalMap (t1) at the pack map's UV
            || snow
            || effects
            || ice)
        .then(|| tex("NormalMap"))
        .flatten()
        .or_else(|| (m.get("DETAILING") == Some("TINT_MASK_PACKMAP")).then(|| tex("GlassNormalMap")).flatten());
        // SkinFillB / SkinDetailFill: t0 is TX:MacroNormalMap (rg); the pores array detail is left out
        if skin {
            normal = normal.or_else(|| tex("MacroNormalMap"));
        }
        // Liquids have no colour map: a refracting surface over scrolling normal maps. Their first
        // normal map and reflection roughness stand in; shortcut: RefractionTintColor stands for
        // the refraction, an opaque approximation of a transparent surface
        let liquid = m.get("Shader2").is_some_and(|s| {
            ["/WaterDeferred.hlsl", "/OceanDeferred.hlsl", "/DeimosGooDeferred.hlsl", "/VenusCoolantDeferred.hlsl"]
                .iter()
                .any(|f| s.ends_with(f))
        });
        // SludgeDeferred: same idea, its colour is the vertex constant VS:BaseColor
        // shortcut: VS:TintColor's ripple shading is left out, refine from the Sludge shaders if it shows
        let sludge = family("/SludgeDeferred.hlsl");
        let liquid = liquid || sludge;
        let roughness = if liquid {
            normal = normal.or_else(|| tex("NormalMap0"));
            Source::Constant(m.float("PS:ReflectionRoughness").unwrap_or(0.08))
        } else {
            roughness
        };
        const LAYER: [&str; 3] = ["Red", "Green", "Blue"];
        let layers = (!char_layers && m.get("LAYERS").is_some())
            .then(|| {
                let slot = |k: usize, s: &str| tex(&format!("Layer_{}_{s}", LAYER[k]));
                let uv = |key: &str, d: [f32; 4]| m.color(key).unwrap_or(d);
                let inverted = uv("PS:HeightMapsInverted", [0.0; 4]);
                // The shader samples only the layers LAYERS names: X2 green and blue (green the base),
                // X3 red, green and blue (red the base), X4 those over black
                let layers = m.get("LAYERS").unwrap_or_default();
                let shader = |s: &str| m.get("Shader2").is_some_and(|v| v.ends_with(s));
                // TerrainFillDeferred (legacy, no pack maps): diffuse always, VS:LayerUV01 = black xy,
                // red zw, VS:LayerUV23 = green xy, blue zw (VS: o2 = uv * cb10, o3 = uv * cb11)
                let legacy = shader("/TerrainFillDeferred.hlsl");
                // TerrainLiteFillDeferred: black, red, green, blue (X2 black and red, X3 to green), each
                // a PackMap (normal xy, metal, height) and a PackTwoMap (albedo, roughness); the same
                // UV layout from PS:LayerUV01/23 (PS: uv * cb0, uv * cb1)
                let lite = shader("/TerrainLiteFillDeferred.hlsl");
                let pbr = shader("/TerrainPBRFillDeferred.hlsl");
                let used = |k: usize| match (lite, layers) {
                    (true, "X2") => k < 1,
                    (true, "X3") => k < 2,
                    (_, l) => l != "X2" || k > 0,
                };
                let basis_normals = legacy && m.get("NORMALS") == Some("OCCLUSION_MAP");
                let (diffuse_key, normal_key) = match () {
                    _ if lite => ("PackTwoMap", "PackMap"),
                    _ if basis_normals => ("DiffuseMap", "OcclusionMap"),
                    _ => ("DiffuseMap", "NormalMap"),
                };
                let (uv01, uv_scale) = if legacy || lite {
                    let p = if lite { "PS" } else { "VS" };
                    let (a, b) = (uv(&format!("{p}:LayerUV01"), [1.0; 4]), uv(&format!("{p}:LayerUV23"), [1.0; 4]));
                    (a, [[a[2], a[3]], [b[0], b[1]], [b[2], b[3]]])
                } else {
                    let (a, b) = (uv("PS:LayerUV01", [1.0; 4]), uv("PS:LayerUV23", [1.0; 4]));
                    (a, [[a[0], a[1]], [a[2], a[3]], [b[0], b[1]]])
                };
                let l = Layers {
                    diffuse: std::array::from_fn(|k| {
                        (used(k)
                            && (legacy || lite || m.flag(&format!("USE_DIFFUSE_MAP_{}", LAYER[k].to_uppercase()))))
                        .then(|| slot(k, diffuse_key))
                        .flatten()
                    }),
                    pack: std::array::from_fn(|k| (used(k) && !lite).then(|| slot(k, "PackMap")).flatten()),
                    normal: std::array::from_fn(|k| used(k).then(|| slot(k, normal_key)).flatten()),
                    height: std::array::from_fn(|k| {
                        (used(k) && m.flag("HEIGHT_MAP_BLENDING")).then(|| slot(k, "HeightMap")).flatten()
                    }),
                    uv_scale,
                    blending: std::array::from_fn(|k| {
                        m.float(&format!("PS:BlendingConstant{}", k + 1)).unwrap_or(0.5)
                    }),
                    inverted: [inverted[0], inverted[1], inverted[2]],
                    tints: layer_tints(m),
                    gradient: gradient_tint(m, slot(2, "HeightMap")),
                    black: ((legacy && layers == "X4") || lite)
                        .then(|| tex(&format!("Layer_Black_{diffuse_key}")))
                        .flatten()
                        .map(|d| (d, tex(&format!("Layer_Black_{normal_key}")), [uv01[0], uv01[1]])),
                    basis_normals,
                    lite,
                    default_roughness: if legacy { 1.0 } else { 0.5 },
                    tri_planar: lite && m.get("UV_TREATMEANT") == Some("TRI_PLANAR"),
                    // shortcut: defaults the materials leave out are the common authored values
                    // (UpBlend {0,1,1,0.25}, colour w 0.25, strength 1), not read from the shader
                    up_blend: (pbr && m.flag("UP_BLEND_BIAS")).then(|| uv("PS:UpBlend", [0.0, 1.0, 1.0, 0.25])),
                    splat: (lite && m.get("AUXILIARY_TEXTURE") == Some("SPLAT_MAP")).then(|| tex("SplatMap")).flatten(),
                    drop_shadow: {
                        let ds = |flag: &str, color: &str, strength: &str| {
                            (pbr && m.flag(flag)).then(|| {
                                let c = uv(color, [0.5, 0.5, 0.5, 0.25]);
                                ([c[0], c[1], c[2]], m.float(strength).unwrap_or(1.0))
                            })
                        };
                        [
                            None,
                            ds("DROP_SHADOW_UNDER_GREEN", "PS:DropShadowGreenColor", "PS:DropShadowGreenStrength"),
                            ds("DROP_SHADOW_UNDER_BLUE", "PS:DropShadowColor", "PS:DropShadowStrength"),
                        ]
                    },
                    vertex_ao_alpha: (pbr && m.flag("VERTEX_AO")).then(|| m.float("VS:VertexAoAlpha").unwrap_or(0.0)),
                    // shortcut: tint/atten defaults (white, 1) are assumed, not read from the shader;
                    // EMISSIVE_MAP_RED compiles to no code in every shipped permutation
                    emissive: {
                        let em = |flag: &str, c: &str| {
                            (pbr && m.flag(flag)).then(|| {
                                let t = uv(&format!("PS:Em{c}TintColor"), [1.0; 4]);
                                let f = |k: &str, d: f32| m.float(&format!("PS:Em{c}{k}")).unwrap_or(d);
                                ([t[0], t[1], t[2]], f("Atten", 1.0), f("Coverage", 0.0), f("Invert", 0.0))
                            })
                        };
                        [None, em("EMISSIVE_MAP_GREEN", "Green"), em("EMISSIVE_MAP_BLUE", "Blue")]
                    },
                    macro_normal: (lite && m.flag("TERRAIN_MACRO")).then(|| tex("TerrainMacroMap")).flatten().map(|t| {
                        let s = uv("VS:MacroUvScale", [1.0; 4]);
                        let ms = uv("PS:MacroStrength", [1.0; 4]);
                        MacroNormal {
                            map: t,
                            uv1: uv("VS:MacroUvChannel", [1.0; 4])[0] != 0.0,
                            scale: [s[0], s[1]],
                            strength: ms,
                            channel: uv("PS:MacroChannelStrength", [1.0; 4]),
                        }
                    }),
                };
                (l.diffuse.iter().chain(&l.pack).any(Option::is_some)).then_some(l)
            })
            .flatten();
        if albedo == Source::Constant(1.0) && m.get("LAYERS").is_some() {
            // Without geometry (or a second UV set) the red layer stands for the blend
            if let Some(t) = tex("Layer_Red_DiffuseMap").or_else(|| tex("Layer_Green_DiffuseMap")) {
                albedo = Source::Rgb(t);
                normal = normal
                    .or_else(|| tex("Layer_Red_NormalMap"))
                    .or_else(|| tex("Layer_Green_NormalMap"));
                if layers.is_none() {
                    unsupported.push("layer blending (first layer only)".into());
                }
            }
        }
        // Environment fallback (rock / structural / blend shaders): first usable colour texture we know the layout of.
        // shortcut: ignores tiling scale and layer blending, so tileable detail maps show at 1x; fine for previews.
        // liquids are coloured by their tint constant; their foam map is not a base colour
        if albedo == Source::Constant(1.0) && !char_layers && !liquid {
            let rgb = [
                "DetailOnePackMapOne",
                "Layer_Red_DiffuseMap",
                "DiffuseMap1",
                "BaseDiffuseMap",
            ];
            let grey = [
                "PackMap",
                "PackMap1",
                "UvOnePackMap",
                "UvTwoPackMap",
                "Layer_Red_PackMap",
                "Layer_Green_PackMap",
                "Layer_Blue_PackMap",
                "MacroPackMap",
            ];
            if let Some(t) = rgb.iter().find_map(|k| tex(k)) {
                albedo = Source::Rgb(t);
            } else if let Some(t) = grey.iter().find_map(|k| tex(k)) {
                albedo = Source::Channel(t, 1);
            } else if let Some(t) = m
                .props
                .keys()
                .filter_map(|k| k.strip_prefix("TX:"))
                .filter(|k| k.contains("Diffuse"))
                .find_map(&tex)
            {
                albedo = Source::Rgb(t);
            } else if let Some(t) = m
                .props
                .keys()
                .filter_map(|k| k.strip_prefix("TX:"))
                .filter(|k| k.contains("PackMap"))
                .find_map(&tex)
            {
                albedo = Source::Channel(t, 1);
            }
            // HairFillDeferred's DiffuseMap is its only colour map, not a layer; layered materials
            // bake their blend over UV1, so this texture only stands in without UV1
            let hair = m.get("Shader2").is_some_and(|s| s.ends_with("/HairFillDeferred.hlsl"));
            if albedo != Source::Constant(1.0) && !hair && layers.is_none() && planet(m, &tex).is_none() {
                unsupported.push("environment layers (first layer only)".into());
            }
            normal = normal.or_else(|| {
                ["ShapeNormal", "NormalMap", "NormalMap1"]
                    .iter()
                    .find_map(|k| tex(k))
            });
        }
        // Character X4 layering (newer frames): four tileable layers blended by TX:CharacterTintMask,
        // with the per-mesh detail map's blue channel as AO. Approximate as AO-shaded grey tinted per layer.
        let pbr_detail = (char_layers
            && m.get("Shader2").is_some_and(|s| s.ends_with("/CharacterPBRDetailDeferred.hlsl")))
        .then(|| tex("MacroPackMap"))
        .flatten()
        .map(|macro_pack| {
            const L: [&str; 4] = ["Red", "Green", "Blue", "Alpha"];
            let c = |k: &str| m.color(&format!("PS:{k}")).unwrap_or([1.0; 4]);
            let (rg, ba) = (c("UvScaleRedGreen"), c("UvScaleBlueAlpha"));
            PbrDetail {
                macro_pack,
                detail_mask: (m.get("DETAIL_MASK").is_some_and(|v| v != "NONE"))
                    .then(|| tex("DetailMask"))
                    .flatten(),
                diffuse: m.flag("DIFFUSE_MAP").then(|| tex("DiffuseMap")).flatten(),
                normal: L.map(|l| tex(&format!("{l}NormalMap"))),
                uv_scale: [[rg[0], rg[1]], [rg[2], rg[3]], [ba[0], ba[1]], [ba[2], ba[3]]],
                normal_strength: c("LayerNormalStrength"),
                cavity: ["AoStrength", "RoughnessMultiplier", "SpecularMultiplier"]
                    .map(|k| c(&format!("MicroCavity{k}"))),
                metal: m.flag("SPECULARMAP_IS_METALMAP"),
                layers: match m.get("LAYERS") {
                    Some("X1") => 1,
                    Some("X2") => 2,
                    Some("X3") => 3,
                    _ => 4,
                },
            }
        });
        let x4_mask = (char_layers && pbr_detail.is_none())
            .then(|| {
                tex("CharacterTintMask")
                    .or_else(|| tex("DetailMask"))
                    .or_else(|| tex("TintMask"))
            })
            .flatten();
        let char_x4 = (x4_mask.is_some()
            && m.get("Shader2").is_some_and(|s| s.ends_with("/CharacterFillDeferred.hlsl")))
        .then(|| char_x4(m, &tex))
        .filter(|x| x.pack.iter().any(Option::is_some));
        if pbr_detail.is_some() {
            normal = normal.or_else(|| tex("NormalMap"));
        }
        if albedo == Source::Constant(1.0) && x4_mask.is_some() && char_x4.is_none() {
            if let Some(d) = tex("DetailsAoMap").or_else(|| tex("MacroPackMap")) {
                albedo = Source::Channel(d, 2);
                unsupported.push("X4 tileable layers (AO + layer tint only)".into());
            }
            normal = normal.or_else(|| tex("NormalMap"));
        }
        let default_colors = (0..4).all(|i| m.color(&format!("PS:TintColor{i}")).is_none());
        let colors = std::array::from_fn(|i| {
            m.color(&format!("PS:TintColor{i}"))
                .unwrap_or(DEFAULT_TINTS[i])
        });
        let tint_from = |mask: Option<String>, layout| {
            mask.map(|mask| Tint {
                mask,
                layout,
                colors,
                base: m
                    .color("PS:BaseTintColor")
                    .map_or([0.5; 3], |c| [c[0], c[1], c[2]]),
                default_colors,
            })
        };
        let vertex_tints = matches!(m.get("DETAILING"), Some("VERTEX_TINT_STACK" | "VERTEX_ALPHA_TINT_STACK")).then(|| {
            let rgb = |k: &str| {
                let c = m.color(&format!("VS:{k}")).or_else(|| m.color(&format!("PS:{k}")))?;
                Some([c[0], c[1], c[2]])
            };
            let alpha = m.get("DETAILING") == Some("VERTEX_ALPHA_TINT_STACK");
            // Alpha stacks list TintColor0-5 and no base; the others BaseTintColor then TintColor0-3
            let list: Vec<[f32; 3]> = if alpha {
                (0..6).map(|i| rgb(&format!("TintColor{i}")).unwrap_or([0.5; 3])).collect()
            } else {
                std::iter::once(rgb("BaseTintColor").unwrap_or([0.5; 3]))
                    .chain((0..4).map(|i| rgb(&format!("TintColor{i}")).unwrap_or_else(|| {
                        let d = DEFAULT_TINTS[i];
                        [d[0], d[1], d[2]]
                    })))
                    .collect()
            };
            // Doubled like the mask tints: 0.5 leaves the albedo as it is
            let colors = list.iter().map(|&c| crate::pbr::layered_tint([0; 4], c, &[[0.0; 3]; 4])).collect();
            VertexTints { alpha, colors }
        });
        let tint = match m.get("DETAILING") {
            _ if x4_mask.is_some() => tint_from(x4_mask.clone(), MaskLayout::Channels),
            // X4 enemies (remastered Grineer, Corpus): grey diffuse, the four tint masks sit in
            // the alpha quadrants of TX:MacroPackMap like TINT_MASK_PACK_MAP
            _ if char_layers && tex("MacroPackMap").is_some() => {
                tint_from(tex("MacroPackMap"), MaskLayout::PackAlphaQuadrants)
            }
            // HairFillDeferred TINT_MASK_LIGHTMAP blends BaseTintColor to TintColor0-3 by the
            // TintMask's RGBA like TINT_MASK (permutation 180C8001)
            Some("TINT_MASK" | "TINT_MASK_LIGHTMAP") => tint_from(tex("TintMask"), MaskLayout::Channels),
            Some("HAIR_DETAILS" | "EYE_TINT") => None,
            // SkinFillB 8281041: 2 x lerp(0.5, TintColor0..3) by DiffuseMap alpha quadrants at
            // frac(UV x UvScale) x 0.5, unset colours neutral (0.5)
            // DETAIL_DIFFUSE (201001) has no tint: its alpha is a tiled detail map instead
            Some("PACKED_TEXTURE_DETAIL_DIFFUSE") if skin_packed => None,
            Some(d) if skin_packed => {
                if d == "PACKED_TEXTURE_BLEND" {
                    unsupported.push(format!("DETAILING={d} (blend part)"));
                }
                tex("DiffuseMap").map(|mask| Tint {
                    mask,
                    layout: MaskLayout::PackAlphaQuadrants,
                    colors: std::array::from_fn(|i| m.color(&format!("PS:TintColor{i}")).unwrap_or([0.5; 4])),
                    base: [0.5; 3],
                    default_colors: false,
                })
            }
            Some("TINT_MASK_PACK_MAP" | "TINT_MASK_PACK_MAP_BLEND" | "TINT_MASK_PACKMAP") => {
                let tint = tint_from(packmap.clone(), MaskLayout::PackAlphaQuadrants);
                if m.get("DETAILING") == Some("TINT_MASK_PACK_MAP_BLEND") {
                    unsupported.push("DETAILING=TINT_MASK_PACK_MAP_BLEND (blend part)".into());
                }
                tint
            }
            Some("VERTEX_TINT_STACK" | "VERTEX_ALPHA_TINT_STACK") => None,
            // Baked with the layers (see LayerTints)
            Some("TINT_CHANNELS" | "TINT_MASK_PER_LAYER") if layers.as_ref().is_some_and(|l| l.tints.is_some()) => None,
            Some(mode @ ("TINT_COLOR" | "TINT_COLOR_BLEND")) => {
                if mode == "TINT_COLOR_BLEND" {
                    unsupported.push("DETAILING=TINT_COLOR_BLEND (blend part)".into());
                }
                let tint = m.color("PS:TintColor").unwrap_or([0.5; 4]);
                packmap.clone().or_else(|| tex("DiffuseMap")).map(|mask| Tint {
                    mask,
                    layout: MaskLayout::Alpha,
                    colors: [tint, tint, tint, tint],
                    base: [0.5; 3],
                    default_colors: false,
                })
            }
            // EffectsPBRFill permutation 3C04000001: the albedo is the plain effects tint; the
            // iridescence is a cubemap reflection (view-dependent) added to the lighting output
            Some("IRIDESCENCE") if effects => {
                unsupported.push("iridescent reflection (view-dependent)".into());
                None
            }
            Some("LUT_TINT") if tex("ColorMaskMap").is_some() && exists(VEGETATION_LUT) => None,
            Some(other) if other != "NONE" => {
                unsupported.push(format!("DETAILING={other}"));
                None
            }
            _ => None,
        };
        // CharacterFillDeferred has no EMISSIVE_COMPRESSION or EMISSIVE_FX keys: it always reads
        // the red channel and colours it from Lo to Hi
        // (CharacterPBRDetailDeferred colours it the same way: permutation 295E1B)
        let char_fill = m.get("Shader2").is_some_and(|s| {
            s.ends_with("/CharacterFillDeferred.hlsl") || s.ends_with("/CharacterPBRDetailDeferred.hlsl")
        });
        let multi_tint_emission = char_fill || m.get("EMISSIVE_FX") == Some("EMISSIVE_MULTI_TINT");
        let emissive = (m.flag("EMISSIVE_MAP") || m.flag("Emissive"))
            .then(|| tex("EmissiveMap"))
            .flatten()
            .map(|t| {
                let single = char_fill || m.get("EMISSIVE_COMPRESSION") == Some("EC_COMPONENT");
                let color = m
                    .color("PS:EmissiveTintColorHi")
                    .filter(|_| multi_tint_emission)
                    .or_else(|| m.color("PS:EmissiveTintColor"))
                    .unwrap_or([1.0; 4]);
                (t, single, [color[0], color[1], color[2]])
            });
        let arch = crate::envbake::Arch::from_material(m);
        if arch.is_some() {
            unsupported.retain(|u| !u.starts_with("environment layers"));
            if m.get("DETAILING").is_some_and(|d| d.starts_with("TINT_MASK")) {
                unsupported.push("architectural tint mask over the UV1 layers".into());
            }
            if arch.as_ref().is_some_and(|a| a.diffuse.is_some()) {
                unsupported.retain(|u| u != "DETAILING=DIFFUSE_MAP");
            }
        }
        let blend = crate::envbake::Blend::from_material(m);
        if blend.is_some() {
            unsupported.retain(|u| !u.ends_with("(blend part)"));
        }
        let rock = crate::envbake::Rock::from_material(m);
        let fx = crate::fxbake::Fx::from_material(m);
        let parallax = crate::envbake::Parallax::from_material(m);
        if parallax.is_some() {
            unsupported.push("parallax window room seen head-on only (view-dependent)".into());
        }
        if rock.is_some() || fx.is_some() || parallax.is_some() {
            unsupported.retain(|u| !u.starts_with("environment layers"));
        }
        // Pack and normal maps at UV0 x PS:UvScale.xy: SnowFillDeferred (permutation 405, + time
        // PS:UvPan) and PBRFillDeferred UV_TILE=1 (suffix bit 0x04, after adding VS:UvOffset)
        let scale = m.color("PS:UvScale").map(|c| [c[0], c[1]]);
        let uv_transform = if snow || effects || ice || skin_packed {
            scale.map(|s| (s, [0.0; 2]))
        } else if family("/PBRFillDeferred.hlsl") && m.flag("UV_TILE") && blend.is_none() && tint.is_none() {
            let o = m.color("VS:UvOffset").unwrap_or([0.0; 4]);
            scale.map(|s| (s, [o[0] * s[0], o[1] * s[1]]))
        } else {
            None
        }
        .filter(|(s, o)| *s != [1.0; 2] || *o != [0.0; 2]);
        // SnowFillDeferred: albedo = pack G x lerp(DiffuseColor, DiffuseColorTwo, w), w the flow
        // phase (2405) or a vertex value (405); taken at its mean, 0.5
        let albedo_scale = match (snow, m.color("PS:DiffuseColor"), m.color("PS:DiffuseColorTwo")) {
            (true, Some(a), Some(b)) => std::array::from_fn(|k| (a[k] + b[k]) / 2.0),
            _ if ice => m.color("PS:DiffuseColor").map_or([1.0; 3], |c| [c[0], c[1], c[2]]),
            // EffectsPBRFill, seen head-on: 2 lerp(lerp(0.5, TintColor, TintSwitches.x),
            // SecondaryTintColor, SecondaryTintColor.a SecondaryTintSwitches.x)
            _ if effects && m.get("DETAILING").is_none_or(|d| d == "NONE" || d == "IRIDESCENCE") => {
                let c = |k: &str, d: [f32; 4]| m.color(k).unwrap_or(d);
                let (t, ts, sec, ss) = (c("PS:TintColor", [0.5; 4]), c("PS:TintSwitches", [1.0; 4]), c("PS:SecondaryTintColor", [0.0; 4]), c("PS:SecondaryTintSwitches", [0.0; 4]));
                effects_tint(t, ts[0], sec, sec[3] * ss[0])
            }
            _ => [1.0; 3],
        };
        if snow || effects || ice {
            unsupported.retain(|u| !u.starts_with("environment layers"));
        }
        if ice {
            unsupported.push("ice core layers (view-dependent parallax)".into());
        }
        let hair = m.color("PS:HairTintColor").is_some() || m.get("DETAILING") == Some("HAIR_DETAILS");
        let diffuse_albedo = tex("DiffuseMap").is_some_and(|d| albedo == Source::Rgb(d))
            || pbr_detail.as_ref().is_some_and(|d| d.diffuse.is_some());
        // shortcut: hair clips dithered (A·HairDetailsParams.w against noise); AlphaTestValue stands in
        let clip_map = diffuse_albedo || char_x4.as_ref().is_some_and(|x| x.opacity.is_some());
        let alpha_cutoff = (hair || m.flag("AlphaTest") && clip_map)
            .then(|| m.float("AlphaTestValue").unwrap_or(0.5));
        Plan {
            uv_transform,
            albedo_scale,
            arch,
            blend,
            rock,
            fx,
            parallax,
            alpha_cutoff,
            // RockFillDeferred compiles VERTEX_AO out (its define table forces it to 0, as it forces
            // USE_PACKED_SPECULAR to 1), so the material flag does nothing there
            vertex_ao: m.flag("VERTEX_AO") && !family("/RockFillDeferred.hlsl"),
            ao_power: if hair { m.float("PS:AOPower").unwrap_or(1.0) } else { 1.0 },
            hair_tint: m.color("PS:HairTintColor").map(|c| [c[0], c[1], c[2]]),
            detail_diffuse,
            hair_details: (m.get("DETAILING") == Some("HAIR_DETAILS"))
                .then(|| m.color("PS:HairDetailsParams").unwrap_or([1.0; 4])),
            lut_tint: (m.get("DETAILING") == Some("LUT_TINT") && exists(VEGETATION_LUT))
                .then(|| tex("ColorMaskMap"))
                .flatten()
                .map(|mask| LutTint {
                    mask,
                    lut: VEGETATION_LUT.into(),
                    center: m.float("PS:LutCenter").unwrap_or(0.5),
                    spread: m.float("PS:LutSpread").unwrap_or(1.0),
                    strength: m.float("PS:LutStrength").unwrap_or(1.0),
                }),
            hemo: hemo_map.is_some().then(|| {
                let c = |k: &str, d: [f32; 4]| m.color(k).unwrap_or(d);
                let rgb = |v: [f32; 4]| [v[0], v[1], v[2]];
                Hemo {
                    hemo_color: rgb(c("PS:HemoglobinColor", [0.47, 0.015, 0.012, 1.0])),
                    hemo_amount: m.float("PS:HemoglobinAmount").unwrap_or(0.5),
                    hemo_cavity: m.float("PS:HemoglobinCavityAmount").unwrap_or(0.0),
                    mel_color: rgb(c("PS:MelaninColor", [0.1, 0.043, 0.022, 1.0])),
                    mel_flatten: m.float("PS:MelaninFlatten").unwrap_or(0.0),
                    mel_amount: m.float("PS:MelaninAmount").unwrap_or(0.5),
                    veins: c("PS:VeinsColor", [0.0; 4]),
                    tone: rgb(c("PS:SkinToneColor", [1.0; 4])),
                }
            }),
            eye_tint: (m.get("DETAILING") == Some("EYE_TINT")).then(|| {
                let c = |k: &str, d: [f32; 4]| {
                    let c = m.color(k).unwrap_or(d);
                    [c[0], c[1], c[2]]
                };
                EyeTint {
                    outer: c("PS:TintColor0", [0.5; 4]),
                    inner: c("PS:TintColor1", [0.5; 4]),
                    iris_radius: m.float("PS:IrisRadius").unwrap_or(0.17),
                    specular: c("PS:SpecularColor", [0.0; 4]),
                }
            }),
            vertex_tints,
            layers,
            char_x4,
            pbr_detail,
            planet: planet(m, &tex),
            name: m.path.rsplit('/').next().unwrap_or_default().to_string(),
            albedo,
            diffuse_color: liquid
                .then(|| m.color(if sludge { "VS:BaseColor" } else { "PS:RefractionTintColor" }))
                .flatten()
                .or_else(|| m.color("PS:DiffuseColor"))
                .unwrap_or([0.75, 0.75, 0.75, 1.0]),
            tint,
            roughness,
            metalness,
            specular_workflow,
            normal,
            emissive,
            multi_tint_emission,
            char_emission: char_fill.then(|| CharEmission {
                lo_w: m.color("PS:EmissiveTintColorLo").map_or(0.0, |c| c[3]),
                mask: m.flag("EMISSIVE_MASK").then(|| {
                    let pan = m.color("PS:EmissivePan").map_or(1.0, |c| c[2]);
                    (pan, m.float("PS:EmissiveMaskBlend").unwrap_or(1.0))
                }),
            }),
            emissive_lo: m
                .color("PS:EmissiveTintColorLo")
                .map_or([1.0; 3], |c| [c[0], c[1], c[2]]),
            emissive_cutoff: m.color("PS:EmissiveTintColor").map_or(1.0, |c| c[3]),
            emissive_atten: m.float("PS:EmissiveMapAtten").unwrap_or(1.0),
            unsupported,
        }
    }

    /// Puts a suit's palette over the material's own colours (see [`crate::palette`]).
    pub fn apply_palette(&mut self, p: &crate::palette::PaletteOverride) {
        if let (Some(colors), Some(tint)) = (p.tint, self.tint.as_mut()) {
            tint.colors = colors;
            tint.default_colors = false;
        }
        if let (true, Some(em)) = (self.multi_tint_emission, self.emissive.as_mut()) {
            if let Some(e) = p.energy[0] {
                em.2 = e.map(crate::pbr::srgb_to_linear);
            }
            if let Some(e) = p.energy[1] {
                self.emissive_lo = e.map(crate::pbr::srgb_to_linear);
            }
        }
    }
}

/// The CharacterFillDeferred X4 inputs of a material (shader permutations 3620F, 766CB, 9661B).
fn char_x4(m: &Material, tex: &impl Fn(&str) -> Option<String>) -> CharX4 {
    const L: [&str; 4] = ["Black", "Red", "Green", "Blue"];
    let c = |k: &str, d: [f32; 4]| m.color(&format!("PS:{k}")).unwrap_or(d);
    let f = |k: &str, d: f32| m.float(&format!("PS:{k}")).unwrap_or(d);
    let (uv01, uv23) = (c("UvScale01", [1.0; 4]), c("UvScale23", [1.0; 4]));
    let mm = m.get("MATERIAL_MASK").filter(|v| *v != "NONE");
    let material_mask = mm.and_then(|_| tex("MaterialMask"));
    let tint_rgba = m.get("TINT_PACK") == Some("TINT_MASK_RGBA");
    let rgba = if material_mask.is_some() { mm == Some("MATERIAL_MASK_RGBA") } else { tint_rgba };
    let sgn = c("ScratchGrimeNormalStrength", [1.0, 0.6, 0.5, 1.0]);
    CharX4 {
        details: tex("DetailsAoMap"),
        material_mask,
        weight_channels: if rgba { [1, 2, 3] } else { [0, 1, 2] },
        tint_rgba,
        pack: L.map(|l| tex(&format!("{l}PackMap"))),
        normal: L.map(|l| tex(&format!("{l}NormalMap"))),
        uv_scale: [[uv01[0], uv01[1]], [uv01[2], uv01[3]], [uv23[0], uv23[1]], [uv23[2], uv23[3]]],
        params: L.map(|l| c(&format!("{l}Params"), [1.0; 4])),
        grime_tint: std::array::from_fn(|i| c(&format!("GrimeTintColor{}", L.get(i).unwrap_or(&"")), [0.5; 4])),
        grime_roughness: std::array::from_fn(|i| f(&format!("GrimeRoughness{}", L.get(i).unwrap_or(&"")), 0.82)),
        layer_normal_strength: c("LayerNormalStrength", [1.0; 4]),
        scratch_grime_normal: [sgn[0], sgn[1], sgn[2]],
        untintable: [f("UntintableMetalness", 1.0), f("UntintableRoughness", 0.2), f("UntintableValueStrength", 0.0)],
        grime_affects_metalness: f("GrimeAffectsMetalness", 0.0),
        grime_specular_addition: f("GrimeSpecularAdditionStrength", 0.2),
        clamp_tint: f("ClampTintColor", 1.0),
        macro_roughness: m.flag("MACRO_ROUGHNESS"),
        // VERTEX_AO takes occlusion from the vertex colour alpha instead (permutation 3346C3)
        curvature: if m.flag("VERTEX_AO") { 0.0 } else { f("CurvatureStrength", 0.0) },
        opacity: m.flag("OPACITY").then(|| tex("OpacityMask")).flatten(),
        layers: match m.get("LAYERS") {
            Some("X1") => 1,
            Some("X2") => 2,
            _ => 3,
        },
    }
}

/// A material name or path as the start of a file name in an output folder: the part after the
/// last `/` or `\`, with each character that Windows does not allow in a file name
/// (`/ \ : * ? " < > |` and the control characters) replaced by `_`, and `material` for a result
/// that is empty or only dots. Every other character stays, so an ordinary name is its own stem,
/// and `folder.join(format!("{stem}_base.png"))` is always a file of `folder`.
pub fn output_stem(name: &str) -> String {
    let last = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let stem: String = last
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') {
                '_'
            } else {
                c
            }
        })
        .collect();
    if stem.chars().all(|c| c == '.') {
        "material".to_string()
    } else {
        stem
    }
}

/// One file stem per material path ([`output_stem`]), distinct even on a file system that ignores
/// ASCII case. `paths` are distinct; in their order, the first material with a given stem keeps
/// it and a later one with the same stem, ignoring ASCII case, gets `_2`, `_3` and so on, skipping
/// any stem another material of the list has as its own. A list without such a collision keeps
/// every stem as it is.
pub fn distinct_stems(paths: &[&str]) -> Vec<String> {
    let own: Vec<String> = paths.iter().map(|p| output_stem(p)).collect();
    let reserved: HashSet<String> = own.iter().map(|s| s.to_ascii_lowercase()).collect();
    let mut taken: HashSet<String> = HashSet::new();
    own.into_iter()
        .map(|stem| {
            if taken.insert(stem.to_ascii_lowercase()) {
                return stem;
            }
            (2..)
                .map(|k| format!("{stem}_{k}"))
                .find(|c| {
                    let key = c.to_ascii_lowercase();
                    !reserved.contains(&key) && taken.insert(key)
                })
                .expect("an unbounded range has a free suffix")
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packages::tests::build;

    #[test]
    fn parses_properties() {
        let p = parse_properties("A=1\nPS:Color={0.5,1,0,1}\nNested={\n  X=1\n}\nB=two\n");
        let keys: Vec<_> = p.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, ["A", "PS:Color", "Nested", "B"]);
        assert_eq!(p[2].1, "{\n  X=1\n}");
        assert_eq!(parse_floats(&p[1].1).unwrap(), [0.5, 1.0, 0.0, 1.0]);
        assert_eq!(parse_floats("0.25").unwrap(), [0.25]);
        assert_eq!(folder("/A/B/c.png"), "/A/B/");
        assert_eq!(resolve_path("/A/", "c.png"), "/A/c.png");
        assert_eq!(resolve_path("/A/", "/X/c.png"), "/X/c.png");
    }

    #[test]
    fn entity_meshes_take_the_nearest_override() {
        let raw = build(&[
            ("/Fx/", "BaseDeco", "", Some("Mesh=Frag.fbx\nOverrideMaterial={FragMat,\"\"}\n")),
            ("/Fx/", "SmallDeco", "/Fx/BaseDeco", Some("MeshScale=0.5\n")),
            ("/Fx/", "Other", "/Fx/BaseDeco", Some("Mesh=/Fx/Small.fbx\n")),
            ("/Fx/", "Smoke", "", Some("Material=/Fx/SmokeMat\nNozzleMesh=/Fx/Sphere.fbx\n")),
        ]);
        let bin = PackagesBin::parse(&raw).unwrap();
        let e = EntityMeshes::scan(&bin, &mut bin.texts().unwrap()).unwrap();
        assert_eq!(e.materials["/Fx/Frag.fbx"], ["/Fx/FragMat", ""]);
        // Other names its own mesh and inherits BaseDeco's list
        assert_eq!(e.materials["/Fx/Small.fbx"], ["/Fx/FragMat", ""]);
        assert!(e.helpers.contains("/Fx/Sphere.fbx") && e.materials.len() == 2);
    }

    #[test]
    fn resolves_inheritance_and_relative_textures() {
        let raw = build(&[
            ("/EE/Mat/", "Base", "", Some("DIFFUSE_MAP=1\nTX:DiffuseMap=Base_d.png\nTX:NormalMap=Base_n.png\nPS:Roughness=0.5\n")),
            ("/Lotus/W/", "MyPBR", "/EE/Mat/Base", Some("DIFFUSE_MAP=0\nTX:NormalMap=My_n.png\nPS:TintColor0={1,0,0,1}\n")),
        ]);
        let bin = PackagesBin::parse(&raw).unwrap();
        let mut texts = bin.texts().unwrap();
        let m = Material::resolve(
            &bin,
            &mut texts,
            "/Lotus/W/MyPBR",
            "TX:EmissiveMap=My_e.png\nTX:NormalMap=Ignored_n.png\n",
        )
        .unwrap();
        assert_eq!(m.texture("EmissiveMap").unwrap(), "/Lotus/W/My_e.png");
        assert!(!m.flag("DIFFUSE_MAP"));
        assert_eq!(m.texture("NormalMap").unwrap(), "/Lotus/W/My_n.png");
        // Inherited texture stays relative to the parent's folder
        assert_eq!(m.texture("DiffuseMap").unwrap(), "/EE/Mat/Base_d.png");
        assert_eq!(m.float("PS:Roughness"), Some(0.5));
        assert_eq!(m.color("PS:TintColor0"), Some([1.0, 0.0, 0.0, 1.0]));
        assert!(Material::resolve(&bin, &mut texts, "/Lotus/W/Missing", "").is_err());
    }
}

#[cfg(test)]
mod plan_tests {
    use super::*;

    fn material(props: &[(&str, &str)]) -> Material {
        Material {
            path: "/Lotus/W/Mat".into(),
            props: props
                .iter()
                .map(|(k, v)| (k.to_string(), (v.to_string(), "/Lotus/W/Mat".to_string())))
                .collect(),
        }
    }

    #[test]
    fn a_quoted_empty_texture_is_no_texture() {
        assert_eq!(material(&[("TX:UvOnePackMap", "\"\"")]).texture("UvOnePackMap"), None);
    }

    #[test]
    fn sludge_is_a_liquid_coloured_by_its_vertex_base_colour() {
        let m = material(&[("Shader2", "/EE/Shaders/Deferred/SludgeDeferred.hlsl"), ("VS:BaseColor", "{0.06,0.99,0.58,1}"), ("TX:NormalMap0", "N.png"), ("TX:FoamDiffuseMap", "F.png")]);
        let plan = Plan::new(&m, |_| true);
        assert_eq!(plan.diffuse_color, [0.06, 0.99, 0.58, 1.0]);
        assert_eq!(plan.albedo, Source::Constant(1.0));
        assert!(plan.unsupported.is_empty(), "{:?}", plan.unsupported);
        assert_eq!(plan.normal.as_deref(), Some("/Lotus/W/N.png"));
    }

    #[test]
    fn lut_tint_reads_the_colour_mask_and_the_vegetation_lut() {
        let m = material(&[("DETAILING", "LUT_TINT"), ("TX:ColorMaskMap", "M.png"), ("PS:LutCenter", "0.375")]);
        let l = Plan::new(&m, |_| true).lut_tint.unwrap();
        assert_eq!((l.lut.as_str(), l.center, l.spread), (VEGETATION_LUT, 0.375, 1.0));
        assert!(Plan::new(&m, |_| true).unsupported.is_empty());
        // Without the LUT in the install it stays unsupported
        assert!(Plan::new(&m, |t| t != VEGETATION_LUT).lut_tint.is_none());
    }

    #[test]
    fn skin_fill_b_packed_and_plain() {
        let m = material(&[
            ("Shader2", "/EE/Shaders/Deferred/SkinFillBDeferred.hlsl"),
            ("DETAILING", "PACKED_TEXTURE_BLEND"),
            ("TX:DiffuseMap", "D.png"),
            ("PS:UvScale", "{2,2,1,1}"),
            ("PS:TintColor3", "{0.6,0.6,0.6,0.5}"),
        ]);
        let plan = Plan::new(&m, |_| true);
        assert_eq!(plan.albedo, Source::Channel("/Lotus/W/D.png".into(), 1));
        let t = plan.tint.expect("quadrant tint");
        assert_eq!(t.layout, MaskLayout::PackAlphaQuadrants);
        assert_eq!((t.colors[0], t.colors[3][0]), ([0.5; 4], 0.6));
        assert_eq!(plan.uv_transform, Some(([2.0, 2.0], [0.0, 0.0])));
        assert!(plan.unsupported.iter().all(|u| !u.starts_with("environment")));
        let m = material(&[
            ("Shader2", "/EE/Shaders/Deferred/SkinFillBDeferred.hlsl"),
            ("DETAILING", "PACKED_TEXTURE_DETAIL_DIFFUSE"),
            ("TX:DiffuseMap", "D.png"),
            ("PS:UvScale", "{2,2,4,4}"),
            ("PS:DiffuseDetailUvScale", "{4,4}"),
            ("PS:DiffuseDetailMinMaxIntensity", "{6,15,0.7}"),
        ]);
        let plan = Plan::new(&m, |_| true);
        assert_eq!((plan.detail_diffuse, plan.tint.is_none()), (Some(([2.0, 2.0], 0.7)), true));
        assert!(plan.unsupported.is_empty());
        let m = material(&[
            ("Shader2", "/EE/Shaders/Deferred/MetalFillDeferred.hlsl"),
            ("DETAILING", "PACKED_TEXTURE"),
            ("TX:DiffuseMap", "D.png"),
        ]);
        let plan = Plan::new(&m, |_| true);
        assert_eq!(plan.albedo, Source::Channel("/Lotus/W/D.png".into(), 1));
        assert_eq!(plan.tint.map(|t| t.layout), Some(MaskLayout::PackAlphaQuadrants));
        let m = material(&[("Shader2", "/EE/Shaders/Deferred/SkinDetailFillDeferred.hlsl"), ("TX:DiffuseMap", "D.png")]);
        let plan = Plan::new(&m, |_| true);
        assert_eq!(plan.albedo, Source::Rgb("/Lotus/W/D.png".into()));
        assert!(plan.unsupported.is_empty() && plan.tint.is_none());
    }

    #[test]
    fn snow_and_plain_pbr_fill() {
        let m = material(&[
            ("Shader2", "/EE/Shaders/Deferred/SnowFillDeferred.hlsl"),
            ("TX:PackMap", "P"),
            ("TX:NormalMap", "N.png"),
            ("PS:UvScale", "{5,4,1,1}"),
            ("PS:DiffuseColor", "{0.2,0.4,0.6,0}"),
            ("PS:DiffuseColorTwo", "{0.4,0.4,0.2,0}"),
        ]);
        let plan = Plan::new(&m, |_| true);
        assert_eq!(plan.albedo, Source::Channel("/Lotus/W/P".into(), 1));
        assert_eq!(plan.normal.as_deref(), Some("/Lotus/W/N.png"));
        assert_eq!(plan.uv_transform, Some(([5.0, 4.0], [0.0, 0.0])));
        assert!((plan.albedo_scale[0] - 0.3).abs() < 1e-6 && (plan.albedo_scale[2] - 0.4).abs() < 1e-6);
        let m = material(&[
            ("Shader2", "/EE/Shaders/Deferred/PBRFillDeferred.hlsl"),
            ("PACKMAP", "NONE"),
            ("DIFFUSE_MAP", "0"),
            ("TX:DiffuseMap", "D.png"),
            ("UV_TILE", "1"),
            ("PS:UvScale", "{2,2,1,1}"),
            ("VS:UvOffset", "{0.5,0,0,0}"),
        ]);
        let plan = Plan::new(&m, |_| true);
        assert_eq!(plan.albedo, Source::Rgb("/Lotus/W/D.png".into()));
        assert_eq!(plan.uv_transform, Some(([2.0, 2.0], [1.0, 0.0])));
        let m = material(&[
            ("Shader2", "/EE/Shaders/Deferred/IceFillDeferred.hlsl"),
            ("TX:PackMap", "P"),
            ("PS:UvScale", "{3,3,1,1}"),
            ("PS:DiffuseColor", "{0.5,0.6,0.7,1}"),
        ]);
        let plan = Plan::new(&m, |_| true);
        assert_eq!((plan.metalness, plan.albedo_scale), (Source::Channel("/Lotus/W/P".into(), 0), [0.5, 0.6, 0.7]));
        assert_eq!(plan.uv_transform, Some(([3.0, 3.0], [0.0, 0.0])));
        // Untinted (0.5) gives 1; a full secondary colour replaces the tint
        assert_eq!(effects_tint([0.5; 4], 1.0, [0.0; 4], 0.0), [1.0; 3]);
        assert_eq!(effects_tint([1.0, 0.0, 0.0, 1.0], 1.0, [0.25; 4], 1.0), [0.5; 3]);
        assert_eq!(effects_tint([1.0, 0.0, 0.0, 1.0], 0.0, [0.25; 4], 0.0), [1.0; 3]);
        // One pack map with a *_BLEND tint: both layers are the first, the weight is the raw vertex value
        let m = material(&[
            ("Shader2", "/EE/Shaders/Deferred/PBRFillDeferred.hlsl"),
            ("PACKMAP", "PACK_MAP"),
            ("DETAILING", "TINT_COLOR_BLEND"),
            ("TX:PackMap", "P"),
            ("UV_TILE", "1"),
            ("UP_BLEND_BIAS", "1"),
            ("PS:UvScale", "{2,3,1,1}"),
        ]);
        let b = crate::envbake::Blend::from_material(&m).unwrap();
        assert!(b.single && b.up.is_none() && b.pack[0] == b.pack[1]);
        assert_eq!(b.uv_scale, [2.0, 3.0, 2.0, 3.0]);
        assert!(!Plan::new(&m, |_| true).unsupported.iter().any(|u| u.contains("blend part")));
        // Architectural DIFFUSE_MAP: DiffuseMap is the albedo over the UV1 layers
        let m = material(&[
            ("Shader2", "/EE/Shaders/Deferred/ArchitecturalFillDeferred.hlsl"),
            ("DETAILING", "DIFFUSE_MAP"),
            ("TX:UvOnePackMap", "P"),
            ("TX:DiffuseMap", "D.png"),
        ]);
        let plan = Plan::new(&m, |_| true);
        assert_eq!(plan.arch.unwrap().diffuse.as_deref(), Some("/Lotus/W/D.png"));
        assert!(plan.unsupported.is_empty(), "{:?}", plan.unsupported);
    }

    #[test]
    fn packmap_material() {
        let m = material(&[
            ("PACKMAP", "PACK_MAP"),
            ("DIFFUSE_MAP", "0"),
            ("TX:PackMap", "P"),
            ("NORMALS", "NORMAL_MAP"),
            ("TX:NormalMap", "N.png"),
            ("DETAILING", "TINT_MASK"),
            ("TX:TintMask", "T.png"),
            ("PS:TintColor0", "{1,0,0,0.5}"),
            ("EMISSIVE_MAP", "1"),
            ("EMISSIVE_COMPRESSION", "EC_COMPONENT"),
            ("EMISSIVE_FX", "EMISSIVE_MULTI_TINT"),
            ("PS:EmissiveTintColorHi", "{0,0.5,1,1}"),
            ("TX:EmissiveMap", "E.png"),
        ]);
        let plan = Plan::new(&m, |_| true);
        assert_eq!(plan.albedo, Source::Channel("/Lotus/W/P".into(), 1));
        assert_eq!(plan.roughness, Source::Channel("/Lotus/W/P".into(), 2));
        assert_eq!(plan.metalness, Source::Channel("/Lotus/W/P".into(), 0));
        assert_eq!(plan.normal.as_deref(), Some("/Lotus/W/N.png"));
        let tint = plan.tint.unwrap();
        assert_eq!(
            (tint.mask.as_str(), tint.layout),
            ("/Lotus/W/T.png", MaskLayout::Channels)
        );
        assert_eq!(tint.colors[0], [1.0, 0.0, 0.0, 0.5]);
        assert_eq!(tint.colors[3], DEFAULT_TINTS[3]);
        assert!(!tint.default_colors);
        // No SPECULARMAP_IS_METALMAP=1: R holds specular level
        assert!(plan.specular_workflow);
        assert_eq!(
            plan.emissive,
            Some(("/Lotus/W/E.png".into(), true, [0.0, 0.5, 1.0]))
        );
    }

    #[test]
    fn tint_mask_in_pack_map() {
        let m = material(&[
            ("PACKMAP", "PACK_MAP"),
            ("TX:PackMap", "P"),
            ("DETAILING", "TINT_MASK_PACK_MAP"),
            ("SPECULARMAP_IS_METALMAP", "1"),
        ]);
        let plan = Plan::new(&m, |_| true);
        let tint = plan.tint.unwrap();
        assert_eq!(
            (tint.mask.as_str(), tint.layout),
            ("/Lotus/W/P", MaskLayout::PackAlphaQuadrants)
        );
        assert!(tint.default_colors);
        assert_eq!(tint.colors, DEFAULT_TINTS);
        assert!(plan.unsupported.is_empty());
        // Without a pack map there is no mask
        let m = material(&[("DETAILING", "TINT_MASK_PACK_MAP")]);
        assert!(Plan::new(&m, |_| true).tint.is_none());
    }

    #[test]
    fn diffuse_map_wins_over_pack_albedo() {
        let m = material(&[
            ("PACKMAP", "PACK_MAP"),
            ("TX:PackMap", "P"),
            ("DIFFUSE_MAP", "1"),
            ("TX:DiffuseMap", "D.png"),
            ("ROUGHNESS_MAP", "0"),
        ]);
        let plan = Plan::new(&m, |_| true);
        assert_eq!(plan.albedo, Source::Rgb("/Lotus/W/D.png".into()));
        assert_eq!(plan.roughness, Source::Channel("/Lotus/W/P".into(), 2));
    }

    #[test]
    fn separate_maps_and_missing_textures() {
        let m = material(&[
            ("DIFFUSE_MAP", "1"),
            ("TX:DiffuseMap", "D.png"),
            ("ROUGHNESS_MAP", "1"),
            ("TX:RoughnessMap", "R.png"),
            ("SPECULAR_MAP", "1"),
            ("SPECULARMAP_IS_METALMAP", "1"),
            ("TX:SpecularMap", "S.png"),
            ("DETAILING", "TINT_COLOR"),
            ("PS:Roughness", "0.3"),
        ]);
        let plan = Plan::new(&m, |_| true);
        assert_eq!(plan.albedo, Source::Rgb("/Lotus/W/D.png".into()));
        assert_eq!(plan.metalness, Source::Channel("/Lotus/W/S.png".into(), 0));
        assert!(!plan.specular_workflow);
        assert!(plan.unsupported.is_empty());
        // TINT_COLOR: one colour weighted by the diffuse map's alpha (no pack map here)
        let tint = plan.tint.as_ref().unwrap();
        assert_eq!((tint.mask.as_str(), tint.layout), ("/Lotus/W/D.png", MaskLayout::Alpha));
        // Textures that are not in the game fall back to constants
        let plan = Plan::new(&m, |t| t.ends_with("D.png"));
        assert_eq!(plan.roughness, Source::Constant(0.3));
        assert_eq!(plan.metalness, Source::Constant(0.0));
    }
}

#[cfg(test)]
mod stem_tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn an_ordinary_name_is_its_own_stem() {
        for name in [
            "Mat",
            "mat",
            "MAT",
            "Excalibur",
            "ExcaliburPrime_Body",
            "Body_Mat",
            "Head-Mat",
            "Mat01",
            "01",
            "0",
            "a",
            "Z",
            "_",
            "-",
            "__init",
            "x-y_z",
            "Mat.001",
            "Mat.v2.final",
            "name.with.dots",
            ".hidden",
            "trailing.",
            "Mat Body",
            " leading space",
            "two  spaces",
            "Café",
            "Ñandú",
            "Ærø",
            "Straße",
            "Ελληνικά",
            "Кириллица",
            "日本語",
            "한국어",
            "MixedÄscii_123-x.y",
            "VeryLongMaterialNameThatGoesOnAndOnForQuiteSomeTime_With_Parts-01.02",
        ] {
            assert_eq!(output_stem(name), name);
            // The part after the last folder is the stem
            assert_eq!(output_stem(&format!("/Lotus/Some/Folder/{name}")), name);
        }
    }

    #[test]
    fn a_hostile_name_stays_inside_the_output_folder() {
        let out = Path::new("out");
        for (name, stem) in [
            ("a\\..\\..\\b", "b"),
            ("..\\..\\up", "up"),
            ("..", "material"),
            (".", "material"),
            ("...", "material"),
            ("C:x", "C_x"),
            ("C:", "C_"),
            ("x/..", "material"),
            ("x\\..", "material"),
            ("", "material"),
            ("/", "material"),
            ("trailing/", "material"),
            ("/abs/olute", "olute"),
            ("a*b?c\"d<e>f|g", "a_b_c_d_e_f_g"),
            ("tab\there", "tab_here"),
            ("nul\0x", "nul_x"),
            ("del\u{7f}x", "del_x"),
        ] {
            let got = output_stem(name);
            assert_eq!(got, stem, "{name:?}");
            for file in [format!("{got}_base.png"), format!("m000_{got}_normal.png")] {
                assert_eq!(
                    out.join(&file).parent(),
                    Some(out),
                    "{name:?} gave {file:?}"
                );
            }
        }
    }

    #[test]
    fn materials_with_one_name_get_distinct_stems() {
        // Two materials named Mat in different folders
        assert_eq!(distinct_stems(&["/A/Mat", "/B/Mat"]), ["Mat", "Mat_2"]);
        // Mat and mat are one file on a case-insensitive file system
        assert_eq!(distinct_stems(&["/A/Mat", "/B/mat"]), ["Mat", "mat_2"]);
        assert_eq!(
            distinct_stems(&["/A/Mat", "/B/MAT", "/C/mat"]),
            ["Mat", "MAT_2", "mat_3"]
        );
        // A material whose own name is free keeps it, even when a suffix could have taken it
        assert_eq!(
            distinct_stems(&["/A/Mat", "/B/Mat", "/C/Mat_2"]),
            ["Mat", "Mat_3", "Mat_2"]
        );
        // No collision: the names are unchanged
        assert_eq!(
            distinct_stems(&["/A/Body", "/A/Head", "/B/Eyes"]),
            ["Body", "Head", "Eyes"]
        );
        assert!(distinct_stems(&[]).is_empty());
    }
}

#[cfg(test)]
pub(crate) mod chain_tests {
    use super::*;
    use crate::packages::tests::build;

    /// Entities `/F/E0` to `/F/E{n-1}`, each deriving from the next, and `/F/A` and `/F/B`
    /// deriving from each other.
    pub(crate) fn chains(n: usize) -> PackagesBin {
        let names: Vec<(String, String)> = (0..n)
            .map(|i| {
                let parent = if i + 1 < n {
                    format!("/F/E{}", i + 1)
                } else {
                    String::new()
                };
                (format!("E{i}"), parent)
            })
            .collect();
        let mut entities: Vec<_> = names
            .iter()
            .map(|(n, p)| ("/F/", n.as_str(), p.as_str(), Some("X=1\n")))
            .collect();
        entities.push(("/F/", "A", "/F/B", Some("X=1\n")));
        entities.push(("/F/", "B", "/F/A", Some("X=1\n")));
        PackagesBin::parse(&build(&entities)).unwrap()
    }

    #[test]
    fn a_deep_chain_and_a_loop_are_told_apart() {
        let bin = chains(70);
        let mut texts = bin.texts().unwrap();
        let deep = Material::resolve(&bin, &mut texts, "/F/E0", "").unwrap_err();
        assert!(deep.to_string().contains("deeper than 64"), "{deep}");
        let looped = Material::resolve(&bin, &mut texts, "/F/A", "").unwrap_err();
        assert!(looped.to_string().contains("loops"), "{looped}");
        assert!(Material::resolve(&bin, &mut texts, "/F/E20", "").is_ok());
    }
}
