//! Unlit effect materials (CombinerFXFill, SkyboxFill, Emissive.hlsl): what their pixel shaders
//! draw at time 0, baked over UV0 into a glTF emissive image with the coverage in the base
//! colour's alpha. The base colour itself is black: these surfaces take no light.

use anyhow::Result;
use std::rc::Rc;

use crate::envbake::sample;
use crate::material::{parse_floats, Material};
use crate::pbr::{linear_to_srgb, srgb_to_linear, Image};
use crate::texture::TexturePackages;

/// How the result lands on what is behind it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FxBlend {
    Opaque,
    /// `out = c a + dst (1 - a)`
    Alpha,
    /// `out = c + dst (1 - a)`: BLEND_PREMULT_ALPHA, and BLEND_ADD with `a` taken as max(c).
    Premultiplied { additive: bool },
}

/// How the (up to) three textures combine: CombinerFXFill's COMBINER_OP, also SkyboxFill's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FxOp {
    Add,
    Multiply,
    AddThree,
    MultiplyThree,
    AddTwoMultiplyOne,
    MultiplyTwoAddOne,
    /// lerp(first, second, smoothstep(lo, hi, third.r))
    LerpByThird([f32; 2]),
    /// The sum of every layer's red, in all four channels
    SumRed,
}

/// One sampled texture: `uv0 * scale + offset`, then `CompressionSwitch` (all channels from
/// red squared), the alpha bias and the scalar.
#[derive(Debug, Clone, PartialEq)]
pub struct FxLayer {
    pub texture: Option<String>,
    pub scale: [f32; 2],
    pub offset: [f32; 2],
    pub red_squared: bool,
    /// WeaponEnergy samples its first map's green channel (`t0.yxzw`) as the value.
    pub green: bool,
    pub alpha_bias: f32,
    pub scalar: f32,
}

/// CombinerFXFill MAPPING: what turns the combined value into a colour.
#[derive(Debug, Clone, PartialEq)]
pub enum FxMapping {
    Direct,
    /// CM_USING_TINT_COLOR (permutation 100000001): the red value `s` picks a colour from
    /// LowColor (0) through TintColor (0.5, or SecondaryTintColor by its alpha) to HighColor (1),
    /// smoothed by TintSmoothRange; rgb = s colour, alpha = s TintColor.a.
    Tint { low: [f32; 4], high: [f32; 4], secondary: [f32; 4], range: [f32; 2], thresholds: [f32; 2] },
    /// COLOR_MAPPING (permutation 80000001): TX:ColorMap at (s × lerp(1, TintColor.r, TintBeforeMap), yValue),
    /// times lerp(1, TintColor, TintAfterMap).
    ColorMap { map: String, y: f32, before: f32, after: f32, thresholds: [f32; 2] },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fx {
    pub layers: Vec<FxLayer>,
    pub op: FxOp,
    pub mapping: FxMapping,
    /// SECOND_COLOR_TINT: PS:SecondTintColor on the second texture.
    pub second_tint: Option<[f32; 4]>,
    /// Emissive.hlsl DETAIL_MAP: added to the colour (rgb) times DetailMapAtten.
    pub detail: Option<(FxLayer, f32)>,
    pub tint: [f32; 4],
    pub unlit: f32,
    pub alpha_atten: f32,
    pub blend: FxBlend,
    /// Glass.hlsl: PS:BaseColor, added to the tinted colour.
    pub base: [f32; 3],
    /// Glass.hlsl: a lit surface (environment reflections) keeping the plain bake's normal and
    /// roughness; holds PS:Roughness.
    pub lit: Option<f32>,
}

fn vec<const N: usize>(m: &Material, key: &str, d: [f32; N]) -> [f32; N] {
    let v = m.get(key).and_then(parse_floats).unwrap_or_default();
    std::array::from_fn(|k| v.get(k).copied().unwrap_or(d[k]))
}

impl Fx {
    pub fn from_material(m: &Material) -> Option<Fx> {
        let shader = |name: &str| m.props.iter().any(|(k, (v, _))| k.starts_with("Shader") && v.ends_with(name));
        let f = |k: &str, d: f32| m.float(k).unwrap_or(d);
        let blend = match m.get("Blend").unwrap_or("BLEND_OPAQUE") {
            "BLEND_OPAQUE" => FxBlend::Opaque,
            "BLEND_ADD" | "BLEND_ALPHA_ADDITIVE" | "BLEND_LIGHTEN" | "BLEND_SCREEN" => FxBlend::Premultiplied { additive: true },
            "BLEND_PREMULT_ALPHA" => FxBlend::Premultiplied { additive: false },
            _ => FxBlend::Alpha,
        };
        let (tint, unlit) = (vec(m, "PS:TintColor", [1.0; 4]), f("PS:UnlitAtten", 1.0));
        // CorpusShipScreens (permutations D, 5, ADD_THREE 4D/6D/7D) is the same sum seen head-on:
        // DiffuseMap Scalar1 + SecondaryMap Scalar2 (+ ThirdMap at uv0 PanScaleThird.zw Scalar3)
        // times TintColor UnlitAtten; its view-direction smear vanishes head-on, and the fresnel,
        // ripples and panned NoiseMap flicker are view/time dependent and left out
        let screens = shader("/CorpusShipScreens.hlsl") && m.get("COMBINER_OP") != Some("SIGIL_EFFECT");
        if shader("/CombinerFXFill.hlsl") || screens {
            // Vertex shader (permutation 0): uv = (uv0 + uvShears uv0.yx) uvScales + Pan t + uvOffsets
            let (scales, offsets) = (vec(m, "VS:uvScales", [1.0; 4]), vec(m, "VS:uvOffsets", [0.0; 4]));
            let squash = vec(m, "PS:CompressionSwitch", [0.0; 4]);
            let third = vec(m, "PS:PanScaleThird", [0.0, 0.0, 1.0, 1.0]);
            let layer = |tex: &str, k: usize, scale: [f32; 2], offset: [f32; 2], scalar: &str| FxLayer {
                texture: m.texture(tex),
                scale,
                offset,
                red_squared: squash[k] >= 0.5,
                green: false,
                alpha_bias: 0.0,
                scalar: f(scalar, 1.0),
            };
            let mut layers = vec![
                layer("DiffuseMap", 0, [scales[0], scales[1]], [offsets[0], offsets[1]], "PS:Scalar1"),
                layer("SecondaryMap", 1, [scales[2], scales[3]], [offsets[2], offsets[3]], "PS:Scalar2"),
            ];
            let op = match m.get("COMBINER_OP").unwrap_or("ADD") {
                "MULTIPLY" => FxOp::Multiply,
                "ADD_THREE" => FxOp::AddThree,
                "MULTIPLY_THREE" => FxOp::MultiplyThree,
                "ADD_TWO_MULTIPLY_ONE" => FxOp::AddTwoMultiplyOne,
                "MULTIPLY_TWO_ADD_ONE" => FxOp::MultiplyTwoAddOne,
                "LERP_BY_THIRD" => FxOp::LerpByThird(vec(m, "PS:ThirdLerpSmoothThreshold", [0.0, 1.0])),
                _ => FxOp::Add,
            };
            if !matches!(op, FxOp::Add | FxOp::Multiply) {
                // The third map: uv0 PanScaleThird.zw + PanScaleThird.xy t
                layers.push(layer("ThirdMap", 2, [third[2], third[3]], [0.0; 2], "PS:Scalar3"));
            }
            // The red value's fade range: lerp(StartEnd.xy, StartEnd.zw, saturate(SmoothThreshold
            // + SmoothThresholdBlueAdd × vertex blue)), vertex blue taken as 0
            let se = vec(m, "PS:SmoothThresholdsStartEnd", [-1.0, 0.0, -1.0, 0.0]);
            let t = f("PS:SmoothThreshold", 0.0).clamp(0.0, 1.0);
            let thresholds = [se[0] + (se[2] - se[0]) * t, se[1] + (se[3] - se[1]) * t];
            let mapping = match m.get("MAPPING") {
                Some("CM_USING_TINT_COLOR") => FxMapping::Tint {
                    low: vec(m, "PS:LowColor", [0.0, 0.0, 0.0, 1.0]),
                    high: vec(m, "PS:HighColor", [1.0; 4]),
                    secondary: vec(m, "PS:SecondaryTintColor", [0.0; 4]),
                    range: vec(m, "PS:TintSmoothRange", [0.2, 0.8]),
                    thresholds,
                },
                Some("COLOR_MAPPING") => match m.texture("ColorMap") {
                    Some(map) => FxMapping::ColorMap {
                        map,
                        y: f("PS:yValue", 0.0),
                        before: f("PS:TintBeforeMap", 1.0),
                        after: f("PS:TintAfterMap", 0.0),
                        thresholds,
                    },
                    None => FxMapping::Direct,
                },
                _ => FxMapping::Direct,
            };
            return Some(Fx {
                layers,
                op,
                mapping,
                second_tint: m.flag("SECOND_COLOR_TINT").then(|| vec(m, "PS:SecondTintColor", [1.0; 4])),
                detail: None,
                tint,
                unlit,
                alpha_atten: f("PS:AlphaAtten", 1.0),
                blend,
                base: [0.0; 3],
                lit: None,
            });
        }
        if shader("/SkyboxFill.hlsl") {
            // Permutations 1000001 (one map), 1000003 (ADD), 2000003 (MULTIPLY): each map's alpha
            // plus its TextureAlphaBias, times its scalar, combined, times TintColor and UnlitAtten
            let (scales, offsets) = (vec(m, "VS:uvScales", [1.0; 4]), vec(m, "VS:uvOffset", [0.0; 4]));
            let bias = vec(m, "PS:TextureAlphaBias", [0.0; 3]);
            let layer = |tex: &str, k: usize, scalar: &str| FxLayer {
                texture: m.texture(tex),
                scale: [scales[2 * k], scales[2 * k + 1]],
                offset: [offsets[2 * k], offsets[2 * k + 1]],
                red_squared: false,
                green: false,
                alpha_bias: bias[k],
                scalar: f(scalar, 1.0),
            };
            let mut layers = vec![layer("DiffuseMap", 0, "PS:Scalar1")];
            if m.flag("USE_SECOND_TEXTURE") {
                layers.push(layer("SecondaryMap", 1, "PS:Scalar2"));
            }
            let op = if m.get("COMBINER_OP") == Some("MULTIPLY") { FxOp::Multiply } else { FxOp::Add };
            return Some(Fx { layers, op, mapping: FxMapping::Direct, second_tint: None, detail: None, tint, unlit, alpha_atten: 1.0, blend, base: [0.0; 3], lit: None });
        }
        if shader("/EE/Shaders/Emissive.hlsl") {
            // Permutation 1: DiffuseMap(uv0 uvTiles) TintColor UnlitAtten; DETAIL_MAP (2001) adds
            // DetailMap(uv0 DetailMapScale + (Offset2, Offset3)).rgb DetailMapAtten first
            let tiles = vec(m, "VS:uvTiles", [1.0; 2]);
            let plain = |texture: Option<String>, scale: [f32; 2], offset: [f32; 2]| FxLayer {
                texture,
                scale,
                offset,
                red_squared: false,
                green: false,
                alpha_bias: 0.0,
                scalar: 1.0,
            };
            let detail = m.flag("DETAIL_MAP").then(|| m.texture("DetailMap")).flatten().map(|t| {
                (plain(Some(t), vec(m, "PS:DetailMapScale", [1.0; 2]), [f("PS:Offset2", 0.0), f("PS:Offset3", 0.0)]), f("PS:DetailMapAtten", 1.0))
            });
            return Some(Fx {
                layers: vec![plain(m.texture("DiffuseMap"), tiles, [0.0; 2])],
                op: FxOp::Add,
                mapping: FxMapping::Direct,
                second_tint: None,
                detail,
                tint,
                unlit,
                alpha_atten: 1.0,
                blend,
                base: [0.0; 3],
                lit: None,
            });
        }
        if shader("/Lotus/Shaders/WeaponEnergy.hlsl") {
            // Permutation 1 (MULTIPLY 40000001 multiplies instead): s = DiffuseMap(uv0 uvScales.xy
            // + uvOffsets.xy).g Scalar1 + SecondaryMap(.zw).r Scalar2, faded by
            // SmoothThresholdRange, then CombinerFX's CM_USING_TINT_COLOR gradient; alpha
            // s saturate(UnlitAtten) TintColor.a AlphaAtten. Fresnel mask and ripples are view/time
            // dependent and left out
            let (scales, offsets) = (vec(m, "VS:uvScales", [1.0; 4]), vec(m, "VS:uvOffsets", [0.0; 4]));
            let layer = |tex: &str, k: usize, scalar: &str| FxLayer {
                texture: m.texture(tex),
                scale: [scales[2 * k], scales[2 * k + 1]],
                offset: [offsets[2 * k], offsets[2 * k + 1]],
                red_squared: false,
                green: k == 0,
                alpha_bias: 0.0,
                scalar: f(scalar, 1.0),
            };
            return Some(Fx {
                layers: vec![layer("DiffuseMap", 0, "PS:Scalar1"), layer("SecondaryMap", 1, "PS:Scalar2")],
                op: if m.get("COMBINER_OP") == Some("MULTIPLY") { FxOp::Multiply } else { FxOp::Add },
                mapping: FxMapping::Tint {
                    low: vec(m, "PS:LowColor", [0.0, 0.0, 0.0, 1.0]),
                    high: vec(m, "PS:HighColor", [1.0; 4]),
                    secondary: vec(m, "PS:SecondaryTintColor", [0.0; 4]),
                    range: vec(m, "PS:TintSmoothRange", [0.2, 0.8]),
                    thresholds: vec(m, "PS:SmoothThresholdRange", [-1.0, 0.0]),
                },
                second_tint: None,
                detail: None,
                tint,
                unlit,
                alpha_atten: f("PS:AlphaAtten", 1.0),
                blend,
                base: [0.0; 3],
                lit: None,
            });
        }
        if shader("/Lotus/Shaders/Waterfalls.hlsl") {
            // Permutation 43, head-on: the mean of four DiffuseMap reds, at uv0 (u, v) lv1lv2Scale.xy,
            // (-u, v) lv1lv2Scale.zw + PanScale.zw, (u, v) lv3lv4Scale.xy + 2 PanScale.zw and
            // (-u, v) lv3lv4Scale.zw + 3 PanScale.zw, each times its Scalars component, then
            // TintColor UnlitAtten; alpha AlphaAtten. The time pan, v^uvPower stretch, desaturation,
            // fresnel and depth fade are left out
            let (a, b) = (vec(m, "PS:lv1lv2Scale", [1.0; 4]), vec(m, "PS:lv3lv4Scale", [1.0; 4]));
            let (pan, sc) = (vec(m, "PS:PanScale", [0.0; 4]), vec(m, "PS:Scalars", [1.0; 4]));
            let layer = |scale: [f32; 2], k: f32, scalar: f32| FxLayer {
                texture: m.texture("DiffuseMap"),
                scale,
                offset: [pan[2] * k, pan[3] * k],
                red_squared: false,
                green: false,
                alpha_bias: 0.0,
                scalar: scalar * 0.25,
            };
            return Some(Fx {
                layers: vec![
                    layer([a[0], a[1]], 0.0, sc[0]),
                    layer([-a[2], a[3]], 1.0, sc[1]),
                    layer([b[0], b[1]], 2.0, sc[2]),
                    layer([-b[2], b[3]], 3.0, sc[3]),
                ],
                op: FxOp::SumRed,
                mapping: FxMapping::Direct,
                second_tint: None,
                detail: None,
                tint,
                unlit,
                alpha_atten: f("PS:AlphaAtten", 1.0),
                blend,
                base: [0.0; 3],
                lit: None,
            });
        }
        if shader("/EE/Shaders/Glass.hlsl") {
            // Permutation 100009: DiffuseMap(uv0 UvScale.xy).rgb TintColor + BaseColor, plus the
            // reflection (left to the renderer); alpha TintColor.a AlphaAtten DiffuseMap.a
            let s = vec(m, "PS:UvScale", [1.0; 2]);
            let b = vec(m, "PS:BaseColor", [0.0; 3]);
            return Some(Fx {
                layers: vec![FxLayer { texture: m.texture("DiffuseMap"), scale: s, offset: [0.0; 2], red_squared: false, green: false, alpha_bias: 0.0, scalar: 1.0 }],
                op: FxOp::Add,
                mapping: FxMapping::Direct,
                second_tint: None,
                detail: None,
                tint,
                unlit: 1.0,
                alpha_atten: f("PS:AlphaAtten", 1.0),
                blend: FxBlend::Alpha,
                base: b,
                lit: Some(f("PS:Roughness", 0.0)),
            });
        }
        None
    }
}

fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    if hi == lo {
        return f32::from(u8::from(x >= hi));
    }
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp4(a: [f32; 4], b: [f32; 4], w: f32) -> [f32; 4] {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * w)
}

/// The combined, unmapped value of the layers (each already scaled by its scalar), as the
/// CombinerFXFill permutations 1, 10000001, 20000001, 30000101, 40000001 and 50050001 do.
pub fn combine(op: FxOp, s: &[[f32; 4]]) -> [f32; 4] {
    let get = |i: usize| s.get(i).copied().unwrap_or([0.0; 4]);
    let (a, b, c) = (get(0), get(1), get(2));
    let add = |x: [f32; 4], y: [f32; 4]| std::array::from_fn(|k| x[k] + y[k]);
    let mul = |x: [f32; 4], y: [f32; 4]| std::array::from_fn(|k| x[k] * y[k]);
    match op {
        FxOp::Add if s.len() < 2 => a,
        FxOp::Multiply if s.len() < 2 => a,
        FxOp::Add => add(a, b),
        FxOp::Multiply => mul(a, b),
        FxOp::AddThree => add(add(a, b), c),
        FxOp::MultiplyThree => mul(mul(a, b), c),
        FxOp::AddTwoMultiplyOne => mul(add(a, b), c),
        FxOp::MultiplyTwoAddOne => add(mul(a, b), c),
        FxOp::LerpByThird(r) => lerp4(a, b, smoothstep(r[0], r[1], c[0])),
        FxOp::SumRed => [s.iter().map(|x| x[0]).sum(); 4],
    }
}

/// CM_USING_TINT_COLOR's colour and alpha for the red value `s` (after the vertex red and the
/// SmoothThresholds fade). The shader's saturation fix-up between the gradient ends is left out.
pub fn tint_map(s: f32, tint: [f32; 4], low: [f32; 4], high: [f32; 4], secondary: [f32; 4], range: [f32; 2]) -> ([f32; 3], f32) {
    let mid = lerp4(tint, secondary, secondary[3]);
    let lo = lerp4(low, mid, (2.0 * s).clamp(0.0, 1.0));
    let hi = lerp4(tint, high, (2.0 * s - 1.0).clamp(0.0, 1.0));
    let c = lerp4(lo, hi, smoothstep(range[0], range[1], s));
    ([c[0] * s, c[1] * s, c[2] * s], s * tint[3])
}

/// The SmoothThresholdsStartEnd fade of the red value.
fn threshold(s: f32, t: [f32; 2]) -> f32 {
    s * smoothstep(t[0], t[1], s)
}

pub struct FxBake {
    /// Black, with the coverage in alpha.
    pub base_color: Image,
    /// sRGB colour divided by `strength`.
    pub emissive: Image,
    pub strength: f32,
}

/// Bakes an [`Fx`] material over one UV0 tile. Leaves out vertex colours (the red multiplier and
/// alpha fades; `model --vertex-colors` writes them), scrolling, flipbooks, fresnel and soft
/// clips (view and depth dependent) and the fog volume.
pub fn bake_fx(fx: &Fx, packages: &mut TexturePackages) -> Result<Option<FxBake>> {
    let mut load = |p: &Option<String>| -> Result<Option<Rc<Image>>> {
        // Runtime render targets (e.g. /EE/Materials/PortraitTarget) have no texture data; treat them as unbound.
        p.as_ref().filter(|p| packages.contains(p)).map(|p| Ok(Rc::new(Image::from_texture(&packages.load(p)?)?))).transpose()
    };
    let imgs = fx.layers.iter().map(|l| load(&l.texture)).collect::<Result<Vec<_>>>()?;
    let detail = fx.detail.as_ref().map(|(l, a)| Ok::<_, anyhow::Error>((l, load(&l.texture)?, *a))).transpose()?;
    let map = match &fx.mapping {
        FxMapping::ColorMap { map, .. } => load(&Some(map.clone()))?,
        _ => None,
    };
    if imgs.iter().all(|i| i.is_none()) {
        return Ok(None);
    }
    // shortcut: one UV0 tile; a non-integer uvScale repeats inexactly past it. Upgrade: bake over the mesh's UV bounds.
    let size = fx
        .layers
        .iter()
        .zip(&imgs)
        .filter_map(|(l, i)| i.as_ref().map(|i| i.width.max(i.height) as f32 * l.scale[0].abs().max(l.scale[1].abs()).max(1.0)))
        .fold(64.0f32, f32::max)
        .min(2048.0) as u32;
    let size = size.next_power_of_two().min(2048).min(crate::pbr::uv1_cap());
    let mut px = vec![([0.0f32; 3], 0.0f32); size as usize * size as usize];
    for y in 0..size {
        for x in 0..size {
            let (u, v) = ((x as f32 + 0.5) / size as f32, (y as f32 + 0.5) / size as f32);
            let at = |l: &FxLayer, i: &Option<Rc<Image>>| -> [f32; 4] {
                let Some(i) = i else { return [0.0; 4] };
                let s = sample(i, u * l.scale[0] + l.offset[0], v * l.scale[1] + l.offset[1]);
                let mut c = [srgb_to_linear(s[0]), srgb_to_linear(s[1]), srgb_to_linear(s[2]), s[3]];
                if l.red_squared {
                    c = [c[0] * c[0]; 4];
                }
                if l.green {
                    c[0] = c[1];
                }
                c[3] = (c[3] + l.alpha_bias).clamp(0.0, 1.0);
                c.map(|k| k * l.scalar)
            };
            let mut s: Vec<[f32; 4]> = fx.layers.iter().zip(&imgs).map(|(l, i)| at(l, i)).collect();
            if let (Some(t), Some(b)) = (fx.second_tint, s.get_mut(1)) {
                *b = std::array::from_fn(|k| b[k] * t[k]);
            }
            let c = combine(fx.op, &s);
            let (rgb, a) = match &fx.mapping {
                FxMapping::Direct => {
                    let mut rgb = [c[0], c[1], c[2]];
                    if let Some((l, Some(i), atten)) = &detail {
                        let d = at(l, &Some(Rc::clone(i)));
                        rgb = std::array::from_fn(|k| rgb[k] + d[k] * atten);
                    }
                    (std::array::from_fn(|k| rgb[k] * fx.tint[k] * fx.unlit + fx.base[k]), c[3] * fx.tint[3] * fx.unlit)
                }
                FxMapping::Tint { low, high, secondary, range, thresholds } => {
                    let r = threshold(c[0], *thresholds);
                    let (rgb, a) = tint_map(r, fx.tint, *low, *high, *secondary, *range);
                    (rgb.map(|k| k * fx.unlit), a * fx.unlit.clamp(0.0, 1.0))
                }
                FxMapping::ColorMap { y, before, after, thresholds, .. } => {
                    let r = threshold(c[0], *thresholds) * (1.0 + before * (fx.tint[0] - 1.0)) * fx.unlit;
                    let m = map.as_ref().map_or([1.0; 4], |i| sample(i, r.clamp(0.0, 1.0), *y));
                    let t: [f32; 4] = std::array::from_fn(|k| 1.0 + after * (fx.tint[k] - 1.0));
                    (std::array::from_fn(|k| srgb_to_linear(m[k]) * t[k]), m[3] * t[3])
                }
            };
            px[(y * size + x) as usize] = (rgb.map(|k| k.max(0.0)), (a * fx.alpha_atten).clamp(0.0, 1.0));
        }
    }
    // Emission and coverage that give the same result over a background: see FxBlend
    let out: Vec<([f32; 3], f32)> = px
        .iter()
        .map(|&(c, a)| match fx.blend {
            FxBlend::Opaque => (c, 1.0),
            FxBlend::Alpha => (c, a),
            FxBlend::Premultiplied { additive } => {
                let a = if additive { c.iter().fold(0.0f32, |m, &k| m.max(k)).min(1.0) } else { a };
                (c.map(|k| if a > 1e-4 { k / a } else { 0.0 }), a)
            }
        })
        .collect();
    let strength = out.iter().flat_map(|(c, _)| c.iter().copied()).fold(1.0f32, f32::max);
    let (mut base, mut emissive) = (Image::new(size, size), Image::new(size, size));
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    for (i, (c, a)) in out.iter().enumerate() {
        base.rgba[i * 4..i * 4 + 4].copy_from_slice(&[0, 0, 0, q(*a)]);
        let e = c.map(|k| q(linear_to_srgb(k / strength)));
        emissive.rgba[i * 4..i * 4 + 4].copy_from_slice(&[e[0], e[1], e[2], 255]);
    }
    Ok(Some(FxBake { base_color: base, emissive, strength }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combiner_ops_and_tint_mapping() {
        let (a, b, c) = ([0.2; 4], [0.5; 4], [1.0; 4]);
        assert_eq!(combine(FxOp::Add, &[a, b]), [0.7; 4]);
        assert_eq!(combine(FxOp::Multiply, &[a, b]), [0.1; 4]);
        assert_eq!(combine(FxOp::AddTwoMultiplyOne, &[a, b, [0.5; 4]]), [0.35; 4]);
        assert_eq!(combine(FxOp::LerpByThird([0.0, 1.0]), &[a, b, c]), b);
        assert_eq!(combine(FxOp::Add, &[a]), a);
        assert_eq!(combine(FxOp::SumRed, &[[0.25, 9.0, 9.0, 9.0]; 4]), [1.0; 4]);
        // s = 1: HighColor at full value; s = 0: nothing
        let (rgb, alpha) = tint_map(1.0, [0.5, 0.5, 0.5, 1.0], [0.0; 4], [1.0, 0.0, 0.0, 1.0], [0.0; 4], [0.2, 0.8]);
        assert_eq!((rgb, alpha), ([1.0, 0.0, 0.0], 1.0));
        assert_eq!(tint_map(0.0, [0.5; 4], [0.0; 4], [1.0; 4], [0.0; 4], [0.2, 0.8]).1, 0.0);
        // WeaponEnergy: the first map's green channel is the value, the fade keeps s above its range
        assert_eq!(threshold(0.5, [-1.0, 0.0]), 0.5);
        assert_eq!(threshold(0.2, [0.3, 0.4]), 0.0);
    }
}
