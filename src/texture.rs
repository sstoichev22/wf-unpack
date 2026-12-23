//! Textures, split across `H.Texture`, `B.Texture` and `F.Texture`.
//!
//! The `H.` entry is a [`CommonHeader`] followed by (little-endian):
//!
//! ```text
//! u8  body_mips       number of mip levels stored in B.
//! u8  full_mips       number of mip levels stored in F.
//! u8  unknown
//! u8  format          see `Format::from_code`
//! u32 count
//! u32 unknown[count]  increasing values, one per level or so (offsets?)
//! u16 width, height             size of the top mip level
//! u16 body_width, body_height   size of the largest level in B. (0 if none)
//! ...                           more fields, not needed to read the pixels
//! ```
//!
//! The pixels are a mip chain split in two: `F.` holds the `full_mips`
//! largest levels and `B.` the `body_mips` levels after them. Each part
//! stores its levels smallest first. The chain does not always go down to
//! 1x1 (interface art often has a single level), and does not always start
//! at the size in the header: many textures ship without their top one or
//! two levels, in which case the largest level present is used.
//!
//! Cubemaps (type 177) store six faces per level, like the probes (type 183).
//! Volumes (type 174, colour-grading LUTs among them) store `depth` slices per
//! level; the depth is the first `u32` after the fields above. Arrays (type 166)
//! are not in the current game.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};

use crate::bytes::Reader;
use crate::cache::Package;
use crate::header::CommonHeader;

pub const KIND_ARRAY: u16 = 166;
pub const KIND_CUBEMAP: u16 = 177;
pub const KIND_VOLUME: u16 = 174;
/// Reflection probes of levels (`<N>_cross.hdr` in `H.LightMap`): a BC6H cube
/// map, six faces per mip level (see [`CubeTexture`]).
pub const KIND_PROBE: u16 = 183;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Bc1,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc6h,
    Bc7,
    Bgra8,
    A8,
    R16,
    /// DXGI R10G10B10A2_UNORM (code 33, the `.cube` colour-grading LUTs).
    Rgb10A2,
}

impl Format {
    pub fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 | 1 => Format::Bc1,
            2 => Format::Bc2,
            3 => Format::Bc3,
            6 => Format::Bc4,
            7 => Format::Bc5,
            10 => Format::Bgra8,
            12 => Format::A8,
            30 => Format::R16,
            33 => Format::Rgb10A2,
            34 => Format::Bc7,
            35 => Format::Bc6h,
            _ => return None,
        })
    }

    pub fn is_block_compressed(self) -> bool {
        !matches!(self, Format::Bgra8 | Format::A8 | Format::R16 | Format::Rgb10A2)
    }

    /// Bytes per 4x4 block, or per pixel for uncompressed formats.
    fn unit_size(self) -> usize {
        match self {
            Format::Bc1 | Format::Bc4 => 8,
            Format::Bc2 | Format::Bc3 | Format::Bc5 | Format::Bc6h | Format::Bc7 => 16,
            Format::Bgra8 | Format::Rgb10A2 => 4,
            Format::A8 => 1,
            Format::R16 => 2,
        }
    }

    /// Size in bytes of one image of the given dimensions.
    pub fn image_size(self, width: u32, height: u32) -> usize {
        let (w, h) = (width.max(1) as usize, height.max(1) as usize);
        if self.is_block_compressed() {
            w.div_ceil(4) * h.div_ceil(4) * self.unit_size()
        } else {
            w * h * self.unit_size()
        }
    }

    /// DXGI_FORMAT value for the DDS DX10 header.
    fn dxgi(self) -> u32 {
        match self {
            Format::Bc1 => 71,
            Format::Bc2 => 74,
            Format::Bc3 => 77,
            Format::Bc4 => 80,
            Format::Bc5 => 83,
            Format::Bc6h => 95,
            Format::Bc7 => 98,
            Format::Bgra8 => 87,
            Format::A8 => 65,
            Format::R16 => 56,
            Format::Rgb10A2 => 24,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TextureHeader {
    pub common: CommonHeader,
    pub body_mips: u8,
    pub full_mips: u8,
    pub unknown: u8,
    pub format_code: u8,
    pub format: Option<Format>,
    pub extra: Vec<u32>,
    pub width: u16,
    pub height: u16,
    pub body_width: u16,
    pub body_height: u16,
    /// Bytes after the fields above.
    pub rest_len: usize,
    /// Slices of a volume texture (type 174); 1 for every other type.
    pub depth: u32,
}

impl TextureHeader {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let common = CommonHeader::parse(data).context("common header")?;
        let mut r = Reader::at(data, common.len)?;
        let body_mips = r.u8()?;
        let full_mips = r.u8()?;
        let unknown = r.u8()?;
        let format_code = r.u8()?;
        let count = r.u32()?;
        ensure!(
            count < 1024,
            "implausible texture header array size {count}"
        );
        let extra = (0..count).map(|_| r.u32()).collect::<Result<_>>()?;
        let width = r.u16()?;
        let height = r.u16()?;
        let body_width = r.u16()?;
        let body_height = r.u16()?;
        let rest = r.rest();
        let rest_len = rest.len();
        // Noise volumes (`*_vn`) are stored as type 177 with a 0 where cube maps have a 1
        let depth = match rest {
            [a, b, c, d, ..] if common.kind == KIND_VOLUME => u32::from_le_bytes([*a, *b, *c, *d]),
            [a, b, c, d, 0, ..] if common.kind == KIND_CUBEMAP => u32::from_le_bytes([*a, *b, *c, *d]),
            _ => 1,
        };
        ensure!((1..=4096).contains(&depth), "implausible texture depth {depth}");
        let format = Format::from_code(format_code);
        Ok(TextureHeader {
            common,
            body_mips,
            full_mips,
            unknown,
            format_code,
            format,
            extra,
            width,
            height,
            body_width,
            body_height,
            rest_len,
            depth,
        })
    }

    /// Byte sizes of the full mip chain, top level first.
    pub fn level_sizes(&self) -> Result<Vec<usize>> {
        let format = self
            .format
            .with_context(|| format!("unknown texture format code {}", self.format_code))?;
        let (w, h) = (u32::from(self.width), u32::from(self.height));
        ensure!(w > 0 && h > 0, "texture has zero size");
        let levels = 32 - w.max(h).leading_zeros();
        let levels = levels.max(32 - self.depth.leading_zeros());
        Ok((0..levels)
            .map(|l| format.image_size(w >> l, h >> l) * (self.depth >> l).max(1) as usize)
            .collect())
    }
}

pub struct Texture {
    pub header: TextureHeader,
    pub format: Format,
    /// Size of `mips[0]`; smaller than the header's when top levels are missing.
    pub width: u32,
    pub height: u32,
    /// Images in each level: 6 faces (+X, -X, +Y, -Y, +Z, -Z) for a cube map, else 1.
    pub layers: u32,
    /// Slices of `mips[0]` (a volume texture); 1 for flat textures.
    pub depth: u32,
    /// Mip levels, largest first; a level holds its faces or slices one after the other.
    pub mips: Vec<Vec<u8>>,
}

/// Where the levels of a texture are: `F.` holds `full` levels starting at
/// level `first` of the header's chain, `B.` the `body` levels after them.
#[derive(Debug, PartialEq, Eq)]
pub struct Layout {
    pub first: usize,
    pub full: usize,
    pub body: usize,
}

impl TextureHeader {
    /// Matches the header against the sizes of the `B.` and `F.` parts.
    pub fn layout(&self, body_len: usize, full_len: usize) -> Result<Layout> {
        self.layout_layers(1, body_len, full_len)
    }

    /// The images per mip level (6 for a cube map; an array's count is found from the part
    /// sizes, as its header does not hold it in a known place) and where the levels are.
    pub fn layers_layout(&self, body_len: usize, full_len: usize) -> Result<(usize, Layout)> {
        match self.common.kind {
            KIND_CUBEMAP if self.depth == 1 => Ok((6, self.layout_layers(6, body_len, full_len)?)),
            KIND_ARRAY => (1..=512)
                .find_map(|n| self.layout_layers(n, body_len, full_len).ok().map(|l| (n, l)))
                .with_context(|| format!("no layer count fits the array parts ({full_len} F. bytes, {body_len} B. bytes)")),
            _ => Ok((1, self.layout(body_len, full_len)?)),
        }
    }

    /// Like [`TextureHeader::layout`] for a texture whose every mip level holds
    /// `layers` images (6 for a cube map).
    pub fn layout_layers(&self, layers: usize, body_len: usize, full_len: usize) -> Result<Layout> {
        let sizes: Vec<usize> = self.level_sizes()?.iter().map(|s| s * layers).collect();
        let (body, full) = (usize::from(self.body_mips), usize::from(self.full_mips));
        ensure!(body + full > 0, "texture has no mip levels");
        let fits = |from: usize, count: usize, len: usize| sizes.get(from..from + count).is_some_and(|s| s.iter().sum::<usize>() == len);
        let find = |body: usize| (0..sizes.len()).find(|&k| fits(k, full, full_len) && fits(k + full, body, body_len));
        // A few textures ship their F. levels without the B. part (not in B.Texture at all):
        // the smaller levels are then missing and only the F. ones are read
        if let (None, 0, true) = (find(body), body_len, full > 0) {
            if let Some(first) = find(0) {
                return Ok(Layout { first, full, body: 0 });
            }
        }
        let first = find(body)
            .with_context(|| {
                let (w, h) = (self.width, self.height);
                format!("{full} F. levels ({full_len} bytes) + {body} B. levels ({body_len} bytes) fit no part of the {w}x{h} chain {sizes:?}")
            })?;
        Ok(Layout { first, full, body })
    }
}

/// Splits the `F.` and `B.` parts into levels, largest first.
fn split_levels(sizes: &[usize], layout: &Layout, body: &[u8], full: &[u8]) -> Vec<Vec<u8>> {
    let mut mips = Vec::with_capacity(layout.full + layout.body);
    for (part, levels) in [
        (full, &sizes[layout.first..layout.first + layout.full]),
        (body, &sizes[layout.first + layout.full..][..layout.body]),
    ] {
        // Stored smallest first: the largest level is at the end
        let mut end = part.len();
        for &size in levels {
            mips.push(part[end - size..end].to_vec());
            end -= size;
        }
    }
    mips
}

/// A cube map: for every mip level, six square faces in the order +X, -X, +Y,
/// -Y, +Z, -Z (Direct3D's order; see [`crate::probe`] for the orientation).
pub struct CubeTexture {
    pub header: TextureHeader,
    pub format: Format,
    /// Size of `mips[0]` faces; smaller than the header's when top levels are missing.
    pub size: u32,
    /// Mip levels, largest first, each with its six faces.
    pub mips: Vec<[Vec<u8>; 6]>,
}

impl CubeTexture {
    /// Splits the `B.` and `F.` parts of a type 183 texture. Each part stores
    /// its levels smallest first, and a level is its six faces one after the other.
    pub fn from_parts(header: TextureHeader, body: &[u8], full: &[u8]) -> Result<Self> {
        ensure!(
            header.common.kind == KIND_PROBE,
            "texture type {} is not a reflection probe ({KIND_PROBE})",
            header.common.kind
        );
        ensure!(
            header.width == header.height,
            "cube map faces must be square"
        );
        let layout = header.layout_layers(6, body.len(), full.len())?;
        let sizes = header.level_sizes()?;
        let format = header.format.context("unknown texture format")?;
        let mut mips = Vec::with_capacity(layout.full + layout.body);
        for (part, levels) in [
            (full, &sizes[layout.first..layout.first + layout.full]),
            (body, &sizes[layout.first + layout.full..][..layout.body]),
        ] {
            let mut end = part.len();
            for &size in levels {
                let level = &part[end - 6 * size..end];
                mips.push(std::array::from_fn(|f| {
                    level[f * size..(f + 1) * size].to_vec()
                }));
                end -= 6 * size;
            }
        }
        let size = (u32::from(header.width) >> layout.first).max(1);
        Ok(CubeTexture {
            header,
            format,
            size,
            mips,
        })
    }
}

/// The three texture packages, opened once for loading many textures.
pub struct TexturePackages {
    head: Package,
    body: Option<Package>,
    full: Option<Package>,
}

impl TexturePackages {
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_family(dir, "Texture")
    }

    /// Opens `H.<family>`, `B.<family>` and `F.<family>`: `Texture`, or
    /// `LightMap` for the baked lighting of levels.
    pub fn open_family(dir: &Path, family: &str) -> Result<Self> {
        let head = Package::open_in(dir, &format!("H.{family}"))?
            .with_context(|| format!("no H.{family} package"))?;
        Ok(TexturePackages {
            head,
            body: Package::open_in(dir, &format!("B.{family}"))?,
            full: Package::open_in(dir, &format!("F.{family}"))?,
        })
    }

    pub fn contains(&self, path: &str) -> bool {
        self.head.toc.get(path).is_some()
    }

    fn parts(&mut self, path: &str) -> Result<(TextureHeader, Vec<u8>, Vec<u8>)> {
        let h = self
            .head
            .read_path(path)?
            .with_context(|| format!("{path} is not in {}", self.head.name))?;
        let header = TextureHeader::parse(&h)?;
        let part = |pkg: &mut Option<Package>| -> Result<Vec<u8>> {
            Ok(match pkg {
                Some(p) => p.read_path(path)?.unwrap_or_default(),
                None => Vec::new(),
            })
        };
        let body = part(&mut self.body)?;
        let full = part(&mut self.full)?;
        Ok((header, body, full))
    }

    pub fn load(&mut self, path: &str) -> Result<Texture> {
        let (header, body, full) = self.parts(path)?;
        Texture::from_parts(header, &body, &full).with_context(|| path.to_string())
    }

    /// Loads a reflection probe (type 183).
    pub fn load_cube(&mut self, path: &str) -> Result<CubeTexture> {
        let (header, body, full) = self.parts(path)?;
        CubeTexture::from_parts(header, &body, &full).with_context(|| path.to_string())
    }
}

impl Texture {
    pub fn from_parts(header: TextureHeader, body: &[u8], full: &[u8]) -> Result<Self> {
        if header.common.kind == KIND_PROBE {
            bail!("a reflection probe (type {KIND_PROBE}) is a cube map: use CubeTexture");
        }
        let (layers, layout) = header.layers_layout(body.len(), full.len())?;
        let sizes: Vec<usize> = header.level_sizes()?.iter().map(|s| s * layers).collect();
        let format = header.format.unwrap();
        let mips = split_levels(&sizes, &layout, body, full);
        let width = (u32::from(header.width) >> layout.first).max(1);
        let height = (u32::from(header.height) >> layout.first).max(1);
        let depth = (header.depth >> layout.first).max(1);
        Ok(Texture {
            header,
            format,
            width,
            height,
            layers: layers as u32,
            depth,
            mips,
        })
    }

    /// Loads a texture by path from a `Cache.Windows` folder.
    pub fn load(dir: &Path, path: &str) -> Result<Self> {
        TexturePackages::open(dir)?.load(path)
    }

    /// A DDS file with every mip level. Block-compressed formats up to BC5
    /// use the classic FourCC header; the rest use the DX10 extension.
    pub fn to_dds(&self) -> Vec<u8> {
        const DDSD_CAPS: u32 = 0x1;
        const DDSD_HEIGHT: u32 = 0x2;
        const DDSD_WIDTH: u32 = 0x4;
        const DDSD_PIXELFORMAT: u32 = 0x1000;
        const DDSD_MIPMAPCOUNT: u32 = 0x2_0000;
        const DDSD_LINEARSIZE: u32 = 0x8_0000;
        const DDPF_FOURCC: u32 = 0x4;
        const DDSCAPS_COMPLEX: u32 = 0x8;
        const DDSCAPS_TEXTURE: u32 = 0x1000;
        const DDSCAPS_MIPMAP: u32 = 0x40_0000;
        const DDSD_DEPTH: u32 = 0x80_0000;
        const DDSCAPS2_CUBEMAP_ALLFACES: u32 = 0x200 | 0xFC00;
        const DDSCAPS2_VOLUME: u32 = 0x20_0000;
        let cube = self.layers == 6 && self.header.common.kind == KIND_CUBEMAP;
        let (array, volume) = (self.layers > 1 && !cube, self.depth > 1);

        let fourcc = |s: &[u8; 4]| u32::from_le_bytes(*s);
        let four_cc = match self.format {
            Format::Bc1 => fourcc(b"DXT1"),
            Format::Bc2 => fourcc(b"DXT3"),
            Format::Bc3 => fourcc(b"DXT5"),
            Format::Bc4 => fourcc(b"ATI1"),
            Format::Bc5 if !array => fourcc(b"ATI2"),
            _ => fourcc(b"DX10"),
        };
        // An array needs the DX10 header for its count
        let four_cc = if array { fourcc(b"DX10") } else { four_cc };
        let mut caps = DDSCAPS_TEXTURE;
        if self.mips.len() > 1 {
            caps |= DDSCAPS_COMPLEX | DDSCAPS_MIPMAP;
        }
        if cube || volume {
            caps |= DDSCAPS_COMPLEX;
        }
        let data_len: usize = self.mips.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(4 + 124 + 20 + data_len);
        let mut put = |v: u32| out.extend_from_slice(&v.to_le_bytes());
        put(fourcc(b"DDS "));
        put(124);
        put(DDSD_CAPS
            | DDSD_HEIGHT
            | DDSD_WIDTH
            | DDSD_PIXELFORMAT
            | DDSD_MIPMAPCOUNT
            | DDSD_LINEARSIZE
            | if volume { DDSD_DEPTH } else { 0 });
        put(self.height);
        put(self.width);
        put((self.mips[0].len() / (self.layers * self.depth) as usize) as u32);
        put(if volume { self.depth } else { 0 });
        put(self.mips.len() as u32);
        for _ in 0..11 {
            put(0);
        }
        // Pixel format: size, flags, FourCC, then bit count and masks (unused with FourCC)
        put(32);
        put(DDPF_FOURCC);
        put(four_cc);
        for _ in 0..5 {
            put(0);
        }
        put(caps);
        put(if cube {
            DDSCAPS2_CUBEMAP_ALLFACES
        } else if volume {
            DDSCAPS2_VOLUME
        } else {
            0
        });
        for _ in 0..3 {
            put(0);
        }
        if four_cc == fourcc(b"DX10") {
            put(self.format.dxgi());
            put(if volume { 4 } else { 3 }); // D3D10_RESOURCE_DIMENSION_TEXTURE3D / 2D
            put(if cube { 0x4 } else { 0 }); // D3D10_RESOURCE_MISC_TEXTURECUBE
            put(if array { self.layers } else { 1 }); // array size
            put(0);
        }
        if self.layers > 1 {
            // DDS stores a cube map or array image by image, each with all its levels
            let n_layers = self.layers as usize;
            for face in 0..n_layers {
                for mip in &self.mips {
                    let n = mip.len() / n_layers;
                    out.extend_from_slice(&mip[face * n..(face + 1) * n]);
                }
            }
        } else {
            for mip in &self.mips {
                out.extend_from_slice(mip);
            }
        }
        out
    }

    /// How many images the top level holds (cube faces or volume slices); `to_rgba` puts
    /// them side by side, so the picture is `images` times as wide as one image.
    pub fn images(&self) -> u32 {
        self.layers * self.depth
    }

    /// Decodes the top mip level to 8-bit RGBA (BC6H is clamped to [0, 1]); the faces of a
    /// cube map or the slices of a volume are laid out left to right.
    pub fn to_rgba(&self) -> Result<Vec<u8>> {
        let n = self.images() as usize;
        if n == 1 {
            return self.image_rgba(&self.mips[0]);
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let size = self.mips[0].len() / n;
        let mut out = vec![0u8; w * n * h * 4];
        for i in 0..n {
            let img = self.image_rgba(&self.mips[0][i * size..(i + 1) * size])?;
            for y in 0..h {
                let dst = (y * w * n + i * w) * 4;
                out[dst..dst + w * 4].copy_from_slice(&img[y * w * 4..(y + 1) * w * 4]);
            }
        }
        Ok(out)
    }

    fn image_rgba(&self, top: &[u8]) -> Result<Vec<u8>> {
        let (w, h) = (self.width as usize, self.height as usize);
        let block_format = match self.format {
            Format::Bc1 => Some(bcn_decode::Format::Bc1),
            Format::Bc2 => Some(bcn_decode::Format::Bc2),
            Format::Bc3 => Some(bcn_decode::Format::Bc3),
            Format::Bc4 => Some(bcn_decode::Format::Bc4),
            Format::Bc5 => Some(bcn_decode::Format::Bc5),
            Format::Bc6h => Some(bcn_decode::Format::Bc6hUf16),
            Format::Bc7 => Some(bcn_decode::Format::Bc7),
            _ => None,
        };
        if let Some(format) = block_format {
            // Edge blocks of sizes that are not multiples of 4 are cropped by the decoder
            let mut pixels = bcn_decode::decode_rgba8_to_vec(format, top, w, h)
                .map_err(|e| anyhow::anyhow!("texture decoding: {e}"))?;
            if self.format == Format::Bc4 {
                // One channel: show it as grey
                for px in pixels.as_chunks_mut::<4>().0 {
                    *px = [px[0], px[0], px[0], 255];
                }
            }
            return Ok(pixels);
        }
        let mut rgba = Vec::with_capacity(w * h * 4);
        match self.format {
            Format::Bgra8 => {
                for px in top.as_chunks::<4>().0 {
                    rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
            }
            Format::A8 => {
                for &a in top {
                    rgba.extend_from_slice(&[0xFF, 0xFF, 0xFF, a]);
                }
            }
            Format::R16 => {
                for c in top.as_chunks::<2>().0 {
                    let v = c[1]; // high byte of a 16-bit value
                    rgba.extend_from_slice(&[v, v, v, 0xFF]);
                }
            }
            Format::Rgb10A2 => {
                for c in top.as_chunks::<4>().0 {
                    let v = u32::from_le_bytes(*c);
                    let ch = |s: u32| (((v >> s) & 1023) >> 2) as u8;
                    rgba.extend_from_slice(&[ch(0), ch(10), ch(20), (v >> 30) as u8 * 85]);
                }
            }
            _ => unreachable!(),
        }
        Ok(rgba)
    }

    pub fn to_png(&self) -> Result<Vec<u8>> {
        encode_png(self.width * self.images(), self.height, &self.to_rgba()?)
    }
}

/// An 8-bit RGBA image of `width` x `height` pixels as PNG bytes (written as RGB when fully opaque).
pub fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    let (px, _) = rgba.as_chunks::<4>();
    let opaque = px.iter().all(|p| p[3] == 255);
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, width, height);
    enc.set_color(if opaque { png::ColorType::Rgb } else { png::ColorType::Rgba });
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header()?;
    if opaque {
        let rgb: Vec<u8> = px.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        writer.write_image_data(&rgb)?;
    } else {
        writer.write_image_data(rgba)?;
    }
    writer.finish()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::tests::build;

    #[test]
    fn encode_png_drops_alpha_only_when_opaque() {
        // PNG IHDR colour type is byte 25: 2 = RGB, 6 = RGBA.
        assert_eq!(encode_png(1, 2, &[1, 2, 3, 255, 4, 5, 6, 255]).unwrap()[25], 2);
        assert_eq!(encode_png(1, 2, &[1, 2, 3, 255, 4, 5, 6, 254]).unwrap()[25], 6);
    }

    fn header(format: u8, width: u16, height: u16, kind: u32) -> TextureHeader {
        let levels = (16 - width.max(height).leading_zeros()) as u8;
        header_mips(format, width, height, kind, levels - 1, 1)
    }

    fn header_mips(
        format: u8,
        width: u16,
        height: u16,
        kind: u32,
        body_mips: u8,
        full_mips: u8,
    ) -> TextureHeader {
        let mut raw = build(&["/Lotus/t.png"], "EnableStreaming=1\n", kind);
        raw.extend([body_mips, full_mips, 1, format]);
        raw.extend(1u32.to_le_bytes());
        raw.extend(0x2F89u32.to_le_bytes());
        raw.extend(width.to_le_bytes());
        raw.extend(height.to_le_bytes());
        raw.extend([0x80, 0, 0x80, 0]);
        TextureHeader::parse(&raw).unwrap()
    }

    #[test]
    fn parses_texture_header() {
        let h = header(3, 512, 256, 163);
        assert_eq!(h.format, Some(Format::Bc3));
        assert_eq!(
            (h.width, h.height, h.body_width, h.body_height, h.rest_len),
            (512, 256, 128, 128, 0)
        );
        assert_eq!((h.body_mips, h.full_mips), (9, 1));
        assert_eq!(h.extra, [0x2F89]);
        assert_eq!(h.common.kind, 163);
    }

    #[test]
    fn level_sizes() {
        // BC3 8x4: 2x1 blocks, 1x1 (4x2 rounds up), 1x1, 1x1
        assert_eq!(
            header(3, 8, 4, 163).level_sizes().unwrap(),
            [32, 16, 16, 16]
        );
        // BC1 non-square
        assert_eq!(
            header(1, 16, 4, 163).level_sizes().unwrap(),
            [32, 16, 8, 8, 8]
        );
        // Uncompressed
        assert_eq!(header(10, 4, 4, 163).level_sizes().unwrap(), [64, 16, 4]);
    }

    #[test]
    fn splits_body_and_full_into_levels() {
        // Uncompressed 4x4: levels of 64, 16 and 4 bytes, stored smallest first
        let small = [1u8; 4];
        let mid = [2u8; 16];
        let top = [3u8; 64];
        let body: Vec<u8> = small.iter().chain(&mid).copied().collect();
        let tex = Texture::from_parts(header(10, 4, 4, 163), &body, &top).unwrap();
        assert_eq!(tex.mips, [top.to_vec(), mid.to_vec(), small.to_vec()]);
        assert_eq!((tex.width, tex.height), (4, 4));
        // Everything in F.
        let full: Vec<u8> = body.iter().chain(&top).copied().collect();
        let tex = Texture::from_parts(header_mips(10, 4, 4, 163, 0, 3), &[], &full).unwrap();
        assert_eq!(tex.mips, [top.to_vec(), mid.to_vec(), small.to_vec()]);
        // A single level, no mips
        let tex = Texture::from_parts(header_mips(10, 4, 4, 163, 1, 0), &top, &[]).unwrap();
        assert_eq!((tex.width, tex.height, tex.mips.len()), (4, 4, 1));
        // Top level not shipped: the chain starts one level down
        let tex = Texture::from_parts(header_mips(10, 4, 4, 163, 2, 0), &body, &[]).unwrap();
        assert_eq!((tex.width, tex.height), (2, 2));
        assert_eq!(tex.mips, [mid.to_vec(), small.to_vec()]);
        // Sizes that fit no chain
        assert!(Texture::from_parts(header(10, 4, 4, 163), &[0; 5], &[]).is_err());
        assert!(
            Texture::from_parts(header(10, 4, 4, u32::from(KIND_CUBEMAP)), &body, &top).is_err()
        );
    }

    #[test]
    fn cube_array_and_volume_layouts() {
        // BGRA 2x2 with 2 levels: 16 + 4 bytes per image
        let cube = header_mips(10, 2, 2, u32::from(KIND_CUBEMAP), 2, 0);
        let tex = Texture::from_parts(cube, &[0; 120], &[]).unwrap();
        assert_eq!((tex.layers, tex.depth, tex.mips[0].len()), (6, 1, 96));
        // An array's layer count comes from the part sizes
        let array = header_mips(10, 2, 2, u32::from(KIND_ARRAY), 2, 0);
        let tex = Texture::from_parts(array, &[0; 60], &[]).unwrap();
        assert_eq!((tex.layers, tex.images()), (3, 3));
        assert_eq!(&tex.to_dds()[128 + 12..128 + 16], 3u32.to_le_bytes()); // DX10 array size
        // A volume's depth is the first value after the known fields; a missing B. is fine
        let mut raw = build(&["/Lotus/t_v.png"], "", u32::from(KIND_VOLUME));
        raw.extend([1, 0, 1, 10]);
        raw.extend(0u32.to_le_bytes());
        raw.extend([2, 0, 2, 0, 2, 0, 2, 0]);
        raw.extend(2u32.to_le_bytes());
        let tex = Texture::from_parts(TextureHeader::parse(&raw).unwrap(), &[7; 32], &[]).unwrap();
        assert_eq!((tex.depth, tex.images(), tex.mips.len()), (2, 2, 1));
    }

    #[test]
    fn dds_header() {
        let tex = Texture::from_parts(header(34, 4, 4, 163), &[0; 32], &[0; 16]).unwrap();
        let dds = tex.to_dds();
        assert_eq!(&dds[..4], b"DDS ");
        assert_eq!(u32::from_le_bytes(dds[12..16].try_into().unwrap()), 4); // height
        assert_eq!(u32::from_le_bytes(dds[28..32].try_into().unwrap()), 3); // mip count
        assert_eq!(&dds[84..88], b"DX10");
        assert_eq!(u32::from_le_bytes(dds[128..132].try_into().unwrap()), 98); // BC7
        assert_eq!(dds.len(), 148 + 48);
    }

    #[test]
    fn rgba_from_bgra() {
        let mut top = Vec::new();
        for _ in 0..16 {
            top.extend([10, 20, 30, 40]);
        }
        let tex = Texture::from_parts(header(10, 4, 4, 163), &[0; 20], &top).unwrap();
        assert_eq!(&tex.to_rgba().unwrap()[..4], &[30, 20, 10, 40]);
    }
}
