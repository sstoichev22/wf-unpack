//! [`rewrite_bridge::Provider`] for Warframe: lists the static (type 102)
//! and skinned (type 281) models of a `Cache.Windows` folder and loads them
//! as bridge [`Model`]s.
//!
//! Geometry goes through [`crate::scene::prepare`], the same conversion as
//! the glTF export: x is negated to turn the game's left-handed space into
//! the bridge's right-handed one, which also keeps characters facing +z.
//! Warframe's units are already metres (Excalibur stands 1.84 m tall), so
//! nothing is scaled. Materials are baked with [`crate::pbr`] as for glTF.
//!
//! Every mesh of a model shares one vertex buffer in the game; here each
//! bridge mesh gets only the vertices its LOD 0 triangles use.
//!
//! # Ids
//!
//! Ids are asset paths, the ones `list` returns.
//!
//! - A **model** id is the path of a static (type 102) or skinned (type 281) model.
//! - An **animated** id is a skinned model's path followed by `?animations=FILTER`.
//!   [`Provider::load_animated`] then also returns the clips whose path matches `FILTER`
//!   (a substring, or a glob with `*`, `**` and `?`; several filters can be given
//!   separated by `|`) and whose bones are all bones of the model: that is how the game
//!   retargets, and what `wf-unpack anim <model>` lists. Without the suffix no clip is
//!   loaded, since a Warframe skeleton fits about 25,000 clips. [`animated_id`] builds the
//!   id, and `load(id)` ignores the suffix so it stays the same model.
//!   Details of the clips are in [`crate::bridge_anim`].
//! - A **level** id is the path of a `.level`; `list` returns them as [`AssetKind::Level`] and
//!   [`Provider::load_scene`] builds the scene. Details are in [`crate::bridge_scene`]. The
//!   suffix `?collision` (see [`collision_id`]) gives the level's collision as a scene of its
//!   own.
//!
//! # Example
//!
//! ```no_run
//! use rewrite_bridge::{Provider, SceneModel, Target};
//! use wf_unpack::bridge::{animated_id, collision_id, Warframe};
//! use wf_unpack::player::Player;
//!
//! # fn main() -> Result<(), rewrite_bridge::BoxError> {
//! let game = std::path::Path::new("/path/to/Cache.Windows");
//! // Textures are baked at full size by default; a limit keeps big levels small
//! let wf = Warframe::open(game)?.with_max_texture(Some(1024));
//!
//! // A character with the clips of one stance. The clips animate the model's own nodes.
//! let sword = "/Lotus/Animations/Tenno/Movement/MeleeWeapon/Sword/";
//! let excalibur = wf.load_animated(&animated_id(
//!     "/Lotus/Characters/Tenno/Excalibur/Excalibur_skel.fbx",
//!     sword,
//! ))?;
//! let jog = excalibur
//!     .animation(&format!("{sword}JogForward_anim.fbx"))
//!     .unwrap();
//! // Root motion is the root bone's translation channel; events are in a side table
//! let root = excalibur.model.nodes.iter().position(|n| n.name == "GAME_C1_ROOT").unwrap();
//! let root_track = jog
//!     .channels
//!     .iter()
//!     .find(|c| c.node == root && c.target == Target::Translation)
//!     .unwrap();
//! let info = wf.clip_info(&jog.name).unwrap();
//! println!(
//!     "{} s, {} keys of root motion, StepL at {:?} s",
//!     jog.duration_s,
//!     root_track.times.len(),
//!     info.event_time("StepL")
//! );
//!
//! // A level as a scene: models once, instances many times, lights in candela
//! let level = "/Lotus/Levels/ClanDojo/ClanObstacleCourseA.level";
//! let scene = wf.load_scene(level)?;
//! let SceneModel::Inline(first) = &scene.models[scene.instances[0].model] else {
//!     unreachable!()
//! };
//! println!("{} instances of {} models; first: {}", scene.instances.len(), scene.models.len(), first.name);
//! // Its collision, as a second scene to build static physics bodies from
//! let collision = wf.load_scene(&collision_id(level))?;
//! println!("{} collision instances", collision.instances.len());
//!
//! // The movement values, each with the Packages.bin entity and key it came from
//! let player = Player::load(game)?;
//! println!(
//!     "max speed {} ({}), jump {}, gravity {}",
//!     player.ground.max_speed.value,
//!     player.ground.max_speed.cite(),
//!     player.jump.height.value,
//!     player.gravity.world.value[1]
//! );
//! # Ok(())
//! # }
//! ```

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use anyhow::{bail, ensure, Context, Result};
use rewrite_bridge::{
    AnimatedModel, Animation as BridgeAnimation, AssetInfo, AssetKind, BoxError, Image, Material,
    Mesh, Model, Node, Provider, Skin,
};

use crate::animation::{self, AnimHeader, KIND_ANIMATION};
use crate::bridge_anim::{self, ClipInfo};
use crate::build::{GameBuild, Strictness};
use crate::cache::Package;
use crate::clipspec::clip_spec;
use crate::header::CommonHeader;
use crate::level::TypeResolver;
use crate::model::{self, ModelHeader, KIND_SKINNED, KIND_STATIC};
use crate::packages::PackagesBin;
use crate::pbr::{self, Baked, MaterialBaker};
use crate::probe::Probe;
use crate::scene::{self, Scene};
use crate::texture::TexturePackages;
use crate::toc::{clip_filter_matches, Entry};

/// The suffix that asks for animation clips: `<model path>?animations=<filter>`.
pub const ANIMATIONS_SUFFIX: &str = "?animations=";
/// The suffix that asks for a level's collision: `<level path>?collision`.
pub const COLLISION_SUFFIX: &str = "?collision";
/// The most clips one `load_animated` returns by default; asking for more is an error that says
/// to narrow the filter (see [`Warframe::with_max_clips`]).
pub const DEFAULT_MAX_CLIPS: usize = 2000;

/// The id that loads `model` with the clips matching `filter`.
pub fn animated_id(model: &str, filter: &str) -> String {
    format!("{model}{ANIMATIONS_SUFFIX}{filter}")
}

/// The id that loads the collision scene of a level.
pub fn collision_id(level: &str) -> String {
    format!("{level}{COLLISION_SUFFIX}")
}

/// Splits an id into the asset path and the clip filter of an animated id.
pub fn split_animated_id(id: &str) -> (&str, Option<&str>) {
    match id.split_once(ANIMATIONS_SUFFIX) {
        Some((model, filter)) => (model, Some(filter)),
        None => (id, None),
    }
}

/// True for the paths [`Warframe::list`] reports as levels.
pub fn is_level(path: &str) -> bool {
    path.ends_with(".level")
}

/// `filter` is a substring, or a glob when it has `*` or `?` (see [`clip_filter_matches`]).
fn matches(filter: &str, path: &str) -> bool {
    clip_filter_matches(filter, path)
}

/// The Warframe provider: models, animated models and level scenes of one `Cache.Windows`
/// folder (see the module docs for the ids). It opens the packages once and can be shared
/// between threads; loads are serialised.
pub struct Warframe {
    game: PathBuf,
    textures: bool,
    max_texture: Option<u32>,
    max_clips: usize,
    inner: Mutex<Inner>,
    /// The side table of [`Provider::load_animated`]: clip name to its extra data
    clips: Mutex<BTreeMap<String, ClipInfo>>,
    /// The cube maps of `H.LightMap` decoded so far, by path (a failure is kept as its message).
    /// The install has about ten global cube maps, so the cache stays small, and the packages are
    /// opened only on a miss and dropped at once: holding their tables open cost 0.2 GB in a
    /// sweep over all levels.
    cubes: Mutex<HashMap<String, std::result::Result<Arc<Probe>, String>>>,
}

struct Inner {
    head: Package,
    body: Option<Package>,
    full: Option<Package>,
    /// Opened on the first load that bakes textures
    baker: Option<MaterialBaker>,
    /// Packages.bin for the clips' entities, read when the baker is not there to share it
    bin: Option<PackagesBin>,
    /// Model paths with their type, read once
    index: Option<Vec<(String, u16)>>,
    /// The models of the index that are whole characters ([`is_whole_character`])
    characters: HashSet<String>,
}

/// A clip that was found for a model but not loaded.
#[derive(Debug, Clone, PartialEq)]
pub struct SkippedClip {
    pub path: String,
    pub reason: String,
}

/// What [`Warframe::load_animated_clips`] returns: the bridge's [`AnimatedModel`] and the
/// data that has no place in it.
#[derive(Debug, Clone)]
pub struct AnimatedClips {
    pub model: AnimatedModel,
    /// Extra data of each clip, by `Animation::name` (see [`crate::bridge_anim`]): events, root
    /// motion, play rate and the Packages.bin entity.
    pub info: BTreeMap<String, ClipInfo>,
    /// Compatible clips that were left out, with the reason (undecoded formats, values the
    /// bridge cannot hold).
    pub skipped: Vec<SkippedClip>,
    /// Animation files that matched the filter but animate another skeleton.
    pub other_skeletons: usize,
}

/// The asset kind of a model. `whole_character` is [`is_whole_character`] of its header.
///
/// Weapons are told by their folder. Everything in `/Lotus/Characters/` is a character's *part*
/// until its header says otherwise: that folder also holds the helmets, armour, cloth, hair and
/// reference meshes that are worn on a character, and only a model that is a whole character is
/// [`AssetKind::Character`]. The rest, and everything else in the game, is a [`AssetKind::Prop`].
pub fn kind_of(path: &str, whole_character: bool) -> AssetKind {
    if path.starts_with("/Lotus/Weapons/") {
        AssetKind::Weapon
    } else if path.starts_with(CHARACTERS_FOLDER) && whole_character {
        AssetKind::Character
    } else {
        AssetKind::Prop
    }
}

/// The folder whose models may be characters.
const CHARACTERS_FOLDER: &str = "/Lotus/Characters/";

/// Whether a model's header describes a whole character, as opposed to a piece that is worn on
/// one. The rule reads only what the model says about itself:
///
/// - **a skeleton** (type 281). A static model (type 102), such as a cloth reference mesh or an
///   armour plate, has none: there is nothing to animate;
/// - **a full body rig**: the bones that carry weights include a head, a spine and at least three
///   of the four limbs (left and right arm, left and right leg). The game names them
///   `GAME_L1_ARM1`, `GAME_R1_LEG2`, `GAME_C1_HEAD1`, `GAME_C1_SPINE3`. Cloth hangs on rigs of its
///   own (`GAME_C1_FLOIN12`), and a helmet or a glove weights a handful of bones of the body's;
/// - **feet on the ground**: in its bind pose the mesh reaches down to y = 0, within
///   [`FEET_TOLERANCE_M`]. The bridge places characters by their feet, so a body that does not
///   reach the ground is a torso, a jacket or a pair of sleeves, whatever its rig says (they
///   share the body's whole skeleton in the game).
///
/// What the rule cannot tell: full-length garments that are skinned to the whole rig and reach the
/// ground (a Kubrow's armour, a body suit), which count as characters.
pub fn is_whole_character(header: &ModelHeader) -> bool {
    let Some(skeleton) = &header.skeleton else {
        return false;
    };
    // A bone name is `_`-separated tokens: a side (`L1`, `R1`, `C1`) and a part with a number
    let token = |name: &str, part: &str, side: Option<&str>| {
        let numbered = |t: &str, prefix: &str| {
            t.strip_prefix(prefix)
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        };
        let tokens: Vec<&str> = name.split('_').collect();
        tokens.iter().any(|t| numbered(t, part))
            && side.is_none_or(|s| tokens.iter().any(|t| numbered(t, s)))
    };
    let weighted = |part: &str, side: Option<&str>| {
        skeleton
            .weighted
            .iter()
            .any(|n| token(&n.to_ascii_uppercase(), part, side))
    };
    let limbs = ["ARM", "LEG"]
        .into_iter()
        .flat_map(|part| ["L", "R"].map(move |side| (part, side)))
        .filter(|&(part, side)| weighted(part, Some(side)))
        .count();
    weighted("HEAD", None)
        && weighted("SPINE", None)
        && limbs >= 3
        && header.bounds_min[1] <= FEET_TOLERANCE_M
}

/// How far (metres) the lowest point of a whole character may be above y = 0; the bridge's
/// conformance checker uses the same distance for "feet off the ground".
pub const FEET_TOLERANCE_M: f32 = 0.3;

impl Warframe {
    /// Opens the model packages of a `Cache.Windows` folder.
    pub fn open(game: &Path) -> Result<Self> {
        let open = |name: &str| Package::open_in(game, name);
        Ok(Warframe {
            game: game.to_path_buf(),
            textures: true,
            max_texture: None,
            max_clips: DEFAULT_MAX_CLIPS,
            inner: Mutex::new(Inner {
                head: open("H.Misc")?.context("no H.Misc package")?,
                body: open("B.Misc")?,
                full: open("F.Misc")?,
                baker: None,
                bin: None,
                index: None,
                characters: HashSet::new(),
            }),
            clips: Mutex::new(BTreeMap::new()),
            cubes: Mutex::new(HashMap::new()),
        })
    }

    /// [`Warframe::open`], after `strictness` has looked at the build: with [`Strictness::Strict`] an
    /// install whose `.toc` or `Packages.bin` format this reader does not support is refused here, with one
    /// error that names the build (see [`crate::build`]), instead of failing later on the first asset.
    pub fn open_with(game: &Path, strictness: Strictness) -> Result<Self> {
        if strictness == Strictness::Strict {
            GameBuild::inspect(game)?.check(strictness)?;
        }
        Self::open(game)
    }

    /// Shrinks baked textures to at most this many pixels on a side (a box filter over 2x2
    /// blocks, halving until they fit). Default: no limit. A level's models each own copies of
    /// their images (the bridge's `Material` owns them), so big levels need a limit: the dojo's
    /// 39 models hold 1 GB of images at full size.
    pub fn with_max_texture(mut self, max: Option<u32>) -> Self {
        self.max_texture = max;
        self
    }

    /// The most clips one animated load may return (default [`DEFAULT_MAX_CLIPS`]).
    pub fn with_max_clips(mut self, max: usize) -> Self {
        self.max_clips = max;
        self
    }

    /// Locks the packages. A load that panicked while holding the lock leaves it poisoned; what
    /// it guards (opened packages and caches that are filled in whole) is still good, so later
    /// calls go on instead of every one of them panicking.
    fn lock_inner(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_clips(&self) -> MutexGuard<'_, BTreeMap<String, ClipInfo>> {
        self.clips.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The Warframe game folder.
    pub fn game_dir(&self) -> &Path {
        &self.game
    }

    /// A cube map of `H.LightMap` (a reflection probe, or a level's global cube map) decoded to
    /// linear float faces, cached by path. This is the float side of
    /// [`crate::bridge_scene::sky_picture`]: nothing is lost to 8 bits.
    pub fn probe(&self, path: &str) -> Result<Arc<Probe>> {
        let mut cubes = self.cubes.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = cubes.get(path) {
            return hit.clone().map_err(|e| anyhow::anyhow!(e));
        }
        let decoded = (|| -> Result<Probe> {
            let mut pk = TexturePackages::open_family(&self.game, "LightMap")?;
            let cube = pk.load_cube(path)?;
            // `pk` goes out of scope here, with the tables of the three packages
            Probe::from_texture(&cube)
        })()
        .map(Arc::new)
        .map_err(|e| format!("{e:#}"));
        cubes.insert(path.to_string(), decoded.clone());
        decoded.map_err(|e| anyhow::anyhow!(e))
    }

    /// The extra data (events, root motion, play rate, Packages.bin entity) of a clip loaded by
    /// [`Provider::load_animated`], by the clip's `Animation::name`. The table collects every
    /// clip loaded through this provider; [`Warframe::load_animated_clips`] returns the same data
    /// for one call without touching it.
    pub fn clip_info(&self, name: &str) -> Option<ClipInfo> {
        self.lock_clips().get(name).cloned()
    }

    /// With `false`, materials keep their names but get no textures, which
    /// makes loading much faster (for checks).
    pub fn with_textures(mut self, textures: bool) -> Self {
        self.textures = textures;
        self
    }

    /// Paths and types of every static and skinned model, reading each header once.
    pub fn models(&self) -> Result<Vec<(String, u16)>> {
        let mut inner = self.lock_inner();
        if inner.index.is_none() {
            let mut entries: Vec<_> = inner.head.toc.entries.clone();
            entries.sort_by_key(|e| e.offset);
            let mut index = Vec::new();
            let mut characters = HashSet::new();
            for e in &entries {
                // Duplicate paths: only the live (later) entry counts
                if inner.head.toc.get(&e.path).map(|live| live.offset) != Some(e.offset) {
                    continue;
                }
                let Ok(raw) = inner.head.read(e) else {
                    continue;
                };
                let Ok(common) = CommonHeader::parse(&raw) else {
                    continue;
                };
                if common.kind == KIND_STATIC || common.kind == KIND_SKINNED {
                    index.push((e.path.clone(), common.kind));
                    if common.kind == KIND_SKINNED
                        && e.path.starts_with(CHARACTERS_FOLDER)
                        && ModelHeader::parse(&raw).is_ok_and(|h| is_whole_character(&h))
                    {
                        characters.insert(e.path.clone());
                    }
                }
            }
            index.sort();
            inner.index = Some(index);
            inner.characters = characters;
        }
        Ok(inner.index.clone().unwrap())
    }

    fn load_model(&self, id: &str) -> Result<Model> {
        let name = id.rsplit('/').next().unwrap_or(id).trim_end_matches(".fbx");
        self.load_model_as(id, name, &[], None)
    }

    /// Loads a model under `name`, with `overrides` replacing its materials slot by slot (an
    /// empty entry keeps the model's own; entries are absolute material paths). This is how a
    /// level instance with an `OverrideMaterial` list gets its own variant of a shared model.
    ///
    /// `cache` remembers baked materials by their resolved path, so a level that places many
    /// models sharing materials bakes each material once (the images are cloned into every
    /// model, as the bridge's `Material` owns its images).
    pub(crate) fn load_model_as(
        &self,
        id: &str,
        name: &str,
        overrides: &[String],
        mut cache: Option<&mut HashMap<String, Material>>,
    ) -> Result<Model> {
        // The packages are locked to read the bytes only. Parsing is fallible, and a malformed
        // model must not hold up (or, by panicking, poison) every other load
        let raw = {
            let mut inner = self.lock_inner();
            let Inner {
                head, body, full, ..
            } = &mut *inner;
            model::Model::read_raw(head, body.as_mut(), full.as_mut(), id)?
        };
        let model = model::Model::parse_raw(raw, id)?;
        let scene = scene::prepare(&model, 0, true)?;
        let mut inner = self.lock_inner();
        let Inner { baker, .. } = &mut *inner;
        let names = model.header.materials();
        let mut materials = Vec::with_capacity(model.header.meshes.len());
        for i in 0..model.header.meshes.len() {
            let own = names.get(i).cloned();
            let wanted = match overrides.get(i) {
                Some(o) if !o.is_empty() => Some(o.clone()),
                _ => own,
            };
            let label = wanted.clone().unwrap_or_else(|| format!("material{i}"));
            let short = label.rsplit('/').next().unwrap_or(&label).to_string();
            let key = wanted
                .as_ref()
                .map(|w| crate::material::resolve_path(crate::material::folder(id), w));
            if let Some(hit) = key
                .as_ref()
                .and_then(|k| cache.as_deref().and_then(|c| c.get(k)))
            {
                materials.push(hit.clone());
                continue;
            }
            let baked = if self.textures && wanted.is_some() {
                if baker.is_none() {
                    *baker = Some(MaterialBaker::open(&self.game)?);
                }
                let b = baker.as_mut().unwrap();
                // A material that cannot be resolved still gets a plain one
                b.plan(id, &label).and_then(|plan| b.bake(&plan)).ok()
            } else {
                None
            };
            let material = to_material(short, baked, self.max_texture);
            if let (Some(k), Some(c)) = (key, cache.as_deref_mut()) {
                c.insert(k, material.clone());
            }
            materials.push(material);
        }
        Ok(convert(&scene, name.to_string(), materials))
    }
}

impl Warframe {
    /// What [`Provider::list`] would say about one id, without building the whole index: `None` when
    /// `path` is not a listed model or level (animated and collision suffixes are not part of a listed
    /// path, so an id that carries one is `None` here; split it first with [`split_animated_id`]).
    /// Reads the one header it needs.
    pub fn asset_info(&self, path: &str) -> Result<Option<AssetInfo>> {
        let stem = |path: &str| {
            path.rsplit('/')
                .next()
                .unwrap_or(path)
                .trim_end_matches(".fbx")
                .trim_end_matches(".level")
                .to_string()
        };
        if is_level(path) {
            let listed = Package::open_in(&self.game, "H.AnimRetarget")?
                .is_some_and(|p| p.toc.get(path).is_some());
            return Ok(listed.then(|| AssetInfo {
                name: stem(path),
                kind: AssetKind::Level,
                id: path.to_string(),
            }));
        }
        let mut inner = self.lock_inner();
        // The live entry, as `models` takes it
        let Some(entry) = inner.head.toc.get(path).cloned() else {
            return Ok(None);
        };
        let raw = inner.head.read(&entry)?;
        let Ok(common) = CommonHeader::parse(&raw) else {
            return Ok(None);
        };
        if common.kind != KIND_STATIC && common.kind != KIND_SKINNED {
            return Ok(None);
        }
        let whole = common.kind == KIND_SKINNED
            && path.starts_with(CHARACTERS_FOLDER)
            && ModelHeader::parse(&raw).is_ok_and(|h| is_whole_character(&h));
        Ok(Some(AssetInfo {
            name: stem(path),
            kind: kind_of(path, whole),
            id: path.to_string(),
        }))
    }

    /// The paths of every `.level` (type 212 in `H.AnimRetarget`), sorted.
    pub fn levels(&self) -> Result<Vec<String>> {
        let pkg = Package::open_in(&self.game, "H.AnimRetarget")?;
        let mut levels: Vec<String> = pkg
            .map(|p| {
                p.toc
                    .entries
                    .iter()
                    .filter(|e| is_level(&e.path))
                    .map(|e| e.path.clone())
                    .collect()
            })
            .unwrap_or_default();
        levels.sort();
        levels.dedup();
        Ok(levels)
    }

    /// Loads a model with the clips named by an animated id (see the module docs), and the data
    /// the bridge's types have no field for. [`Provider::load_animated`] is this without `info`
    /// and `skipped`.
    pub fn load_animated_clips(&self, id: &str) -> Result<AnimatedClips> {
        let (path, filter) = split_animated_id(id);
        let model = self.load_model(path)?;
        let mut out = AnimatedClips {
            model: AnimatedModel::new(model),
            info: BTreeMap::new(),
            skipped: Vec::new(),
            other_skeletons: 0,
        };
        if let Some(filter) = filter {
            ensure!(
                !out.model.model.skins.is_empty(),
                "{path} is not a skinned model, so no clip fits it"
            );
            self.add_clips(&mut out, filter)?;
        }
        out.model.validate()?;
        Ok(out)
    }

    /// Adds every compatible clip whose path matches one of the `|`-separated filters.
    fn add_clips(&self, out: &mut AnimatedClips, filter: &str) -> Result<()> {
        // The model's node 0 is the model; the bones follow
        let node_of: HashMap<String, usize> = out
            .model
            .model
            .nodes
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, n)| (n.name.clone(), i))
            .collect();
        let node_count = out.model.model.nodes.len();
        let filters: Vec<&str> = filter.split('|').collect();

        let mut inner = self.lock_inner();
        let Inner {
            head,
            body,
            baker,
            bin,
            ..
        } = &mut *inner;
        let body = body.as_mut().context("no B.Misc package")?;
        if baker.is_none() && bin.is_none() {
            *bin = Some(PackagesBin::load(&self.game)?);
        }
        let bin: &PackagesBin = match baker.as_ref() {
            Some(b) => &b.bin,
            None => bin.as_ref().unwrap(),
        };
        let mut types = TypeResolver::new(bin)?;

        // Animations live under /Lotus/Animations/; a few have no .fbx extension
        let mut entries: Vec<Entry> = head
            .toc
            .entries
            .iter()
            .filter(|e| e.path.contains("Animations/") || e.path.ends_with("_anim.fbx"))
            .filter(|e| filters.iter().any(|f| matches(f, &e.path)))
            // Duplicate paths: only the live (later) entry counts
            .filter(|e| head.toc.get(&e.path).map(|live| live.offset) == Some(e.offset))
            .cloned()
            .collect();
        entries.sort_by(|a, b| a.path.cmp(&b.path));

        for e in &entries {
            let raw = head.read(e)?;
            let Ok(common) = CommonHeader::parse(&raw) else {
                continue;
            };
            if common.kind != KIND_ANIMATION {
                continue;
            }
            // A header that cannot be read (a few dozen files) may or may not fit the model
            let header = match AnimHeader::parse(&raw) {
                Ok(h) => h,
                Err(err) => {
                    out.skipped.push(SkippedClip {
                        path: e.path.clone(),
                        reason: format!("header not read: {err:#}"),
                    });
                    continue;
                }
            };
            let usable: Vec<usize> = header
                .skeletons
                .iter()
                .enumerate()
                .filter(|(_, s)| s.bones.iter().all(|b| node_of.contains_key(&b.name)))
                .map(|(i, _)| i)
                .collect();
            if usable.is_empty() {
                out.other_skeletons += 1;
                continue;
            }
            let wanted: usize = header
                .skeletons
                .iter()
                .enumerate()
                .filter(|(i, _)| usable.contains(i))
                .map(|(_, s)| s.actions.len())
                .sum();
            if out.model.animations.len() + out.skipped.len() + wanted > self.max_clips {
                bail!(
                    "the filter {filter:?} matches more than {} clips for this model; narrow it \
                     (or raise the limit with with_max_clips)",
                    self.max_clips
                );
            }
            let decoded = match body.read_path(&e.path) {
                Ok(Some(bytes)) => animation::decode(&e.path, &raw, &bytes),
                Ok(None) => Err(anyhow::anyhow!("no B.Misc part")),
                Err(err) => Err(err),
            };
            let clips = match decoded {
                Ok(c) => c,
                Err(err) => {
                    out.skipped.push(SkippedClip {
                        path: e.path.clone(),
                        reason: format!("{err:#}"),
                    });
                    continue;
                }
            };
            let target = ClipTarget {
                node_of: &node_of,
                node_count,
            };
            let outcomes = file_clips(
                &mut types,
                &target,
                &e.path,
                &common.attributes,
                &clips,
                &usable,
            );
            for outcome in outcomes {
                match outcome {
                    Ok((name, a, info)) => {
                        out.info.insert(name, info);
                        out.model.animations.push(a);
                    }
                    Err(skipped) => out.skipped.push(skipped),
                }
            }
        }
        Ok(())
    }
}

/// The model the clips of a file are converted for: its node per bone name and its node count.
struct ClipTarget<'a> {
    node_of: &'a HashMap<String, usize>,
    node_count: usize,
}

/// A clip converted for the model, with its name and data, or the reason it is not.
type ClipOutcome = std::result::Result<(String, BridgeAnimation, ClipInfo), SkippedClip>;

/// Converts the decoded clips of the file at `path` whose skeleton is in `usable`, with the
/// entity's keys and then the file's header text (`attributes`) over them. When that text cannot
/// be read, the file is skipped with the reason, as a file whose header or body cannot be read is.
fn file_clips(
    types: &mut TypeResolver,
    target: &ClipTarget,
    path: &str,
    attributes: &str,
    clips: &[animation::Animation],
    usable: &[usize],
) -> Vec<ClipOutcome> {
    let single = clips.len() == 1;
    // The entity's keys, then the clip's own header text over them
    let spec = clip_spec(types, path).and_then(|mut spec| {
        spec.apply_header(attributes)?;
        Ok(spec)
    });
    let spec = match spec {
        Ok(s) => s,
        Err(err) => {
            return vec![Err(SkippedClip {
                path: path.to_string(),
                reason: format!("attribute text not read: {err:#}"),
            })]
        }
    };
    let mut out = Vec::new();
    for c in clips.iter().filter(|c| usable.contains(&c.skeleton_index)) {
        let name = if single {
            path.to_string()
        } else {
            format!("{}#{}:{}", path, c.skeleton, c.name)
        };
        let nodes: Vec<usize> = c.bones.iter().map(|b| target.node_of[&b.name]).collect();
        let converted =
            bridge_anim::convert(c, &nodes, &name, Some(spec.clone())).and_then(|(a, info)| {
                a.validate(target.node_count)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                Ok((a, info))
            });
        out.push(match converted {
            Ok((a, info)) => Ok((name, a, info)),
            Err(err) => Err(SkippedClip {
                path: name,
                reason: format!("{err:#}"),
            }),
        });
    }
    out
}

fn to_image(img: pbr::Image, max: Option<u32>) -> Image {
    let img = match max {
        Some(max) => pbr::shrink(img, max),
        None => img,
    };
    Image {
        width: img.width,
        height: img.height,
        rgba: img.rgba,
    }
}

fn to_material(name: String, baked: Option<Baked>, max: Option<u32>) -> Material {
    match baked {
        None => Material {
            name,
            metallic: 0.0,
            roughness: 0.6,
            ..Material::default()
        },
        Some(b) => Material {
            name,
            base_color_factor: b.base_color_factor,
            base_color: b.base_color.map(|i| to_image(i, max)),
            metallic_roughness: b.metallic_roughness.map(|i| to_image(i, max)),
            metallic: b.metallic_factor,
            roughness: b.roughness_factor,
            normal: b.normal.map(|i| to_image(i, max)),
            emissive_factor: if b.emissive.is_some() {
                b.emissive_factor
            } else {
                [0.0; 3]
            },
            emissive: b.emissive.map(|i| to_image(i, max)),
            ..Material::default()
        },
    }
}

/// The entries of `v` at `used` (empty stays empty).
fn pick<T: Copy>(v: &[T], used: &[usize]) -> Vec<T> {
    if v.is_empty() {
        Vec::new()
    } else {
        used.iter().map(|&i| v[i]).collect()
    }
}

/// Builds the bridge model: node 0 is the model, bones follow as nodes 1..
pub fn convert(scene: &Scene, name: String, mut materials: Vec<Material>) -> Model {
    let mut nodes = vec![Node::new(name.clone(), None)];
    let mut skins = Vec::new();
    if let Some(sk) = &scene.skin {
        for b in &sk.bones {
            nodes.push(Node {
                name: b.name.clone(),
                parent: Some(b.parent.map_or(0, |p| p + 1)),
                translation: b.translation,
                rotation: b.rotation,
                scale: b.scale,
            });
        }
        skins.push(Skin {
            joints: sk.joints.iter().map(|j| j + 1).collect(),
            // Row-major in the scene, column-major in the bridge
            inverse_bind: sk
                .inverse_binds
                .iter()
                .map(|m| std::array::from_fn(|k| m[k % 4][k / 4]))
                .collect(),
        });
    }

    let skinned = !skins.is_empty();
    let mut meshes = Vec::with_capacity(scene.primitives.len());
    for p in &scene.primitives {
        // Keep only the vertices this mesh uses
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut used = Vec::new();
        let indices: Vec<u32> = p
            .indices
            .iter()
            .map(|&i| {
                *remap.entry(i).or_insert_with(|| {
                    used.push(i as usize);
                    (used.len() - 1) as u32
                })
            })
            .collect();
        if p.mesh >= materials.len() {
            materials.resize_with(p.mesh + 1, || Material {
                name: "material".into(),
                metallic: 0.0,
                roughness: 0.6,
                ..Material::default()
            });
        }
        meshes.push(Mesh {
            name: format!("{name}_{}", p.mesh),
            node: 0,
            material: p.mesh,
            positions: pick(&scene.positions, &used),
            normals: pick(&scene.normals, &used),
            tangents: pick(&scene.tangents, &used),
            uvs: pick(&scene.uv0, &used),
            joints: if skinned {
                pick(&scene.joints, &used)
            } else {
                Vec::new()
            },
            weights: if skinned {
                pick(&scene.weights, &used)
            } else {
                Vec::new()
            },
            skin: skinned.then_some(0),
            indices,
        });
    }
    Model {
        name,
        nodes,
        meshes,
        materials,
        skins,
    }
}

impl Provider for Warframe {
    fn game(&self) -> &str {
        "Warframe"
    }

    fn list(&self, filter: &str) -> Result<Vec<AssetInfo>, BoxError> {
        let stem = |path: &str| {
            path.rsplit('/')
                .next()
                .unwrap_or(path)
                .trim_end_matches(".fbx")
                .trim_end_matches(".level")
                .to_string()
        };
        let models = self.models()?;
        let characters = self.lock_inner().characters.clone();
        let mut out: Vec<AssetInfo> = models
            .into_iter()
            .filter(|(path, _)| path.contains(filter))
            .map(|(path, _)| AssetInfo {
                name: stem(&path),
                kind: kind_of(&path, characters.contains(&path)),
                id: path,
            })
            .collect();
        out.extend(
            self.levels()?
                .into_iter()
                .filter(|path| path.contains(filter))
                .map(|path| AssetInfo {
                    name: stem(&path),
                    kind: AssetKind::Level,
                    id: path,
                }),
        );
        Ok(out)
    }

    /// The model of `id`; an animated id's clip filter is ignored here.
    fn load(&self, id: &str) -> Result<Model, BoxError> {
        let model = self.load_model(split_animated_id(id).0)?;
        model.validate()?;
        Ok(model)
    }

    /// A skinned model's id with `?animations=FILTER` returns the model and its compatible
    /// clips (see the module docs); any other model id returns the model alone. Each clip's
    /// events, root motion and play rate are in [`Warframe::clip_info`].
    fn load_animated(&self, id: &str) -> Result<AnimatedModel, BoxError> {
        let loaded = self.load_animated_clips(id)?;
        self.lock_clips().extend(loaded.info);
        Ok(loaded.model)
    }

    fn load_scene(&self, id: &str) -> Result<rewrite_bridge::Scene, BoxError> {
        Ok(crate::bridge_scene::load_scene(self, id)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Primitive, SceneBone, SceneSkin};

    /// A load that panics (a malformed model) used to poison the packages' lock, and every later
    /// call then panicked on `lock().unwrap()`.
    #[test]
    fn a_panic_during_a_load_does_not_break_later_calls() {
        let Some(dir) = std::env::var_os("WF_GAME_DIR") else {
            return;
        };
        let wf = Warframe::open(std::path::Path::new(&dir))
            .unwrap()
            .with_textures(false);
        let died = std::thread::scope(|s| {
            s.spawn(|| {
                let _packages = wf.inner.lock().unwrap();
                let _clips = wf.clips.lock().unwrap();
                panic!("a model the reader cannot take");
            })
            .join()
        });
        assert!(died.is_err());
        assert!(wf.inner.is_poisoned() && wf.clips.is_poisoned());
        let model = wf
            .load_model("/Lotus/Weapons/Tenno/Melee/Swords/PrimeGalatine/PrimeGalatine.fbx")
            .unwrap();
        assert!(!model.meshes.is_empty());
        assert!(wf.clip_info("nothing").is_none());
    }

    /// A one-bone clip of 1 s on the skeleton `Tenno`.
    fn one_bone_clip(path: &str) -> animation::Animation {
        let track = animation::BoneTrack {
            flags: 0,
            initial_rotation: [0.0, 0.0, 0.0, 1.0],
            initial_translation: [0.0, 1.0, 0.0],
            translation: None,
            rotation: None,
            scale: None,
        };
        animation::Animation {
            path: path.into(),
            skeleton: "Tenno".into(),
            skeleton_index: 0,
            name: "Take 001".into(),
            bones: vec![animation::AnimBone {
                name: "ROOT".into(),
                parent: None,
            }],
            duration: 1.0,
            times: vec![0.0, 1.0],
            tracks: vec![track],
            events: Vec::new(),
            attributes: String::new(),
            root_rotation: [0.0, 0.0, 0.0, 1.0],
            root_translation: [0.0; 3],
        }
    }

    /// A file whose header text cannot be read used to fail the whole load; its clips are now
    /// skipped with the reason, like every other clip that cannot be loaded.
    #[test]
    fn a_clip_whose_attribute_text_fails_is_skipped_with_the_reason() {
        let bin = PackagesBin::parse(&crate::packages::tests::build(&[])).unwrap();
        let mut types = TypeResolver::new(&bin).unwrap();
        let node_of = HashMap::from([("ROOT".to_string(), 1)]);
        let target = ClipTarget {
            node_of: &node_of,
            node_count: 2,
        };
        let (good, bad) = (
            "/Lotus/Animations/A_anim.fbx",
            "/Lotus/Animations/B_anim.fbx",
        );
        let mut outcomes = Vec::new();
        for (path, attributes) in [(good, "Attribs={\nRate=2\n}\n"), (bad, "Attribs={\n")] {
            let clips = [one_bone_clip(path)];
            outcomes.extend(file_clips(
                &mut types,
                &target,
                path,
                attributes,
                &clips,
                &[0],
            ));
        }
        assert_eq!(outcomes.len(), 2);
        let Ok((name, _, _)) = &outcomes[0] else {
            panic!("{:?}", outcomes[0].as_ref().err());
        };
        assert_eq!(name, good);
        let Err(skipped) = &outcomes[1] else {
            panic!("the clip with a broken header text was loaded");
        };
        assert_eq!(skipped.path, bad);
        assert!(
            skipped.reason.contains("attribute text"),
            "{}",
            skipped.reason
        );
    }

    #[test]
    fn kinds_from_paths() {
        assert_eq!(
            kind_of("/Lotus/Weapons/Tenno/Melee/Swords/X.fbx", false),
            AssetKind::Weapon
        );
        let excalibur = "/Lotus/Characters/Tenno/Excalibur/Excalibur_skel.fbx";
        assert_eq!(kind_of(excalibur, true), AssetKind::Character);
        // A piece in the characters folder is not a character
        assert_eq!(kind_of(excalibur, false), AssetKind::Prop);
        // The rule applies to that folder only
        assert_eq!(
            kind_of("/Lotus/Objects/Lasria/Sign.fbx", true),
            AssetKind::Prop
        );
    }

    /// A header with a skeleton that weights `bones`, whose mesh starts `lowest` metres up.
    fn header(bones: &[&str], lowest: f32) -> ModelHeader {
        use crate::header::CommonHeader;
        ModelHeader {
            common: CommonHeader {
                hash: [0; 16],
                sources: Vec::new(),
                attributes: String::new(),
                kind: KIND_SKINNED,
                kind_high: 0,
                len: 0,
            },
            bounds_min: [-0.5, lowest, -0.5, 0.0],
            bounds_max: [0.5, lowest + 1.8, 0.5, 0.0],
            vertex_count: 0,
            index_count: 0,
            morph_count: 0,
            bone_count: bones.len() as u32,
            body_vertex_count: 0,
            body_index_count: 0,
            meshes: Vec::new(),
            physx_lens: Vec::new(),
            physx_shapes: Vec::new(),
            messages: Vec::new(),
            skeleton: Some(crate::model::SkeletonHeader {
                weighted: bones.iter().map(|b| b.to_string()).collect(),
                ..Default::default()
            }),
            material_paths: Vec::new(),
        }
    }

    const BODY: [&str; 8] = [
        "GAME_C1_SPINE1",
        "GAME_C1_HEAD1",
        "GAME_L1_ARM1",
        "GAME_R1_ARM1",
        "GAME_L1_LEG1",
        "GAME_R1_LEG1",
        "ATT_L1_SHOULDERARMOUR",
        "GAME_C1_ROOT",
    ];

    #[test]
    fn a_whole_character_has_a_body_rig_and_stands_on_the_ground() {
        assert!(is_whole_character(&header(&BODY, -0.01)));
        // Three limbs are enough (a creature that lost one to the data)
        assert!(is_whole_character(&header(&BODY[..5], 0.0)));
    }

    #[test]
    fn pieces_that_are_worn_are_not_whole_characters() {
        // A helmet weights a few bones of the body's rig
        let helmet = header(&["GAME_C1_SPINE5", "GAME_C1_NECK1", "GAME_C1_HEAD1"], 1.6);
        assert!(!is_whole_character(&helmet));
        // A jacket has the whole rig but hangs from the shoulders
        assert!(!is_whole_character(&header(&BODY, 1.0)));
        // Cloth has a rig of its own
        let apron: Vec<String> = (1..=30).map(|i| format!("GAME_C1_FLOIN{i}")).collect();
        let apron: Vec<&str> = apron.iter().map(String::as_str).collect();
        assert!(!is_whole_character(&header(&apron, 0.0)));
        // SHOULDERARMOUR is not an arm, and a leg alone is not a body
        let armour = [
            "GAME_C1_SPINE1",
            "GAME_C1_HEAD1",
            "ATT_L1_SHOULDERARMOUR",
            "ATT_R1_SHOULDERARMOUR",
        ];
        assert!(!is_whole_character(&header(&armour, 0.0)));
        // A static model has no skeleton at all
        let mut stat = header(&BODY, 0.0);
        stat.skeleton = None;
        assert!(!is_whole_character(&stat));
    }

    #[test]
    fn ids_carry_the_clip_filter_and_the_collision_flag() {
        let id = animated_id("/Lotus/X/Body_skel.fbx", "/Lotus/Animations/Sword/");
        assert_eq!(
            id,
            "/Lotus/X/Body_skel.fbx?animations=/Lotus/Animations/Sword/"
        );
        assert_eq!(
            split_animated_id(&id),
            ("/Lotus/X/Body_skel.fbx", Some("/Lotus/Animations/Sword/"))
        );
        // Without a suffix there is no filter; a glob's `?` stays in the filter
        assert_eq!(split_animated_id("/Lotus/X.fbx"), ("/Lotus/X.fbx", None));
        assert_eq!(
            split_animated_id("/Lotus/X.fbx?animations=/A/Jump?_anim.fbx|/B/"),
            ("/Lotus/X.fbx", Some("/A/Jump?_anim.fbx|/B/"))
        );
        assert_eq!(
            collision_id("/Lotus/Levels/A.level"),
            "/Lotus/Levels/A.level?collision"
        );
        assert!(is_level("/Lotus/Levels/A.level") && !is_level("/Lotus/A.fbx"));
    }

    #[test]
    fn the_provider_can_be_shared_between_threads() {
        fn shared<T: Send + Sync>() {}
        shared::<Warframe>();
    }

    #[test]
    fn filters_are_substrings_or_globs() {
        let p = "/Lotus/Animations/Tenno/Movement/MeleeWeapon/Sword/JogForward_anim.fbx";
        assert!(matches("/Sword/", p));
        assert!(matches("", p));
        assert!(!matches("/Katana/", p));
        assert!(matches("/Lotus/Animations/**/Jog*_anim.fbx", p));
        assert!(matches("**/Sword/Jog?orward_anim.fbx", p));
        assert!(!matches("/Lotus/*/Jog*", p));
    }

    #[test]
    fn textures_shrink_by_a_box_filter() {
        let mut img = pbr::Image::new(4, 2);
        for (i, px) in img.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px.copy_from_slice(&[(i * 10) as u8, 100, 0, 255]);
        }
        let s = pbr::shrink(img.clone(), 2);
        assert_eq!((s.width, s.height), (2, 1));
        // Pixels 0, 1, 4, 5 average to (0 + 10 + 40 + 50) / 4 = 25
        assert_eq!(s.rgba[..4], [25, 100, 0, 255]);
        assert_eq!(pbr::shrink(img.clone(), 4).width, 4);
        // No limit: the image as it is
        assert_eq!(to_image(img, None).width, 4);
    }

    fn scene() -> Scene {
        let n = 4;
        Scene {
            positions: (0..n).map(|i| [i as f32, 0.0, 0.0]).collect(),
            normals: vec![[0.0, 0.0, 1.0]; n],
            tangents: vec![[1.0, 0.0, 0.0, 1.0]; n],
            uv0: vec![[0.0; 2]; n],
            uv1: vec![[0.0; 2]; n],
            colors: Vec::new(),
            joints: vec![[1, 0, 0, 0]; n],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; n],
            primitives: vec![
                Primitive {
                    mesh: 0,
                    indices: vec![0, 1, 2],
                },
                Primitive {
                    mesh: 1,
                    indices: vec![3, 2, 1],
                },
            ],
            skin: Some(SceneSkin {
                bones: vec![
                    SceneBone {
                        name: "root".into(),
                        parent: None,
                        translation: [0.0; 3],
                        rotation: [0.0, 0.0, 0.0, 1.0],
                        scale: [1.0; 3],
                    },
                    SceneBone {
                        name: "arm".into(),
                        parent: Some(0),
                        translation: [0.0, 1.0, 0.0],
                        rotation: [0.0, 0.0, 0.0, 1.0],
                        scale: [1.0; 3],
                    },
                ],
                joints: vec![0, 1],
                inverse_binds: vec![
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, -1.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                ],
            }),
            bounds: ([0.0; 3], [3.0, 0.0, 0.0]),
        }
    }

    #[test]
    fn converts_to_a_valid_bridge_model() {
        let m = convert(&scene(), "test".into(), vec![Material::default()]);
        assert_eq!(m.validate(), Ok(()));
        // Model node, then the bones under it
        assert_eq!(m.nodes.len(), 3);
        assert_eq!((m.nodes[1].parent, m.nodes[2].parent), (Some(0), Some(1)));
        assert_eq!(m.skins[0].joints, [1, 2]);
        // Column-major: the translation sits in elements 12..15
        assert_eq!(m.skins[0].inverse_bind[1][13], -1.0);
        // Each mesh keeps only its own vertices, renumbered
        assert_eq!(
            m.meshes[1].positions,
            [[3.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        );
        assert_eq!(m.meshes[1].indices, [0, 1, 2]);
        // A missing material is filled in
        assert_eq!(m.materials.len(), 2);
    }
}
