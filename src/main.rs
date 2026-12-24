mod anim_cmd;
mod animtree_cmd;
#[cfg(feature = "bridge")]
mod bridge_cmd;
mod export_cmd;
mod player_cmd;
#[cfg(feature = "bridge")]
mod resolve_cmd;
mod version_cmd;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

mod level_cmd;
mod lighting_cmd;

use wf_unpack::cache::Package;
use wf_unpack::gltf;
use wf_unpack::groupkey::GroupKey;
use wf_unpack::header::CommonHeader;
use wf_unpack::material::{self, MaskLayout, Material, Plan, Source};
use wf_unpack::model::{Model, ModelHeader, KIND_SKINNED, KIND_STATIC};
use wf_unpack::packages::PackagesBin;
use wf_unpack::pbr;
use wf_unpack::texture::TexturePackages;
use wf_unpack::texture::{Texture, TextureHeader};
use wf_unpack::toc::glob_match;

#[derive(Parser)]
#[command(version, about = "Read Warframe .toc/.cache packages")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List the files of a package
    List {
        toc: PathBuf,
        /// Only list paths containing this text, or matching it when it has * or ?
        #[arg(long)]
        filter: Option<String>,
        /// Stop after this many files
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Extract files whose path matches (`*` within a folder, `**` across folders)
    Extract {
        toc: PathBuf,
        pattern: String,
        /// Output directory
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Decompress every entry of every package in a Cache.Windows folder and summarise failures
    Check {
        dir: PathBuf,
        /// Only check packages whose name contains this text
        #[arg(long)]
        only: Option<String>,
    },
    /// Convert one texture to DDS (all mips) or PNG (top mip), chosen by the output extension
    Texture {
        /// Path inside the packages, e.g. /Lotus/Interface/Icons/Store/Foo.png
        path: String,
        #[arg(short, long)]
        out: PathBuf,
        /// The Cache.Windows folder
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
        /// Package family holding the texture: Texture, or LightMap for level lightmaps
        #[arg(long, default_value = "Texture")]
        package: String,
    },
    /// Count the asset types in an H. package (by the common header), with an example path for each
    Kinds { toc: PathBuf },
    /// Read a static (type 102) or skinned (type 281) model; print its layout, and export it to glTF
    /// with -o, its materials resolved and baked
    Model {
        /// Path inside the packages, e.g. /Lotus/Weapons/Tenno/Melee/Swords/PrimeGalatine/PrimeGalatine.fbx
        path: String,
        /// Output directory for <name>.gltf + <name>.bin
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Level of detail, 0 (finest) to 4
        #[arg(long, default_value_t = 0)]
        lod: usize,
        /// Attach a game texture to every mesh, as base=PATH, normal=PATH or emissive=PATH, in place of
        /// the materials it resolves
        #[arg(long = "texture")]
        textures: Vec<String>,
        /// Also write the animations whose path matches and that fit the model's skeleton, as glTF
        /// animations. A filter is a substring (`/Tenno/Movement/MeleeWeapon/Sword/`), or a glob
        /// with * / ** / ?; `|` separates several. Same form as `bridge-anim --animations`.
        #[arg(long)]
        animations: Option<String>,
        /// A Warframe (e.g. /Lotus/Powersuits/Excalibur/Excalibur): bake with its default
        /// colours, i.e. its energy colours on the emissive parts
        #[arg(long)]
        suit: Option<String>,
        /// Replace the model's materials slot by slot (an entity's `OverrideMaterial`): absolute
        /// material paths separated by commas, an empty entry keeps the model's own
        #[arg(long)]
        materials: Option<String>,
        /// An entity using this model (e.g. /Lotus/Types/Enemies/Sentients/Eidolon/SentientTeralystAvatar):
        /// also write the meshes it attaches to bones (`AutoSimChildren`), such as armour plates
        #[arg(long)]
        entity: Option<String>,
        /// Write the raw vertex colours (RGBA) as COLOR_0, e.g. for effect meshes whose materials
        /// use them as masks
        #[arg(long)]
        vertex_colors: bool,
        /// Shrink baked textures to at most this many texels wide (bulk exports)
        #[arg(long)]
        max_texture: Option<u32>,
        /// Write opaque baked textures other than normal maps as JPEG of this quality (1-100)
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=100))]
        jpeg: Option<u8>,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Print a Warframe's default colours: the tint colours of its materials and its energy colours
    Palette {
        /// A suit, e.g. /Lotus/Powersuits/Excalibur/Excalibur
        suit: String,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Parse every static (type 102) and skinned (type 281) model in H.Misc with its B./F. parts and
    /// summarise failures
    CheckModels {
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Print the Packages.bin text of an entity and of each entity it derives from
    Props {
        path: String,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Write every Packages.bin entity as JSON lines {path, parent, text} to a file
    DumpPackages {
        out: PathBuf,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// List Packages.bin entities whose text contains a string
    FindText {
        needle: String,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Decode the text of every Packages.bin entity and summarise failures
    CheckPackages {
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Resolve the materials of every static model and report which texture slots they get
    CheckMaterials {
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
        /// Also count every TX:/flag key seen (for studying the format)
        #[arg(long)]
        survey: bool,
        /// Print each material (once) whose outcome contains this text, e.g. "environment layers"
        #[arg(long)]
        list: Option<String>,
    },
    /// Load every static and skinned model through the rewrite-bridge provider and validate it
    #[cfg(feature = "bridge")]
    CheckBridge {
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
        /// Also bake every material's textures (much slower)
        #[arg(long)]
        textures: bool,
        /// Only models whose path contains this text
        #[arg(long, default_value = "")]
        filter: String,
        /// Stop after this many models
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Load a skinned model and its compatible clips through the rewrite-bridge provider
    /// (`load_animated`) and print what came back
    #[cfg(feature = "bridge")]
    BridgeAnim {
        /// A skinned model path, e.g. /Lotus/Characters/Tenno/Excalibur/Excalibur_skel.fbx
        model: String,
        /// Clips whose path matches: a substring (`/Tenno/Movement/MeleeWeapon/Sword/`), or a glob
        /// with * / ** / ?; `|` separates several. Same form as `model --animations`.
        #[arg(long)]
        animations: String,
        /// Fail when more clips than this match
        #[arg(long, default_value_t = wf_unpack::bridge::DEFAULT_MAX_CLIPS)]
        max_clips: usize,
        /// Bake the model's textures (slower)
        #[arg(long)]
        textures: bool,
        /// List every clip, not only the first 40
        #[arg(short, long)]
        verbose: bool,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Build a level's scenes through the rewrite-bridge provider (`load_scene`) and print the report
    #[cfg(feature = "bridge")]
    BridgeScene {
        /// A .level path, e.g. /Lotus/Levels/ClanDojo/ClanObstacleCourseA.level
        level: String,
        /// Skip texture baking: flat material colours only
        #[arg(long)]
        no_textures: bool,
        /// Shrink baked textures to at most this many pixels on a side
        #[arg(long)]
        max_texture: Option<u32>,
        /// Also place objects that start hidden, and lights that start off
        #[arg(long)]
        include_hidden: bool,
        /// Put the level's lighting capture (global cube map, else its own sky light colour) in
        /// the scene's environment; it is not the sky the game draws
        #[arg(long)]
        lighting_environment: bool,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Check what the provider returns against the rewrite-bridge conventions (scale, facing,
    /// winding, skins, materials ...); try `check-conformance --help`
    #[cfg(feature = "bridge")]
    #[command(disable_help_flag = true)]
    CheckConformance {
        /// The Warframe game folder (put it before the checker's options)
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
        /// Shrink baked textures to at most this many pixels on a side (default 256: a level
        /// baked at full size needs several GB). Can also come after the checker's options.
        #[arg(long)]
        max_texture: Option<u32>,
        /// Skip texture baking: flat material colours only (fast, small)
        #[arg(long)]
        no_textures: bool,
        /// Options of the checker, passed through (`--id`, `--filter`, `--kind`, `--limit`,
        /// `--strict`, `-v`, `--help`). Ids are model paths, or `path?animations=FILTER` to
        /// check a skinned model with its clips.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Build and validate the scenes of every level through the provider (no textures)
    #[cfg(feature = "bridge")]
    CheckBridgeScenes {
        /// Only levels whose path contains this text
        #[arg(long, default_value = "")]
        filter: String,
        /// Stop after this many levels
        #[arg(long)]
        limit: Option<usize>,
        /// Build each scene with its lighting environment (the global cube map decoded to a picture)
        #[arg(long)]
        lighting_environment: bool,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// List the animation clips of a skeleton ("Tenno" is the Warframe rig), of a skinned
    /// model (those that fit its bones), or describe one clip by its path
    Anim {
        /// A skeleton name, a model path or a clip path
        target: String,
        /// Only clips whose path matches: a substring (`/Tenno/Movement/MeleeWeapon/Sword/`), or a
        /// glob with * / ** / ?; `|` separates several
        #[arg(long)]
        filter: Option<String>,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Excalibur's (or another suit's) animation controller: state machine, transitions, blend times,
    /// the variables, and the clips of each state
    Animtree {
        /// A suit path, e.g. /Lotus/Powersuits/Excalibur/ExcaliburBaseSuit
        suit: String,
        /// Only the clips of this folder (Unarmed, Rifle, Sword, Bow...)
        #[arg(long)]
        stance: Option<String>,
        /// Levels of nodes to print under each state (3 without --stance)
        #[arg(long)]
        depth: Option<usize>,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Parse every state machine (.animfsm) and animation tree (.animtree) and summarise failures
    CheckAnimtrees {
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Decode every animation (type 132) in H.Misc/B.Misc and summarise failures
    CheckAnims {
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// List what a level places (models, lights, volumes, spawns); with -o, export it to glTF
    Level {
        /// Path inside the packages, e.g. /Lotus/Levels/ClanDojo/ClanObstacleCourseA.level
        path: String,
        /// Print every light, spawn and volume and the full model list
        #[arg(short, long)]
        verbose: bool,
        /// Output directory for <name>.gltf, <name>.bin and the baked PNGs
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Level of detail of every model, 0 (finest) to 4
        #[arg(long, default_value_t = 0)]
        lod: usize,
        /// Also place objects that start hidden
        #[arg(long)]
        include_hidden: bool,
        /// Skip texture baking: flat material colours only
        #[arg(long)]
        no_textures: bool,
        /// Also write <name>_collision.gltf with the models' PhysX shapes
        #[arg(long)]
        collision: bool,
        /// Shrink baked textures to at most this many pixels on a side
        #[arg(long)]
        max_texture: Option<u32>,
        /// Do not write the lightmap pages
        #[arg(long)]
        no_lightmaps: bool,
        /// Do not decode the reflection probes
        #[arg(long)]
        no_probes: bool,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Decode a reflection probe (type 183, `<N>_cross.hdr`) to an equirectangular .hdr and six face .hdr files
    Probe {
        /// Path inside the packages, e.g. /Lotus/Levels/ClanDojo/ClanObstacleCourseA/0_cross.hdr
        path: String,
        /// Output directory
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Print a level's post-processing, exposure and zone lighting settings
    Postprocess {
        /// Path inside the packages, e.g. /Lotus/Levels/ClanDojo/ClanObstacleCourseA.level
        path: String,
        /// Print JSON instead of text
        #[arg(long)]
        json: bool,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Print a level's sky, suns, ambient light, fog and global illumination settings, and what is left out
    Atmosphere {
        /// Path inside the packages, e.g. /Lotus/Levels/TheNewWar2021/PlainsLandscapePostWar.level
        path: String,
        /// Print JSON instead of text
        #[arg(long)]
        json: bool,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Check the sky, sun, ambient, fog and GI data of every level: which named files are in the install, how the suns agree
    CheckAtmosphere {
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// List the lightmaps a level uses and decode a few texels of each page
    Lightmaps {
        /// Path inside the packages, e.g. /Lotus/Levels/ClanDojo/ClanObstacleCourseA.level
        path: String,
        /// Write each page's decoded ambient light (luma * chroma, tone-mapped) as lm<N>_ambient.png here
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Check the lighting data of every level: lightmap page headers against their B./F. sizes,
    /// every reflection probe decoded, post-process fields read
    CheckLighting {
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Parse every level and summarise failures, with the peak memory used
    CheckLevels {
        /// Also build every level's description and read the geometry and PhysX shapes of the models it places
        #[arg(long)]
        deep: bool,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Print the Tenno's movement values (gravity, speeds, jump, camera, ...) with their sources
    Player {
        /// Also print the readings of units the data does not state, and what the data lacks
        #[arg(long)]
        notes: bool,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Parse every texture header and check its mip chain against the B./F. sizes (reads only H.Texture)
    Textures {
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Unpack whole package families: sounds to wav/ogg/opus, textures to DDS, models to glTF,
    /// everything else as raw decompressed parts. Resumable
    ExportAll {
        /// Package family names, e.g. Misc Texture LightMap
        families: Vec<String>,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// Only entries whose path matches this glob (`*`, `**`)
        #[arg(long)]
        filter: Option<String>,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Print the game build of an install (executable file version, Steam build id, format numbers) and
    /// whether this reader supports it. Exits 1 for an unsupported build
    Version {
        /// Also exit 1 for what strict mode refuses (a Packages.bin newer than any this reader ran on)
        #[arg(long)]
        strict: bool,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
    /// Print which model asset ids a uniqueName (/Lotus/...) reaches, or why it reaches none. Exits 3 when
    /// it reaches none
    #[cfg(feature = "bridge")]
    Resolve {
        /// An entity name, e.g. /Lotus/Powersuits/Excalibur/Excalibur
        unique_name: String,
        /// Refuse an unsupported build up front, with one error that names it
        #[arg(long)]
        strict: bool,
        #[arg(long, default_value = DEFAULT_GAME_DIR)]
        game: PathBuf,
    },
}

const DEFAULT_GAME_DIR: &str = "~/Games/Warframe/Cache.Windows";

/// Expands a leading `~/` (clap does not go through a shell for defaults).
fn expand_home(p: &Path) -> PathBuf {
    match (
        p.strip_prefix("~"),
        std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")),
    ) {
        (Ok(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => p.to_path_buf(),
    }
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::List { toc, filter, limit } => list(&toc, filter.as_deref(), limit),
        Command::Extract { toc, pattern, out } => extract(&toc, &pattern, &out),
        Command::Check { dir, only } => check(&dir, only.as_deref()),
        Command::Texture {
            path,
            out,
            game,
            package,
        } => texture_cmd(&expand_home(&game), &path, &out, &package),
        Command::Kinds { toc } => kinds_cmd(&toc),
        #[cfg(feature = "bridge")]
        Command::CheckBridge {
            game,
            textures,
            filter,
            limit,
        } => check_bridge_cmd(&expand_home(&game), textures, &filter, limit),
        #[cfg(feature = "bridge")]
        Command::BridgeAnim {
            model,
            animations,
            max_clips,
            textures,
            verbose,
            game,
        } => bridge_cmd::bridge_anim_cmd(
            &expand_home(&game),
            &model,
            &animations,
            max_clips,
            textures,
            verbose,
        ),
        #[cfg(feature = "bridge")]
        Command::BridgeScene {
            level,
            no_textures,
            max_texture,
            include_hidden,
            lighting_environment,
            game,
        } => bridge_cmd::bridge_scene_cmd(
            &expand_home(&game),
            &level,
            !no_textures,
            max_texture,
            include_hidden,
            lighting_environment,
        ),
        #[cfg(feature = "bridge")]
        Command::CheckConformance {
            game,
            max_texture,
            no_textures,
            args,
        } => {
            let opts = bridge_cmd::conformance_options(max_texture, no_textures, args)?;
            let provider = wf_unpack::bridge::Warframe::open(&expand_home(&game))?
                .with_textures(!opts.no_textures)
                .with_max_texture(Some(opts.max_texture));
            // exits with the checker's status: 0, 1 (an asset failed) or 2 (usage)
            std::process::exit(rewrite_bridge::conformance::cli::run(
                &provider,
                opts.checker_args,
            ))
        }
        #[cfg(feature = "bridge")]
        Command::CheckBridgeScenes {
            filter,
            limit,
            lighting_environment,
            game,
        } => bridge_cmd::check_bridge_scenes_cmd(
            &expand_home(&game),
            &filter,
            limit,
            lighting_environment,
        ),
        Command::CheckMaterials { game, survey, list } => {
            check_materials_cmd(&expand_home(&game), survey, list.as_deref())
        }
        Command::Version { strict, game } => {
            std::process::exit(version_cmd::version_cmd(&expand_home(&game), strict)?)
        }
        #[cfg(feature = "bridge")]
        Command::Resolve {
            unique_name,
            strict,
            game,
        } => std::process::exit(resolve_cmd::resolve_cmd(
            &expand_home(&game),
            &unique_name,
            strict,
        )?),
        Command::Props { path, game } => props_cmd(&expand_home(&game), &path),
        Command::DumpPackages { out, game } => dump_packages_cmd(&expand_home(&game), &out),
        Command::FindText { needle, game } => find_text_cmd(&expand_home(&game), &needle),
        Command::CheckPackages { game } => check_packages_cmd(&expand_home(&game)),
        Command::CheckModels { game } => check_models_cmd(&expand_home(&game)),
        Command::Model {
            path,
            out,
            lod,
            textures,
            animations,
            suit,
            materials,
            entity,
            vertex_colors,
            max_texture,
            jpeg,
            game,
        } => {
            pbr::JPEG_QUALITY.store(jpeg.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
            gltf::RAW_VERTEX_COLORS.store(vertex_colors, std::sync::atomic::Ordering::Relaxed);
            pbr::BAKE_CAP.store(max_texture.unwrap_or(u32::MAX), std::sync::atomic::Ordering::Relaxed);
            model_cmd(
            &expand_home(&game),
            &path,
            out.as_deref(),
            lod,
            &textures,
            animations.as_deref(),
            suit.as_deref(),
            materials.as_deref(),
            entity.as_deref(),
        )
        }
        Command::Palette { suit, game } => lighting_cmd::palette_cmd(&expand_home(&game), &suit),
        Command::Anim {
            target,
            filter,
            game,
        } => anim_cmd::anim_cmd(&expand_home(&game), &target, filter.as_deref()),
        Command::CheckAnims { game } => anim_cmd::check_anims_cmd(&expand_home(&game)),
        Command::Animtree {
            suit,
            stance,
            depth,
            game,
        } => animtree_cmd::animtree_cmd(&expand_home(&game), &suit, stance.as_deref(), depth),
        Command::CheckAnimtrees { game } => animtree_cmd::check_cmd(&expand_home(&game)),
        Command::Level {
            path,
            verbose,
            out,
            lod,
            include_hidden,
            no_textures,
            collision,
            max_texture,
            no_lightmaps,
            no_probes,
            game,
        } => level_cmd::level_cmd(
            &expand_home(&game),
            &path,
            verbose,
            out.as_deref(),
            collision,
            &wf_unpack::level_export::ExportOptions {
                lod,
                include_hidden,
                textures: !no_textures,
                max_texture,
                lightmaps: !no_lightmaps,
                probes: !no_probes,
            },
        ),
        Command::Probe { path, out, game } => {
            lighting_cmd::probe_cmd(&expand_home(&game), &path, out.as_deref())
        }
        Command::Postprocess { path, json, game } => {
            lighting_cmd::postprocess_cmd(&expand_home(&game), &path, json)
        }
        Command::Atmosphere { path, json, game } => {
            lighting_cmd::atmosphere_cmd(&expand_home(&game), &path, json)
        }
        Command::CheckAtmosphere { game } => {
            lighting_cmd::check_atmosphere_cmd(&expand_home(&game))
        }
        Command::Lightmaps { path, out, game } => {
            lighting_cmd::lightmaps_cmd(&expand_home(&game), &path, out.as_deref())
        }
        Command::CheckLighting { game } => lighting_cmd::check_lighting_cmd(&expand_home(&game)),
        Command::CheckLevels { deep, game } => level_cmd::check_levels(&expand_home(&game), deep),
        Command::Player { notes, game } => player_cmd::player_cmd(&expand_home(&game), notes),
        Command::Textures { game } => textures_cmd(&expand_home(&game)),
        Command::ExportAll {
            families,
            out,
            threads,
            filter,
            game,
        } => export_cmd::export_all(
            &expand_home(&game),
            &families,
            &out,
            threads,
            filter.as_deref(),
        ),
    }
}

fn matches(filter: &str, path: &str) -> bool {
    if filter.contains(['*', '?']) {
        glob_match(filter, path)
    } else {
        path.contains(filter)
    }
}

fn list(path: &Path, filter: Option<&str>, limit: Option<usize>) -> Result<()> {
    use std::io::Write;
    let pkg = Package::open(path)?;
    let mut out = std::io::stdout().lock();
    let result = (|| -> std::io::Result<()> {
        writeln!(
            out,
            "{}: {} files in {} directories",
            pkg.name,
            pkg.toc.entries.len(),
            pkg.toc.dir_count
        )?;
        writeln!(out, "{:>10} {:>10}  path", "bytes", "stored")?;
        let shown = pkg
            .toc
            .entries
            .iter()
            .filter(|e| filter.is_none_or(|f| matches(f, &e.path)))
            .take(limit.unwrap_or(usize::MAX));
        for e in shown {
            writeln!(out, "{:>10} {:>10}  {}", e.len, e.comp_len, e.path)?;
        }
        Ok(())
    })();
    match result {
        // `| head` closing the pipe is not an error
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        other => Ok(other?),
    }
}

/// Rejects `..` and other odd components so entry paths cannot escape the output dir.
fn safe_join(base: &Path, name: &str) -> Option<PathBuf> {
    let rel = Path::new(name.trim_start_matches('/'));
    rel.components()
        .all(|c| matches!(c, Component::Normal(_)))
        .then(|| base.join(rel))
}

fn extract(path: &Path, pattern: &str, out: &Path) -> Result<()> {
    let mut pkg = Package::open(path)?;
    let selected: Vec<_> = pkg
        .toc
        .entries
        .iter()
        .filter(|e| matches(pattern, &e.path))
        .cloned()
        .collect();
    let (mut written, mut failed) = (0, 0);
    for e in &selected {
        let Some(dest) = safe_join(out, &e.path) else {
            eprintln!("skipping unsafe path {:?}", e.path);
            failed += 1;
            continue;
        };
        // Ancestor symlinks are user configuration; refuse only a symlink at the final file.
        let result = (|| -> Result<()> {
            if let Ok(meta) = fs::symlink_metadata(&dest) {
                anyhow::ensure!(
                    !meta.file_type().is_symlink(),
                    "refusing final symlink {}",
                    dest.display()
                );
            }
            let data = pkg.read(e).context("reading entry")?;
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("creating {}", parent.display()))?;
            }
            fs::write(&dest, data).with_context(|| format!("writing {}", dest.display()))?;
            Ok(())
        })();
        match result {
            Ok(()) => written += 1,
            Err(err) => {
                eprintln!("{}: {err:#}", e.path);
                failed += 1;
            }
        }
    }
    eprintln!(
        "wrote {written} files to {} ({failed} failed)",
        out.display()
    );
    anyhow::ensure!(failed == 0, "failed to extract {failed} selected files");
    Ok(())
}

fn check(dir: &Path, only: Option<&str>) -> Result<()> {
    let mut tocs: Vec<_> = fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "toc"))
        .collect();
    tocs.sort();
    let started = Instant::now();
    let (mut total_ok, mut total_failed, mut total_bytes, mut largest) =
        (0usize, 0usize, 0u64, (0u32, String::new()));
    for toc in tocs {
        let name = toc.file_stem().unwrap().to_string_lossy().into_owned();
        if only.is_some_and(|o| !name.contains(o)) {
            continue;
        }
        let pkg_started = Instant::now();
        let mut pkg = match Package::open(&toc) {
            Ok(p) => p,
            Err(e) => {
                println!("{name}: cannot open: {e:#}");
                continue;
            }
        };
        pkg.set_nocache();
        // Read in .cache order so the disk sees one forward pass
        let mut entries = pkg.toc.entries.clone();
        entries.sort_by_key(|e| e.offset);
        let (mut ok, mut stored, mut bytes) = (0usize, 0usize, 0u64);
        let mut errors: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for e in &entries {
            match pkg.read(e) {
                Ok(data) => {
                    ok += 1;
                    stored += usize::from(!e.is_compressed());
                    bytes += data.len() as u64;
                    if e.len > largest.0 {
                        largest = (e.len, format!("{name}:{}", e.path));
                    }
                }
                Err(err) => {
                    // Group by message without numbers so similar failures land together
                    let key: String = format!("{err:#}").group_key();
                    errors.entry(key).or_default().push(e.path.clone());
                }
            }
        }
        let failed: usize = errors.values().map(Vec::len).sum();
        println!(
            "{name}: {ok}/{} ok ({stored} stored), {failed} failed, {:.1} MB out, {:.1}s",
            entries.len(),
            bytes as f64 / 1e6,
            pkg_started.elapsed().as_secs_f64()
        );
        level_cmd::print_counted(&errors);
        total_ok += ok;
        total_failed += failed;
        total_bytes += bytes;
    }
    println!(
        "total: {total_ok} ok, {total_failed} failed, {:.2} GB decompressed in {:.0}s; largest entry {} bytes ({})",
        total_bytes as f64 / 1e9,
        started.elapsed().as_secs_f64(),
        largest.0,
        largest.1
    );
    Ok(())
}

fn texture_cmd(game: &Path, path: &str, out: &Path, package: &str) -> Result<()> {
    let tex = TexturePackages::open_family(game, package)?.load(path)?;
    let png = out
        .extension()
        .is_some_and(|x| x.eq_ignore_ascii_case("png"));
    let data = if png { tex.to_png()? } else { tex.to_dds() };
    fs::write(out, data).with_context(|| format!("writing {}", out.display()))?;
    let h = &tex.header;
    eprintln!(
        "{path}: type {} format {:?} (code {}), header {}x{}, wrote {}x{} with {} mips to {}",
        h.common.kind,
        tex.format,
        h.format_code,
        h.width,
        h.height,
        tex.width,
        tex.height,
        if png { 1 } else { tex.mips.len() },
        out.display()
    );
    Ok(())
}

fn textures_cmd(game: &Path) -> Result<()> {
    let mut header_pkg = Package::open(&game.join("H.Texture.toc"))?;
    let body = Package::open(&game.join("B.Texture.toc"))?;
    let full = Package::open(&game.join("F.Texture.toc"))?;
    let size = |pkg: &Package, path: &str| pkg.toc.get(path).map_or(0, |e| e.len as usize);
    let mut stats: BTreeMap<String, usize> = BTreeMap::new();
    let mut examples: BTreeMap<String, String> = BTreeMap::new();
    let entries: Vec<_> = header_pkg.toc.live_entries().cloned().collect();
    for e in &entries {
        let outcome = header_pkg
            .read(e)
            .and_then(|raw| TextureHeader::parse(&raw))
            .and_then(|h| {
                let (_, layout) = h.layers_layout(size(&body, &e.path), size(&full, &e.path))?;
                Ok((h, layout.first))
            });
        let key = match outcome {
            Ok((h, first)) => format!(
                "ok   type {:>3} format {:>2}{}",
                h.common.kind,
                h.format_code,
                if first > 0 {
                    format!(" (top {first} levels not shipped)")
                } else {
                    String::new()
                }
            ),
            Err(err) => {
                let msg: String = format!("{err:#}").group_key();
                format!("FAIL {}", msg.chars().take(100).collect::<String>())
            }
        };
        examples
            .entry(key.clone())
            .or_insert_with(|| e.path.clone());
        *stats.entry(key).or_default() += 1;
    }
    for (key, n) in &stats {
        println!("{n:>7}  {key}   e.g. {}", examples[key]);
    }
    Ok(())
}

fn kinds_cmd(path: &Path) -> Result<()> {
    let mut pkg = Package::open(path)?;
    let mut kinds: BTreeMap<u16, (usize, String)> = BTreeMap::new();
    let mut failed = 0;
    let entries: Vec<_> = pkg.toc.live_entries().cloned().collect();
    for e in &entries {
        match pkg.read(e).and_then(|raw| CommonHeader::parse(&raw)) {
            Ok(h) => kinds.entry(h.kind).or_insert_with(|| (0, e.path.clone())).0 += 1,
            Err(_) => failed += 1,
        }
    }
    for (kind, (n, example)) in &kinds {
        println!("{kind:>5} {n:>7}  e.g. {example}");
    }
    println!("{failed} entries without a readable common header");
    Ok(())
}

/// Attaches the given textures to every mesh (the `--texture` override).
fn manual_materials(
    game: &Path,
    textures: &[String],
    names: &[String],
    meshes: usize,
    out: &Path,
) -> Result<Vec<gltf::Material>> {
    let mut images = Vec::new();
    for spec in textures {
        let (slot, tex_path) = spec
            .split_once('=')
            .with_context(|| format!("--texture {spec}: expected SLOT=PATH"))?;
        let slot = match slot {
            "base" => gltf::Slot::BaseColor,
            "normal" => gltf::Slot::Normal,
            "emissive" => gltf::Slot::Emissive,
            _ => anyhow::bail!("unknown texture slot {slot} (base, normal or emissive)"),
        };
        let tex = Texture::load(game, tex_path)?;
        let file = format!(
            "{}.png",
            material::output_stem(
                &Path::new(tex_path)
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
            )
        );
        fs::create_dir_all(out)?;
        fs::write(out.join(&file), tex.to_png()?)?;
        images.push((slot, file));
    }
    Ok((0..meshes)
        .map(|i| {
            let mut m =
                gltf::Material::named(names.get(i).cloned().unwrap_or_else(|| "material".into()));
            m.images = images.clone();
            m
        })
        .collect())
}

fn describe(s: &Source) -> String {
    let short = |p: &str| p.rsplit('/').next().unwrap_or(p).to_string();
    match s {
        Source::Channel(p, c) => format!("{} ({})", short(p), ["R", "G", "B", "A"][*c]),
        Source::Rgb(p) => short(p),
        Source::Constant(v) => format!("{v}"),
    }
}

/// Resolves each mesh's material through Packages.bin and bakes its textures into `out`.
fn auto_materials(
    game: &Path,
    model_path: &str,
    names: &[String],
    meshes: usize,
    out: &Path,
    palette: Option<&wf_unpack::palette::PaletteOverride>,
    geometry: &wf_unpack::scene::Scene,
) -> Result<Vec<gltf::Material>> {
    let mut baker = pbr::MaterialBaker::open(game)?;
    let short = |p: &str| p.rsplit('/').next().unwrap_or(p).to_string();
    fs::create_dir_all(out)?;
    // Each distinct material is planned and baked once, and its files get a stem no other material
    // of the model has, so that two materials with one name do not share (and overwrite) files
    let resolved: Vec<String> = names
        .iter()
        .map(|n| material::resolve_path(material::folder(model_path), n))
        .collect();
    let mut distinct: Vec<&str> = Vec::new();
    let mut listed = HashSet::new();
    for p in resolved.iter().take(meshes) {
        if listed.insert(p.as_str()) {
            distinct.push(p);
        }
    }
    let stems: HashMap<&str, String> = distinct
        .iter()
        .copied()
        .zip(material::distinct_stems(&distinct))
        .collect();
    let mut done: HashMap<&str, gltf::Material> = HashMap::new();
    let mut result = Vec::new();
    for i in 0..meshes {
        let (Some(name), Some(path)) = (names.get(i).filter(|n| !n.trim_matches('"').is_empty()), resolved.get(i)) else {
            result.push(gltf::Material::named("material"));
            continue;
        };
        if let Some(mat) = done.get(path.as_str()) {
            result.push(mat.clone());
            continue;
        }
        let mut mat = gltf::Material::named(short(name));
        mat.path = Some(path.clone());
        let plan = match baker.plan(model_path, name).map(|mut p| {
            if let Some(o) = palette {
                p.apply_palette(o);
            }
            p
        }) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("material {name}: {e:#}; exported without textures");
                done.insert(path, mat.clone());
                result.push(mat);
                continue;
            }
        };
        eprintln!("material {}: {}", plan.name, describe_plan(&plan));
        let mut baked = baker.bake_max(&plan, pbr::bake_cap())?;
        // Vertex AO follows this model's geometry: its metallic-roughness file is per model
        let ao_model = plan.vertex_ao && plan.layers.is_none();
        if ao_model {
            pbr::apply_vertex_ao(&mut baked, &pbr::layer_triangles(geometry, |mesh| resolved.get(mesh) == Some(path)));
        }
        for (slot, suffix, img) in [
            (gltf::Slot::BaseColor, "base", &baked.base_color),
            (
                gltf::Slot::MetallicRoughness,
                "metal_rough",
                &baked.metallic_roughness,
            ),
            (gltf::Slot::Normal, "normal", &baked.normal),
            (gltf::Slot::Emissive, "emissive", &baked.emissive),
        ] {
            if let Some(img) = img {
                let mut name = format!("{}_{suffix}", stems[path.as_str()]);
                if ao_model && slot == gltf::Slot::MetallicRoughness {
                    name = format!("{}_{name}", material::output_stem(model_path.trim_end_matches(".fbx")));
                }
                let file = img.write(out, &name)?;
                if slot == gltf::Slot::MetallicRoughness && baked.occlusion {
                    mat.images.push((gltf::Slot::Occlusion, file.clone()));
                }
                mat.images.push((slot, file));
            }
        }
        mat.base_color_factor = baked.base_color_factor;
        mat.metallic_factor = baked.metallic_factor;
        mat.roughness_factor = baked.roughness_factor;
        mat.emissive_factor = baked.emissive_factor;
        mat.emissive_strength = baked.emissive_strength;
        mat.alpha_cutoff = baked.alpha_cutoff;
        mat.vertex_tints = plan.vertex_tints.clone();
        if let Some(fx) = &plan.fx {
            apply_fx(&mut baker, fx, &mut mat, out, &stems[path.as_str()])?;
        }
        if let Some(px) = &plan.parallax {
            if let Some((b, strength)) = wf_unpack::envbake::bake_parallax(px, &mut baker.textures)? {
                let stem = &stems[path.as_str()];
                mat.images.clear();
                for (slot, suffix, img) in [
                    (gltf::Slot::BaseColor, "base", Some(&b.base_color)),
                    (gltf::Slot::MetallicRoughness, "metal_rough", Some(&b.metallic_roughness)),
                    (gltf::Slot::Normal, "normal", Some(&b.normal)),
                    (gltf::Slot::Emissive, "emissive", b.emissive.as_ref()),
                ] {
                    if let Some(img) = img {
                        let file = img.write(out, &format!("{stem}_{suffix}"))?;
                        mat.images.push((slot, file));
                    }
                }
                (mat.base_color_factor, mat.metallic_factor, mat.roughness_factor) = ([1.0; 4], 1.0, 1.0);
                (mat.emissive_factor, mat.emissive_strength) = ([1.0; 3], strength);
                mat.vertex_tints = None;
                eprintln!("material {}: parallax window baked head-on", plan.name);
            }
        }
        if plan.layers.is_some() {
            // Layered materials blend tileable layers by vertex colour: bake the blend over UV1
            let triangles = pbr::layer_triangles(geometry, |mesh| resolved.get(mesh) == Some(path));
            match baker.bake_layers(&plan, &triangles, pbr::uv1_cap())? {
                Some(b) => {
                    let stem = &stems[path.as_str()];
                    mat.images.retain(|(s, _)| *s == gltf::Slot::Emissive);
                    for (slot, suffix, img) in [
                        (gltf::Slot::BaseColor, "base", Some(&b.base_color)),
                        (gltf::Slot::MetallicRoughness, "metal_rough", Some(&b.metallic_roughness)),
                        (gltf::Slot::Normal, "normal", b.normal.as_ref()),
                    ] {
                        if let Some(img) = img {
                            // The bake follows this model's UV1, so models sharing a folder must not share it
                            let model = material::output_stem(model_path.trim_end_matches(".fbx"));
                            let file = img.write(out, &format!("{model}_{stem}_{suffix}"))?;
                            if slot == gltf::Slot::MetallicRoughness && b.occlusion {
                                mat.images.push((gltf::Slot::Occlusion, file.clone()));
                            }
                            mat.images.push((slot, file));
                        }
                    }
                    if let Some((img, strength)) = &b.emissive {
                        let model = material::output_stem(model_path.trim_end_matches(".fbx"));
                        let file = img.write(out, &format!("{model}_{stem}_emissive"))?;
                        mat.images.retain(|(s, _)| *s != gltf::Slot::Emissive);
                        mat.images.push((gltf::Slot::Emissive, file));
                        (mat.emissive_factor, mat.emissive_strength) = ([1.0; 3], *strength);
                    }
                    (mat.base_color_factor, mat.metallic_factor, mat.roughness_factor) = ([1.0; 4], 1.0, 1.0);
                    mat.layered = true;
                    eprintln!("material {}: layers baked over UV1", plan.name);
                }
                None => eprintln!("material {}: no UV1 area; first layer only", plan.name),
            }
        }
        if plan.arch.is_some() || plan.blend.is_some() || plan.rock.is_some() {
            // Vertex tint stacks and pack-map blends mix UV0 and per-vertex data: bake them over UV1
            // (unique on these meshes)
            let g = geometry;
            let corner = |i: u32| {
                let i = i as usize;
                let n = g.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                let t = g.tangents.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 1.0]);
                // Bitangent y of cross(n, t) * sign
                let by = (n[2] * t[0] - n[0] * t[2]) * t[3];
                wf_unpack::envbake::EnvVertex {
                    uv0: g.uv0.get(i).copied().unwrap_or_default(),
                    uv1: g.uv1.get(i).copied().unwrap_or_default(),
                    color: g.colors.get(i).copied().unwrap_or_default(),
                    up: [t[1], by, n[1]],
                }
            };
            let triangles: Vec<[wf_unpack::envbake::EnvVertex; 3]> = g
                .primitives
                .iter()
                .filter(|p| resolved.get(p.mesh) == Some(path))
                .flat_map(|p| p.indices.as_chunks::<3>().0.iter().map(|t| [corner(t[0]), corner(t[1]), corner(t[2])]))
                .collect();
            let (baked, what) = match (&plan.arch, &plan.blend) {
                (Some(arch), _) => (wf_unpack::envbake::bake_arch(arch, &mut baker.textures, &triangles)?, "architectural layers"),
                (_, Some(blend)) => (wf_unpack::envbake::bake_blend(blend, &mut baker.textures, &triangles)?, "pack map blend"),
                _ => match &plan.rock {
                    Some(rock) => (wf_unpack::envbake::bake_rock(rock, &mut baker.textures, &triangles)?, "rock detail blend"),
                    None => unreachable!(),
                },
            };
            match baked {
                Some(b) => {
                    let stem = &stems[path.as_str()];
                    // Blends keep the UV0 emissive map the plain bake made; tint stacks bake their own
                    if plan.arch.is_some() {
                        mat.images.clear();
                    } else {
                        mat.images.retain(|(slot, _)| matches!(slot, gltf::Slot::Emissive));
                    }
                    for (slot, suffix, img) in [
                        (gltf::Slot::BaseColor, "base", Some(&b.base_color)),
                        (gltf::Slot::MetallicRoughness, "metal_rough", Some(&b.metallic_roughness)),
                        (gltf::Slot::Normal, "normal", Some(&b.normal)),
                        (gltf::Slot::Emissive, "emissive", b.emissive.as_ref()),
                    ] {
                        if let Some(img) = img {
                            let file = img.write(out, &format!("{stem}_{suffix}"))?;
                            mat.images.push((slot, file));
                        }
                    }
                    (mat.base_color_factor, mat.metallic_factor, mat.roughness_factor) = ([1.0; 4], 1.0, 1.0);
                    if plan.arch.is_some() {
                        (mat.emissive_factor, mat.emissive_strength) = ([1.0; 3], plan.emissive_atten);
                    }
                    // The tint is in the bake; COLOR_0 would apply it twice
                    mat.vertex_tints = None;
                    (mat.layered, mat.uv1_emissive) = (true, plan.arch.is_some());
                    eprintln!("material {}: {what} baked over UV1", plan.name);
                }
                None => eprintln!("material {}: no UV1 area; {what} not baked", plan.name),
            }
        }
        if !mat.layered && plan.fx.is_none() {
            mat.uv_transform = plan.uv_transform;
        }
        done.insert(path, mat.clone());
        result.push(mat);
    }
    Ok(result)
}

/// Unlit effect materials: replace the plain bake with the time-0 effect (black base colour whose
/// alpha is coverage, the effect as emission).
fn apply_fx(baker: &mut pbr::MaterialBaker, fx: &wf_unpack::fxbake::Fx, mat: &mut gltf::Material, out: &Path, stem: &str) -> Result<()> {
    let Some(b) = wf_unpack::fxbake::bake_fx(fx, &mut baker.textures)? else { return Ok(()) };
    let base = b.base_color.write(out, &format!("{stem}_base"))?;
    let emissive = b.emissive.write(out, &format!("{stem}_emissive"))?;
    // Glass keeps the plain bake's normal and roughness for its reflections
    mat.images.retain(|(s, _)| fx.lit.is_some() && !matches!(s, gltf::Slot::BaseColor | gltf::Slot::Emissive));
    mat.images.extend([(gltf::Slot::BaseColor, base), (gltf::Slot::Emissive, emissive)]);
    mat.base_color_factor = [1.0; 4];
    if fx.lit.is_none() {
        (mat.metallic_factor, mat.roughness_factor) = (0.0, 1.0);
    }
    (mat.emissive_factor, mat.emissive_strength) = ([1.0; 3], b.strength);
    mat.alpha_blend = fx.blend != wf_unpack::fxbake::FxBlend::Opaque;
    if mat.alpha_blend {
        mat.alpha_cutoff = None;
    }
    eprintln!("  effect baked at time 0 ({:?}, {:?})", fx.op, fx.blend);
    Ok(())
}

/// One line describing where each input of a material comes from.
fn describe_plan(plan: &Plan) -> String {
    let short = |p: &str| p.rsplit('/').next().unwrap_or(p).to_string();
    format!(
        "albedo {}, tint {}, roughness {}, {} {}, normal {}, emissive {}{}",
        if plan.char_x4.is_some() {
            "X4 layer blend".into()
        } else if plan.pbr_detail.is_some() {
            "PBRDetail layers".into()
        } else {
            describe(&plan.albedo)
        },
        plan.tint.as_ref().map_or("none".into(), |t| format!(
            "{}{}{}",
            short(&t.mask),
            if t.layout == MaskLayout::PackAlphaQuadrants {
                " (alpha quadrants)"
            } else {
                ""
            },
            if t.default_colors {
                ", default palette"
            } else {
                ""
            }
        )),
        describe(&plan.roughness),
        if plan.specular_workflow {
            "specular"
        } else {
            "metal"
        },
        describe(&plan.metalness),
        plan.normal.as_deref().map_or("none".into(), short),
        plan.emissive
            .as_ref()
            .map_or("none".into(), |(t, _, _)| short(t)),
        if plan.unsupported.is_empty() {
            String::new()
        } else {
            format!("; not reproduced: {}", plan.unsupported.join(", "))
        }
    )
}

/// Share of triangles whose winding agrees with their vertex normals.
fn winding_agreement(model: &Model, tris: &[u32]) -> f64 {
    let (mut agree, mut total) = (0usize, 0usize);
    for t in tris.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| model.vertices[i as usize]);
        let e1: [f32; 3] = std::array::from_fn(|k| b.position[k] - a.position[k]);
        let e2: [f32; 3] = std::array::from_fn(|k| c.position[k] - a.position[k]);
        let face = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let n: [f32; 3] = std::array::from_fn(|k| a.normal[k] + b.normal[k] + c.normal[k]);
        let dot = face[0] * n[0] + face[1] * n[1] + face[2] * n[2];
        if dot != 0.0 {
            total += 1;
            agree += usize::from(dot > 0.0);
        }
    }
    agree as f64 / total.max(1) as f64
}

#[allow(clippy::too_many_arguments)]
fn model_cmd(
    game: &Path,
    path: &str,
    out: Option<&Path>,
    lod: usize,
    textures: &[String],
    animations: Option<&str>,
    suit: Option<&str>,
    material_overrides: Option<&str>,
    entity: Option<&str>,
) -> Result<()> {
    let read = |name: &str| -> Result<Vec<u8>> {
        Ok(match Package::open_in(game, name)? {
            Some(mut pkg) => pkg.read_path(path)?.unwrap_or_default(),
            None => Vec::new(),
        })
    };
    let raw = read("H.Misc")?;
    anyhow::ensure!(!raw.is_empty(), "{path} is not in H.Misc");
    let header = ModelHeader::parse(&raw)?;
    let (body, full) = (read("B.Misc")?, read("F.Misc")?);
    eprintln!(
        "header: {} vertices, {} indices, {} morphs, {} bones, {} PhysX shapes {:?}; parts: B. {} bytes, F. {} bytes",
        header.vertex_count,
        header.index_count,
        header.morph_count,
        header.bone_count,
        header.physx_lens.len(),
        header.physx_lens,
        body.len(),
        full.len()
    );
    let model = Model::from_parts(header, &body, &full)?;
    let h = &model.header;
    println!(
        "{path}: {} vertices ({} in B.), {} indices ({} in B.), scale {:?}",
        h.vertex_count,
        h.body_vertex_count,
        h.index_count,
        h.body_index_count,
        h.scale()
    );
    let (lo, hi) = model.bounds();
    println!(
        "bounds: header {:?}..{:?}, decoded {lo:?}..{hi:?}",
        &h.bounds_min[..3],
        &h.bounds_max[..3]
    );
    println!("materials: {:?}", h.materials());
    if let Some(sk) = &model.skeleton {
        let weighted = model
            .vertices
            .iter()
            .filter(|v| v.weights.iter().any(|&w| w > 0.0))
            .count();
        println!(
            "skeleton: {} bones, {} joints, bind pose error {:.2e}; {weighted} of {} vertices weighted; root {}",
            sk.bones.len(),
            sk.joints.len(),
            sk.bind_error(),
            model.vertices.len(),
            sk.bones.first().map_or("-", |b| b.name.as_str())
        );
        let errors = sk.joint_bind_errors();
        for (j, e) in errors
            .iter()
            .enumerate()
            .filter(|(_, e)| **e > 1e-3)
            .take(8)
        {
            let b = &sk.bones[sk.joints[j]];
            println!(
                "  joint {j} {} (parent {:?}): bind error {e:.3}, rotation {:?}, translation {:?}",
                b.name,
                b.parent.map(|p| &sk.bones[p].name),
                b.rotation,
                b.translation
            );
        }
    }
    for (i, m) in h.meshes.iter().enumerate() {
        let tris = model.lod_indices(i, 0)?;
        println!(
            "mesh {i} {:?}: LOD triangles {:?}, LOD0 winding agrees with normals for {:.1}%",
            m.name,
            m.lod_counts.map(|c| c / 3),
            100.0 * winding_agreement(&model, tris)
        );
    }
    let Some(out) = out else { return Ok(()) };
    let name = Path::new(path)
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let palette = match suit {
        Some(s) => {
            let p = wf_unpack::palette::SuitPalette::resolve(game, s)?;
            eprintln!(
                "palette of {s}: energy {:?}, {} parts",
                p.energy,
                p.parts.len()
            );
            Some(p.energy_override())
        }
        None => None,
    };
    // The geometry first: a model that cannot be exported writes no texture
    let used_lod = model.usable_lod(lod)?;
    if used_lod != lod {
        eprintln!("note: this model has no triangles at LOD {lod}; writing LOD {used_lod}");
    }
    let lod = used_lod;
    let mut scene = wf_unpack::scene::prepare(&model, lod, true)?;
    let mut slots = h.materials();
    if slots.is_empty() && textures.is_empty() {
        // No Materials= list (Deco and FX meshes): the entity drawing the model has them
        let bin = PackagesBin::load(game)?;
        let index = material::EntityMeshes::scan(&bin, &mut bin.texts()?)?;
        if let Some(list) = index.materials.get(path) {
            eprintln!("no Materials= list; using an entity's OverrideMaterial {list:?}");
            slots = list.clone();
        } else if let Some(list) =
            wf_unpack::level::instance_material_index(game)?.remove(path)
        {
            eprintln!("no Materials= list; using a level instance's OverrideMaterial {list:?}");
            slots = list;
        }
    }
    slots.resize(slots.len().max(h.meshes.len()), String::new());
    for (slot, m) in slots
        .iter_mut()
        .zip(material_overrides.unwrap_or_default().split(','))
    {
        if !m.trim().is_empty() {
            *slot = m.trim().to_string();
        }
    }
    let mut materials = if textures.is_empty() {
        auto_materials(game, path, &slots, h.meshes.len(), out, palette.as_ref(), &scene)?
    } else {
        manual_materials(game, textures, &h.materials(), h.meshes.len(), out)?
    };
    for a in match entity {
        Some(e) => entity_attachments(game, e)?,
        None => Vec::new(),
    } {
        let child = read_model(game, &a.mesh)?;
        let child_scene = wf_unpack::scene::prepare(&child, child.usable_lod(lod)?, true)?;
        let base = materials.len();
        let attached = if a.bone.is_empty() {
            scene.attach_skinned(&child_scene, base)
        } else {
            scene.attach(&child_scene, &a.bone, a.position, a.rotation, a.scale, base)
        };
        if attached {
            let ch = &child.header;
            materials.extend(auto_materials(
                game,
                &a.mesh,
                &ch.materials(),
                ch.meshes.len(),
                out,
                palette.as_ref(),
                &child_scene,
            )?);
            eprintln!("attached {} to {}", a.mesh, a.bone);
        } else {
            eprintln!("skipped {}: no matching bone {:?}", a.mesh, a.bone);
        }
    }
    let clips = match animations {
        Some(filter) => {
            let skin = scene
                .skin
                .as_ref()
                .context("--animations needs a skinned model (type 281)")?;
            anim_cmd::clips_for_skin(game, skin, filter)?
        }
        None => Vec::new(),
    };
    gltf::write_animated(&scene, &name, &materials, &clips, out)?;
    let tris: usize = (0..h.meshes.len())
        .map(|m| model.lod_indices(m, lod).map_or(0, |t| t.len() / 3))
        .sum();
    eprintln!(
        "wrote {} with {tris} triangles (LOD {lod}) and {} vertices",
        out.join(format!("{name}.gltf")).display(),
        model.vertices.len()
    );
    Ok(())
}

fn check_models_cmd(game: &Path) -> Result<()> {
    let started = Instant::now();
    let open = |name: &str| -> Result<Package> {
        let pkg = Package::open(&game.join(format!("{name}.toc")))?;
        pkg.set_nocache();
        Ok(pkg)
    };
    let (mut head, mut body, mut full) = (open("H.Misc")?, open("B.Misc")?, open("F.Misc")?);
    // A path can appear twice in a .toc; only its live entry is read
    let mut entries: Vec<_> = head
        .toc
        .entries
        .iter()
        .filter(|e| std::ptr::eq(head.toc.get(&e.path).unwrap(), *e))
        .cloned()
        .collect();
    let duplicates = head.toc.entries.len() - entries.len();
    entries.sort_by_key(|e| e.offset);

    #[derive(Default)]
    struct Stats {
        ok: usize,
        vertices: u64,
        triangles: u64,
        bones: u64,
        rest_differs: usize,
        errors: BTreeMap<String, Vec<String>>,
    }
    let mut stats: BTreeMap<u16, Stats> = BTreeMap::new();
    let mut fbx_kinds: BTreeMap<u16, usize> = BTreeMap::new();
    let log_paths = std::env::var_os("WF_REBASE_LOG").is_some();
    for e in &entries {
        if log_paths {
            eprintln!("MODEL {}", e.path);
        }
        let Ok(raw) = head.read(e) else { continue };
        let Ok(common) = CommonHeader::parse(&raw) else {
            continue;
        };
        if common.kind != KIND_STATIC && common.kind != KIND_SKINNED {
            if e.path.ends_with(".fbx") {
                *fbx_kinds.entry(common.kind).or_default() += 1;
            }
            continue;
        }
        let st = stats.entry(common.kind).or_default();
        let result = ModelHeader::parse(&raw).and_then(|header| {
            let b = body.read_path(&e.path)?.unwrap_or_default();
            let f = full.read_path(&e.path)?.unwrap_or_default();
            let model = Model::from_parts(header, &b, &f)?;
            model.check_bounds()?;
            if model.skeleton.is_some() {
                for v in &model.vertices {
                    let sum: f32 = v.weights.iter().sum();
                    anyhow::ensure!(
                        sum == 0.0 || (sum - 1.0).abs() < 1e-3,
                        "vertex weights sum to {sum}"
                    );
                }
            }
            Ok(model)
        });
        match result {
            Ok(model) => {
                st.ok += 1;
                st.vertices += model.vertices.len() as u64;
                st.triangles += (0..model.header.meshes.len())
                    .map(|m| model.lod_indices(m, 0).map_or(0, |t| t.len() as u64 / 3))
                    .sum::<u64>();
                if let Some(sk) = &model.skeleton {
                    st.bones += sk.bones.len() as u64;
                    st.rest_differs += usize::from(sk.bind_error() >= 1e-3);
                }
            }
            Err(err) => {
                if std::env::var_os("WF_CHECK_ALL").is_some() {
                    eprintln!("FAIL {}: {err:#}", e.path);
                }
                let key: String = format!("{err:#}").group_key();
                st.errors.entry(key).or_default().push(e.path.clone());
            }
        }
    }
    println!(
        "{:.0}s; {duplicates} duplicate H.Misc paths skipped",
        started.elapsed().as_secs_f64()
    );
    for (kind, st) in &stats {
        let failed: usize = st.errors.values().map(Vec::len).sum();
        print!(
            "type {kind}: {}/{} ok, {failed} failed ({} vertices, {} LOD0 triangles",
            st.ok,
            st.ok + failed,
            st.vertices,
            st.triangles
        );
        if *kind == KIND_SKINNED {
            print!(
                ", {} bones; {} with a stored rest pose that differs from the bind pose",
                st.bones, st.rest_differs
            );
        }
        println!(")");
        if !st.errors.is_empty() {
            println!("  models the reader does not handle, counted per message (N is a number):");
        }
        level_cmd::print_counted(&st.errors);
    }
    println!("other .fbx types (not supported): {fbx_kinds:?}");
    Ok(())
}

/// Reads and decodes the model at `path`.
fn read_model(game: &Path, path: &str) -> Result<Model> {
    let read = |name: &str| -> Result<Vec<u8>> {
        Ok(match Package::open_in(game, name)? {
            Some(mut pkg) => pkg.read_path(path)?.unwrap_or_default(),
            None => Vec::new(),
        })
    };
    let raw = read("H.Misc")?;
    anyhow::ensure!(!raw.is_empty(), "{path} is not in H.Misc");
    Model::from_parts(
        ModelHeader::parse(&raw)?,
        &read("B.Misc")?,
        &read("F.Misc")?,
    )
}

/// One `AutoSimChildren` entry that attaches a mesh to a bone.
struct Attachment {
    bone: String,
    mesh: String,
    position: [f32; 3],
    rotation: [f32; 4],
    scale: f32,
}

/// The `{a,b,c}` numbers of a value.
fn numbers<const N: usize>(v: Option<&str>, default: [f32; N]) -> [f32; N] {
    let n: Vec<f32> = v
        .unwrap_or_default()
        .trim_matches(|c| c == '{' || c == '}')
        .split(',')
        .filter_map(|x| x.trim().parse().ok())
        .collect();
    n.try_into().unwrap_or(default)
}

/// The entries of the first `AutoSimChildren={...}` block of an entity text, as key/value lists.
/// `None` when `text` does not set AutoSimChildren; an empty list when it clears it (`={}`).
fn sim_children(text: &str) -> Option<Vec<Vec<(String, String)>>> {
    let mut lines = text
        .lines()
        .skip_while(|l| !l.trim().starts_with("AutoSimChildren={"));
    if lines.next()?.trim() != "AutoSimChildren={" {
        return Some(Vec::new());
    }
    let (mut depth, mut cur, mut out) = (1i32, Vec::new(), Vec::new());
    for l in lines.map(str::trim) {
        if depth == 1 {
            match l.chars().next() {
                Some('{') => depth = 2,
                Some('}') => break,
                _ => {}
            }
            continue;
        }
        if depth == 2 && l.starts_with('}') {
            out.push(std::mem::take(&mut cur));
            depth = 1;
            continue;
        }
        if depth == 2 {
            if let Some((k, v)) = l.split_once('=') {
                cur.push((k.to_string(), v.to_string()));
            }
        }
        depth += l.matches('{').count() as i32 - l.matches('}').count() as i32;
    }
    Some(out)
}

/// The meshes `entity` (or the nearest ancestor that lists any) attaches to bones.
fn entity_attachments(game: &Path, entity: &str) -> Result<Vec<Attachment>> {
    let bin = PackagesBin::load(game)?;
    let mut texts = bin.texts()?;
    let mut out = Vec::new();
    for p in bin.lineage(entity).0 {
        let Some(text) = texts.text(&p)? else {
            continue;
        };
        // The nearest entity that sets the list owns it, even when it clears it
        let Some(children) = sim_children(&text) else {
            continue;
        };
        for c in children {
            let get = |k: &str| c.iter().find(|(key, _)| key == k).map(|(_, v)| v.as_str());
            let (Some(bone), Some(ty)) = (get("BoneName"), get("Type")) else {
                continue;
            };
            let bone = bone.trim_matches('"');
            // Chance below 255 marks a random variant (a mask over a helmet): the export keeps the base look
            if get("Attach") == Some("0") || get("Chance").is_some_and(|c| c != "255") {
                continue;
            }
            // The child's mesh is the first Mesh= of its lineage, relative to the entity that sets it
            let mut mesh = None;
            let lineage = bin.lineage(ty).0;
            // Effect decorations are animated, additive FX meshes a baked PBR material cannot show
            if lineage.iter().any(|q| q.ends_with("EffectDecoration")) {
                eprintln!("skipped {ty} on {bone}: an effect");
                continue;
            }
            let mut mesh_scale = None;
            for q in lineage {
                let text = texts.text(&q)?;
                mesh_scale = mesh_scale.or_else(|| {
                    text.as_deref()?
                        .lines()
                        .find_map(|l| l.strip_prefix("MeshScale=")?.parse::<f32>().ok())
                });
                let found = text.and_then(|t| {
                    t.lines()
                        .find_map(|l| l.strip_prefix("Mesh="))
                        .map(|m| material::resolve_path(material::folder(&q), m.trim_matches('"')))
                });
                if found.is_some() {
                    mesh = found;
                    break;
                }
            }
            let Some(mesh) = mesh.filter(|m| m.ends_with(".fbx")) else {
                eprintln!("skipped {ty} on {bone}: no mesh");
                continue;
            };
            out.push(Attachment {
                bone: bone.to_string(),
                mesh,
                position: numbers(get("LocalPosition"), [0.0; 3]),
                rotation: numbers(get("LocalRotation"), [0.0, 0.0, 0.0, 1.0]),
                scale: get("Scale").and_then(|s| s.parse().ok()).unwrap_or(1.0)
                    * mesh_scale.unwrap_or(1.0),
            });
        }
        break;
    }
    Ok(out)
}

fn props_cmd(game: &Path, path: &str) -> Result<()> {
    let bin = PackagesBin::load(game)?;
    let mut texts = bin.texts()?;
    let mut misc = Package::open(&game.join("H.Misc.toc"))?;
    if let Some(raw) = misc.read_path(path)? {
        let attrs = CommonHeader::parse(&raw)?.attributes;
        if !attrs.is_empty() {
            println!("== {path} (H.Misc attribute text)\n{attrs}");
        }
    }
    let (chain, again) = bin.lineage(path);
    for p in &chain {
        println!("== {p}");
        match texts.text(p)? {
            Some(text) => println!("{text}"),
            None => println!("(not in Packages.bin)"),
        }
    }
    if let Some(again) = again {
        println!("== {again}\n(already shown above: the parent chain loops)");
    }
    Ok(())
}

fn check_packages_cmd(game: &Path) -> Result<()> {
    let started = Instant::now();
    let bin = PackagesBin::load(game)?;
    let parsed = started.elapsed().as_secs_f64();
    let mut texts = bin.texts()?;
    let (mut ok, mut with_text, mut bytes, mut largest) = (0usize, 0usize, 0u64, 0usize);
    let mut errors: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut missing_parents = 0usize;
    for path in bin.paths() {
        if bin.parent(path).is_some_and(|p| !bin.contains(p)) {
            missing_parents += 1;
        }
        match texts.text(path) {
            Ok(Some(t)) => {
                ok += 1;
                if !t.is_empty() {
                    with_text += 1;
                    bytes += t.len() as u64;
                    largest = largest.max(t.len());
                }
            }
            Ok(None) => unreachable!(),
            Err(err) => {
                let key: String = format!("{err:#}").group_key();
                errors.entry(key).or_default().push(path.to_string());
            }
        }
    }
    let failed: usize = errors.values().map(Vec::len).sum();
    println!(
        "Packages.bin version {}: {} entities, {ok} ok ({with_text} with text, {:.1} MB decoded, largest {largest} bytes), {failed} failed; \
         {missing_parents} parents not in the file; parsed in {parsed:.1}s, all in {:.1}s",
        bin.version,
        bin.len(),
        bytes as f64 / 1e6,
        started.elapsed().as_secs_f64()
    );
    level_cmd::print_counted(&errors);
    Ok(())
}

fn check_materials_cmd(game: &Path, survey: bool, list: Option<&str>) -> Result<()> {
    let mut listed = HashSet::new();
    let started = Instant::now();
    let bin = PackagesBin::load(game)?;
    let mut texts = bin.texts()?;
    let mut head = Package::open(&game.join("H.Misc.toc"))?;
    head.set_nocache();
    let mut misc = Package::open(&game.join("H.Misc.toc"))?;
    let textures = TexturePackages::open(game)?;
    let entity_meshes = material::EntityMeshes::scan(&bin, &mut texts)?;
    let entries: Vec<_> = head
        .toc
        .entries
        .iter()
        .filter(|e| std::ptr::eq(head.toc.get(&e.path).unwrap(), *e))
        .cloned()
        .collect();

    // Models with no Materials= list that no entity draws: what the levels place them with
    let wanted: HashSet<String> = entries
        .iter()
        .filter(|e| !entity_meshes.materials.contains_key(&e.path))
        .filter_map(|e| head.read(e).ok().and_then(|raw| ModelHeader::parse(&raw).ok()).map(|h| (e, h)))
        .filter(|(_, h)| h.materials().is_empty())
        .map(|(e, _)| e.path.clone())
        .collect();
    let mut level_materials = wf_unpack::level::instance_material_index(game)?;
    level_materials.retain(|m, _| wanted.contains(m));
    let mut outcomes: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let mut note = |key: String, example: &str| {
        outcomes
            .entry(key)
            .or_insert_with(|| (0, example.to_string()))
            .0 += 1;
    };
    let mut keys: BTreeMap<String, usize> = BTreeMap::new();
    // Plans are small; keep one per material path (None when it failed)
    let mut plans: std::collections::HashMap<String, std::result::Result<Plan, String>> =
        Default::default();
    let (mut models, mut slots, mut textured_models) = (0usize, 0usize, 0usize);
    for e in &entries {
        let Ok(raw) = head.read(e) else { continue };
        let Ok(common) = CommonHeader::parse(&raw) else {
            continue;
        };
        if common.kind != KIND_STATIC {
            continue;
        }
        let Ok(header) = ModelHeader::parse(&raw) else {
            continue;
        };
        models += 1;
        let mut names = header.materials();
        if names.is_empty() {
            let lower = e.path.to_ascii_lowercase();
            match entity_meshes.materials.get(&e.path) {
                Some(list) => {
                    note("no Materials= list; materials from an entity's OverrideMaterial".into(), &e.path);
                    names = list.clone();
                }
                None if level_materials.contains_key(&e.path) => {
                    note("no Materials= list; materials from a level instance".into(), &e.path);
                    names = level_materials[&e.path].clone();
                }
                None => {
                    let why = if ["referencemesh", "controlmesh", "refmesh", "/cloth/"].iter().any(|k| lower.contains(k)) {
                        "cloth simulation proxy (not drawn)"
                    } else if entity_meshes.helpers.contains(&e.path) {
                        "particle emitter / cloth control shape (not drawn)"
                    } else if lower.contains("collision") {
                        "collision mesh (not drawn)"
                    } else {
                        "no entity or level gives it one"
                    };
                    note(format!("model has no Materials= list: {why}"), &e.path);
                    continue;
                }
            }
        }
        let mut all_textured = true;
        for name in &names {
            slots += 1;
            // An empty name (`""` in a Materials= list, or empty in an entity or level list): no material
            if name.trim_matches('"').is_empty() {
                note("slot has no material (empty name)".into(), &e.path);
                all_textured = false;
                continue;
            }
            let path = material::resolve_path(material::folder(&e.path), name);
            if !plans.contains_key(&path) {
                let plan = pbr::plan_material(
                    &bin,
                    &mut texts,
                    &mut misc,
                    |t| textures.contains(t),
                    &e.path,
                    name,
                )
                .map_err(|e| {
                    let msg = format!("{e:#}");
                    if msg.contains("not in Packages.bin") {
                        "material not in Packages.bin".to_string()
                    } else {
                        msg
                    }
                });
                if survey {
                    if let Ok(m) = Material::resolve(&bin, &mut texts, &path, "") {
                        for (k, (v, _)) in &m.props {
                            if !k.contains(':') && !k.starts_with("Shader") {
                                *keys.entry(format!("{k}={v}")).or_default() += 1;
                            }
                        }
                    }
                }
                plans.insert(path.clone(), plan);
            }
            let plan = match &plans[&path] {
                Ok(p) => p,
                Err(msg) => {
                    note(format!("failed: {msg}"), &path);
                    all_textured = false;
                    continue;
                }
            };
            let base = match (&plan.albedo, &plan.tint) {
                _ if plan.char_x4.is_some() => "X4 tileable layer blend + tint mask",
                _ if plan.pbr_detail.is_some() => "pack map + tileable detail layers + tint quadrants",
                (Source::Rgb(_), _) => "diffuse texture",
                (Source::Channel(..), Some(_)) => "pack map albedo + tint mask",
                (Source::Channel(..), None) => "pack map albedo, untinted",
                (Source::Constant(_), Some(_)) => "constant colour + tint mask",
                (Source::Constant(_), None) => "constant colour only",
            };
            all_textured &= !matches!(plan.albedo, Source::Constant(_)) || plan.char_x4.is_some() || plan.pbr_detail.is_some();
            note(format!("base colour: {base}"), &path);
            note(
                format!(
                    "tint: {}",
                    match &plan.tint {
                        None => "none".to_string(),
                        Some(t) => format!(
                            "{}{}",
                            match t.layout {
                                MaskLayout::PackAlphaQuadrants => "pack map alpha quadrants",
                                MaskLayout::Alpha => "one colour by mask alpha",
                                MaskLayout::Channels => "separate tint mask",
                            },
                            if t.default_colors {
                                ", default palette"
                            } else {
                                ", material colours"
                            }
                        ),
                    }
                ),
                &path,
            );
            note(
                format!(
                    "workflow: {}",
                    if plan.specular_workflow {
                        "specular"
                    } else {
                        "metalness"
                    }
                ),
                &path,
            );
            let tex = |s: &Source| !matches!(s, Source::Constant(_));
            note(
                format!(
                    "metallic-roughness: {}",
                    if tex(&plan.roughness) || tex(&plan.metalness) {
                        "texture"
                    } else {
                        "constants"
                    }
                ),
                &path,
            );
            note(
                format!(
                    "normal map: {}",
                    if plan.normal.is_some() { "yes" } else { "no" }
                ),
                &path,
            );
            note(
                format!(
                    "emissive map: {}",
                    if plan.emissive.is_some() { "yes" } else { "no" }
                ),
                &path,
            );
            for u in &plan.unsupported {
                note(format!("not reproduced: {u}"), &path);
                if list.is_some_and(|l| u.contains(l)) && listed.insert(path.clone()) {
                    println!("{path}\t{u}");
                }
            }
        }
        textured_models += usize::from(all_textured);
    }
    println!(
        "{models} static models, {slots} material slots ({} distinct materials); {textured_models} models get a base colour texture on every mesh; {:.0}s",
        plans.len(),
        started.elapsed().as_secs_f64()
    );
    for (k, (n, example)) in &outcomes {
        println!("{n:>7}  {k}   e.g. {example}");
    }
    if survey {
        let mut sorted: Vec<_> = keys.into_iter().collect();
        sorted.sort_by_key(|e| std::cmp::Reverse(e.1));
        for (k, n) in sorted.iter().take(80) {
            println!("{n:>7}  {k}");
        }
    }
    Ok(())
}

fn dump_packages_cmd(game: &Path, out: &Path) -> Result<()> {
    use std::io::Write;
    let bin = PackagesBin::load(game)?;
    let mut texts = bin.texts()?;
    let mut paths: Vec<&str> = bin.paths().collect();
    paths.sort_unstable();
    let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
    for path in &paths {
        let text = texts.text(path)?.unwrap_or_default();
        let line = serde_json::json!({ "path": path, "parent": bin.parent(path), "text": text });
        writeln!(w, "{line}")?;
    }
    eprintln!("{} entities -> {}", paths.len(), out.display());
    Ok(())
}

fn find_text_cmd(game: &Path, needle: &str) -> Result<()> {
    let bin = PackagesBin::load(game)?;
    let mut texts = bin.texts()?;
    let mut paths: Vec<&str> = bin.paths().collect();
    paths.sort_unstable();
    for path in paths {
        let text = texts.text(path)?.unwrap_or_default();
        for line in text.lines().filter(|l| l.contains(needle)) {
            println!("{path}: {}", line.trim());
        }
    }
    Ok(())
}

#[cfg(feature = "bridge")]
fn check_bridge_cmd(game: &Path, textures: bool, filter: &str, limit: Option<usize>) -> Result<()> {
    use rewrite_bridge::Provider;
    let started = Instant::now();
    let provider = wf_unpack::bridge::Warframe::open(game)?.with_textures(textures);
    let models: Vec<(String, u16)> = provider
        .models()?
        .into_iter()
        .filter(|(p, _)| p.contains(filter))
        .take(limit.unwrap_or(usize::MAX))
        .collect();
    eprintln!(
        "{} models listed in {:.0}s",
        models.len(),
        started.elapsed().as_secs_f64()
    );
    #[derive(Default)]
    struct Stats {
        ok: usize,
        meshes: usize,
        triangles: u64,
        joints: u64,
        textured: usize,
        errors: BTreeMap<String, Vec<String>>,
    }
    let mut stats: BTreeMap<u16, Stats> = BTreeMap::new();
    for (n, (path, kind)) in models.iter().enumerate() {
        if n > 0 && n % 2000 == 0 {
            eprintln!(
                "{n}/{} models, {:.0}s",
                models.len(),
                started.elapsed().as_secs_f64()
            );
        }
        let st = stats.entry(*kind).or_default();
        match provider.load(path) {
            Ok(m) => {
                st.ok += 1;
                st.meshes += m.meshes.len();
                st.triangles += m
                    .meshes
                    .iter()
                    .map(|x| x.indices.len() as u64 / 3)
                    .sum::<u64>();
                st.joints += m.skins.iter().map(|s| s.joints.len() as u64).sum::<u64>();
                st.textured += usize::from(m.materials.iter().any(|x| x.base_color.is_some()));
            }
            Err(err) => {
                // The innermost causes say what went wrong; the outermost is the path
                let mut chain = Vec::new();
                let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err.as_ref());
                while let Some(e) = cur {
                    chain.push(e.to_string());
                    cur = e.source();
                }
                let msg = chain
                    .into_iter()
                    .filter(|m| m != path)
                    .collect::<Vec<_>>()
                    .join(": ");
                let key: String = msg.group_key();
                st.errors.entry(key).or_default().push(path.clone());
            }
        }
    }
    println!(
        "{:.0}s, textures {}",
        started.elapsed().as_secs_f64(),
        if textures { "baked" } else { "skipped" }
    );
    for (kind, st) in &stats {
        let failed: usize = st.errors.values().map(Vec::len).sum();
        println!(
            "type {kind}: {}/{} load and validate, {failed} failed ({} meshes, {} triangles, {} joints{})",
            st.ok,
            st.ok + failed,
            st.meshes,
            st.triangles,
            st.joints,
            if textures { format!(", {} with a base colour texture", st.textured) } else { String::new() }
        );
        if !st.errors.is_empty() {
            println!("  models the reader does not handle, counted per message (N is a number):");
        }
        level_cmd::print_counted(&st.errors);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_join_keeps_entry_paths_inside_the_output_folder() {
        let out = Path::new("out");
        assert_eq!(
            safe_join(out, "/Lotus/A/b.png"),
            Some(out.join("Lotus/A/b.png"))
        );
        for evil in ["/../up", "/Lotus/../../up", "../x", "/a/../../x"] {
            assert!(safe_join(out, evil).is_none(), "{evil:?}");
        }
    }

    /// On Windows a drive prefix, a root and `\` are path syntax: every one of these would leave
    /// the output folder if it were joined as it is.
    #[cfg(windows)]
    #[test]
    fn safe_join_refuses_drive_prefixes_and_backslash_paths_on_windows() {
        let out = Path::new("out");
        for evil in [
            "C:x",
            "C:\\x",
            "/C:/x",
            "\\x",
            "/\\x",
            "a\\..\\..\\b",
            "\\\\server\\share\\x",
            "\\\\?\\C:\\x",
        ] {
            assert!(safe_join(out, evil).is_none(), "{evil:?}");
        }
        // A backslash between ordinary names is a separator there, and stays inside
        assert_eq!(safe_join(out, "/a\\b.png"), Some(out.join("a\\b.png")));
    }

    /// Elsewhere a backslash or a colon is part of a file name.
    #[cfg(unix)]
    #[test]
    fn safe_join_takes_backslashes_as_name_characters_on_unix() {
        let out = Path::new("out");
        let joined = safe_join(out, "/a\\..\\..\\b").unwrap();
        assert_eq!(joined.parent(), Some(out));
        assert_eq!(safe_join(out, "/C:x"), Some(out.join("C:x")));
    }

    #[test]
    fn sim_children_reads_entries_and_clears() {
        let text = "A=1\nAutoSimChildren={\n{\nLocalPosition={0,1,0}\nBoneName=GAME_C1_HEAD1\nType=X\n},\n{\nBoneName=\"\"\nType=Y\n}\n}\nB=2";
        let c = sim_children(text).unwrap();
        assert_eq!(c.len(), 2);
        assert!(c[0].contains(&("LocalPosition".into(), "{0,1,0}".into())));
        assert!(c[1].contains(&("Type".into(), "Y".into())));
        assert_eq!(sim_children("AutoSimChildren={}\n").unwrap().len(), 0);
        assert!(sim_children("A=1").is_none());
    }
}
