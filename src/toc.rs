//! Reader for `.toc` package indexes.
//!
//! Every package is a pair of files: `<Name>.toc` lists the entries and
//! `<Name>.cache` holds their data. The `.toc` layout (all little-endian):
//!
//! ```text
//! u32 magic        0x1867C64E
//! u32 version      20
//! entries          96 bytes each, until the end of the file:
//!   i64 offset       offset of the data in the .cache; -1 marks a directory
//!   i64 time         modification time (Windows FILETIME)
//!   i32 comp_len     size of the data in the .cache
//!   i32 len          size once decompressed (equal to comp_len when stored)
//!   i32 reserved
//!   i32 parent       index of the parent directory (0 = root)
//!   [u8; 64] name    NUL-padded
//! ```
//!
//! Directories are numbered in the order they appear, starting at 1 (0 is
//! the implicit root), so a full path is built by following `parent` back to
//! the root. Paths use `/` and start with one, e.g. `/Lotus/Interface/Foo.png`.
//!
//! A path can appear more than once (seven times in `H.Misc`, e.g.
//! `/Packages.bin`). The stale copies have a zero time, and usually come first;
//! but about a hundred paths per package have their stale copy last (B.Misc's
//! `TauIkkilyst/InactiveToActiveB_anim.fbx` among them, whose zero-time copy no
//! longer matches its header). So the live entry is the later one unless that
//! has a zero time and an earlier one does not. [`Toc::get`] returns the live
//! entry, and [`Toc::live_entries`] leaves the others out.

use std::collections::HashMap;

use anyhow::{ensure, Context, Result};

pub const MAGIC: u32 = 0x1867_C64E;
pub const VERSION: u32 = 20;
const HEADER_SIZE: usize = 8;
const ENTRY_SIZE: usize = 96;
/// Longest full path accepted: a resource cap, not a fact of the format (a name is at most 64 bytes, and
/// the format says nothing about how deep directories nest). Every directory keeps its full path, so a
/// chain of nested directories would otherwise take memory quadratic in the size of the file. The
/// readers of the other formats cap their path strings at the same length, and the longest path in the
/// author's install is 158 bytes. The README lists it among the limits.
const MAX_PATH_LEN: usize = 4096;

/// The most bytes of full paths, files and directories together, that a `.toc` of `len` bytes may
/// hold: a resource cap, not a fact of the format. Each entry can name a path of up to
/// [`MAX_PATH_LEN`] bytes, so without it a file could ask for about 85 times its size. Real paths are
/// shorter than the 96-byte entry that holds them (158 bytes at most in the author's install), so a
/// real `.toc` stays under twice its size.
fn path_budget(len: usize) -> usize {
    16 * len + (1 << 20)
}

pub struct Toc {
    /// Files in .toc order (directories are folded into the paths).
    pub entries: Vec<Entry>,
    /// Number of directories, not counting the root.
    pub dir_count: usize,
    by_path: HashMap<String, usize>,
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub path: String,
    pub offset: u64,
    pub time: i64,
    pub comp_len: u32,
    pub len: u32,
}

impl Entry {
    pub fn is_compressed(&self) -> bool {
        self.comp_len != self.len
    }
}

impl Toc {
    pub fn parse(raw: &[u8]) -> Result<Self> {
        ensure!(raw.len() >= HEADER_SIZE, "file too small for a .toc header");
        let magic = u32::from_le_bytes(raw[0..4].try_into().unwrap());
        ensure!(magic == MAGIC, "not a .toc file (magic {magic:#010x})");
        let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        ensure!(
            version == VERSION,
            "unsupported .toc version {version} (expected {VERSION})"
        );
        let body = &raw[HEADER_SIZE..];
        ensure!(
            body.len().is_multiple_of(ENTRY_SIZE),
            "trailing {} bytes after the last entry",
            body.len() % ENTRY_SIZE
        );

        // dirs[i] is the full path of directory i; the root is the empty string
        let mut dirs = vec![String::new()];
        let mut entries = Vec::new();
        let path_budget = path_budget(raw.len());
        let mut path_bytes = 0usize;
        for (i, e) in body.as_chunks::<ENTRY_SIZE>().0.iter().enumerate() {
            let i64_at = |o: usize| i64::from_le_bytes(e[o..o + 8].try_into().unwrap());
            let i32_at = |o: usize| i32::from_le_bytes(e[o..o + 4].try_into().unwrap());
            let (offset, time, comp_len, len, parent) =
                (i64_at(0), i64_at(8), i32_at(16), i32_at(20), i32_at(28));
            let name_raw = &e[32..];
            let name_len = name_raw
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_raw.len());
            let name = String::from_utf8_lossy(&name_raw[..name_len]);
            let parent_path = usize::try_from(parent)
                .ok()
                .and_then(|p| dirs.get(p))
                .with_context(|| {
                    format!("entry {i} ({name}) has unknown parent directory {parent}")
                })?;
            ensure!(
                parent_path.len() + 1 + name.len() <= MAX_PATH_LEN,
                "entry {i} ({name}) has a path over {MAX_PATH_LEN} bytes"
            );
            path_bytes += parent_path.len() + 1 + name.len();
            ensure!(
                path_bytes <= path_budget,
                "entry {i} ({name}): the full paths of the .toc pass {path_budget} bytes, the limit \
                 for a file of {} bytes (16 times its size plus 1 MiB)",
                raw.len()
            );
            let path = format!("{parent_path}/{name}");
            if offset < 0 {
                dirs.push(path);
                continue;
            }
            ensure!(
                comp_len >= 0 && len >= 0,
                "entry {i} ({path}) has a negative size"
            );
            entries.push(Entry {
                path,
                offset: offset as u64,
                time,
                comp_len: comp_len as u32,
                len: len as u32,
            });
        }
        let mut by_path: HashMap<String, usize> = HashMap::with_capacity(entries.len());
        for (i, e) in entries.iter().enumerate() {
            match by_path.get_mut(&e.path) {
                Some(live) if e.time == 0 && entries[*live].time != 0 => {}
                Some(live) => *live = i,
                None => {
                    by_path.insert(e.path.clone(), i);
                }
            }
        }
        Ok(Toc {
            entries,
            dir_count: dirs.len() - 1,
            by_path,
        })
    }

    pub fn get(&self, path: &str) -> Option<&Entry> {
        self.by_path.get(path).map(|&i| &self.entries[i])
    }

    /// Whether `entries[index]` is the live entry of its path, the one [`Toc::get`] returns.
    pub fn is_live(&self, index: usize) -> bool {
        self.entries
            .get(index)
            .is_some_and(|e| self.by_path.get(&e.path) == Some(&index))
    }

    /// The entries [`Toc::get`] can return, in .toc order: a path that appears more than once
    /// yields only its live entry (see the module notes).
    pub fn live_entries(&self) -> impl Iterator<Item = &Entry> {
        self.entries
            .iter()
            .enumerate()
            .filter(|&(i, _)| self.is_live(i))
            .map(|(_, e)| e)
    }
}

/// Matches a path against a glob: `?` is one character, `*` any run of
/// characters within one path segment and `**` any run including `/`.
///
/// The pattern is matched token by token over the set of path positions still reachable, so the time
/// is the pattern length times the path length however many wildcards the pattern has.
pub fn glob_match(pattern: &str, path: &str) -> bool {
    let (p, s) = (pattern.as_bytes(), path.as_bytes());
    // reach[j]: the pattern read so far can match s[..j]
    let mut reach = vec![false; s.len() + 1];
    reach[0] = true;
    let mut next = vec![false; s.len() + 1];
    let mut i = 0;
    while i < p.len() {
        next.fill(false);
        match p[i] {
            b'*' if p.get(i + 1) == Some(&b'*') => {
                i += 2;
                let mut any = false;
                for (n, &r) in next.iter_mut().zip(&reach) {
                    any |= r;
                    *n = any;
                }
            }
            b'*' => {
                i += 1;
                // Positions reachable from an earlier one without stepping over a `/`
                let mut any = false;
                for j in 0..=s.len() {
                    any |= reach[j];
                    next[j] = any;
                    if s.get(j) == Some(&b'/') {
                        any = false;
                    }
                }
            }
            c => {
                i += 1;
                for j in 0..s.len() {
                    next[j + 1] = reach[j] && if c == b'?' { s[j] != b'/' } else { s[j] == c };
                }
            }
        }
        std::mem::swap(&mut reach, &mut next);
    }
    reach[s.len()]
}

/// Whether `path` matches an animation filter: `|` separates alternatives; each one is a
/// substring of the path, or, when it has `*` or `?`, a glob over the end of the path (the start is
/// free, so `Tenno/Movement/**` and `/Tenno/Movement/**` both match
/// `/Lotus/Animations/Tenno/Movement/...`). For a plain substring, `Tenno/Movement/` and
/// `/Tenno/Movement/` select the same clips of the game, since every folder name starts after a `/`.
pub fn clip_filter_matches(filter: &str, path: &str) -> bool {
    filter.split('|').any(|f| {
        if f.contains(['*', '?']) {
            let anchored = if f.starts_with("**") {
                f.to_string()
            } else if f.starts_with('/') {
                format!("**{f}")
            } else {
                format!("**/{f}")
            };
            glob_match(&anchored, path)
        } else {
            path.contains(f)
        }
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// One 96-byte .toc entry.
    pub fn entry(offset: i64, comp_len: i32, len: i32, parent: i32, name: &str) -> Vec<u8> {
        entry_at(offset, 1234, comp_len, len, parent, name)
    }

    pub fn entry_at(offset: i64, time: i64, comp_len: i32, len: i32, parent: i32, name: &str) -> Vec<u8> {
        let mut e = Vec::with_capacity(ENTRY_SIZE);
        e.extend(offset.to_le_bytes());
        e.extend(time.to_le_bytes());
        e.extend(comp_len.to_le_bytes());
        e.extend(len.to_le_bytes());
        e.extend(0i32.to_le_bytes());
        e.extend(parent.to_le_bytes());
        e.extend(name.as_bytes());
        e.resize(ENTRY_SIZE, 0);
        e
    }

    pub fn toc(entries: &[Vec<u8>]) -> Vec<u8> {
        let mut raw = Vec::new();
        raw.extend(MAGIC.to_le_bytes());
        raw.extend(VERSION.to_le_bytes());
        for e in entries {
            raw.extend(e);
        }
        raw
    }

    #[test]
    fn builds_full_paths() {
        let raw = toc(&[
            entry(-1, 0, 0, 0, "Lotus"),
            entry(0, 10, 10, 1, "a.txt"),
            entry(-1, 0, 0, 1, "Interface"),
            entry(10, 5, 20, 2, "b.png"),
            entry(15, 3, 3, 0, "top"),
        ]);
        let toc = Toc::parse(&raw).unwrap();
        assert_eq!(toc.dir_count, 2);
        let paths: Vec<_> = toc.entries.iter().map(|e| e.path.as_str()).collect();
        assert_eq!(paths, ["/Lotus/a.txt", "/Lotus/Interface/b.png", "/top"]);
        let b = toc.get("/Lotus/Interface/b.png").unwrap();
        assert_eq!((b.offset, b.comp_len, b.len, b.time), (10, 5, 20, 1234));
        assert!(b.is_compressed());
        assert!(!toc.get("/top").unwrap().is_compressed());
    }

    #[test]
    fn a_duplicated_path_has_one_live_entry_the_later_one() {
        let raw = toc(&[
            entry(-1, 0, 0, 0, "Lotus"),
            entry(0, 4, 4, 1, "a.txt"),
            entry(4, 2, 2, 0, "top"),
            entry(6, 8, 8, 1, "a.txt"),
        ]);
        let toc = Toc::parse(&raw).unwrap();
        assert_eq!(toc.entries.len(), 3);
        assert_eq!(toc.get("/Lotus/a.txt").unwrap().offset, 6);
        let live: Vec<_> = toc
            .live_entries()
            .map(|e| (e.path.as_str(), e.offset))
            .collect();
        assert_eq!(live, [("/top", 4), ("/Lotus/a.txt", 6)]);
        assert_eq!(
            (0..3).map(|i| toc.is_live(i)).collect::<Vec<_>>(),
            [false, true, true]
        );
    }

    #[test]
    fn a_stale_copy_with_zero_time_is_not_live_even_when_later() {
        let raw = toc(&[
            entry(-1, 0, 0, 0, "Lotus"),
            entry_at(0, 0, 4, 4, 1, "a.txt"),
            entry_at(4, 99, 4, 4, 1, "a.txt"),
            entry_at(8, 0, 4, 4, 1, "a.txt"),
        ]);
        let toc = Toc::parse(&raw).unwrap();
        assert_eq!(toc.get("/Lotus/a.txt").unwrap().offset, 4);
        assert_eq!((0..3).map(|i| toc.is_live(i)).collect::<Vec<_>>(), [false, true, false]);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(Toc::parse(&[0; 4]).is_err());
        let mut raw = toc(&[]);
        raw[0] ^= 1;
        assert!(Toc::parse(&raw).is_err());
        // parent 5 does not exist
        assert!(Toc::parse(&toc(&[entry(0, 1, 1, 5, "x")])).is_err());
        // truncated entry
        let mut raw = toc(&[entry(0, 1, 1, 0, "x")]);
        raw.pop();
        assert!(Toc::parse(&raw).is_err());
    }

    #[test]
    fn globs() {
        assert!(glob_match("/Lotus/*.png", "/Lotus/a.png"));
        assert!(!glob_match("/Lotus/*.png", "/Lotus/x/a.png"));
        assert!(glob_match("/Lotus/**.png", "/Lotus/x/a.png"));
        assert!(glob_match("/Lotus/**/a.png", "/Lotus/x/y/a.png"));
        assert!(glob_match("/a?c", "/abc"));
        assert!(!glob_match("/a?c", "/a/c"));
        assert!(glob_match("/exact", "/exact"));
        // the start of an animation filter is free; `|` separates alternatives
        let clip = "/Lotus/Animations/Tenno/Movement/Sword/JogForward_anim.fbx";
        assert!(clip_filter_matches("Tenno/Movement/Sword/", clip));
        assert!(clip_filter_matches("/Tenno/Movement/Sword/", clip));
        assert!(clip_filter_matches("Tenno/Movement/*/Jog*_anim.fbx", clip));
        assert!(clip_filter_matches("/Tenno/Movement/**_anim.fbx", clip));
        assert!(clip_filter_matches("/Bow/|/Sword/", clip));
        assert!(!clip_filter_matches("Tenno/Movement/Bow/", clip));
        assert!(!clip_filter_matches("/Tenno/Movement/*_anim.fbx", clip));
        // a single leading `*` is anchored like any other start; only `**` is kept as it is
        assert!(clip_filter_matches("*Forward_anim.fbx", clip));
        assert!(clip_filter_matches("*_anim.fbx", clip));
        assert!(clip_filter_matches("**/JogForward_anim.fbx", clip));
        assert!(!clip_filter_matches("*Backward_anim.fbx", clip));
        assert!(!glob_match("/exact", "/exactly"));
    }
}
