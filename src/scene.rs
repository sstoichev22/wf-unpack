//! A [`Model`] converted to a right-handed, y-up space with flat vertex
//! arrays, ready for glTF or a renderer. Both the glTF writer and the viewer
//! use it, so they agree on the handedness conversion.
//!
//! The game's space is left-handed; negating x makes it right-handed and
//! keeps characters facing +z (glTF's front). Mirroring also flips triangle
//! winding (two corners of each triangle are swapped), bone translations
//! (x), bone rotations (the quaternion's y and z) and the inverse bind
//! matrices (S * M * S with S = diag(-1, 1, 1)).

use anyhow::Result;

use crate::model::Model;

pub struct Primitive {
    /// Index of the model mesh (and of its material).
    pub mesh: usize,
    pub indices: Vec<u32>,
}

pub struct SceneBone {
    pub name: String,
    pub parent: Option<usize>,
    pub translation: [f32; 3],
    /// Quaternion (x, y, z, w).
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

pub struct SceneSkin {
    pub bones: Vec<SceneBone>,
    /// Bone index of each joint; vertex joint indices point into this list.
    pub joints: Vec<usize>,
    /// Inverse bind matrix per joint, row-major.
    pub inverse_binds: Vec<[[f32; 4]; 4]>,
}

pub struct Scene {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    /// xyz and the bitangent sign, as glTF's TANGENT expects.
    pub tangents: Vec<[f32; 4]>,
    pub uv0: Vec<[f32; 2]>,
    pub uv1: Vec<[f32; 2]>,
    /// Joints and weights, empty for static models.
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    /// Per-vertex colour (see [`crate::model::Vertex::color`]); may be empty.
    pub colors: Vec<[u8; 4]>,
    pub primitives: Vec<Primitive>,
    pub skin: Option<SceneSkin>,
    pub bounds: ([f32; 3], [f32; 3]),
}

impl Scene {
    pub fn triangles(&self) -> usize {
        self.primitives.iter().map(|p| p.indices.len() / 3).sum()
    }

    /// Appends `child`'s geometry rigidly bound to the bone named `bone` (an entity's
    /// `AutoSimChildren` attachment), placed by `pos`/`rot`/`scale` given in the game's
    /// space and mirrored here like the rest of the scene. The child's primitive materials
    /// are numbered from `material_base`. Returns false when there is no such bone.
    pub fn attach(
        &mut self,
        child: &Scene,
        bone: &str,
        pos: [f32; 3],
        rot: [f32; 4],
        scale: f32,
        material_base: usize,
    ) -> bool {
        let Some(skin) = self.skin.as_mut() else {
            return false;
        };
        let Some(b) = skin.bones.iter().position(|x| x.name == bone) else {
            return false;
        };
        let local = (
            [-pos[0], pos[1], pos[2]],
            [rot[0], -rot[1], -rot[2], rot[3]],
            scale,
        );
        let (t, q, s) = compose(bone_world(skin, b), local);
        let joint = match skin.joints.iter().position(|&j| j == b) {
            Some(j) => j,
            None => {
                // A bone no vertex used yet becomes a joint; its inverse bind undoes its rest pose
                let qi = [-q[0], -q[1], -q[2], q[3]];
                let ti = rotate(qi, t).map(|c| -c / s);
                skin.inverse_binds.push(
                    crate::level::Transform {
                        translation: ti,
                        rotation: qi,
                        scale: [1.0 / s; 3],
                    }
                    .matrix(),
                );
                skin.joints.push(b);
                skin.joints.len() - 1
            }
        };
        self.append(
            child,
            (t, q, s),
            &|_| ([joint as u16, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
            material_base,
        );
        true
    }

    /// Merges `child`, a skinned part authored on this scene's skeleton (a head, a helmet), keeping
    /// its weights: each of its bones maps to the bone of this skeleton with the same name, or to
    /// its nearest ancestor that has one. False when no bone maps or either scene is not skinned.
    pub fn attach_skinned(&mut self, child: &Scene, material_base: usize) -> bool {
        let (Some(skin), Some(cs)) = (self.skin.as_mut(), child.skin.as_ref()) else {
            return false;
        };
        let mut map = Vec::with_capacity(cs.joints.len());
        for (k, &cb) in cs.joints.iter().enumerate() {
            let mut b = Some(cb);
            let found = loop {
                let Some(i) = b else { break None };
                if let Some(pb) = skin.bones.iter().position(|x| x.name == cs.bones[i].name) {
                    break Some((pb, i == cb));
                }
                b = cs.bones[i].parent;
            };
            let Some((pb, exact)) = found else {
                return false;
            };
            let j = match skin.joints.iter().position(|&j| j == pb) {
                Some(j) => j,
                None => {
                    // An exact match brings the child's own inverse bind; an ancestor's is not known here
                    if !exact {
                        return false;
                    }
                    skin.inverse_binds.push(cs.inverse_binds[k]);
                    skin.joints.push(pb);
                    skin.joints.len() - 1
                }
            };
            map.push(j as u16);
        }
        let (cj, cw) = (&child.joints, &child.weights);
        self.append(
            child,
            ([0.0; 3], [0.0, 0.0, 0.0, 1.0], 1.0),
            &|i| {
                (
                    cj[i].map(|j| map.get(j as usize).copied().unwrap_or(0)),
                    cw[i],
                )
            },
            material_base,
        );
        true
    }

    /// Appends `child`'s vertices placed by `(t, q, s)` with the joints and weights `skin_of` gives.
    fn append(
        &mut self,
        child: &Scene,
        (t, q, s): Trs,
        skin_of: &dyn Fn(usize) -> ([u16; 4], [f32; 4]),
        material_base: usize,
    ) {
        let base = self.positions.len();
        // Only the attributes the scene already carries for every vertex are extended
        if !child.colors.is_empty() {
            self.colors.resize(base, [0; 4]);
        }
        let colors = self.colors.len() == base && !(self.colors.is_empty() && child.colors.is_empty());
        let (normals, tangents, uv0, uv1) = (
            self.normals.len() == base,
            self.tangents.len() == base,
            self.uv0.len() == base,
            self.uv1.len() == base,
        );
        for (i, p) in child.positions.iter().enumerate() {
            let w = rotate(q, p.map(|c| c * s));
            let w = [w[0] + t[0], w[1] + t[1], w[2] + t[2]];
            for (k, c) in w.into_iter().enumerate() {
                self.bounds.0[k] = self.bounds.0[k].min(c);
                self.bounds.1[k] = self.bounds.1[k].max(c);
            }
            self.positions.push(w);
            if normals {
                let n = child.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                self.normals.push(rotate(q, n));
            }
            if tangents {
                let g = child
                    .tangents
                    .get(i)
                    .copied()
                    .unwrap_or([1.0, 0.0, 0.0, 1.0]);
                let r = rotate(q, [g[0], g[1], g[2]]);
                self.tangents.push([r[0], r[1], r[2], g[3]]);
            }
            if uv0 {
                self.uv0.push(child.uv0.get(i).copied().unwrap_or_default());
            }
            if uv1 {
                self.uv1.push(child.uv1.get(i).copied().unwrap_or_default());
            }
            if colors {
                self.colors.push(child.colors.get(i).copied().unwrap_or_default());
            }
            let (j, w) = skin_of(i);
            self.joints.push(j);
            self.weights.push(w);
        }
        for p in &child.primitives {
            self.primitives.push(Primitive {
                mesh: p.mesh + material_base,
                indices: p.indices.iter().map(|i| i + base as u32).collect(),
            });
        }
    }
}

/// A rest-pose transform as (translation, rotation, uniform scale).
type Trs = ([f32; 3], [f32; 4], f32);

/// Rotates `v` by the unit quaternion `q` (x, y, z, w).
fn rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let [x, y, z, w] = q;
    let t = [
        2.0 * (y * v[2] - z * v[1]),
        2.0 * (z * v[0] - x * v[2]),
        2.0 * (x * v[1] - y * v[0]),
    ];
    [
        v[0] + w * t[0] + (y * t[2] - z * t[1]),
        v[1] + w * t[1] + (z * t[0] - x * t[2]),
        v[2] + w * t[2] + (x * t[1] - y * t[0]),
    ]
}

/// `parent` then `local`, i.e. `local` expressed in `parent`'s space.
fn compose(parent: Trs, local: Trs) -> Trs {
    let (pt, pq, ps) = parent;
    let r = rotate(pq, local.0.map(|c| c * ps));
    (
        [pt[0] + r[0], pt[1] + r[1], pt[2] + r[2]],
        crate::level::mul(pq, local.1),
        ps * local.2,
    )
}

// shortcut: takes a bone's x scale as uniform; upgrade if a skeleton ever scales bones unevenly
fn bone_world(skin: &SceneSkin, bone: usize) -> Trs {
    let b = &skin.bones[bone];
    let local = (b.translation, b.rotation, b.scale[0]);
    match b.parent {
        Some(p) => compose(bone_world(skin, p), local),
        None => local,
    }
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len < 1e-6 {
        [0.0, 1.0, 0.0]
    } else {
        v.map(|c| c / len)
    }
}

/// Converts `model` at `lod`; `mirror_x` turns the game's left-handed space
/// into a right-handed one (always wanted except for debugging).
pub fn prepare(model: &Model, lod: usize, mirror_x: bool) -> Result<Scene> {
    let mx = if mirror_x { -1.0 } else { 1.0 };
    let v = &model.vertices;
    let positions: Vec<[f32; 3]> = v
        .iter()
        .map(|v| [v.position[0] * mx, v.position[1], v.position[2]])
        .collect();
    let normals = v
        .iter()
        .map(|v| normalize([v.normal[0] * mx, v.normal[1], v.normal[2]]))
        .collect();
    // glTF's bitangent is cross(normal, tangent) * w and must point to the top
    // of the texture (decreasing v). As stored, cross(normal, tangent) * w
    // points the other way; the mirror reverses the cross product, which puts
    // it right. Checked against the UV derivatives of every triangle.
    let tangents = v
        .iter()
        .map(|v| {
            let [x, y, z] = normalize([v.tangent[0] * mx, v.tangent[1], v.tangent[2]]);
            [
                x,
                y,
                z,
                if mirror_x {
                    v.tangent[3]
                } else {
                    -v.tangent[3]
                },
            ]
        })
        .collect();
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in &positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }

    let mut primitives = Vec::new();
    for mesh in 0..model.header.meshes.len() {
        let mut indices = model.lod_indices(mesh, lod)?.to_vec();
        if indices.is_empty() {
            continue;
        }
        if mirror_x {
            // Mirroring flips the winding; swap two corners to keep faces pointing out
            for t in indices.as_chunks_mut::<3>().0 {
                t.swap(1, 2);
            }
        }
        primitives.push(Primitive { mesh, indices });
    }

    let skin = model.skeleton.as_ref().map(|sk| {
        let locals = sk.bind_pose_locals();
        let bones = sk
            .bones
            .iter()
            .zip(locals)
            .map(|(b, (t, [x, y, z, w], scale))| SceneBone {
                name: b.name.clone(),
                parent: b.parent,
                translation: [t[0] * mx, t[1], t[2]],
                // Reflecting x maps the quaternion (x, y, z, w) to (x, -y, -z, w)
                rotation: [x, y * mx, z * mx, w],
                scale,
            })
            .collect();
        let inverse_binds = sk
            .inverse_binds
            .iter()
            .map(|m| {
                let sign = |r: usize, c: usize| if (r == 0) != (c == 0) { mx } else { 1.0 };
                std::array::from_fn(|r| {
                    std::array::from_fn(|c| {
                        if r == 3 {
                            if c == 3 {
                                1.0
                            } else {
                                0.0
                            }
                        } else {
                            m[r * 4 + c] * sign(r, c)
                        }
                    })
                })
            })
            .collect();
        SceneSkin {
            bones,
            joints: sk.joints.clone(),
            inverse_binds,
        }
    });
    let skinned = skin.is_some();

    Ok(Scene {
        positions,
        normals,
        tangents,
        uv0: v.iter().map(|v| v.uv0).collect(),
        uv1: v.iter().map(|v| v.uv1).collect(),
        colors: v.iter().map(|v| v.color).collect(),
        joints: if skinned {
            v.iter().map(|v| v.joints).collect()
        } else {
            Vec::new()
        },
        weights: if skinned {
            v.iter().map(|v| v.weights).collect()
        } else {
            Vec::new()
        },
        primitives,
        skin,
        bounds: (lo, hi),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(bones: &[(&str, Option<usize>, [f32; 3])], positions: Vec<[f32; 3]>) -> Scene {
        let n = positions.len();
        Scene {
            positions,
            normals: Vec::new(),
            tangents: Vec::new(),
            uv0: Vec::new(),
            uv1: Vec::new(),
            colors: Vec::new(),
            joints: vec![[0; 4]; n],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; n],
            primitives: vec![Primitive {
                mesh: 0,
                indices: vec![0; n],
            }],
            skin: Some(SceneSkin {
                bones: bones
                    .iter()
                    .map(|&(name, parent, translation)| SceneBone {
                        name: name.into(),
                        parent,
                        translation,
                        rotation: [0.0, 0.0, 0.0, 1.0],
                        scale: [1.0; 3],
                    })
                    .collect(),
                joints: vec![0],
                inverse_binds: vec![[
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]],
            }),
            bounds: ([0.0; 3], [0.0; 3]),
        }
    }

    #[test]
    fn attach_places_child_at_bone_and_adds_joint() {
        let mut s = scene(
            &[("ROOT", None, [0.0; 3]), ("HEAD", Some(0), [0.0, 2.0, 0.0])],
            vec![[0.0; 3]],
        );
        let child = scene(&[], vec![[1.0, 0.0, 0.0]]);
        assert!(s.attach(
            &child,
            "HEAD",
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            2.0,
            3
        ));
        // Mirrored local offset (+1 on x) plus the scaled child vertex (2 on x), above the head bone
        let p = s.positions[1];
        assert!(
            (p[0] - 3.0).abs() < 1e-5 && (p[1] - 2.0).abs() < 1e-5,
            "{p:?}"
        );
        assert_eq!(s.joints[1][0], 1);
        assert_eq!(s.skin.as_ref().unwrap().joints, vec![0, 1]);
        assert_eq!(s.primitives[1].mesh, 3);
        assert_eq!(s.primitives[1].indices, vec![1]);
        assert!(!s.attach(&child, "MISSING", [0.0; 3], [0.0, 0.0, 0.0, 1.0], 1.0, 0));
    }

    #[test]
    fn attach_skinned_maps_bones_by_name() {
        let mut s = scene(
            &[("ROOT", None, [0.0; 3]), ("HEAD", Some(0), [0.0, 2.0, 0.0])],
            vec![[0.0; 3]],
        );
        let mut child = scene(
            &[("HEAD", None, [0.0; 3]), ("CLOTH", Some(0), [0.0; 3])],
            vec![[5.0, 0.0, 0.0]],
        );
        child.skin.as_mut().unwrap().joints = vec![1];
        assert!(!s.attach_skinned(&child, 1));
        // CLOTH is not in the parent: its vertices ride HEAD, whose inverse bind is unknown here
        // because HEAD is not yet a joint, so the merge is refused
        assert_eq!(s.positions.len(), 1);
        child.skin.as_mut().unwrap().joints = vec![0];
        assert!(s.attach_skinned(&child, 1));
        assert_eq!(s.positions[1], [5.0, 0.0, 0.0]);
        assert_eq!(s.joints[1][0], 1);
    }
}
