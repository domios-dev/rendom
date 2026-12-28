//! The unshown motion into the cut keeps every limb in its parent space.

use super::*;

struct Link {
    joint: usize,
    parent: Option<usize>,
    inverse_bind: BoneMatrix,
    rest: BoneMatrix,
    target: BoneMatrix,
}

pub(super) struct Lead {
    links: Vec<Link>,
    world: Vec<BoneMatrix>,
}

impl Lead {
    pub(super) fn new(
        skeleton: &Skeleton,
        rest: &[BoneMatrix],
        target: &[BoneMatrix],
    ) -> Result<Self, Error> {
        let n = skeleton.joints.len();
        let mut joint_of = vec![None; skeleton.nodes.len()];
        for (i, joint) in skeleton.joints.iter().enumerate() {
            joint_of[joint.node as usize] = Some(i);
        }
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by_key(|&i| skeleton.joints[i].node);
        let worlds = |pose: &[BoneMatrix]| {
            skeleton
                .joints
                .iter()
                .zip(pose)
                .map(|(j, b)| {
                    let bind = inverse(&j.inverse_bind).ok_or_else(|| {
                        error(format!("sheet lead-in has a singular bind at {}", j.name))
                    })?;
                    Ok(mul_bone(b, &bind))
                })
                .collect::<Result<Vec<_>, Error>>()
        };
        let rest = worlds(rest)?;
        let target = worlds(target)?;
        let links = order
            .into_iter()
            .map(|joint| {
                let j = &skeleton.joints[joint];
                let mut node = skeleton.nodes[j.node as usize].parent;
                let parent = loop {
                    let Some(i) = node else { break None };
                    if let Some(parent) = joint_of[i as usize] {
                        break Some(parent);
                    }
                    node = skeleton.nodes[i as usize].parent;
                };
                let local = |pose: &[BoneMatrix]| {
                    if let Some(parent) = parent {
                        let p = inverse(&pose[parent]).ok_or_else(|| {
                            error(format!(
                                "sheet lead-in has a singular parent transform at {}",
                                j.name
                            ))
                        })?;
                        Ok(mul_bone(&p, &pose[joint]))
                    } else {
                        Ok(pose[joint])
                    }
                };
                Ok(Link {
                    joint,
                    parent,
                    inverse_bind: j.inverse_bind,
                    rest: local(&rest)?,
                    target: local(&target)?,
                })
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self {
            links,
            world: vec![IDENTITY_BONE; n],
        })
    }

    pub(super) fn write(&mut self, amount: f32, bones: &mut [BoneMatrix]) {
        for link in &self.links {
            let local = transition(&link.rest, &link.target, amount);
            let world = link
                .parent
                .map_or(local, |p| mul_bone(&self.world[p], &local));
            self.world[link.joint] = world;
            bones[link.joint] = mul_bone(&world, &link.inverse_bind);
        }
    }
}

fn inverse(b: &BoneMatrix) -> Option<BoneMatrix> {
    let into = |row: [f32; 4]| [row[0], row[1], row[2]];
    let [a, b0, c] = b.map(into);
    let columns = [cross(b0, c), cross(c, a), cross(a, b0)];
    let determinant = dot(a, columns[0]);
    if determinant.abs() < 1e-10 {
        return None;
    }
    let move_by = b.map(|row| row[3]);
    Some(std::array::from_fn(|i| {
        let row = columns.map(|column| column[i] / determinant);
        [row[0], row[1], row[2], -dot(row, move_by)]
    }))
}

fn transition(rest: &BoneMatrix, end: &BoneMatrix, amount: f32) -> BoneMatrix {
    let decompose = |m: &BoneMatrix| {
        let axes: [Vec3; 3] = std::array::from_fn(|i| m.map(|row| row[i]));
        let mut sizes = axes.map(|a| dot(a, a).sqrt().max(1e-8));
        if dot(axes[0], cross(axes[1], axes[2])) < 0.0 {
            sizes[0] = -sizes[0];
        }
        let rotation: BoneMatrix = std::array::from_fn(|i| {
            [
                m[i][0] / sizes[0],
                m[i][1] / sizes[1],
                m[i][2] / sizes[2],
                0.0,
            ]
        });
        (bone_rotation(&rotation), sizes)
    };
    let (a, asize) = decompose(rest);
    let (b, bsize) = decompose(end);
    let turn = slerp(a, b, amount);
    let length = add(asize, scale(sub(bsize, asize), amount));
    let columns = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|basis| rotate(turn, basis));
    std::array::from_fn(|i| {
        [
            columns[0][i] * length[0],
            columns[1][i] * length[1],
            columns[2][i] * length[2],
            rest[i][3] + (end[i][3] - rest[i][3]) * amount,
        ]
    })
}
