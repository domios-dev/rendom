use rendom_gpu::Result;
use rendom_gpu::backend::{Command, GraphBackend, Use};
use std::collections::HashMap;

const USES: [Use; 15] = [
    Use::Upload,
    Use::BuildInput,
    Use::BuildOutput,
    Use::ShaderRead,
    Use::ShaderWrite,
    Use::Color,
    Use::Depth,
    Use::Index,
    Use::Indirect,
    Use::CopyFrom,
    Use::CopyTo,
    Use::ShaderUpdate,
    Use::ColorLoad,
    Use::DepthLoad,
    Use::BuildUpdate,
];

fn bit(use_: Use) -> u16 {
    1 << use_ as u8
}

#[derive(Clone, Copy, Default)]
struct Access {
    writer: Option<Use>,
    visible_to: u16,
    readers: u16,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    access: Access,
    list: u64,
}

/// One history for each physical allocation, including temporary slots reused by
/// another graph resource. The weak lifetime keeps stale handles out of the map
/// without holding the allocation or interfering with the readback pool.
pub(crate) struct History<B: GraphBackend> {
    allocations: HashMap<usize, (B::AllocationLife, usize)>,
    entries: Vec<Entry>,
    vacant: Vec<usize>,
    before_list: Vec<(usize, Access)>,
    list: u64,
}

impl<B: GraphBackend> History<B> {
    pub fn new() -> Self {
        Self {
            allocations: HashMap::new(),
            entries: Vec::new(),
            vacant: Vec::new(),
            before_list: Vec::new(),
            list: 1,
        }
    }

    pub fn collect(&mut self, gpu: &B) {
        self.allocations.retain(|_, (life, index)| {
            if gpu.allocation_alive(life) {
                true
            } else {
                self.vacant.push(*index);
                false
            }
        });
    }

    pub fn locate(&mut self, gpu: &B, resource: &B::Raw) -> usize {
        let (_, index) = self.allocations.entry(B::identity(resource)).or_insert_with(|| {
            let index = if let Some(index) = self.vacant.pop() {
                self.entries[index] = Entry::default();
                index
            } else {
                self.entries.push(Entry::default());
                self.entries.len() - 1
            };
            (gpu.allocation_life(resource), index)
        });
        *index
    }

    pub fn before(
        &self,
        gpu: &B,
        encoder: &mut B::Encoder,
        index: usize,
        resource: &B::Raw,
        next: Use,
        writes: bool,
    ) -> Result<()> {
        let current = self.entries[index].access;
        let mut dependencies = if writes { current.readers } else { 0 };
        if let Some(writer) = current.writer {
            if current.visible_to & bit(next) == 0 {
                dependencies |= bit(writer);
            }
        }
        while dependencies != 0 {
            let from = USES[dependencies.trailing_zeros() as usize];
            gpu.record(encoder, Command::Wait { on: resource, from, to: next })?;
            dependencies &= dependencies - 1;
        }
        Ok(())
    }

    /// Only successful recording changes the pending history.
    pub fn after(&mut self, index: usize, next: Use, writes: bool) {
        let entry = &mut self.entries[index];
        if entry.list != self.list {
            self.before_list.push((index, entry.access));
            entry.list = self.list;
        }
        if writes {
            entry.access = Access { writer: Some(next), ..Access::default() };
        } else {
            entry.access.visible_to |= bit(next);
            entry.access.readers |= bit(next);
        }
    }

    pub fn submitted(&mut self, success: bool) {
        if success {
            self.before_list.clear();
        } else {
            for (index, access) in self.before_list.drain(..) {
                self.entries[index].access = access;
            }
        }
        self.list += 1;
    }
}
