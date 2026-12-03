//! Memory as the GPU's command path sees it.
//!
//! Memory is a byte-addressed memory that the engines read and write: the CPU's (guest) memory, or a
//! GPU address space seen through it. Both of siicl's CPU backends map guest memory from host memory,
//! so the layer can hand this crate host pointers; the tests use plain buffers.
//!
//! GpuMemory records what the game has made GPU-accessible and where it is mapped in each GPU
//! address space. The game asks a system service to create GPU-accessible memory, which names a range
//! of its (CPU) memory by a handle, and to map pages of a handle at GPU addresses of an address space;
//! a new mapping replaces what was mapped there, as a new entry in the GPU's page tables does. The GPU
//! reads and writes through these mappings, so siicl translates each GPU address to the CPU address it
//! maps to and reads the CPU's memory there.

use std::collections::{BTreeMap, HashMap};

/// A byte-addressed memory. Each call reads or writes all of the bytes, or returns false when any of
/// them is not mapped.
pub trait Memory {
    fn read(&mut self, address: u64, out: &mut [u8]) -> bool;
    fn write(&mut self, address: u64, data: &[u8]) -> bool;
}

impl<M: Memory + ?Sized> Memory for &mut M {
    fn read(&mut self, address: u64, out: &mut [u8]) -> bool {
        (**self).read(address, out)
    }

    fn write(&mut self, address: u64, data: &[u8]) -> bool {
        (**self).write(address, data)
    }
}

/// One mapping of a GPU address space: size bytes of a handle's memory from offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapping {
    pub size: u64,
    pub handle: u32,
    pub offset: u64,
}

/// What the game has made GPU-accessible, and where it is mapped in each GPU address space.
#[derive(Debug)]
pub struct GpuMemory {
    /// Handle -> (CPU address, size).
    pub handles: HashMap<u32, (u64, u64)>,
    pub next_handle: u32,
    /// Space -> GPU address -> mapping. The mappings of a space never overlap, so the one that holds
    /// an address is the last that starts at or before it.
    pub mappings: BTreeMap<u32, BTreeMap<u64, Mapping>>,
}

impl Default for GpuMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuMemory {
    pub fn new() -> GpuMemory {
        GpuMemory {
            handles: HashMap::new(),
            next_handle: 1,
            mappings: BTreeMap::new(),
        }
    }

    /// Names size bytes of CPU memory at address by a new handle.
    pub fn create(&mut self, address: u64, size: u64) -> u32 {
        let handle = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1);
        self.handles.insert(handle, (address, size));
        handle
    }

    pub fn destroy(&mut self, handle: u32) {
        self.handles.remove(&handle);
    }

    /// Maps size bytes at a GPU address to the memory of a handle from offset. It replaces what was
    /// mapped there, as a new entry in the GPU's page tables does.
    pub fn map(&mut self, space: u32, gpu_address: u64, size: u64, handle: u32, offset: u64) {
        self.unmap(space, gpu_address, size);
        let mapping = Mapping {
            size,
            handle,
            offset,
        };
        self.mappings
            .entry(space)
            .or_default()
            .insert(gpu_address, mapping);
    }

    /// Unmaps a range of GPU addresses, keeping the parts of mappings outside it.
    pub fn unmap(&mut self, space: u32, gpu_address: u64, size: u64) {
        let Some(mappings) = self.mappings.get_mut(&space) else {
            return;
        };
        let end = gpu_address.saturating_add(size);
        // The mappings that overlap the range: the last that starts at or before it, and those inside it.
        let first = mappings
            .range(..=gpu_address)
            .next_back()
            .map_or(0, |(&start, _)| start);
        let overlapping: Vec<u64> = mappings
            .range(first..end)
            .filter(|&(&start, m)| start < end && start.saturating_add(m.size) > gpu_address)
            .map(|(&start, _)| start)
            .collect();
        for start in overlapping {
            let m = mappings.remove(&start).unwrap();
            let mapping_end = start.saturating_add(m.size);
            if start < gpu_address {
                let left = Mapping {
                    size: gpu_address - start,
                    ..m
                };
                mappings.insert(start, left);
            }
            if mapping_end > end {
                let right = Mapping {
                    size: mapping_end - end,
                    offset: m.offset.wrapping_add(end - start),
                    ..m
                };
                mappings.insert(end, right);
            }
        }
    }

    /// The CPU address a GPU address maps to.
    pub fn cpu_address(&self, space: u32, gpu_address: u64) -> Option<u64> {
        self.extent(space, gpu_address).map(|(address, _)| address)
    }

    /// The CPU address of a GPU address and the bytes its mapping covers from there.
    pub fn extent(&self, space: u32, gpu_address: u64) -> Option<(u64, u64)> {
        let (&start, m) = self
            .mappings
            .get(&space)?
            .range(..=gpu_address)
            .next_back()?;
        if gpu_address >= start.saturating_add(m.size) {
            return None;
        }
        let &(base, _) = self.handles.get(&m.handle)?;
        let address = base
            .wrapping_add(m.offset)
            .wrapping_add(gpu_address - start);
        Some((address, start + m.size - gpu_address))
    }

    /// The space a GPU address is read in when none is given: the first that maps it. siicl does not
    /// yet know which space an nvhost-as-gpu address space is.
    pub fn space_of(&self, gpu_address: u64) -> Option<u32> {
        self.mappings
            .keys()
            .copied()
            .find(|&space| self.extent(space, gpu_address).is_some())
    }

    /// Reads the bytes at a GPU address through the CPU's memory; false if any of them is not mapped.
    pub fn read(
        &self,
        cpu: &mut (impl Memory + ?Sized),
        gpu_address: u64,
        out: &mut [u8],
        space: Option<u32>,
    ) -> bool {
        let Some(space) = space.or_else(|| self.space_of(gpu_address)) else {
            return false;
        };
        let mut done = 0;
        while done < out.len() {
            let Some((address, available)) =
                self.extent(space, gpu_address.wrapping_add(done as u64))
            else {
                return false;
            };
            let n = (available.min((out.len() - done) as u64)) as usize;
            if !cpu.read(address, &mut out[done..done + n]) {
                return false;
            }
            done += n;
        }
        true
    }

    /// Writes bytes at a GPU address through the CPU's memory, as read() reads them. Returns false,
    /// and writes nothing, if any of them is not mapped.
    pub fn write(
        &self,
        cpu: &mut (impl Memory + ?Sized),
        gpu_address: u64,
        data: &[u8],
        space: Option<u32>,
    ) -> bool {
        let Some(space) = space.or_else(|| self.space_of(gpu_address)) else {
            return false;
        };
        // Check every piece first: a write runs whole or not at all.
        let mut done = 0;
        while done < data.len() {
            let Some((_, available)) = self.extent(space, gpu_address.wrapping_add(done as u64))
            else {
                return false;
            };
            done += available.min((data.len() - done) as u64) as usize;
        }
        let mut done = 0;
        while done < data.len() {
            let (address, available) = self
                .extent(space, gpu_address.wrapping_add(done as u64))
                .unwrap();
            let n = available.min((data.len() - done) as u64) as usize;
            cpu.write(address, &data[done..done + n]);
            done += n;
        }
        true
    }

    /// A GPU address space (or the first that maps each access, without one) as a Memory.
    pub fn view<'a, C: Memory + ?Sized>(
        &'a self,
        cpu: &'a mut C,
        space: Option<u32>,
    ) -> GpuView<'a, C> {
        GpuView {
            gpu: self,
            cpu,
            space,
        }
    }
}

/// A GPU address space seen through the CPU's memory.
pub struct GpuView<'a, C: Memory + ?Sized> {
    pub gpu: &'a GpuMemory,
    pub cpu: &'a mut C,
    pub space: Option<u32>,
}

impl<C: Memory + ?Sized> Memory for GpuView<'_, C> {
    fn read(&mut self, address: u64, out: &mut [u8]) -> bool {
        self.gpu.read(self.cpu, address, out, self.space)
    }

    fn write(&mut self, address: u64, data: &[u8]) -> bool {
        self.gpu.write(self.cpu, address, data, self.space)
    }
}

/// Memory in one buffer at a base address, as the tests build it.
#[derive(Clone, Debug, Default)]
pub struct Flat {
    pub base: u64,
    pub bytes: Vec<u8>,
}

impl Flat {
    pub fn new(base: u64, size: usize) -> Flat {
        Flat {
            base,
            bytes: vec![0; size],
        }
    }

    fn range(&self, address: u64, len: usize) -> Option<std::ops::Range<usize>> {
        let start = usize::try_from(address.checked_sub(self.base)?).ok()?;
        let end = start.checked_add(len)?;
        (end <= self.bytes.len()).then_some(start..end)
    }
}

impl Memory for Flat {
    fn read(&mut self, address: u64, out: &mut [u8]) -> bool {
        match self.range(address, out.len()) {
            Some(range) => {
                out.copy_from_slice(&self.bytes[range]);
                true
            }
            None => false,
        }
    }

    fn write(&mut self, address: u64, data: &[u8]) -> bool {
        match self.range(address, data.len()) {
            Some(range) => {
                self.bytes[range].copy_from_slice(data);
                true
            }
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_memory_finds_the_mapping_of_an_address_among_many() {
        let mut memory = GpuMemory::new();
        let handle = memory.create(0x1000_0000, 0x10_0000);
        for i in (0..100).rev() {
            // mapped out of order
            memory.map(1, 0x100_0000 + i * 0x2000, 0x1000, handle, i * 0x1000);
        }
        assert_eq!(
            memory.extent(1, 0x100_0000 + 37 * 0x2000 + 0x10),
            Some((0x1000_0000 + 37 * 0x1000 + 0x10, 0x1000 - 0x10))
        );
        assert_eq!(
            memory.cpu_address(1, 0x100_0000 + 99 * 0x2000),
            Some(0x1000_0000 + 99 * 0x1000)
        );
        assert_eq!(memory.extent(1, 0x100_0000 + 37 * 0x2000 + 0x1000), None); // the gap after it
        assert_eq!(memory.extent(1, 0xFF_FFFF), None);
        assert_eq!(memory.extent(2, 0x100_0000), None);
        memory.destroy(handle);
        assert_eq!(memory.extent(1, 0x100_0000), None);
    }

    #[test]
    fn mapping_over_mapped_addresses_replaces_that_part_of_the_mapping() {
        let mut memory = GpuMemory::new();
        let (a, b) = (
            memory.create(0x1000_0000, 0x1_0000),
            memory.create(0x2000_0000, 0x1_0000),
        );
        memory.map(1, 0x10_0000, 0x4000, a, 0);
        memory.map(1, 0x10_1000, 0x1000, b, 0);
        assert_eq!(memory.cpu_address(1, 0x10_0800), Some(0x1000_0800));
        assert_eq!(memory.extent(1, 0x10_1800), Some((0x2000_0800, 0x800)));
        assert_eq!(memory.extent(1, 0x10_2000), Some((0x1000_2000, 0x2000)));
        memory.unmap(1, 0x10_0000, 0x4000);
        assert!(memory.mappings[&1].is_empty());
        assert_eq!(memory.extent(1, 0x10_1800), None);
    }

    #[test]
    fn unmapping_the_middle_page_keeps_the_pages_around_it() {
        // The mapping half of test_gpu_memory_unmap_and_destroy_remove_mappings_and_signal.
        let mut memory = GpuMemory::new();
        let handle = memory.create(0x105_0000_0000, 0x3000);
        memory.map(1, 0x105_0000_0000, 0x3000, handle, 0);
        assert_eq!(
            memory.cpu_address(1, 0x105_0000_2000),
            Some(0x105_0000_2000)
        );
        memory.unmap(1, 0x105_0000_1000, 0x1000);
        assert_eq!(
            memory.cpu_address(1, 0x105_0000_0010),
            Some(0x105_0000_0010)
        );
        assert_eq!(memory.cpu_address(1, 0x105_0000_1010), None);
        assert_eq!(
            memory.cpu_address(1, 0x105_0000_2010),
            Some(0x105_0000_2010)
        );
        memory.destroy(handle);
        assert_eq!(memory.cpu_address(1, 0x105_0000_0010), None);
        assert!(!memory.handles.contains_key(&handle));
    }

    #[test]
    fn gpu_memory_writes_across_mappings_or_not_at_all() {
        let mut cpu = Flat::new(0x4800_0000, 0x4000);
        let mut memory = GpuMemory::new();
        let a = memory.create(0x4800_2000, 0x1000);
        memory.map(1, 0x10_0000_0000, 0x1000, a, 0);
        let b = memory.create(0x4800_3000, 0x1000);
        memory.map(1, 0x10_0000_1000, 0x1000, b, 0);
        assert!(memory.write(&mut cpu, 0x10_0000_0FFC, b"abcdefgh", None));
        let mut four = [0; 4];
        assert!(cpu.read(0x4800_2FFC, &mut four) && &four == b"abcd");
        assert!(cpu.read(0x4800_3000, &mut four) && &four == b"efgh");
        assert!(!memory.write(&mut cpu, 0x10_0000_1FFC, b"12345678", None)); // runs past the second mapping
        assert!(cpu.read(0x4800_3FFC, &mut four) && four == [0; 4]);
        let mut eight = [0; 8];
        assert!(memory.read(&mut cpu, 0x10_0000_0FFC, &mut eight, None) && &eight == b"abcdefgh");
        assert!(!memory.read(&mut cpu, 0x20_0000_0000, &mut eight, None));
    }
}
