//! The guest's memory as the GPU sees it: the host memory behind each range of guest (CPU)
//! virtual addresses, as the Python address space maps it (`siicl.addrspace.AddressSpace`).
//!
//! The Python side keeps the host memory alive while it is mapped and tells this table of every
//! map and unmap, so a guest address always leads to live memory or to nothing.
//!
//! The guest's CPU writes the same memory outside Rust. The boot runs the GPU between the guest's
//! time slices, so the guest doesn't run while a `slice` of its memory is borrowed: `map`'s caller
//! promises that. Rust writes it only through `write`, which takes the table exclusively, so no
//! slice is borrowed meanwhile.

/// One range of guest addresses and the host memory behind it.
#[derive(Debug, Clone, Copy)]
struct Block {
    start: u64,
    size: u64,
    host: *mut u8,
}

impl Block {
    /// The first address past the block, which `map` checked fits in a u64.
    fn end(&self) -> u64 {
        self.start + self.size
    }
}

/// Guest virtual addresses to host memory.
#[derive(Debug, Default)]
pub struct GuestMemory {
    blocks: Vec<Block>, // sorted by start, never overlapping
}

impl GuestMemory {
    /// Map `size` bytes at guest address `start` onto host memory at `host`, replacing what was
    /// mapped there. Returns false, and maps nothing, when the range runs past the last address.
    ///
    /// # Safety
    /// `host` must point to `size` bytes that are initialized, readable and writable, and that
    /// stay so, allocated, and unfreed and unmoved by anything else, until this range is unmapped.
    /// Nothing may write them while a `slice` of them is borrowed, and Rust code must not reach
    /// them but through this table.
    pub unsafe fn map(&mut self, start: u64, size: u64, host: *mut u8) -> bool {
        if start.checked_add(size).is_none() {
            return false;
        }
        if size == 0 {
            return true;
        }
        self.unmap(start, size);
        let i = self.blocks.partition_point(|b| b.start < start);
        self.blocks.insert(i, Block { start, size, host });
        true
    }

    /// Unmap a range of guest addresses, keeping the parts of blocks outside it.
    pub fn unmap(&mut self, start: u64, size: u64) {
        if size == 0 {
            return;
        }
        let end = start.saturating_add(size);
        let mut kept = Vec::new();
        self.blocks.retain(|b| {
            if b.end() <= start || b.start >= end {
                return true;
            }
            if b.start < start {
                kept.push(Block {
                    start: b.start,
                    size: start - b.start,
                    host: b.host,
                });
            }
            if b.end() > end {
                // SAFETY: the offset stays inside the block's host memory.
                let host = unsafe { b.host.add((end - b.start) as usize) };
                kept.push(Block {
                    start: end,
                    size: b.end() - end,
                    host,
                });
            }
            false
        });
        for b in kept {
            let i = self.blocks.partition_point(|x| x.start < b.start);
            self.blocks.insert(i, b);
        }
    }

    fn find(&self, address: u64) -> Option<&Block> {
        let i = self.blocks.partition_point(|b| b.start <= address);
        let b = self.blocks.get(i.checked_sub(1)?)?;
        (address < b.end()).then_some(b)
    }

    /// The host memory behind `len` bytes at `address`, when one block holds all of them.
    pub fn slice(&self, address: u64, len: usize) -> Option<&[u8]> {
        let b = self.find(address)?;
        if address.checked_add(u64::try_from(len).ok()?)? > b.end() {
            return None;
        }
        // SAFETY: the bytes are inside the block, whose memory map() said stays alive.
        Some(unsafe { std::slice::from_raw_parts(b.host.add((address - b.start) as usize), len) })
    }

    /// Read `out.len()` bytes at `address`, across blocks; false (and `out` partly written) when
    /// any of them is not mapped.
    pub fn read(&self, mut address: u64, mut out: &mut [u8]) -> bool {
        while !out.is_empty() {
            let Some(b) = self.find(address) else {
                return false;
            };
            let n = out.len().min((b.end() - address) as usize);
            // SAFETY: the n bytes are inside the block's live memory.
            let src =
                unsafe { std::slice::from_raw_parts(b.host.add((address - b.start) as usize), n) };
            out[..n].copy_from_slice(src);
            out = &mut out[n..];
            address += n as u64;
        }
        true
    }

    /// Whether every byte of `len` bytes at `address` is mapped.
    pub fn mapped(&self, mut address: u64, len: u64) -> bool {
        let Some(end) = address.checked_add(len) else {
            return false;
        };
        while address < end {
            let Some(b) = self.find(address) else {
                return false;
            };
            address = b.end();
        }
        true
    }

    /// Write `data` at `address`, across blocks. Returns false, and writes nothing, when any of
    /// the bytes is not mapped.
    pub fn write(&mut self, mut address: u64, mut data: &[u8]) -> bool {
        if !self.mapped(address, data.len() as u64) {
            return false;
        }
        while !data.is_empty() {
            let b = self.find(address).expect("checked above");
            let n = data.len().min((b.end() - address) as usize);
            // SAFETY: the n bytes are inside the block's live memory, which no slice borrows while
            // the table is held exclusively; the guest's memory is plain bytes that the CPU
            // backends also write through raw pointers. A copy that allows overlap, in case `data`
            // was read from guest memory by other means.
            unsafe {
                std::ptr::copy(data.as_ptr(), b.host.add((address - b.start) as usize), n);
            }
            data = &data[n..];
            address += n as u64;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_and_writes_cross_blocks_and_stop_at_holes() {
        let mut a = vec![0u8; 0x2000];
        let mut b = vec![0u8; 0x1000];
        let mut m = GuestMemory::default();
        // SAFETY: the vectors outlive the table and don't move.
        unsafe {
            m.map(0x10000, 0x2000, a.as_mut_ptr());
            m.map(0x12000, 0x1000, b.as_mut_ptr());
        }
        assert!(m.write(0x11ffe, &[1, 2, 3, 4]));
        assert_eq!(&a[0x1ffe..], &[1, 2]);
        assert_eq!(&b[..2], &[3, 4]);
        let mut out = [0u8; 4];
        assert!(m.read(0x11ffe, &mut out));
        assert_eq!(out, [1, 2, 3, 4]);
        assert!(m.slice(0x11ffe, 4).is_none(), "two blocks");
        assert_eq!(m.slice(0x12000, 2), Some(&[3u8, 4][..]));
        assert!(!m.write(0x12ffe, &[9, 9, 9, 9]), "runs past the end");
        assert_eq!(&b[0xffe..], &[0, 0], "and writes nothing");
        assert!(!m.read(0xffff, &mut out));
    }

    #[test]
    fn unmapping_the_middle_of_a_block_keeps_its_ends() {
        let mut a: Vec<u8> = (0..0x3000u32).map(|i| (i >> 12) as u8).collect();
        let mut m = GuestMemory::default();
        // SAFETY: as above.
        unsafe { m.map(0x40000, 0x3000, a.as_mut_ptr()) };
        m.unmap(0x41000, 0x1000);
        assert!(m.mapped(0x40000, 0x1000) && m.mapped(0x42000, 0x1000));
        assert!(!m.mapped(0x40000, 0x2000));
        assert_eq!(
            m.slice(0x42000, 1),
            Some(&[2u8][..]),
            "the tail still leads to its bytes"
        );
        let mut c = vec![7u8; 0x1000];
        // SAFETY: as above.
        unsafe { m.map(0x40800, 0x1000, c.as_mut_ptr()) }; // over the head and into the hole
        assert_eq!(m.slice(0x40000, 1), Some(&[0u8][..]));
        assert_eq!(m.slice(0x40800, 1), Some(&[7u8][..]));
        assert!(!m.mapped(0x41800, 0x800));
    }

    #[test]
    fn ranges_past_the_last_address_are_refused() {
        let mut a = vec![5u8; 0x100];
        let mut m = GuestMemory::default();
        // SAFETY: as above.
        unsafe {
            assert!(!m.map(u64::MAX - 0x10, 0x100, a.as_mut_ptr()));
            assert!(
                !m.map(u64::MAX - 0xff, 0x100, a.as_mut_ptr()),
                "ends at 2^64"
            );
            assert!(m.map(u64::MAX - 0x100, 0x100, a.as_mut_ptr()));
        }
        assert!(m.mapped(u64::MAX - 0x100, 0x100));
        assert!(!m.mapped(u64::MAX - 0x100, u64::MAX), "wraps");
        assert!(m.slice(u64::MAX - 0x100, usize::MAX).is_none(), "wraps");
        assert_eq!(m.slice(u64::MAX - 2, 2), Some(&[5u8, 5][..]));
        assert!(!m.write(u64::MAX - 2, &[1, 2, 3]));
    }

    #[test]
    fn an_empty_unmap_changes_nothing() {
        let mut a = vec![3u8; 0x2000];
        let mut m = GuestMemory::default();
        // SAFETY: as above.
        unsafe { m.map(0x10000, 0x2000, a.as_mut_ptr()) };
        m.unmap(0x11000, 0);
        assert_eq!(m.slice(0x10ffe, 4), Some(&[3u8; 4][..]), "still one block");
    }
}
