//! The RomFS image builder: the tests read the image back with their own small reader. Ported from
//! tests/test_romfs.py.

use std::convert::Infallible;

use siicl_dump::romfs::{self, RomFile, RomFsImage};

type Image = RomFsImage<Vec<u8>>;

fn read(image: &Image, offset: u64, size: u64) -> Vec<u8> {
    image
        .read(offset, size, |f, off, n| {
            Ok::<_, Infallible>(f.source[off as usize..(off + n) as usize].to_vec())
        })
        .unwrap()
}

fn u32s(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

fn u64_at(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

/// Find a file through the hash tables, as the game's library does: (data offset, size).
fn lookup(image: &Image, path: &str) -> Option<(u64, u64)> {
    let header = read(image, 0, 0x50);
    let h: Vec<u64> = (0..10).map(|i| u64_at(&header, 8 * i)).collect();
    let (dh_off, dh_size, dm_off, fh_off, fh_size, fm_off, data_off) =
        (h[1], h[2], h[3], h[5], h[6], h[7], h[9]);
    let mut parent = 0;
    let parts: Vec<&[u8]> = path.split('/').map(str::as_bytes).collect();
    let (name, dirs) = parts.split_last().unwrap();
    for &part in dirs {
        let buckets = u32s(&read(image, dh_off, dh_size));
        let mut entry = buckets[romfs::path_hash(parent, part) as usize % buckets.len()];
        while entry != romfs::NONE {
            let e = u32s(&read(image, dm_off + u64::from(entry), 0x18));
            let (p, nxt, n) = (e[0], e[4], e[5]);
            if p == parent && read(image, dm_off + u64::from(entry) + 0x18, n.into()) == part {
                break;
            }
            entry = nxt;
        }
        if entry == romfs::NONE {
            return None;
        }
        parent = entry;
    }
    let buckets = u32s(&read(image, fh_off, fh_size));
    let mut entry = buckets[romfs::path_hash(parent, name) as usize % buckets.len()];
    while entry != romfs::NONE {
        let e = read(image, fm_off + u64::from(entry), 0x20);
        let w = u32s(&e);
        let (p, off, size, nxt, n) = (w[0], u64_at(&e, 8), u64_at(&e, 16), w[6], w[7]);
        if p == parent && read(image, fm_off + u64::from(entry) + 0x20, n.into()) == *name {
            return Some((data_off + off, size));
        }
        entry = nxt;
    }
    None
}

fn file(path: &str, data: &[u8]) -> RomFile<Vec<u8>> {
    RomFile {
        path: path.to_string(),
        size: data.len() as u64,
        source: data.to_vec(),
    }
}

#[test]
fn test_files_are_found_through_the_hash_tables_and_read_back() {
    let zip = (0..=255u8).collect::<Vec<_>>().repeat(3);
    let deep = [0xAA; 40];
    let files: [(&str, &[u8]); 4] = [
        ("data.zip", &zip),
        ("settings.cvar", b"cvar=1"),
        ("dir/sub/deep.bin", &deep),
        ("dir/top.txt", b"top"),
    ];
    let image = RomFsImage::new(files.iter().map(|(p, d)| file(p, d)).collect()).unwrap();
    for (path, data) in files {
        let (offset, size) = lookup(&image, path).unwrap();
        assert_eq!(
            (size, read(&image, offset, size)),
            (data.len() as u64, data.to_vec())
        );
    }
    assert_eq!(lookup(&image, "dir/missing.txt"), None);
    assert!(image.size % 16 == 0 || image.size == lookup(&image, "settings.cvar").unwrap().0 + 6);
}

#[test]
fn test_a_read_can_span_files_padding_and_the_end_of_the_image() {
    let image = RomFsImage::new(vec![file("a", b"AAAAA"), file("b", b"BBB")]).unwrap();
    let (a, _) = lookup(&image, "a").unwrap();
    let (b, _) = lookup(&image, "b").unwrap();
    assert_eq!(b - a, 16); // each file starts on a 16-byte boundary
    let mut want = b"AAAAA".to_vec();
    want.extend([0; 11]);
    want.extend(b"BBB");
    want.extend([0; 5]);
    assert_eq!(read(&image, a, 24), want);
}

#[test]
fn test_hash_bucket_counts_follow_the_standard_rule() {
    let got: Vec<usize> = [0, 2, 3, 4, 18, 19, 20]
        .into_iter()
        .map(romfs::bucket_count)
        .collect();
    assert_eq!(got, [3, 3, 3, 5, 19, 19, 23]);
}

#[test]
fn empty_files_take_no_data_and_a_read_skips_them() {
    let image = RomFsImage::new(vec![
        file("a", b""),
        file("b", b"BB"),
        file("c", b""),
        file("d", b"D"),
    ])
    .unwrap();
    let (a, _) = lookup(&image, "a").unwrap();
    assert_eq!(lookup(&image, "b").unwrap(), (a, 2));
    assert_eq!(lookup(&image, "c").unwrap(), (a + 16, 0));
    assert_eq!(lookup(&image, "d").unwrap(), (a + 16, 1));
    assert_eq!(read(&image, a, 18), b"BB\0\0\0\0\0\0\0\0\0\0\0\0\0\0D\0");
    assert_eq!(image.size, a + 32); // the data ends on a 16-byte boundary
}

#[test]
fn a_file_placed_past_2_64_bytes_is_refused() {
    let huge = RomFile {
        path: "big".to_string(),
        size: u64::MAX - 7,
        source: Vec::new(),
    };
    let err = RomFsImage::new(vec![huge, file("c", b"C")]).unwrap_err();
    assert_eq!(
        err.to_string(),
        "'Q' format requires 0 <= number <= 18446744073709551615"
    );
    // The last file may end past 2**64 bytes, as in the reference, and reads stop short of it.
    let huge = RomFile {
        path: "zbig".to_string(), /* sorted after "c" */
        size: u64::MAX - 7,
        source: Vec::new(),
    };
    let image = RomFsImage::new(vec![file("c", b"C"), huge]).unwrap();
    assert_eq!(image.size, u64::MAX);
}

#[test]
fn a_read_up_to_the_last_offset_is_whole() {
    let image = RomFsImage::new(vec![file("a", b"A")]).unwrap();
    assert_eq!(read(&image, u64::MAX, 1), [0]);
}
