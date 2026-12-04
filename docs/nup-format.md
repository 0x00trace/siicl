# NUP container format

This describes the NUP container as worked out from three sample dumps: one that holds one content, and two that each hold two, a game as released and an update to it. Fields marked "unknown" need more samples to explain. All integers are little-endian. "Absolute" offsets count from the start of the file.

## Layout

| Part | Where |
|---|---|
| Header | 0x0, 0x80 bytes |
| Table of contents (TOC) | header field `toc_offset`, `toc_size` bytes |
| File data | from header field `data_offset`; each file at its own absolute offset, 16-byte aligned |
| Metadata block | TOC fields `metadata_offset` and `metadata_size`; at the end of the file in the sample |

## Header

| Offset | Size | Field |
|---|---|---|
| 0x00 | 3 | Magic `NUP` |
| 0x03 | 1 | Version (1) |
| 0x04 | 2 | Header size (0x80) |
| 0x06 | 2 | Unknown (1) |
| 0x08 | 8 | `toc_offset` (0x80) |
| 0x10 | 8 | `toc_size`, padded to 16 bytes |
| 0x18 | 32 | SHA-256 of the TOC (`toc_size` bytes) |
| 0x38 | 8 | `data_offset`: first byte after the TOC |
| 0x40 | 8 | Total file size |
| 0x48 | 4 | Unknown; the number of contents in every sample |
| 0x4C | 4 | Zero |
| 0x50 | 16 | Unknown; looks random |
| 0x60 | 32 | Zero |

## Table of contents

Offsets inside the TOC are relative to the start of the TOC, except where marked absolute.

| Offset | Size | Field |
|---|---|---|
| 0x00 | 3 | Magic `TOC` |
| 0x03 | 1 | Version (1) |
| 0x04 | 4 | Number of contents |
| 0x08 | 4 | Number of directory records, including the root of each content |
| 0x0C | 4 | Zero |
| 0x10 | 8 | Number of file entries |
| 0x18 | 8 | String table offset |
| 0x20 | 8 | String table size |
| 0x28 | 8 | Zero |
| 0x30 | 0x40 each | Content records |
| after them | 0x18 each | Directory records |
| after them | 0x50 each | File entries |
| after them | 4 each | The child list |
| string table offset | string table size | Names, not NUL-terminated |

### Content record (0x40 bytes)

A content is one tree of files: the game as released, or an update to it. The first record's program ID is the title ID.

| Offset | Size | Field |
|---|---|---|
| 0x00 | 8 | Program ID. An update's can differ from the game's |
| 0x08 | 4 | Index of the content's root directory record |
| 0x0C | 4 | Index of its `exefs` directory record |
| 0x10 | 4 | Index of its `romfs` directory record |
| 0x14 | 4 | Version, in the console's encoding (a multiple of 0x10000 in the samples; 0 for a game as released) |
| 0x18 | 4 | Unknown: 0 for the first of two contents, 1 for the second, 0x101 for the only content of a container |
| 0x1C | 4 | Zero |
| 0x20 | 8 | `metadata_offset` (absolute) |
| 0x28 | 8 | `metadata_size` |
| 0x30 | 16 | Zero |

Each content is a whole copy of the game at its version: an update's tree has its own `exefs` and the whole romfs, with the files it didn't change, and without the ones it removed. The container stores the data of files that contents have in common once. siicl runs the content with the highest version. The sample with one content has the version of an update, so its dumping tool may have merged the update into the game.

### Directory record (0x18 bytes)

| Offset | Size | Field |
|---|---|---|
| 0x00 | 4 | Name offset in the string table |
| 0x04 | 4 | Name length (0 for the root) |
| 0x08 | 4 | Index of the first child node |
| 0x0C | 4 | Number of child nodes |
| 0x10 | 8 | Zero |

The first-child index and the count select a run of the child list. Each item in the list is a node number: a number below the number of directory records is that directory record, and a larger one is file entry (number - number of directory records). The root of each content is no directory's child, so the list has one item for every directory record and file entry but the roots, and ends where the string table starts. In the sample with one content the list counts up from 1, so each directory's children follow one another in the tables.

The root's name is empty or a label for the content, and is not part of the paths of its files. Each content has two directories, `exefs` (the executables and their NPDM, as on Switch 1) and `romfs` (the game's data). In one sample, a root also holds a stray file that the dumping tool's host left.

### File entry (0x50 bytes)

| Offset | Size | Field |
|---|---|---|
| 0x00 | 4 | Name offset in the string table |
| 0x04 | 4 | Name length |
| 0x08 | 8 | Size after decompression |
| 0x10 | 8 | Absolute offset of the stored data |
| 0x18 | 8 | Stored size |
| 0x20 | 32 | SHA-256 of the data after decompression |
| 0x40 | 4 | Compression: 0 none, 1 zstd (one frame) |
| 0x44 | 12 | Zero |

## Metadata block

A sequence of records with no padding between them:

| Offset | Size | Field |
|---|---|---|
| 0x0 | 4 | Kind |
| 0x4 | 4 | Size of the data |
| 0x8 | size | Data |

Kinds seen: 1 (a copy of the NPDM), 3 (a JPEG image, probably the icon), 5 and 8 (short text, probably the title name).

## Contents of the samples

- The data is decrypted. The executables are `NSO0` files and the process descriptor is a standard `META` NPDM, so Switch 1 tools for those formats apply. In one sample, the main executable's segments use a compression other than LZ4 (flags 0x40 and 0x80 are set in its header), which siicl doesn't read yet: each segment starts with the magic `ZBIC` where a Zstandard frame has its magic, and the frame header and block headers that follow read as Zstandard's, but a standard Zstandard decoder refuses the blocks.
- In two samples the romfs holds one large file stored without compression: a VZIP archive, described in [vzip-format.md](vzip-format.md). In the third, the romfs is the game's own tree of files, each stored without compression.
