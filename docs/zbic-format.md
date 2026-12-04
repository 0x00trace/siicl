# ZBIC compression

Some NSO executables compress their segments with ZBIC instead of LZ4. Bit 7 of the NSO header's flags (offset 0x0C) marks them; bits 0 to 2 still say which segments are compressed and bits 3 to 5 which are hashed. Bit 6 asks that the text segment be mapped execute-only. Atmosphère's loader, which documents both bits, allows ZBIC only in the main executable of a process that also has `rtld` and `sdk`; those two stay LZ4.

`siicl.zbic` reads ZBIC, and `Nso.segment_data` uses it when bit 7 is set.

## Frames

A compressed segment is one Zstandard frame (RFC 8878) whose magic is the four bytes `ZBIC` (0x4349425A as a little-endian word) instead of 0xFD2FB528. The frame header, block headers, literals sections, Huffman streams, sequence section headers and the sequence bitstream all follow RFC 8878. The samples' frames carry the content size, no dictionary ID and no checksum.

The one difference is the FSE table description (RFC 8878 section 4.1.1), the normalized counts that come before a Huffman weight stream and before each sequence code table in mode 2 (FSE compressed). A standard decoder therefore refuses the first block that has one.

## Table descriptions

A ZBIC table description is a head byte and up to 127 bytes after it:

- The low 7 bits of the head byte are the number of bytes after it.
- Bit 7 means the counts are coded plus one, so that a count of -1 (a low-probability symbol) codes as 0. Encoders set it for the sequence tables of blocks with about 2048 sequences or more, where Zstandard starts to use low-probability counts, and never for Huffman weights.

The bytes after the head byte hold one number, read from the last byte toward the first. The decoder keeps a state that it refills a byte at a time, shifting the state left by 8 and adding the next byte, whenever the state is below 2^40 and bytes remain. Each field is a digit in a given radix: the decoder takes `state % radix` as the digit, divides the state by the radix and refills. The fields, in order:

1. The largest symbol minus 1, radix 52. The table has symbols 0 to this largest symbol.
2. The table log minus 5, radix 8.
3. The last cumulative count minus 1, radix 2^table_log. With bit 7 set, the count of symbols is also added to the last cumulative count.
4. The cumulative counts, by binary interpolative coding. Let `n` be the power of two above the largest symbol (the largest symbol 4 gives 8, and 8 gives 16). Cumulative count 0 is 0, and counts `n` and above equal the last cumulative count. The decoder then visits intervals in this order: `[0, n]` first, and after each interval `[lo, hi]` its upper half `[mid, hi]` and then its lower half `[lo, mid]`, down to intervals of width 2, then a final interval `[0, 1]` with `mid` 0. For each interval, if the cumulative counts at `lo` and `hi` are equal, every cumulative count between them is that value and no digit is read. Otherwise the count at `mid` is the count at `lo` plus a digit of radix `count(hi) - count(lo) + 1`.

An encoder writes the digits in reverse, multiplying its state by each radix and adding the digit, and spills the state's low byte first whenever the result would grow too large. The decoder ignores the state it ends with. The encoder in Atmosphère's zstd spills when the result would reach 2^48 + 2^32, and for a few tables (about 4 in 100,000 random ones) that writes bytes the decoder reads back differently. So an encoder must check each description, and if it reads back wrong, write it again from another final state. The tests' encoder does this.

Symbol `s` has the count `cum(s + 1) - cum(s)`, minus 1 with bit 7 set. The absolute values of the counts must add up to 2^table_log, and every byte must be used. The counts then build the FSE decoding table exactly as in Zstandard. The largest symbol must not exceed the table's limit: 255 for Huffman weights, 35 for literal lengths, 31 for offsets and 52 for match lengths.

## How siicl decodes it

`siicl.zbic` doesn't decode the frame itself. It rewrites each table description in Zstandard's own coding of the same counts, replaces the magic, and corrects the sizes the rewrite changes: the block size, and for a Huffman table its header byte and the literals section's compressed size, widening the literals header's size format when the size needs more bits. The standard library's `compression.zstd` then decodes the result. The rewrite reads only headers, so a 60 MB text segment decodes in a fraction of a second. A recoded table can be a few bytes longer than its BIC form, so a block within a few bytes of Zstandard's 128 KiB block limit could outgrow it; siicl refuses such a block. Zstandard encoders store a block uncompressed unless compressing it saves at least 1/256 of its size (514 bytes for a full block), so only a frame made by hand has one.

The tests build ZBIC frames themselves (`tests/builders.py`): they compress with standard Zstandard and recode every table description the other way.
