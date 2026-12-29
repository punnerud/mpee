# matcodec

Lossless compression of travel time and distance matrices. Roads make such
matrices regular, and matcodec uses that; what it unpacks is exactly what was
packed.

```rust
let n = 3;
let matrix: Vec<i32> = vec![0, 60, 90, 60, 0, 40, 90, 40, 0];
let packed = matcodec::compress(&matrix, n, matcodec::default_k(n));
assert_eq!(matcodec::decompress(&packed).unwrap(), (matrix, n));
```

Part of [MPEE](https://github.com/punnerud/mpee), where the solver `brooom` reads
packed matrices directly.
