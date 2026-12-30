# nd-extractor

<p align="center">
  <strong>A dedicated Naughty Dog asset extraction toolkit written in Rust.</strong>
  <br>
  Inspect, analyze, extract, and export game assets — from raw archives to assembled 3D models.
</p>

<p align="center">
  <a href="https://github.com/abobus12332156-afk/nd-extractor/actions/workflows/ci.yml"><img src="https://github.com/abobus12332156-afk/nd-extractor/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/language-Rust-orange?logo=rust" alt="Rust">
  <img src="https://img.shields.io/badge/interface-CLI-informational" alt="CLI">
</p>

---

## Overview

`nd-extractor` is a command-line toolkit for working with proprietary asset formats used in Naughty Dog games.

It provides an integrated workflow for inspecting game archives, analyzing internal asset structures, extracting resources, and exporting usable 3D assets.

The project aims to reduce reliance on disconnected tools and manual asset reconstruction. Its GLB exporter can bring geometry, skeletal data, skinning weights, and texture resources together in a single output file.

## Features

### Geometry
- Inspect mesh structures and submeshes.
- Export mesh geometry to Wavefront OBJ.
- Export multiple mesh entries with `--all`.
- Support GLB export.

### Skeletal data
- Extract and reconstruct skeletal hierarchies.
- Extract vertex skinning weights and bone influences.
- Associate geometry with skeletal data during GLB export.

### Textures
- Inspect texture resources and texture graphs.
- Read texture dictionary records.
- Extract textures using an optional dictionary.
- Compare texture variants.
- Analyze texture payloads and pitch layouts.

### GLB export
- Export one or more PAK files or directories.
- Merge multiple inputs into one GLB with `--merge`.
- Include geometry, skeletal structures, skinning weights, and textures.
- Automatically detect associated skeleton archives.
- Accept an explicit skeleton or texture dictionary.

### Archive handling
- Inspect PSARC archives.
- Inspect PAK archive structures.
- Extract PAK contents.
- Inspect archive metadata and resource statistics.

## GLB export

The GLB exporter is designed to turn separate game asset resources into a portable 3D asset.

It can combine:
- Geometry and submeshes.
- Skeletal hierarchy.
- Vertex skinning weights.
- Texture resources resolved through texture dictionaries.

Multiple PAK inputs can be merged into one output using `--merge`.

### Skeleton detection

When no explicit skeleton is supplied, `export-glb` searches for a matching `<part>-skel.pak` alongside each input PAK. If no matching skeleton is found, it falls back to `ellie-skel.pak`.

Use `--skeleton` to override automatic detection.

## Installation

### Requirements

- Rust toolchain with Cargo.
- A Rust version supporting the 2024 edition (Rust 1.85 or newer).

### Build from source

```bash
git clone https://github.com/abobus12332156-afk/nd-extractor.git
cd nd-extractor
cargo build --release
```

The executable is created at:

```text
target/release/nd-extractor
```

To see all available commands and options:

```bash
./target/release/nd-extractor --help
```

## Command reference

The following commands are available. Replace `nd-extractor` with the path to the executable if it is not on your `PATH`.

### Archive inspection

```bash
nd-extractor inspect <archive.psarc> [--limit N] [--metadata-stats]
nd-extractor inspect-pak <file.pak>
```

### PAK extraction

```bash
nd-extractor extract-pak <file.pak> --output <directory>
```

### Mesh inspection and export

```bash
nd-extractor inspect-mesh <file.pak> [--all] [--output <report.txt>]
```

```bash
nd-extractor export-mesh <file.pak> [--all] --output <mesh.obj>
```

### GLB export

```bash
nd-extractor export-glb <file.pak|directory>... --output <mesh.glb> [--merge] [--skeleton <skel.pak>] [--dictionary <dict.pak>]
```

| Option | Description |
|---|---|
| `--output` | Output GLB file. |
| `--merge` | Merge input assets into a single output. |
| `--skeleton` | Explicitly specify a skeleton archive. |
| `--dictionary` | Specify a texture dictionary. |

### Texture inspection

```bash
nd-extractor inspect-textures <file.pak> [--all] [--dictionary <dict.pak>]
nd-extractor inspect-texture-graphs <file.pak>
nd-extractor inspect-dictionary-records <file.pak>
nd-extractor compare-texture-variants <file.pak> [file.pak ...]
```

### Texture extraction

```bash
nd-extractor extract-textures <file.pak> --output <directory> [--dictionary <dict.pak>]
```

### Texture analysis

Both commands output CSV data to standard output.

```bash
nd-extractor analyze-texture-payloads <file.pak> [--format FORMAT] [--limit N]
nd-extractor analyze-texture-pitches <file.pak>
```

## Output formats

| Format | Purpose |
|---|---|
| GLB | Combined 3D assets with geometry, skeletal data, skinning weights, and textures. |
| OBJ | Exported mesh geometry. |
| CSV | Texture analysis results. |
| TXT | Mesh inspection reports. |

## Project scope

`nd-extractor` is specifically developed for Naughty Dog's proprietary asset formats. It is not intended to be a universal game asset extractor.

Development focuses on understanding, analyzing, and reconstructing resources within Naughty Dog's asset ecosystem. Compatibility can vary between games, formats, and individual asset variants; support depends on what has been implemented and tested.

## Development

The project is written in Rust. Contributions, bug reports, and compatibility reports are welcome.

When reporting an issue, include:
- The command being run.
- The relevant game and asset type, where known.
- The tool's output and error messages.
- Steps to reproduce the issue.

Do not upload or redistribute copyrighted game archives or proprietary game assets in issue reports.

## Disclaimer

`nd-extractor` is an independent community-developed project. It is not affiliated with, endorsed by, or associated with Naughty Dog or Sony Interactive Entertainment.

This project does not distribute proprietary game files or copyrighted game assets. Users are responsible for ensuring that their use of extracted assets complies with applicable laws and the rights of their respective owners.

---

<p align="center">
  <strong>Built with Rust. Made for Naughty Dog asset extraction.</strong>
  <br>
  <a href="https://github.com/abobus12332156-afk/nd-extractor">GitHub repository</a>
</p>
