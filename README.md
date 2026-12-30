# nd-extractor

<p align="center">
  <strong>A dedicated Naughty Dog asset extraction toolkit written in Rust.</strong>
  <br>
  Inspect, analyze, extract, and export game assets — from raw archives to fully assembled 3D models.
</p>

---

## Overview

`nd-extractor` is a command-line toolkit designed for working with proprietary asset formats used in Naughty Dog games.

The project provides an integrated workflow for inspecting game archives, analyzing internal asset structures, extracting resources, and exporting usable 3D assets.

Its primary goal is to eliminate the need for multiple disconnected tools and manual asset reconstruction.

From raw PAK archives to a fully textured, rigged GLB model, the entire process can be handled through a single command.

## Features

### 3D Geometry
- Extract mesh geometry from PAK archives.
- Inspect mesh structures and submeshes.
- Export geometry into Wavefront OBJ.
- Support exporting multiple mesh entries.

### Skeletal Structures
- Extract skeletal hierarchies.
- Reconstruct skeletal rigs.
- Extract vertex skinning weights and bone influences.
- Associate geometry with its corresponding skeletal structure.

### Textures
- Inspect texture resources and their internal structures.
- Extract textures from texture dictionaries.
- Inspect texture graphs and dictionary records.
- Compare texture variants.
- Analyze texture payloads and pitch layouts.

### GLB Export
- Export complete 3D assets into GLB.
- Combine multiple PAK inputs into a single model using `--merge`.
- Include geometry, skeletal structures, skinning weights, and textures.
- Automatically detect associated skeleton archives.
- Support external texture dictionaries.

### Archive Analysis
- Inspect PSARC archives.
- Inspect PAK archive structures.
- Extract PAK contents.
- Analyze archive metadata and resource statistics.

---

## How It Works

`nd-extractor` combines several stages of asset processing into one application.

| Stage | Function |
|---|---|
| Inspection | Examine archive and asset structures |
| Analysis | Investigate mesh and texture data |
| Extraction | Retrieve resources from PAK archives |
| Reconstruction | Reconstruct geometry and skeletal data |
| Export | Convert assets into standard 3D formats |

### GLB Export Pipeline

The GLB exporter brings the extracted components together into a single portable asset.

- Geometry and submeshes
- Skeletal hierarchy
- Vertex skinning weights
- Texture resources

Instead of manually combining separately extracted components, `nd-extractor` handles the process automatically.

---

## Installation

### Requirements

- Rust toolchain
- Cargo

### Building from source

Clone the repository:

```bash
git clone https://github.com/abobus12332156-afk/nd-extractor.git
cd nd-extractor
```

Build the release executable:

```bash
cargo build --release
```

The compiled executable will be located at:

```text
target/release/nd-extractor
```

To display available commands and options:

```bash
./target/release/nd-extractor --help
```

---

## Command Reference

### Archive Inspection

Inspect PSARC archives and PAK files.

```bash
nd-extractor inspect <archive.psarc> [--limit N] [--metadata-stats]

nd-extractor inspect-pak <file.pak>
```

### PAK Extraction

Extract the contents of a PAK archive into a directory.

```bash
nd-extractor extract-pak <file.pak> --output <directory>
```

### Mesh Inspection

Inspect mesh structures and generate reports.

```bash
nd-extractor inspect-mesh <file.pak> [--all] [--output <report.txt>]
```

### Mesh Export

Export mesh geometry into Wavefront OBJ.

```bash
nd-extractor export-mesh <file.pak> [--all] --output <mesh.obj>
```

### GLB Export

Export one or more PAK files or directories into GLB.

```bash
nd-extractor export-glb <file.pak|directory>... \
    --output <mesh.glb> \
    [--merge] \
    [--skeleton <skel.pak>] \
    [--dictionary <dict.pak>]
```

**Options:**

| Option | Description |
|---|---|
| `--output` | Output GLB file |
| `--merge` | Merge input assets into a single output |
| `--skeleton` | Explicitly specify a skeleton archive |
| `--dictionary` | Specify an external texture dictionary |

**Automatic skeleton detection**

The GLB exporter automatically searches for a corresponding `<part>-skel.pak` alongside each input PAK.

If no matching skeleton is found, it falls back to `ellie-skel.pak`.

The `--skeleton` option overrides automatic skeleton detection.

### Texture Inspection

Inspect texture resources and their internal structures.

```bash
nd-extractor inspect-textures <file.pak> [--all] [--dictionary <dict.pak>]

nd-extractor inspect-texture-graphs <file.pak>

nd-extractor inspect-dictionary-records <file.pak>

nd-extractor compare-texture-variants <file.pak> [file.pak ...]
```

### Texture Extraction

Extract textures into a specified directory.

```bash
nd-extractor extract-textures <file.pak> \
    --output <directory> \
    [--dictionary <dict.pak>]
```

### Texture Analysis

Analyze texture payloads and pitch layouts.

```bash
nd-extractor analyze-texture-payloads <file.pak> \
    [--format FORMAT] \
    [--limit N]

nd-extractor analyze-texture-pitches <file.pak>
```

Both analysis commands output CSV data to standard output.

---

## Output Formats

| Format | Purpose |
|---|---|
| GLB | Combined 3D assets with skeletal and texture data |
| OBJ | Exported mesh geometry |
| CSV | Texture analysis results |
| TXT | Mesh inspection reports |

---

## Project Scope

`nd-extractor` is specifically developed for Naughty Dog's proprietary asset formats.

It is not intended to be a universal game asset extractor. Development is focused on understanding, analyzing, and correctly reconstructing resources within Naughty Dog's asset ecosystem.

Support for individual games and asset variants depends on the formats and structures implemented and tested.

---

## Development

The project is written entirely in Rust.

Development priorities include:

- Accurate asset reconstruction.
- Reliable extraction of geometry and skeletal data.
- Texture dictionary handling.
- Automated asset processing.
- Expanding compatibility with Naughty Dog asset formats.

---

## Disclaimer

`nd-extractor` is an independent community-developed project.

It is not affiliated with, endorsed by, or associated with Naughty Dog or Sony Interactive Entertainment.

This project does not distribute proprietary game files or copyrighted game assets. Users are responsible for ensuring that their use of extracted assets complies with applicable laws and the rights of their respective owners.

---

<p align="center">
  <strong>Built with Rust. Made for Naughty Dog asset extraction.</strong>
  <br>
  <a href="https://github.com/abobus12332156-afk/nd-extractor">GitHub Repository</a>
</p>
