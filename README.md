# nd-extractor

**A dedicated Naughty Dog asset extraction tool written in Rust.**

Extract geometry, skeletal rigs, vertex weights, and textures from Naughty Dog game assets — and export everything into a single `.glb` file.

No manual asset assembly. No juggling multiple tools. One command.

---

## Features

- **Geometry extraction** — extract 3D meshes and their geometry data.
- **Skeletal rig extraction** — reconstruct skeletal hierarchies.
- **Vertex weights** — extract skinning weights and associate vertices with bones.
- **Texture extraction** — extract textures from texture dictionaries.
- **GLB export** — combine extracted geometry, skeletal data, weights, and textures into a single GLB asset.
- **Single-command workflow** — process assets through one integrated pipeline.

## Why nd-extractor?

Existing tools and community plugins can provide partial access to Naughty Dog assets, but extracting a complete usable model can require additional steps and manual work.

`nd-extractor` brings the extraction process together into one dedicated tool.

| Capability | nd-extractor |
|---|---|
| Geometry extraction | Yes |
| Skeletal rigs | Yes |
| Vertex weights | Yes |
| Texture dictionaries | Yes |
| Combined GLB export | Yes |
| Integrated workflow | Yes |

## Output

The goal is simple: turn game assets into portable 3D files that can be opened in tools such as Blender.

The resulting GLB contains the extracted model data, including its geometry, skeletal structure, skinning information, and textures.

## Installation

### Build from source

**Requirements:**
- Rust toolchain
- Cargo

Clone the repository:

```bash
git clone https://github.com/abobus12332156-afk/nd-extractor.git
cd nd-extractor
```

Build the project:

```bash
cargo build --release
```

The executable will be available in:

```text
target/release/
```

## Usage

<!-- TODO: Replace with the actual CLI syntax -->

```bash
nd-extractor <input>
```

One command handles the extraction and GLB export pipeline.

## Project status

The core extraction pipeline is functional:

- [x] Geometry extraction
- [x] Skeletal rig extraction
- [x] Vertex weight extraction
- [x] Texture dictionary extraction
- [x] Combined GLB export

Support is currently focused on Naughty Dog asset formats.

## Contributing

Bug reports, compatibility reports, and technical contributions are welcome.

If you encounter an asset that cannot be processed correctly, consider opening an issue with details about the affected game and asset.

## Disclaimer

This project is an independent community-developed tool and is not affiliated with or endorsed by Naughty Dog or Sony Interactive Entertainment.

This project does not distribute proprietary game assets.

---

**Built with Rust. Made for Naughty Dog asset extraction.**
