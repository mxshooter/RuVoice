//! GigaAM ONNX bundles: release archives downloaded and extracted into the
//! models directory (`gigaam-v4-onnx`, `gigaam-multilingual-v2-onnx`).
//!
//! Each archive is a `.tar.gz` of one bundle (or part of one) with entries
//! relative to the bundle root. Archives are pinned by size and SHA-256; the
//! downloader verifies every archive before extracting it, so a partial or
//! tampered transfer never reaches the models directory.

use super::{GIGAAM_MULTILINGUAL_REQUIRED_FILES, GIGAAM_REQUIRED_FILES};
use anyhow::{bail, Context, Result};
use flate2::read::GzDecoder;
use std::fs::File;
use std::io::BufReader;
use std::path::{Component, Path};
use tar::Archive;

pub(super) struct BundleArchive {
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size_bytes: u64,
}

pub(super) struct BundleSpec {
    pub model_id: &'static str,
    pub archives: &'static [BundleArchive],
    pub required_files: &'static [&'static str],
}

pub(super) const GIGAAM_V4: BundleSpec = BundleSpec {
    model_id: super::GIGAAM_MODEL_ID,
    archives: &[BundleArchive {
        name: "gigaam-v4-onnx.tar.gz",
        url: "https://github.com/mxshooter/RuVoice/releases/download/gigaam-models-v1/gigaam-v4-onnx.tar.gz",
        sha256: "bfa51ead76caaeecc387bfb58f843dae1cffbd3915817a29334343fb56b9a366",
        size_bytes: 1_144_506_922,
    }],
    required_files: GIGAAM_REQUIRED_FILES,
};

pub(super) const GIGAAM_MULTILINGUAL_V2: BundleSpec = BundleSpec {
    model_id: super::GIGAAM_MULTILINGUAL_MODEL_ID,
    archives: &[
        BundleArchive {
            name: "gigaam-multilingual-v2-onnx.part1.tar.gz",
            url: "https://github.com/mxshooter/RuVoice/releases/download/gigaam-models-v1/gigaam-multilingual-v2-onnx.part1.tar.gz",
            sha256: "ccb6f6e0ac2b3dc9207754ef591b6074ca7a1e1c79ccb9fb322a0892b87d76a8",
            size_bytes: 933_684_959,
        },
        BundleArchive {
            name: "gigaam-multilingual-v2-onnx.part2.tar.gz",
            url: "https://github.com/mxshooter/RuVoice/releases/download/gigaam-models-v1/gigaam-multilingual-v2-onnx.part2.tar.gz",
            sha256: "0a2b012114e6496ce821ac3da8705988190f1c177dabd4df5ad380945a382557",
            size_bytes: 919_768_936,
        },
    ],
    required_files: GIGAAM_MULTILINGUAL_REQUIRED_FILES,
};

pub(super) fn spec_for(model_id: &str) -> Option<&'static BundleSpec> {
    [&GIGAAM_V4, &GIGAAM_MULTILINGUAL_V2]
        .into_iter()
        .find(|spec| spec.model_id == model_id)
}

impl BundleSpec {
    pub(super) fn total_bytes(&self) -> u64 {
        self.archives.iter().map(|archive| archive.size_bytes).sum()
    }

    pub(super) fn size_mb(&self) -> u64 {
        self.total_bytes() / (1024 * 1024)
    }
}

/// Bytes of a file or directory tree, for the Models page's partial size.
pub(super) fn path_size(path: &Path) -> u64 {
    let Ok(meta) = path.metadata() else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    std::fs::read_dir(path)
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| path_size(&entry.path()))
                .sum()
        })
        .unwrap_or(0)
}

/// Extract a gzip-compressed tar archive into `dest`, refusing entries that
/// escape it. Existing files are overwritten so a resumed download can
/// re-extract an archive whose extraction was interrupted.
pub(super) fn extract_archive(archive_path: &Path, dest: &Path) -> Result<()> {
    let file = File::open(archive_path)
        .with_context(|| format!("open archive {}", archive_path.display()))?;
    let decoder = GzDecoder::new(BufReader::new(file));
    let mut archive = Archive::new(decoder);
    for entry in archive.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        if path.is_absolute()
            || path
                .components()
                .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
        {
            bail!("archive entry escapes destination: {}", path.display());
        }
        if path.as_os_str().is_empty() {
            continue;
        }
        let kind = entry.header().entry_type();
        if !(kind.is_file() || kind.is_dir()) {
            bail!("unsupported archive entry: {}", path.display());
        }
        let target = dest.join(&path);
        if kind.is_dir() {
            std::fs::create_dir_all(&target)?;
        } else {
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)?;
            }
            if target.exists() {
                let _ = std::fs::remove_file(&target);
            }
            entry.unpack(&target)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use tempfile::tempdir;

    #[test]
    fn bundle_specs_are_pinned_release_assets() {
        for spec in [&GIGAAM_V4, &GIGAAM_MULTILINGUAL_V2] {
            assert!(!spec.archives.is_empty());
            assert!(spec.total_bytes() > 0);
            assert!(!spec.required_files.is_empty());
            for archive in spec.archives {
                assert!(archive.url.starts_with(
                    "https://github.com/mxshooter/RuVoice/releases/download/gigaam-models-v1/"
                ));
                assert!(archive.url.ends_with(archive.name));
                assert_eq!(archive.sha256.len(), 64);
                assert!(archive
                    .sha256
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
                assert!(archive.size_bytes > 1);
            }
        }
        assert!(spec_for(super::super::GIGAAM_MODEL_ID).is_some());
        assert!(spec_for(super::super::GIGAAM_MULTILINGUAL_MODEL_ID).is_some());
        assert!(spec_for("small").is_none());
    }

    #[test]
    fn extract_archive_writes_files_and_overwrites() {
        let dir = tempdir().unwrap();
        let archive_path = dir.path().join("bundle.tar.gz");
        {
            let file = File::create(&archive_path).unwrap();
            let encoder = GzEncoder::new(file, Compression::fast());
            let mut builder = tar::Builder::new(encoder);
            let mut header = tar::Header::new_gnu();
            header.set_size(5);
            header.set_mode(0o644);
            header.set_cksum();
            builder
                .append_data(&mut header, "sub/hello.txt", &b"first"[..])
                .unwrap();
            builder.finish().unwrap();
        }
        let dest = dir.path().join("out");
        std::fs::create_dir_all(&dest).unwrap();
        std::fs::write(dest.join("stale.txt"), b"old").unwrap();
        // a file that the archive overwrites
        std::fs::create_dir_all(dest.join("sub")).unwrap();
        std::fs::write(dest.join("sub/hello.txt"), b"old!!").unwrap();

        extract_archive(&archive_path, &dest).unwrap();
        assert_eq!(
            std::fs::read_to_string(dest.join("sub/hello.txt")).unwrap(),
            "first"
        );
        assert_eq!(
            std::fs::read_to_string(dest.join("stale.txt")).unwrap(),
            "old"
        );
    }

    #[test]
    fn path_size_counts_files_and_directories() {
        let dir = tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("nested")).unwrap();
        std::fs::write(dir.path().join("a.bin"), vec![0u8; 10]).unwrap();
        std::fs::write(dir.path().join("nested/b.bin"), vec![0u8; 20]).unwrap();
        assert_eq!(path_size(dir.path()), 30);
        assert_eq!(path_size(&dir.path().join("missing")), 0);
    }
}
