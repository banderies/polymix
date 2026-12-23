//! Where pictures of the views go: into the folder of the image they show, never an app-wide one;
//! and what agents may ask for of them.

use crate::agent::{arg, Args};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The folder for pictures of the views, inside the folder of the image they show. (The Browser
/// workspace's scan leaves it out: see `mm_volume::scan`.)
pub const FOLDER: &str = "Polymix pictures";

/// Where a picture of a view of `source` goes in that image's folder `dir`: `suffix` says which
/// view. (Numbered as it is written, when there is one already.)
pub fn path(dir: &Path, source: &str, suffix: &str) -> PathBuf {
    dir.join(FOLDER).join(name(source, suffix))
}

/// The file's name alone.
pub fn name(source: &str, suffix: &str) -> String {
    format!("{}{suffix}.png", crate::safe_name(source))
}

/// The agents' arguments for a picture besides which view it is of.
pub fn agent_args() -> Value {
    json!({
        "overlays": arg::boolean("With what is written and drawn over the images (names, crosshair, measurements), or the images alone (default: as shown now)"),
        "to": arg::choice(&["file", "clipboard"], "Where it goes (default file)"),
        "path": arg::text("Absolute path of a .png (default: the folder “Polymix pictures” beside the image, numbered)"),
        "overwrite": arg::boolean("Replace an existing file"),
    })
}

/// Agents could read the pictures they have made: they get them only while no names show.
pub fn agent_allowed(hiding: bool) -> Result<(), String> {
    if hiding { Ok(()) } else { Err("The views can show patient identifiers: agents take pictures of them only with Hide identifiers on (Browser tab toolbar)".into()) }
}

/// What agents are told became of the last picture: its file's name (none: it was copied) and size
/// in pixels, or why there is none.
pub fn state(last: Option<Result<(Option<&str>, [usize; 2]), &str>>) -> Value {
    match last {
        None => Value::Null,
        Some(Ok((file, [width, height]))) => json!({"file": file, "copied": file.is_none(), "width": width, "height": height}),
        Some(Err(e)) => json!({"error": e}),
    }
}

/// The file an agent wants its picture in, and whether it may replace one; `None`: the clipboard.
/// `own`: where Save would put it.
pub fn agent_target(a: &Args, own: Option<PathBuf>) -> Result<Option<(PathBuf, bool)>, String> {
    if a.opt_str("to") == Some("clipboard") {
        return Ok(None);
    }
    let Some(path) = a.opt_str("path").map(PathBuf::from) else {
        return own.map(|path| Some((path, false))).ok_or_else(|| "The image has no folder of its own: give a path".into());
    };
    let overwrite = a.opt_bool("overwrite") == Some(true);
    if !path.is_absolute() {
        return Err("path must be absolute".into());
    }
    if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
        return Err("path must end in .png".into());
    }
    if path.exists() && !overwrite {
        return Err("That file exists: pass overwrite to replace it".into());
    }
    if !path.parent().is_some_and(Path::is_dir) {
        return Err("The folder does not exist".into());
    }
    Ok(Some((path, overwrite)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_goes_beside_its_image_under_a_safe_name() {
        let dir = Path::new("/scans/one");
        assert_eq!(path(dir, "T1/post: MPRAGE.nii.gz", " axial"), dir.join("Polymix pictures/T1_post_ MPRAGE axial.png"));
        assert_eq!(name("", " views"), "image views.png");
    }

    #[test]
    fn agents_say_where_or_get_the_images_folder() {
        let dir = std::env::temp_dir();
        let target = |v: Value, own: Option<PathBuf>| agent_target(&Args(&v), own);
        assert_eq!(target(json!({"to": "clipboard"}), None), Ok(None));
        assert_eq!(target(json!({}), Some("/a/b.png".into())), Ok(Some(("/a/b.png".into(), false))));
        assert!(target(json!({}), None).unwrap_err().contains("give a path"));
        assert_eq!(target(json!({"path": dir.join("polymix-none.png")}), None), Ok(Some((dir.join("polymix-none.png"), false))));
        for (p, why) in [("b.png".into(), "absolute"), (dir.join("b.jpg"), ".png"), (dir.join("no such folder/b.png"), "folder")] {
            assert!(target(json!({"path": p}), None).unwrap_err().contains(why));
        }
        assert!(agent_allowed(false).is_err() && agent_allowed(true).is_ok());
    }
}
